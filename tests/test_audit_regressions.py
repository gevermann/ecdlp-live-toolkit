#!/usr/bin/env python3
"""Cross-cutting audit regression tests (M1-M6 reproducers & contracts).

Pure Python 3.9+ stdlib unittest (zero pip dependencies).
"""
import ast
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent


def _ensure_sys_path(p: Path) -> None:
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)


_ensure_sys_path(ROOT / "runner")
_ensure_sys_path(ROOT / "tools")
_ensure_sys_path(ROOT / "solvers" / "common")
_ensure_sys_path(ROOT / "solvers" / "ss_128")
_ensure_sys_path(ROOT / "solvers" / "ss_k2")
_ensure_sys_path(ROOT / "solvers" / "ss384")
_ensure_sys_path(ROOT / "solvers" / "mnt6_159")
_ensure_sys_path(ROOT / "solvers" / "mnt4_298")
_ensure_sys_path(ROOT / "solvers" / "bls12_256")
_ensure_sys_path(ROOT / "solvers" / "cp3_240")

import bls12_256_cc_plan  # noqa: E402
import colab_g4_supervisor  # noqa: E402
import collect_mnt6_159  # noqa: E402
import derive_q  # noqa: E402
import descend_ss384  # noqa: E402
import ecdlp  # noqa: E402
import fastpath  # noqa: E402
import filter_ss384  # noqa: E402
import filter_ss_k2  # noqa: E402
import merge_mnt6_159  # noqa: E402
import mnt4_298_algebra  # noqa: E402
import py_nt  # noqa: E402
import solve_cp3  # noqa: E402
import solve_ss128  # noqa: E402
import solve_ss_k2  # noqa: E402
import ss128_algebra  # noqa: E402
import ss_k2_curves  # noqa: E402
import toolkit  # noqa: E402


class TestRunnerRegressions(unittest.TestCase):
    def test_derive_q_fetch_drand_rejects_wrong_round(self):
        payload = json.dumps({
            "round": 12344,
            "signature": "00" * 48,
        }).encode("utf-8")

        class _Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        with mock.patch.object(derive_q.urllib.request, "urlopen", side_effect=lambda *a, **kw: _Resp(payload)):
            with self.assertRaises(RuntimeError) as ctx:
                derive_q.fetch_drand(12345)
        self.assertIn("round mismatch", str(ctx.exception))

    def test_derive_q_all_curves_matches_per_curve_derive_q(self):
        sig = (
            "9544ddce2fdbe8688d6f5b4f98eed5d63eee3902e7e162050ac0f45905a55657"
            "714880adabe3c3096b92767d886567d0"
        )
        rnd = 34685812
        batched = derive_q.derive_all_curves(rnd, sig, check=False)
        self.assertEqual(set(batched.keys()), set(derive_q.ALL_CURVES))
        self.assertEqual(len(batched), 34)
        for cid in derive_q.ALL_CURVES:
            self.assertEqual(batched[cid], derive_q.derive_q(cid, rnd, sig, check=True), cid)

    def test_ecdlp_curve_on_curve_infinity(self):
        for cid in ecdlp.CURVES:
            self.assertTrue(ecdlp.Curve(cid).on_curve(None), cid)

    def test_ss512_ecdsa_sha512_sign_verify_and_prep_parity(self):
        # Live ecdlp.live specifies sigScheme=ECDSA-SHA512 for ss-512 and ss-512-trapdoor.
        for cid in ("ss-512", "ss-512-trapdoor"):
            c = ecdlp.Curve(cid)
            d = 7
            q_pt = c.mul(d, c.G)
            rnd = 35319412
            handle = "audit_test"
            msg = f"ecdlp.live|v1|{cid}|{rnd}|{handle}".encode()
            sig_curve = c.sign(d, msg)
            sig_prep = fastpath.Prep(c, cid, rnd, handle).sign(d)

            # Independent ECDSA-SHA512 oracle
            z_512 = (int.from_bytes(hashlib.sha512(msg).digest(), "big") >> max(0, 512 - c.n.bit_length())) % c.n
            for label, sig_hex in (("Curve.sign", sig_curve), ("Prep.sign", sig_prep)):
                raw = bytes.fromhex(sig_hex)
                self.assertEqual(len(raw), 2 * c.nb, f"{cid} {label}")
                r = int.from_bytes(raw[:c.nb], "big")
                s = int.from_bytes(raw[c.nb:], "big")
                self.assertTrue(1 <= r < c.n and 1 <= s <= c.n // 2, f"{cid} {label}")
                w = pow(s, -1, c.n)
                x_pt = c.add(c.mul((z_512 * w) % c.n, c.G), c.mul((r * w) % c.n, q_pt))
                self.assertIsNotNone(x_pt, f"{cid} {label}")
                self.assertEqual(x_pt[0] % c.n, r, f"{cid} {label} must hash with SHA-512 (not SHA-256)")
                self.assertTrue(c.verify(q_pt, msg, sig_hex), f"{cid} Curve.verify failed on {label}")

            # Ensure Curve.verify rejects a SHA-256-hashed signature on ECDSA-SHA512 curves
            z_256 = (int.from_bytes(hashlib.sha256(msg).digest(), "big") >> max(0, 256 - c.n.bit_length())) % c.n
            k = 13
            r256 = c.mul(k, c.G)[0] % c.n
            s256 = (pow(k, -1, c.n) * (z_256 + r256 * d)) % c.n
            if s256 > c.n // 2:
                s256 = c.n - s256
            sig_256 = r256.to_bytes(c.nb, "big").hex() + s256.to_bytes(c.nb, "big").hex()
            self.assertFalse(c.verify(q_pt, msg, sig_256), f"{cid} Curve.verify must reject SHA-256 signature")


class TestSmallPreRegressions(unittest.TestCase):
    def test_pre_c_bits36_selftest_in_tmpdir(self):
        pre_c = ROOT / "solvers" / "small" / "pre.c"
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "pre36"
            comp = subprocess.run(
                ["cc", "-O2", "-Wall", "-Wextra", "-DBITS=36", str(pre_c), "-lpthread", "-o", str(exe)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(comp.returncode, 0, f"compile failed:\n{comp.stderr}")
            run = subprocess.run([str(exe), "selftest"], capture_output=True, text=True, check=False, timeout=30)
            self.assertEqual(run.returncode, 0, f"selftest failed:\n{run.stderr}\n{run.stdout}")
            self.assertIn("fe_hex<P", run.stdout)
            self.assertIn("MAXLEN parity", run.stdout)
            self.assertIn("S.inf guard", run.stdout)


class TestSs128AndSsK2Regressions(unittest.TestCase):
    def test_ss128_cofactor_zero_zero_and_log_g_falsiness(self):
        # (0, 0) must not crash with ZeroDivisionError in Tate pairing or solve_ss128
        self.assertEqual(ss128_algebra.tate_pairing((0, 0)), (1, 0))
        self.assertFalse(ss128_algebra.ec_in_subgroup((0, 0)))
        with self.assertRaises(ValueError):
            solve_ss128.solve_ss128(0, 0, {"logs": {}, "log_g": 1})

        # log_g == 0 must be treated as unset (exhausts max_trials rather than pow(0, -1, N) crash)
        with self.assertRaises(RuntimeError) as ctx:
            solve_ss128.solve_ss128(
                ss128_algebra.GX, ss128_algebra.GY, {"logs": {}, "log_g": 0}, max_trials=2
            )
        self.assertIn("exhausted", str(ctx.exception))

        # Binary table round-trip preserves unset log_g as None
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ss128.bin"
            solve_ss128.save_ss128_table({"logs": {(2, 1): 7}, "log_g": 0}, p)
            loaded = solve_ss128.load_ss128_table(p)
            self.assertIsNone(loaded["log_g"])

    def test_ss_k2_cofactor_zero_zero_and_unit_math(self):
        for cid in ("ss-128", "ss-192"):
            c = ss_k2_curves.SsK2Curve(cid)
            self.assertEqual(c.tate_pairing((0, 0)), (1, 0))
            self.assertFalse(c.in_subgroup((0, 0)))
        solve_ss_k2._unit_test_side1_math()


class TestSs384Regressions(unittest.TestCase):
    def test_p2_splitting_0_2_0_agreement_with_even42_sm_ctx(self):
        class _Ss384Stub:
            def __init__(self, _cid: str):
                self.p = filter_ss384.SS384_P
                self.n = filter_ss384.SS384_N

        poly_path = ROOT / "solvers" / "ss384" / "ss384_conj42_even.poly"
        with mock.patch.object(filter_ss_k2, "SsK2Curve", _Ss384Stub):
            sm_ctx = filter_ss_k2.Even42SmCtx("ss-384", poly_path)

        self.assertTrue(sm_ctx.d0_splits_2)
        for a, b in ((1, 8), (3, 8), (5, 8), (-1, 8), (-3, 8), (1, 1), (2, 1)):
            got_384 = filter_ss384.fold_relation_c2_signed(a, b, [2], [])
            got_ctx = sm_ctx.fold_side0_exact(a, b, [2])
            self.assertEqual(got_384, got_ctx, f"mismatch for ({a}, {b})")

        # descend_ss384 evaluates (0, 2, 0) with exact antisymmetry
        col_logs = {(0, 2, 0): 888}
        sm_logs = (101, 202, 303)
        v_pos = descend_ss384.eval_virtual_log_rel(1, 8, [2], [], col_logs, sm_logs)
        v_neg = descend_ss384.eval_virtual_log_rel(-1, 8, [2], [], col_logs, sm_logs)
        self.assertNotEqual(v_pos, 0)
        self.assertEqual((v_pos + v_neg) % filter_ss384.SS384_N, 0)

    def test_square_trim_2core_never_leaves_singletons(self):
        cols = [(0, p, 1) for p in (11, 13, 17, 19, 23, 29, 31, 37)]
        c0, c1, c2, c3, c4, c5, c6, c7 = cols
        deg2_locked = [
            ({c0: 1, c4: 1}, [1, 0, 0]), ({c0: 1, c5: 1}, [0, 1, 0]),
            ({c1: 1, c4: 1}, [0, 0, 1]), ({c1: 1, c5: 1}, [1, 1, 0]),
            ({c2: 1, c4: 1}, [1, 0, 1]), ({c2: 1, c5: 1}, [0, 1, 1]),
            ({c3: 1, c4: 1}, [1, 1, 1]), ({c3: 1, c5: 1}, [2, 0, 1]),
            ({c6: 1, c4: 1}, [1, 2, 0]), ({c6: 1, c5: 1}, [0, 1, 2]),
            ({c7: 1, c4: 1}, [2, 1, 0]), ({c7: 1, c5: 1}, [1, 0, 2]),
        ]
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "trim.mat"
            sp = Path(td) / "trim.sm"
            nr, nc, _ = filter_ss384.export_bwc_u384(deg2_locked, mp, sp, square_excess=True)
            self.assertEqual(nr, nc + filter_ss384.SS384_NSM)
            deg = {}
            for ln in mp.read_text(encoding="utf-8").splitlines()[2:]:
                for tok in ln.split()[1:]:
                    ci = int(tok.split(":")[0])
                    deg[ci] = deg.get(ci, 0) + 1
            self.assertEqual(set(deg.keys()), set(range(nc)))
            self.assertTrue(all(d >= 2 for d in deg.values()), deg)


class TestMnt6159Regressions(unittest.TestCase):
    def test_p1_sq_p2_and_k3_f_side_strict_folding(self):
        # 1) P_1^2 * P_2 on Mp2d14 g-side (v_13 = 3 across 2 distinct deg-1 ideals)
        ab_p1p2 = (-20, -3, 0, 6, 1, 0)
        m1 = collect_mnt6_159._match_dividing_ideal(0, 13, ab_p1p2[:3], ab_p1p2[3:], 3, poly="mp2d14")
        self.assertIsNotNone(m1)
        self.assertEqual(sorted(x[2] for x in m1), [1, 2])
        rc = {}
        f1 = merge_mnt6_159.fold_relation_phi6(ab_p1p2, [13, 13, 13], [], poly="mp2d14", strict=True, root_cache=rc)
        self.assertGreaterEqual(len(f1), 1)

        # 2) K_3 ideal on Mp2d14 f-side (v_13 = 5)
        ab_k3f = (-7, 1, 0, -49, 0, 1)
        m2 = collect_mnt6_159._match_dividing_ideal(1, 13, ab_k3f[:3], ab_k3f[3:], 5, poly="mp2d14")
        self.assertEqual(m2, [(7, 6, 1), (7, 7, 1), (8, 6, 1)])
        f2 = merge_mnt6_159.fold_relation_phi6(ab_k3f, [], [13] * 5, poly="mp2d14", strict=True, root_cache=rc)
        self.assertEqual(len(f2), 1)


class TestMnt4298Regressions(unittest.TestCase):
    def test_ok2_norm_and_resultant_consistency_vs_zs(self):
        for d in (1, 16, 196):
            for a, b in (((3, -5), (7, 2)), ((-11, 4), (1, -9))):
                self.assertEqual(
                    mnt4_298_algebra.eval_norms_ok2(
                        mnt4_298_algebra.ok2_from_zs(a),
                        mnt4_298_algebra.ok2_from_zs(b),
                        (d, 0),
                        (1, 0),
                    ),
                    mnt4_298_algebra.eval_norms_stnfs(a, b, d=d),
                )

        divs = mnt4_298_algebra.balanced_ok2_divisors()
        d1 = divs["bal_pi2_10_3_7"]
        d2 = (7, -4)
        qx = mnt4_298_algebra.ok2_divexact((mnt4_298_algebra.X_PARAM, 0), d1)
        self.assertEqual(mnt4_298_algebra.ok2_mul(d1, qx), (mnt4_298_algebra.X_PARAM, 0))
        d = mnt4_298_algebra.ok2_mul(d1, d2)
        s_qx = mnt4_298_algebra.ok2_mul(mnt4_298_algebra.OK2_S, qx)
        term_sum = mnt4_298_algebra.ok2_add(
            mnt4_298_algebra.ok2_add(
                mnt4_298_algebra.ok2_mul(mnt4_298_algebra.ok2_mul(d, d), mnt4_298_algebra.ok2_mul(s_qx, s_qx)),
                mnt4_298_algebra.ok2_mul(mnt4_298_algebra.ok2_mul(d2, d), mnt4_298_algebra.ok2_mul(mnt4_298_algebra.OK2_S, s_qx)),
            ),
            mnt4_298_algebra.ok2_mul((mnt4_298_algebra.D_DISC, 0), mnt4_298_algebra.ok2_mul(d2, d2)),
        )
        res_ok2 = mnt4_298_algebra.ok2_mul(term_sum, term_sum)
        d2_4 = mnt4_298_algebra.ok2_pow(d2, 4)
        p2 = 289 * mnt4_298_algebra.P * mnt4_298_algebra.P
        self.assertEqual(res_ok2, (p2 * d2_4[0], p2 * d2_4[1]))
        self.assertEqual(
            mnt4_298_algebra.ok2_norm(res_ok2),
            (289 * 289) * (mnt4_298_algebra.ok2_norm(d2) ** 4) * (mnt4_298_algebra.P ** 4),
        )


class TestBls12256Regressions(unittest.TestCase):
    def test_selftest_and_5smooth_crt_prime_sufficiency(self):
        bls12_256_cc_plan.selftest()
        det_bits = math.log2(bls12_256_cc_plan.D) + 2.0 * math.log2(bls12_256_cc_plan.P - 1)
        p50, smooth_m = bls12_256_cc_plan.find_mixed_radix_crt_primes(50, 12, a=11, b=4, c=3, extra_odd=1)
        p62, _ = bls12_256_cc_plan.find_mixed_radix_crt_primes(62, 10, a=11, b=4, c=3, extra_odd=1)
        self.assertEqual(len(p50), 12)
        self.assertEqual(len(p62), 10)
        self.assertTrue(all(q < (1 << 50) and (q - 1) % smooth_m == 0 for q in p50))
        self.assertTrue(all(q < (1 << 62) and (q - 1) % smooth_m == 0 for q in p62))
        self.assertGreater(sum(math.log2(q) for q in p50), det_bits)
        self.assertGreater(sum(math.log2(q) for q in p62), det_bits)


class TestCp3240Regressions(unittest.TestCase):
    def test_bundle_files_include_cofac_u192_and_exist(self):
        self.assertIn("cofac_u192.hpp", colab_g4_supervisor.BUNDLE_FILES)
        cp3_dir = ROOT / "solvers" / "cp3_240"
        for fname in colab_g4_supervisor.BUNDLE_FILES:
            self.assertTrue((cp3_dir / fname).is_file(), fname)

    def test_non_monic_resultant_interpolation_with_degree_drop(self):
        h0 = [1, 2, 3, 4, 5, 0]
        h1 = [1, 0, 1, 0, 1, 1]
        f_nm = [1, 1, 0, 1, 0, 1, 2]  # lc(f) = 2
        rz = solve_cp3.interpolate_resultant_poly(h0, h1, f_nm)
        self.assertEqual(
            solve_cp3.eval_poly_homog(rz, 0, 1),
            2 * solve_cp3.poly_resultant([1, 2, 3, 4, 5], f_nm),
        )
        self.assertEqual(
            solve_cp3.eval_poly_homog(rz, 5, 3),
            solve_cp3.poly_resultant([3 * a + 5 * b for a, b in zip(h0, h1)], f_nm),
        )


class TestDocsRegressions(unittest.TestCase):
    def test_hall_of_fame_fetch_checks_r_ok(self):
        html = (ROOT / "docs" / "hall_of_fame_all.html").read_text(encoding="utf-8")
        self.assertIn("fetchJson", html)
        self.assertIn("!r.ok", html)
        self.assertIn('fetchJson("https://ecdlp.live/api/leaderboard?scope=alltime&curve=all")', html)
        self.assertIn('fetchJson("https://ecdlp.live/api/leaderboard?scope=daily&curve=all")', html)
        self.assertNotIn(".then(r => r.json())", html)


class TestPythonCleanlinessAndDedup(unittest.TestCase):
    _SKIP_PARTS = frozenset({"private", "data", "bin", ".git"})
    _STDLIB_39 = frozenset({
        "abc", "argparse", "array", "ast", "asyncio", "base64", "binascii", "bisect", "collections",
        "concurrent", "contextlib", "copy", "csv", "ctypes", "dataclasses", "datetime", "decimal",
        "difflib", "email", "enum", "errno", "fcntl", "fileinput", "fnmatch", "fractions", "functools",
        "gc", "getopt", "getpass", "glob", "gzip", "hashlib", "heapq", "hmac", "html", "http",
        "importlib", "inspect", "io", "ipaddress", "itertools", "json", "keyword", "linecache",
        "locale", "logging", "lzma", "math", "mmap", "multiprocessing", "numbers", "operator", "os",
        "pathlib", "pickle", "platform", "plistlib", "posixpath", "pprint", "profile", "queue",
        "random", "re", "resource", "secrets", "select", "selectors", "shlex", "shutil", "signal",
        "socket", "sqlite3", "ssl", "stat", "statistics", "string", "struct", "subprocess", "sys",
        "tempfile", "textwrap", "threading", "time", "timeit", "traceback", "types", "typing",
        "unicodedata", "unittest", "urllib", "uuid", "warnings", "weakref", "xml", "zipfile", "zlib",
    })

    def _iter_repo_py(self):
        for p in sorted(ROOT.rglob("*.py")):
            rel = p.relative_to(ROOT)
            if any(part in self._SKIP_PARTS for part in rel.parts):
                continue
            yield p, rel

    def test_python39_typing_cleanliness(self):
        pep585 = {"list", "dict", "set", "tuple", "frozenset", "type"}
        offenders = []
        for p, rel in self._iter_repo_py():
            tree = ast.parse(p.read_text(encoding="utf-8"), str(rel))
            has_future = any(
                isinstance(n, ast.ImportFrom) and n.module == "__future__"
                and any(a.name == "annotations" for a in n.names)
                for n in tree.body
            )
            for n in ast.walk(tree):
                if (
                    isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name)
                    and n.func.id in ("isinstance", "issubclass")
                    and len(n.args) >= 2
                ):
                    for sub in ast.walk(n.args[1]):
                        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr):
                            offenders.append(f"{rel}:{sub.lineno} (runtime {n.func.id}(..., X | Y))")
            if has_future:
                continue
            for n in ast.walk(tree):
                anns = []
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if n.returns:
                        anns.append(n.returns)
                    for a in n.args.posonlyargs + n.args.args + n.args.kwonlyargs:
                        if a.annotation:
                            anns.append(a.annotation)
                elif isinstance(n, ast.AnnAssign) and n.annotation:
                    anns.append(n.annotation)
                for ann in anns:
                    for sub in ast.walk(ann):
                        if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name) and sub.value.id in pep585:
                            offenders.append(f"{rel}:{sub.lineno} ({sub.value.id}[...])")
                        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr):
                            offenders.append(f"{rel}:{sub.lineno} (X | Y)")
        self.assertEqual(offenders, [], f"Bare PEP 585/604 annotations without __future__: {offenders}")

    def test_no_unused_stdlib_imports(self):
        unused = []
        for p, rel in self._iter_repo_py():
            src = p.read_text(encoding="utf-8")
            lines = src.splitlines()
            tree = ast.parse(src, str(rel))
            used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
            for n in tree.body:
                if isinstance(n, ast.Import):
                    for a in n.names:
                        sym = a.asname or a.name.split(".")[0]
                        if a.name.split(".")[0] in self._STDLIB_39 and sym not in used and "noqa" not in lines[n.lineno - 1]:
                            unused.append(f"{rel}:{n.lineno} ({sym})")
                elif isinstance(n, ast.ImportFrom) and n.module and n.module != "__future__":
                    if n.module.split(".")[0] in self._STDLIB_39:
                        for a in n.names:
                            sym = a.asname or a.name
                            if sym != "*" and sym not in used and "noqa" not in lines[n.lineno - 1]:
                                unused.append(f"{rel}:{n.lineno} ({sym})")
        self.assertEqual(unused, [], f"Unused top-level stdlib imports: {unused}")

    def test_py_nt_parity_and_solver_delegation(self):
        # 1. Primality & Tonelli-Shanks (both p == 3 mod 4 and p == 1 mod 4)
        for v, want in [(1, False), (2, True), (37, True), (561, False), ((1 << 61) - 1, True), (1000033, True)]:
            self.assertEqual(py_nt.is_prime_mr(v), want, v)
        for p_ts in (1000003, 1000033):
            qr = (12345 * 12345) % p_ts
            self.assertEqual(pow(py_nt.tonelli_shanks(qr, p_ts), 2, p_ts), qr, p_ts)
            non_qr = next(x for x in range(2, 50) if pow(x, (p_ts - 1) >> 1, p_ts) == p_ts - 1)
            self.assertEqual(py_nt.tonelli_shanks(non_qr, p_ts), 0, p_ts)
            with self.assertRaises(ValueError):
                py_nt.tonelli_shanks(non_qr, p_ts, raise_on_nonresidue=True)

        # 2. Polynomial mod arithmetic, 2D Gauss & integer LLL
        p_mod = 1000003
        f_mod = [2, 0, 1]  # x^2 + 2
        self.assertEqual(py_nt.poly_mul_mod([3, 1], [4, 1], f_mod, p_mod), [10, 7])
        self.assertEqual(py_nt.poly_pow_mod([0, 1], 4, f_mod, p_mod), [4])
        s1, s2 = py_nt.gauss_reduce_2d((p_mod, 0), (123456, 1))
        self.assertEqual((s1[0] - 123456 * s1[1]) % p_mod, 0)
        self.assertLessEqual(s1[0] ** 2 + s1[1] ** 2, s2[0] ** 2 + s2[1] ** 2)
        from fractions import Fraction

        def _det(mat):
            m = [[Fraction(x) for x in row] for row in mat]
            n_m = len(m)
            sgn = 1
            for i in range(n_m):
                piv = next((r for r in range(i, n_m) if m[r][i] != 0), None)
                if piv is None:
                    return Fraction(0)
                if piv != i:
                    m[i], m[piv] = m[piv], m[i]
                    sgn = -sgn
                pv = m[i][i]
                for r in range(i + 1, n_m):
                    fac = m[r][i] / pv
                    for c_i in range(i, n_m):
                        m[r][c_i] -= fac * m[i][c_i]
            prod = Fraction(sgn)
            for i in range(n_m):
                prod *= m[i][i]
            return prod

        lll_in = [[1, 0, 1000003], [0, 1, 123456], [0, 0, 7]]
        red = py_nt.int_lll(lll_in)
        self.assertEqual(len(red), 3)
        self.assertEqual(abs(_det(red)), abs(_det(lll_in)))
        self.assertLess(sum(x * x for x in red[0]), sum(x * x for x in lll_in[0]))
        ortho = []
        norms = []
        for i, row in enumerate(red):
            vi = [Fraction(x) for x in row]
            for j in range(i):
                mu = sum(Fraction(row[t]) * ortho[j][t] for t in range(3)) / norms[j]
                self.assertLessEqual(abs(mu), Fraction(1, 2))
                vi = [vi[t] - mu * ortho[j][t] for t in range(3)]
            ortho.append(vi)
            norms.append(sum(x * x for x in vi))
        for k in range(1, 3):
            mu_k = sum(Fraction(red[k][t]) * ortho[k - 1][t] for t in range(3)) / norms[k - 1]
            self.assertGreaterEqual(norms[k], (Fraction(3, 4) - mu_k * mu_k) * norms[k - 1])

        # 3. EC arithmetic & RFC 9380 XMD parity
        c = ecdlp.Curve("ecdlp-36")
        g2_ref = c.add(c.G, c.G)
        self.assertEqual(py_nt.ec_add(c.G, c.G, c.a, c.p), g2_ref)
        self.assertEqual(py_nt.ec_mul(17, c.G, c.a, c.p), c.mul(17, c.G))
        xmd256 = py_nt.expand_message_xmd(b"abc", b"DST", 48, hash_name="sha256")
        xmd512 = py_nt.expand_message_xmd(b"abc", b"DST", 96, hash_name="sha512")
        self.assertEqual(len(xmd256), 48)
        self.assertEqual(len(xmd512), 96)

        # 4. Deduplicated solver modules preserve exported symbols and delegate cleanly
        self.assertTrue(bls12_256_cc_plan._is_prime((1 << 61) - 1))
        self.assertEqual(ss128_algebra.ec_mul(5, (ss128_algebra.GX, ss128_algebra.GY)),
                         py_nt.ec_mul(5, (ss128_algebra.GX, ss128_algebra.GY), ss128_algebra.A, ss128_algebra.P))
        c_k2 = ss_k2_curves.SsK2Curve("ss-128")
        self.assertEqual(c_k2.ec_mul(5, c_k2.G), ss128_algebra.ec_mul(5, c_k2.G))
        self.assertEqual(mnt4_298_algebra.ec_mul(7, (mnt4_298_algebra.GX, mnt4_298_algebra.GY)),
                         py_nt.ec_mul(7, (mnt4_298_algebra.GX, mnt4_298_algebra.GY), mnt4_298_algebra.A, mnt4_298_algebra.P))
        self.assertTrue(descend_ss384._is_prime(1000003))
        self.assertTrue(collect_mnt6_159._is_prime(1000003))


class TestGate2ProtocolAndCliRegressions(unittest.TestCase):
    def test_bn96_cc_serve_line_isolation_and_boundary_inputs(self):
        bn96_bin = ROOT / "solvers" / "bn96" / "bn96_cc"
        if not bn96_bin.is_file():
            self.skipTest("solvers/bn96/bn96_cc not built")
        p_bn96 = 0x800edc33324abaad30caa07b
        n_bn96 = 0x800edc33324a059dbcf2a185
        # Single-token line (QUIT) must NOT desynchronize scanf across newlines and swallow next query (1 2)
        proc = subprocess.run(
            [str(bn96_bin), "--serve"],
            input=f"QUIT\n1 2\nzzzz 2\n1 3\n{p_bn96:x} 2\n0x1 {p_bn96 - 2:x}\n",
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(
            proc.stdout.splitlines(),
            ["ready", "error", "1", "error", "error", "error", f"{n_bn96 - 1:x}"],
        )

    def test_char3_163_single_shot_forwards_l1_tuning_flags(self):
        src = (ROOT / "solvers" / "char3" / "solve_char3_163.cpp").read_text(encoding="utf-8")
        calls = re.findall(r"desc\.individual_log\([^;]+\)", src)
        self.assertGreaterEqual(len(calls), 3)
        for call in calls:
            self.assertIn("l1_window_ms", call, f"missing l1_window_ms in {call}")
            self.assertIn("fast_cost", call, f"missing fast_cost in {call}")

    def test_ss128_and_ssk2_serve_error_handling_and_no_fast_parity(self):
        from collections import Counter
        import random

        ss128_ext = "dylib" if sys.platform == "darwin" else "so"
        ss128_has_lib = (ROOT / "solvers" / "ss_128" / f"libss128_fast.{ss128_ext}").is_file()
        ssk2_has_lib = (ROOT / "solvers" / "ss_k2" / f"libss_k2_fast.{ss128_ext}").is_file()
        self.assertEqual(solve_ss128._FAST_LIB is not None, ss128_has_lib and os.environ.get("SS128_NO_FAST") != "1")
        self.assertEqual(solve_ss_k2._SSK2_FAST_LIB is not None, ssk2_has_lib and os.environ.get("SSK2_NO_FAST") != "1")

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            t128 = td_path / "ss128.bin"
            solve_ss128.save_ss128_table({"logs": {(5, 1): 123, (5, 4): 456}, "log_g": 789}, t128)
            for no_fast in ("0", "1"):
                env = os.environ.copy()
                env["SS128_NO_FAST"] = no_fast
                r = subprocess.run(
                    [sys.executable, str(ROOT / "solvers" / "ss_128" / "solve_ss128.py"), "--serve", "--table", str(t128)],
                    input="\n   \nbadhex 2\n1 2\n",
                    text=True,
                    capture_output=True,
                    env=env,
                    timeout=15,
                    check=False,
                )
                self.assertEqual(r.returncode, 0, r.stderr)
                lines = r.stdout.splitlines()
                self.assertEqual(lines[0], "ready")
                self.assertTrue(lines[1].startswith("ERROR "))
                self.assertTrue(lines[2].startswith("ERROR "))

            # Non-trivial d=42 (>1) serve check on ss-k2 (side-1 4D LLL + SM path, pure Python)
            poly_path = ROOT / "solvers" / "ss_k2" / "polys" / "ss128_conj42_even.poly"
            sm128 = solve_ss_k2.Even42SmCtx("ss-128", poly_path)
            m128 = solve_ss_k2.verify_poly("ss-128", poly_path)
            c128 = sm128.curve
            gx, gy = c128.G
            tk2 = td_path / "ssk2.bin"
            solve_ss_k2.save_table(tk2, "ss-128", c128.n, (c128.n.bit_length() + 7) // 8, 1234567, (1, 2, 3), {(0, 5, 1): 111})
            for no_fast in ("0", "1"):
                env = os.environ.copy()
                env["SSK2_NO_FAST"] = no_fast
                r = subprocess.run(
                    [
                        sys.executable, str(ROOT / "solvers" / "ss_k2" / "solve_ss_k2.py"),
                        "serve", "--table", str(tk2), "--poly", str(poly_path),
                    ],
                    input=f"\n0x{gx:x} 0x{gy:x}\n0 0\n1 2\nzzzz 1\n",
                    text=True,
                    capture_output=True,
                    env=env,
                    timeout=15,
                    check=False,
                )
                self.assertEqual(r.returncode, 0, r.stderr)
                lines = r.stdout.splitlines()
                self.assertEqual(lines[0], "ready")
                self.assertEqual(lines[1], "1")
                self.assertIn("not in the prime-order subgroup", lines[2])
                self.assertIn("not on curve", lines[3])
                self.assertTrue(lines[4].startswith("ERROR "))

            k_e2e = 42
            q_e2e = c128.ec_mul(k_e2e, c128.G)
            g_t128 = c128.tate_pairing(c128.G)
            q_t128 = c128.tate_pairing(q_e2e)
            log_g_e2e = 0x112233445566778899AABBCCDDEEFF % sm128.N
            sm_logs_e2e = (101, 202, 303)
            c_poly128 = [sm128.C0, 0, sm128.C2, 0, sm128.C4]
            s2_128 = (-m128[1] * m128[1]) % sm128.P
            inv_m1_128 = pow(m128[1], -1, sm128.P)
            eh = (random.Random(7).randrange(1, sm128.N) + 1334) % sm128.N
            cand_hit = c128.fp2_mul(q_t128, c128.fp2_pow(g_t128, eh))
            v_fp = (cand_hit[1] * inv_m1_128) % sm128.P
            w_hit = (cand_hit[0] * pow(v_fp, -1, sm128.P)) % sm128.P
            B_hit = solve_ss_k2.int_lll_4d(
                [[sm128.P, 0, 0, 0], [w_hit, 1, 0, 0], [(-s2_128) % sm128.P, 0, 1, 0], [(w_hit * s2_128) % sm128.P, 0, 0, 1]],
                use_fast=False,
            )
            hit_hv = hit_ids = None
            for a0, a1, a2, a3 in solve_ss_k2._COMBOS_4D:
                hv = [a0 * B_hit[0][j] + a1 * B_hit[1][j] + a2 * B_hit[2][j] + a3 * B_hit[3][j] for j in range(4)]
                if hv[3] == 0 or math.gcd(sm128.C4, abs(hv[3])) != 1:
                    continue
                rn = abs(solve_ss_k2.fast_res_even4_deg3(sm128.C0, sm128.C2, sm128.C4, *hv))
                if rn == 0 or (rn & 1) == 0 or (rn % sm128.C4) == 0:
                    continue
                facs = solve_ss_k2.factor_if_smooth(rn, 1 << 28)
                if facs is not None:
                    ids = solve_ss_k2.exact_side1_ideal_weights(c_poly128, hv, Counter(facs))
                    if ids and any(k[0] == 1 for k, _ in ids):
                        hit_hv, hit_ids = hv, ids
                        break
            self.assertIsNotNone(hit_hv)
            self.assertIsNotNone(hit_ids)
            e2e_vlogs = {}
            pw1 = solve_ss_k2._poly_pow_mod([x % sm128.N2 for x in hit_hv], sm128.exp1, sm128.f1, sm128.N2)
            sm_term = ((pw1[1] // sm128.N) * sm_logs_e2e[1] + (pw1[3] // sm128.N) * sm_logs_e2e[2]) % sm128.N
            acc_known = 0
            for i, (k, w) in enumerate(hit_ids):
                if i == 0:
                    continue
                e2e_vlogs[k] = (k[1] * 1337 + k[2]) % sm128.N
                acc_known = (acc_known + w * e2e_vlogs[k]) % sm128.N
            pk, pw = hit_ids[0]
            e2e_vlogs[pk] = (((k_e2e + eh) * log_g_e2e - acc_known - sm_term) * pow(pw % sm128.N, -1, sm128.N)) % sm128.N
            tk2_d42 = td_path / "ssk2_d42.bin"
            solve_ss_k2.save_table(tk2_d42, "ss-128", c128.n, (c128.n.bit_length() + 7) // 8, log_g_e2e, sm_logs_e2e, e2e_vlogs)
            env_py = os.environ.copy()
            env_py["SSK2_NO_FAST"] = "1"
            wrapper = (
                "import random, runpy, sys\n"
                f"EH = {eh}\n"
                "orig = random.Random.randrange\n"
                "def patched(self, start, stop=None, step=1):\n"
                "    if stop is not None and stop > (1 << 100):\n"
                "        return EH\n"
                "    return orig(self, start, stop, step)\n"
                "random.Random.randrange = patched\n"
                "sys.argv = sys.argv[1:]\n"
                "runpy.run_path(sys.argv[0], run_name='__main__')\n"
            )
            r42 = subprocess.run(
                [
                    sys.executable, "-c", wrapper,
                    str(ROOT / "solvers" / "ss_k2" / "solve_ss_k2.py"),
                    "serve", "--table", str(tk2_d42), "--poly", str(poly_path), "--max-steps", "4",
                ],
                input=f"0x{q_e2e[0]:x} 0x{q_e2e[1]:x}\n",
                text=True,
                capture_output=True,
                env=env_py,
                timeout=15,
                check=False,
            )
            self.assertEqual(r42.returncode, 0, r42.stderr)
            self.assertEqual(r42.stdout.splitlines(), ["ready", f"{k_e2e:x}"])


class TestDocsAndCreditsRubric(unittest.TestCase):
    EXPECTED_SOLVER_READMES = (
        "bls12_184", "bls12_256", "bn128", "bn128_cc", "bn96", "bwc_gfr", "char3",
        "common", "cp3_240", "eccp109", "mnt4_126", "mnt4_298", "mnt6_124",
        "mnt6_124/mmap_descent", "mnt6_159", "pre80", "pre96", "prime_mid",
        "small", "ss_128", "ss_k2", "ss384", "ss512", "ss512_trapdoor",
    )

    def test_all_required_docs_and_24_solver_readmes_exist_with_plain_openers(self):
        required = [
            ROOT / "README.md",
            ROOT / "CONTRIBUTING.md",
            ROOT / "CREDITS.md",
            ROOT / "formal" / "README.md",
            ROOT / "docs" / "ARCHITECTURE.md",
            ROOT / "docs" / "ATTACK_LADDER.md",
            ROOT / "docs" / "TABLES.md",
            ROOT / "docs" / "UNBROKEN_SOTA.md",
            ROOT / "docs" / "REPO_AUDIT_REPORT.md",
            *(ROOT / "solvers" / s / "README.md" for s in self.EXPECTED_SOLVER_READMES),
        ]
        self.assertEqual(len(self.EXPECTED_SOLVER_READMES), 24)
        for path in required:
            self.assertTrue(path.is_file(), f"Missing doc: {path.relative_to(ROOT)}")
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertTrue(lines and lines[0].startswith("# "), f"Missing H1 header in {path}")
            # Verify plain-language opener prose appears before any code fence or table
            prose = []
            for ln in lines[1:]:
                s = ln.strip()
                if not s:
                    if prose:
                        break
                    continue
                if s.startswith(("```", "|", "##")):
                    break
                prose.append(s)
            opener = " ".join(prose)
            self.assertGreater(len(opener), 60, f"Opener too short/missing in {path.relative_to(ROOT)}")

    def test_lint_docs_zero_broken_links(self):
        rc = toolkit.cmd_lint_docs(None)
        self.assertEqual(rc, 0)

    def test_curves_json_47_curves_and_eccp131_excluded(self):
        self.assertEqual(toolkit.cmd_verify_curves(None), 0)
        cat = json.loads((ROOT / "docs" / "curves.json").read_text(encoding="utf-8"))
        self.assertEqual(cat["snapshot_date"], "2027-01-01")
        curves = {c["id"]: c for c in cat["curves"]}
        self.assertEqual(len(curves), 47)
        self.assertEqual(curves["char3-163"]["best_live_at"], "15.56s (jgajek)")
        self.assertEqual(curves["eccp-109"]["status"], "broken")
        self.assertIn("50m 09s", curves["eccp-109"]["best_live_at"])
        self.assertEqual(curves["eccp-131"]["status"], "unbroken")
        self.assertIn("EXCLUDED", curves["eccp-131"]["table_note"].upper())
        self.assertIsNone(curves["p256"]["solver_dir"])

    def test_credits_md_completeness(self):
        credits_txt = (ROOT / "CREDITS.md").read_text(encoding="utf-8")
        required_mentions = [
            "grittygrease", "drand", "gnark-crypto", "go-libp2p",
            "Gunnar Evermann", "gevermann", "jok2000", "Claude", "Gemini", "dependabot[bot]",
            "Brian Strauch", "DrWhax", "jgajek", "nate-santos",
            "Raullen Chai", "Xinxin Fan", "MachineFi Labs",
            "Juho Hanhimäki", "Oli Freuler", "Gautam Botrel",
            "hellkama_eu", "lockbox", "zkgbo", "mjos", "Hatted_Magi", "rossng", "MAXSIM",
            "kyleaskine/cuda-sieve", "gchilders/msieve_nfsathome", "doublegate/cado-nfs-modern", "CUDA-MPQS",
            "Pollard", "van Oorschot", "Bernstein", "Tanja Lange", "Pornin",
            "Gallant", "Lambert", "Vanstone", "de Weger", "Cohen",
            "Kim", "Barbulescu", "Guillevic", "Schirokauer", "Gaudry", "Joux", "Thomé",
            "Haetham Al Aswad", "Pierrot", "Zhu", "Robinson", "Chris Monico",
            "Franke", "Kleinjung", "2026/3450", "2009/389", "2212.04999",
            "Wiedemann", "Coppersmith", "Tonelli", "Shanks", "Cantor", "Zassenhaus", "Lenstra", "Lovász", "RFC 9380",
        ]
        missing = [m for m in required_mentions if m not in credits_txt]
        self.assertEqual(missing, [], f"Missing credits in CREDITS.md: {missing}")

    def test_gate2_doc_url_flag_and_opener_order_fixes(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("datasets/gevermann/ecdlp-live-toolkit", readme)
        self.assertIn("https://huggingface.co/datasets/gevermann/ecdlp-live-tables", readme)
        self.assertIn("33 markdown docs", readme)

        tables = (ROOT / "docs" / "TABLES.md").read_text(encoding="utf-8")
        self.assertIn("hitwatch109", tables)
        self.assertIn("dpserver109 serve <params> <Qx> <Qy> --seed <S> --dpb <B> --dir <dp_dir> --cap <LOG2SLOTS> --allow-table-mode --allow-multi-seed", tables)
        for line in tables.splitlines():
            if "hitwatch109" in line:
                self.assertNotIn("--allow-table-mode", line)
                self.assertNotIn("--allow-multi-seed", line)

        for rel, marker in (
            ("docs/REPO_AUDIT_REPORT.md", "Post-Overhaul Resolution Header"),
            ("solvers/bn128/README.md", "Deprecation / Lineage Note"),
        ):
            txt = (ROOT / rel).read_text(encoding="utf-8")
            marker_idx = txt.index(marker)
            jargon_idx = min(
                i for i in (txt.find("Quick Terms"), txt.find("Jargon Guide")) if i >= 0
            )
            self.assertLess(jargon_idx, marker_idx, f"{rel} defines jargon after {marker}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
