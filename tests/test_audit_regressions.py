#!/usr/bin/env python3
"""Cross-cutting audit regression tests (M1-M6 reproducers & contracts).

Pure Python 3.9+ stdlib unittest (zero pip dependencies).
"""
import io
import json
import math
from pathlib import Path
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
import filter_ss384  # noqa: E402
import filter_ss_k2  # noqa: E402
import merge_mnt6_159  # noqa: E402
import mnt4_298_algebra  # noqa: E402
import solve_cp3  # noqa: E402
import solve_ss128  # noqa: E402
import solve_ss_k2  # noqa: E402
import ss128_algebra  # noqa: E402
import ss_k2_curves  # noqa: E402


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
        self.assertEqual(set(batched.keys()), set(derive_q.CURVES.keys()))
        for cid in derive_q.CURVES:
            self.assertEqual(batched[cid], derive_q.derive_q(cid, rnd, sig, check=True), cid)

    def test_ecdlp_curve_on_curve_infinity(self):
        for cid in ecdlp.CURVES:
            self.assertTrue(ecdlp.Curve(cid).on_curve(None), cid)


class TestSmallPreRegressions(unittest.TestCase):
    def test_pre_c_bits36_selftest_in_tmpdir(self):
        pre_c = ROOT / "solvers" / "small" / "pre.c"
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "pre36"
            comp = subprocess.run(
                ["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-DBITS=36", str(pre_c), "-lpthread", "-o", str(exe)],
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
