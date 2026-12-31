#!/usr/bin/env python3
"""Unit tests for MNT6-124 mmap_descent CPU/C++/convert_table/Python hardening.

Zero downloaded table data required; runs entirely in temporary directories.
"""
from __future__ import annotations

import ctypes
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import descent_engine as de
import mnt6_algebra as m6
import solve_mnt6 as s6

MAGIC_COLMAP = 0x434D4150
MAGIC_VLOGS = 0x564C4F47
LIB_EXT = ".dylib" if sys.platform == "darwin" else ".so"
LIB_PATH = HERE / f"libdescent_mnt6{LIB_EXT}"
CONV_PATH = HERE / "convert_table"


def _write_ht(path: Path, n_slots: int, n_known: int = 0, version: int = 1, n_sm: int = 3,
              r_val: int = m6.R, magic: bytes = b"MNT6HT01", sm_vlogs=(1, 2, 3),
              fill_slots: bytes | None = None, extra_trunc: int = 0) -> Path:
    r_lo = r_val & ((1 << 64) - 1)
    r_hi = r_val >> 64
    hdr = bytearray(4096)
    hdr[0:8] = magic
    struct.pack_into(
        "<IIQQIIIIQQ", hdr, 8,
        version, n_sm, n_known, n_slots,
        n_known, 0, 100, 0, r_lo, r_hi,
    )
    sm6 = []
    for v in sm_vlogs:
        sm6.append(v & ((1 << 64) - 1))
        sm6.append(v >> 64)
    struct.pack_into("<6Q", hdr, 64, *sm6)
    body = fill_slots if fill_slots is not None else bytes(n_slots * 32)
    if extra_trunc > 0:
        body = body[:-extra_trunc]
    path.write_bytes(bytes(hdr) + body)
    return path


def _write_raw_inputs(d: Path, cols: list[tuple[int, int, int, int]],
                      known: list[int], vlogs: list[int],
                      col_magic: int = MAGIC_COLMAP, vlog_magic: int = MAGIC_VLOGS,
                      n_known_hdr: int | None = None) -> None:
    tot = len(cols)
    with open(d / "col_map.bin", "wb") as fc:
        fc.write(struct.pack("<4I", col_magic, tot, 3, 0))
        for ell, ra, rz, side in cols:
            fc.write(struct.pack("<IIIB3x", ell, ra, rz, side))
    nk = sum(known) if n_known_hdr is None else n_known_hdr
    with open(d / "vlogs.bin", "wb") as fv:
        fv.write(struct.pack("<4I", vlog_magic, tot, 3, nk))
        fv.write(struct.pack("<6Q", 1, 0, 2, 0, 3, 0))
        fv.write(bytes(known))
        for v in vlogs:
            fv.write(struct.pack("<2Q", v & ((1 << 64) - 1), v >> 64))


class TestConvertTable(unittest.TestCase):
    def setUp(self):
        if not CONV_PATH.exists():
            self.skipTest(f"Missing {CONV_PATH}; run make -C solvers/mnt6_124/mmap_descent convert_table")
        self.tmp = tempfile.TemporaryDirectory(prefix="mnt6_conv_test_")
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _run_conv(self, out_path: Path):
        return subprocess.run(
            [str(CONV_PATH), "--dir", str(self.dir), "--out", str(out_path)],
            capture_output=True, text=True, check=False,
        )

    def test_valid_minimal_and_load(self):
        out = self.dir / "out.bin"
        _write_raw_inputs(self.dir, [(29, 1, 2, 0), (43, 3, 4, 1)], [1, 1], [11, 22])
        r = self._run_conv(out)
        self.assertEqual(r.returncode, 0, r.stderr)
        with s6.MmapFBTable(out) as tbl:
            self.assertEqual(tbl.n_known, 2)
            self.assertEqual(tbl.lookup_canonical(0, 29, 1, 2), 11)
            self.assertEqual(tbl.lookup_canonical(1, 43, 3, 4), 22)
        self.assertEqual(list(self.dir.glob("*.tmp")), [])

    def test_rejects_bad_magic(self):
        out = self.dir / "out.bin"
        _write_raw_inputs(self.dir, [(29, 1, 2, 0)], [1], [11], col_magic=0xDEADBEEF)
        self.assertNotEqual(self._run_conv(out).returncode, 0)
        self.assertFalse(out.exists())

    def test_rejects_bad_vlogs_magic(self):
        out = self.dir / "out.bin"
        _write_raw_inputs(self.dir, [(29, 1, 2, 0)], [1], [11], vlog_magic=0xDEADBEEF)
        self.assertNotEqual(self._run_conv(out).returncode, 0)
        self.assertFalse(out.exists())

    def test_rejects_tot_and_nsm_mismatch(self):
        out = self.dir / "out.bin"
        _write_raw_inputs(self.dir, [(29, 1, 2, 0), (43, 3, 4, 1)], [1, 1], [11, 22])
        with open(self.dir / "vlogs.bin", "r+b") as fv:
            fv.seek(4)
            fv.write(struct.pack("<I", 1))
        self.assertNotEqual(self._run_conv(out).returncode, 0)
        with open(self.dir / "vlogs.bin", "r+b") as fv:
            fv.seek(4)
            fv.write(struct.pack("<2I", 2, 2))
        self.assertNotEqual(self._run_conv(out).returncode, 0)

    def test_rejects_bad_n_known_hdr(self):
        out = self.dir / "out.bin"
        for nk in (0, 2):
            _write_raw_inputs(self.dir, [(29, 1, 2, 0)], [1], [11], n_known_hdr=nk)
            self.assertNotEqual(self._run_conv(out).returncode, 0, f"n_known_hdr={nk}")

    def test_rejects_dup_conflict(self):
        out = self.dir / "out.bin"
        _write_raw_inputs(self.dir, [(29, 1, 2, 0), (29, 1, 2, 0)], [1, 1], [11, 12])
        self.assertNotEqual(self._run_conv(out).returncode, 0)

    def test_rejects_invalid_side(self):
        out = self.dir / "out.bin"
        _write_raw_inputs(self.dir, [(29, 1, 2, 2)], [1], [11])
        self.assertNotEqual(self._run_conv(out).returncode, 0)

    def test_rejects_table_full(self):
        out = self.dir / "out.bin"
        # n_known_hdr=1 -> target=2 -> n_slots=2; 2 unique entries makes table 100% full
        _write_raw_inputs(self.dir, [(29, 1, 2, 0), (43, 3, 4, 1)], [1, 1], [11, 22], n_known_hdr=1)
        self.assertNotEqual(self._run_conv(out).returncode, 0)

    def test_rejects_ell_zero_sentinel(self):
        out = self.dir / "out.bin"
        _write_raw_inputs(self.dir, [(0, 1, 2, 0)], [1], [11])
        self.assertNotEqual(self._run_conv(out).returncode, 0)
        self.assertFalse(out.exists())

    def test_rejects_zero_inserted(self):
        out = self.dir / "out.bin"
        _write_raw_inputs(self.dir, [(29, 1, 2, 0)], [0], [0], n_known_hdr=1)
        self.assertNotEqual(self._run_conv(out).returncode, 0)
        self.assertFalse(out.exists())


class TestDescentLibHardening(unittest.TestCase):
    def setUp(self):
        if not LIB_PATH.exists():
            self.skipTest(f"Missing {LIB_PATH}; run make -C solvers/mnt6_124/mmap_descent")
        self.tmp = tempfile.TemporaryDirectory(prefix="mnt6_lib_test_")
        self.dir = Path(self.tmp.name)
        self.lib = ctypes.CDLL(str(LIB_PATH))
        self.lib.mnt6_fb_open.argtypes = [ctypes.c_char_p]
        self.lib.mnt6_fb_open.restype = ctypes.c_int
        self.lib.mnt6_fb_close.argtypes = []
        self.lib.mnt6_fb_close.restype = None
        self.lib.mnt6_fb_add_extra.argtypes = [ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        self.lib.mnt6_fb_add_extra.restype = None
        self.lib.mnt6_factor_str.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        self.lib.mnt6_factor_str.restype = ctypes.c_int
        self.lib.mnt6_stage5b_search.argtypes = [
            ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
        ]
        self.lib.mnt6_stage5b_search.restype = ctypes.c_int
        self.lib.mnt6_stage5a_kf_shortball_batch.argtypes = [
            ctypes.c_char_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int64), ctypes.c_char_p, ctypes.c_int,
        ]
        self.lib.mnt6_stage5a_kf_shortball_batch.restype = ctypes.c_int

    def tearDown(self):
        self.lib.mnt6_fb_close()
        self.tmp.cleanup()

    def test_fb_open_validation_and_failed_reopen(self):
        good = _write_ht(self.dir / "good.bin", n_slots=4, n_known=0)
        self.assertEqual(self.lib.mnt6_fb_open(str(good).encode()), 0)

        self.assertLess(self.lib.mnt6_fb_open(None), 0)
        bad_cases = [
            _write_ht(self.dir / "bad_ver.bin", n_slots=4, version=2),
            _write_ht(self.dir / "bad_nsm.bin", n_slots=4, n_sm=2),
            _write_ht(self.dir / "zero_slots.bin", n_slots=0),
            _write_ht(self.dir / "non_pow2.bin", n_slots=3),
            _write_ht(self.dir / "full.bin", n_slots=4, n_known=4),
            _write_ht(self.dir / "trunc.bin", n_slots=4, extra_trunc=32),
            _write_ht(self.dir / "bad_r.bin", n_slots=4, r_val=m6.R + 1),
            _write_ht(self.dir / "trailing.bin", n_slots=4, fill_slots=bytes(5 * 32)),
        ]
        for p in bad_cases:
            self.assertLess(self.lib.mnt6_fb_open(str(p).encode()), 0, p.name)
        # Reopen good after repeated failures and run factor_str to verify clean state
        self.assertEqual(self.lib.mnt6_fb_open(str(good).encode()), 0)
        self.lib.mnt6_fb_add_extra(0, 0, 1, 2)  # must not divide by zero

    def test_factor_str_and_invalid_c_abi_args(self):
        buf = ctypes.create_string_buffer(256)
        self.assertLess(self.lib.mnt6_factor_str(None, 40, 1000, buf, 256), 0)
        self.assertLess(self.lib.mnt6_factor_str(b"15", 40, 1000, None, 256), 0)
        self.assertLess(self.lib.mnt6_factor_str(b"15", 40, 1000, buf, 0), 0)
        self.assertEqual(self.lib.mnt6_factor_str(b"1000003", 40, 1000, buf, 256), 1)
        self.assertEqual(buf.value.decode(), "1000003:1")

        b_arr = (ctypes.c_int64 * 36)()
        h_arr = (ctypes.c_int * 6)(-1, 1, 1, 1, 1, 1)
        out_ab = (ctypes.c_int64 * 6)()
        out_nm = (ctypes.c_int * 1)()
        out_mm = (ctypes.c_uint64 * 1)()
        self.assertLess(self.lib.mnt6_stage5b_search(2, 29, 0, b_arr, (ctypes.c_int * 6)(), 10, 10, 32, 32, 1, 1, 1, 100, out_ab, out_nm, out_mm), 0)
        self.assertLess(self.lib.mnt6_stage5b_search(0, 0, 0, b_arr, (ctypes.c_int * 6)(), 10, 10, 32, 32, 1, 1, 1, 100, out_ab, out_nm, out_mm), 0)
        self.assertLess(self.lib.mnt6_stage5b_search(0, 29, 0, b_arr, h_arr, 10, 10, 32, 32, 1, 1, 1, 100, out_ab, out_nm, out_mm), 0)
        self.assertLess(self.lib.mnt6_stage5b_search(0, 29, 0, b_arr, (ctypes.c_int * 6)(), 10, 10, 32, 32, 1, -1, 1, 100, out_ab, out_nm, out_mm), 0)

        out_idx = ctypes.c_int(-1)
        out_u = (ctypes.c_int64 * 12)()
        self.assertLess(self.lib.mnt6_stage5a_kf_shortball_batch(b"", -5, 200, 60, 4000, 2, 1, ctypes.byref(out_idx), out_u, buf, 256), 0)
        self.assertLess(self.lib.mnt6_stage5a_kf_shortball_batch(None, 0, 200, 60, 4000, 2, 1, ctypes.byref(out_idx), out_u, buf, 256), 0)


class TestMontEcmHeader(unittest.TestCase):
    def test_mont_ecm_bounds_and_m0_1(self):
        if not LIB_PATH.exists():
            self.skipTest("GMP / C++ build not present")
        with tempfile.TemporaryDirectory(prefix="mnt6_mont_test_") as td:
            src = Path(td) / "t.cpp"
            exe = Path(td) / "t"
            src.write_text(
                '#include <cassert>\n'
                '#include <vector>\n'
                '#include "mont_ecm.hpp"\n'
                'int main() {\n'
                '  std::vector<mont_ecm::u32> primes = {2,3,5,7,11,13,17,19,23,29,31,37,41,43,47};\n'
                '  mpz_t n, out; mpz_init(n); mpz_init(out);\n'
                '  mpz_set_ui(n, 1000003ULL * 1000033ULL);\n'
                '  mont_ecm::Mont<2> M;\n'
                '  assert(M.init(n));\n'
                '  mpz_set_ui(n, 1); assert(!M.init(n));\n'
                '  mpz_set_ui(n, 12); assert(!M.init(n));\n'
                '  mpz_set_si(n, -15); assert(!M.init(n));\n'
                '  mpz_ui_pow_ui(n, 2, 400); mpz_add_ui(n, n, 1);\n'
                '  assert(!mont_ecm::brent_rho_dispatch(out, n, 100));\n'
                '  assert(!mont_ecm::ecm_mont_dispatch(out, n, 200, 1000, 1, 0, primes));\n'
                '  mpz_set_ui(n, 1000003ULL * 1000033ULL);\n'
                '  bool hit = mont_ecm::ecm_mont_t<2>(out, n, 100, 250, 32, -5, primes);\n'
                '  assert(hit && mpz_cmp_ui(out, 1) > 0 && mpz_cmp(out, n) < 0 && mpz_divisible_p(n, out));\n'
                '  mpz_clear(n); mpz_clear(out);\n'
                '  return 0;\n'
                '}\n'
            )
            inc_gmp = []
            for p in ("/opt/homebrew/include", "/usr/local/include"):
                if Path(p, "gmp.h").exists():
                    inc_gmp = [f"-I{p}", f"-L{p.replace('/include', '/lib')}"]
                    break
            r = subprocess.run(
                ["c++", "-O2", "-std=c++20", "-Wall", "-Wextra", f"-I{HERE}", *inc_gmp, str(src), "-lgmp", "-o", str(exe)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            r2 = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
            self.assertEqual(r2.returncode, 0, r2.stderr)


class TestPythonCoreHardening(unittest.TestCase):
    def test_mmap_table_rejects_bad_headers_and_reduces_sm(self):
        with tempfile.TemporaryDirectory(prefix="mnt6_tbl_py_") as td:
            d = Path(td)
            for name, kwargs in [
                ("zero.bin", dict(n_slots=0)),
                ("nsm.bin", dict(n_slots=4, n_sm=2)),
                ("full.bin", dict(n_slots=4, n_known=4)),
            ]:
                p = _write_ht(d / name, **kwargs)
                with self.assertRaises(ValueError, msg=name):
                    s6.MmapFBTable(p)
            p_ok = _write_ht(d / "ok.bin", n_slots=4, n_known=0, sm_vlogs=(m6.R + 5, 2, 3))
            with s6.MmapFBTable(p_ok) as tbl:
                self.assertEqual(tbl.sm_vlogs[0], 5)

    def test_lookup_canonical_full_corrupt_table_terminates(self):
        with tempfile.TemporaryDirectory(prefix="mnt6_tbl_full_") as td:
            slot = struct.pack("<IIIIQQ", 29, 1, 2, 0, 11, 0)
            p = _write_ht(Path(td) / "corrupt_full.bin", n_slots=4, n_known=0, fill_slots=slot * 4)
            with s6.MmapFBTable(p) as tbl:
                self.assertIsNone(tbl.lookup_canonical(0, 43, 3, 4))

    def test_factor_elem_ideals_exact_exp2_returns_none_not_nameerror(self):
        # p=29 (1 mod 7, 1 mod 4), side=1, exp=2 with a,b not divisible by p -> tot_v=0 != exp
        # Previously crashed with NameError on undefined rs/ws/u.
        res = de.factor_elem_ideals_exact(1, (1, 0, 0), (0, 0, 0), [(29, 2)])
        self.assertIsNone(res)

    def test_factor_deg3_f_ideals_rejects_p43_conjugate_quadratic(self):
        # 43 % 7 == 1, 43 % 4 == 3, (17/43) == 1 -> swapped conjugate quadratic factors (not vlog 0)
        self.assertEqual(pow(17, 21, 43), 1)
        res = de.factor_deg3_f_ideals([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [(43, 1)])
        self.assertIsNone(res)

    def test_parse_cands_skips_zero_norm(self):
        s = de.DescentSolver.__new__(de.DescentSolver)
        s.dlib = mock.Mock()
        s.get_vlog = lambda k: None
        with mock.patch.object(de.m6, "eval_norms", return_value=(0, 29)):
            out = s._parse_cands_for_ideal((0, 29, 1, 2), 0, 29, 32, 32, 1, [((0, 0, 0), (0, 0, 0), 0, 0)], None)
        self.assertEqual(out, [])

    def test_put_vlog_bare_filename_and_empty_env_vars(self):
        old_cwd = os.getcwd()
        with tempfile.TemporaryDirectory(prefix="mnt6_cache_bare_") as td:
            try:
                os.chdir(td)
                s = de.DescentSolver.__new__(de.DescentSolver)
                s._lock = threading.RLock()
                s.extra_logs = {}
                s._pool5b = None
                s.dlib = mock.Mock()
                s.verbose = False
                s.cache_path = "cache.json"
                s.put_vlog((0, 29, 1, 2), 123)
                data = json.loads(Path(td, "cache.json").read_text())
                self.assertEqual(data["0,29,1,2"], hex(123))
            finally:
                os.chdir(old_cwd)

        s2 = de.DescentSolver.__new__(de.DescentSolver)
        s2.verbose = False
        s2.find_initial_split = mock.Mock(side_effect=RuntimeError("no split"))
        with mock.patch.dict(os.environ, {"MNT6_MAX_SPLITS": "", "MNT6_WINDOW_S": ""}, clear=False):
            with self.assertRaises(RuntimeError):
                s2.log_gt(None, max_split_attempts=1)

        # MNT6_WINDOW_S="" must fall back to FAILSAFE_S instead of 5400.0
        seen_to = []
        s3 = de.DescentSolver.__new__(de.DescentSolver)
        s3.verbose = False
        s3._pool5b = None
        s3.get_vlog = lambda k: None
        s3.log_t_g = 0
        s3.find_initial_split = mock.Mock(return_value=(0, [1] + [0] * 11, [(29, 1)], [(29, 1, 1, 0, 1)]))
        s3._log_kf_deg3_u = mock.Mock(side_effect=lambda uv, ideals, timeout_s=None, stagnation_timeout_s=None: (seen_to.append(timeout_s) or 0))
        with mock.patch.dict(os.environ, {"MNT6_WINDOW_S": "", "FAILSAFE_S": "12", "MNT6_5B_ATTEMPT_TIMEOUT_S": ""}, clear=False):
            self.assertEqual(s3.log_gt(None, max_split_attempts=1), 0)
        self.assertEqual(len(seen_to), 1)
        self.assertIsNotNone(seen_to[0])
        self.assertLessEqual(seen_to[0], 12.1)

        # MNT6_5B_ATTEMPT_TIMEOUT_S="" must not crash _log_kf_deg3_u(..., timeout_s=None)
        s4 = de.DescentSolver.__new__(de.DescentSolver)
        s4.verbose = False
        s4._pool5b = None
        s4.stats = {"t_5c": 0.0}
        s4.tbl = mock.Mock(sm_vlogs=(0, 0, 0))
        calls = [0]
        def fake_get_vlog(k):
            calls[0] += 1
            return None if calls[0] == 1 else 7
        s4.get_vlog = fake_get_vlog
        s4.descend_ideal = mock.Mock(return_value=7)
        with mock.patch.dict(os.environ, {"MNT6_5B_ATTEMPT_TIMEOUT_S": ""}, clear=False):
            s4._log_kf_deg3_u([1] + [0] * 11, [(29, 1, 1, 0, 1)], timeout_s=None)
        s4.descend_ideal.assert_called_once()

        # STAGE5B_CLUSTER="" must fall back to MNT6_CLUSTER_5B="1"
        with tempfile.TemporaryDirectory(prefix="mnt6_c5b_env_") as td:
            cpath = str(Path(td) / "cache.json")
            with mock.patch.dict(os.environ, {"STAGE5B_CLUSTER": "", "MNT6_CLUSTER_5B": "1", "MNT6_5B_WORKERS": ""}, clear=False):
                s5 = de.DescentSolver(mock.Mock(), mock.Mock(has_cuda=False), n_threads=1, verbose=False, cache_path=cpath, cluster_stage5a=False)
                try:
                    self.assertTrue(s5.cluster_stage5b)
                finally:
                    s5.close()

    def test_cmd_serve_framing_and_cluster_5a_env(self):
        with tempfile.TemporaryDirectory(prefix="mnt6_serve_test_") as td:
            tbl_p = _write_ht(Path(td) / "tbl.bin", n_slots=4, n_known=0)
            fake_out = io.StringIO()
            fake_err = io.StringIO()
            fake_in = io.StringIO(
                "PING\n"
                "LOOKUP 0 29 1 2\n"
                "LOOKUP bad 29 1 2\n"
                "SM x 0 0 0 0 0\n"
                f"{m6.GX:x} {m6.GY:x}\n"
                "QUIT\n"
            )
            fake_solver = mock.Mock()
            fake_solver.p_twist = None
            fake_solver.get_vlog.return_value = 0xAB
            fake_solver.solve_point.side_effect = RuntimeError("line1\nline2")
            fake_dlib = mock.Mock()

            captured_c5a = []

            def fake_solver_ctor(*args, **kwargs):
                captured_c5a.append(kwargs.get("cluster_stage5a"))
                return fake_solver

            with (
                mock.patch.object(sys, "stdin", fake_in),
                mock.patch.object(sys, "stdout", fake_out),
                mock.patch.object(sys, "stderr", fake_err),
                mock.patch.dict(os.environ, {"MNT6_DEBUG": "1"}, clear=False),
                mock.patch.object(de, "DescentLib", return_value=fake_dlib),
                mock.patch.object(de, "DescentSolver", side_effect=fake_solver_ctor),
            ):
                s6.cmd_serve(str(tbl_p))

            lines = fake_out.getvalue().splitlines()
            self.assertEqual(lines[0], "ready")
            self.assertEqual(lines[1], "PONG")
            # Non-canonical LOOKUP uses canon_orbit_c6 phase multiplier
            _, j_pos = m6.canon_orbit_c6(0, 29, 1, 2)
            self.assertEqual(lines[2], f"{(m6.W6_POW[j_pos] * 0xAB) % m6.R:x}")
            self.assertTrue(lines[3].startswith("ERR "))
            self.assertTrue(lines[4].startswith("ERR "))
            self.assertEqual(lines[5], "ERR line1 line2")
            self.assertEqual(len(lines), 6)
            self.assertIsNone(captured_c5a[0])

            # Verify CLI serve does not override MNT6_CLUSTER_5A=1 with False
            seen = []
            def fake_cmd_serve(*args, **kwargs):
                seen.append(kwargs.get("cluster_5a"))
            with (
                mock.patch.object(sys, "argv", ["solve_mnt6.py", "serve", "--table", str(tbl_p)]),
                mock.patch.object(s6, "cmd_serve", side_effect=fake_cmd_serve),
            ):
                s6.main()
            self.assertEqual(seen, [None])


if __name__ == "__main__":
    unittest.main(verbosity=2)
