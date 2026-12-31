#!/usr/bin/env python3
"""Targeted CUDA C-ABI validation tests for solvers/mnt6_124/mmap_descent.

Skips cleanly when built without CUDA or when no GPU is available.
"""
from __future__ import annotations

import ctypes
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIB_EXT = ".dylib" if sys.platform == "darwin" else ".so"
LIB_PATH = HERE / f"libdescent_mnt6{LIB_EXT}"


class ProjIdealGPU(ctypes.Structure):
    _fields_ = [
        ("ell", ctypes.c_uint32),
        ("magic", ctypes.c_uint32),
        ("logw", ctypes.c_uint32),
        ("st1", ctypes.c_uint32),
        ("st2", ctypes.c_uint32),
        ("st3", ctypes.c_uint32),
        ("st4", ctypes.c_uint32),
        ("st5", ctypes.c_uint32),
    ]


class Outer4GPU(ctypes.Structure):
    _fields_ = [
        ("c2", ctypes.c_int16),
        ("c3", ctypes.c_int16),
        ("c4", ctypes.c_int16),
        ("c5", ctypes.c_int16),
    ]


class Surv6DGPU(ctypes.Structure):
    _fields_ = [
        ("c0", ctypes.c_int16),
        ("c1", ctypes.c_int16),
        ("c2", ctypes.c_int16),
        ("c3", ctypes.c_int16),
        ("c4", ctypes.c_int16),
        ("c5", ctypes.c_int16),
        ("sg", ctypes.c_uint16),
        ("sf", ctypes.c_uint16),
    ]


class TestCudaHardening(unittest.TestCase):
    def setUp(self):
        if not LIB_PATH.exists():
            self.skipTest(f"Missing {LIB_PATH}")
        self.lib = ctypes.CDLL(str(LIB_PATH))
        if not hasattr(self.lib, "mnt6_cuda_available"):
            self.skipTest("Library built without CUDA")
        self.lib.mnt6_cuda_available.argtypes = []
        self.lib.mnt6_cuda_available.restype = ctypes.c_int
        if not self.lib.mnt6_cuda_available():
            self.skipTest("No CUDA device available")

        self.lib.mnt6_cuda_stage5b_sieve.argtypes = [
            ctypes.POINTER(ProjIdealGPU), ctypes.c_int,
            ctypes.POINTER(ProjIdealGPU), ctypes.c_int,
            ctypes.POINTER(Outer4GPU), ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(Surv6DGPU), ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        self.lib.mnt6_cuda_stage5b_sieve.restype = ctypes.c_int

        self.lib.mnt6_cuda_stage2_filter_device.argtypes = [
            ctypes.POINTER(Surv6DGPU), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(Surv6DGPU), ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ]
        self.lib.mnt6_cuda_stage2_filter_device.restype = ctypes.c_int

        self.lib.mnt6_cuda_stage5b_sieve_and_filter.argtypes = [
            ctypes.POINTER(ProjIdealGPU), ctypes.c_int,
            ctypes.POINTER(ProjIdealGPU), ctypes.c_int,
            ctypes.POINTER(Outer4GPU), ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(Surv6DGPU), ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ]
        self.lib.mnt6_cuda_stage5b_sieve_and_filter.restype = ctypes.c_int

    def test_sieve_zeroes_raw_on_early_return_and_validates_args(self):
        raw = ctypes.c_uint32(0xDEADBEEF)
        outers = (Outer4GPU * 1)()
        out = (Surv6DGPU * 4)()
        basis = (ctypes.c_int64 * 36)()
        nf = ctypes.c_uint32(123)
        ng = ctypes.c_uint32(456)

        # Early return zeroes *out_total_raw
        rc = self.lib.mnt6_cuda_stage5b_sieve(None, 0, None, 0, outers, 0, 2, 2, 1, 0, 0, out, 4, ctypes.byref(raw))
        self.assertEqual(rc, 0)
        self.assertEqual(raw.value, 0)

        # Negative / oversized dimensions and null pointers rejected with -3
        self.assertEqual(self.lib.mnt6_cuda_stage5b_sieve(None, 0, None, 0, outers, -1, 2, 2, 1, 0, 0, out, 4, ctypes.byref(raw)), -3)
        self.assertEqual(self.lib.mnt6_cuda_stage5b_sieve(None, 0, None, 0, outers, 1, 2, 2, 1, 0, 0, out, -1, ctypes.byref(raw)), -3)
        self.assertEqual(self.lib.mnt6_cuda_stage5b_sieve(None, -1, None, 0, outers, 1, 2, 2, 1, 0, 0, out, 4, ctypes.byref(raw)), -3)
        self.assertEqual(self.lib.mnt6_cuda_stage5b_sieve(None, 0, None, -1, outers, 1, 2, 2, 1, 0, 0, out, 4, ctypes.byref(raw)), -3)
        self.assertEqual(self.lib.mnt6_cuda_stage5b_sieve(None, 1, None, 0, outers, 1, 2, 2, 1, 0, 0, out, 4, ctypes.byref(raw)), -3)
        self.assertEqual(self.lib.mnt6_cuda_stage5b_sieve(None, 0, None, 1, outers, 1, 2, 2, 1, 0, 0, out, 4, ctypes.byref(raw)), -3)
        self.assertEqual(self.lib.mnt6_cuda_stage5b_sieve(None, 0, None, 0, outers, 1, -1, 2, 1, 0, 0, out, 4, ctypes.byref(raw)), -3)
        self.assertEqual(self.lib.mnt6_cuda_stage5b_sieve(None, 0, None, 0, outers, 1, 7000, 2, 1, 0, 0, out, 4, ctypes.byref(raw)), -3)
        self.assertEqual(self.lib.mnt6_cuda_stage5b_sieve(None, 0, None, 0, outers, 1, 6144, 0, 1, 0, 0, out, 4, ctypes.byref(raw)), -3)
        self.assertEqual(self.lib.mnt6_cuda_stage5b_sieve(None, 0, None, 0, outers, 1, 200, 200, 1, 0, 0, out, 4, ctypes.byref(raw)), -3)
        self.assertEqual(self.lib.mnt6_cuda_stage5b_sieve(None, 0, None, 0, outers, 1, 2, 2, -1, 0, 0, out, 4, ctypes.byref(raw)), -3)
        self.assertEqual(self.lib.mnt6_cuda_stage5b_sieve(None, 0, None, 0, None, 1, 2, 2, 1, 0, 0, out, 4, ctypes.byref(raw)), -3)
        self.assertEqual(self.lib.mnt6_cuda_stage5b_sieve(None, 0, None, 0, outers, 1, 2, 2, 1, 0, 0, None, 4, ctypes.byref(raw)), -3)

        # Fused sieve+filter validates negative counts, q_side, max_p_*_bits, and null pointers while zeroing counters
        raw.value = 99; nf.value = 88; ng.value = 77
        self.assertEqual(self.lib.mnt6_cuda_stage5b_sieve_and_filter(None, 0, None, 0, outers, -1, 2, 2, 1, 0, 0, basis, 29, 0, 0, 32, 32, out, 4, ctypes.byref(raw), ctypes.byref(nf), ctypes.byref(ng)), -3)
        self.assertEqual((raw.value, nf.value, ng.value), (0, 0, 0))
        raw.value = 99; nf.value = 88; ng.value = 77
        self.assertEqual(self.lib.mnt6_cuda_stage5b_sieve_and_filter(None, 0, None, 0, outers, 1, 2, 2, 1, 0, 0, basis, 29, 0, 0, 32, 32, out, -1, ctypes.byref(raw), ctypes.byref(nf), ctypes.byref(ng)), -3)
        self.assertEqual((raw.value, nf.value, ng.value), (0, 0, 0))
        raw.value = 99; nf.value = 88; ng.value = 77
        self.assertEqual(self.lib.mnt6_cuda_stage5b_sieve_and_filter(None, 0, None, 0, outers, 1, 2, 2, 70000, 0, 0, basis, 29, 0, 0, 32, 32, out, 4, ctypes.byref(raw), ctypes.byref(nf), ctypes.byref(ng)), -3)
        self.assertEqual((raw.value, nf.value, ng.value), (0, 0, 0))
        self.assertEqual(self.lib.mnt6_cuda_stage5b_sieve_and_filter(None, 0, None, 0, outers, 1, 2, 2, 1, 0, 0, basis, 29, 0, 2, 32, 32, out, 4, ctypes.byref(raw), ctypes.byref(nf), ctypes.byref(ng)), -3)
        self.assertEqual(self.lib.mnt6_cuda_stage5b_sieve_and_filter(None, 0, None, 0, outers, 1, 2, 2, 1, 0, 0, basis, 29, 0, 0, -1, 32, out, 4, ctypes.byref(raw), ctypes.byref(nf), ctypes.byref(ng)), -3)
        self.assertEqual(self.lib.mnt6_cuda_stage5b_sieve_and_filter(None, 0, None, 0, outers, 1, 2, 2, 1, 0, 0, None, 29, 0, 0, 32, 32, out, 4, ctypes.byref(raw), ctypes.byref(nf), ctypes.byref(ng)), -3)

        # Stage 2 filter device validates args and zeroes counters
        nf.value = 123
        ng.value = 456
        self.assertEqual(self.lib.mnt6_cuda_stage2_filter_device(None, 0, basis, 29, 0, 0, 32, 32, out, 4, ctypes.byref(nf), ctypes.byref(ng)), 0)
        self.assertEqual(nf.value, 0)
        self.assertEqual(ng.value, 0)
        self.assertEqual(self.lib.mnt6_cuda_stage2_filter_device(None, 1, basis, 29, 0, 0, 32, 32, out, -1, ctypes.byref(nf), ctypes.byref(ng)), -3)
        self.assertEqual(self.lib.mnt6_cuda_stage2_filter_device(None, 1, basis, 29, 0, 2, 32, 32, out, 4, ctypes.byref(nf), ctypes.byref(ng)), -3)
        self.assertEqual(self.lib.mnt6_cuda_stage2_filter_device(None, 1, basis, 29, 0, 0, -1, 32, out, 4, ctypes.byref(nf), ctypes.byref(ng)), -3)
        self.assertEqual(self.lib.mnt6_cuda_stage2_filter_device(None, 1, basis, 29, 0, 0, 32, 1001, out, 4, ctypes.byref(nf), ctypes.byref(ng)), -3)
        self.assertEqual(self.lib.mnt6_cuda_stage2_filter_device(None, 1, basis, 29, 0, 0, 32, 32, out, 4, ctypes.byref(nf), ctypes.byref(ng)), -3)
        self.assertEqual(self.lib.mnt6_cuda_stage2_filter_device(out, 1, None, 29, 0, 0, 32, 32, out, 4, ctypes.byref(nf), ctypes.byref(ng)), -3)
        self.assertEqual(self.lib.mnt6_cuda_stage2_filter_device(out, 1, basis, 29, 0, 0, 32, 32, None, 4, ctypes.byref(nf), ctypes.byref(ng)), -3)

    def test_minimal_sieve_and_fused_smoke(self):
        # Empty ideal lists with threshold 0 must cleanly return survivors; max_out=4 tests truncation.
        outers = (Outer4GPU * 1)(Outer4GPU(0, 0, 0, 1))
        out = (Surv6DGPU * 16)()
        raw = ctypes.c_uint32(0)
        rc = self.lib.mnt6_cuda_stage5b_sieve(None, 0, None, 0, outers, 1, 1, 1, 1, 0, 0, out, 16, ctypes.byref(raw))
        self.assertEqual(rc, 9)  # (2*1+1)*(2*1+1) == 9
        self.assertEqual(raw.value, 9)
        rc_trunc = self.lib.mnt6_cuda_stage5b_sieve(None, 0, None, 0, outers, 1, 1, 1, 1, 0, 0, out, 4, ctypes.byref(raw))
        self.assertEqual(rc_trunc, 4)
        self.assertEqual(raw.value, 9)

        # Exercise tg4 > 0 / tf4 > 0 so the kernel actually executes ell<2 skip, st1>=ell wrap,
        # negative num % fallback, >=2^32 num % fallback, and barrett_mod.
        pg = (ProjIdealGPU * 5)(
            ProjIdealGPU(0, 0, 10, 0, 0, 0, 0, 0),
            ProjIdealGPU(1, 0, 10, 0, 0, 0, 0, 0),
            ProjIdealGPU(13, (1 << 32) // 13, 10, 2, 1, 0, 0, 0),
            ProjIdealGPU(0xFFFFFFFB, (1 << 32) // 0xFFFFFFFB, 10, 0xFFFFFFF0, 0, 0, 0, 0xFFFFFFF0),
            ProjIdealGPU(3, (1 << 32) // 3, 10, 10, 0, 0, 0, 0),
        )
        pf = (ProjIdealGPU * 5)(
            ProjIdealGPU(0, 0, 10 << 16, 0, 0, 0, 0, 0),
            ProjIdealGPU(1, 0, 10 << 16, 0, 0, 0, 0, 0),
            ProjIdealGPU(13, (1 << 32) // 13, 10 << 16, 2, 1, 0, 0, 0),
            ProjIdealGPU(0xFFFFFFFB, (1 << 32) // 0xFFFFFFFB, 10 << 16, 0xFFFFFFF0, 0, 0, 0, 0xFFFFFFF0),
            ProjIdealGPU(3, (1 << 32) // 3, 10 << 16, 10, 0, 0, 0, 0),
        )
        outers_neg = (Outer4GPU * 2)(Outer4GPU(0, 0, 0, -10), Outer4GPU(0, 0, 0, 10))
        basis = (ctypes.c_int64 * 36)()
        for j in range(6):
            basis[j * 6 + j] = 1
        nf = ctypes.c_uint32(0)
        ng = ctypes.c_uint32(0)
        # pad=0 with st1=0xFFFFFFF0 and c5=10 exercises both negative and >=2^32 num paths
        rc_f = self.lib.mnt6_cuda_stage5b_sieve_and_filter(
            pg, 5, pf, 5, outers_neg, 2, 1, 1, 0, 1, 1,
            basis, 13, 0, 0, 40, 40, out, 16,
            ctypes.byref(raw), ctypes.byref(nf), ctypes.byref(ng),
        )
        self.assertGreaterEqual(rc_f, 0)
        self.assertGreater(raw.value, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
