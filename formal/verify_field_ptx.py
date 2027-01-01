#!/usr/bin/env python3
"""Python specification model & bit-exact verifier for high-risk PTX arithmetic and solver algebra.

NOTE: This script models the PTX/C++/CUDA algorithms below in Python; it does NOT parse,
compile, or execute `.cu`, `.cuh`, or `.hpp` source files directly (except where noted:
it directly imports and runs Python code from `solvers/ss_k2` and `solvers/ss_128`).

Checks:
  1. Model of solvers/pre96/pre96_field32.cuh (p = 2^96 - 17):
     - Python PTX-carry model of red1_32, fused crandall_fold96 (ov2 | cy), fadd32, fsub32, fmul32
     - Explicit Fold-3 (ov2 == 1) & all-0xFFFFFFFF limb stress
     - Optional Z3 BitVec universal proofs for red1_32, fadd32, and fsub32
       (skipped automatically unless z3-solver is installed; pass --require-z3 to enforce)
  2. Model of solvers/eccp109/src/rho109.cu (4x29b, -DW109_R116):
     - Python excess-borrow model of fused d_mm_sub_p_29 and d_msqr_sub2_p2_29
       on the real eccp109 and secp112r1 primes
  3. Direct Python imports from solvers/ss_128 & solvers/ss_k2:
     - solve_ss128.OneMissTable (legacy 2-tuple & C_2-folded 3-tuple elimination soundness)
     - solve_ss_k2.int_lll_4d (Cohen Alg 2.6.7 incremental Bareiss vs full Gram-Schmidt)
  4. Model of solvers/prime_mid/prime_mid_field.hpp (32-bit limb engines):
     - Crandall-144 (secp144k1, p = 2^144 - 1869): PTX add, sub, canon, fold + ov2==1 stress
     - Solinas-160  (p160, p = 2^160 - 2^31 - 1)   : PTX add, sub, canon, fold + all-0xFFFFFFFF stress
     - Mont-160     (bn-160)                       : 5x32b CIOS mul, u64 bounds + t[5]==1 final-sub stress
     - Solinas-192  (p192, p = 2^192 - 2^64 - 1)   : PTX add, sub, canon, fold + ov==3 + all-0xFFFFFFFF stress
"""
from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "solvers" / "ss_k2"))
sys.path.insert(0, str(ROOT / "solvers" / "ss_128"))

M32 = 0xFFFFFFFF
M29 = (1 << 29) - 1
P96 = (1 << 96) - 17


def to32(x: int) -> tuple[int, int, int]:
    return (x & M32, (x >> 32) & M32, (x >> 64) & M32)


def from32(a: int, b: int, c: int) -> int:
    return a | (b << 32) | (c << 64)


class _PTX:
    def __init__(self) -> None:
        self.cf = 0

    def add_cc(self, a: int, b: int) -> int:
        s = a + b
        self.cf = (s >> 32) & 1
        return s & M32

    def addc_cc(self, a: int, b: int) -> int:
        s = a + b + self.cf
        self.cf = (s >> 32) & 1
        return s & M32

    def addc(self, a: int, b: int) -> int:
        return (a + b + self.cf) & M32

    def sub_cc(self, a: int, b: int) -> int:
        s = a - b
        self.cf = 1 if s < 0 else 0
        return s & M32

    def subc_cc(self, a: int, b: int) -> int:
        s = a - b - self.cf
        self.cf = 1 if s < 0 else 0
        return s & M32

    def subc(self, a: int, b: int) -> int:
        return (a - b - self.cf) & M32

    def mul_lo(self, a: int, b: int) -> int:
        return (a * b) & M32

    def mul_hi(self, a: int, b: int) -> int:
        return ((a * b) >> 32) & M32

    def mad_lo_cc(self, a: int, b: int, c: int) -> int:
        s = ((a * b) & M32) + c
        self.cf = (s >> 32) & 1
        return s & M32

    def madc_lo_cc(self, a: int, b: int, c: int) -> int:
        s = ((a * b) & M32) + c + self.cf
        self.cf = (s >> 32) & 1
        return s & M32

    def mad_hi_cc(self, a: int, b: int, c: int) -> int:
        s = ((a * b) >> 32) + c
        self.cf = (s >> 32) & 1
        return s & M32

    def madc_hi_cc(self, a: int, b: int, c: int) -> int:
        s = ((a * b) >> 32) + c + self.cf
        self.cf = (s >> 32) & 1
        return s & M32

    def madc_hi(self, a: int, b: int, c: int) -> int:
        return (((a * b) >> 32) + c + self.cf) & M32


def verify_pre96_ptx(rng: random.Random) -> None:
    def red1_32(a: int, b: int, c: int) -> tuple[int, int, int]:
        p = _PTX()
        t0 = p.add_cc(a, 17)
        t1 = p.addc_cc(b, 0)
        t2 = p.addc_cc(c, 0)
        cy = p.addc(0, 0)
        return (t0, t1, t2) if cy else (a, b, c)

    def crandall_fold96(r0: int, r1: int, r2: int, r3: int, r4: int, r5: int) -> tuple[int, int, int]:
        p = _PTX()
        c17 = 17
        r0 = p.mad_lo_cc(r3, c17, r0)
        r1 = p.madc_hi_cc(r3, c17, r1)
        r2 = p.madc_hi_cc(r4, c17, r2)
        ov = p.madc_hi(r5, c17, 0)
        r1 = p.mad_lo_cc(r4, c17, r1)
        r2 = p.madc_lo_cc(r5, c17, r2)
        ov = p.addc(ov, 0)
        assert ov <= 17
        r0 = p.mad_lo_cc(ov, c17, r0)
        r1 = p.addc_cc(r1, 0)
        r2 = p.addc_cc(r2, 0)
        ov2 = p.addc(0, 0)
        assert ov2 in (0, 1)
        # Matches fused Fold-3 + red1_32 in solvers/pre96/pre96_field32.cuh:159-187
        t0 = p.add_cc(r0, c17)
        t1 = p.addc_cc(r1, 0)
        t2 = p.addc_cc(r2, 0)
        cy = p.addc(0, 0)
        return (t0, t1, t2) if (ov2 | cy) else (r0, r1, r2)

    def fadd32(x: tuple[int, int, int], y: tuple[int, int, int]) -> tuple[int, int, int]:
        p = _PTX()
        a = p.add_cc(x[0], y[0])
        b = p.addc_cc(x[1], y[1])
        c = p.addc_cc(x[2], y[2])
        cy = p.addc(0, 0)
        add17 = 17 if cy else 0
        a = p.add_cc(a, add17)
        b = p.addc_cc(b, 0)
        c = p.addc(c, 0)
        return red1_32(a, b, c)

    def fsub32(x: tuple[int, int, int], y: tuple[int, int, int]) -> tuple[int, int, int]:
        p = _PTX()
        a = p.sub_cc(x[0], y[0])
        b = p.subc_cc(x[1], y[1])
        c = p.subc_cc(x[2], y[2])
        bw = p.subc(0, 0)
        sub17 = 17 if bw else 0
        a = p.sub_cc(a, sub17)
        b = p.subc_cc(b, 0)
        c = p.subc(c, 0)
        return (a, b, c)

    def fmul32_raw(x: tuple[int, int, int], y: tuple[int, int, int]) -> tuple[int, int, int, int, int, int]:
        p = _PTX()
        x0, x1, x2 = x
        y0, y1, y2 = y
        r0 = p.mul_lo(x0, y0)
        r1 = p.mul_hi(x0, y0)
        r1 = p.mad_lo_cc(x0, y1, r1)
        r2 = p.madc_hi(x0, y1, 0)
        r2 = p.mad_lo_cc(x0, y2, r2)
        r3 = p.madc_hi(x0, y2, 0)
        r1 = p.mad_lo_cc(x1, y0, r1)
        r2 = p.madc_lo_cc(x1, y1, r2)
        r3 = p.madc_lo_cc(x1, y2, r3)
        r4 = p.addc(0, 0)
        r2 = p.mad_hi_cc(x1, y0, r2)
        r3 = p.madc_hi_cc(x1, y1, r3)
        r4 = p.madc_hi(x1, y2, r4)
        r2 = p.mad_lo_cc(x2, y0, r2)
        r3 = p.madc_lo_cc(x2, y1, r3)
        r4 = p.madc_lo_cc(x2, y2, r4)
        r5 = p.addc(0, 0)
        r3 = p.mad_hi_cc(x2, y0, r3)
        r4 = p.madc_hi_cc(x2, y1, r4)
        r5 = p.madc_hi(x2, y2, r5)
        return (r0, r1, r2, r3, r4, r5)

    # Full 96-bit unsigned max stress for raw 3x3->6 multiply and 6-limb fold
    max96 = (1 << 96) - 1
    edges = [0, 1, 2, 16, 17, 18, 288, 289, M32, M32 + 1, (1 << 64) - 1, 1 << 64,
             P96 - 290, P96 - 289, P96 - 288, P96 - 18, P96 - 17, P96 - 2, P96 - 1]
    for a in edges + [max96]:
        for b in edges + [max96]:
            raw = fmul32_raw(to32(a), to32(b))
            assert from32(*raw[:3]) + (from32(*raw[3:]) << 96) == a * b
            assert from32(*crandall_fold96(*raw)) == (a * b) % P96
            if a < P96 and b < P96:
                assert from32(*fadd32(to32(a), to32(b))) == (a + b) % P96
                assert from32(*fsub32(to32(a), to32(b))) == (a - b) % P96
    for _ in range(10000):
        a = rng.randrange(P96)
        b = rng.randrange(P96)
        xa, xb = to32(a), to32(b)
        assert from32(*fadd32(xa, xb)) == (a + b) % P96
        assert from32(*fsub32(xa, xb)) == (a - b) % P96
        raw = fmul32_raw(xa, xb)
        assert from32(*crandall_fold96(*raw)) == (a * b) % P96
    # Explicit Fold-3 (ov2 == 1) stress
    for hi in (max96, P96, P96 - 1, (1 << 95) - 1):
        for lo in (max96, P96, P96 - 289, P96 - 290, 0, 1, 289):
            assert from32(*crandall_fold96(*to32(lo), *to32(hi))) == (lo + (hi << 96)) % P96
    print("[PASS] pre96_field32.cuh PTX: edges + max96 + Fold-3 + 10,000 random pairs exact")


def verify_pre96_z3(require_z3: bool) -> bool:
    try:
        import z3  # type: ignore
    except ImportError:
        if require_z3:
            raise RuntimeError("z3-solver is not installed")
        print("[SKIP] Z3 universal BitVec proofs (install optional 'z3-solver' to enable)")
        return False

    p_bv = z3.BitVecVal(P96, 192)
    x = z3.BitVec("x", 96)
    y = z3.BitVec("y", 96)
    # 1. red1_32: for all 96-bit x, (x + 17) carry == 1 iff x >= P96
    x97 = z3.ZeroExt(1, x)
    cy = z3.Extract(96, 96, x97 + z3.BitVecVal(17, 97))
    res = z3.If(cy == 1, z3.Extract(95, 0, x97 + z3.BitVecVal(17, 97)), x)
    s = z3.Solver()
    s.add(z3.ZeroExt(96, res) != z3.URem(z3.ZeroExt(96, x), p_bv))
    assert s.check() == z3.unsat, f"red1_32 counterexample: {s.model()}"
    # 2. fsub32: for all 0 <= x, y < P96, branchless sub17 is exact mod P96
    s2 = z3.Solver()
    s2.add(z3.ULT(x, z3.BitVecVal(P96, 96)), z3.ULT(y, z3.BitVecVal(P96, 96)))
    diff = x - y
    sub_res = z3.If(z3.ULT(x, y), diff - z3.BitVecVal(17, 96), diff)
    s2.add(z3.ZeroExt(96, sub_res) != z3.URem(z3.ZeroExt(96, x) + p_bv - z3.ZeroExt(96, y), p_bv))
    assert s2.check() == z3.unsat, f"fsub32 counterexample: {s2.model()}"
    # 3. fadd32: for all 0 <= x, y < P96, branchless add17 + red1_32 is exact mod P96
    s3 = z3.Solver()
    s3.add(z3.ULT(x, z3.BitVecVal(P96, 96)), z3.ULT(y, z3.BitVecVal(P96, 96)))
    sm97 = z3.ZeroExt(1, x) + z3.ZeroExt(1, y)
    cy_a = z3.Extract(96, 96, sm97)
    lo_a = z3.Extract(95, 0, sm97) + z3.If(cy_a == 1, z3.BitVecVal(17, 96), z3.BitVecVal(0, 96))
    lo97 = z3.ZeroExt(1, lo_a)
    cy_r = z3.Extract(96, 96, lo97 + z3.BitVecVal(17, 97))
    add_res = z3.If(cy_r == 1, z3.Extract(95, 0, lo97 + z3.BitVecVal(17, 97)), lo_a)
    s3.add(z3.ZeroExt(96, add_res) != z3.URem(z3.ZeroExt(96, x) + z3.ZeroExt(96, y), p_bv))
    assert s3.check() == z3.unsat, f"fadd32 counterexample: {s3.model()}"
    print("[PASS] Z3 universal BitVec proofs: red1_32, fadd32, fsub32 UNSAT (proven for all 2^192 inputs)")
    return True


def _parse_curve_p(param_path: Path) -> int:
    for line in param_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("p="):
            return int(line.split("=", 1)[1].strip(), 16)
    raise ValueError(f"no p= in {param_path}")


def _to29(x: int) -> tuple[int, int, int, int]:
    return (x & M29, (x >> 29) & M29, (x >> 58) & M29, x >> 87)


def _from29(l: tuple[int, int, int, int]) -> int:
    return l[0] | (l[1] << 29) | (l[2] << 58) | (l[3] << 87)


def verify_rho109_fused_29(rng: random.Random) -> None:
    R = 1 << 116
    for cname in ("eccp109.txt", "secp112r1.txt"):
        p_int = _parse_curve_p(ROOT / "solvers" / "eccp109" / "params" / cname)
        p = _to29(p_int)
        p2 = _to29(2 * p_int)
        n0 = (-pow(p_int, -1, 1 << 29)) & M29
        assert p[1] >= 1 and p[2] >= 1 and p2[1] >= 2 and p2[2] >= 2
        assert (p_int * n0 + 1) & M29 == 0

        def mm_sub_p(a_int: int, b_int: int, y_int: int) -> int:
            a, b, y = _to29(a_int), _to29(b_int), _to29(y_int)
            ex0 = p[0] + (1 << 29)
            ex1 = p[1] - 1 + (1 << 29)
            ex2 = p[2] - 1 + (1 << 29)
            ex3 = p[3] - 1
            assert ex0 >= y[0] and ex1 >= y[1] and ex2 >= y[2]
            t0 = a[0] * b[0]
            t1 = a[1] * b[0]
            t2 = a[2] * b[0]
            t3 = a[3] * b[0]
            m = ((t0 & M32) * n0) & M29
            t0 += m * p[0]; t1 += m * p[1]; t2 += m * p[2]; t3 += m * p[3]
            t0 = t1 + (t0 >> 29); t1 = t2; t2 = t3
            for bi, subterm in ((b[1], ex0 - y[0]), (b[2], ex1 - y[1]), (b[3], ex2 - y[2])):
                assert 0 <= subterm < (1 << 31)
                t0 += a[0] * bi; t1 += a[1] * bi; t2 += a[2] * bi; t3 = a[3] * bi + subterm
                assert max(t0, t1, t2, t3) < (1 << 64)
                m = ((t0 & M32) * n0) & M29
                t0 += m * p[0]; t1 += m * p[1]; t2 += m * p[2]; t3 += m * p[3]
                assert max(t0, t1, t2, t3) < (1 << 64)
                assert t0 < (1 << 61), f"d_shr29 u32 overflow: t0={t0}"
                t0 = t1 + (t0 >> 29); t1 = t2; t2 = t3
            assert t0 < (1 << 61), f"d_shr29 u32 overflow: t0={t0}"
            r0 = t0 & M29; t1 += t0 >> 29
            assert t1 < (1 << 61), f"d_shr29 u32 overflow: t1={t1}"
            r1 = t1 & M29; t2 += t1 >> 29
            assert t2 < (1 << 61), f"d_shr29 u32 overflow: t2={t2}"
            r2 = t2 & M29
            r3 = ((ex3 - y[3]) + (t2 >> 29)) & M32
            out = _from29((r0, r1, r2, r3))
            assert 0 <= out < 3 * p_int, f"out={out} >= 3p"
            assert (out * R) % p_int == (a_int * b_int + (p_int - y_int) * R) % p_int
            return out

        def msqr_sub2_p2(a_int: int, x_int: int, mx_int: int) -> int:
            a, x, mx = _to29(a_int), _to29(x_int), _to29(mx_int)
            b0 = (p2[0] + (2 << 29)) - x[0] - mx[0]
            b1 = (p2[1] - 2 + (2 << 29)) - x[1] - mx[1]
            b2 = (p2[2] - 2 + (2 << 29)) - x[2] - mx[2]
            b3 = (p2[3] - 2) - x[3] - mx[3]
            assert b0 >= 0 and b1 >= 0 and b2 >= 0
            s0 = a[0] * a[0]
            s1 = (a[0] << 1) * a[1]
            s2 = a[1] * a[1] + (a[0] << 1) * a[2]
            s3 = (a[1] << 1) * a[2] + (a[0] << 1) * a[3]
            s4 = a[2] * a[2] + (a[1] << 1) * a[3] + b0
            s5 = (a[2] << 1) * a[3] + b1
            s6 = a[3] * a[3] + b2
            s = [s0, s1, s2, s3, s4, s5, s6]
            assert max(s) < (1 << 64)
            for i in range(4):
                m = ((s[i] & M32) * n0) & M29
                s[i] += m * p[0]; s[i + 1] += m * p[1]; s[i + 2] += m * p[2]; s[i + 3] += m * p[3]
                assert max(s[i : i + 4]) < (1 << 64)
                assert s[i] < (1 << 61), f"d_shr29 u32 overflow: s[{i}]={s[i]}"
                s[i + 1] += s[i] >> 29
            assert s[4] < (1 << 61), f"d_shr29 u32 overflow: s[4]={s[4]}"
            r0 = s[4] & M29; s[5] += s[4] >> 29
            assert s[5] < (1 << 61), f"d_shr29 u32 overflow: s[5]={s[5]}"
            r1 = s[5] & M29; s[6] += s[5] >> 29
            assert s[6] < (1 << 61), f"d_shr29 u32 overflow: s[6]={s[6]}"
            r2 = s[6] & M29
            r3 = (b3 + (s[6] >> 29)) & M32
            out = _from29((r0, r1, r2, r3))
            assert 0 <= out < 4 * p_int, f"out={out} >= 4p"
            assert (out * R) % p_int == (a_int * a_int + (2 * p_int - x_int - mx_int) * R) % p_int
            return out

        # Worst-case limb bounds + random samples
        samples = [(0, 0, p_int - 1), (2 * p_int - 1, 2 * p_int - 1, p_int - 1), (2 * p_int - 1, 2 * p_int - 1, 0)]
        for _ in range(2000):
            samples.append((rng.randrange(2 * p_int), rng.randrange(2 * p_int), rng.randrange(p_int)))
        for ai, bi, yi in samples:
            mm_sub_p(ai, bi, yi)
            msqr_sub2_p2(ai, yi, rng.randrange(p_int))
        msqr_sub2_p2(2 * p_int - 1, p_int - 1, p_int - 1)
        msqr_sub2_p2(0, p_int - 1, p_int - 1)
    print("[PASS] rho109.cu 4x29b fused d_mm_sub_p_29 & d_msqr_sub2_p2_29: eccp109 + secp112r1 bounds exact")


def verify_ss_algebra(rng: random.Random) -> None:
    from solve_ss_k2 import int_lll_4d  # type: ignore

    # Compare incremental int_lll_4d against reference full-GS Bareiss LLL
    def ref_lll_4d(basis: list[list[int]]) -> list[list[int]]:
        B = [list(r) for r in basis]

        def gs(rows: list[list[int]]) -> tuple[list[list[int]], list[int]]:
            mu = [[0] * 4 for _ in range(4)]
            d = [1] * 5
            for i in range(4):
                for j in range(i + 1):
                    u = sum(rows[i][t] * rows[j][t] for t in range(4))
                    for k in range(j):
                        u = (d[k + 1] * u - mu[i][k] * mu[j][k]) // d[k]
                    if j < i:
                        mu[i][j] = u
                    else:
                        d[i + 1] = u
            return mu, d

        mu, d = gs(B)
        k = 1
        while k < 4:
            for j in range(k - 1, -1, -1):
                if 2 * abs(mu[k][j]) > d[j + 1]:
                    q = (2 * mu[k][j] + d[j + 1]) // (2 * d[j + 1]) if mu[k][j] >= 0 else -((2 * (-mu[k][j]) + d[j + 1]) // (2 * d[j + 1]))
                    if q:
                        for t in range(4):
                            B[k][t] -= q * B[j][t]
                        mu, d = gs(B)
            if 100 * (d[k + 1] * d[k - 1] + mu[k][k - 1] ** 2) >= 99 * d[k] ** 2:
                k += 1
            else:
                B[k], B[k - 1] = B[k - 1], B[k]
                mu, d = gs(B)
                k = max(k - 1, 1)
        B.sort(key=lambda r: sum(x * x for x in r))
        return B

    for bits in (64, 128, 192, 256):
        p = (1 << bits) - 15
        for _ in range(25):
            w = rng.randrange(1, p)
            s2 = rng.randrange(1, 1000)
            L = [[p, 0, 0, 0], [w, 1, 0, 0], [(-s2) % p, 0, 1, 0], [(w * s2) % p, 0, 0, 1]]
            assert int_lll_4d(L) == ref_lll_4d(L)

    # Direct test of solvers/ss_128/solve_ss128.py OneMissTable
    from solve_ss128 import N as SS128_N, OneMissTable  # type: ignore

    for _ in range(250):
        z_true = rng.randrange(SS128_N)
        q_pos = rng.randrange(SS128_N)
        q_neg = rng.randrange(SS128_N)
        v_anti = (q_pos - q_neg) % SS128_N
        c1 = rng.choice([-2, -1, 1, 2])
        c2 = rng.choice([-2, -1, 1, 2])
        if (c1 - c2) % SS128_N == 0:
            continue
        b1 = (z_true - c1 * v_anti) % SS128_N
        b2 = (z_true - c2 * v_anti) % SS128_N
        om = OneMissTable(max_bits=28)
        assert om.add((17, 4), c1, b1) is None
        assert om.add((17, 4), c2, b2) == (z_true, v_anti)
        assert om.add(("anti", 17, 4), 1, (z_true - v_anti) % SS128_N) is None
        assert om.add(("anti", 17, 4), -1, (z_true + v_anti) % SS128_N) == (z_true, v_anti)
        assert om.add((17, 4), c1, b1) is None  # duplicate coeff dc == 0 rejected
        assert om.add((1 << 29, 1), 1, b1) is None  # exceeds max_bits rejected
    print("[PASS] ss_k2 int_lll_4d (100 lattices, 64..256b) & ss_128 OneMissTable soundness exact")


def _to_limbs(x: int, nl: int) -> list[int]:
    return [(x >> (32 * i)) & M32 for i in range(nl)]


def _from_limbs(v: list[int]) -> int:
    return sum((limb & M32) << (32 * i) for i, limb in enumerate(v))


def _mul_limbs(a: list[int], b: list[int]) -> list[int]:
    nl = len(a)
    t = [0] * (2 * nl)
    for i in range(nl):
        c = 0
        for j in range(nl):
            c += a[i] * b[j] + t[i + j]
            t[i + j] = c & M32
            c >>= 32
        t[i + nl] = c & M32
    return t


def verify_prime_mid_ptx(rng: random.Random) -> None:
    ptx = _PTX()

    # --- 1. Crandall-144 (secp144k1): p = 2^144 - 1869 ---
    P144 = (1 << 144) - 1869
    C144 = 1869

    def c144_canon(v: list[int]) -> list[int]:
        t0 = ptx.add_cc(v[0], C144)
        t1 = ptx.addc_cc(v[1], 0)
        t2 = ptx.addc_cc(v[2], 0)
        t3 = ptx.addc_cc(v[3], 0)
        t4 = ptx.addc(v[4], 0)
        return [t0, t1, t2, t3, t4 & 0xFFFF] if (t4 >> 16) else list(v)

    def c144_add(a: list[int], b: list[int]) -> list[int]:
        s0 = ptx.add_cc(a[0], b[0])
        s1 = ptx.addc_cc(a[1], b[1])
        s2 = ptx.addc_cc(a[2], b[2])
        s3 = ptx.addc_cc(a[3], b[3])
        s4 = ptx.addc(a[4], b[4])
        return c144_canon([s0, s1, s2, s3, s4])

    def c144_sub(a: list[int], b: list[int]) -> list[int]:
        d0 = ptx.sub_cc(a[0], b[0])
        d1 = ptx.subc_cc(a[1], b[1])
        d2 = ptx.subc_cc(a[2], b[2])
        d3 = ptx.subc_cc(a[3], b[3])
        d4 = ptx.subc_cc(a[4], b[4])
        br = ptx.subc(0, 0)
        subc = br & C144
        d0 = ptx.sub_cc(d0, subc)
        d1 = ptx.subc_cc(d1, 0)
        d2 = ptx.subc_cc(d2, 0)
        d3 = ptx.subc_cc(d3, 0)
        d4 = ptx.subc(d4, 0)
        return [d0, d1, d2, d3, d4 & 0xFFFF]

    def c144_fold(t: list[int]) -> tuple[list[int], int, int]:
        r0, r1, r2, r3, r4 = t[0], t[1], t[2], t[3], t[4] & 0xFFFF
        h = [((t[4 + i] >> 16) | (t[5 + i] << 16)) & M32 for i in range(5)]
        r0 = ptx.mad_lo_cc(h[0], C144, r0)
        r1 = ptx.madc_lo_cc(h[1], C144, r1)
        r2 = ptx.madc_lo_cc(h[2], C144, r2)
        r3 = ptx.madc_lo_cc(h[3], C144, r3)
        r4 = ptx.madc_lo_cc(h[4], C144, r4)
        cy = ptx.addc(0, 0)
        r1 = ptx.mad_hi_cc(h[0], C144, r1)
        r2 = ptx.madc_hi_cc(h[1], C144, r2)
        r3 = ptx.madc_hi_cc(h[2], C144, r3)
        r4 = ptx.madc_hi_cc(h[3], C144, r4)
        cy = ptx.madc_hi(h[4], C144, cy)
        ov = ((cy << 16) | (r4 >> 16)) & M32
        r4 &= 0xFFFF
        r0 = ptx.mad_lo_cc(ov, C144, r0)
        r1 = ptx.addc_cc(r1, 0)
        r2 = ptx.addc_cc(r2, 0)
        r3 = ptx.addc_cc(r3, 0)
        r4 = ptx.addc(r4, 0)
        ov2 = r4 >> 16
        assert ov2 <= 1, f"Crandall-144 ov2={ov2} > 1"
        r4 &= 0xFFFF
        addc = C144 if ov2 else 0
        r0 = ptx.add_cc(r0, addc)
        r1 = ptx.addc_cc(r1, 0)
        r2 = ptx.addc_cc(r2, 0)
        r3 = ptx.addc_cc(r3, 0)
        r4 = ptx.addc(r4, 0)
        return [r0, r1, r2, r3, r4], ov, ov2

    seen_ov2 = False
    max9 = [M32] * 9 + [0]
    got_max9, _, ov2_max9 = c144_fold(max9)
    assert _from_limbs(c144_canon(got_max9)) == _from_limbs(max9) % P144
    seen_ov2 = seen_ov2 or (ov2_max9 == 1)
    # Forced ov2 == 1 vector: h4=36 => 36*1869 = 0x106d4; 0xf92b + 0x106d4 = 0x1ffff => ov=1, r_low=2^144-1 => ov2=1
    t_ov2 = [M32, M32, M32, M32, 0xF92B, 0, 0, 0, 36 << 16, 0]
    got_ov2, _, ov2_flag = c144_fold(t_ov2)
    assert ov2_flag == 1 and _from_limbs(c144_canon(got_ov2)) == _from_limbs(t_ov2) % P144
    c144_edges = [0, 1, 2, P144 - 1, P144 - 2, (1 << 128) - 1, (1 << 144) - 1870]
    for a in c144_edges:
        for b in c144_edges:
            va, vb = _to_limbs(a, 5), _to_limbs(b, 5)
            assert _from_limbs(c144_add(va, vb)) == (a + b) % P144
            assert _from_limbs(c144_sub(va, vb)) == (a - b) % P144
            r, _, ov2 = c144_fold(_mul_limbs(va, vb))
            seen_ov2 = seen_ov2 or (ov2 == 1)
            assert _from_limbs(r) < (1 << 144) and _from_limbs(c144_canon(r)) == (a * b) % P144
    for _ in range(2000):
        a, b = rng.randrange(P144), rng.randrange(P144)
        va, vb = _to_limbs(a, 5), _to_limbs(b, 5)
        assert _from_limbs(c144_add(va, vb)) == (a + b) % P144
        assert _from_limbs(c144_sub(va, vb)) == (a - b) % P144
        r, _, _ = c144_fold(_mul_limbs(va, vb))
        assert _from_limbs(r) < (1 << 144) and _from_limbs(c144_canon(r)) == (a * b) % P144

    # --- 2. Solinas-160 (p160): p = 2^160 - 2^31 - 1 ---
    P160 = (1 << 160) - (1 << 31) - 1
    C160 = (1 << 31) + 1

    def s160_canon(v: list[int]) -> list[int]:
        t0 = ptx.add_cc(v[0], C160)
        t1 = ptx.addc_cc(v[1], 0)
        t2 = ptx.addc_cc(v[2], 0)
        t3 = ptx.addc_cc(v[3], 0)
        t4 = ptx.addc_cc(v[4], 0)
        cy = ptx.addc(0, 0)
        return [t0, t1, t2, t3, t4] if cy else list(v)

    def s160_add(a: list[int], b: list[int]) -> list[int]:
        s0 = ptx.add_cc(a[0], b[0])
        s1 = ptx.addc_cc(a[1], b[1])
        s2 = ptx.addc_cc(a[2], b[2])
        s3 = ptx.addc_cc(a[3], b[3])
        s4 = ptx.addc_cc(a[4], b[4])
        cy = ptx.addc(0, 0)
        addc = C160 if cy else 0
        s0 = ptx.add_cc(s0, addc)
        s1 = ptx.addc_cc(s1, 0)
        s2 = ptx.addc_cc(s2, 0)
        s3 = ptx.addc_cc(s3, 0)
        s4 = ptx.addc(s4, 0)
        return s160_canon([s0, s1, s2, s3, s4])

    def s160_sub(a: list[int], b: list[int]) -> list[int]:
        d0 = ptx.sub_cc(a[0], b[0])
        d1 = ptx.subc_cc(a[1], b[1])
        d2 = ptx.subc_cc(a[2], b[2])
        d3 = ptx.subc_cc(a[3], b[3])
        d4 = ptx.subc_cc(a[4], b[4])
        br = ptx.subc(0, 0)
        subc = br & C160
        d0 = ptx.sub_cc(d0, subc)
        d1 = ptx.subc_cc(d1, 0)
        d2 = ptx.subc_cc(d2, 0)
        d3 = ptx.subc_cc(d3, 0)
        d4 = ptx.subc(d4, 0)
        return [d0, d1, d2, d3, d4]

    def s160_fold(t: list[int]) -> tuple[list[int], int]:
        h0, h1, h2, h3, h4 = t[5], t[6], t[7], t[8], t[9]
        s0 = (h0 << 31) & M32
        s1 = ((h0 >> 1) | (h1 << 31)) & M32
        s2 = ((h1 >> 1) | (h2 << 31)) & M32
        s3 = ((h2 >> 1) | (h3 << 31)) & M32
        s4 = ((h3 >> 1) | (h4 << 31)) & M32
        s5 = h4 >> 1
        r0 = ptx.add_cc(t[0], h0)
        r1 = ptx.addc_cc(t[1], h1)
        r2 = ptx.addc_cc(t[2], h2)
        r3 = ptx.addc_cc(t[3], h3)
        r4 = ptx.addc_cc(t[4], h4)
        r5 = ptx.addc(s5, 0)
        r0 = ptx.add_cc(r0, s0)
        r1 = ptx.addc_cc(r1, s1)
        r2 = ptx.addc_cc(r2, s2)
        r3 = ptx.addc_cc(r3, s3)
        r4 = ptx.addc_cc(r4, s4)
        r5 = ptx.addc(r5, 0)
        f0 = r5
        f1 = (r5 << 31) & M32
        f2 = r5 >> 1
        r0 = ptx.add_cc(r0, f0)
        r1 = ptx.addc_cc(r1, f2)
        r2 = ptx.addc_cc(r2, 0)
        r3 = ptx.addc_cc(r3, 0)
        r4 = ptx.addc_cc(r4, 0)
        ov = ptx.addc(0, 0)
        r0 = ptx.add_cc(r0, f1)
        r1 = ptx.addc_cc(r1, 0)
        r2 = ptx.addc_cc(r2, 0)
        r3 = ptx.addc_cc(r3, 0)
        r4 = ptx.addc_cc(r4, 0)
        ov = ptx.addc(ov, 0)
        assert ov <= 1, f"Solinas-160 ov={ov} > 1"
        addc = C160 if ov else 0
        r0 = ptx.add_cc(r0, addc)
        r1 = ptx.addc_cc(r1, 0)
        r2 = ptx.addc_cc(r2, 0)
        r3 = ptx.addc_cc(r3, 0)
        r4 = ptx.addc(r4, 0)
        return [r0, r1, r2, r3, r4], ov

    got_s160_max, ov_s160_max = s160_fold([M32] * 10)
    assert ov_s160_max == 1 and _from_limbs(s160_canon(got_s160_max)) == ((1 << 320) - 1) % P160
    s160_edges = [0, 1, P160 - 1, P160 - 2, C160, C160 - 1, (1 << 128) - 1]
    for a in s160_edges:
        for b in s160_edges:
            va, vb = _to_limbs(a, 5), _to_limbs(b, 5)
            assert _from_limbs(s160_add(va, vb)) == (a + b) % P160
            assert _from_limbs(s160_sub(va, vb)) == (a - b) % P160
            r, _ = s160_fold(_mul_limbs(va, vb))
            assert _from_limbs(s160_canon(r)) == (a * b) % P160
    for _ in range(2000):
        a, b = rng.randrange(P160), rng.randrange(P160)
        va, vb = _to_limbs(a, 5), _to_limbs(b, 5)
        assert _from_limbs(s160_add(va, vb)) == (a + b) % P160
        assert _from_limbs(s160_sub(va, vb)) == (a - b) % P160
        r, _ = s160_fold(_mul_limbs(va, vb))
        assert _from_limbs(s160_canon(r)) == (a * b) % P160

    # --- 3. Mont-160 (bn-160): 5x32b CIOS Montgomery, R = 2^160 ---
    PBN = 0xFFFFFFDA48AFD02CCCF4FE550DC1DDF3F4046E43
    PV = _to_limbs(PBN, 5)
    PINV32 = (-pow(PV[0], -1, 1 << 32)) & M32
    R160_INV = pow(1 << 160, -1, PBN)

    def m160_cios(a: list[int], b: list[int]) -> tuple[list[int], int]:
        t = [0] * 6
        for i in range(5):
            c = 0
            for j in range(5):
                c += a[i] * b[j] + t[j]
                assert c < (1 << 64), f"Mont-160 mul u64 overflow: c={c}"
                t[j] = c & M32
                c >>= 32
            top = t[5] + c
            assert top < (1 << 64), f"Mont-160 top u64 overflow: top={top}"
            t[5] = top & M32
            t6 = top >> 32
            assert t6 <= 1, f"Mont-160 t6={t6} > 1"
            m = (t[0] * PINV32) & M32
            d_acc = m * PV[0] + t[0]
            assert d_acc < (1 << 64), f"Mont-160 red0 u64 overflow: d={d_acc}"
            d = d_acc >> 32
            for j in range(1, 5):
                d += m * PV[j] + t[j]
                assert d < (1 << 64), f"Mont-160 red u64 overflow: d={d}"
                t[j - 1] = d & M32
                d >>= 32
            d += t[5]
            assert d < (1 << 64), f"Mont-160 final red u64 overflow: d={d}"
            t[4] = d & M32
            t[5] = t6 + (d >> 32)
            assert t[5] <= 1, f"Mont-160 intermediate t[5]={t[5]} > 1"
        t5 = t[5]
        val = _from_limbs(t[:5]) + (t5 << 160)
        assert val < 2 * PBN
        if val >= PBN:
            val -= PBN
        return _to_limbs(val, 5), t5

    seen_m160_t5 = False
    m_edges = [0, 1, PBN - 1, PBN - 2, (1 << 160) % PBN, (1 << 159)]
    for a in m_edges:
        for b in m_edges:
            r, t5 = m160_cios(_to_limbs(a, 5), _to_limbs(b, 5))
            seen_m160_t5 = seen_m160_t5 or (t5 == 1)
            assert _from_limbs(r) == (a * b * R160_INV) % PBN
    for _ in range(2000):
        a, b = rng.randrange(PBN), rng.randrange(PBN)
        r, t5 = m160_cios(_to_limbs(a, 5), _to_limbs(b, 5))
        seen_m160_t5 = seen_m160_t5 or (t5 == 1)
        assert _from_limbs(r) == (a * b * R160_INV) % PBN
    assert seen_m160_t5, "Mont-160 t[5] == 1 final subtraction branch was never exercised"
    assert seen_ov2, "Crandall-144 ov2 == 1 branch was never exercised"

    # --- 4. Solinas-192 (p192): p = 2^192 - 2^64 - 1 ---
    P192 = (1 << 192) - (1 << 64) - 1

    def s192_canon(v: list[int]) -> list[int]:
        t0 = ptx.add_cc(v[0], 1)
        t1 = ptx.addc_cc(v[1], 0)
        t2 = ptx.addc_cc(v[2], 1)
        t3 = ptx.addc_cc(v[3], 0)
        t4 = ptx.addc_cc(v[4], 0)
        t5 = ptx.addc_cc(v[5], 0)
        cy = ptx.addc(0, 0)
        return [t0, t1, t2, t3, t4, t5] if cy else list(v)

    def s192_add(a: list[int], b: list[int]) -> list[int]:
        s0 = ptx.add_cc(a[0], b[0])
        s1 = ptx.addc_cc(a[1], b[1])
        s2 = ptx.addc_cc(a[2], b[2])
        s3 = ptx.addc_cc(a[3], b[3])
        s4 = ptx.addc_cc(a[4], b[4])
        s5 = ptx.addc_cc(a[5], b[5])
        cy = ptx.addc(0, 0)
        c1 = 1 if cy else 0
        s0 = ptx.add_cc(s0, c1)
        s1 = ptx.addc_cc(s1, 0)
        s2 = ptx.addc_cc(s2, c1)
        s3 = ptx.addc_cc(s3, 0)
        s4 = ptx.addc_cc(s4, 0)
        s5 = ptx.addc(s5, 0)
        return s192_canon([s0, s1, s2, s3, s4, s5])

    def s192_sub(a: list[int], b: list[int]) -> list[int]:
        d0 = ptx.sub_cc(a[0], b[0])
        d1 = ptx.subc_cc(a[1], b[1])
        d2 = ptx.subc_cc(a[2], b[2])
        d3 = ptx.subc_cc(a[3], b[3])
        d4 = ptx.subc_cc(a[4], b[4])
        d5 = ptx.subc_cc(a[5], b[5])
        br = ptx.subc(0, 0)
        sub1 = br & 1
        d0 = ptx.sub_cc(d0, sub1)
        d1 = ptx.subc_cc(d1, 0)
        d2 = ptx.subc_cc(d2, sub1)
        d3 = ptx.subc_cc(d3, 0)
        d4 = ptx.subc_cc(d4, 0)
        d5 = ptx.subc(d5, 0)
        return [d0, d1, d2, d3, d4, d5]

    def s192_fold(t: list[int]) -> tuple[list[int], int]:
        r0, r1, r2, r3, r4, r5 = t[0], t[1], t[2], t[3], t[4], t[5]
        r0 = ptx.add_cc(r0, t[6])
        r1 = ptx.addc_cc(r1, t[7])
        r2 = ptx.addc_cc(r2, t[6])
        r3 = ptx.addc_cc(r3, t[7])
        r4 = ptx.addc_cc(r4, 0)
        r5 = ptx.addc_cc(r5, 0)
        ov = ptx.addc(0, 0)
        r2 = ptx.add_cc(r2, t[8])
        r3 = ptx.addc_cc(r3, t[9])
        r4 = ptx.addc_cc(r4, t[8])
        r5 = ptx.addc_cc(r5, t[9])
        ov = ptx.addc(ov, 0)
        r0 = ptx.add_cc(r0, t[10])
        r1 = ptx.addc_cc(r1, t[11])
        r2 = ptx.addc_cc(r2, t[10])
        r3 = ptx.addc_cc(r3, t[11])
        r4 = ptx.addc_cc(r4, t[10])
        r5 = ptx.addc_cc(r5, t[11])
        ov = ptx.addc(ov, 0)
        max_ov = ov
        assert ov <= 3, f"Solinas-192 ov={ov} > 3"
        while ov:
            r0 = ptx.add_cc(r0, ov)
            r1 = ptx.addc_cc(r1, 0)
            r2 = ptx.addc_cc(r2, ov)
            r3 = ptx.addc_cc(r3, 0)
            r4 = ptx.addc_cc(r4, 0)
            r5 = ptx.addc_cc(r5, 0)
            ov = ptx.addc(0, 0)
        return [r0, r1, r2, r3, r4, r5], max_ov

    got_s192_max, ov_s192_max = s192_fold([M32] * 12)
    assert ov_s192_max == 3 and _from_limbs(s192_canon(got_s192_max)) == ((1 << 384) - 1) % P192
    s192_edges = [0, 1, 2, P192 - 1, P192 - 2, (1 << 64), (1 << 64) + 1, (1 << 128) - 1]
    for a in s192_edges:
        for b in s192_edges:
            va, vb = _to_limbs(a, 6), _to_limbs(b, 6)
            assert _from_limbs(s192_add(va, vb)) == (a + b) % P192
            assert _from_limbs(s192_sub(va, vb)) == (a - b) % P192
            r, _ = s192_fold(_mul_limbs(va, vb))
            assert _from_limbs(s192_canon(r)) == (a * b) % P192
    for _ in range(2000):
        a, b = rng.randrange(P192), rng.randrange(P192)
        va, vb = _to_limbs(a, 6), _to_limbs(b, 6)
        assert _from_limbs(s192_add(va, vb)) == (a + b) % P192
        assert _from_limbs(s192_sub(va, vb)) == (a - b) % P192
        r, _ = s192_fold(_mul_limbs(va, vb))
        assert _from_limbs(s192_canon(r)) == (a * b) % P192

    print(
        "[PASS] prime_mid 32-bit PTX engines exact: "
        f"Crandall-144 (ov2={int(seen_ov2)}/max9+forced), "
        f"Solinas-160 (ov={ov_s160_max}/all-FFFF), "
        "Mont-160 (5x32 CIOS, t5<=1), "
        f"Solinas-192 (max_ov={ov_s192_max}/all-FFFF)"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify PTX arithmetic bounds and core solver algebra")
    ap.add_argument("--require-z3", action="store_true", help="Fail if z3-solver is not installed")
    args = ap.parse_args()
    rng = random.Random(20261227)
    verify_pre96_ptx(rng)
    verify_pre96_z3(args.require_z3)
    verify_rho109_fused_29(rng)
    verify_ss_algebra(rng)
    verify_prime_mid_ptx(rng)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
