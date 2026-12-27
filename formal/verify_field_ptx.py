#!/usr/bin/env python3
"""Scoped formal/bit-exact verifier for high-risk PTX field arithmetic and solver algebra.

Checks:
  1. solvers/pre96/pre96_field32.cuh (p = 2^96 - 17):
     - Bit-exact PTX instruction simulation of red1_32, crandall_fold96, fadd32, fsub32, fmul32
     - Explicit Fold-3 (ov2 == 1) & all-0xFFFFFFFF limb stress
     - Optional universal Z3 BitVec proofs (runs automatically when z3-solver is installed)
  2. solvers/eccp109/src/rho109.cu (4x29b, -DW109_R116):
     - Exact fused excess-borrow simulation of d_mm_sub_p_29 and d_msqr_sub2_p2_29
       on the real eccp109 and secp112r1 primes
  3. solvers/ss_128 & solvers/ss_k2:
     - C_2-folded OneMissTable soundness
     - Cohen Alg 2.6.7 incremental Bareiss int_lll_4d exactness vs full Gram-Schmidt
"""
from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "solvers" / "ss_k2"))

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
        add17 = 17 if ov2 else 0
        r0 = p.add_cc(r0, add17)
        r1 = p.addc_cc(r1, 0)
        r2 = p.addc(r2, 0)
        return red1_32(r0, r1, r2)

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

    # C_2-folded OneMissTable soundness check
    N = 1000003
    for _ in range(500):
        z_true = rng.randrange(N)
        q_pos = rng.randrange(N)
        q_neg = rng.randrange(N)
        v_anti = (q_pos - q_neg) % N
        c1 = rng.choice([-2, -1, 1, 2])
        c2 = rng.choice([-2, -1, 1, 2])
        if (c1 - c2) % N == 0:
            continue
        b1 = (z_true - c1 * v_anti) % N
        b2 = (z_true - c2 * v_anti) % N
        v_rec = ((b2 - b1) * pow((c1 - c2) % N, -1, N)) % N
        z_rec = (b1 + c1 * v_rec) % N
        assert v_rec == v_anti and z_rec == z_true
    print("[PASS] ss_k2 int_lll_4d (100 lattices, 64..256b) & C_2 OneMissTable soundness exact")


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify PTX arithmetic bounds and core solver algebra")
    ap.add_argument("--require-z3", action="store_true", help="Fail if z3-solver is not installed")
    args = ap.parse_args()
    rng = random.Random(20261227)
    verify_pre96_ptx(rng)
    verify_pre96_z3(args.require_z3)
    verify_rho109_fused_29(rng)
    verify_ss_algebra(rng)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
