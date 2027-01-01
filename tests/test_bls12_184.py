#!/usr/bin/env python3
"""Independent black-box acceptance & cross-check tests for bls12-184 orbit-batch.

Self-contained Python 3.9+ stdlib-only script (zero pip dependencies).
Verifies:
  1. bls12-184 curve parameters (and cross-checks against local pairing_curves.json
     if present; skips file check cleanly in standalone CI).
  2. Complete factorization / divisor checks for d ~ 2^20, 2^24, 2^28 and 12 | d | r-1.
  3. All seven 58-bit NTT primes (64-bit deterministic Miller-Rabin, primitive roots,
     omega_{2^40}, Montgomery inverses, and CRT product bound prod(q_i) > 2^35*(p-1)^2).
  4. Independent Python big-int tower F_{p^2}/F_{p^6}/F_{p^12}, Optimal Ate pairing
     bilinearity & order checks, and direct F_{p^12} expansion vs prop:torus12.
  5. Makefile build (`make -C solvers/bls12_184 all`), `test_phase1`, `test_phase2`,
     `test_phase3_dlp` (`--quick` by default, `--d-pow all` with `--full`),
     `ntt_bench` (`--suite smoke --verify`, `--suite epyc --dry-run`, RAM guard exit 2).

Run from the repository root:
  python3 tests/test_bls12_184.py [--quick | --full] [--sanitizers] [--skip-cpp]
"""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent
SOLVER_DIR = ROOT / "solvers" / "bls12_184"
LOCAL_PAIRING_JSON = os.environ.get("PAIRING_CURVES_JSON")

# Verified bls12-184 parameters (pairing_curves.json & BLS12 seed u)
U_SEED = 0x73310B6C
P = 0xB551A9C27ACD335B8B8E94AB0BB5D9923DD44D82589C4F
R = 0xA7E999CCE302F6FF19CD85DE7627B71
H_COF = 0x1147088D2B281F93
A_COEFF = 0
B_COEFF = 4
G1 = (
    0x94A6A017EFA689D2F46948F928A1CFA6492077C843F6EA,
    0xFE45B7F3727EF4A4529787E7520947FCD77CC6A37C0B2,
)
# Verified D-type twist E'(F_{p^2}): y^2 = x^3 + 4/(2+i) generator Q
Q2 = (
    (
        0x5202962FBF61C88FDFC97F1B7EB567BA6203DF41857B02,
        0x56B38BE0BF9EF4388FE15F132DD6D0A7297E19A8CC9ED4,
    ),
    (
        0x82FFBCAF702DEFEB6826F4EC9F39AD7B006A1F2FE95419,
        0x5E8EA8E9B942E27A02E7F554CE7DCA3F97F3664CD5FFF4,
    ),
)
B_TWIST = (
    0x2443885A188F70ABE8B61DBBCF245EB6D92A75E6DE85AB,
    0x488710B4311EE157D16C3B779E48BD6DB254EBCDBD0B52,
)

# Validated Phase 3 divisor sizes 12 | d | (r - 1)
DIVISORS_D = (969252, 16629936, 267762768)

# Seven 58-bit NTT primes: (q_i, primitive_root, omega_{2^40}, -q_i^{-1} mod 2^64)
NTT_PRIMES = (
    (0x03FFEE0000000001, 3, 0x023F146965E0F4EC, 0x03FFEDFFFFFFFFFF),
    (0x03FFC70000000001, 11, 0x0194FA1F21CF3874, 0x03FFC6FFFFFFFFFF),
    (0x03FFC60000000001, 7, 0x0026B9FB7EDBB582, 0x03FFC5FFFFFFFFFF),
    (0x03FFBE0000000001, 3, 0x03375AD6CA9A7DC5, 0x03FFBDFFFFFFFFFF),
    (0x03FFB40000000001, 14, 0x00D4D7B3CD161E30, 0x03FFB3FFFFFFFFFF),
    (0x03FFAC0000000001, 3, 0x02C76146C0396348, 0x03FFABFFFFFFFFFF),
    (0x03FF7F0000000001, 3, 0x01DD0ECD3B599E54, 0x03FF7EFFFFFFFFFF),
)


# ---------------------------------------------------------------------------
# Primality & factoring helpers
# ---------------------------------------------------------------------------


def is_prime_u64(n):
    """Deterministic Miller-Rabin for all 64-bit unsigned integers."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    # Deterministic bases for all n < 2^64 (Sinclair / Sorenson-Webster)
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def is_probable_prime(n):
    """Miller-Rabin primality check for arbitrary integers (deterministic for 64-bit)."""
    if n < (1 << 64):
        return is_prime_u64(n)
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47):
        if n % p == 0:
            return False
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61):
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def factor_u64(n):
    """Factor a 64-bit positive integer into prime factors (trial div + Pollard rho)."""
    factors = {}

    def add_fac(p, e=1):
        factors[p] = factors.get(p, 0) + e

    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        while n % p == 0:
            add_fac(p)
            n //= p
    d = 41
    step = 2
    while d * d <= n and d < 100000:
        if n % d == 0:
            while n % d == 0:
                add_fac(d)
                n //= d
        d += step
        step = 6 - step if d > 43 else 2

    def split(m):
        if m == 1:
            return
        if is_probable_prime(m):
            add_fac(m)
            return
        c = 1
        while True:
            x = 2
            y = 2
            g = 1
            while g == 1:
                x = (x * x + c) % m
                y = (y * y + c) % m
                y = (y * y + c) % m
                g = math.gcd(abs(x - y), m)
            if g < m:
                split(g)
                split(m // g)
                return
            c += 1

    split(n)
    return factors


# ---------------------------------------------------------------------------
# Independent Python big-int tower field F_p -> F_{p^2} -> F_{p^6} -> F_{p^12}
# ---------------------------------------------------------------------------


def fp_inv(a):
    return pow(a % P, P - 2, P)


def fp2_add(a, b):
    return ((a[0] + b[0]) % P, (a[1] + b[1]) % P)


def fp2_sub(a, b):
    return ((a[0] - b[0]) % P, (a[1] - b[1]) % P)


def fp2_neg(a):
    return ((-a[0]) % P, (-a[1]) % P)


def fp2_mul(a, b):
    a0, a1 = a
    b0, b1 = b
    return ((a0 * b0 - a1 * b1) % P, (a0 * b1 + a1 * b0) % P)


def fp2_sqr(a):
    a0, a1 = a
    return ((a0 * a0 - a1 * a1) % P, (2 * a0 * a1) % P)


def fp2_conj(a):
    return (a[0] % P, (-a[1]) % P)


def fp2_inv(a):
    denom = fp_inv((a[0] * a[0] + a[1] * a[1]) % P)
    return ((a[0] * denom) % P, ((-a[1]) * denom) % P)


def fp2_mul_xi(a):
    # xi = 2 + i
    a0, a1 = a
    return ((2 * a0 - a1) % P, (a0 + 2 * a1) % P)


def fp2_pow(a, e):
    res = (1, 0)
    base = a
    while e:
        if e & 1:
            res = fp2_mul(res, base)
        base = fp2_sqr(base)
        e >>= 1
    return res


FP2_ZERO = (0, 0)
FP2_ONE = (1, 0)
XI = (2, 1)


def fp6_add(a, b):
    return (fp2_add(a[0], b[0]), fp2_add(a[1], b[1]), fp2_add(a[2], b[2]))


def fp6_sub(a, b):
    return (fp2_sub(a[0], b[0]), fp2_sub(a[1], b[1]), fp2_sub(a[2], b[2]))


def fp6_neg(a):
    return (fp2_neg(a[0]), fp2_neg(a[1]), fp2_neg(a[2]))


def fp6_mul(a, b):
    a0, a1, a2 = a
    b0, b1, b2 = b
    c0 = fp2_add(fp2_mul(a0, b0), fp2_mul_xi(fp2_add(fp2_mul(a1, b2), fp2_mul(a2, b1))))
    c1 = fp2_add(fp2_add(fp2_mul(a0, b1), fp2_mul(a1, b0)), fp2_mul_xi(fp2_mul(a2, b2)))
    c2 = fp2_add(fp2_add(fp2_mul(a0, b2), fp2_mul(a1, b1)), fp2_mul(a2, b0))
    return (c0, c1, c2)


def fp6_mul_v(a):
    return (fp2_mul_xi(a[2]), a[0], a[1])


def fp6_inv(a):
    a0, a1, a2 = a
    t0 = fp2_sub(fp2_sqr(a0), fp2_mul_xi(fp2_mul(a1, a2)))
    t1 = fp2_sub(fp2_mul_xi(fp2_sqr(a2)), fp2_mul(a0, a1))
    t2 = fp2_sub(fp2_sqr(a1), fp2_mul(a0, a2))
    det = fp2_add(fp2_mul(a0, t0), fp2_mul_xi(fp2_add(fp2_mul(a2, t1), fp2_mul(a1, t2))))
    inv_det = fp2_inv(det)
    return (fp2_mul(t0, inv_det), fp2_mul(t1, inv_det), fp2_mul(t2, inv_det))


FP6_ZERO = (FP2_ZERO, FP2_ZERO, FP2_ZERO)
FP6_ONE = (FP2_ONE, FP2_ZERO, FP2_ZERO)


def fp12_add(a, b):
    return (fp6_add(a[0], b[0]), fp6_add(a[1], b[1]))


def fp12_sub(a, b):
    return (fp6_sub(a[0], b[0]), fp6_sub(a[1], b[1]))


def fp12_mul(a, b):
    a0, a1 = a
    b0, b1 = b
    return (
        fp6_add(fp6_mul(a0, b0), fp6_mul_v(fp6_mul(a1, b1))),
        fp6_add(fp6_mul(a0, b1), fp6_mul(a1, b0)),
    )


def fp12_sqr(a):
    return fp12_mul(a, a)


def fp12_conj(a):
    return (a[0], fp6_neg(a[1]))


def fp12_inv(a):
    a0, a1 = a
    norm = fp6_sub(fp6_mul(a0, a0), fp6_mul_v(fp6_mul(a1, a1)))
    inv_norm = fp6_inv(norm)
    return (fp6_mul(a0, inv_norm), fp6_mul(fp6_neg(a1), inv_norm))


def fp12_pow(a, e):
    res = (FP6_ONE, FP6_ZERO)
    base = a
    while e:
        if e & 1:
            res = fp12_mul(res, base)
        base = fp12_sqr(base)
        e >>= 1
    return res


FP12_ONE = (FP6_ONE, FP6_ZERO)

# Frobenius constants xi^{j*(p-1)/6} in F_{p^2}
XI_FROB = tuple(fp2_pow(XI, j * (P - 1) // 6) for j in range(6))


def fp12_frob(a):
    c0, c1 = a
    nc0 = (
        fp2_conj(c0[0]),
        fp2_mul(fp2_conj(c0[1]), XI_FROB[2]),
        fp2_mul(fp2_conj(c0[2]), XI_FROB[4]),
    )
    nc1 = (
        fp2_mul(fp2_conj(c1[0]), XI_FROB[1]),
        fp2_mul(fp2_conj(c1[1]), XI_FROB[3]),
        fp2_mul(fp2_conj(c1[2]), XI_FROB[5]),
    )
    return (nc0, nc1)


# ---------------------------------------------------------------------------
# Elliptic curve groups E(F_p) and E'(F_{p^2}), plus Optimal Ate pairing
# ---------------------------------------------------------------------------


def g1_add(P1, P2):
    if P1 is None:
        return P2
    if P2 is None:
        return P1
    x1, y1 = P1
    x2, y2 = P2
    if x1 == x2:
        if (y1 + y2) % P == 0:
            return None
        lam = (3 * x1 * x1 + A_COEFF) * pow(2 * y1, -1, P) % P
    else:
        lam = (y2 - y1) * pow(x2 - x1, -1, P) % P
    x3 = (lam * lam - x1 - x2) % P
    return (x3, (lam * (x1 - x3) - y1) % P)


def g1_mul(k, P1):
    res = None
    base = P1
    while k:
        if k & 1:
            res = g1_add(res, base)
        base = g1_add(base, base)
        k >>= 1
    return res


def g2_add(P1, P2):
    if P1 is None:
        return P2
    if P2 is None:
        return P1
    x1, y1 = P1
    x2, y2 = P2
    if x1 == x2:
        if fp2_add(y1, y2) == FP2_ZERO:
            return None
        num = fp2_mul((3, 0), fp2_sqr(x1))
        den = fp2_mul((2, 0), y1)
        lam = fp2_mul(num, fp2_inv(den))
    else:
        lam = fp2_mul(fp2_sub(y2, y1), fp2_inv(fp2_sub(x2, x1)))
    x3 = fp2_sub(fp2_sub(fp2_sqr(lam), x1), x2)
    y3 = fp2_sub(fp2_mul(lam, fp2_sub(x1, x3)), y1)
    return (x3, y3)


def g2_mul(k, P1):
    res = None
    base = P1
    while k:
        if k & 1:
            res = g2_add(res, base)
        base = g2_add(base, base)
        k >>= 1
    return res


def optimal_ate_pairing(P_pt, Q_pt):
    """Independent reference Optimal Ate pairing e: E(F_p)[r] x E'(F_{p^2})[r] -> G_T."""
    if P_pt is None or Q_pt is None:
        return FP12_ONE
    xp, yp = P_pt
    xq, yq = Q_pt

    def eval_line(T_pt, S_pt, is_dbl):
        xt, yt = T_pt
        if is_dbl:
            lam = fp2_mul(fp2_mul((3, 0), fp2_sqr(xt)), fp2_inv(fp2_mul((2, 0), yt)))
            xs, ys = xt, yt
        else:
            xs, ys = S_pt
            lam = fp2_mul(fp2_sub(ys, yt), fp2_inv(fp2_sub(xs, xt)))
        c0 = ((yp % P, 0), FP2_ZERO, FP2_ZERO)
        c1 = (
            fp2_neg(fp2_mul(lam, (xp % P, 0))),
            fp2_sub(fp2_mul(lam, xs), ys),
            FP2_ZERO,
        )
        return (c0, c1)

    T = Q_pt
    f = FP12_ONE
    for bit_idx in range(U_SEED.bit_length() - 2, -1, -1):
        f = fp12_mul(fp12_sqr(f), eval_line(T, T, True))
        T = g2_add(T, T)
        if (U_SEED >> bit_idx) & 1:
            f = fp12_mul(f, eval_line(T, Q_pt, False))
            T = g2_add(T, Q_pt)

    # Final exponentiation: f^{(p^12 - 1)/r}
    # Easy part: f^{(p^6 - 1)(p^2 + 1)}, then hard part (p^4 - p^2 + 1) // r
    f = fp12_mul(fp12_conj(f), fp12_inv(f))
    f = fp12_mul(fp12_frob(fp12_frob(f)), f)
    hard_exp = (P ** 4 - P ** 2 + 1) // R
    assert (P ** 4 - P ** 2 + 1) % R == 0
    return fp12_pow(f, hard_exp)


# ---------------------------------------------------------------------------
# Independent Python prop:torus12 vs direct F_{p^12} expansion
# ---------------------------------------------------------------------------


def fp_poly_mul(a, b):
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai == 0:
            continue
        for j, bj in enumerate(b):
            res[i + j] = (res[i + j] + ai * bj) % P
    return res


def fp_poly_add(a, b):
    n = max(len(a), len(b))
    res = [0] * n
    for i in range(n):
        va = a[i] if i < len(a) else 0
        vb = b[i] if i < len(b) else 0
        res[i] = (va + vb) % P
    return res


def fp_poly_sub(a, b):
    n = max(len(a), len(b))
    res = [0] * n
    for i in range(n):
        va = a[i] if i < len(a) else 0
        vb = b[i] if i < len(b) else 0
        res[i] = (va - vb) % P
    return res


def fp12_poly_mul(a, b):
    res = [(FP6_ZERO, FP6_ZERO)] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            res[i + j] = fp12_add(res[i + j], fp12_mul(ai, bj))
    return res


def direct_fp12_orbit_leaf(omega, nu):
    """Direct F_{p^12} rational sum sum_{t=0}^{11} nu^{p^t} / (1 - omega^{p^t} X) = N(X)/D(X)."""
    omegas = [omega]
    nus = [nu]
    for _ in range(11):
        omegas.append(fp12_frob(omegas[-1]))
        nus.append(fp12_frob(nus[-1]))

    # Build prefix and suffix products of (1 - omega_t * X)
    lin = [[FP12_ONE, fp12_sub((FP6_ZERO, FP6_ZERO), om)] for om in omegas]
    pref = [[FP12_ONE]]
    for f in lin:
        pref.append(fp12_poly_mul(pref[-1], f))
    suff = [None] * 13
    suff[12] = [FP12_ONE]
    for t in range(11, -1, -1):
        suff[t] = fp12_poly_mul(lin[t], suff[t + 1])

    D_fp12 = pref[12]
    N_fp12 = [(FP6_ZERO, FP6_ZERO)] * 12
    for t in range(12):
        prod_excl = fp12_poly_mul(pref[t], suff[t + 1])
        for k in range(12):
            N_fp12[k] = fp12_add(N_fp12[k], fp12_mul(nus[t], prod_excl[k]))

    # Assert every coefficient of D_fp12 and N_fp12 lies in F_p
    def extract_fp(c):
        assert c[1] == FP6_ZERO, "Nonzero w component in F_p polynomial"
        assert c[0][1] == FP2_ZERO and c[0][2] == FP2_ZERO, "Nonzero v component"
        assert c[0][0][1] == 0, "Nonzero i component"
        return c[0][0][0]

    D = [extract_fp(c) for c in D_fp12]
    N = [extract_fp(c) for c in N_fp12]
    assert len(D) == 13 and D[0] == 1 and D[12] == 1
    return N, D


def torus12_prop_leaf(omega, nu):
    """Independent Python implementation of prop:torus12 denominator & trace-12 numerator."""
    # tau = omega + omega^{-1} = 2 * omega_c0 in F_{p^6}
    tau = fp6_add(omega[0], omega[0])
    tau0, tau1, tau2 = tau

    a1 = fp2_mul((3, 0), tau0)
    a2 = fp2_mul((3, 0), fp2_sub(fp2_sqr(tau0), fp2_mul_xi(fp2_mul(tau1, tau2))))
    a3 = fp2_sub(fp2_sub(fp2_sqr(a1), fp2_mul((2, 0), a2)), (4, 0))

    # P3(Z) = Z^3 - a1*Z^2 + a2*Z - a3; U6(Z) = P3(Z) * conj(P3(Z)) in F_p[Z]
    # p3_c = [-a3, a2, -a1, 1]
    p3 = [fp2_neg(a3), a2, fp2_neg(a1), FP2_ONE]
    p3_conj = [fp2_conj(c) for c in p3]
    U6 = [0] * 7
    for i in range(4):
        for j in range(4):
            prod = fp2_mul(p3[i], p3_conj[j])
            U6[i + j] = (U6[i + j] + prod[0]) % P

    # Expand D_leaf(X) = X^6 * U6(X + X^{-1})
    # Basis P_k(X) = X^6 * (X + X^{-1})^k
    # First compute powers of (X + X^{-1}): T_k(X) = X^k * (X + X^{-1})^k = (X^2 + 1)^k
    D_leaf = [0] * 13
    t_pow = [1]  # (X^2 + 1)^k
    for k in range(7):
        shift = 6 - k
        for idx, coeff in enumerate(t_pow):
            D_leaf[shift + idx] = (D_leaf[shift + idx] + U6[k] * coeff) % P
        t_pow = fp_poly_mul(t_pow, [1, 0, 1])

    # Numerator: A = 2*nu_c0, B = 2*(nu*conj(omega))_c0 in F_{p^6}
    A = fp6_add(nu[0], nu[0])
    nu_wbar = fp12_mul(nu, fp12_conj(omega))
    B = fp6_add(nu_wbar[0], nu_wbar[0])

    # Synthetic division of U6(Z) by (Z - tau) in F_{p^6}[Z]
    c = [FP6_ZERO] * 6
    c[5] = FP6_ONE
    for k in range(4, -1, -1):
        u_fp6 = ((U6[k + 1], 0), FP2_ZERO, FP2_ZERO)
        c[k] = fp6_add(u_fp6, fp6_mul(c[k + 1], tau))

    def tr_fp6_fp(x):
        return (6 * x[0][0]) % P

    qA = [tr_fp6_fp(fp6_mul(A, c[k])) for k in range(6)]
    qB = [tr_fp6_fp(fp6_mul(B, c[k])) for k in range(6)]

    # N_leaf(X) = sum_{k=0}^5 qA[k] * X^5 * (X + X^{-1})^k - sum_{k=0}^5 qB[k] * X^6 * (X + X^{-1})^k
    N_leaf = [0] * 12
    t_pow = [1]
    for k in range(6):
        shift_a = 5 - k
        shift_b = 6 - k
        for idx, coeff in enumerate(t_pow):
            if shift_a + idx < 12:
                N_leaf[shift_a + idx] = (N_leaf[shift_a + idx] + qA[k] * coeff) % P
            if shift_b + idx < 12:
                N_leaf[shift_b + idx] = (N_leaf[shift_b + idx] - qB[k] * coeff) % P
        t_pow = fp_poly_mul(t_pow, [1, 0, 1])

    return N_leaf, D_leaf


# ---------------------------------------------------------------------------
# Test Stages
# ---------------------------------------------------------------------------


def test_pairing_curves_json_and_params():
    t0 = time.time()
    # 1. Cross-check local pairing_curves.json if present & readable
    raw_json = None
    try:
        if LOCAL_PAIRING_JSON and Path(LOCAL_PAIRING_JSON).exists():
            raw_json = Path(LOCAL_PAIRING_JSON).read_text(encoding="utf-8")
    except OSError:
        raw_json = None

    if raw_json is not None:
        data = json.loads(raw_json)
        entry = data["bls12-184"]["curve"]
        ph = entry["parametersHex"]
        assert int(ph["p"], 16) == P
        assert int(ph["a"], 16) == A_COEFF
        assert int(ph["b"], 16) == B_COEFF
        assert int(ph["n"], 16) == R
        assert int(ph["h"], 16) == H_COF
        assert int(ph["gx"], 16) == G1[0]
        assert int(ph["gy"], 16) == G1[1]
        assert entry["embeddingDegree"] == 12
        assert entry["fieldBits"] == 184
        assert entry["bits"] == 124
        print(f"[PASS] Stage 1a: pairing_curves.json bls12-184 parameters match ({time.time() - t0:.2f}s)")
    else:
        print("[SKIP] Stage 1a: pairing_curves.json not accessible/present; using embedded reference parameters")

    # 2. Curve equations, primality, embedding degree, divisors, Montgomery constants
    assert P.bit_length() == 184
    assert R.bit_length() == 124
    assert is_probable_prime(P), "p is not prime"
    assert is_probable_prime(R), "r is not prime"
    assert P % 4 == 3 and P % 12 == 7 and P % 8 == 7
    assert ((U_SEED - 1) ** 2 * (U_SEED ** 4 - U_SEED ** 2 + 1)) // 3 + U_SEED == P
    assert U_SEED ** 4 - U_SEED ** 2 + 1 == R
    t_frob = U_SEED + 1
    assert P + 1 - t_frob == H_COF * R

    # Generator G on E: y^2 = x^3 + 4 mod p and order r
    assert (G1[1] ** 2 - (G1[0] ** 3 + A_COEFF * G1[0] + B_COEFF)) % P == 0
    assert g1_mul(R, G1) is None

    # Embedding degree k = f = 12 and p^6 == -1 mod r
    assert pow(P, 12, R) == 1
    for j in (1, 2, 3, 4, 6):
        assert pow(P, j, R) != 1, f"p^{j} == 1 mod r"
    assert pow(P, 6, R) == R - 1

    # Complete factorization of r - 1 and divisor checks
    r_m1_factors = {
        2: 4, 3: 1, 7: 1, 13: 1, 37: 2, 59: 1, 67: 1,
        1039: 2, 5171: 1, 465013: 2, 488893: 1,
    }
    prod_fac = 1
    for fac, exp in r_m1_factors.items():
        assert is_prime_u64(fac)
        prod_fac *= fac ** exp
    assert prod_fac == R - 1
    assert U_SEED ** 2 * (U_SEED - 1) * (U_SEED + 1) == R - 1
    for d in DIVISORS_D:
        assert d % 12 == 0, f"12 does not divide d={d}"
        assert (R - 1) % d == 0, f"d={d} does not divide r - 1"

    # Twist & xi = 2 + i checks
    assert fp2_pow((1, 1), (P * P - 1) // 2) == FP2_ONE, "1+i expected square in F_{p^2}"
    assert fp2_pow(XI, (P * P - 1) // 2) != FP2_ONE, "xi=2+i must be QNR in F_{p^2}"
    assert fp2_pow(XI, (P * P - 1) // 3) != FP2_ONE, "xi=2+i must be CNR in F_{p^2}"
    assert fp2_mul(B_TWIST, XI) == (4, 0)
    assert fp2_sub(fp2_mul(Q2[1], Q2[1]), fp2_add(fp2_mul(Q2[0], fp2_sqr(Q2[0])), B_TWIST)) == FP2_ZERO
    assert g2_mul(R, Q2) is None

    # Montgomery constants cross-check
    assert ((-pow(P, -1, 1 << 64)) % (1 << 64)) == 0x2B7C29EE43470551
    assert (1 << 192) % P == 0x4FD79CC0D4A293E833F05ACC7C9030C6CF9EB3310B9499
    assert (1 << 384) % P == 0x9B60E183C5FA2DA45B01A1FA7FC7A288E2B4203FD1FF19
    assert ((-pow(R, -1, 1 << 64)) % (1 << 64)) == 0xB0366BF2B8731A6F
    assert (1 << 256) % R == 0x357C93906A56138F716B579EBF0681C

    print(f"[PASS] Stage 1b: bls12-184 curve, divisors, twist & Montgomery constants verified ({time.time() - t0:.2f}s)")


def test_ntt_primes():
    t0 = time.time()
    q_prod = 1
    two40 = 1 << 40
    two58 = 1 << 58
    two64 = 1 << 64
    for idx, (q, prim_root, omega, neg_q_inv) in enumerate(NTT_PRIMES):
        assert q < two58, f"q_{idx} >= 2^58"
        assert (q - 1) % two40 == 0, f"q_{idx} - 1 not divisible by 2^40"
        assert is_prime_u64(q), f"q_{idx} failed deterministic Miller-Rabin"
        assert (q * neg_q_inv) % two64 == two64 - 1, f"q_{idx} Montgomery inverse mismatch"

        facs = factor_u64(q - 1)
        chk = 1
        for fac, exp in facs.items():
            chk *= fac ** exp
            assert pow(prim_root, (q - 1) // fac, q) != 1, (
                f"q_{idx}: {prim_root} not a primitive root (fails factor {fac})"
            )
        assert chk == q - 1

        exp_omega = pow(prim_root, (q - 1) >> 40, q)
        assert omega == exp_omega, f"q_{idx}: omega mismatch"
        assert pow(omega, 1 << 39, q) == q - 1
        assert pow(omega, two40, q) == 1
        q_prod *= q

    assert q_prod > (1 << 35) * ((P - 1) ** 2), "CRT product bound Q > 2^35 * (p-1)^2 failed"
    print(f"[PASS] Stage 2: 7x 58-bit NTT primes, primitive roots, omega_2^40 & CRT bound verified ({time.time() - t0:.2f}s)")


def test_python_pairing_and_torus12():
    t0 = time.time()
    # Sanity check Frobenius formula against p-th power in F_{p^12}
    sample = (
        ((123, 456), (789, 1011), (1213, 1415)),
        ((1617, 1819), (2021, 2223), (2425, 2627)),
    )
    assert fp12_frob(sample) == fp12_pow(sample, P), "fp12_frob != x^p"

    # Optimal Ate pairing e(G, Q)
    g = optimal_ate_pairing(G1, Q2)
    assert g != FP12_ONE, "e(G, Q) == 1"
    assert fp12_pow(g, R) == FP12_ONE, "e(G, Q)^r != 1"
    # Torus T_12(F_p) condition: g^{p^6 + 1} == 1 -> g^{p^6} == g^{-1} == conj(g)
    assert fp12_mul(fp12_pow(g, P ** 6), g) == FP12_ONE
    assert fp12_pow(g, P ** 6) == fp12_conj(g)

    # Bilinearity checks
    a = 0x123456789ABCDEF0123456789ABCDE % R
    b = 0x9876543210FEDCBA9876543210FEDC % R
    aG = g1_mul(a, G1)
    bQ = g2_mul(b, Q2)
    ab_mod_r = (a * b) % R
    e_aG_bQ = optimal_ate_pairing(aG, bQ)
    assert e_aG_bQ == fp12_pow(g, ab_mod_r), "Bilinearity e(aG, bQ) != e(G, Q)^(ab)"
    e_apbG_Q = optimal_ate_pairing(g1_add(aG, g1_mul(b, G1)), Q2)
    e_aG_Q = optimal_ate_pairing(aG, Q2)
    e_bG_Q = optimal_ate_pairing(g1_mul(b, G1), Q2)
    assert e_apbG_Q == fp12_mul(e_aG_Q, e_bG_Q), "Additivity in G1 failed"

    # Independent prop:torus12 cross-check against direct F_{p^12} expansion
    for s_exp, t_exp in ((1, 0), (7, 13), (1234567, 891011)):
        omega = fp12_pow(g, s_exp)
        nu = fp12_pow(g, t_exp)
        N_dir, D_dir = direct_fp12_orbit_leaf(omega, nu)
        N_tor, D_tor = torus12_prop_leaf(omega, nu)
        assert D_tor == D_dir, f"torus12 denominator mismatch for s={s_exp}"
        assert N_tor == N_dir, f"torus12 numerator mismatch for s={s_exp}, t={t_exp}"

    print(f"[PASS] Stage 3: Python Optimal Ate pairing bilinearity + prop:torus12 vs direct F_p12 ({time.time() - t0:.2f}s)")


def get_host_phys_ram_bytes():
    sysname = platform.system()
    if sysname == "Darwin":
        res = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip().isdigit():
            return int(res.stdout.strip())
    elif sysname == "Linux":
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return int(pages) * int(page_size)
        except (ValueError, OSError):
            pass
    return 0


def run_checked(cmd, timeout=None, label=None):
    t0 = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        msg = f"Command failed (rc={res.returncode}): {' '.join(map(str, cmd))}"
        if res.stdout:
            msg += f"\n--- stdout ---\n{res.stdout}"
        if res.stderr:
            msg += f"\n--- stderr ---\n{res.stderr}"
        raise AssertionError(msg)
    if label:
        print(f"[PASS] {label} ({time.time() - t0:.2f}s)")
    return res


def _run_cpp_build_and_suites(full=False):
    # 1. Cleanly build all binaries via Makefile
    run_checked(["make", "-C", str(SOLVER_DIR), "all"], timeout=300, label="Stage 4a: make -C solvers/bls12_184 all")

    # 2. Phase 1 unit tests
    run_checked([str(SOLVER_DIR / "test_phase1")], timeout=300, label="Stage 4b: test_phase1")

    # 3. Phase 2 unit tests
    run_checked([str(SOLVER_DIR / "test_phase2")], timeout=600, label="Stage 4c: test_phase2")

    # 4. Phase 3 E2E DLP tests
    p3_args = [str(SOLVER_DIR / "test_phase3_dlp")]
    if full:
        p3_args.extend(["--d-pow", "all"])
        p3_timeout = 1800
        p3_label = "Stage 4d: test_phase3_dlp --d-pow all"
    else:
        p3_args.append("--quick")
        p3_timeout = 300
        p3_label = "Stage 4d: test_phase3_dlp --quick"
    p3_res = run_checked(p3_args, timeout=p3_timeout, label=p3_label)
    assert "PASS" in (p3_res.stdout + p3_res.stderr), "test_phase3_dlp output missing PASS marker"

    # 4b. Phase 4 bucket-sort unit tests
    run_checked([str(SOLVER_DIR / "test_phase4_bucket")], timeout=300, label="Stage 4d2: test_phase4_bucket")

    # 5. ntt_bench --suite smoke --verify
    smoke_res = run_checked(
        [str(SOLVER_DIR / "ntt_bench"), "--suite", "smoke", "--verify"],
        timeout=300,
        label="Stage 4e: ntt_bench --suite smoke --verify",
    )
    smoke_lines = [ln.strip() for ln in smoke_res.stdout.splitlines() if ln.strip().startswith("k=")]
    found_k = {}
    for ln in smoke_lines:
        m_k = re.search(r"\bk=(\d+)\b", ln)
        m_eps = re.search(r"\belem_per_s=([0-9.eE+-]+)\b", ln)
        m_gbps = re.search(r"\bgb_per_s=([0-9.eE+-]+)\b", ln)
        assert m_k and m_eps and m_gbps, f"Malformed ntt_bench smoke line: {ln!r}"
        assert "verify=PASS" in ln, f"ntt_bench verification did not PASS: {ln!r}"
        assert float(m_eps.group(1)) > 0.0 and float(m_gbps.group(1)) > 0.0
        found_k[int(m_k.group(1))] = ln
    for expected_k in (20, 22, 24):
        assert expected_k in found_k, f"Missing k={expected_k} in ntt_bench smoke output"

    # 6. ntt_bench --suite epyc --dry-run
    dry_res = run_checked(
        [str(SOLVER_DIR / "ntt_bench"), "--suite", "epyc", "--dry-run"],
        timeout=60,
        label="Stage 4f: ntt_bench --suite epyc --dry-run",
    )
    dry_lines = [ln.strip() for ln in dry_res.stdout.splitlines() if ln.strip().startswith("k=")]
    dry_k = set()
    for ln in dry_lines:
        m_k = re.search(r"\bk=(\d+)\b", ln)
        assert m_k, f"Malformed ntt_bench dry-run line: {ln!r}"
        assert "dry_run=OK" in ln, f"Missing dry_run=OK in line: {ln!r}"
        dry_k.add(int(m_k.group(1)))
    assert dry_k == {33, 34, 35}, f"Expected k in {{33, 34, 35}}, got {dry_k}"

    # 7. RAM guard check on --k 33 (requires 64 GiB + scratch -> triggers exit 2 if RAM < ~71 GiB)
    phys_ram = get_host_phys_ram_bytes()
    k33_bytes = 8 * (1 << 33)
    if phys_ram > 0 and k33_bytes * 10 > phys_ram * 9:
        t0 = time.time()
        guard_res = subprocess.run(
            [str(SOLVER_DIR / "ntt_bench"), "--k", "33", "--no-verify"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert guard_res.returncode == 2, (
            f"Expected RAM guard exit code 2 on --k 33 (host RAM={phys_ram / (1 << 30):.2f} GiB), "
            f"got {guard_res.returncode}: stdout={guard_res.stdout!r} stderr={guard_res.stderr!r}"
        )
        assert "RAM guard" in guard_res.stderr or "exceeds" in guard_res.stderr, (
            f"Expected clear RAM guard message on stderr, got: {guard_res.stderr!r}"
        )
        print(f"[PASS] Stage 4g: ntt_bench RAM guard exited 2 on --k 33 ({time.time() - t0:.2f}s)")
    else:
        print(f"[SKIP] Stage 4g: host RAM ({phys_ram / (1 << 30):.1f} GiB) >= 90% threshold for k=33")

    # 8. Cyclic-correlation solver selftest (includes blind s=0 and s!=0 Frobenius orbit tests,
    #    empty-vector guard, cached-omega parity, CAND_730B_P20 Cooley-Tukey+Rader, and streaming)
    cc_bin = str(SOLVER_DIR / "bls12_184_cc")
    cc_res = run_checked(
        [cc_bin, "selftest"],
        timeout=300,
        label="Stage 4h: bls12_184_cc selftest",
    )
    for marker in (
        "[PASS] 7. CAND_730B_P20",
        "[PASS] 8. SignedComb184",
        "[PASS] 9. CAND_730B_P20 PrimeCorrPlan",
        "[PASS] 10a. Disk crash-resume E2E",
        "[PASS] 10b. Fused Phase 1-4 out-of-core streaming",
        "[PASS] 10c. Freeze-and-Stream eviction",
        "ALL BLS12-184 CYCLIC-CORRELATION TESTS PASSED!",
    ):
        assert marker in cc_res.stdout, f"Missing marker {marker!r} in bls12_184_cc selftest"

    # 9. Campaign plan, CAND_730B_P20 / PI6 --dry-run, io_bench, & resumable disk/streaming CLI
    plan_res = run_checked(
        [cc_bin, "plan"],
        timeout=30,
        label="Stage 4i: bls12_184_cc plan",
    )
    assert "BLS12_184_756G_P24" in plan_res.stdout and "CAND_730B_P20" in plan_res.stdout

    dry_730 = run_checked(
        [cc_bin, "run", "--preset", "CAND_730B_P20", "--mode", "opta-fz10", "--m0", "6", "--dry-run"],
        timeout=30,
        label="Stage 4j: bls12_184_cc run --preset CAND_730B_P20 --dry-run",
    )
    assert "CAND_730B_P20" in dry_730.stdout
    assert "PrimeCorrPlan verified (8 primes, n1=124579" in dry_730.stdout
    assert "P=1048576" in dry_730.stdout

    dry_full = run_checked(
        [cc_bin, "run", "--preset", "full", "--mode", "opta-gcs87", "--dry-run"],
        timeout=30,
        label="Stage 4k: bls12_184_cc run --preset full --dry-run",
    )
    assert "BLS12_184_756G_P24" in dry_full.stdout
    assert "PrimeCorrPlan verified (9 primes, n1=9916" in dry_full.stdout

    with tempfile.TemporaryDirectory(prefix="bls12_184_cc_cli_") as td:
        tdir = Path(td)
        io_dir = tdir / "io"
        io_res = run_checked(
            [cc_bin, "io_bench", str(io_dir), "8"],
            timeout=60,
            label="Stage 4l: bls12_184_cc io_bench",
        )
        assert "Sequential write: [ok]" in io_res.stdout and "Sequential read:  [ok]" in io_res.stdout

        w_resume = tdir / "run_resume"
        r1 = run_checked(
            [cc_bin, "run", "--preset", "test", "--mode", "opta-gcs87", "--work-dir", str(w_resume),
             "--threads", "4", "--max-tiles", "1", "--quiet"],
            timeout=120,
            label="Stage 4m1: bls12_184_cc run --preset test --max-tiles 1",
        )
        assert "Checkpointed after 1 tile(s)" in r1.stdout
        r2 = run_checked(
            [cc_bin, "run", "--preset", "test", "--mode", "opta-gcs87", "--work-dir", str(w_resume),
             "--threads", "4", "--resume", "--quiet"],
            timeout=120,
            label="Stage 4m2: bls12_184_cc run --preset test --resume",
        )
        assert "Campaign disk E2E SOLVED!" in r2.stdout

        w_stream = tdir / "run_stream_fz10"
        r3 = run_checked(
            [cc_bin, "run", "--preset", "test-stream", "--mode", "opta-fz10", "--work-dir", str(w_stream),
             "--threads", "4", "--m0", "2", "--max-tiles", "2", "--shards", "16", "--stripe-cols", "16", "--quiet"],
            timeout=120,
            label="Stage 4n: bls12_184_cc run --preset test-stream --mode opta-fz10",
        )
        assert "test-stream (opta-fz10) finished 2 tile(s)" in r3.stdout


def test_cpp_build_and_suites():
    _run_cpp_build_and_suites(full=False)


def run_sanitizers():
    cxx = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    assert cxx, "No C++ compiler found for sanitizer checks"
    env = os.environ.copy()
    env["ASAN_OPTIONS"] = "detect_leaks=0:abort_on_error=1"
    env["UBSAN_OPTIONS"] = "print_stacktrace=1"
    flags = [
        cxx, "-O2", "-g", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-pthread",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-fno-sanitize-recover=undefined",
    ]
    bn128_cc_dir = ROOT / "solvers" / "bn128_cc"
    with tempfile.TemporaryDirectory(prefix="bls12_184_san_") as td:
        tmp = Path(td)
        targets = [
            ("test_phase1", SOLVER_DIR / "test_phase1.cpp", [], []),
            ("test_phase2", SOLVER_DIR / "test_phase2.cpp", [], []),
            ("test_phase3_dlp", SOLVER_DIR / "test_phase3_dlp.cpp", ["--quick"], []),
            ("test_phase4_bucket", SOLVER_DIR / "test_phase4_bucket.cpp", [], []),
            ("bls12_184_cc", SOLVER_DIR / "bls12_184_cc.cpp", ["selftest"], [f"-I{bn128_cc_dir}"]),
        ]
        for name, src, run_args, extra_flags in targets:
            t0 = time.time()
            exe = tmp / f"{name}_san"
            subprocess.run([*flags, *extra_flags, str(src), "-o", str(exe)], check=True, env=env)
            res = subprocess.run([str(exe), *run_args], capture_output=True, text=True, env=env, timeout=600)
            if res.returncode != 0:
                raise AssertionError(
                    f"Sanitizer check failed for {name} (rc={res.returncode}):\n"
                    f"{res.stdout}\n{res.stderr}"
                )
            print(f"[PASS] Stage 5 ({name} ASan+UBSan) ({time.time() - t0:.2f}s)")


def main():
    parser = argparse.ArgumentParser(description="Black-box acceptance tests for solvers/bls12_184")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--quick", action="store_true", help="Run test_phase3_dlp --quick (default)")
    group.add_argument("--full", action="store_true", help="Run test_phase3_dlp --d-pow all (includes d ~ 2^24, 2^28)")
    parser.add_argument("--sanitizers", action="store_true", help="Also build and run ASan+UBSan checks")
    parser.add_argument("--skip-cpp", action="store_true", help="Run only independent Python big-int checks")
    args = parser.parse_args()

    t0 = time.time()
    test_pairing_curves_json_and_params()
    test_ntt_primes()
    test_python_pairing_and_torus12()
    if not args.skip_cpp:
        _run_cpp_build_and_suites(full=args.full)
    if args.sanitizers:
        run_sanitizers()
    print(f"\nALL BLS12-184 ACCEPTANCE TESTS PASSED in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
