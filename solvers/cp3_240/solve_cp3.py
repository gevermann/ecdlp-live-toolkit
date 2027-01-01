#!/usr/bin/env python3
"""Clean-room MIT online solver for CP3-240 (Cocks-Pinch k=3, Conjugation NFS).

Bridges:
  - Tate pairing e_r(P, T) in F_p[w]/(w^3 + 3w + 1) (cp3_algebra.py)
  - Exact field isomorphism psi: F_p[w]/(w^3 + 3w + 1) -> F_p[x]/(poly1(x) mod P)
  - Stage-5A 6D exact-Fraction LLL rational reconstruction in F_p[x]/(poly1(x) mod P)
  - CADO-NFS reconstructlog-dl log table loader + individual-log verification harness
"""
import argparse
from collections import Counter, deque
import ctypes
from fractions import Fraction
import math
import os
import platform
import random
import struct
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cp3_algebra as c3
import fold_galois3 as fg3

P = c3.P
R = c3.R
CP3_TABLE_MAGIC = b"CP3FB03\x00"
CP3_TABLE_MAGIC_V4 = b"CP3FB04\x00"
CP3_TABLE_MAGIC_V2 = b"CP3FB02\x00"
_ISO_CACHE = {}


def _load_cp3_fast():
    if os.environ.get("CP3_NO_FAST") == "1":
        return None
    ext = "dylib" if platform.system() == "Darwin" else "so"
    lib_path = HERE / f"libcp3_fast.{ext}"
    if not lib_path.exists():
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
    except OSError:
        return None
    lib.cp3_lll_reduce_hex.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t,
    ]
    lib.cp3_lll_reduce_hex.restype = ctypes.c_int
    return lib


_CP3_FAST_LIB = _load_cp3_fast()


def load_poly(path):
    """Parse a CADO-NFS .poly file and return (n, f_coeffs, g_coeffs)."""
    lines = [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    kv = dict(ln.split(": ", 1) for ln in lines)
    n = int(kv["n"])
    f = [int(x) for x in kv["poly0"].split(",")]
    g = [int(x) for x in kv["poly1"].split(",")]
    return n, f, g


def monic_mod_p(poly):
    """Return monic reduction of poly mod P."""
    inv_lc = pow(poly[-1] % P, -1, P)
    return [(c * inv_lc) % P for c in poly]


# ---------------- Arithmetic in K = F_p[x] / (g_monic(x)), deg(g_monic) = 3 ----------------
def gfp3_add(a, b):
    return ((a[0] + b[0]) % P, (a[1] + b[1]) % P, (a[2] + b[2]) % P)


def gfp3_sub(a, b):
    return ((a[0] - b[0]) % P, (a[1] - b[1]) % P, (a[2] - b[2]) % P)


def gfp3_mul(a, b, g_m):
    """Multiply two elements in F_p[x] / (x^3 + g2*x^2 + g1*x + g0)."""
    g0, g1, g2 = g_m[0], g_m[1], g_m[2]
    c0 = a[0] * b[0]
    c1 = a[0] * b[1] + a[1] * b[0]
    c2 = a[0] * b[2] + a[1] * b[1] + a[2] * b[0]
    c3 = a[1] * b[2] + a[2] * b[1]
    c4 = a[2] * b[2]
    # Reduce x^4 = -g2*x^3 - g1*x^2 - g0*x
    c3 -= c4 * g2
    c2 -= c4 * g1
    c1 -= c4 * g0
    # Reduce x^3 = -g2*x^2 - g1*x - g0
    c2 -= c3 * g2
    c1 -= c3 * g1
    c0 -= c3 * g0
    return (c0 % P, c1 % P, c2 % P)


def gfp3_inv(a, g_m):
    """Invert a in F_p[x]/(g_m(x)) via extended Euclidean algorithm over F_p[x]."""
    u = list(a)
    while len(u) > 1 and u[-1] == 0:
        u.pop()
    v = list(g_m)
    s0, s1 = [1], [0]
    while any(v):
        # polynomial division u = q*v + r
        r = list(u)
        q = [0] * max(1, len(u) - len(v) + 1)
        inv_lv = pow(v[-1], -1, P)
        while len(r) >= len(v) and any(r):
            c = (r[-1] * inv_lv) % P
            off = len(r) - len(v)
            q[off] = c
            for i in range(len(v)):
                r[off + i] = (r[off + i] - c * v[i]) % P
            while len(r) > 1 and r[-1] == 0:
                r.pop()
        # s_next = s0 - q*s1
        qs1 = c3._poly_mul(q, s1, P)
        n = max(len(s0), len(qs1))
        s2 = [((s0[i] if i < len(s0) else 0) - (qs1[i] if i < len(qs1) else 0)) % P for i in range(n)]
        while len(s2) > 1 and s2[-1] == 0:
            s2.pop()
        u, v = v, r
        s0, s1 = s1, s2
    assert len(u) == 1 and u[0] != 0, "element not invertible in F_{p^3}"
    inv_u = pow(u[0], -1, P)
    res = [(c * inv_u) % P for c in s0]
    res = c3._poly_mod(res, g_m, P)
    while len(res) < 3:
        res.append(0)
    return (res[0], res[1], res[2])


def gfp3_pow(a, e, g_m):
    res = (1, 0, 0)
    b = a
    while e:
        if e & 1:
            res = gfp3_mul(res, b, g_m)
        b = gfp3_mul(b, b, g_m)
        e >>= 1
    return res


# ---------------- Polynomial arithmetic over K = F_p[x]/(g_m(x)) for Cantor-Zassenhaus ----------------
def _kpoly_trim(p):
    p = list(p)
    while len(p) > 1 and p[-1] == (0, 0, 0):
        p.pop()
    return p


def _kpoly_mod(a, m, g_m):
    a = _kpoly_trim(a)
    m = _kpoly_trim(m)
    inv_lm = gfp3_inv(m[-1], g_m)
    while len(a) >= len(m) and a[-1] != (0, 0, 0):
        c = gfp3_mul(a[-1], inv_lm, g_m)
        off = len(a) - len(m)
        for i in range(len(m)):
            a[off + i] = gfp3_sub(a[off + i], gfp3_mul(c, m[i], g_m))
        a = _kpoly_trim(a)
    return a


def _kpoly_mul_mod(a, b, m, g_m):
    r = [(0, 0, 0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x == (0, 0, 0):
            continue
        for j, y in enumerate(b):
            if y == (0, 0, 0):
                continue
            r[i + j] = gfp3_add(r[i + j], gfp3_mul(x, y, g_m))
    return _kpoly_mod(r, m, g_m)


def _kpoly_powmod(base, e, m, g_m):
    res = [(1, 0, 0)]
    b = _kpoly_mod(base, m, g_m)
    while e:
        if e & 1:
            res = _kpoly_mul_mod(res, b, m, g_m)
        b = _kpoly_mul_mod(b, b, m, g_m)
        e >>= 1
    return res


def _kpoly_gcd(a, b, g_m):
    a, b = _kpoly_trim(a), _kpoly_trim(b)
    while not (len(b) == 1 and b[0] == (0, 0, 0)):
        a, b = b, _kpoly_mod(a, b, g_m)
    inv_la = gfp3_inv(a[-1], g_m)
    return [gfp3_mul(c, inv_la, g_m) for c in a]


def find_field_isomorphism(g_m):
    """Find a root w0 in F_p[x]/(g_m(x)) of T^3 + C1*T + C0 == 0 via Cantor-Zassenhaus (cached).

    Defines the exact field isomorphism psi: F_p[w]/(w^3 + C1*w + C0) -> F_p[x]/(g_m(x))
    via psi(a0 + a1*w + a2*w^2) = a0 + a1*w0 + a2*w0^2.
    """
    cache_key = tuple(g_m)
    if cache_key in _ISO_CACHE:
        return _ISO_CACHE[cache_key]
    H = [(c3.C0 % P, 0, 0), (c3.C1 % P, 0, 0), (0, 0, 0), (1, 0, 0)]
    exp_half = (P**3 - 1) // 2
    cur = H
    for seed in range(1, 50):
        s = (seed % P, 1, (seed * 7) % P)
        pw = _kpoly_powmod([s, (1, 0, 0)], exp_half, cur, g_m)
        pw[0] = gfp3_sub(pw[0], (1, 0, 0))
        g = _kpoly_gcd(cur, pw, g_m)
        if 1 < len(g) < len(cur):
            cur = g if len(g) == 2 else _kpoly_gcd(cur, g, g_m)
            if len(g) == 2:
                w0 = gfp3_sub((0, 0, 0), g[0])
                w0_3 = gfp3_mul(gfp3_mul(w0, w0, g_m), w0, g_m)
                val = gfp3_add(gfp3_add(w0_3, gfp3_mul((c3.C1, 0, 0), w0, g_m)), (c3.C0, 0, 0))
                assert val == (0, 0, 0), "Cantor-Zassenhaus root check failed"
                _ISO_CACHE[cache_key] = w0
                return w0
    raise RuntimeError("Cantor-Zassenhaus failed to split cubic")


def apply_iso(elem_w, w0, g_m):
    """Map elem_w = (a0, a1, a2) in F_p[w]/(w^3+3w+1) to F_p[x]/(g_m(x))."""
    a0, a1, a2 = elem_w
    w0_2 = gfp3_mul(w0, w0, g_m)
    t0 = (a0 % P, 0, 0)
    t1 = tuple((a1 * c) % P for c in w0)
    t2 = tuple((a2 * c) % P for c in w0_2)
    return gfp3_add(gfp3_add(t0, t1), t2)


# ---------------- Stage-5A 6D incremental exact-Fraction LLL rational reconstruction ----------------
def _lll_reduce_fast(basis, delta=Fraction(99, 100)):
    """C++20/GMP integer-scaled LLL fast path; returns None if unavailable or rank-deficient."""
    if _CP3_FAST_LIB is None or not basis:
        return None
    n = len(basis)
    m = len(basis[0])
    if n <= 1:
        return [list(v) for v in basis]
    delta_f = Fraction(delta)
    if not (Fraction(1, 4) < delta_f < 1):
        raise ValueError(f"LLL delta must be in (1/4, 1), got {delta_f}")
    if delta_f.numerator > 0x7FFFFFFF or delta_f.denominator > 0x7FFFFFFF:
        return None
    in_bytes = " ".join(f"{int(x):x}" for row in basis for x in row).encode("ascii")
    cap = max(16384, len(in_bytes) * 2 + 256)
    out_buf = ctypes.create_string_buffer(cap)
    rc = _CP3_FAST_LIB.cp3_lll_reduce_hex(
        in_bytes, n, m, int(delta_f.numerator), int(delta_f.denominator), out_buf, cap,
    )
    if rc < -1:
        cap = -rc + 64
        out_buf = ctypes.create_string_buffer(cap)
        rc = _CP3_FAST_LIB.cp3_lll_reduce_hex(
            in_bytes, n, m, int(delta_f.numerator), int(delta_f.denominator), out_buf, cap,
        )
    if rc < 0:
        return None
    vals = [int(tok, 16) for tok in out_buf.value.decode("ascii").split()]
    if len(vals) != n * m:
        return None
    return [vals[i * m : (i + 1) * m] for i in range(n)]


def _lll_reduce(basis, delta=Fraction(99, 100), use_fast=True):
    """Exact rational (Fraction) LLL with incremental row Gram-Schmidt updates (GMP fast path)."""
    if use_fast:
        fast_res = _lll_reduce_fast(basis, delta=delta)
        if fast_res is not None:
            return fast_res
    n = len(basis)
    m = len(basis[0])
    B = [list(v) for v in basis]
    Bo = [[Fraction(0)] * m for _ in range(n)]
    mu = [[Fraction(0)] * n for _ in range(n)]
    Bnorm = [Fraction(0)] * n

    def update_gs_from(start):
        for i in range(start, n):
            v = [Fraction(x) for x in B[i]]
            for j in range(i):
                if Bnorm[j] > 0:
                    mu[i][j] = sum(v[t] * Bo[j][t] for t in range(m)) / Bnorm[j]
                    for t in range(m):
                        v[t] -= mu[i][j] * Bo[j][t]
                else:
                    mu[i][j] = Fraction(0)
            Bo[i] = v
            Bnorm[i] = sum(x * x for x in v)

    update_gs_from(0)
    k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            if abs(mu[k][j]) > Fraction(1, 2):
                q = round(mu[k][j])
                if q != 0:
                    for t in range(m):
                        B[k][t] -= q * B[j][t]
                    # Only mu[k][0..j] changes; Bo[k] and Bnorm[k] are invariant under row-j subtraction!
                    for l in range(j):
                        mu[k][l] -= q * mu[j][l]
                    mu[k][j] -= q
        if Bnorm[k] >= (delta - mu[k][k - 1] ** 2) * Bnorm[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            update_gs_from(k - 1)
            k = max(k - 1, 1)
    return B


def stage5a_lll_lift(z, g_m):
    """Lift z in F_p[x]/(g_m(x)) to short degree-<=2 polynomials A(x), B(x) in Z[x] with A == z*B mod (g_m, P)."""
    basis_e = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    Mz = [list(gfp3_mul(e, z, g_m)) for e in basis_e]
    basis = [
        [P, 0, 0, 0, 0, 0],
        [0, P, 0, 0, 0, 0],
        [0, 0, P, 0, 0, 0],
        [Mz[0][0], Mz[0][1], Mz[0][2], 1, 0, 0],
        [Mz[1][0], Mz[1][1], Mz[1][2], 0, 1, 0],
        [Mz[2][0], Mz[2][1], Mz[2][2], 0, 0, 1],
    ]
    red = _lll_reduce(basis)
    out = []
    for v in red:
        A_p = (v[0], v[1], v[2])
        B_p = (v[3], v[4], v[5])
        if B_p == (0, 0, 0):
            continue
        A_mod = tuple(c % P for c in A_p)
        B_mod = tuple(c % P for c in B_p)
        if gfp3_mul(B_mod, z, g_m) != A_mod:
            continue
        max_bits = max(abs(x).bit_length() for x in v)
        out.append((A_p, B_p, max_bits))
    out.sort(key=lambda t: t[2])
    return out


def guillevic_side0_lift(z, g_m):
    """Guillevic projective degree-5 LLL lift on side 0 (poly0, deg 6, O(1) coeffs).

    Finds short degree-<=5 integer polynomials H(x) = h0 + h1*x + ... + h5*x^5 such that
      H(x) == c * z (mod g_m(x), P)  for some nonzero scalar c in F_p^*.
    Since gcd(P - 1, R) == 1, log(c) == 0 (mod R), so log(H(x)) == log(z) (mod R)
    while reducing the resultant norm from ~1200 bits (side-1 A/B) to ~480 bits (P^2).
    """
    xk = [(1, 0, 0)]
    for _ in range(5):
        xk.append(gfp3_mul(xk[-1], (0, 1, 0), g_m))
    # Pick pivot coordinate of z that is nonzero mod P
    piv = next((i for i in range(3) if z[i] % P != 0), None)
    if piv is None:
        raise ValueError("cannot lift zero element in F_{p^3}")
    inv_zp = pow(z[piv], -1, P)
    others = [i for i in range(3) if i != piv]
    u1 = [0, 0, 0]
    u1[piv] = (-z[others[0]] * inv_zp) % P
    u1[others[0]] = 1
    u2 = [0, 0, 0]
    u2[piv] = (-z[others[1]] * inv_zp) % P
    u2[others[1]] = 1
    a = [sum(u1[j] * xk[k][j] for j in range(3)) % P for k in range(6)]
    b = [sum(u2[j] * xk[k][j] for j in range(3)) % P for k in range(6)]
    # Find two columns (p0, p1) with invertible 2x2 determinant mod P
    p0, p1, det = None, None, 0
    for i in range(6):
        for j in range(i + 1, 6):
            d = (a[i] * b[j] - a[j] * b[i]) % P
            if d != 0:
                p0, p1, det = i, j, d
                break
        if p0 is not None:
            break
    if p0 is None:
        raise RuntimeError("degenerate congruence matrix in guillevic_side0_lift")
    inv_det = pow(det, -1, P)
    row_p0 = [0] * 6
    row_p0[p0] = P
    row_p1 = [0] * 6
    row_p1[p1] = P
    basis = [row_p0, row_p1]
    for k in range(6):
        if k in (p0, p1):
            continue
        rhs0, rhs1 = (-a[k]) % P, (-b[k]) % P
        hp0 = (inv_det * (b[p1] * rhs0 - a[p1] * rhs1)) % P
        hp1 = (inv_det * (-b[p0] * rhs0 + a[p0] * rhs1)) % P
        row = [0] * 6
        row[p0] = hp0
        row[p1] = hp1
        row[k] = 1
        basis.append(row)
    red = _lll_reduce(basis)
    out = []
    for h in red:
        val = (0, 0, 0)
        for k, hk in enumerate(h):
            val = gfp3_add(val, tuple((hk * c) % P for c in xk[k]))
        c_scalar = (val[piv] * inv_zp) % P
        if c_scalar == 0:
            continue
        if val != tuple((c_scalar * c) % P for c in z):
            continue
        out.append(tuple(h))
    return out


_SMALL_PRIMES = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
    73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151,
    157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233,
    239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313, 317,
    331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409, 419,
    421, 431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503,
    509, 521, 523, 541, 547, 557, 563, 569, 571, 577, 587, 593, 599, 601, 607,
    613, 617, 619, 631, 641, 643, 647, 653, 659, 661, 673, 677, 683, 691, 701,
    709, 719, 727, 733, 739, 743, 751, 757, 761, 769, 773, 787, 797, 809, 811,
    821, 823, 827, 829, 839, 853, 857, 859, 863, 877, 881, 883, 887, 907, 911,
    919, 929, 937, 941, 947, 953, 967, 971, 977, 983, 991, 997,
)


def _is_probable_prime(n):
    if n < 2:
        return False
    for p in _SMALL_PRIMES[:12]:
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if a >= n:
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


def _pollard_rho_bounded(n, max_iters=40000):
    if n % 2 == 0:
        return 2
    for c in (1, 3, 5, 7, 11):
        x, y, d = 2, 2, 1
        prod = 1
        for step in range(1, max_iters + 1):
            x = (x * x + c) % n
            y = (y * y + c) % n
            y = (y * y + c) % n
            prod = (prod * abs(x - y)) % n
            if step % 64 == 0:
                d = math.gcd(prod, n)
                if d == n:
                    break
                if d > 1:
                    return d
        if 1 < d < n:
            return d
    return None


def factor_if_smooth(n, max_prime_bits=62, rho_iters=40000):
    """Attempt to factor positive integer n into primes <= 2^max_prime_bits.

    Returns Counter({prime: exp}) if completely smooth, or None otherwise.
    """
    n = abs(int(n))
    if n == 0:
        return None
    facs = Counter()
    for p in _SMALL_PRIMES:
        while n % p == 0:
            facs[p] += 1
            n //= p
    if n == 1:
        return facs
    stack = [n]
    while stack:
        cur = stack.pop()
        if cur == 1:
            continue
        if _is_probable_prime(cur):
            if cur.bit_length() > max_prime_bits:
                return None
            facs[cur] += 1
            continue
        if cur.bit_length() > 2 * max_prime_bits + 24:
            # Quick bailout: unlikely to split cleanly with bounded Pollard-rho alone
            d = _pollard_rho_bounded(cur, max_iters=rho_iters // 4)
        else:
            d = _pollard_rho_bounded(cur, max_iters=rho_iters)
        if d is None or d == 1 or d == cur:
            return None
        stack.append(d)
        stack.append(cur // d)
    return facs


def _poly_gcd_mod_q(a_poly, b_poly, q):
    a = [c % q for c in a_poly]
    b = [c % q for c in b_poly]
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    while len(b) > 1 and b[-1] == 0:
        b.pop()
    while not (len(b) == 1 and b[0] == 0):
        a = c3._poly_mod(a, b, q)
        a, b = b, a
    if a[-1] == 0:
        return [0]
    inv_la = pow(a[-1], -1, q)
    return [(c * inv_la) % q for c in a]


def _strip_content(h_poly):
    g = 0
    for c in h_poly:
        g = math.gcd(g, abs(int(c)))
    if g > 1:
        return tuple(int(c) // g for c in h_poly)
    return tuple(int(c) for c in h_poly)


def _ideals_from_prime_factors(h_poly, f_poly, facs):
    """Given factored Res(h_poly, f_poly) = Counter({q: mult}), extract unramified deg-1 ideals."""
    ideals = []
    for q, mult in sorted(facs.items()):
        g = _poly_gcd_mod_q(h_poly, f_poly, q)
        if len(g) != 2:
            return None
        r_root = (-g[0]) % q
        f_deriv = sum(i * c * pow(r_root, i - 1, q) for i, c in enumerate(f_poly) if i > 0) % q
        if f_deriv == 0:
            return None
        ideals.append((q, r_root, mult))
    return ideals


def decompose_side0_poly(h_poly, f_poly, max_prime_bits=62, rho_iters=40000):
    """Strip content, factor Res(H, f), and extract degree-1 side-0 prime ideals [(q, r, mult), ...].

    Returns None if Res(H, f) is not max_prime_bits-smooth or if any prime q divides
    (H, f) with a nonlinear or ramified common factor.
    """
    h_prim = _strip_content(h_poly)
    res = abs(poly_resultant(h_prim, f_poly))
    facs = factor_if_smooth(res, max_prime_bits=max_prime_bits, rho_iters=rho_iters)
    if facs is None:
        return None
    return _ideals_from_prime_factors(h_prim, f_poly, facs)


def interpolate_resultant_poly(h0, h1, f_poly):
    """Interpolate exact degree-6 integer polynomial R(t) = Res(h0(x) + t * h1(x), f_poly(x)).

    Returns integer coefficients [c0, c1, ..., c6] (low-to-high) so that
    v^6 * R(u/v) = Res_{d_h, deg_f}(v * h0(x) + u * h1(x), f_poly(x)),
    accounting for leading-coefficient scaling when f_poly is non-monic and
    a specialization h0 + t * h1 drops degree below d_h = max(len(h0), len(h1)) - 1.
    """
    f_trim = list(f_poly)
    while len(f_trim) > 1 and f_trim[-1] == 0:
        f_trim.pop()
    lc_f = f_trim[-1]
    n_h = max(len(h0), len(h1))
    d_h = n_h - 1
    h0_pad = list(h0) + [0] * (n_h - len(h0))
    h1_pad = list(h1) + [0] * (n_h - len(h1))
    xs = [-3, -2, -1, 0, 1, 2, 3]
    ys = []
    for t in xs:
        ht = [a + t * b for a, b in zip(h0_pad, h1_pad)]
        while len(ht) > 1 and ht[-1] == 0:
            ht.pop()
        if len(ht) == 1 and ht[0] == 0:
            ys.append(0)
        else:
            da_act = len(ht) - 1
            res = poly_resultant(ht, f_trim)
            if da_act < d_h:
                d_f = len(f_trim) - 1
                sign_lc = -lc_f if (d_f & 1) else lc_f
                res *= sign_lc ** (d_h - da_act)
            ys.append(res)
    # Exact Lagrange interpolation over Q (always yields exact integers)
    n = len(xs)
    coeffs = [Fraction(0)] * n
    for i in range(n):
        basis = [Fraction(1)]
        denom = 1
        for j in range(n):
            if i == j:
                continue
            denom *= (xs[i] - xs[j])
            nxt = [Fraction(0)] * (len(basis) + 1)
            for k, c in enumerate(basis):
                nxt[k] -= c * xs[j]
                nxt[k + 1] += c
            basis = nxt
        scale = Fraction(ys[i], denom)
        for k, c in enumerate(basis):
            coeffs[k] += c * scale
    int_coeffs = []
    for c in coeffs:
        assert c.denominator == 1, f"non-integer resultant interpolation coeff: {c}"
        int_coeffs.append(int(c.numerator))
    return int_coeffs


def parse_cado_relation_line(line):
    """Parse a CADO-NFS relation line '[Taken: ]a,b:p0_hex,...:p1_hex,...' -> (a, b, list[int], list[int])."""
    line = line.strip()
    if line.startswith("Taken:"):
        line = line[6:].strip()
    if not line or line.startswith("#") or ":" not in line:
        return None
    parts = line.split(":")
    if len(parts) != 3 or "," not in parts[0]:
        return None
    a_str, b_str = parts[0].split(",", 1)
    try:
        a, b = int(a_str), int(b_str)
        p0 = [int(x, 16) for x in parts[1].split(",") if x]
        p1 = [int(x, 16) for x in parts[2].split(",") if x]
    except ValueError:
        return None
    return a, b, p0, p1


def run_las_descent_one(
    side, q, r_root, poly_path, fb0_path, fb1_path, las_descent_bin,
    lim0=10_000_000, lim1=16_000_000, lpb0=31, lpb1=32, mfb0=93, mfb1=96,
    log_i=13, threads=16, timeout_s=180, exit_early=2, ncurves0=12, ncurves1=12,
):
    """Run CADO-NFS las_descent on a single special-q ideal (side, q, r_root) and return parsed relations."""
    cmd = [
        str(las_descent_bin),
        "-poly", str(poly_path),
        "-lim0", str(lim0), "-lim1", str(lim1),
        "-lpb0", str(lpb0), "-lpb1", str(lpb1),
        "-mfb0", str(mfb0), "-mfb1", str(mfb1),
        "-ncurves0", str(ncurves0), "-ncurves1", str(ncurves1),
        "-I", str(log_i),
        "-t", str(threads),
        "-sqside", str(side),
        "-q0", str(q),
        "-rho", str(r_root),
        "-bkmult", "1,1s:1.4,2s:1.4",
        "-allow-largesq",
    ]
    if exit_early is not None and exit_early > 0:
        cmd.extend(["-exit-early", str(exit_early)])
    if fb0_path is not None:
        cmd.extend(["-fb0", str(fb0_path)])
    if fb1_path is not None:
        cmd.extend(["-fb1", str(fb1_path)])
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return []
    if res.returncode != 0:
        err_tail = (res.stderr or "").strip().splitlines()[-5:]
        raise RuntimeError(f"las_descent failed (rc={res.returncode}): {' | '.join(err_tail)}")
    rels = []
    seen = set()
    for ln in res.stdout.splitlines():
        parsed = parse_cado_relation_line(ln)
        if parsed is not None:
            key = (parsed[0], parsed[1])
            if key not in seen:
                seen.add(key)
                rels.append(parsed)
    return rels


def save_binary_logs(tbl, path):
    """Write CP3FB04 (if log_g is cached) or CP3FB03 compact binary log table."""
    sm_by_side = tbl.get("sm_by_side", {})
    if 0 in sm_by_side or 1 in sm_by_side:
        sm0 = sm_by_side.get(0, [])
        sm1 = sm_by_side.get(1, [])
        sm = list(sm0) + list(sm1)
        n_sm0 = len(sm0)
    else:
        sm = list(tbl["sm"])
        n_sm0 = len(sm)
    logs = tbl["logs"]
    bad_ideals = tbl.get("bad_ideals", [])
    added_col = tbl.get("added_column", 0) % R
    log_g = tbl.get("log_g")
    out = bytearray()
    if log_g is not None and (log_g % R) != 0:
        lg = log_g % R
        out += CP3_TABLE_MAGIC_V4
        out += struct.pack(
            "<QQIIIQQQQQ",
            R & ((1 << 64) - 1), R >> 64,
            len(sm), n_sm0, len(bad_ideals), len(logs),
            added_col & ((1 << 64) - 1), added_col >> 64,
            lg & ((1 << 64) - 1), lg >> 64,
        )
    else:
        out += CP3_TABLE_MAGIC
        out += struct.pack(
            "<QQIIIQQQ",
            R & ((1 << 64) - 1), R >> 64,
            len(sm), n_sm0, len(bad_ideals), len(logs),
            added_col & ((1 << 64) - 1), added_col >> 64,
        )
    for w in sm:
        w %= R
        out += struct.pack("<QQ", w & ((1 << 64) - 1), w >> 64)
    for w in bad_ideals:
        w %= R
        out += struct.pack("<QQ", w & ((1 << 64) - 1), w >> 64)
    for (side, p_val, r_val), lv in logs.items():
        if not (0 <= side <= 255):
            raise ValueError(f"invalid side {side}")
        if not (0 <= p_val < (1 << 32)):
            raise ValueError(f"p_val out of u32 range: {p_val}")
        if r_val == -1:
            r_enc = 0xFFFFFFFF
        elif 0 <= r_val <= p_val and r_val < 0xFFFFFFFF:
            r_enc = r_val
        else:
            raise ValueError(f"r_val out of range for p={p_val}: {r_val}")
        lv %= R
        out += struct.pack("<B3xIIQQ", side, p_val, r_enc, lv & ((1 << 64) - 1), lv >> 64)
    Path(path).write_bytes(bytes(out))


def load_binary_logs(path):
    """Load CP3FB04, CP3FB03, or legacy CP3FB02 compact binary log table."""
    data = Path(path).read_bytes()
    if len(data) < 56:
        raise ValueError(f"truncated binary log table: {path}")
    magic = data[:8]
    log_g = None
    if magic == CP3_TABLE_MAGIC_V4:
        if len(data) < 76:
            raise ValueError(f"truncated CP3FB04 header in {path}")
        r_lo, r_hi, n_sm, n_sm0, n_bad, n_logs, ac_lo, ac_hi, lg_lo, lg_hi = struct.unpack_from(
            "<QQIIIQQQQQ", data, 8
        )
        log_g = (lg_lo | (lg_hi << 64)) % R
        if log_g == 0:
            log_g = None
        off = 76
    elif magic == CP3_TABLE_MAGIC:
        if len(data) < 60:
            raise ValueError(f"truncated CP3FB03 header in {path}")
        r_lo, r_hi, n_sm, n_sm0, n_bad, n_logs, ac_lo, ac_hi = struct.unpack_from("<QQIIIQQQ", data, 8)
        off = 60
    elif magic == CP3_TABLE_MAGIC_V2:
        r_lo, r_hi, n_sm, n_bad, n_logs, ac_lo, ac_hi = struct.unpack_from("<QQIIQQQ", data, 8)
        n_sm0 = None
        off = 56
    else:
        raise ValueError(f"invalid CP3FB04/CP3FB03/CP3FB02 magic in {path}")
    if (r_lo | (r_hi << 64)) != R:
        raise ValueError("CP3FB R mismatch")
    if n_sm0 is not None and n_sm0 > n_sm:
        raise ValueError(f"CP3FB invalid n_sm0={n_sm0} > n_sm={n_sm}")
    expected = off + 16 * (n_sm + n_bad) + 28 * n_logs
    if len(data) != expected:
        raise ValueError(f"CP3FB size mismatch: got {len(data)}, expected {expected}")
    added_col = (ac_lo | (ac_hi << 64)) % R
    sm = []
    for _ in range(n_sm):
        lo, hi = struct.unpack_from("<QQ", data, off)
        sm.append((lo | (hi << 64)) % R)
        off += 16
    bad_ideals = []
    for _ in range(n_bad):
        lo, hi = struct.unpack_from("<QQ", data, off)
        bad_ideals.append((lo | (hi << 64)) % R)
        off += 16
    logs = {}
    for side, p_val, r_enc, lo, hi in struct.iter_unpack("<B3xIIQQ", memoryview(data)[off:]):
        r_val = -1 if r_enc == 0xFFFFFFFF else r_enc
        logs[(side, p_val, r_val)] = (lo | (hi << 64)) % R
    res = {"logs": logs, "sm": sm, "added_column": added_col, "bad_ideals": bad_ideals}
    if n_sm0 is not None:
        sm_by_side = {}
        if n_sm0 > 0:
            sm_by_side[0] = sm[:n_sm0]
        if n_sm > n_sm0:
            sm_by_side[1] = sm[n_sm0:]
        res["sm_by_side"] = sm_by_side
    if log_g is not None:
        res["log_g"] = log_g
    return res


def load_cado_logs(path):
    """Load either CP3FB04/CP3FB03/CP3FB02 compact binary or CADO-NFS reconstructlog-dl text output."""
    with open(path, "rb") as fh:
        raw_head = fh.read(8)
    if raw_head in (CP3_TABLE_MAGIC_V4, CP3_TABLE_MAGIC, CP3_TABLE_MAGIC_V2):
        return load_binary_logs(path)
    logs = {}
    sm_logs = []
    sm_by_side = {0: {}, 1: {}}
    bad_ideals = []
    added_col = 0
    with open(path, "r", encoding="ascii") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            parts = ln.split()
            if parts[0] == "SM" or (len(parts) > 1 and parts[1] == "SM"):
                val = int(parts[-1]) % R
                sm_logs.append(val)
                # CADO-NFS format: "{idx:x} SM {side:d} {jnsm:d} {log:d}"
                if len(parts) >= 5 and parts[1] == "SM":
                    s_idx = int(parts[2], 10)
                    j_idx = int(parts[3], 10)
                    sm_by_side.setdefault(s_idx, {})[j_idx] = val
            elif len(parts) >= 4 and parts[1].lower() == "added" and parts[2].lower() == "column":
                added_col = int(parts[-1]) % R
            elif len(parts) >= 4 and parts[1].lower() == "bad" and parts[2].lower() == "ideals":
                bad_ideals.append(int(parts[-1]) % R)
            elif len(parts) >= 5:
                # CADO-NFS reconstructlog-dl format: "{idx:x} {p:x} {side:d} {r:x|rat} {log:d}"
                p_val = int(parts[1], 16)
                side = int(parts[2], 10)
                r_val = int(parts[3], 16) if parts[3].lower() != "rat" else -1
                logs[(side, p_val, r_val)] = int(parts[4], 10) % R
    sm_lists = {s: [d[i] for i in sorted(d)] for s, d in sm_by_side.items() if d}
    canonical_sm = (sm_lists.get(0, []) + sm_lists.get(1, [])) if sm_lists else sm_logs
    return {
        "logs": logs,
        "sm": canonical_sm,
        "sm_by_side": sm_lists,
        "added_column": added_col,
        "bad_ideals": bad_ideals,
    }


def lookup_ideal_log(tbl, side, ell, a, b):
    """Look up the discrete log of the degree-1 ideal (side, ell, a/b mod ell) in tbl."""
    if b % ell == 0:
        r_val = ell  # projective root at infinity
    else:
        r_val = (a * pow(b, -1, ell)) % ell
    return tbl["logs"].get((side, ell, r_val)), r_val


def _bareiss_det(mat):
    """Exact integer determinant via fraction-free Bareiss elimination."""
    n = len(mat)
    M = [list(row) for row in mat]
    sign = 1
    prev = 1
    for k in range(n - 1):
        if M[k][k] == 0:
            for r in range(k + 1, n):
                if M[r][k] != 0:
                    M[k], M[r] = M[r], M[k]
                    sign = -sign
                    break
            else:
                return 0
        piv = M[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * piv - M[i][k] * M[k][j]) // prev
        prev = piv
    return sign * M[n - 1][n - 1]


def poly_resultant(a_poly, b_poly):
    """Exact integer resultant Res(a_poly, b_poly) via Sylvester matrix (coeffs low-to-high)."""
    a = list(a_poly)
    b = list(b_poly)
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    while len(b) > 1 and b[-1] == 0:
        b.pop()
    da, db = len(a) - 1, len(b) - 1
    if da == 0:
        return a[0] ** db
    if db == 0:
        return b[0] ** da
    n = da + db
    mat = [[0] * n for _ in range(n)]
    # Top db rows: shifts of a (high-to-low)
    a_hi = list(reversed(a))
    b_hi = list(reversed(b))
    for i in range(db):
        for j, c in enumerate(a_hi):
            mat[i][i + j] = c
    for i in range(da):
        for j, c in enumerate(b_hi):
            mat[db + i][i + j] = c
    return _bareiss_det(mat)


def eval_poly_homog(poly, a, b):
    """Evaluate homogeneous polynomial F(a, b) = sum_i poly[i] * a^i * b^(d - i)."""
    d = len(poly) - 1
    acc = 0
    a_pow = 1
    b_pows = [1] * (d + 1)
    for i in range(1, d + 1):
        b_pows[i] = b_pows[i - 1] * b
    for i, c in enumerate(poly):
        acc += c * a_pow * b_pows[d - i]
        a_pow *= a
    return acc


def descend_ideal_log(
    side, ell, r_root, tbl, descent_fn, sm_eval_fn=None,
    max_depth=4, memo=None, visiting=None, failed=None,
    bad_ideal_fn=None, min_descent_q=1000,
):
    """Recursively compute log(side, ell, r_root) mod R using tbl + descent_fn.

    descent_fn(side, ell, r_root) must return a list of parsed relations (a, b, p0_list, p1_list)
    where (a - b*x) is divisible by the target ideal (side, ell, r_root).
    Follows CADO-NFS additive-zero DLP convention (side-1 virtual logs already negated):
      added_column + sum_{I on side 0} log(I) + sum_{J on side 1} log(J) + SM(a,b) == 0 (mod R).
    Raises ValueError if tbl["sm"] is non-empty and sm_eval_fn is None.
    """
    if tbl.get("sm") and sm_eval_fn is None:
        raise ValueError("tbl['sm'] is non-empty; pass sm_eval_fn to descend_ideal_log")
    if memo is None:
        memo = {}
    if visiting is None:
        visiting = set()
    if failed is None:
        failed = {}
    key = (side, ell, r_root)
    if key in tbl["logs"]:
        return tbl["logs"][key]
    if key in memo:
        return memo[key]
    if failed.get(key, -1) >= max_depth:
        return None
    orb_keys = [(side, ell, r_o) for r_o, _ in fg3.ideal_orbit(ell, r_root)]
    if max_depth <= 0 or any(k in visiting for k in orb_keys):
        return None
    visiting.add(key)
    try:
        added_col = tbl.get("added_column", 0) % R
        rels = descent_fn(side, ell, r_root)
        saw_cycle = False
        for a, b, p0, p1 in rels:
            # Verify target ideal occurs with multiplicity 1 and matching root r_root on target side
            target_primes = p0 if side == 0 else p1
            if target_primes.count(ell) != 1:
                continue
            r_got = ell if b % ell == 0 else (a * pow(b, -1, ell)) % ell
            if r_got != r_root:
                continue
            # Resolve every other prime ideal on both sides (grouped by multiplicity for bad_ideal_fn)
            total_other = added_col
            ok = True
            for s_idx, plist in ((0, p0), (1, p1)):
                for p_fac, mult in Counter(plist).items():
                    if s_idx == side and p_fac == ell:
                        continue
                    val, r_sub = lookup_ideal_log(tbl, s_idx, p_fac, a, b)
                    if val is not None:
                        total_other = (total_other + mult * val) % R
                        continue
                    if bad_ideal_fn is not None:
                        bad_val = bad_ideal_fn(s_idx, p_fac, mult, a, b)
                        if bad_val is not None:
                            total_other = (total_other + bad_val) % R
                            continue
                    if p_fac >= min_descent_q:
                        sub_orb = [(s_idx, p_fac, r_o) for r_o, _ in fg3.ideal_orbit(p_fac, r_sub)]
                        if any(k in visiting for k in sub_orb):
                            saw_cycle = True
                            ok = False
                            break
                        val = descend_ideal_log(
                            s_idx, p_fac, r_sub, tbl, descent_fn, sm_eval_fn,
                            max_depth=max_depth - 1, memo=memo, visiting=visiting,
                            failed=failed, bad_ideal_fn=bad_ideal_fn, min_descent_q=min_descent_q,
                        )
                        if val is not None:
                            total_other = (total_other + mult * val) % R
                            continue
                    ok = False
                    break
                if not ok:
                    break
            if not ok:
                continue
            sm_delta = sm_eval_fn(a, b) % R if sm_eval_fn is not None else 0
            # CADO-NFS convention: added_column + sum(side 0) + sum(side 1) + sm_delta == 0 (mod R)
            log_q = (-(total_other + sm_delta)) % R
            for r_o, mult_o in fg3.ideal_orbit(ell, r_root):
                memo[(side, ell, r_o)] = (log_q * mult_o) % R
            return log_q
        # Only cache failure when not blocked by a cycle in `visiting` (which is path-dependent)
        if not saw_cycle and max_depth > failed.get(key, -1):
            failed[key] = max_depth
        return None
    finally:
        visiting.remove(key)


def make_sm_simple_evaluator(poly_path, sm_simple_bin, tbl):
    """Create exact CADO-NFS -sm-mode 2018 Schirokauer map evaluators via sm_simple.

    Returns (sm_ab_fn, sm_side0_poly_fn):
      - sm_ab_fn(a, b) -> dot product of SM(a - b*x) on both sides with tbl['sm'] mod R
      - sm_side0_poly_fn(h_poly) -> dot product of SM_0(H(x)) on side 0 with tbl['sm_by_side'][0] mod R
    """
    sm_all = tbl["sm"]
    if "sm_by_side" not in tbl and sm_all:
        raise ValueError("tbl['sm_by_side'] is required for side-0 polynomial SMs; load a text .dlog or CP3FB03 file")
    sm_side0 = tbl.get("sm_by_side", {}).get(0, [])

    def _run_sm_simple(line_text):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
            tf.write(line_text + "\n")
            tmp_path = tf.name
        try:
            res = subprocess.run(
                [
                    str(sm_simple_bin),
                    "-poly", str(poly_path),
                    "-ell", str(R),
                    "-sm-mode", "2018",
                    "-inp", tmp_path,
                ],
                capture_output=True, text=True, timeout=30,
            )
            if res.returncode != 0:
                raise RuntimeError(f"sm_simple failed (rc={res.returncode}): {res.stderr.strip()}")
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        for ln in res.stdout.splitlines():
            ln = ln.strip()
            if ln and not ln.startswith("#"):
                return [int(x) % R for x in ln.split()]
        raise RuntimeError(f"sm_simple returned no SM values for: {line_text}")

    sm_ab_cache = {}

    def sm_ab_fn(a, b):
        ck = (a, b)
        if ck in sm_ab_cache:
            return sm_ab_cache[ck]
        vals = _run_sm_simple(f"{a},{b}:")
        if len(vals) != len(sm_all):
            raise RuntimeError(f"sm_simple returned {len(vals)} SMs, expected {len(sm_all)}")
        out = sum(v * w for v, w in zip(vals, sm_all)) % R
        sm_ab_cache[ck] = out
        return out

    def sm_side0_poly_fn(h_poly):
        h = list(_strip_content(h_poly))
        while len(h) > 1 and h[-1] == 0:
            h.pop()
        deg = len(h) - 1
        vals = _run_sm_simple("p " + str(deg) + " " + " ".join(str(c) for c in h))
        if len(vals) < len(sm_side0):
            raise RuntimeError(f"sm_simple returned {len(vals)} SMs, expected >= {len(sm_side0)}")
        return sum(v * w for v, w in zip(vals[:len(sm_side0)], sm_side0)) % R

    return sm_ab_fn, sm_side0_poly_fn


def find_smooth_side0_lift_sieve(
    z, g_x, g_m, f_poly, sieve_bin, max_prime_bits=68, threads=32, max_e_trials=64,
    b1=80000, u_max=32768, v_max=8192, thresh_bits=95,
):
    """Guillevic side-0 initial splitting using our OpenMP+GMP init_split_sieve binary.

    For each random exponent e in [1, R - 2]:
      1. Computes short degree-<=5 lifts H0, H1 == c_i * z * g_x^e mod (g_m, P).
      2. Interpolates exact degree-6 integer polynomial R_z(t) = Res(H0(x) + t * H1(x), f(x)).
      3. Runs init_split_sieve (OpenMP log-sieve + GMP Pollard p-1 & Montgomery ECM)
         over (u, v) in [-u_max, u_max] x [1, v_max] to find a max_prime_bits-smooth hit.
      4. Verifies H(x) == c * z * g_x^e mod (g_m, P) and extracts unramified deg-1 ideals.
    """
    rng = random.Random()
    xk = [(1, 0, 0)]
    for _ in range(5):
        xk.append(gfp3_mul(xk[-1], (0, 1, 0), g_m))
    env = dict(os.environ, OMP_NUM_THREADS=str(max(1, threads)))
    for _ in range(max_e_trials):
        e = rng.randrange(1, R - 1)
        z_rand = gfp3_mul(z, gfp3_pow(g_x, e, g_m), g_m)
        piv = next((i for i in range(3) if z_rand[i] % P != 0), None)
        if piv is None:
            continue
        inv_zp = pow(z_rand[piv], -1, P)
        basis_h = guillevic_side0_lift(z_rand, g_m)
        if len(basis_h) < 2:
            continue
        h0, h1 = basis_h[0], basis_h[1]
        rz = interpolate_resultant_poly(h0, h1, f_poly)
        if rz[-1] == 0:
            continue
        inp = f"{max_prime_bits} {b1} {u_max} {v_max} {thresh_bits}\n" + "\n".join(str(c) for c in rz) + "\n"
        try:
            res = subprocess.run([str(sieve_bin)], input=inp, text=True, capture_output=True, env=env, timeout=180)
        except subprocess.TimeoutExpired:
            continue
        if res.returncode not in (0, 1):
            raise RuntimeError(f"init_split_sieve crashed (rc={res.returncode}): {res.stderr.strip()}")
        for ln in res.stdout.splitlines():
            if not ln.startswith("HIT "):
                continue
            parts = ln.split()
            u, v = int(parts[1]), int(parts[2])
            p_list = [int(x) for x in parts[3:]]
            h_cand = _strip_content([v * a + u * b for a, b in zip(h0, h1)])
            val = (0, 0, 0)
            for k, hk in enumerate(h_cand):
                val = gfp3_add(val, tuple((hk * c) % P for c in xk[k]))
            c_sc = (val[piv] * inv_zp) % P
            if c_sc == 0 or val != tuple((c_sc * c) % P for c in z_rand):
                continue
            res_abs = abs(poly_resultant(h_cand, f_poly))
            facs = Counter()
            rem = res_abs
            for q in set(p_list):
                if q < 2 or q.bit_length() > max_prime_bits:
                    continue
                while rem % q == 0:
                    facs[q] += 1
                    rem //= q
            if rem != 1:
                continue
            ideals = _ideals_from_prime_factors(h_cand, f_poly, facs)
            if ideals is not None:
                return e, h_cand, ideals
    raise RuntimeError(f"init_split_sieve failed after {max_e_trials} random exponents")


class PersistentLasCpu:
    """Persistent stdin/stdout wrapper around `las_cpu --serve` keeping FB/log tables resident."""

    def __init__(
        self,
        poly_path,
        las_cpu_bin,
        lim0=10_000_000,
        lim1=16_000_000,
        galois="autom3.2g",
        threads=16,
    ):
        cmd = [
            str(las_cpu_bin),
            "--poly", str(poly_path),
            "--lim0", str(lim0),
            "--lim1", str(lim1),
            "--galois", str(galois),
            "-t", str(threads),
            "--quiet",
            "--serve",
        ]
        self._stderr_tail = deque(maxlen=200)
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, args=(self._proc.stderr,), daemon=True,
        )
        self._stderr_thread.start()
        ready = self._proc.stdout.readline().strip()
        if ready != "ready":
            err = self._stderr_text(join_timeout=1.0)
            self.close()
            raise RuntimeError(f"las_cpu --serve failed to become ready (got {ready!r}): {err}")

    def _drain_stderr(self, stream):
        if stream is None:
            return
        try:
            for line in stream:
                self._stderr_tail.append(line.rstrip("\n"))
        except (OSError, ValueError):
            pass

    def _stderr_text(self, join_timeout=0.2):
        th = getattr(self, "_stderr_thread", None)
        if th is not None and th.is_alive():
            th.join(timeout=join_timeout)
        return "\n".join(self._stderr_tail)

    def query(
        self,
        side,
        q,
        rho=None,
        log_i=13,
        lpb0=31,
        lpb1=32,
        mfb0=93,
        mfb1=96,
        ncurves0=12,
        ncurves1=12,
        exit_early=2,
        galois=None,
    ):
        if self._proc.poll() is not None:
            raise RuntimeError(f"las_cpu --serve process exited unexpectedly: {self._stderr_text()}")
        parts = [
            "SQ", str(side), str(q),
            f"I={log_i}",
            f"lpb0={lpb0}", f"lpb1={lpb1}",
            f"mfb0={mfb0}", f"mfb1={mfb1}",
            f"ncurves0={ncurves0}", f"ncurves1={ncurves1}",
            f"exit_early={exit_early or 0}",
        ]
        if galois is not None:
            parts.append(f"galois={galois}")
        if rho is not None:
            parts.append(f"rho={rho}")
        self._proc.stdin.write(" ".join(parts) + "\n")
        self._proc.stdin.flush()
        rels = []
        seen = set()
        while True:
            ln = self._proc.stdout.readline()
            if not ln:
                raise RuntimeError(f"las_cpu --serve EOF during query: {self._stderr_text()}")
            s = ln.strip()
            if s.startswith("DONE "):
                break
            if s.startswith("ERROR "):
                raise RuntimeError(f"las_cpu --serve error: {s}")
            parsed = parse_cado_relation_line(s)
            if parsed is not None:
                key = (parsed[0], parsed[1])
                if key not in seen:
                    seen.add(key)
                    rels.append(parsed)
        return rels

    def ping(self):
        if self._proc.poll() is not None:
            return False
        self._proc.stdin.write("PING\n")
        self._proc.stdin.flush()
        return self._proc.stdout.readline().strip() == "PONG"

    def close(self):
        proc = getattr(self, "_proc", None)
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        try:
                            proc.wait(timeout=1)
                        except subprocess.TimeoutExpired:
                            pass
        finally:
            th = getattr(self, "_stderr_thread", None)
            if th is not None and th.is_alive():
                th.join(timeout=1.0)
            stderr_alive = th is not None and th.is_alive()
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            if proc.stderr is not None and not stderr_alive:
                try:
                    proc.stderr.close()
                except OSError:
                    pass
            self._stderr_thread = None
            self._proc = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def make_adaptive_las_descent(
    poly_path, fb0_path, fb1_path, las_descent_bin,
    lim0=10_000_000, lim1=16_000_000, threads=16, persistent_las=None,
):
    """Return a descent_fn(side, ell, r_root) with adaptive (lpb, I) ladder + full-sieve fallback."""
    def _descent(side, ell, r_root):
        bits = ell.bit_length()
        if bits > 58:
            lpb0, lpb1, mfb0, mfb1, log_i = 50, 50, 100, 100, 14
        elif bits > 52:
            lpb0, lpb1, mfb0, mfb1, log_i = 46, 46, 92, 92, 14
        elif bits > 40:
            lpb0, lpb1, mfb0, mfb1, log_i = 37, 37, 88, 90, 13
        else:
            lpb0, lpb1, mfb0, mfb1, log_i = 31, 32, 93, 96, 13
        if persistent_las is not None:
            rels = persistent_las.query(
                side, ell, rho=r_root, log_i=log_i,
                lpb0=lpb0, lpb1=lpb1, mfb0=mfb0, mfb1=mfb1, exit_early=2,
            )
            if len(rels) < 3:
                more = persistent_las.query(
                    side, ell, rho=r_root, log_i=log_i,
                    lpb0=lpb0, lpb1=lpb1, mfb0=mfb0, mfb1=mfb1, exit_early=0,
                )
                seen = {(r[0], r[1]) for r in rels}
                for r in more:
                    if (r[0], r[1]) not in seen:
                        seen.add((r[0], r[1]))
                        rels.append(r)
            return rels
        rels = run_las_descent_one(
            side, ell, r_root, poly_path, fb0_path, fb1_path, las_descent_bin,
            lim0=lim0, lim1=lim1, lpb0=lpb0, lpb1=lpb1, mfb0=mfb0, mfb1=mfb1,
            log_i=log_i, threads=threads, exit_early=2,
        )
        if len(rels) < 3:
            more = run_las_descent_one(
                side, ell, r_root, poly_path, fb0_path, fb1_path, las_descent_bin,
                lim0=lim0, lim1=lim1, lpb0=lpb0, lpb1=lpb1, mfb0=mfb0, mfb1=mfb1,
                log_i=log_i, threads=threads, exit_early=0,
            )
            seen = {(r[0], r[1]) for r in rels}
            for r in more:
                if (r[0], r[1]) not in seen:
                    seen.add((r[0], r[1]))
                    rels.append(r)
        return rels
    return _descent


class OneMissTableC3:
    """One-missing-ideal birthday collision table with C3 Galois folding (3x speedup).

    For relations of the form:
        base_log + mult * log(side, q, r_root) == target_log (mod R)
    canonicalizes the missing ideal under C3 to (side, q, rep_r) with signed coefficient
    c = (mult * orbit_mult) % R. Two hits sharing the same canonical orbit with c1 != c2 mod R
    eliminate log(rep) algebraically in O(1) with zero las_descent calls:
        log(rep) = (base2 - base1) * (c1 - c2)^(-1) mod R
        target_log = (base1 + c1 * log(rep)) mod R
    """
    def __init__(self, max_bits=68):
        self.max_bits = max_bits
        self.partials = {}   # canon_key -> (base_log, signed_coeff)

    @staticmethod
    def canon(side, q, r_root):
        orb = fg3.ideal_orbit(q, r_root)
        rep_r, rep_m = min(orb, key=lambda x: x[0])
        # Since orb has log(r_o) = (mult_o * log(r_root)) mod R,
        # log(r_root) = (inv(rep_m) * log(rep_r)) mod R.
        return (side, q, rep_r), pow(rep_m, -1, R)

    def add(self, side, q, r_root, mult, base_log):
        if q.bit_length() > self.max_bits:
            return None
        key, c_orb = self.canon(side, q, r_root)
        c = (mult * c_orb) % R
        b = base_log % R
        if c == 0:
            return None
        prev = self.partials.get(key)
        if prev is None:
            self.partials[key] = (b, c)
            return None
        b1, c1 = prev
        dc = (c1 - c) % R
        if dc == 0:
            return None
        log_rep = ((b - b1) * pow(dc, -1, R)) % R
        target_log = (b1 + c1 * log_rep) % R
        return target_log, log_rep, key


def solve_target_log(
    z, g_x, g_m, f_poly, tbl, descent_fn, sm_ab_fn, sm_side0_poly_fn,
    sieve_bin, max_prime_bits=68, threads=32, max_depth=6, max_lift_retries=8,
    memo=None, failed=None, log_g=None,
):
    """Compute virtual log(z) mod R up to the global scaling constant of tbl."""
    if tbl.get("bad_ideals"):
        print(f"WARNING: tbl has {len(tbl['bad_ideals'])} bad_ideals; relations hitting them will be skipped", file=sys.stderr)
    if memo is None:
        memo = {}
    if failed is None:
        failed = {}
    one_miss = OneMissTableC3(max_bits=max_prime_bits)
    # Defer 1-miss lifts so a birthday collision solves them in O(1) without las_descent
    pending_1miss = []
    for attempt in range(1, max_lift_retries + 1):
        e, h_poly, ideals = find_smooth_side0_lift_sieve(
            z, g_x, g_m, f_poly, sieve_bin, max_prime_bits=max_prime_bits, threads=threads
        )
        known_sum = sm_side0_poly_fn(h_poly) % R
        unknown = []
        for q, r_root, mult in ideals:
            lv = tbl["logs"].get((0, q, r_root))
            if lv is None:
                lv = memo.get((0, q, r_root))
            if lv is not None:
                known_sum = (known_sum + mult * lv) % R
            else:
                unknown.append((q, r_root, mult))
        if not unknown:
            return e, known_sum
        if len(unknown) == 1 and (log_g is not None or e == 0):
            q, r_root, mult = unknown[0]
            eff_base = (known_sum - e * (log_g or 0)) % R
            hit = one_miss.add(0, q, r_root, mult, eff_base)
            if hit is not None:
                log_z, log_rep, key = hit
                for r_o, mult_o in fg3.ideal_orbit(key[1], key[2]):
                    memo[(key[0], key[1], r_o)] = (log_rep * mult_o) % R
                print(f"[1-miss C3 collision!] solved q={q} ({q.bit_length()}b) in O(1) with zero las_descent!", flush=True)
                return 0, log_z
            pending_1miss.append((e, known_sum, unknown))
            if attempt < max_lift_retries:
                continue
        else:
            # Resolve all unknown ideals via las_descent
            total = known_sum
            ok = True
            for q, r_root, mult in unknown:
                lv = descend_ideal_log(
                    0, q, r_root, tbl, descent_fn, sm_eval_fn=sm_ab_fn,
                    max_depth=max_depth, memo=memo, failed=failed,
                )
                if lv is None:
                    print(f"[retry {attempt}/{max_lift_retries}] descent missed side-0 q={q} ({q.bit_length()}b); trying fresh lift", flush=True)
                    ok = False
                    break
                total = (total + mult * lv) % R
            if ok:
                return e, total
    # Fall back to descending the easiest pending 1-miss lift (smallest unknown prime)
    pending_1miss.sort(key=lambda x: x[2][0][0])
    for e, known_sum, unknown in pending_1miss:
        q, r_root, mult = unknown[0]
        lv = descend_ideal_log(
            0, q, r_root, tbl, descent_fn, sm_eval_fn=sm_ab_fn,
            max_depth=max_depth, memo=memo, failed=failed,
        )
        if lv is not None:
            return e, (known_sum + mult * lv) % R
    raise RuntimeError(f"solve_target_log failed after {max_lift_retries} smooth lifts")


def verify_ecdlp_solution(d, q_pt):
    """Verify d * G == Q on CP3-240."""
    return c3.ec_mul(d % R, (c3.GX, c3.GY)) == q_pt


def selftest(poly_path=None):
    poly_path = poly_path or (HERE / "cp3_240.poly")
    n, f, g = load_poly(poly_path)
    assert n == P, "poly n != CP3-240 P"
    g_m = monic_mod_p(g)
    w0 = find_field_isomorphism(g_m)
    # Verify multiplicativity of psi: F_p[w]/(w^3+3w+1) -> F_p[x]/(g_m(x))
    u = (1234567, 8901234, 5678901)
    v = (9876543, 2109876, 4321098)
    assert apply_iso(c3.fp3_mul(u, v), w0, g_m) == gfp3_mul(apply_iso(u, w0, g_m), apply_iso(v, w0, g_m), g_m)
    # Map Tate pairing e_r(G, T) into F_p[x]/(g_m(x)) and verify order R + Stage-5A 6D LLL lift
    T = c3.find_fp3_point()
    g1_w = c3.tate_pairing((c3.GX, c3.GY), T)
    g1_x = apply_iso(g1_w, w0, g_m)
    assert gfp3_pow(g1_x, R, g_m) == (1, 0, 0), "mapped pairing does not have order R"
    lifts = stage5a_lll_lift(g1_x, g_m)
    assert lifts, "Stage-5A 6D LLL produced no valid lift"
    A_p, B_p, max_bits = lifts[0]
    # Verify poly_resultant against eval_poly_homog for linear (a - b*x) and Stage-5A degree-2 norm
    assert abs(poly_resultant([17, -3], f)) == abs(eval_poly_homog(f, 17, 3)), "poly_resultant linear check failed"
    res_A_g = abs(poly_resultant(A_p, g))
    res_B_g = abs(poly_resultant(B_p, g))
    assert res_A_g > 0 and res_B_g > 0
    # Verify relation parser, recursive descent tree (2-level synthetic test), and ECDLP verification
    parsed = parse_cado_relation_line("Taken: -12345,67:2,3,b:5,d,13")
    assert parsed == (-12345, 67, [2, 3, 11], [5, 13, 19])
    # Synthetic 2-level descent: q_top (side 1, ell=101) -> q_mid (side 0, ell=97) -> FB {5, 7, 11, 13}
    a1, b1 = 17, 3
    # Choose (a2, b2) with a2/b2 == a1/b1 (mod 97) so both relations share the exact ideal (0, 97, r)
    a2, b2 = (17 * pow(3, -1, 97) * 5) % 97, 5
    def _r(a, b, p): return (a * pow(b, -1, p)) % p
    synth_logs = {
        (0, 5, _r(a1, b1, 5)): 111,
        (1, 7, _r(a1, b1, 7)): 222,
        (0, 11, _r(a2, b2, 11)): 333,
        (1, 13, _r(a2, b2, 13)): 444,
    }
    # CADO-NFS additive-zero convention: added_column + sum(side 0) + sum(side 1) + sm_delta == 0 (mod R)
    # Relation 2 (q_mid=97 on side 0): added_col + log(97) + log(11) + log(13) + sm(a2,b2) == 0
    # Relation 1 (q_top=101 on side 1): added_col + log(97) + log(5) + log(101) + log(7) + sm(a1,b1) == 0
    added_col_test = 55
    sm_fn = lambda a, b: (7 * a + 13 * b) % R
    expected_mid = (-(added_col_test + 333 + 444 + sm_fn(a2, b2))) % R
    expected_top = (-(added_col_test + expected_mid + 111 + 222 + sm_fn(a1, b1))) % R
    def _mock_descent(s, q, r_root):
        if (s, q) == (1, 101):
            return [(a1, b1, [97, 5], [101, 7])]
        if (s, q) == (0, 97):
            return [(a2, b2, [97, 11], [13])]
        return []
    synth_tbl = {
        "logs": synth_logs,
        "sm": [999, 888],
        "sm_by_side": {0: [999], 1: [888]},
        "added_column": added_col_test,
        "bad_ideals": [777],
    }
    got_top = descend_ideal_log(1, 101, _r(a1, b1, 101), synth_tbl, _mock_descent, sm_eval_fn=sm_fn, min_descent_q=2)
    assert got_top == expected_top, f"2-level descent mismatch: {got_top} != {expected_top}"
    # Verify CP3FB04 (with cached log_g) round-trip + CP3FB03 (without log_g) + truncation rejection
    with tempfile.TemporaryDirectory() as td:
        bin_f = Path(td) / "cp3_test.bin"
        save_binary_logs(synth_tbl, bin_f)
        loaded = load_cado_logs(bin_f)
        assert loaded == synth_tbl, f"CP3FB03 round-trip failed: {loaded} != {synth_tbl}"
        synth_v4 = dict(synth_tbl, log_g=0x123456789ABCDEF % R)
        bin_f4 = Path(td) / "cp3_test_v4.bin"
        save_binary_logs(synth_v4, bin_f4)
        loaded4 = load_cado_logs(bin_f4)
        assert loaded4 == synth_v4, f"CP3FB04 round-trip failed: {loaded4} != {synth_v4}"
        bin_f.write_bytes(bin_f.read_bytes()[:-4])
        try:
            load_binary_logs(bin_f)
            raise AssertionError("truncated CP3FB03 did not raise ValueError")
        except ValueError:
            pass
    # Verify OneMissTableC3 algebraic elimination across Galois-3 conjugates
    om = OneMissTableC3(max_bits=68)
    z_true, l_rep_true = 42424242 % R, 99887766 % R
    orb_test = fg3.ideal_orbit(101, 17)
    r0, m0 = orb_test[0]
    r1, m1 = orb_test[1]
    l0_true = (l_rep_true * m0) % R
    l1_true = (l_rep_true * m1) % R
    # Normalize so rep is min(orb)
    canon_key, _ = om.canon(0, 101, r0)
    assert canon_key[2] == min(r for r, _ in orb_test)
    b1 = (z_true - 3 * l0_true) % R
    b2 = (z_true - 5 * l1_true) % R
    assert om.add(0, 101, r0, 3, b1) is None
    hit = om.add(0, 101, r1, 5, b2)
    assert hit is not None and hit[0] == z_true, f"OneMissTableC3 failed: got {hit}, expected z={z_true}"
    # Verify Guillevic projective degree-5 side-0 LLL lift (~480-bit Res(H, f)) + R(t) interpolation + decomposition
    g_lifts = guillevic_side0_lift(g1_x, g_m)
    assert len(g_lifts) >= 2, "guillevic_side0_lift produced < 2 valid lifts"
    g_res_bits = abs(poly_resultant(g_lifts[0], f)).bit_length()
    assert g_res_bits < 510, f"unexpectedly large Guillevic Res(H, f): {g_res_bits} bits"
    rz = interpolate_resultant_poly(g_lifts[0], g_lifts[1], f)
    assert eval_poly_homog(rz, 5, 3) == poly_resultant([3 * a + 5 * b for a, b in zip(g_lifts[0], g_lifts[1])], f)
    # Regression test: non-monic f_poly with degree drop at interpolation point t=0 (h0[-1]==0)
    rz_nm = interpolate_resultant_poly([1, 2, 3, 4, 5, 0], [1, 0, 1, 0, 1, 1], [1, 1, 0, 1, 0, 1, 2])
    assert eval_poly_homog(rz_nm, 0, 1) == 2 * poly_resultant([1, 2, 3, 4, 5], [1, 1, 0, 1, 0, 1, 2])
    assert eval_poly_homog(rz_nm, 5, 3) == poly_resultant(
        [3 * a + 5 * b for a, b in zip([1, 2, 3, 4, 5, 0], [1, 0, 1, 0, 1, 1])],
        [1, 1, 0, 1, 0, 1, 2],
    )
    # Verify decompose_side0_poly on a small synthetic polynomial H(x) = 3*(x - 17) (tests content stripping)
    dec = decompose_side0_poly([-51, 3], f, max_prime_bits=62)
    assert dec is not None and len(dec) > 0, "decompose_side0_poly failed on linear test"
    # Verify fold_galois3 closure on synthetic table
    g3_logs = {(0, 101, 17): 12345}
    added_g3, mism_g3 = fg3.close_dlog_table(g3_logs)
    assert added_g3 == 2 and mism_g3 == 0, f"fold_galois3 closure failed: {added_g3}, {mism_g3}"
    k_test = 0xCAFEBABE123456789ABCDEF % R
    assert verify_ecdlp_solution(k_test, c3.ec_mul(k_test, (c3.GX, c3.GY)))
    print(f"[PASS] CP3-240 psi cache, Guillevic deg-5 LLL ({g_res_bits}b norm), 2-level descent, CP3FB03 & Galois-3 verified!")
    print(f"       w0 in F_p[x]/(poly1) verified multiplicative; mapped e_r(G, T)^R == 1")
    print(f"       Stage-5A 6D LLL max|coeff| = {max_bits} bits (~p^(1/2) = 120 bits)")


def main():
    ap = argparse.ArgumentParser(description="CP3-240 Conjugation NFS online solver")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--poly", type=str, default=str(HERE / "cp3_240.poly"))
    ap.add_argument("--logs", type=str, default="")
    ap.add_argument("--verify-galois", action="store_true", help="Close & verify Galois-3 orbits on --logs")
    ap.add_argument("--save-bin", type=str, default="", help="Optional path to save closed CP3FB03 binary table")
    ap.add_argument("--qx", type=str, default="", help="Target point Q.x (decimal or 0x hex)")
    ap.add_argument("--qy", type=str, default="", help="Target point Q.y (decimal or 0x hex)")
    ap.add_argument("--serve", action="store_true", help="Preload table + log_g and read 'qx qy' lines from stdin")
    ap.add_argument("--cache-log-g", action="store_true", help="Compute and save log(g_T) in CP3FB04 header (--save-bin required)")
    ap.add_argument("--cado-build", type=str, default="", help="CADO-NFS build dir containing sieve/las_descent and filter/sm_simple")
    ap.add_argument("--sieve-bin", type=str, default=str(HERE / "init_split_sieve"), help="Compiled init_split_sieve binary")
    ap.add_argument("--las-cpu", type=str, default="", help="Optional las_cpu binary to keep resident via --serve for special-q descent")
    ap.add_argument("--galois", type=str, default="autom3.2g", help="Galois orbit filter passed to las_cpu --serve")
    ap.add_argument("--fb0", type=str, default="", help="Precomputed side-0 factor base (.gz)")
    ap.add_argument("--fb1", type=str, default="", help="Precomputed side-1 factor base (.gz)")
    ap.add_argument("--lim0", type=int, default=10_000_000, help="Side-0 factor base bound matching --fb0")
    ap.add_argument("--lim1", type=int, default=16_000_000, help="Side-1 factor base bound matching --fb1")
    ap.add_argument("--max-prime-bits", type=int, default=68, help="Max prime bit-length for initial splitting")
    ap.add_argument("--threads", type=int, default=32, help="Threads per sieve / las_descent call")
    args = ap.parse_args()
    if args.selftest or not args.logs:
        selftest(args.poly)
        return
    if args.cache_log_g and not args.save_bin:
        raise SystemExit("ERROR: --cache-log-g requires --save-bin <path>")
    tbl = load_cado_logs(args.logs)
    print(f"Loaded CP3-240 CADO logs: {len(tbl['logs']):,} ideals, {len(tbl['sm'])} SMs", flush=True)
    if args.verify_galois or (args.qx and args.qy) or args.serve or args.cache_log_g:
        added, mismatches = fg3.close_dlog_table(tbl["logs"])
        print(f"Galois-3 closure: +{added:,} ideals (total {len(tbl['logs']):,}), mismatches={mismatches}", flush=True)
        if mismatches > 0:
            raise SystemExit(f"ERROR: {mismatches} Galois-3 orbit mismatches in {args.logs}")
    if args.save_bin and not args.cache_log_g:
        save_binary_logs(tbl, args.save_bin)
        print(f"Saved CP3FB03 binary log table to {args.save_bin}", flush=True)
    if (args.qx and args.qy) or args.serve or args.cache_log_g:
        if not args.cado_build:
            raise SystemExit("ERROR: --cado-build is required to solve (--qx/--qy/--serve/--cache-log-g)")
        _, f_poly, g_poly = load_poly(args.poly)
        g_m = monic_mod_p(g_poly)
        w0 = find_field_isomorphism(g_m)
        T = c3.find_fp3_point()
        g_x = apply_iso(c3.tate_pairing((c3.GX, c3.GY), T), w0, g_m)
        build = Path(args.cado_build)
        sm_ab_fn, sm_s0_fn = make_sm_simple_evaluator(args.poly, build / "filter" / "sm_simple", tbl)
        persistent_las = None
        if args.las_cpu:
            persistent_las = PersistentLasCpu(
                args.poly, args.las_cpu, lim0=args.lim0, lim1=args.lim1, galois=args.galois, threads=args.threads,
            )
        try:
            descent_fn = make_adaptive_las_descent(
                args.poly, args.fb0 or None, args.fb1 or None, build / "sieve" / "las_descent",
                lim0=args.lim0, lim1=args.lim1, threads=args.threads, persistent_las=persistent_las,
            )
            sieve_bin = Path(args.sieve_bin)
            shared_memo, shared_failed = {}, {}
            log_g = tbl.get("log_g")
            if log_g:
                print(f"[1/2] Reusing cached log(g_T) = 0x{log_g:x} (skipped Stage-3 descent!)", flush=True)
            else:
                print("[1/2] Computing log(g_T)...", flush=True)
                e_g, log_ge = solve_target_log(
                    g_x, g_x, g_m, f_poly, tbl, descent_fn, sm_ab_fn, sm_s0_fn,
                    sieve_bin=sieve_bin, max_prime_bits=args.max_prime_bits, threads=args.threads,
                    memo=shared_memo, failed=shared_failed,
                )
                # g_x * g_x^e_g = g_x^(e_g + 1)
                log_g = (log_ge * pow((e_g + 1) % R, -1, R)) % R
                if log_g == 0:
                    raise SystemExit("ERROR: computed log(g_T) == 0 mod R; check BWC solution / SM weights")
                tbl["log_g"] = log_g
            if args.cache_log_g and args.save_bin:
                save_binary_logs(tbl, args.save_bin)
                print(f"Saved CP3FB04 (with cached log_g) to {args.save_bin}", flush=True)

            def _solve_one(qx, qy):
                q_x = apply_iso(c3.tate_pairing((qx, qy), T), w0, g_m)
                e_q, log_qge = solve_target_log(
                    q_x, g_x, g_m, f_poly, tbl, descent_fn, sm_ab_fn, sm_s0_fn,
                    sieve_bin=sieve_bin, max_prime_bits=args.max_prime_bits, threads=args.threads,
                    memo=shared_memo, failed=shared_failed, log_g=log_g,
                )
                log_q = (log_qge - e_q * log_g) % R
                d = (log_q * pow(log_g, -1, R)) % R
                if not verify_ecdlp_solution(d, (qx, qy)):
                    raise RuntimeError(f"ERROR: recovered d={d} failed d*G == Q check!")
                return d

            if args.serve:
                print("ready", flush=True)
                for line in sys.stdin:
                    parts = line.strip().split()
                    if len(parts) < 2:
                        continue
                    try:
                        d = _solve_one(int(parts[0], 0), int(parts[1], 0))
                        print(f"{d:x}", flush=True)
                    except Exception as exc:
                        print(f"ERROR {exc}", flush=True)
            elif args.qx and args.qy:
                qx = int(args.qx, 0)
                qy = int(args.qy, 0)
                print("[2/2] Computing log(q_T)...", flush=True)
                d = _solve_one(qx, qy)
                print(f"SOLVED CP3-240! d = {d} (0x{d:x})")
        finally:
            if persistent_las is not None:
                persistent_las.close()


if __name__ == "__main__":
    main()
