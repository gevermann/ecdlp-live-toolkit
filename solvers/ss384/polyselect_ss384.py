#!/usr/bin/env python3
"""Clean-room MIT polynomial selector, exact LLL reducer, and verifier for SS-384 (ecdlp.live).

SS-384 target:
  - p: 384-bit SHA-512 NUMS prime, p == 3 (mod 4), p + 1 == 4*n (supersingular k = 2)
  - Target field: F_{p^2} = F_p[t] / (t^2 + 1) (768-bit)

Implements five exact non-trivial Joux-Lercier / Conjugation families:
  1. StdJL(4, 3)     over Q[x]           -> 2D LLL, ||f_1|| ~ 193b (exports CADO-NFS .poly)
  2. Even(4, 2)      over Q[x]           -> 2D LLL, x -> -x (cp3_240 autom2-neg / CADO autom2.2)
  3. autom2.2g (4,2) over Q[x]           -> 2D LLL, x -> -1/x (cp3_240 historical autom2.2g)
  4. TowerJL(3, 2)   over Q[t]/(t^2+1)[x]-> 6D LLL, ||f_1|| ~ 128b
  5. TowerJL(4, 3)   over Q[t]/(t^2+1)[x]-> 8D LLL, ||f_1|| ~  96b

Zero external dependencies (pure Python exact-integer/Fraction LLL).
"""
import argparse
from fractions import Fraction
import math

# Exact SS-384 curve parameters (verified against ecdlp.live/api/curve/ss-384).
P = 0xBAEC132C88743609FF6B1EFA5BD37A5E2DB0D1668E9E29D1CACAA4B0DB95460C0DE5CA65547E047D5A7C7EBB7431238B
N = 0x2EBB04CB221D0D827FDAC7BE96F4DE978B6C3459A3A78A7472B2A92C36E5518303797299551F811F569F1FAEDD0C48E3
assert P % 4 == 3
assert P + 1 == 4 * N


# ---------------- Pure-Python Exact Integer LLL & Jacobi (delta = 0.99) ----------------
def _dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def _round_div(num, den):
    """Exact integer round(Fraction(num, den)) with round-half-to-even."""
    if den < 0:
        num, den = -num, -den
    q, r = divmod(num, den)
    twice_r = r + r
    if twice_r > den or (twice_r == den and (q & 1) == 1):
        q += 1
    return q


def _jacobi(a, n):
    """Fast Jacobi symbol (a | n) for odd n >= 3 (avoids 384-bit modpow)."""
    a %= n
    t = 1
    while a != 0:
        tz = (a & -a).bit_length() - 1
        if tz:
            a >>= tz
            if tz & 1:
                r = n & 7
                if r == 3 or r == 5:
                    t = -t
        a, n = n, a
        if (a & 3) == 3 and (n & 3) == 3:
            t = -t
        a %= n
    return t if n == 1 else 0


def _lll_2d_exact(b0, b1):
    """Exact integer 2D LLL matching round(Fraction) tie-breaking."""
    u0, u1 = int(b0[0]), int(b0[1])
    v0, v1 = int(b1[0]), int(b1[1])
    nu = u0 * u0 + u1 * u1
    nv = v0 * v0 + v1 * v1
    if nv < nu:
        u0, u1, v0, v1 = v0, v1, u0, u1
        nu, nv = nv, nu
    while True:
        if nu == 0:
            break
        mu = _round_div(u0 * v0 + u1 * v1, nu)
        if mu == 0:
            break
        v0 -= mu * u0
        v1 -= mu * u1
        nv = v0 * v0 + v1 * v1
        if nv < nu:
            u0, u1, v0, v1 = v0, v1, u0, u1
            nu, nv = nv, nu
        else:
            break
    return [[u0, u1], [v0, v1]]


def lll_reduce(basis, delta=Fraction(99, 100)):
    """Exact integer Bareiss Lenstra-Lenstra-Lovasz reduction (delta = 0.99)."""
    B = [list(map(int, row)) for row in basis if any(x != 0 for x in row)]
    if len(B) <= 1:
        return B
    n = len(B)
    m = len(B[0])
    if n == 2 and m == 2 and delta == Fraction(99, 100):
        return _lll_2d_exact(B[0], B[1])
    if isinstance(delta, Fraction):
        d_num, d_den = delta.numerator, delta.denominator
    else:
        f_d = Fraction(delta).limit_denominator(1000000)
        d_num, d_den = f_d.numerator, f_d.denominator

    def gram_schmidt(rows):
        mu = [[0] * n for _ in range(n)]
        d = [1] * (n + 1)
        for i in range(n):
            ri = rows[i]
            for j in range(i + 1):
                rj = rows[j]
                u = sum(ri[t] * rj[t] for t in range(m))
                for t in range(j):
                    u = (d[t + 1] * u - mu[i][t] * mu[j][t]) // d[t]
                if j < i:
                    mu[i][j] = u
                else:
                    d[i + 1] = u
        return mu, d

    mu, d = gram_schmidt(B)
    k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            if d[j + 1] != 0 and 2 * abs(mu[k][j]) >= d[j + 1]:
                c = _round_div(mu[k][j], d[j + 1])
                if c != 0:
                    B[k] = [B[k][i] - c * B[j][i] for i in range(m)]
                    mu, d = gram_schmidt(B)
        if d_den * (d[k + 1] * d[k - 1] + mu[k][k - 1] * mu[k][k - 1]) >= d_num * d[k] * d[k]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            mu, d = gram_schmidt(B)
            k = max(k - 1, 1)
    B.sort(key=lambda r: _dot(r, r))
    return B


# ---------------- F_{p^2} = F_p[t]/(t^2 + 1) ----------------
def fp2_mul(a, b):
    return ((a[0] * b[0] - a[1] * b[1]) % P, (a[0] * b[1] + a[1] * b[0]) % P)


def fp2_pow(a, e):
    res = (1, 0)
    b = a
    while e:
        if e & 1:
            res = fp2_mul(res, b)
        b = fp2_mul(b, b)
        e >>= 1
    return res


def fp2_sqrt_of_neg_int(d):
    """Exact sqrt(d) in F_{p^2} for small integer d that is a non-square mod p (always a square in F_{p^2}!)."""
    d_mod = d % P
    if pow(d_mod, (P - 1) // 2, P) == 1:
        r = pow(d_mod, (P + 1) // 4, P)
        return (r, 0)
    # -d is a square in F_p since p == 3 (mod 4) => sqrt(d) = sqrt(-d) * t!
    r = pow((-d_mod) % P, (P + 1) // 4, P)
    return (0, r)


def fp2_eval_poly_q(coeffs, m):
    """Evaluate sum coeffs[k] * m^k in F_{p^2} (coeffs in Z)."""
    acc = (0, 0)
    pw = (1, 0)
    for c in coeffs:
        cm = c % P
        acc = ((acc[0] + cm * pw[0]) % P, (acc[1] + cm * pw[1]) % P)
        pw = fp2_mul(pw, m)
    return acc


def fp2_eval_poly_zi(coeffs, m):
    """Evaluate sum (c0 + c1*t) * m^k in F_{p^2} (coeffs in Z[t])."""
    acc = (0, 0)
    pw = (1, 0)
    for c0, c1 in coeffs:
        term = fp2_mul((c0 % P, c1 % P), pw)
        acc = ((acc[0] + term[0]) % P, (acc[1] + term[1]) % P)
        pw = fp2_mul(pw, m)
    return acc


# ---------------- Polynomial Builders ----------------
def build_std_jl(d0, d1, c_const):
    """StdJL(4, 3) over Q[x]: finds irreducible f0(x) = x^4 + c_const*x^2 + b with a root m in
    F_{p^2} \\ F_p, then constructs a degree-3 primitive irreducible f1(x) vanishing at m via
    exact 2D LLL on the x^2 + r^2 congruence lattice (||f1||_inf ~ p^(1/2) = 192b).
    """
    assert d0 == 4 and d1 == 3, "StdJL builder currently targets (4, 3)"
    for b in range(2, 50):
        disc = c_const * c_const - 4 * b
        if disc == 0:
            continue
        if disc > 0 and math.isqrt(disc) ** 2 == disc:
            continue  # reducible over Q as (x^2 - r1)(x^2 - r2)
        sb = math.isqrt(b)
        if sb * sb == b:
            if any(s2 >= 0 and math.isqrt(s2) ** 2 == s2 for s2 in (2 * sb - c_const, -2 * sb - c_const)):
                continue  # reducible over Q as (x^2 + s*x +/- sb)(x^2 - s*x +/- sb)
        if pow(disc % P, (P - 1) // 2, P) == 1:
            sd = pow(disc % P, (P + 1) // 4, P)
            for sgn in (1, -1):
                y = ((-c_const + sgn * sd) * pow(2, -1, P)) % P
                if pow(y, (P - 1) // 2, P) == P - 1:
                    m = fp2_sqrt_of_neg_int(y)
                    f0 = [b, 0, c_const, 0, 1]
                    assert fp2_eval_poly_q(f0, m) == (0, 0)
                    r2 = (-m[1] * m[1]) % P
                    red = lll_reduce([[P, 0], [(-r2) % P, 1]])
                    u0, u2 = red[0]
                    v0, v2 = red[1]
                    f1 = [u0, v0, u2, v2]
                    if f1[-1] < 0:
                        f1 = [-c for c in f1]
                    assert f1[-1] != 0 and math.gcd(*f1) == 1
                    assert m[1] != 0 and fp2_eval_poly_q(f1, m) == (0, 0)
                    # Certify irreducibility of f1 over Q via irreducibility mod a small prime q (deg 3 => no roots mod q).
                    cert_q = None
                    for q in (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43):
                        if f1[-1] % q == 0:
                            continue
                        if all(sum((c % q) * pow(xv, k, q) for k, c in enumerate(f1)) % q != 0 for xv in range(q)):
                            cert_q = q
                            break
                    if cert_q is None:
                        continue
                    return f0, f1, m
    raise RuntimeError("no StdJL(4,3) polynomial found")


def build_tower_jl(d0, d1, d_const=2):
    """TowerJL(d0, d1) over K_0 = Q[t]/(t^2 + 1) with d1 < d0 (ZERO trivial multiples of f0!).

    Uses an irreducible cubic x^3 + a*x + b (d0=3) or x^4 - c (d0=4) over Q with a root
    m in F_{p^2} \\ F_p, then finds f1 in Z[t][x] of degree d1 < d0 vanishing at m via
    exact 2*(d1+1)-dim LLL (||f1||_inf ~ p^(1 / (d1 + 1))).
    """
    assert d1 < d0
    # Find small (a0, a1) with m = (a0, a1) in F_{p^2} solving m^{d0} == d_const in F_{p^2},
    # specifically pick d_const = s^2 where s is non-square mod p -> for d0=4, m^2 = s -> m = sqrt(s) in F_{p^2}!
    # Actually simplest exact root for ANY d0: pick any small (c0, c1) != 0, set m = (c0, c1) or solve x^d0 - d = 0 in F_{p^2}!
    if d0 == 3:
        # Find irreducible cubic f0(x) = x^3 + a*x + b over Q that splits (1 + 2) mod p
        # -> quadratic factor gives exact root m in F_{p^2} \ F_p via one sqrt mod p!
        def poly_mod_mul(u, v):
            w = [0] * (len(u) + len(v) - 1)
            for i, cu in enumerate(u):
                for j, cv in enumerate(v):
                    w[i + j] = (w[i + j] + cu * cv) % P
            return w

        def poly_mod_rem(u, mod_p):
            u = list(u)
            dm = len(mod_p) - 1
            while len(u) - 1 >= dm:
                c = u[-1] % P
                if c:
                    shift = len(u) - 1 - dm
                    for i in range(dm + 1):
                        u[shift + i] = (u[shift + i] - c * mod_p[i]) % P
                u.pop()
            while u and u[-1] == 0:
                u.pop()
            return u

        def poly_mod_pow(base, exp, mod_p):
            res = [1]
            b = poly_mod_rem(base, mod_p)
            while exp:
                if exp & 1:
                    res = poly_mod_rem(poly_mod_mul(res, b), mod_p)
                b = poly_mod_rem(poly_mod_mul(b, b), mod_p)
                exp >>= 1
            return res

        def poly_mod_gcd(u, v):
            while v:
                inv = pow(v[-1], -1, P)
                v = [(c * inv) % P for c in v]
                u, v = v, poly_mod_rem(u, v)
            if u:
                inv = pow(u[-1], -1, P)
                u = [(c * inv) % P for c in u]
            return u

        m = None
        f0 = None
        for a_c in range(1, 20):
            for b_c in range(1, 20):
                # Reject reducible cubics over Q (rational root divides b_c)
                if any(r**3 + a_c * r + b_c == 0 for r in range(-b_c, b_c + 1) if r != 0 and b_c % r == 0):
                    continue
                cand = [b_c % P, a_c % P, 0, 1]
                xp = poly_mod_pow([0, 1], P, cand)
                # x^p - x mod cand
                if len(xp) < 2:
                    xp = xp + [0] * (2 - len(xp))
                xp[1] = (xp[1] - 1) % P
                while xp and xp[-1] == 0:
                    xp.pop()
                g = poly_mod_gcd(cand, xp)
                if len(g) == 2:
                    # Exact linear root r in F_p => divide out (x - r) -> quadratic x^2 + r*x + (r^2 + a_c)
                    r = (-g[0]) % P
                    qa = r
                    qb = (r * r + a_c) % P
                    disc = (qa * qa - 4 * qb) % P
                    if disc == 0 or pow(disc, (P - 1) // 2, P) != P - 1:
                        continue
                    sd = pow((-disc) % P, (P + 1) // 4, P)
                    inv2 = pow(2, -1, P)
                    m = ((-qa * inv2) % P, (sd * inv2) % P)
                    f0 = [(b_c, 0), (a_c, 0), (0, 0), (1, 0)]
                    break
            if m is not None:
                break
        if m is None:
            raise RuntimeError("no (1+2)-splitting cubic f0 found for SS-384")
    elif d0 == 4:
        # Pick small c (non-square mod p) where s = sqrt(c) is a square in F_{p^2} -> m = c^(1/4) in F_{p^2}!
        for c in range(2, 50):
            if pow(c, (P - 1) // 2, P) == 1:
                continue
            s = fp2_sqrt_of_neg_int(c)
            if fp2_pow(s, (P * P - 1) // 2) == (1, 0):
                qm1 = P * P - 1
                s2 = 0
                while (qm1 & 1) == 0:
                    qm1 >>= 1
                    s2 += 1
                z = (1, 1)
                while fp2_pow(z, (P * P - 1) // 2) == (1, 0):
                    z = (z[0] + 1, z[1])
                cc = fp2_pow(z, qm1)
                r = fp2_pow(s, (qm1 + 1) // 2)
                tt = fp2_pow(s, qm1)
                mm = s2
                while tt != (1, 0):
                    i = 1
                    tmp = fp2_mul(tt, tt)
                    while tmp != (1, 0):
                        tmp = fp2_mul(tmp, tmp)
                        i += 1
                    bb = fp2_pow(cc, 1 << (mm - i - 1))
                    r = fp2_mul(r, bb)
                    cc = fp2_mul(bb, bb)
                    tt = fp2_mul(tt, cc)
                    mm = i
                m = r
                m2 = fp2_mul(m, m)
                if fp2_mul(m2, m2) == (c % P, 0):
                    d_const = c
                    break
        else:
            raise RuntimeError("no root m in F_{p^2} for x^4 - c")
        f0 = [(-d_const, 0)] + [(0, 0)] * (d0 - 1) + [(1, 0)]
    else:
        raise ValueError(f"unsupported d0={d0}")
    assert fp2_eval_poly_zi(f0, m) == (0, 0), "f0(m) != 0"

    # Build exact 2*(d1 + 1)-dimensional Z-lattice for f1(x) = sum_{k=0}^{d1} (a_k + b_k*t)*x^k vanishing at m mod p!
    # Basis rows: [p, 0, ...], [0, p, ...], and for k = 1..d1:
    #   (a_k = 1, b_k = 0) -> real/imag residue = m^k
    #   (a_k = 0, b_k = 1) -> real/imag residue = t * m^k = (-m^k.im, m^k.re)
    dim = 2 * (d1 + 1)
    lat = []
    # First two rows: p * e0, p * e1
    lat.append([P] + [0] * (dim - 1))
    lat.append([0, P] + [0] * (dim - 2))
    pw = m
    for k in range(1, d1 + 1):
        # Row for a_k = 1 -> cancels (-pw[0], -pw[1]) at (a_0, b_0)
        r_a = [0] * dim
        r_a[0] = (-pw[0]) % P
        r_a[1] = (-pw[1]) % P
        r_a[2 * k] = 1
        lat.append(r_a)
        # Row for b_k = 1 -> t * pw = (-pw[1], pw[0])
        r_b = [0] * dim
        r_b[0] = pw[1] % P
        r_b[1] = (-pw[0]) % P
        r_b[2 * k + 1] = 1
        lat.append(r_b)
        pw = fp2_mul(pw, m)

    red = lll_reduce(lat)
    v = red[0]
    f1 = [(v[2 * k], v[2 * k + 1]) for k in range(d1 + 1)]
    assert f1[-1] != (0, 0), "TowerJL f1 dropped degree"
    assert m[1] != 0, "common root m unexpectedly in F_p"
    content_g = math.gcd(*[abs(x) for pair in f1 for x in pair])
    assert content_g == 1, f"TowerJL f1 not primitive (Z-content={content_g})"
    assert fp2_eval_poly_zi(f1, m) == (0, 0), "TowerJL f1(m) != 0 in F_{p^2}"
    return f0, f1, m


def _eval_homog_mod(f, a, b, mod):
    assert math.gcd(*[abs(c) for c in f]) == 1, "_murphy_alpha requires a primitive polynomial"
    d = len(f) - 1
    acc = 0
    for k, c in enumerate(f):
        acc = (acc + (c % mod) * pow(a, k, mod) * pow(b, d - k, mod)) % mod
    return acc


def _q_adic_contrib(f, q, r0, projective=False, depth=0, max_depth=8):
    """Recursive E[v_q] contribution from a non-simple root (affine or projective), truncated at max_depth."""
    if depth >= max_depth:
        return 0.0
    mod = q ** (depth + 1)
    # Count probability mass within this congruence class divisible by q^(depth+1)
    # Base case depth==0: called for a single root class r0 mod q (mass 1 / (q + 1))
    assert math.gcd(*[abs(c) for c in f]) == 1, "_murphy_alpha requires a primitive polynomial"
    d = len(f) - 1
    # Check if every lift t in 0..q-1 still vanishes mod q^(depth+2) or lifts cleanly
    next_mod = q ** (depth + 2)
    if projective:
        # F(1, b) with b = r0 + t * q^(depth+1)
        val_hits = [t for t in range(q) if _eval_homog_mod(f, 1, r0 + t * mod, next_mod) == 0]
    else:
        # F(a, 1) with a = r0 + t * q^(depth+1)
        val_hits = [t for t in range(q) if _eval_homog_mod(f, r0 + t * mod, 1, next_mod) == 0]
    if not val_hits:
        return 0.0
    # Check if every hit is a simple Hensel lift (derivative != 0 mod q): closed form 1/(q-1)!
    # Recurse directly for non-simple roots (truncation error scales as O(q^{-max_depth / m}) for multiplicity m).
    sub = 0.0
    for t in val_hits:
        next_r = r0 + t * mod
        # Check if derivative vanishes mod q at the original root? Even simpler: recurse unconditionally up to max_depth!
        sub += (1.0 / q) * (1.0 + _q_adic_contrib(f, q, next_r, projective, depth + 1, max_depth))
    return sub


def _murphy_alpha(f):
    """Murphy alpha estimate (smaller / more negative => better smoothness), with exact
    recursive q-adic lifting for non-simple affine or projective roots mod q.
    """
    assert math.gcd(*[abs(c) for c in f]) == 1, "_murphy_alpha requires a primitive polynomial"
    d = len(f) - 1
    alpha = 0.0
    for q in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97):
        exp_val = 0.0
        for r in range(q):
            if sum((c % q) * pow(r, k, q) for k, c in enumerate(f)) % q == 0:
                deriv = sum((k * (c % q)) * pow(r, k - 1, q) for k, c in enumerate(f) if k >= 1) % q
                if deriv != 0:
                    exp_val += q / (q * q - 1.0)
                else:
                    exp_val += (1.0 + _q_adic_contrib(f, q, r, projective=False)) / (q + 1.0)
        if f[-1] % q == 0:
            if d >= 1 and f[-2] % q != 0:
                exp_val += q / (q * q - 1.0)
            else:
                exp_val += (1.0 + _q_adic_contrib(f, q, 0, projective=True)) / (q + 1.0)
        alpha += (1.0 / (q - 1.0) - exp_val) * math.log(q)
    return alpha


def _is_irreducible_biquadratic(a2, a1, a0):
    """Necessary & sufficient check that a2*x^4 + a1*x^2 + a0 (a2>0, a0!=0) is irreducible over Q."""
    if a0 == 0 or a2 <= 0:
        return False
    disc = a1 * a1 - 4 * a2 * a0
    if disc == 0:
        return False
    if disc > 0 and math.isqrt(disc) ** 2 == disc:
        return False  # factors as (r1*x^2 + s1)(r2*x^2 + s2)
    # Check factorization into (p*x^2 + s*x +/- q)(p*x^2 - s*x +/- q): requires a2*a0 = t^2 and a2*(+/-2t - a1) = k^2
    prod = a2 * a0
    if prod > 0:
        t = math.isqrt(prod)
        if t * t == prod:
            for sgn in (1, -1):
                s2 = a2 * (2 * sgn * t - a1)
                if s2 >= 0 and math.isqrt(s2) ** 2 == s2:
                    return False
    return True


def build_even_conj42(max_a2=4, max_a1=12, max_a0=12, w0=1.0):
    """BGGM15 Even(4, 2) Conjugation over Q[x] with exact C_2 automorphism x -> -x:
      f0(x) = a2*x^4 + a1*x^2 + a0   (deg 4, tiny coeffs, even)
      f1(x) = u2*x^2 + u0            (deg 2, ~p^{1/2} = 192b, even; imaginary quad u0*u2>0 => unit_rank=0!)
    Product norm is p^{1/2} * A^6 (~30b smaller than StdJL(4,3) and TowerJL(4,3)!),
    plus 2x sieve / 2x FB / 4x LA speedup via x -> -x (cp3_240 autom2-neg / CADO-NFS autom2.2).
    """
    best = None
    checked = 0
    for a2 in range(1, max_a2 + 1):
        inv2a2 = pow(2 * a2, -1, P)
        for a1 in range(-max_a1, max_a1 + 1):
            for a0 in range(-max_a0, max_a0 + 1):
                if a0 == 0 or math.gcd(a2, math.gcd(abs(a1), abs(a0))) != 1:
                    continue
                if a2 == 1 and a1 == 0 and a0 == 1:
                    continue  # trivial x^4 + 1
                if not _is_irreducible_biquadratic(a2, a1, a0):
                    continue
                disc = a1 * a1 - 4 * a2 * a0
                if _jacobi(disc, P) != 1:
                    continue
                checked += 1
                sd = pow(disc % P, (P + 1) // 4, P)
                f0 = [a0, 0, a1, 0, a2]
                al0 = None
                for sgn in (1, -1):
                    y0 = ((-a1 + sgn * sd) * inv2a2) % P
                    if _jacobi(y0, P) != -1:
                        continue
                    red = _lll_2d_exact((P, 0), ((-y0) % P, 1))
                    u0, u2 = red[0]
                    if u0 == 0 or u2 == 0:
                        continue
                    if u2 < 0:
                        u0, u2 = -u0, -u2
                    prod = -u0 * u2
                    if prod >= 0 and math.isqrt(prod) ** 2 == prod:
                        continue  # f1 reducible over Q
                    if math.gcd(abs(u0), abs(u2)) != 1:
                        continue
                    res_g = a2 * u0 * u0 - a1 * u0 * u2 + a0 * u2 * u2
                    if res_g % P != 0:
                        continue
                    f1 = [u0, 0, u2]
                    skew = math.sqrt(abs(u0) / abs(u2))
                    skew_bits = 0.5 * math.log2(max(1.0, abs(u0) * abs(u2)))
                    f0_s = max(abs(a2) * skew * skew, abs(a1), abs(a0) / (skew * skew))
                    f0_bits = math.log2(max(f0_s, 1.0))
                    if al0 is None:
                        al0 = _murphy_alpha(f0)
                    al1 = _murphy_alpha(f1)
                    eff = skew_bits + al1 / math.log(2) + w0 * (f0_bits + al0 / math.log(2))
                    # Mild preference for imaginary quadratic side 1 (unit_rank_1 == 0, 0 SMs on g!)
                    imag = (u0 > 0)
                    rank_key = eff - (0.05 if imag else 0.0)
                    if best is None or rank_key < best["rank_key"]:
                        m = (0, pow((-y0) % P, (P + 1) // 4, P))
                        best = {
                            "rank_key": rank_key, "eff": eff, "skew_bits": skew_bits,
                            "f0_bits": f0_bits, "skew": skew, "al0": al0, "al1": al1, "imag": imag,
                            "f0": f0, "f1": f1, "m": m, "res_cof": abs(res_g) // P,
                            "checked": checked,
                        }
    if best is None:
        raise RuntimeError("no Even(4,2) Conjugation pair found")
    assert fp2_eval_poly_q(best["f0"], best["m"]) == (0, 0)
    assert fp2_eval_poly_q(best["f1"], best["m"]) == (0, 0)
    neg_m = ((-best["m"][0]) % P, (-best["m"][1]) % P)
    assert fp2_eval_poly_q(best["f0"], neg_m) == (0, 0)
    assert fp2_eval_poly_q(best["f1"], neg_m) == (0, 0)
    best["checked"] = checked
    return best


def build_autom22g_conj42(max_a0=4, max_a1=8, max_a2=8):
    """Conjugation(4, 2) invariant under x -> -1/x (cp3_240 --galois autom2.2g; historical name, not upstream CADO-NFS autom2.2):
      f0(x) = a0*(x^4 + 1) + a1*(x^3 - x) + a2*x^2
      f1(x) = u0*(x^2 - 1) + u1*x
    """
    inv2 = pow(2, -1, P)
    best = None
    for a0 in range(1, max_a0 + 1):
        inv2a0 = pow(2 * a0, -1, P)
        for a1 in range(-max_a1, max_a1 + 1):
            for a2 in range(-max_a2, max_a2 + 1):
                if math.gcd(a0, math.gcd(abs(a1), abs(a2))) != 1:
                    continue
                c_z = a2 + 2 * a0
                disc_z = a1 * a1 - 4 * a0 * c_z
                if disc_z == 0 or (disc_z > 0 and math.isqrt(disc_z) ** 2 == disc_z):
                    continue
                if _jacobi(disc_z, P) != 1:
                    continue
                sd = pow(disc_z % P, (P + 1) // 4, P)
                f0 = [a0, -a1, a2, a1, a0]
                al0 = None
                for sgn in (1, -1):
                    z = ((-a1 + sgn * sd) * inv2a0) % P
                    # For prime P > 2*a0 with P \nmid disc_z, disc_x = z^2 + 4 non-square mod P also guarantees f0 is irreducible over Q
                    # (if f0 split into two quadratics over Q, Q(x) = Q(z) forces z^2 + 4 to be a square mod P).
                    disc_x = (z * z + 4) % P
                    if _jacobi(disc_x, P) != -1:
                        continue
                    red = _lll_2d_exact((P, 0), ((-z) % P, 1))
                    u1, u0 = red[0]
                    if u0 == 0 or u1 == 0:
                        continue
                    if u0 < 0:
                        u0, u1 = -u0, -u1
                    if math.gcd(abs(u0), abs(u1)) != 1:
                        continue
                    d1 = u1 * u1 + 4 * u0 * u0
                    if math.isqrt(d1) ** 2 == d1:
                        continue  # f1 reducible over Q
                    f1 = [-u0, u1, u0]
                    f0_bits = math.log2(max(abs(c) for c in f0))
                    norm_bits = 0.5 * math.log2(2 * u0 * u0 + u1 * u1)
                    if al0 is None:
                        al0 = _murphy_alpha(f0)
                    al1 = _murphy_alpha(f1)
                    eff_f1 = norm_bits + (al0 + al1) / math.log(2)
                    eff = eff_f1 + f0_bits
                    if best is None or eff_f1 < best["eff_f1"]:
                        sm = pow((-disc_x) % P, (P + 1) // 4, P)
                        m = ((z * inv2) % P, (sm * inv2) % P)
                        best = {
                            "eff": eff, "eff_f1": eff_f1, "norm_bits": norm_bits, "skew": 1.0,
                            "al0": al0, "al1": al1, "f0": f0, "f1": f1, "m": m,
                        }
    if best is None:
        raise RuntimeError("no autom2.2g Conj(4,2) pair found")
    assert fp2_eval_poly_q(best["f0"], best["m"]) == (0, 0)
    assert fp2_eval_poly_q(best["f1"], best["m"]) == (0, 0)
    return best


def format_cado_poly(f0, f1, name="ss384_stdjl43", skew=1.0, comment=None):
    lines = [
        f"# CADO-NFS polynomial pair for SS-384 ({name})",
    ]
    if comment:
        lines.append(f"# {comment}")
    lines.extend([
        f"n: {P}",
        f"skew: {skew:.4f}" if skew != 1.0 else "skew: 1.0",
    ])
    for i, c in enumerate(f0):
        lines.append(f"c{i}: {c}")
    for i, c in enumerate(f1):
        lines.append(f"Y{i}: {c}")
    return "\n".join(lines) + "\n"


def max_bits_q(coeffs):
    return max(abs(c).bit_length() for c in coeffs)


def max_bits_zi(coeffs):
    return max(max(abs(a).bit_length(), abs(b).bit_length()) for a, b in coeffs)


def run_all(export_path=None, export_even42=None, export_autom22g=None, even_bound=12, max_a2=4, w0=1.0):
    print("=== SS-384 Exact LLL Polynomial Selection (p = 384b, p == 3 mod 4, F_{p^2} = 768b) ===")

    # 1. StdJL(4, 3) over Q[x]
    f0_s, f1_s, m_s = build_std_jl(4, 3, 1)
    print(f"\n[1] StdJL(4, 3) over Q[x] (2D baseline, no symmetry):")
    print(f"    f0(x) = {f0_s}  (max coeff {max_bits_q(f0_s)}b)")
    print(f"    f1(x) = deg 3  (max coeff {max_bits_q(f1_s)}b, Minkowski target ~192b)")
    print(f"    Verified common root m in F_{{p^2}} \\ F_p: f0(m)=0, f1(m)=0  [EXACT]")
    if export_path:
        with open(export_path, "w") as fp:
            fp.write(format_cado_poly(f0_s, f1_s))
        print(f"    Exported CADO-NFS poly -> {export_path}")

    # 2. Even(4, 2) Conjugation (BGGM15) — RECOMMENDED (C_2: x -> -x, autom2-neg / CADO autom2.2)
    ev = build_even_conj42(max_a2=max_a2, max_a1=even_bound, max_a0=even_bound, w0=w0)
    print(f"\n[2] Even(4, 2) Conjugation [RECOMMENDED, C_2 x->-x, autom2-neg / CADO autom2.2, w0={w0}] (scanned {ev['checked']} quadratics):")
    print(f"    f0(x) = {ev['f0']}  (deg 4, even, max coeff {max_bits_q(ev['f0'])}b, s0={ev['f0_bits']:.2f}b, alpha={ev['al0']:+.2f})")
    print(f"    f1(x) = deg 2, even  (max coeff {max_bits_q(ev['f1'])}b, sqrt|uv|={ev['skew_bits']:.2f}b, "
          f"skew={ev['skew']:.3f}, alpha={ev['al1']:+.2f}, eff={ev['eff']:.2f}b, imag={ev['imag']}, Res/p={ev['res_cof']})")
    print(f"    Verified common roots +/-m in F_{{p^2}} \\ F_p: f0(+/-m)=f1(+/-m)=0  [EXACT]")
    if export_even42:
        cmt = f"BGGM15 Even(4,2) Conjugation; x -> -x (cp3_240 -galois autom2-neg / CADO-NFS -galois autom2.2), sqside=0 (Y=g heavy side), imag={ev['imag']} (unit_rank_g={0 if ev['imag'] else 1})"
        with open(export_even42, "w") as fp:
            fp.write(format_cado_poly(ev["f0"], ev["f1"], name="ss384_conj42_even", skew=ev["skew"], comment=cmt))
        print(f"    Exported CADO-NFS poly -> {export_even42}")

    # 3. autom2.2g Conjugation(4, 2) (x -> -1/x, native cp3_240 --galois autom2.2g!)
    a22 = build_autom22g_conj42(max_a0=4, max_a1=8, max_a2=8)
    print(f"\n[3] autom2.2g Conjugation(4, 2) [C_2 x->-1/x, cp3_240 historical name]:")
    print(f"    f0(x) = {a22['f0']}  (deg 4, alpha={a22['al0']:+.2f})")
    print(f"    f1(x) = deg 2  (max coeff {max_bits_q(a22['f1'])}b, norm={a22['norm_bits']:.2f}b, alpha={a22['al1']:+.2f}, eff={a22['eff']:.2f}b)")
    print(f"    Verified common root m in F_{{p^2}} \\ F_p: f0(m)=f1(m)=0  [EXACT]")
    if export_autom22g:
        cmt = "Conjugation(4,2) invariant under x -> -1/x; cp3_240 -galois autom2.2g (historical name, not upstream CADO-NFS autom2.2) -sqside 0 (Y=g heavy side)"
        with open(export_autom22g, "w") as fp:
            fp.write(format_cado_poly(a22["f0"], a22["f1"], name="ss384_conj42_a22g", skew=1.0, comment=cmt))
        print(f"    Exported CADO-NFS poly -> {export_autom22g}")

    # 4. TowerJL(3, 2) over Q[t]/(t^2+1)[x] (6D exact LLL!)
    f0_32, f1_32, m_32 = build_tower_jl(3, 2, 2)
    print(f"\n[4] TowerJL(3, 2) over Q[t]/(t^2+1)[x] (6D exact LLL):")
    print(f"    f0(x) = {f0_32}  (max coeff {max_bits_zi(f0_32)}b)")
    print(f"    f1(x) = deg 2  (max coeff {max_bits_zi(f1_32)}b, Minkowski target ~128b)")
    print(f"    Verified common root m in F_{{p^2}} \\ F_p: f0(m)=0, f1(m)=0  [EXACT]")

    # 5. TowerJL(4, 3) over Q[t]/(t^2+1)[x] (8D exact LLL!)
    f0_43, f1_43, m_43 = build_tower_jl(4, 3, 2)
    print(f"\n[5] TowerJL(4, 3) over Q[t]/(t^2+1)[x] (8D exact LLL):")
    print(f"    f0(x) = {f0_43}  (max coeff {max_bits_zi(f0_43)}b)")
    print(f"    f1(x) = deg 3  (max coeff {max_bits_zi(f1_43)}b, Minkowski target ~96b)")
    print(f"    Verified common root m in F_{{p^2}} \\ F_p: f0(m)=0, f1(m)=0  [EXACT]")

    print("\nALL SS-384 POLYNOMIAL PAIRS GENERATED & VERIFIED EXACTLY IN F_{p^2}!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-cado", default="", help="Write StdJL(4,3) CADO-NFS .poly file here")
    ap.add_argument("--export-even42", default="", help="Write Even(4,2) Conjugation (autom2-neg / CADO autom2.2) .poly file here")
    ap.add_argument("--export-autom22g", default="", help="Write autom2.2g Conjugation(4,2) .poly file here")
    ap.add_argument("--even-bound", type=int, default=12, help="Search bound for |a1|, |a0| in Even(4,2) (default: 12)")
    ap.add_argument("--max-a2", type=int, default=4, help="Search bound for a2 in Even(4,2) (default: 4)")
    ap.add_argument("--w0", type=float, default=1.0, help="Side-0 weight in Even(4,2) eff score (default: 1.0; ~0.5-0.6 for Dickman)")
    args = ap.parse_args()
    run_all(args.export_cado or None, args.export_even42 or None, args.export_autom22g or None,
            args.even_bound, args.max_a2, args.w0)


if __name__ == "__main__":
    main()
