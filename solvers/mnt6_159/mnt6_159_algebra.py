#!/usr/bin/env python3
"""Clean-room MIT algebra, Tate pairing, C_6 orbits, Schirokauer maps, and 6D yield sampler
for MNT6-159 SexTNFS (ecdlp.live).

Key upgrade over MNT6-124 (K_{3,7} + Phi_8, tau = 1):
  - Exact MNT6 identity: p = t^2 - 2*t + 2 = 4*x^2 + 1 with |x| = 395554295667128312395673 (79-bit)
  - Base field K_3 = Q[w] / (w^3 + w^2 - 2w - 1)   (p mod 7 == 5 -> irreducible mod p, Gal = C_3)
  - g-side:    K_g = K_3[Z] / (Z^2 - M),  M = +2*|x| = 791108591334256624791346 (non-square mod p!)
  - f-side:    K_f = K_3[Z] / (Z^4 + 1)             (PURE Phi_8! Smaller norms & simpler SM than Z^4-8Z^2+17)
  - Target:    F_{p^6} = F_{p^3}[Z] / (Z^2 - M)
  - Common automorphism group: C_6 = C_3 (sigma(w) = w^2 - 2) x C_2 (Z -> -Z).

Credits:
  - Mirrors conventions in solvers/mnt6_124/mnt6_algebra.py (clean-room MIT).
"""
import math
import random
import sys

# Exact MNT6-159 curve parameters (verified against ecdlp.live/api/curve/mnt6-159).
P = 0x6DA035D6C365B49575D31C38205468FCFD6A65C5
A = 0x4D435D10B8EAB42C337B0A012A9AD2D823D4C2E8
B = 0x4279BF796017095E72B303EED8B24B7685F83749
R = 0x248ABC9CEBCC918727469694BC7F6B835B34C6FD
R2 = R * R
H_COF = 3
GX = 0x28C5DFF9F2EAE5A3128E58EF8BCE65919C57CA03
GY = 0x4C9ECEEF2B7DDA7DEA5633BE072F7C39673CB8AC

# Exact Frobenius trace & MNT6 parameter: p + 1 - t = 3*R, p = 4*x^2 + 1.
TRACE_T = P + 1 - H_COF * R  # -791108591334256624791345
X_ABS = abs((TRACE_T - 1) // 2)  # 395554295667128312395673
M_PARAM = 2 * X_ABS  # 791108591334256624791346 (80-bit, non-square mod p, M^2 + 1 == 0 mod p!)
U_PARAM = M_PARAM

assert P == 4 * X_ABS * X_ABS + 1
assert (M_PARAM * M_PARAM + 1) % P == 0
assert pow(M_PARAM % P, (P - 1) // 2, P) == P - 1
assert P % 7 == 5  # guarantees w^3 + w^2 - 2w - 1 is irreducible mod p

E_FIN = (P**6 - 1) // R
assert (P**6 - 1) % R == 0

OMEGA6 = P % R
assert pow(OMEGA6, 3, R) == R - 1

W6_POW = (
    1,
    OMEGA6,
    (OMEGA6 * OMEGA6) % R,
    R - 1,
    (-OMEGA6) % R,
    (-(OMEGA6 * OMEGA6)) % R,
)

# Exact Phi_6 decomposition: omega_6^j == c0 + c1 * M_PARAM (mod R) with c0, c1 in {-1, 0, +1}.
# Enables zero-multiply 2-bucket SpMV (pure add/sub per nonzero + one 80b*158b mul per row).
assert R % 6 == 1
assert OMEGA6 == (-M_PARAM) % R
assert (M_PARAM * M_PARAM + M_PARAM + 1) % R == 0
W6_PHI6_DECOMP = (
    (1, 0),    # j = 0:  1
    (0, -1),   # j = 1: -M
    (-1, -1),  # j = 2: -1 - M
    (-1, 0),   # j = 3: -1
    (0, 1),    # j = 4:  M
    (1, 1),    # j = 5:  1 + M
)
for _j, (_c0, _c1) in enumerate(W6_PHI6_DECOMP):
    assert (_c0 + _c1 * M_PARAM) % R == W6_POW[_j]


# ---------------- F_p, F_{p^3} = F_p[w]/(w^3 + w^2 - 2w - 1), F_{p^6} = F_{p^3}[Z]/(Z^2 - M) ----------------
def fp3_add(a, b):
    return ((a[0] + b[0]) % P, (a[1] + b[1]) % P, (a[2] + b[2]) % P)


def fp3_sub(a, b):
    return ((a[0] - b[0]) % P, (a[1] - b[1]) % P, (a[2] - b[2]) % P)


def fp3_neg(a):
    return ((-a[0]) % P, (-a[1]) % P, (-a[2]) % P)


def fp3_scale(a, s):
    s %= P
    return ((a[0] * s) % P, (a[1] * s) % P, (a[2] * s) % P)


def fp3_mul(a, b):
    a0, a1, a2 = a
    b0, b1, b2 = b
    c0 = a0 * b0
    c1 = a0 * b1 + a1 * b0
    c2 = a0 * b2 + a1 * b1 + a2 * b0
    c3 = a1 * b2 + a2 * b1
    c4 = a2 * b2
    return ((c0 + c3 - c4) % P, (c1 + 2 * c3 - c4) % P, (c2 - c3 + 3 * c4) % P)


def fp3_sq(a):
    return fp3_mul(a, a)


def fp3_pow(a, e):
    res = (1, 0, 0)
    b = a
    while e:
        if e & 1:
            res = fp3_mul(res, b)
        b = fp3_mul(b, b)
        e >>= 1
    return res


def fp3_is_sq(a):
    return fp3_pow(a, (P**3 - 1) // 2) == (1, 0, 0)


def fp3_sqrt(a):
    if a == (0, 0, 0):
        return (0, 0, 0)
    if not fp3_is_sq(a):
        raise ValueError("fp3_sqrt called on non-square in F_{p^3}")
    q_m1 = P**3 - 1
    s = 0
    while (q_m1 & 1) == 0:
        q_m1 >>= 1
        s += 1
    z = (U_PARAM % P, 0, 0)  # non-square in F_{p^3}
    c = fp3_pow(z, q_m1)
    r = fp3_pow(a, (q_m1 + 1) // 2)
    t = fp3_pow(a, q_m1)
    m = s
    while t != (1, 0, 0):
        i = 1
        tt = fp3_sq(t)
        while tt != (1, 0, 0):
            tt = fp3_sq(tt)
            i += 1
        b = fp3_pow(c, 1 << (m - i - 1))
        r = fp3_mul(r, b)
        c = fp3_sq(b)
        t = fp3_mul(t, c)
        m = i
    return r


def fp6_mul(x, y):
    u_mod = U_PARAM % P
    return (
        fp3_add(fp3_mul(x[0], y[0]), fp3_scale(fp3_mul(x[1], y[1]), u_mod)),
        fp3_add(fp3_mul(x[0], y[1]), fp3_mul(x[1], y[0])),
    )


def fp6_pow(x, e):
    res = ((1, 0, 0), (0, 0, 0))
    b = x
    while e:
        if e & 1:
            res = fp6_mul(res, b)
        b = fp6_mul(b, b)
        e >>= 1
    return res


# ---------------- E(F_p) & Reduced Tate Pairing ----------------
def ec_add(P1, P2):
    if P1 is None:
        return P2
    if P2 is None:
        return P1
    x1, y1 = P1
    x2, y2 = P2
    if x1 == x2:
        if (y1 + y2) % P == 0 or y1 % P == 0:
            return None
        lam = (3 * x1 * x1 + A) * pow(2 * y1, -1, P) % P
    else:
        lam = (y2 - y1) * pow(x2 - x1, -1, P) % P
    x3 = (lam * lam - x1 - x2) % P
    y3 = (lam * (x1 - x3) - y1) % P
    return (x3, y3)


def ec_mul(k, Pt):
    res = None
    b = Pt
    while k:
        if k & 1:
            res = ec_add(res, b)
        b = ec_add(b, b)
        k >>= 1
    return res


def find_twist_point():
    u_inv = pow(U_PARAM % P, -1, P)
    for c1 in range(1, 100):
        xt = (1, c1, 0)
        rhs = fp3_add(fp3_add(fp3_mul(fp3_sq(xt), xt), fp3_scale(xt, A)), (B, 0, 0))
        rhs_u = fp3_scale(rhs, u_inv)
        if fp3_is_sq(rhs_u):
            return (xt, fp3_sqrt(rhs_u))
    raise RuntimeError("no twist point found")


def tate_pairing(P_pt, T_pair):
    if P_pt is None:
        return ((1, 0, 0), (0, 0, 0))
    xt, yt_X = T_pair
    f = ((1, 0, 0), (0, 0, 0))
    S = P_pt
    for bit in bin(R)[3:]:
        if S is None:
            f = fp6_mul(f, f)
            if bit == "1":
                S = P_pt
            continue
        xS, yS = S
        if yS % P == 0:
            f = fp6_mul(fp6_mul(f, f), (fp3_sub(xt, (xS, 0, 0)), (0, 0, 0)))
            S = P_pt if bit == "1" else None
            continue
        lam = (3 * xS * xS + A) * pow(2 * yS, -1, P) % P
        dx = fp3_sub(xt, (xS, 0, 0))
        c0 = fp3_sub(((-yS) % P, 0, 0), fp3_scale(dx, lam))
        f = fp6_mul(fp6_mul(f, f), (c0, yt_X))
        S = ec_add(S, S)
        if bit == "1" and S is not None:
            x1, y1 = S
            x2, y2 = P_pt
            if x1 == x2 and (y1 + y2) % P == 0:
                f = fp6_mul(f, (fp3_sub(xt, (x1, 0, 0)), (0, 0, 0)))
                S = None
            else:
                lam = (y2 - y1) * pow(x2 - x1, -1, P) % P
                dx = fp3_sub(xt, (x1, 0, 0))
                c0 = fp3_sub(((-y1) % P, 0, 0), fp3_scale(dx, lam))
                f = fp6_mul(f, (c0, yt_X))
                S = ec_add(S, P_pt)
    return fp6_pow(f, E_FIN)


# ---------------- Exact K_3, K_g (Z^2 - M), and PURE Phi_8 K_f (Z^4 + 1) ----------------
def k3_mul(a, b):
    a0, a1, a2 = a
    b0, b1, b2 = b
    c0 = a0 * b0
    c1 = a0 * b1 + a1 * b0
    c2 = a0 * b2 + a1 * b1 + a2 * b0
    c3 = a1 * b2 + a2 * b1
    c4 = a2 * b2
    return (c0 + c3 - c4, c1 + 2 * c3 - c4, c2 - c3 + 3 * c4)


def k3_norm(a):
    a0, a1, a2 = a
    r0 = (a0, a1, a2)
    r1 = (a2, a0 + 2 * a2, a1 - a2)
    r2 = (a1 - a2, 2 * a1 - a2, a0 - a1 + 3 * a2)
    return abs(
        r0[0] * (r1[1] * r2[2] - r1[2] * r2[1])
        - r0[1] * (r1[0] * r2[2] - r1[2] * r2[0])
        + r0[2] * (r1[0] * r2[1] - r1[1] * r2[0])
    )


def eval_norms(a, b):
    """Exact (N_g(a + bZ), N_f(a + bZ)) for Z^2 - M and PURE Phi_8 Z^4 + 1!"""
    a2 = k3_mul(a, a)
    b2 = k3_mul(b, b)
    g = (a2[0] - M_PARAM * b2[0], a2[1] - M_PARAM * b2[1], a2[2] - M_PARAM * b2[2])
    a4 = k3_mul(a2, a2)
    b4 = k3_mul(b2, b2)
    # Pure Phi_8: N_{K_f/K_3}(a + bZ) = a^4 + b^4 (NO -8*a^2*b^2 + 16*b^4 terms!)
    f = (a4[0] + b4[0], a4[1] + b4[1], a4[2] + b4[2])
    return k3_norm(g), k3_norm(f)


def sigma_k3(a):
    a0, a1, a2 = a
    return (a0 - 2 * a1 + 3 * a2, -a2, a1 - a2)


def detect_frobenius_c6():
    w = (0, 1, 0)
    wp = fp3_pow(w, P)
    sig_w = (P - 2, 0, 1)
    sig2_w = (1, P - 1, P - 1)
    if wp == sig_w:
        frob_c3 = 1
    elif wp == sig2_w:
        frob_c3 = 2
    else:
        raise RuntimeError(f"unexpected w^p = {wp}")
    Xp = fp6_pow(((0, 0, 0), (1, 0, 0)), P)
    assert Xp == ((0, 0, 0), (P - 1, 0, 0)), "expected X^p == -X"
    return frob_c3


def canon_orbit_c6(side, ell, wl, rl):
    pts = []
    cw, cr = wl % ell, rl % ell
    for _ in range(6):
        pts.append((cw, cr))
        cw = (cw * cw - 2) % ell
        cr = (-cr) % ell
    rep = min(pts)
    return (side, ell, rep[0], rep[1]), pts.index(rep)


def _k3_mul_mod(a, b, mod):
    a0, a1, a2 = a
    b0, b1, b2 = b
    c0 = a0 * b0
    c1 = a0 * b1 + a1 * b0
    c2 = a0 * b2 + a1 * b1 + a2 * b0
    c3 = a1 * b2 + a2 * b1
    c4 = a2 * b2
    return ((c0 + c3 - c4) % mod, (c1 + 2 * c3 - c4) % mod, (c2 - c3 + 3 * c4) % mod)


def _kg_mul_mod(x, y, mod):
    u_m = U_PARAM % mod
    p00 = _k3_mul_mod(x[0], y[0], mod)
    p11 = _k3_mul_mod(x[1], y[1], mod)
    p01 = _k3_mul_mod(x[0], y[1], mod)
    p10 = _k3_mul_mod(x[1], y[0], mod)
    return (
        ((p00[0] + u_m * p11[0]) % mod, (p00[1] + u_m * p11[1]) % mod, (p00[2] + u_m * p11[2]) % mod),
        ((p01[0] + p10[0]) % mod, (p01[1] + p10[1]) % mod, (p01[2] + p10[2]) % mod),
    )


def _kf_mul_mod_phi8(x, y, mod):
    """Multiplication in K_3[Z]/(Z^4 + 1): Z^4 = -1, Z^5 = -Z, Z^6 = -Z^2 (unrolled, deferred mod)."""
    x0, x1, x2, x3 = x
    y0, y1, y2, y3 = y
    t00 = t01 = t02 = 0
    t10 = t11 = t12 = 0
    t20 = t21 = t22 = 0
    t30 = t31 = t32 = 0
    t40 = t41 = t42 = 0
    t50 = t51 = t52 = 0
    t60 = t61 = t62 = 0
    for i, xi in enumerate((x0, x1, x2, x3)):
        if xi == (0, 0, 0):
            continue
        a0, a1, a2 = xi
        for j, yj in enumerate((y0, y1, y2, y3)):
            if yj == (0, 0, 0):
                continue
            b0, b1, b2 = yj
            c0 = a0 * b0
            c1 = a0 * b1 + a1 * b0
            c2 = a0 * b2 + a1 * b1 + a2 * b0
            c3 = a1 * b2 + a2 * b1
            c4 = a2 * b2
            p0 = c0 + c3 - c4
            p1 = c1 + 2 * c3 - c4
            p2 = c2 - c3 + 3 * c4
            k = i + j
            if k == 0:
                t00 += p0; t01 += p1; t02 += p2
            elif k == 1:
                t10 += p0; t11 += p1; t12 += p2
            elif k == 2:
                t20 += p0; t21 += p1; t22 += p2
            elif k == 3:
                t30 += p0; t31 += p1; t32 += p2
            elif k == 4:
                t40 += p0; t41 += p1; t42 += p2
            elif k == 5:
                t50 += p0; t51 += p1; t52 += p2
            else:
                t60 += p0; t61 += p1; t62 += p2
    return (
        ((t00 - t40) % mod, (t01 - t41) % mod, (t02 - t42) % mod),
        ((t10 - t50) % mod, (t11 - t51) % mod, (t12 - t52) % mod),
        ((t20 - t60) % mod, (t21 - t61) % mod, (t22 - t62) % mod),
        (t30 % mod, t31 % mod, t32 % mod),
    )


def _k3_sqr_raw(a):
    a0, a1, a2 = a
    a01 = a0 * a1
    a02 = a0 * a2
    a12 = a1 * a2
    c0 = a0 * a0
    c1 = a01 + a01
    c2 = a02 + a02 + a1 * a1
    c3 = a12 + a12
    c4 = a2 * a2
    return (c0 + c3 - c4, c1 + 2 * c3 - c4, c2 - c3 + 3 * c4)


def _k3_mul_raw(a, b):
    a0, a1, a2 = a
    b0, b1, b2 = b
    c0 = a0 * b0
    c1 = a0 * b1 + a1 * b0
    c2 = a0 * b2 + a1 * b1 + a2 * b0
    c3 = a1 * b2 + a2 * b1
    c4 = a2 * b2
    return (c0 + c3 - c4, c1 + 2 * c3 - c4, c2 - c3 + 3 * c4)


def _kf_sqr_mod_phi8(x, mod):
    """Specialized squaring in K_3[Z]/(Z^4 + 1): 10 K_3 products (4 sqr + 6 cross) vs 16."""
    x0, x1, x2, x3 = x
    s0 = _k3_sqr_raw(x0)
    s1 = _k3_sqr_raw(x1)
    s2 = _k3_sqr_raw(x2)
    s3 = _k3_sqr_raw(x3)
    p01 = _k3_mul_raw(x0, x1)
    p02 = _k3_mul_raw(x0, x2)
    p03 = _k3_mul_raw(x0, x3)
    p12 = _k3_mul_raw(x1, x2)
    p13 = _k3_mul_raw(x1, x3)
    p23 = _k3_mul_raw(x2, x3)
    return (
        ((s0[0] - s2[0] - 2 * p13[0]) % mod, (s0[1] - s2[1] - 2 * p13[1]) % mod, (s0[2] - s2[2] - 2 * p13[2]) % mod),
        ((2 * p01[0] - 2 * p23[0]) % mod, (2 * p01[1] - 2 * p23[1]) % mod, (2 * p01[2] - 2 * p23[2]) % mod),
        ((2 * p02[0] + s1[0] - s3[0]) % mod, (2 * p02[1] + s1[1] - s3[1]) % mod, (2 * p02[2] + s1[2] - s3[2]) % mod),
        ((2 * p03[0] + 2 * p12[0]) % mod, (2 * p03[1] + 2 * p12[1]) % mod, (2 * p03[2] + 2 * p12[2]) % mod),
    )


def _pow_mod(x, e, mod, mul_fn, one, sqr_fn=None):
    res = one
    b = x
    if sqr_fn is None:
        while e:
            if e & 1:
                res = mul_fn(res, b, mod)
            e >>= 1
            if e:
                b = mul_fn(b, b, mod)
    else:
        while e:
            if e & 1:
                res = mul_fn(res, b, mod)
            e >>= 1
            if e:
                b = sqr_fn(b, mod)
    return res


def sm_g(a, b):
    """Exact Schirokauer map on K_g = K_3[Z]/(Z^2 - M) mod R.

    Because R % 7 == 1 and Legendre(M, R) == 1, O_{K_g}/R ~= F_R^6, so exponent R - 1
    (3x faster than R^3 - 1) produces the exact same map.
    """
    x = (tuple(v % R2 for v in a), tuple(v % R2 for v in b))
    pw = _pow_mod(x, R - 1, R2, _kg_mul_mod, ((1, 0, 0), (0, 0, 0)), sqr_fn=_kg_sqr_mod)
    if (pw[0][0] % R) != 1 or any((pw[0][c] % R) != 0 for c in (1, 2)) or any((pw[1][c] % R) != 0 for c in range(3)):
        raise ValueError("sm_g input is not a unit mod R")
    return (
        ((pw[0][0] - 1) // R) % R, (pw[0][1] // R) % R, (pw[0][2] // R) % R,
        (pw[1][0] // R) % R, (pw[1][1] // R) % R, (pw[1][2] // R) % R,
    )


def sm_f(a, b):
    """Exact Schirokauer map on pure Phi_8 K_f = K_3[Z]/(Z^4 + 1) mod R.

    Because R % 7 == 1 and R % 8 == 5, O_{K_f}/R ~= F_{R^2}^6, so exponent R^2 - 1
    (6x faster than R^12 - 1) produces the exact same map.
    """
    x = (tuple(v % R2 for v in a), tuple(v % R2 for v in b), (0, 0, 0), (0, 0, 0))
    pw = _pow_mod(x, R * R - 1, R2, _kf_mul_mod_phi8, ((1, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)), sqr_fn=_kf_sqr_mod_phi8)
    for i in range(4):
        for c in range(3):
            expected = 1 if (i == 0 and c == 0) else 0
            if (pw[i][c] % R) != expected:
                raise ValueError("sm_f input is not a unit mod R")
    out = []
    for i in range(4):
        for c in range(3):
            v = pw[i][c] - (1 if (i == 0 and c == 0) else 0)
            out.append((v // R) % R)
    return tuple(out)


def pi6_proj(v):
    """Exact C_3 eigenspace projection Pi_6: F_R^3 -> F_R in power basis {1, w, w^2}.

    Satisfies Pi_6(sigma(v)) == M * Pi_6(v) == omega_6^4 * Pi_6(v) (mod R) with
    NO trace-0 requirement because sigma(1) = 1 contributes 0 to w and w^2.
    """
    return (v[1] + M_PARAM * v[2]) % R


def _kg_sqr_mod(x, mod):
    u_m = U_PARAM % mod
    x0, x1 = x
    p00 = _k3_sqr_raw(x0)
    p11 = _k3_sqr_raw(x1)
    p01 = _k3_mul_raw(x0, x1)
    return (
        ((p00[0] + u_m * p11[0]) % mod, (p00[1] + u_m * p11[1]) % mod, (p00[2] + u_m * p11[2]) % mod),
        ((p01[0] + p01[0]) % mod, (p01[1] + p01[1]) % mod, (p01[2] + p01[2]) % mod),
    )


def _sm_g_from_full(x_pair):
    pw = _pow_mod(x_pair, R - 1, R2, _kg_mul_mod, ((1, 0, 0), (0, 0, 0)), sqr_fn=_kg_sqr_mod)
    if (pw[0][0] % R) != 1 or any((pw[0][c] % R) != 0 for c in (1, 2)) or any((pw[1][c] % R) != 0 for c in range(3)):
        raise ValueError("sm_g input is not a unit mod R")
    return (
        ((pw[0][0] - 1) // R) % R, (pw[0][1] // R) % R, (pw[0][2] // R) % R,
        (pw[1][0] // R) % R, (pw[1][1] // R) % R, (pw[1][2] // R) % R,
    )


def _sm_f_from_full(x_quad):
    pw = _pow_mod(x_quad, R * R - 1, R2, _kf_mul_mod_phi8, ((1, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)), sqr_fn=_kf_sqr_mod_phi8)
    for i in range(4):
        for c in range(3):
            expected = 1 if (i == 0 and c == 0) else 0
            if (pw[i][c] % R) != expected:
                raise ValueError("sm_f input is not a unit mod R")
    return tuple(
        ((pw[i][c] - (1 if (i == 0 and c == 0) else 0)) // R) % R
        for i in range(4) for c in range(3)
    )


def phi_c6_k3(v):
    """C_3 generator sigma(w) = w^2 - 2 on a K_3 tuple (mod any ring)."""
    return sigma_k3(v)


def sm_g_proj6(a, b):
    """Exact omega_6^1-eigenspace SM column for K_g = K_3[Z]/(Z^2 - M) (1 dense col).

    By C_6-equivariance, Pi_6(sm_g(phi^j(a + bZ))_{Z^1}) == omega_6^j * Pi_6(sm_g(a + bZ)_{Z^1}),
    so sum_{j=0}^5 omega_6^{-j} * Pi_6(...) reduces identically to 6 * Pi_6(sm_g(a + bZ)_{Z^1}) mod R.
    """
    sg = sm_g(a, b)
    return (6 * pi6_proj(sg[3:6])) % R


def sm_f_proj6(a, b):
    """Exact omega_6^1-eigenspace SM columns for pure Phi_8 K_f = K_3[Z]/(Z^4 + 1) (2 dense cols).

    Returns (col_Z1, col_Z3) using the exact C_6-equivariance identity 6 * Pi_6(sm_f_{Z^1, Z^3}) mod R.
    """
    sf = sm_f(a, b)
    return ((6 * pi6_proj(sf[3:6])) % R, (6 * pi6_proj(sf[9:12])) % R)


def classify_ideal_phi8(ell):
    """Classify rational prime ell in K_3 = Q[w]/(w^3+w^2-2w-1) and K_f = K_3[Z]/(Z^4+1).

    Returns dict with:
      - k3_type: 'ramified' (ell==7), 'split' (ell%7 in {1,6}), or 'inert'
      - phi8_type: 'ramified' (ell==2), 'split4' (ell%8==1), 'quad2_fixed' (ell%8==5),
                   or 'quad2_swapped' (ell%8 in {3,7})
      - is_free: True iff every prime ideal above ell has trivial omega_6^1-eigenspace log
                 (i.e. fixed by a nontrivial element of C_6 with eigenvalue != 1 mod R).
    """
    if ell < 2:
        raise ValueError("ell must be prime >= 2")
    if ell == 7:
        k3_type = "ramified"
    elif (ell % 7) in (1, 6):
        k3_type = "split"
    else:
        k3_type = "inert"

    if ell == 2:
        phi8_type = "ramified"
    elif (ell % 8) == 1:
        phi8_type = "split4"
    elif (ell % 8) == 5:
        phi8_type = "quad2_fixed"
    else:
        phi8_type = "quad2_swapped"

    # Free whenever sigma fixes the K_3 prime (k3_type != 'split', since omega_6^4 = M != 1)
    # OR Z -> -Z fixes each Z^4+1 factor (ramified ell=2 or ell%8==5, since omega_6^3 = -1 != 1).
    is_free = (k3_type != "split") or (phi8_type in ("ramified", "quad2_fixed"))
    return {"ell": ell, "k3_type": k3_type, "phi8_type": phi8_type, "is_free": is_free}


def is_free_linear_phi8(side, ell):
    """Return True iff every prime above ell contributes 0 to omega_6^1-eigenspace on Z-linear (a + bZ).

    On K_f = K_3[Z]/(Z^4 + 1), for ell % 8 in (3, 7) the two irreducible degree-2 factors
    q_1(Z), q_2(Z) of Z^4 + 1 mod ell are swapped by Z -> -Z (eigenvalue omega_6^3 = -1).
    Because a + bZ has Z-degree <= 1, q_i(Z) | (a_w + b_w Z) mod ell iff a_w == b_w == 0 mod ell,
    so by induction v_{P_1}(a + bZ) == v_{P_2}(a + bZ) and their logs cancel mod R.
    """
    if side not in (0, 1):
        raise ValueError("side must be 0 or 1")
    if ell < 2:
        raise ValueError("ell must be prime >= 2")
    if side == 1:
        meta = classify_ideal_phi8(ell)
        return meta["is_free"] or (meta["phi8_type"] == "quad2_swapped")
    return ideal_map_phi8(0, ell, 0, 0)[3]


def ideal_map_phi8(side, ell, wl, rl):
    """Map an ideal (side, ell, w=wl, Z=rl) to its canonical C_6 orbit + Phi_6 weight.

    Returns (canon_key, orbit_j, phi6_c0c1, is_free, meta).
    For side==1 (Z^4+1), meta comes from classify_ideal_phi8(ell); for side==0 (Z^2-M),
    ideals with ell%7 not in {1,6}, ell==2, M%ell==0, or (M|ell)==-1 (inert degree-2) are fixed (free).
    """
    if side not in (0, 1):
        raise ValueError("side must be 0 or 1")
    if ell < 2:
        raise ValueError("ell must be prime >= 2")
    canon_key, orbit_j = canon_orbit_c6(side, ell, wl, rl)
    if side == 1:
        meta = classify_ideal_phi8(ell)
        is_free = meta["is_free"]
    else:
        k3_split = (ell % 7) in (1, 6)
        z_inert = (ell > 2) and ((M_PARAM % ell) != 0) and (pow(M_PARAM % ell, (ell - 1) // 2, ell) == ell - 1)
        z_fixed = (ell == 2) or ((M_PARAM % ell) == 0) or z_inert
        is_free = (not k3_split) or z_fixed
        meta = {"ell": ell, "k3_type": "split" if k3_split else ("ramified" if ell == 7 else "inert"),
                "z_fixed": z_fixed, "z_inert": z_inert, "is_free": is_free}
    return canon_key, orbit_j, W6_PHI6_DECOMP[orbit_j], is_free, meta


# Optional Mp2d14 polynomial pair (d=14, c=-2) — cuts Nf substantially for H=32 SexTNFS:
#   g_d14(Z) = Z^2 - K_D14,  K_D14 = (M + 2) / 14  (76-bit, inert mod p AND mod R!)
#   f_d14(Z) = (14 Z^2 - 2)^2 + 1 = 196 Z^4 - 56 Z^2 + 5  (even quartic, disc = 2^14 * 5 * 7^6)
#   Res_Z(g_d14, f_d14) = P^2, same base field K_3 and same C_6 = C_3 x C_2 automorphism group.
D14_D = 14
D14_C = -2
assert (M_PARAM - D14_C) % D14_D == 0
K_D14 = (M_PARAM - D14_C) // D14_D  # 56507756523875473199382 (76-bit)
D14_F_A = D14_D * D14_D             # 196
D14_F_B = 2 * D14_D * D14_C         # -56
D14_F_E = D14_C * D14_C + 1         # 5
D14_DISC = 16 * D14_F_A * D14_F_E * (D14_F_B * D14_F_B - 4 * D14_F_A * D14_F_E) ** 2
assert D14_D * K_D14 + D14_C == M_PARAM
assert D14_F_A * K_D14 * K_D14 + D14_F_B * K_D14 + D14_F_E == P
assert pow(K_D14 % P, (P - 1) // 2, P) == P - 1  # non-square mod p -> F_{p^6} = F_{p^3}[Z]/(Z^2 - K_D14)
assert pow(K_D14 % R, (R - 1) // 2, R) == R - 1  # non-square mod R -> O_{K_g}/R ~= F_{R^2}^3 (exp R^2-1!)
assert D14_DISC == (2**14) * 5 * (7**6)
assert math.gcd(D14_F_A, R) == 1
INV_D14_F_A_R2 = pow(D14_F_A, -1, R2)


def eval_norms_d14(a, b):
    """Exact (N_g(a + bZ), 196^3 * N_f(a + bZ)) for Mp2d14 (Z^2 - K_D14, 196 Z^4 - 56 Z^2 + 5).

    The leading coefficient factor 196^3 = 2^6 * 7^6 only introduces primes {2, 7}, both of
    which are provably free in K_3 = Q[w]/(w^3 + w^2 - 2w - 1).
    """
    a2 = k3_mul(a, a)
    b2 = k3_mul(b, b)
    g = (a2[0] - K_D14 * b2[0], a2[1] - K_D14 * b2[1], a2[2] - K_D14 * b2[2])
    a4 = k3_mul(a2, a2)
    b4 = k3_mul(b2, b2)
    a2b2 = k3_mul(a2, b2)
    f = (
        D14_F_A * a4[0] + D14_F_B * a2b2[0] + D14_F_E * b4[0],
        D14_F_A * a4[1] + D14_F_B * a2b2[1] + D14_F_E * b4[1],
        D14_F_A * a4[2] + D14_F_B * a2b2[2] + D14_F_E * b4[2],
    )
    return k3_norm(g), k3_norm(f)


def _kg_mul_mod_d14(x, y, mod):
    k_m = K_D14 % mod
    p00 = _k3_mul_mod(x[0], y[0], mod)
    p11 = _k3_mul_mod(x[1], y[1], mod)
    p01 = _k3_mul_mod(x[0], y[1], mod)
    p10 = _k3_mul_mod(x[1], y[0], mod)
    return (
        ((p00[0] + k_m * p11[0]) % mod, (p00[1] + k_m * p11[1]) % mod, (p00[2] + k_m * p11[2]) % mod),
        ((p01[0] + p10[0]) % mod, (p01[1] + p10[1]) % mod, (p01[2] + p10[2]) % mod),
    )


def _kg_sqr_mod_d14(x, mod):
    k_m = K_D14 % mod
    x0, x1 = x
    p00 = _k3_sqr_raw(x0)
    p11 = _k3_sqr_raw(x1)
    p01 = _k3_mul_raw(x0, x1)
    return (
        ((p00[0] + k_m * p11[0]) % mod, (p00[1] + k_m * p11[1]) % mod, (p00[2] + k_m * p11[2]) % mod),
        ((p01[0] + p01[0]) % mod, (p01[1] + p01[1]) % mod, (p01[2] + p01[2]) % mod),
    )


def _kf_mul_mod_d14(x, y, mod):
    """Multiplication in K_3[Z]/(196 Z^4 - 56 Z^2 + 5) mod `mod` (requires gcd(196, mod) == 1)."""
    inv_a = INV_D14_F_A_R2 if mod == R2 else pow(D14_F_A, -1, mod)
    c2 = ((-D14_F_B) * inv_a) % mod  # Z^4 = c2 * Z^2 + c0 (mod `mod`)
    c0 = ((-D14_F_E) * inv_a) % mod
    t = [[0, 0, 0] for _ in range(7)]
    for i, xi in enumerate(x):
        if xi == (0, 0, 0):
            continue
        for j, yj in enumerate(y):
            if yj == (0, 0, 0):
                continue
            prod = _k3_mul_raw(xi, yj)
            tk = t[i + j]
            tk[0] += prod[0]
            tk[1] += prod[1]
            tk[2] += prod[2]
    # Reduce from degree 6 down to 4 so Z^6 cascades cleanly into Z^4 and Z^2.
    for k in (6, 5, 4):
        tk = t[k]
        tkm2 = t[k - 2]
        tkm4 = t[k - 4]
        for c in range(3):
            v = tk[c]
            if v:
                tkm2[c] += c2 * v
                tkm4[c] += c0 * v
                tk[c] = 0
    return (
        (t[0][0] % mod, t[0][1] % mod, t[0][2] % mod),
        (t[1][0] % mod, t[1][1] % mod, t[1][2] % mod),
        (t[2][0] % mod, t[2][1] % mod, t[2][2] % mod),
        (t[3][0] % mod, t[3][1] % mod, t[3][2] % mod),
    )


def _kf_sqr_mod_d14(x, mod):
    """Specialized squaring in K_3[Z]/(196 Z^4 - 56 Z^2 + 5): 10 K_3 products vs 16."""
    inv_a = INV_D14_F_A_R2 if mod == R2 else pow(D14_F_A, -1, mod)
    c2 = ((-D14_F_B) * inv_a) % mod
    c0 = ((-D14_F_E) * inv_a) % mod
    x0, x1, x2, x3 = x
    s0 = _k3_sqr_raw(x0)
    s1 = _k3_sqr_raw(x1)
    s2 = _k3_sqr_raw(x2)
    s3 = _k3_sqr_raw(x3)
    p01 = _k3_mul_raw(x0, x1)
    p02 = _k3_mul_raw(x0, x2)
    p03 = _k3_mul_raw(x0, x3)
    p12 = _k3_mul_raw(x1, x2)
    p13 = _k3_mul_raw(x1, x3)
    p23 = _k3_mul_raw(x2, x3)
    # t4 = s2 + 2*p13, t5 = 2*p23, t6 = s3; cascade t6 -> (t4, t2), t5 -> (t3, t1), t4 -> (t2, t0)
    t4_0 = s2[0] + 2 * p13[0] + c2 * s3[0]
    t4_1 = s2[1] + 2 * p13[1] + c2 * s3[1]
    t4_2 = s2[2] + 2 * p13[2] + c2 * s3[2]
    r0 = ((s0[0] + c0 * t4_0) % mod, (s0[1] + c0 * t4_1) % mod, (s0[2] + c0 * t4_2) % mod)
    r1 = ((2 * p01[0] + 2 * c0 * p23[0]) % mod, (2 * p01[1] + 2 * c0 * p23[1]) % mod, (2 * p01[2] + 2 * c0 * p23[2]) % mod)
    r2 = ((2 * p02[0] + s1[0] + c0 * s3[0] + c2 * t4_0) % mod,
          (2 * p02[1] + s1[1] + c0 * s3[1] + c2 * t4_1) % mod,
          (2 * p02[2] + s1[2] + c0 * s3[2] + c2 * t4_2) % mod)
    r3 = ((2 * p03[0] + 2 * p12[0] + 2 * c2 * p23[0]) % mod,
          (2 * p03[1] + 2 * p12[1] + 2 * c2 * p23[1]) % mod,
          (2 * p03[2] + 2 * p12[2] + 2 * c2 * p23[2]) % mod)
    return (r0, r1, r2, r3)


def _sm_g_from_full_d14(x_pair):
    """Exact SM on Mp2d14 K_g = K_3[Z]/(Z^2 - K_D14) mod R.

    Because R % 7 == 1 and Legendre(K_D14, R) == -1 (unlike BASE!), O_{K_g}/R ~= F_{R^2}^3,
    so exponent R^2 - 1 (NOT R - 1) is required.
    """
    pw = _pow_mod(x_pair, R * R - 1, R2, _kg_mul_mod_d14, ((1, 0, 0), (0, 0, 0)), sqr_fn=_kg_sqr_mod_d14)
    if (pw[0][0] % R) != 1 or any((pw[0][c] % R) != 0 for c in (1, 2)) or any((pw[1][c] % R) != 0 for c in range(3)):
        raise ValueError("sm_g_d14 input is not a unit mod R")
    return (
        ((pw[0][0] - 1) // R) % R, (pw[0][1] // R) % R, (pw[0][2] // R) % R,
        (pw[1][0] // R) % R, (pw[1][1] // R) % R, (pw[1][2] // R) % R,
    )


def sm_g_d14(a, b):
    return _sm_g_from_full_d14((tuple(v % R2 for v in a), tuple(v % R2 for v in b)))


def _sm_f_from_full_d14(x_quad):
    """Exact SM on Mp2d14 K_f = K_3[Z]/(196 Z^4 - 56 Z^2 + 5) mod R.

    Because R % 7 == 1, R % 4 == 1, and both roots y1, y2 = (2 +- sqrt(-1))/14 are non-squares
    mod R, O_{K_f}/R ~= F_{R^2}^6, so exponent R^2 - 1 produces the exact map.
    """
    pw = _pow_mod(x_quad, R * R - 1, R2, _kf_mul_mod_d14, ((1, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)), sqr_fn=_kf_sqr_mod_d14)
    for i in range(4):
        for c in range(3):
            expected = 1 if (i == 0 and c == 0) else 0
            if (pw[i][c] % R) != expected:
                raise ValueError("sm_f_d14 input is not a unit mod R")
    return tuple(
        ((pw[i][c] - (1 if (i == 0 and c == 0) else 0)) // R) % R
        for i in range(4) for c in range(3)
    )


def sm_f_d14(a, b):
    return _sm_f_from_full_d14((tuple(v % R2 for v in a), tuple(v % R2 for v in b), (0, 0, 0), (0, 0, 0)))


def sm_g_proj6_d14(a, b):
    """Exact omega_6^1-eigenspace SM column for Mp2d14 K_g = K_3[Z]/(Z^2 - K_D14)."""
    sg = sm_g_d14(a, b)
    return (6 * pi6_proj(sg[3:6])) % R


def sm_f_proj6_d14(a, b):
    """Exact omega_6^1-eigenspace SM columns (Z^1, Z^3) for Mp2d14 K_f = K_3[Z]/(196 Z^4 - 56 Z^2 + 5)."""
    sf = sm_f_d14(a, b)
    return ((6 * pi6_proj(sf[3:6])) % R, (6 * pi6_proj(sf[9:12])) % R)


def _is_prime_int(n):
    # Deterministic 12-base Miller-Rabin for n < 2^64 (Sorenson & Webster 2015).
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    if n < (1 << 64):
        d = n - 1
        s = 0
        while (d & 1) == 0:
            d >>= 1
            s += 1
        for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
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
    d = 41
    while d * d <= n:
        if (n % d) == 0 or (n % (d + 2)) == 0:
            return False
        d += 6
    return True


def _sqrt_mod_prime(a, p):
    """Tonelli-Shanks square root mod odd prime p (returns None if non-residue)."""
    if p < 3 or (p & 1) == 0:
        raise ValueError(f"_sqrt_mod_prime requires odd prime p >= 3, got {p}")
    a %= p
    if a == 0:
        return 0
    if pow(a, (p - 1) // 2, p) != 1:
        return None
    if (p & 3) == 3:
        return pow(a, (p + 1) // 4, p)
    q, s = p - 1, 0
    while (q & 1) == 0:
        q >>= 1
        s += 1
    z = 2
    while z < p and pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    if z >= p:
        raise ValueError(f"_sqrt_mod_prime failed to find non-residue (is {p} prime?)")
    c = pow(z, q, p)
    r = pow(a, (q + 1) // 2, p)
    t = pow(a, q, p)
    m = s
    while t != 1:
        i = 1
        tt = (t * t) % p
        while tt != 1:
            tt = (tt * tt) % p
            i += 1
            if i >= m:
                raise ValueError(f"_sqrt_mod_prime failed (is {p} prime?)")
        b = pow(c, 1 << (m - i - 1), p)
        r = (r * b) % p
        c = (b * b) % p
        t = (t * c) % p
        m = i
    return r


def classify_ideal_d14(ell):
    """Classify rational prime ell in K_3 and Mp2d14 K_f = K_3[Z]/(196 Z^4 - 56 Z^2 + 5).

    Since disc(f_d14) = 2^14 * 5 * 7^6, no K_3-split prime (ell % 7 in {1, 6}) ramifies in K_f.
    """
    if not _is_prime_int(ell):
        raise ValueError(f"ell must be prime >= 2, got {ell}")
    if ell == 7:
        k3_type = "ramified"
    elif (ell % 7) in (1, 6):
        k3_type = "split"
    else:
        k3_type = "inert"

    if ell in (2, 5, 7):
        d14_type = "ramified"
        has_linear = (ell == 5)
    elif (ell % 4) == 3:
        # sqrt(-1) not in F_ell -> f_d14 has 0 linear roots (either irreducible deg-4
        # or two conjugate deg-2 factors swapped by Z -> -Z).
        d14_type = "no_linear_roots"
        has_linear = False
    else:
        im = _sqrt_mod_prime(-1, ell)
        inv14 = pow(D14_D, -1, ell)
        y1 = ((2 + im) * inv14) % ell
        y2 = ((2 - im) * inv14) % ell
        qr1 = pow(y1, (ell - 1) // 2, ell) == 1
        qr2 = pow(y2, (ell - 1) // 2, ell) == 1
        if qr1 and qr2:
            d14_type = "split4"
            has_linear = True
        elif qr1 or qr2:
            d14_type = "split2_quad2_fixed"
            has_linear = True
        else:
            d14_type = "quad2_fixed"
            has_linear = False

    # Note: for split2_quad2_fixed, the degree-2 even factor is fixed by Z -> -Z (free),
    # while the 2 linear roots are non-free when K_3 splits.
    is_free = (k3_type != "split") or (d14_type in ("ramified", "quad2_fixed"))
    return {"ell": ell, "k3_type": k3_type, "d14_type": d14_type, "has_linear": has_linear, "is_free": is_free}


def is_free_linear_d14(side, ell):
    """Return True iff every prime above ell contributes 0 to omega_6^1-eigenspace on Z-linear (a + bZ) for Mp2d14."""
    if side not in (0, 1):
        raise ValueError("side must be 0 or 1")
    if not _is_prime_int(ell):
        raise ValueError(f"ell must be prime >= 2, got {ell}")
    if side == 1:
        meta = classify_ideal_d14(ell)
        return meta["is_free"] or (not meta["has_linear"])
    return ideal_map_d14(0, ell, 0, 0)[3]


def ideal_map_d14(side, ell, wl, rl):
    """Map an Mp2d14 ideal (side, ell, w=wl, Z=rl) to its canonical C_6 orbit + Phi_6 weight."""
    if side not in (0, 1):
        raise ValueError("side must be 0 or 1")
    if not _is_prime_int(ell):
        raise ValueError(f"ell must be prime >= 2, got {ell}")
    canon_key, orbit_j = canon_orbit_c6(side, ell, wl, rl)
    if side == 1:
        meta = classify_ideal_d14(ell)
        is_free = meta["is_free"]
    else:
        k3_split = (ell % 7) in (1, 6)
        z_inert = (ell > 2) and ((K_D14 % ell) != 0) and (pow(K_D14 % ell, (ell - 1) // 2, ell) == ell - 1)
        z_fixed = (ell == 2) or ((K_D14 % ell) == 0) or z_inert
        is_free = (not k3_split) or z_fixed
        meta = {"ell": ell, "k3_type": "split" if k3_split else ("ramified" if ell == 7 else "inert"),
                "z_fixed": z_fixed, "z_inert": z_inert, "is_free": is_free}
    return canon_key, orbit_j, W6_PHI6_DECOMP[orbit_j], is_free, meta


def selftest_d14():
    """Verify Mp2d14 (Z^2 - K_D14, 196 Z^4 - 56 Z^2 + 5) algebra, C_6 orbits, SMs, and ideal maps."""
    a, b = (3, -2, 1), (1, 4, -2)
    assert eval_norms_d14(a, b) == eval_norms_d14(sigma_k3(a), sigma_k3(b))
    assert eval_norms_d14(a, b) == eval_norms_d14(a, (-b[0], -b[1], -b[2]))

    # Check K_f ring identity: 196 Z^4 - 56 Z^2 + 5 == 0 mod R^2
    one = ((1, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0))
    z = ((0, 0, 0), (1, 0, 0), (0, 0, 0), (0, 0, 0))
    z2 = _kf_mul_mod_d14(z, z, R2)
    z4 = _kf_mul_mod_d14(z2, z2, R2)
    for c in range(3):
        lhs = (D14_F_A * z4[0][c] + D14_F_B * z2[0][c] + (D14_F_E if c == 0 else 0)) % R2
        assert lhs == 0, "f_d14(Z) != 0 in K_f"
        assert (D14_F_A * z4[1][c] + D14_F_B * z2[1][c]) % R2 == 0
        assert (D14_F_A * z4[2][c] + D14_F_B * z2[2][c]) % R2 == 0
        assert (D14_F_A * z4[3][c] + D14_F_B * z2[3][c]) % R2 == 0
    assert _kf_mul_mod_d14(z, one, R2) == z

    # Homomorphism, non-unit, non-degeneracy, & omega_6^1-eigenspace SM checks (exp R^2 - 1 on BOTH sides!)
    x1 = ((2, 1, -1), (3, -2, 1))
    x2 = ((1, -3, 2), (2, 1, 4))
    prod_g = _kg_mul_mod_d14(x1, x2, R2)
    sg1, sg2, sgp = sm_g_d14(*x1), sm_g_d14(*x2), sm_g_d14(*prod_g)
    assert any(v != 0 for v in sg1), "sm_g_d14 degenerate"
    assert sgp == tuple((sg1[i] + sg2[i]) % R for i in range(6)), "sm_g_d14 not homomorphic"
    try:
        sm_g_d14((0, 0, 0), (0, 0, 0))
        raise AssertionError("sm_g_d14 accepted non-unit 0")
    except ValueError:
        pass

    y1 = (x1[0], x1[1], (0, 0, 0), (0, 0, 0))
    y2 = (x2[0], x2[1], (0, 0, 0), (0, 0, 0))
    prod_f = _kf_mul_mod_d14(y1, y2, R2)
    sf1, sf2, sfp = sm_f_d14(*x1), sm_f_d14(*x2), _sm_f_from_full_d14(prod_f)
    assert any(v != 0 for v in sf1), "sm_f_d14 degenerate"
    assert sfp == tuple((sf1[i] + sf2[i]) % R for i in range(12)), "sm_f_d14 not homomorphic"
    try:
        sm_f_d14((0, 0, 0), (0, 0, 0))
        raise AssertionError("sm_f_d14 accepted non-unit 0")
    except ValueError:
        pass

    pg1 = sm_g_proj6_d14(*x1)
    pg2 = sm_g_proj6_d14(*x2)
    assert pg1 != 0 and pg1 == (6 * pi6_proj(sg1[3:6])) % R
    assert sm_g_proj6_d14(sigma_k3(x1[0]), tuple(-v for v in sigma_k3(x1[1]))) == (OMEGA6 * pg1) % R
    sgp_proj = 0
    _pa, _pb = prod_g
    for j in range(6):
        _s = _sm_g_from_full_d14((_pa, _pb))
        sgp_proj = (sgp_proj + W6_POW[(6 - j) % 6] * pi6_proj(_s[3:6])) % R
        _pa = tuple(v % R2 for v in sigma_k3(_pa))
        _pb = tuple((-v) % R2 for v in sigma_k3(_pb))
    assert sgp_proj == (pg1 + pg2) % R

    pf1 = sm_f_proj6_d14(*x1)
    pf2 = sm_f_proj6_d14(*x2)
    assert pf1[0] != 0 and pf1[1] != 0
    assert pf1 == ((6 * pi6_proj(sf1[3:6])) % R, (6 * pi6_proj(sf1[9:12])) % R)
    assert sm_f_proj6_d14(sigma_k3(x1[0]), tuple(-v for v in sigma_k3(x1[1]))) == (
        (OMEGA6 * pf1[0]) % R, (OMEGA6 * pf1[1]) % R,
    )
    assert (pf1[0] * pf2[1] - pf1[1] * pf2[0]) % R != 0

    # Verify classify_ideal_d14 against exact F_ell root counting for all primes 2 <= ell < 250
    def _is_prime(n):
        return n >= 2 and all(n % d != 0 for d in range(2, math.isqrt(n) + 1))

    for ell in range(2, 250):
        if not _is_prime(ell):
            continue
        meta = classify_ideal_d14(ell)
        roots = [r for r in range(ell) if (D14_F_A * r**4 + D14_F_B * r**2 + D14_F_E) % ell == 0]
        assert meta["has_linear"] == (len(roots) > 0), f"has_linear mismatch at ell={ell}"
        if meta["d14_type"] == "split4":
            assert len(roots) == 4
        elif meta["d14_type"] == "split2_quad2_fixed":
            assert len(roots) == 2
        elif meta["d14_type"] in ("quad2_fixed", "no_linear_roots"):
            assert len(roots) == 0

    # Verify algebraic precondition for Z-linear free primes ell=43 (Leg(5,43)=-1) and ell=71 (Leg(5,71)=+1,
    # two conjugate swapped quadratics), plus composite-input rejection.
    assert is_free_linear_d14(1, 43) is True and is_free_linear_d14(1, 71) is True
    assert is_free_linear_d14(1, 29) is False and is_free_linear_d14(1, 13) is False
    for ell_lin in (43, 71):
        w_lin = [w for w in range(ell_lin) if (w * w * w + w * w - 2 * w - 1) % ell_lin == 0]
        rng_lin = random.Random(1400 + ell_lin)
        for _ in range(300):
            a_l = (rng_lin.randint(-ell_lin, ell_lin), rng_lin.randint(-ell_lin, ell_lin), rng_lin.randint(-ell_lin, ell_lin))
            b_l = (rng_lin.randint(-ell_lin, ell_lin), rng_lin.randint(-ell_lin, ell_lin), rng_lin.randint(-ell_lin, ell_lin))
            if eval_norms_d14(a_l, b_l)[1] % ell_lin == 0:
                assert any(((a_l[0] + a_l[1] * w + a_l[2] * w * w) % ell_lin == 0 and
                            (b_l[0] + b_l[1] * w + b_l[2] * w * w) % ell_lin == 0) for w in w_lin)
    try:
        classify_ideal_d14(14)
        raise AssertionError("classify_ideal_d14 accepted composite 14")
    except ValueError:
        pass
    # Verify ideal_map_d14 side=0 edge cases (ramified, inert, and K_3-split split/inert).
    assert ideal_map_d14(0, 2, 0, 0)[3] is True
    assert ideal_map_d14(0, 7, 2, 0)[3] is True
    split_s0 = next(p for p in range(11, 200) if _is_prime_int(p) and (p % 7) in (1, 6) and (K_D14 % p) != 0 and pow(K_D14 % p, (p - 1) // 2, p) == 1)
    inert_s0 = next(p for p in range(11, 200) if _is_prime_int(p) and (p % 7) in (1, 6) and (K_D14 % p) != 0 and pow(K_D14 % p, (p - 1) // 2, p) == p - 1)
    assert ideal_map_d14(0, split_s0, 0, 0)[3] is False
    assert ideal_map_d14(0, inert_s0, 0, 0)[3] is True
    print(f"[PASS] MNT6-159 Mp2d14 (Z^2 - K_D14, 196 Z^4 - 56 Z^2 + 5): K_D14={K_D14} (76b, inert mod p & R), "
          f"disc=2^14*5*7^6, SM (exp R^2-1) homomorphic & C_6-equivariant, ideal map (2<=ell<250) verified!")


def _sample_norm_distribution(H=32, trials=2000, seed=159):
    rng = random.Random(seed)
    ng_bits, nf_bits = [], []
    for _ in range(trials):
        a = (rng.randint(-H, H), rng.randint(-H, H), rng.randint(-H, H))
        b = (rng.randint(-H, H), rng.randint(-H, H), rng.randint(-H, H))
        if a == (0, 0, 0) or b == (0, 0, 0):
            continue
        if math.gcd(a[0], a[1], a[2], b[0], b[1], b[2]) > 1:
            continue
        ng, nf = eval_norms(a, b)
        if ng > 0 and nf > 0:
            ng_bits.append(ng.bit_length())
            nf_bits.append(nf.bit_length())
    ng_bits.sort()
    nf_bits.sort()
    mid = len(ng_bits) // 2
    return {
        "samples": len(ng_bits),
        "ng_median": ng_bits[mid],
        "ng_p10": ng_bits[len(ng_bits) // 10],
        "nf_median": nf_bits[mid],
        "nf_p10": nf_bits[len(nf_bits) // 10],
    }


def selftest():
    assert (GY * GY - (GX**3 + A * GX + B)) % P == 0, "G not on MNT6-159"
    assert ec_mul(R, (GX, GY)) is None, "R*G != O"
    frob_c3 = detect_frobenius_c6()
    T = find_twist_point()
    g1 = tate_pairing((GX, GY), T)
    assert g1 != ((1, 0, 0), (0, 0, 0)), "degenerate pairing"
    assert fp6_pow(g1, R) == ((1, 0, 0), (0, 0, 0)), "g1^R != 1"
    k = 0x0123456789ABCDEF0123456789ABCDEF01234
    assert fp6_pow(g1, k) == tate_pairing(ec_mul(k, (GX, GY)), T), "Tate bilinearity failed"

    # Check C_6 norm invariance & Phi_8 exactness
    a, b = (3, -2, 1), (1, 4, -2)
    assert sigma_k3(sigma_k3(sigma_k3(a))) == a
    assert eval_norms(a, b) == eval_norms(sigma_k3(a), sigma_k3(b))
    assert eval_norms(a, b) == eval_norms(a, (-b[0], -b[1], -b[2]))

    # Check C_6 canonical direction on Z^2 - M and PURE Phi_8 Z^4 + 1
    checked_c6 = 0
    for ell in (17, 41, 73, 97, 113, 137, 193, 241, 281, 337):
        w_roots = [w for w in range(ell) if (w * w * w + w * w - 2 * w - 1) % ell == 0]
        if not w_roots:
            continue
        g_roots = [r for r in range(ell) if (r * r - M_PARAM) % ell == 0]
        f_roots = [r for r in range(ell) if (r**4 + 1) % ell == 0]
        for side, r_roots in ((0, g_roots), (1, f_roots)):
            if not r_roots:
                continue
            wl, rl = w_roots[0], r_roots[0]
            tb = (1, 2, 3)
            bv = (tb[0] + tb[1] * wl + tb[2] * wl * wl) % ell
            ta = ((-bv * rl) % ell, 0, 0)
            phi_a = sigma_k3(ta)
            phi_b = tuple(-v for v in sigma_k3(tb))
            wl_inv = ((wl * wl - 2) ** 2 - 2) % ell
            rl_inv = (-rl) % ell
            pav = (phi_a[0] + phi_a[1] * wl_inv + phi_a[2] * wl_inv * wl_inv) % ell
            pbv = (phi_b[0] + phi_b[1] * wl_inv + phi_b[2] * wl_inv * wl_inv) % ell
            assert (pav + pbv * rl_inv) % ell == 0
            k1, j1 = canon_orbit_c6(side, ell, wl, rl)
            k2, j2 = canon_orbit_c6(side, ell, wl_inv, rl_inv)
            assert k1 == k2 and j2 == (j1 + 1) % 6
            checked_c6 += 1
    assert checked_c6 >= 4, f"expected >=4 C_6 direction checks, got {checked_c6}"

    # Verify Schirokauer ring identity (Z^4 == -1) AND homomorphic + non-unit + non-degeneracy checks!
    assert R % 7 == 1 and pow(M_PARAM % R, (R - 1) // 2, R) == 1 and R % 8 == 5
    z = ((0, 0, 0), (1, 0, 0), (0, 0, 0), (0, 0, 0))
    z2 = _kf_mul_mod_phi8(z, z, R2)
    z4 = _kf_mul_mod_phi8(z2, z2, R2)
    assert z4 == ((R2 - 1, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)), "Z^4 != -1 in K_f"

    x1 = ((2, 1, -1), (3, -2, 1))
    x2 = ((1, -3, 2), (2, 1, 4))
    prod_g = _kg_mul_mod(x1, x2, R2)
    sg1, sg2, sgp = sm_g(*x1), sm_g(*x2), sm_g(*prod_g)
    assert any(v != 0 for v in sg1), "sm_g degenerate"
    assert sgp == tuple((sg1[i] + sg2[i]) % R for i in range(6)), "sm_g not homomorphic"
    try:
        sm_g((0, 0, 0), (0, 0, 0))
        raise AssertionError("sm_g accepted non-unit 0")
    except ValueError:
        pass

    # Test sm_f homomorphic property via full deg-3 product (direct check on Z-linear * Z-linear -> quadratic via _kf_mul_mod_phi8)
    y1 = (x1[0], x1[1], (0, 0, 0), (0, 0, 0))
    y2 = (x2[0], x2[1], (0, 0, 0), (0, 0, 0))
    prod_f = _kf_mul_mod_phi8(y1, y2, R2)
    pw_f = _pow_mod(prod_f, R * R - 1, R2, _kf_mul_mod_phi8, ((1, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)))
    sfp = tuple(((pw_f[i][c] - (1 if (i == 0 and c == 0) else 0)) // R) % R for i in range(4) for c in range(3))
    sf1, sf2 = sm_f(*x1), sm_f(*x2)
    assert any(v != 0 for v in sf1), "sm_f degenerate"
    assert sfp == tuple((sf1[i] + sf2[i]) % R for i in range(12)), "sm_f not homomorphic"
    try:
        sm_f((0, 0, 0), (0, 0, 0))
        raise AssertionError("sm_f accepted non-unit 0")
    except ValueError:
        pass

    # Verify omega_6^1-eigenspace Pi_6 SM projection (Z^0, Z^2 vanish; K_g Z^1 & K_f Z^1,Z^3 collapse to 6*Pi_6)
    def _proj_comp(sm_fn, x_val, slc, is_f=False):
        ca = tuple(v % R2 for v in x_val[0])
        cb = tuple(v % R2 for v in x_val[1])
        acc = 0
        for j in range(6):
            sv = sm_fn((ca, cb, (0, 0, 0), (0, 0, 0)) if is_f else (ca, cb))
            acc = (acc + W6_POW[(6 - j) % 6] * pi6_proj(sv[slc[0]:slc[1]])) % R
            ca = tuple(v % R2 for v in sigma_k3(ca))
            cb = tuple((-v) % R2 for v in sigma_k3(cb))
        return acc

    assert _proj_comp(_sm_g_from_full, x1, (0, 3), is_f=False) == 0, "K_g Z^0 did not vanish under omega_6^1 projection"
    assert _proj_comp(_sm_f_from_full, x1, (0, 3), is_f=True) == 0, "K_f Z^0 did not vanish under omega_6^1 projection"
    assert _proj_comp(_sm_f_from_full, x1, (6, 9), is_f=True) == 0, "K_f Z^2 did not vanish under omega_6^1 projection"

    pg1 = sm_g_proj6(*x1)
    pg2 = sm_g_proj6(*x2)
    assert pg1 != 0 and pg1 == (6 * pi6_proj(sg1[3:6])) % R, "sm_g_proj6 != 6*Pi_6(sm_g_{Z^1})"
    pg_phi = sm_g_proj6(sigma_k3(x1[0]), tuple(-v for v in sigma_k3(x1[1])))
    assert pg_phi == (OMEGA6 * pg1) % R, "sm_g_proj6 not C_6-equivariant"
    # Verify homomorphic property via _sm_g_from_full(prod_g)
    sgp_proj = 0
    _pa, _pb = prod_g
    for j in range(6):
        _s = _sm_g_from_full((_pa, _pb))
        sgp_proj = (sgp_proj + W6_POW[(6 - j) % 6] * pi6_proj(_s[3:6])) % R
        _pa = tuple(v % R2 for v in sigma_k3(_pa))
        _pb = tuple((-v) % R2 for v in sigma_k3(_pb))
    assert sgp_proj == (pg1 + pg2) % R, "sm_g_proj6 not homomorphic"

    pf1 = sm_f_proj6(*x1)
    pf2 = sm_f_proj6(*x2)
    assert pf1[0] != 0 and pf1[1] != 0, "sm_f_proj6 degenerate"
    assert pf1 == ((6 * pi6_proj(sf1[3:6])) % R, (6 * pi6_proj(sf1[9:12])) % R), "sm_f_proj6 != 6*Pi_6"
    pf_phi = sm_f_proj6(sigma_k3(x1[0]), tuple(-v for v in sigma_k3(x1[1])))
    assert pf_phi == ((OMEGA6 * pf1[0]) % R, (OMEGA6 * pf1[1]) % R), "sm_f_proj6 not C_6-equivariant"
    # Linear independence of (Z^1, Z^3) columns across x1 and x2 + direct homomorphism check on prod_f
    det_f = (pf1[0] * pf2[1] - pf1[1] * pf2[0]) % R
    assert det_f != 0, "sm_f_proj6 Z^1 and Z^3 columns are linearly dependent"
    pf_prod1 = 0
    pf_prod3 = 0
    _cur_f = prod_f
    for j in range(6):
        _sf = _sm_f_from_full(_cur_f)
        _wt = W6_POW[(6 - j) % 6]
        pf_prod1 = (pf_prod1 + _wt * pi6_proj(_sf[3:6])) % R
        pf_prod3 = (pf_prod3 + _wt * pi6_proj(_sf[9:12])) % R
        _cur_f = tuple(
            tuple(((-v) if (deg & 1) else v) % R2 for v in sigma_k3(_cur_f[deg]))
            for deg in range(4)
        )
    assert (pf_prod1, pf_prod3) == ((pf1[0] + pf2[0]) % R, (pf1[1] + pf2[1]) % R), "sm_f_proj6 not homomorphic"

    # Verify classify_ideal_phi8 against exact F_ell factorization for all primes 2 <= ell < 200
    def _is_prime(n):
        return n >= 2 and all(n % d != 0 for d in range(2, math.isqrt(n) + 1))

    for ell in range(2, 200):
        if not _is_prime(ell):
            continue
        meta = classify_ideal_phi8(ell)
        w_roots = [w for w in range(ell) if (w * w * w + w * w - 2 * w - 1) % ell == 0]
        if ell == 7:
            assert meta["k3_type"] == "ramified" and len(w_roots) == 1
        elif (ell % 7) in (1, 6):
            assert meta["k3_type"] == "split" and len(w_roots) == 3
        else:
            assert meta["k3_type"] == "inert" and len(w_roots) == 0
        f_roots = [r for r in range(ell) if (r**4 + 1) % ell == 0]
        if ell == 2:
            assert meta["phi8_type"] == "ramified" and f_roots == [1] and meta["is_free"]
        elif (ell % 8) == 1:
            assert meta["phi8_type"] == "split4" and len(f_roots) == 4
            assert meta["is_free"] == (meta["k3_type"] != "split")
        elif (ell % 8) == 5:
            assert meta["phi8_type"] == "quad2_fixed" and len(f_roots) == 0 and meta["is_free"]
        else:
            assert meta["phi8_type"] == "quad2_swapped" and len(f_roots) == 0
            assert meta["is_free"] == (meta["k3_type"] != "split")
        # Also verify ideal_map_phi8 agrees with canon_orbit_c6 & W6_PHI6_DECOMP on split primes
        if w_roots and f_roots:
            ck, oj, (c0, c1), is_free, _ = ideal_map_phi8(1, ell, w_roots[0], f_roots[0])
            assert ck == canon_orbit_c6(1, ell, w_roots[0], f_roots[0])[0]
            assert (c0 + c1 * M_PARAM) % R == W6_POW[oj] and (not is_free)

    # Verify ideal_map_phi8 edge cases on BOTH sides (ramified, inert, z_inert on K_g, split)
    assert ideal_map_phi8(0, 2, 0, 0)[3] is True
    assert ideal_map_phi8(0, 7, 2, 0)[3] is True
    assert ideal_map_phi8(0, 13, 7, 6)[3] is False  # 13%7==6 (split K_3) & M square mod 13 (root r=6)
    assert ideal_map_phi8(0, 41, 14, 0)[3] is True  # 41%7==6 & M non-square mod 41 -> z_inert!
    for ell_chk, exp_free in ((2, True), (3, True), (5, True), (7, True), (13, True), (17, True), (43, False)):
        assert ideal_map_phi8(1, ell_chk, 0, 0)[3] is exp_free, f"ideal_map_phi8(1, {ell_chk}) mismatch"
    # On Z-linear (a + bZ) relations, quad2_swapped primes (e.g. 43, 83, 127, 139, 167) cancel identically:
    for ell_chk, exp_lin_free in ((43, True), (83, True), (127, True), (139, True), (167, True),
                                  (41, False), (97, False), (113, False)):
        assert is_free_linear_phi8(1, ell_chk) is exp_lin_free, f"is_free_linear_phi8(1, {ell_chk}) mismatch"
    # Verify algebraic precondition for ell=43: ell | N_f(a+bZ) => a(w) == b(w) == 0 mod ell for some w root
    w43 = [w for w in range(43) if (w * w * w + w * w - 2 * w - 1) % 43 == 0]
    rng43 = random.Random(43)
    for _ in range(300):
        a43 = (rng43.randint(-43, 43), rng43.randint(-43, 43), rng43.randint(-43, 43))
        b43 = (rng43.randint(-43, 43), rng43.randint(-43, 43), rng43.randint(-43, 43))
        if eval_norms(a43, b43)[1] % 43 == 0:
            assert any(((a43[0] + a43[1] * w + a43[2] * w * w) % 43 == 0 and
                        (b43[0] + b43[1] * w + b43[2] * w * w) % 43 == 0) for w in w43)
    assert is_free_linear_phi8(0, 13) is False and is_free_linear_phi8(0, 41) is True

    # Verify zero-mul 2-bucket Phi_6 accumulation matches direct weighted sum mod R
    test_terms = [(0, 3), (1, -1), (2, 2), (3, 1), (4, -2), (5, 4)]
    acc_direct = sum(W6_POW[j] * (v % R) for j, v in test_terms) % R
    acc0, acc1 = 0, 0
    for j, v in test_terms:
        c0, c1 = W6_PHI6_DECOMP[j]
        acc0 = (acc0 + c0 * v) % R
        acc1 = (acc1 + c1 * v) % R
    assert (acc0 + M_PARAM * acc1) % R == acc_direct, "2-bucket Phi_6 accumulation mismatch"

    print(f"[PASS] MNT6-159 K_{{3,7}} + PURE Phi_8 (Z^4 + 1): curve, Tate pairing in F_{{p^6}}^*, "
          f"C_6 direction ({checked_c6} ideals), Pi_6 SM projection (3 cols), Z^4+1 map (2<=ell<200), "
          f"2-bucket Phi_6, & sm_g/sm_f homomorphic checks verified!")
    print(f"       p = 4*x^2 + 1, |x| = {X_ABS} (79b), M = 2*|x| = {M_PARAM} (80b), w^p = sigma^{frob_c3}(w)")
    selftest_d14()


def bench():
    for H in (32, 64, 96):
        s = _sample_norm_distribution(H=H, trials=2000, seed=159)
        print(f"  H={H:2d} (box ~2^{6*math.log2(2*H+1)-math.log2(12):.1f}, n={s['samples']}): "
              f"Ng med={s['ng_median']}b (p10={s['ng_p10']}b) | "
              f"Nf(Z^4+1) med={s['nf_median']}b (p10={s['nf_p10']}b)")


def _lll_int_159(basis):
    B = [list(map(int, r)) for r in basis]
    n = len(B)
    if n <= 1:
        return B
    dim = len(B[0])

    def gs(rows):
        mu = [[0] * n for _ in range(n)]
        d = [1] * (n + 1)
        for i in range(n):
            ri = rows[i]
            for j in range(i + 1):
                rj = rows[j]
                u = sum(ri[t] * rj[t] for t in range(dim))
                for k in range(j):
                    u = (d[k + 1] * u - mu[i][k] * mu[j][k]) // d[k]
                if j < i:
                    mu[i][j] = u
                else:
                    d[i + 1] = u
        return mu, d

    mu, d = gs(B)
    k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            if 2 * abs(mu[k][j]) > d[j + 1]:
                q = (2 * mu[k][j] + d[j + 1]) // (2 * d[j + 1]) if mu[k][j] >= 0 else -((2 * (-mu[k][j]) + d[j + 1]) // (2 * d[j + 1]))
                if q:
                    for t in range(dim):
                        B[k][t] -= q * B[j][t]
                    mu, d = gs(B)
        if 100 * (d[k + 1] * d[k - 1] + mu[k][k - 1] * mu[k][k - 1]) >= 99 * d[k] * d[k]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            mu, d = gs(B)
            k = max(k - 1, 1)
    B.sort(key=lambda r: sum(x * x for x in r))
    return B


def init_split_bench(trials=12, seed=159):
    """Benchmark Al Aswad-Pierrot (2023) / Zhu et al. (2025) F_{p^3}-sublattice reduction
    for MNT6-159 (K_{3,7}, Mp2d14): given a random ratio w = u * v^{-1} in F_{p^3} =
    F_p[t]/(t^3 + t^2 - 2t - 1), LLL-reduce the 6D lattice of (a(t), b(t)) in O_{K_3}^2
    with a(t) - b(t)*w(t) == 0 (mod p) (det = p^3), dropping coeffs from ~158b to ~79b
    (~sqrt(p)) and reporting actual Mp2d14 g-side norm reduction via eval_norms_d14.
    """
    rng = random.Random(seed)
    naive_bits, sublat_bits = [], []
    naive_g_bits, sublat_g_bits = [], []
    # Representation in F_p[w]/(w^3 + w^2 - 2w - 1): w^3 = 1 + 2w - w^2
    def f3_mul(x, y):
        c = [0] * 5
        for i in range(3):
            for j in range(3):
                c[i + j] = (c[i + j] + x[i] * y[j]) % P
        for deg in (4, 3):
            coef = c[deg]
            if coef:
                sh = deg - 3
                c[sh] = (c[sh] + coef) % P
                c[sh + 1] = (c[sh + 1] + 2 * coef) % P
                c[sh + 2] = (c[sh + 2] - coef) % P
        return (c[0] % P, c[1] % P, c[2] % P)

    for _ in range(trials):
        w = (rng.randrange(1, P), rng.randrange(1, P), rng.randrange(1, P))
        w_ctr = tuple(x - P if x > P // 2 else x for x in w)
        naive_bits.append(max(abs(x).bit_length() for x in w_ctr))
        naive_g_bits.append(eval_norms_d14(w_ctr, (1, 0, 0))[0].bit_length())
        w1 = f3_mul((0, 1, 0), w)
        w2 = f3_mul((0, 0, 1), w)
        lat = [
            [P, 0, 0, 0, 0, 0],
            [0, P, 0, 0, 0, 0],
            [0, 0, P, 0, 0, 0],
            [w[0], w[1], w[2], 1, 0, 0],
            [w1[0], w1[1], w1[2], 0, 1, 0],
            [w2[0], w2[1], w2[2], 0, 0, 1],
        ]
        red = _lll_int_159(lat)
        vec = next((v for v in red if any(x % P for x in v[3:])), red[0])
        a_el = (vec[0] % P, vec[1] % P, vec[2] % P)
        b_el = (vec[3] % P, vec[4] % P, vec[5] % P)
        assert a_el == f3_mul(b_el, w), "sublattice lift congruence failed mod p"
        sublat_bits.append(max(abs(x).bit_length() for x in vec))
        sublat_g_bits.append(eval_norms_d14((vec[0], vec[1], vec[2]), (vec[3], vec[4], vec[5]))[0].bit_length())
    med_n = sorted(naive_bits)[len(naive_bits) // 2]
    med_s = sorted(sublat_bits)[len(sublat_bits) // 2]
    med_gn = sorted(naive_g_bits)[len(naive_g_bits) // 2]
    med_gs = sorted(sublat_g_bits)[len(sublat_g_bits) // 2]
    print(f"=== MNT6-159 Multi-Subfield (F_{{p^3}}) Sublattice Initial Splitting ({len(sublat_bits)} targets) ===")
    print(f"  Median coeff: naive {med_n}b -> sublattice-reduced {med_s}b ({med_n - med_s}b cut, ~sqrt(p))")
    print(f"  Median Mp2d14 g-norm: naive {med_gn}b -> sublattice-reduced {med_gs}b ({med_gn - med_gs}b cut, 100% verified mod p)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "bench":
        print("MNT6-159 pure-Phi_8 (Z^4 + 1) empirical 6D norm distribution (2000 samples):")
        bench()
    elif len(sys.argv) > 1 and sys.argv[1] == "init-split-bench":
        init_split_bench()
    else:
        selftest()
        if len(sys.argv) > 1 and sys.argv[1] == "all":
            bench()
