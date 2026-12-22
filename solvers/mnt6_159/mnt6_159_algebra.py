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
    """Multiplication in K_3[Z]/(Z^4 + 1): Z^4 = -1, Z^5 = -Z, Z^6 = -Z^2 (half the work of Z^4-8Z^2+17!)."""
    t = [[0, 0, 0] for _ in range(7)]
    for i in range(4):
        if x[i] == (0, 0, 0):
            continue
        for j in range(4):
            if y[j] == (0, 0, 0):
                continue
            prod = _k3_mul_mod(x[i], y[j], mod)
            k = i + j
            t[k][0] = (t[k][0] + prod[0]) % mod
            t[k][1] = (t[k][1] + prod[1]) % mod
            t[k][2] = (t[k][2] + prod[2]) % mod
    for c in range(3):
        t[0][c] = (t[0][c] - t[4][c]) % mod
        t[1][c] = (t[1][c] - t[5][c]) % mod
        t[2][c] = (t[2][c] - t[6][c]) % mod
    return tuple(tuple(t[i]) for i in range(4))


def _pow_mod(x, e, mod, mul_fn, one):
    res = one
    b = x
    while e:
        if e & 1:
            res = mul_fn(res, b, mod)
        b = mul_fn(b, b, mod)
        e >>= 1
    return res


def sm_g(a, b):
    """Exact Schirokauer map on K_g = K_3[Z]/(Z^2 - M) mod R.

    Because R % 7 == 1 and Legendre(M, R) == 1, O_{K_g}/R ~= F_R^6, so exponent R - 1
    (3x faster than R^3 - 1) produces the exact same map.
    """
    x = (tuple(v % R2 for v in a), tuple(v % R2 for v in b))
    pw = _pow_mod(x, R - 1, R2, _kg_mul_mod, ((1, 0, 0), (0, 0, 0)))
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
    pw = _pow_mod(x, R * R - 1, R2, _kf_mul_mod_phi8, ((1, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)))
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

    print(f"[PASS] MNT6-159 K_{{3,7}} + PURE Phi_8 (Z^4 + 1): curve, Tate pairing in F_{{p^6}}^*, "
          f"C_6 direction ({checked_c6} ideals), & sm_g/sm_f homomorphic checks verified!")
    print(f"       p = 4*x^2 + 1, |x| = {X_ABS} (79b), M = 2*|x| = {M_PARAM} (80b), w^p = sigma^{frob_c3}(w)")


def bench():
    for H in (32, 64, 96):
        s = _sample_norm_distribution(H=H, trials=2000, seed=159)
        print(f"  H={H:2d} (box ~2^{6*math.log2(2*H+1)-math.log2(12):.1f}, n={s['samples']}): "
              f"Ng med={s['ng_median']}b (p10={s['ng_p10']}b) | "
              f"Nf(Z^4+1) med={s['nf_median']}b (p10={s['nf_p10']}b)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "bench":
        print("MNT6-159 pure-Phi_8 (Z^4 + 1) empirical 6D norm distribution (2000 samples):")
        bench()
    else:
        selftest()
        if len(sys.argv) > 1 and sys.argv[1] == "all":
            bench()
