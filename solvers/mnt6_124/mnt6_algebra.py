#!/usr/bin/env python3
"""Clean-room MIT algebra, Tate pairing, C6 orbits, and Schirokauer maps for MNT6-124 SexTNFS.

Tower construction (K_{3,7} + Phi_8, tau = 1, matching Raullen Chai / MachineFi Labs table):
  - Base field K_3 = Q[w] / (w^3 + w^2 - 2w - 1)   (disc = 49, class number 1, Gal = C_3)
  - g-side:    K_g = K_3[Z] / (Z^2 - M),  M = 4 - 2*x = 4405882775696979190  (deg 6)
  - f-side:    K_f = K_3[Z] / (Z^4 - 8Z^2 + 17)                              (deg 12, (Z^2-4)^2+1)
  - Target:    F_{p^6} = F_{p^3}[Z] / (Z^2 - M), where F_{p^3} = F_p[w]/(w^3 + w^2 - 2w - 1)
  - Common automorphism group: C_6 = C_3 (sigma(w) = w^2 - 2) x C_2 (Z -> -Z).
"""

from pathlib import Path
import sys

_COMMON_DIR = Path(__file__).resolve().parent.parent / "common"
if str(_COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(_COMMON_DIR))
import py_nt as _py_nt

# MNT6-124 curve parameters (ecdlp.live)
P = 0x0E9A93C834234C2431400A30C6EB34C5
A = 0x073D4D36B842B49DD347B163BA234C45
B = 0x04D388CF2581CDBE8CDA76427C17882E
R = 0x0E9A93C834234C246E64E13B4E5969B7
R2 = R * R
GX = 0x05
GY = 0x0648A382F6F3D6663018F19F0A027C24

X_PARAM = -2202941387848489593
M_PARAM = 4 - 2 * X_PARAM  # 4405882775696979190; p = (M - 4)^2 + 1 = 4x^2 + 1, M non-square mod p
U_PARAM = M_PARAM  # alias for compatibility with existing callers

# Final exponentiation cofactor: (p^6 - 1) / R = (p^3 - 1) * (p + 1) * ((p^2 - p + 1) // R)
E_FIN = (P**6 - 1) // R
assert (P**6 - 1) % R == 0

# Exact 6th root of unity in (Z/RZ)*: omega_6 = p mod R (satisfies omega_6^3 == -1 mod R)
OMEGA6 = P % R
assert pow(OMEGA6, 3, R) == R - 1


# ---------------- F_p, F_{p^3} = F_p[w]/(w^3 + w^2 - 2w - 1), F_{p^6} = F_{p^3}[X]/(X^2 - u) ----------------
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
    # w^3 = 1 + 2w - w^2,  w^4 = -1 - w + 3w^2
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


def fp3_inv(a):
    # Invert a(w) in F_p[w]/(w^3 + w^2 - 2w - 1) via row-multiplication matrix M_a:
    # v * M_a = v * a, so a^{-1} = e_0 * M_a^{-1} = first row of M_a^{-1}.
    a0, a1, a2 = a
    m00, m01, m02 = a0, a1, a2
    m10, m11, m12 = a2, (a0 + 2 * a2) % P, (a1 - a2) % P
    m20, m21, m22 = (a1 - a2) % P, (2 * a1 - a2) % P, (a0 - a1 + 3 * a2) % P
    r0 = (m11 * m22 - m12 * m21) % P
    r1 = (m02 * m21 - m01 * m22) % P
    r2 = (m01 * m12 - m02 * m11) % P
    det = (m00 * r0 + m10 * r1 + m20 * r2) % P
    inv_d = pow(det, -1, P)
    return ((r0 * inv_d) % P, (r1 * inv_d) % P, (r2 * inv_d) % P)


def fp3_pow(a, e):
    res = (1, 0, 0)
    b = a
    while e:
        if e & 1:
            res = fp3_mul(res, b)
        b = fp3_mul(b, b)
        e >>= 1
    return res


def fp6_add(x, y):
    return (fp3_add(x[0], y[0]), fp3_add(x[1], y[1]))


def fp6_sub(x, y):
    return (fp3_sub(x[0], y[0]), fp3_sub(x[1], y[1]))


def fp6_mul(x, y):
    # (x0 + x1*X)(y0 + y1*X) = (x0*y0 + U*x1*y1) + (x0*y1 + x1*y0)*X
    u_mod = U_PARAM % P
    return (
        fp3_add(fp3_mul(x[0], y[0]), fp3_scale(fp3_mul(x[1], y[1]), u_mod)),
        fp3_add(fp3_mul(x[0], y[1]), fp3_mul(x[1], y[0])),
    )


def fp6_inv(x):
    u_mod = U_PARAM % P
    d = fp3_sub(fp3_sq(x[0]), fp3_scale(fp3_sq(x[1]), u_mod))
    id_ = fp3_inv(d)
    return (fp3_mul(x[0], id_), fp3_mul(fp3_neg(x[1]), id_))


def fp6_pow(x, e):
    res = ((1, 0, 0), (0, 0, 0))
    b = x
    while e:
        if e & 1:
            res = fp6_mul(res, b)
        b = fp6_mul(b, b)
        e >>= 1
    return res


# ---------------- E(F_p) & Tate Pairing e_R(P, T) in G_T <= F_{p^6}^* ----------------
def ec_add(P1, P2):
    return _py_nt.ec_add(P1, P2, A, P)


def ec_mul(k, Pt):
    return _py_nt.ec_mul(k, Pt, A, P)


def fp3_is_sq(a):
    # In F_{p^3}, a is a square iff a^((p^3 - 1)//2) == 1
    return fp3_pow(a, (P**3 - 1) // 2) == (1, 0, 0)


def fp3_sqrt(a):
    # Tonelli-Shanks in F_{p^3}^*
    q3 = P**3
    q_m1 = q3 - 1
    s = 0
    while (q_m1 & 1) == 0:
        q_m1 >>= 1
        s += 1
    # Find non-square z in F_{p^3} (u is already a non-square!)
    z = (U_PARAM % P, 0, 0)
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


def find_twist_point():
    r"""Find a deterministic point T = (xt, yt*X) on E(F_{p^6}) \ E(F_{p^3}) via quadratic twist E'(F_{p^3})."""
    # Quadratic twist by u: y'^2 = x'^3 + A*u^2*x' + B*u^3 -> maps to (x'/u, y'/(u*X)) on E(F_{p^6})
    u_mod = U_PARAM % P
    u_inv = pow(u_mod, -1, P)
    for c1 in range(1, 50):
        xt = (1, c1, 0)
        rhs = fp3_add(fp3_add(fp3_mul(fp3_sq(xt), xt), fp3_scale(xt, A)), (B, 0, 0))
        # Need rhs / u to be a square in F_{p^3} so yt_prime^2 = rhs / u -> (xt, yt_prime * X) on E(F_{p^6})
        rhs_u = fp3_scale(rhs, u_inv)
        if fp3_is_sq(rhs_u):
            yt_X = fp3_sqrt(rhs_u)
            return (xt, yt_X)  # represents (xt + 0*X, 0 + yt_X*X)
    raise RuntimeError("no twist point found")


def tate_pairing(P_pt, T_pair):
    """Reduced Tate pairing e_R(P, T) in G_T <= F_{p^6}^* (P in E(F_p), T = (xt, yt_X*X))."""
    if P_pt is None:
        return ((1, 0, 0), (0, 0, 0))
    xt, yt_X = T_pair
    f = ((1, 0, 0), (0, 0, 0))
    S = P_pt
    for bit in bin(R)[3:]:
        xS, yS = S
        lam = (3 * xS * xS + A) * pow(2 * yS, -1, P) % P
        # Line at T = (xt, yt_X*X): (yt_X*X - yS) - lam*(xt - xS)
        # = (-yS - lam*(xt - xS)) + yt_X * X
        dx = fp3_sub(xt, (xS, 0, 0))
        c0 = fp3_sub(((-yS) % P, 0, 0), fp3_scale(dx, lam))
        line = (c0, yt_X)
        f = fp6_mul(fp6_mul(f, f), line)
        S = ec_add(S, S)
        if bit == "1" and S is not None:
            x1, y1 = S
            x2, y2 = P_pt
            if x1 == x2 and (y1 + y2) % P == 0:
                # Vertical line xt - x1
                f = fp6_mul(f, (fp3_sub(xt, (x1, 0, 0)), (0, 0, 0)))
                S = None
            else:
                lam = (y2 - y1) * pow(x2 - x1, -1, P) % P
                dx = fp3_sub(xt, (x1, 0, 0))
                c0 = fp3_sub(((-y1) % P, 0, 0), fp3_scale(dx, lam))
                f = fp6_mul(f, (c0, yt_X))
                S = ec_add(S, P_pt)
    return fp6_pow(f, E_FIN)


# ---------------- Exact K_3 / K_g / K_f Norms & C_6 Automorphism ----------------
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
    """Return (N_g(a + bZ), N_f(a + bZ)) for a, b in O_{K_{3,7}}."""
    a2 = k3_mul(a, a)
    b2 = k3_mul(b, b)
    g = (a2[0] - M_PARAM * b2[0], a2[1] - M_PARAM * b2[1], a2[2] - M_PARAM * b2[2])
    a4 = k3_mul(a2, a2)
    b4 = k3_mul(b2, b2)
    a2b2 = k3_mul(a2, b2)
    f = (
        a4[0] - 8 * a2b2[0] + 17 * b4[0],
        a4[1] - 8 * a2b2[1] + 17 * b4[1],
        a4[2] - 8 * a2b2[2] + 17 * b4[2],
    )
    return k3_norm(g), k3_norm(f)


def sigma_k3(a):
    """C_3 Galois automorphism sigma(w) = w^2 - 2 on K_{3,7}."""
    a0, a1, a2 = a
    return (a0 - 2 * a1 + 3 * a2, -a2, a1 - a2)


def detect_frobenius_c6():
    """Verify exact action of Frobenius (z -> z^p) on w and X in F_{p^6}."""
    w = (0, 1, 0)
    wp = fp3_pow(w, P)
    sig_w = (P - 2, 0, 1)  # w^2 - 2
    sig2_w = (1, P - 1, P - 1)  # -w^2 - w + 1
    if wp == sig_w:
        frob_c3 = 1  # w^p == sigma(w)
    elif wp == sig2_w:
        frob_c3 = 2  # w^p == sigma^2(w)
    else:
        raise RuntimeError(f"unexpected w^p = {wp}")
    # X^p = X * (X^2)^((p-1)/2) = X * u^((p-1)/2) = -X since u is non-square!
    Xp = fp6_pow(((0, 0, 0), (1, 0, 0)), P)
    assert Xp == ((0, 0, 0), (P - 1, 0, 0)), f"expected X^p == -X, got {Xp}"
    return frob_c3


W6_POW = (
    1,
    OMEGA6,
    (OMEGA6 * OMEGA6) % R,
    R - 1,
    (-OMEGA6) % R,
    (-(OMEGA6 * OMEGA6)) % R,
)


def canon_orbit_c6(side, ell, wl, rl):
    """Canonical C_6 = <Phi> orbit representative for prime ideal I = (side, ell, w - wl, X - rl).

    Phi(w, X) = (sigma(w), -X) = (w^2 - 2, -X) matches Frobenius z -> z^p in F_{p^6}.
    For an element alpha = a(w) + b(w)*X divisible by I = (ell, w - wl, X - rl),
    Phi(alpha) = a(sigma(w)) - b(sigma(w))*X is divisible by Phi(I) = (ell, w - sigma^{-1}(wl), X + rl).
    Iterating (cw, cr) -> (sigma(cw), -cr) applies Phi^{-1}, so if rep = Phi^{-idx}(I),
    then I = Phi^{idx}(rep) and log(I) == W6_POW[idx] * log(rep) (mod R).

    Returns (canon_key, j_pos) where canon_key = (side, ell, w_rep, r_rep) and j_pos = idx.
    """
    pts = []
    cw, cr = wl % ell, rl % ell
    for _ in range(6):
        pts.append((cw, cr))
        cw = (cw * cw - 2) % ell
        cr = (-cr) % ell
    rep = min(pts)
    idx = pts.index(rep)
    return (side, ell, rep[0], rep[1]), idx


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


def _kg_pow_mod(x, e, mod):
    res = ((1, 0, 0), (0, 0, 0))
    b = x
    while e:
        if e & 1:
            res = _kg_mul_mod(res, b, mod)
        b = _kg_mul_mod(b, b, mod)
        e >>= 1
    return res


def sm_g(a, b):
    """Exact Schirokauer map on K_g = K_{3,7}[X]/(X^2 - 2x) mod R (exponent E_g = R^3 - 1).

    Returns 6-tuple (c0..c5) in (Z/RZ)^6 where ((a + bX)^(R^3 - 1) - 1) / R mod R.
    """
    x = (tuple(v % R2 for v in a), tuple(v % R2 for v in b))
    pw = _kg_pow_mod(x, R**3 - 1, R2)
    return (
        ((pw[0][0] - 1) // R) % R,
        (pw[0][1] // R) % R,
        (pw[0][2] // R) % R,
        (pw[1][0] // R) % R,
        (pw[1][1] // R) % R,
        (pw[1][2] // R) % R,
    )


def _kf_mul_mod(x, y, mod):
    # x, y are 4-tuples of K_3 elements modulo Z^4 - 8Z^2 + 17
    # Z^4 = 8Z^2 - 17, Z^5 = 8Z^3 - 17Z, Z^6 = 47Z^2 - 136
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
        t[2][c] = (t[2][c] + 47 * t[6][c] + 8 * t[4][c]) % mod
        t[0][c] = (t[0][c] - 136 * t[6][c] - 17 * t[4][c]) % mod
        t[3][c] = (t[3][c] + 8 * t[5][c]) % mod
        t[1][c] = (t[1][c] - 17 * t[5][c]) % mod
    return tuple(tuple(t[i]) for i in range(4))


def _kf_pow_mod(x, e, mod):
    res = ((1, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0))
    b = x
    while e:
        if e & 1:
            res = _kf_mul_mod(res, b, mod)
        b = _kf_mul_mod(b, b, mod)
        e >>= 1
    return res


def sm_f(a, b):
    """Exact Schirokauer map on K_f = K_{3,7}[Z]/(Z^4 - 8Z^2 + 17) mod R (exponent E_f = R^12 - 1).

    Returns 12-tuple in (Z/RZ)^12 where ((a + bZ)^(R^12 - 1) - 1) / R mod R.
    """
    x = (tuple(v % R2 for v in a), tuple(v % R2 for v in b), (0, 0, 0), (0, 0, 0))
    pw = _kf_pow_mod(x, R**12 - 1, R2)
    out = []
    for i in range(4):
        for t in range(3):
            v = pw[i][t] - (1 if (i == 0 and t == 0) else 0)
            out.append((v // R) % R)
    return tuple(out)


def _proj_c6_sm(v):
    """Project a K_3 Schirokauer coordinate triple onto the C_6 omega_6-eigenspace (matching vlogs.bin)."""
    w2 = W6_POW[2]
    w4 = W6_POW[4]
    s1 = ((v[0] - 2 * v[1] + 3 * v[2]) % R, (-v[2]) % R, (v[1] - v[2]) % R)
    s2 = ((s1[0] - 2 * s1[1] + 3 * s1[2]) % R, (-s1[2]) % R, (s1[1] - s1[2]) % R)
    return (2 * (v[0] + w2 * s1[0] + w4 * s2[0])) % R


def sm_projected_g(a, b):
    """Return the g-side C_6-projected Schirokauer map coordinate (+L_g[3] mod R)."""
    lg = sm_g(a, b)
    return _proj_c6_sm(lg[3:6])


def sm_projected_f(a, b):
    """Return the two f-side C_6-projected Schirokauer map coordinates (-L_f[3], -L_f[9] mod R)."""
    lf = sm_f(a, b)
    return (-_proj_c6_sm(lf[3:6])) % R, (-_proj_c6_sm(lf[9:12])) % R


def sm_projected_f_deg3(c0, c1, c2, c3):
    """Return the two f-side C_6-projected Schirokauer map coordinates for degree-3 C(Z) = c0 + c1*Z + c2*Z^2 + c3*Z^3."""
    x = (
        tuple(v % R2 for v in c0),
        tuple(v % R2 for v in c1),
        tuple(v % R2 for v in c2),
        tuple(v % R2 for v in c3),
    )
    pw = _kf_pow_mod(x, R**12 - 1, R2)
    lf3 = tuple((pw[1][t] // R) % R for t in range(3))
    lf9 = tuple((pw[3][t] // R) % R for t in range(3))
    return (-_proj_c6_sm(lf3)) % R, (-_proj_c6_sm(lf9)) % R


def eval_norm_f_deg3(c0, c1, c2, c3):
    """Return exact Norm_{K_f / Q}(c0 + c1*Z + c2*Z^2 + c3*Z^3) for f(Z) = Z^4 - 8Z^2 + 17."""
    def k3_add(x, y): return (x[0] + y[0], x[1] + y[1], x[2] + y[2])
    def k3_sub(x, y): return (x[0] - y[0], x[1] - y[1], x[2] - y[2])
    def k3_sc(x, s): return (x[0] * s, x[1] * s, x[2] * s)
    c00, c22, c02 = k3_mul(c0, c0), k3_mul(c2, c2), k3_mul(c0, c2)
    c11, c33, c13 = k3_mul(c1, c1), k3_mul(c3, c3), k3_mul(c1, c3)
    a0 = k3_sub(c00, k3_sc(c22, 17))
    a1 = k3_add(k3_sc(c02, 2), k3_sc(c22, 8))
    b0 = k3_sub(c11, k3_sc(c33, 17))
    b1 = k3_add(k3_sc(c13, 2), k3_sc(c33, 8))
    u0 = k3_add(a0, k3_sc(b1, 17))
    u1 = k3_sub(a1, k3_add(b0, k3_sc(b1, 8)))
    res = k3_add(k3_add(k3_mul(u0, u0), k3_sc(k3_mul(u0, u1), 8)), k3_sc(k3_mul(u1, u1), 17))
    return k3_norm(res)


def sm_projected(a, b):
    """Return the 3 C_6-projected Schirokauer map coordinates (+L_g[3], -L_f[3], -L_f[9] mod R)."""
    return (sm_projected_g(a, b),) + sm_projected_f(a, b)


# Raullen's 3 C_6-folded Schirokauer map border weights (published in vlogs.bin / README)
SM_VLOGS = (
    0xBA99288255062F53D7B8BB7FB68BA16,
    0x53C517D6EA901CAE5DC3DF8D40E54E2,
    0x3DF28D12D1683E574EB4CAA17D59F0D,
)
# Exact C_3 Frobenius-folding projection constants onto Raullen's 3-column SM basis:
# SM_C1 = (4 - 6*OMEGA6) % R, SM_C2 = (6 - 2*OMEGA6) % R  (note SM_C1 / SM_C2 == 1 - OMEGA6 mod R)
SM_C1 = (4 - 6 * OMEGA6) % R
SM_C2 = (6 - 2 * OMEGA6) % R
E_SM_G = R**3 - 1
E_SM_F = R**12 - 1


def sm_folded_3(a, b):
    """Compute Raullen's exact 3 C_6-folded Schirokauer map coordinates (+L_g[3], -L_f[3], -L_f[9]) mod R."""
    sg = sm_g(a, b)
    sf = sm_f(a, b)
    sm0 = (SM_C1 * sg[4] - SM_C2 * sg[5]) % R
    sm1 = (-SM_C1 * sf[4] + SM_C2 * sf[5]) % R
    sm2 = (-SM_C1 * sf[10] + SM_C2 * sf[11]) % R
    return (sm0, sm1, sm2)


def sm_f_deg3(u0, u1, u2, u3):
    """Schirokauer map on K_f for a degree-3 element u0 + u1*Z + u2*Z^2 + u3*Z^3."""
    elem = (
        (u0[0] % R2, u0[1] % R2, u0[2] % R2),
        (u1[0] % R2, u1[1] % R2, u1[2] % R2),
        (u2[0] % R2, u2[1] % R2, u2[2] % R2),
        (u3[0] % R2, u3[1] % R2, u3[2] % R2),
    )
    pw = _kf_pow_mod(elem, E_SM_F, R2)
    out = []
    for k in range(4):
        for i in range(3):
            v = pw[k][i] - (1 if (k == 0 and i == 0) else 0)
            out.append((v // R) % R)
    return tuple(out)


def sm_f_deg3_contrib(u0, u1, u2, u3, sm_vlogs=SM_VLOGS):
    """Folded f-side Schirokauer contribution (s1*SM[1] + s2*SM[2]) mod R for degree-3 u(Z)."""
    sf = sm_f_deg3(u0, u1, u2, u3)
    s1 = (-SM_C1 * sf[4] + SM_C2 * sf[5]) % R
    s2 = (-SM_C1 * sf[10] + SM_C2 * sf[11]) % R
    return (s1 * sm_vlogs[1] + s2 * sm_vlogs[2]) % R


def sm_contrib(a, b, sm_vlogs=SM_VLOGS):
    """Total Schirokauer map virtual-log contribution mod R for element a + bZ."""
    s0, s1, s2 = sm_folded_3(a, b)
    return (s0 * sm_vlogs[0] + s1 * sm_vlogs[1] + s2 * sm_vlogs[2]) % R


def selftest():
    assert (GY * GY - (GX**3 + A * GX + B)) % P == 0, "G not on MNT6-124"
    assert ec_mul(R, (GX, GY)) is None, "R*G != O"
    frob_c3 = detect_frobenius_c6()
    T = find_twist_point()
    g1 = tate_pairing((GX, GY), T)
    assert g1 != ((1, 0, 0), (0, 0, 0)), "degenerate pairing"
    assert fp6_pow(g1, R) == ((1, 0, 0), (0, 0, 0)), "g1^R != 1"
    k = 0x0123456789ABCDEF0123456789ABCDE
    gk = tate_pairing(ec_mul(k, (GX, GY)), T)
    assert fp6_pow(g1, k) == gk, "Tate pairing bilinearity FAILED!"
    # Check sigma_k3^3 == id and norm invariance
    a, b = (3, -2, 1), (1, 4, -2)
    assert sigma_k3(sigma_k3(sigma_k3(a))) == a
    assert eval_norms(a, b) == eval_norms(sigma_k3(a), sigma_k3(b))
    assert eval_norms(a, b) == eval_norms(a, (-b[0], -b[1], -b[2]))
    # Verify C_6 orbit canonicalization direction against explicit Phi(a + bX) = sigma(a) - sigma(b)X
    # on both g-side (X^2 - u) and f-side (X^4 + 1) using constructed ideals.
    checked_c6 = 0
    for ell in (29, 41, 43, 71, 83, 97, 113, 127, 139, 167, 181, 197, 211, 239, 251, 281, 337):
        w_roots = [w for w in range(ell) if (w * w * w + w * w - 2 * w - 1) % ell == 0]
        if not w_roots:
            continue
        g_roots = [r for r in range(ell) if (r * r - M_PARAM) % ell == 0]
        f_roots = [r for r in range(ell) if ((r * r - 4) ** 2 + 1) % ell == 0]
        for side, r_roots in ((0, g_roots), (1, f_roots)):
            if not r_roots:
                continue
            wl, rl = w_roots[0], r_roots[0]
            # Construct alpha = a + bX divisible by (ell, w - wl, X - rl): pick b=(1,2,3), a0 = -(b(wl)*rl) mod ell
            tb = (1, 2, 3)
            bv = (tb[0] + tb[1] * wl + tb[2] * wl * wl) % ell
            ta = ((-bv * rl) % ell, 0, 0)
            phi_a = sigma_k3(ta)
            phi_b = tuple(-v for v in sigma_k3(tb))
            wl_inv = ((wl * wl - 2) ** 2 - 2) % ell  # sigma^{-1}(wl) = sigma^2(wl)
            rl_inv = (-rl) % ell
            pav = (phi_a[0] + phi_a[1] * wl_inv + phi_a[2] * wl_inv * wl_inv) % ell
            pbv = (phi_b[0] + phi_b[1] * wl_inv + phi_b[2] * wl_inv * wl_inv) % ell
            assert (pav + pbv * rl_inv) % ell == 0, "Phi(I) did not divide Phi(a+bX)"
            k1, j1 = canon_orbit_c6(side, ell, wl, rl)
            k2, j2 = canon_orbit_c6(side, ell, wl_inv, rl_inv)
            assert k1 == k2, "Phi(I) landed in different C_6 orbit"
            assert j2 == (j1 + 1) % 6, f"C_6 direction mismatch: j1={j1}, j2={j2}"
            checked_c6 += 1
    assert checked_c6 >= 6, f"expected >=6 C_6 direction checks, got {checked_c6}"
    print(f"[PASS] MNT6-124 curve, Tate pairing bilinearity in F_{{p^6}}^*, C_6 invariance & direction ({checked_c6} ideals) verified!")
    print(f"       Frobenius: w^p == sigma^{frob_c3}(w), X^p == -X, omega_6 = p mod R = {hex(OMEGA6)}")


if __name__ == "__main__":
    selftest()
