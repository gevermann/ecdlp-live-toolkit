#!/usr/bin/env python3
"""Algebra for ss-128 (supersingular k=2, y^2 = x^3 + x over 128-bit F_p, p == 3 mod 4).

Provides:
  - F_p and F_{p^2} = F_p[i]/(i^2 + 1) arithmetic
  - Curve E(F_p) arithmetic and distortion map phi(x, y) = (-x, i*y)
  - Exact Tate pairing e_N(P, phi(G)) with final exponentiation (p^2 - 1)/N = 4*(p - 1)
  - T_2(F_p) torus compression z = (c + i)/(c - i)
  - 2D Lagrange-Gauss lattice reduction finding shortest (a, b) with a == b*c (mod p)
"""

# Exact parameters from https://ecdlp.live/api/curve/ss-128
P = 0x91e871f6ce770231df3fcc62d6ef8a9b
A = 1
B = 0
N = 0x247a1c7db39dc08c77cff318b5bbe2a7
H = 4
GX = 0xb
GY = 0x144770100b24a018c5569eb310504222
FINAL_EXP = (P * P - 1) // N  # == 4 * (P - 1)

FP2_ZERO = (0, 0)
FP2_ONE = (1, 0)


# ---------------- F_{p^2} = F_p[i]/(i^2 + 1) ----------------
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
    return (((a0 - a1) * (a0 + a1)) % P, (2 * a0 * a1) % P)


def fp2_conj(a):
    return (a[0] % P, (-a[1]) % P)


def fp2_inv(a):
    a0, a1 = a
    norm = (a0 * a0 + a1 * a1) % P
    if norm == 0:
        raise ZeroDivisionError("fp2_inv(0)")
    inv_n = pow(norm, -1, P)
    return ((a0 * inv_n) % P, (-a1 * inv_n) % P)


def fp2_pow(a, e):
    res = FP2_ONE
    b = a
    while e > 0:
        if e & 1:
            res = fp2_mul(res, b)
        b = fp2_sqr(b)
        e >>= 1
    return res


# ---------------- Elliptic curve E(F_p): y^2 = x^3 + x ----------------
def ec_is_on_curve(pt):
    if pt is None:
        return True
    x, y = pt
    if not (0 <= x < P and 0 <= y < P):
        return False
    return (y * y - (x * x * x + A * x + B)) % P == 0


def ec_add(p1, p2):
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % P == 0:
            return None
        lam = ((3 * x1 * x1 + A) * pow(2 * y1, -1, P)) % P
    else:
        lam = ((y2 - y1) * pow(x2 - x1, -1, P)) % P
    x3 = (lam * lam - x1 - x2) % P
    return (x3, (lam * (x1 - x3) - y1) % P)


def _ec_jdouble(pt):
    if pt is None:
        return None
    x, y, z = pt
    if y == 0 or z == 0:
        return None
    yy = (y * y) % P
    zz = (z * z) % P
    s = (4 * x * yy) % P
    m = (3 * x * x + A * zz * zz) % P
    x3 = (m * m - 2 * s) % P
    y3 = (m * (s - x3) - 8 * yy * yy) % P
    z3 = (2 * y * z) % P
    return (x3, y3, z3)


def _ec_jadd(p1, p2):
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1, z1 = p1
    x2, y2, z2 = p2
    z1z1 = (z1 * z1) % P
    z2z2 = (z2 * z2) % P
    u1 = (x1 * z2z2) % P
    u2 = (x2 * z1z1) % P
    s1 = (y1 * z2 * z2z2) % P
    s2 = (y2 * z1 * z1z1) % P
    if u1 == u2:
        if s1 != s2:
            return None
        return _ec_jdouble(p1)
    h = (u2 - u1) % P
    r = (s2 - s1) % P
    hh = (h * h) % P
    hhh = (h * hh) % P
    v = (u1 * hh) % P
    x3 = (r * r - hhh - 2 * v) % P
    y3 = (r * (v - x3) - s1 * hhh) % P
    z3 = (h * z1 * z2) % P
    return (x3, y3, z3)


def ec_mul(k, pt):
    if pt is None:
        return None
    k %= N
    if k == 0:
        return None
    acc = None
    cur = (pt[0] % P, pt[1] % P, 1)
    while k > 0:
        if k & 1:
            acc = _ec_jadd(acc, cur)
        k >>= 1
        if k:
            cur = _ec_jdouble(cur)
    if acc is None:
        return None
    zi = pow(acc[2], -1, P)
    zi2 = (zi * zi) % P
    return ((acc[0] * zi2) % P, (acc[1] * zi2 * zi) % P)


def ec_in_subgroup(pt):
    """Return True iff pt is an affine point on E(F_p) of exact prime order N."""
    if pt is None or not ec_is_on_curve(pt):
        return False
    return ec_add(ec_mul(N - 1, pt), pt) is None


def distort(pt):
    """Distortion map phi(x, y) = (-x, i*y) into E(F_{p^2})."""
    x, y = pt
    return (((-x) % P, 0), (0, y % P))


# ---------------- Tate pairing e_N(P, Q2) in G_T <= F_{p^2}^* ----------------
def _line_eval_fp2(x1, y1, lam, qx2, qy2):
    """Evaluate y_Q - y1 - lam*(x_Q - x1) for P1=(x1, y1) in E(F_p) and Q=(qx2, qy2) in E(F_{p^2})."""
    # qy2 - (y1, 0) - lam*(qx2 - (x1, 0))
    dx = ((qx2[0] - x1) % P, qx2[1])
    t = ((lam * dx[0]) % P, (lam * dx[1]) % P)
    return ((qy2[0] - y1 - t[0]) % P, (qy2[1] - t[1]) % P)


def _final_exp_frobenius(f):
    """Compute f^(4*(P-1)) = (conj(f)/f)^4 in F_{p^2}^* using 1 F_p inversion."""
    f0, f1 = f
    f0_2 = (f0 * f0) % P
    f1_2 = (f1 * f1) % P
    norm = (f0_2 + f1_2) % P
    if norm == 0:
        return FP2_ONE
    inv_n = pow(norm, -1, P)
    u = (((f0_2 - f1_2) * inv_n) % P, ((-2 * f0 * f1) * inv_n) % P)
    u = fp2_sqr(u)
    return fp2_sqr(u)


def tate_pairing(p_pt, q_pt2=None):
    """Compute reduced Tate pairing e_N(P, phi(G)) in T_2(F_p) <= F_{p^2}^*.

    Uses Jacobian coordinates with denominator elimination and Frobenius final exp
    whenever qx2 lies in F_p (true for all distorted points phi(G) = (-Gx, i*Gy)).
    """
    if p_pt is None:
        return FP2_ONE
    if q_pt2 is None:
        q_pt2 = distort((GX, GY))
    qx2, qy2 = q_pt2
    if qx2[1] == 0:
        px, py = p_pt[0] % P, p_pt[1] % P
        qx0 = qx2[0] % P
        qy0, qy1 = qy2[0] % P, qy2[1] % P
        tx, ty, tz = px, py, 1
        t_inf = False
        f = FP2_ONE
        for bit in bin(N)[3:]:
            f = fp2_sqr(f)
            if not t_inf:
                if ty == 0:
                    t_inf = True
                else:
                    yy = (ty * ty) % P
                    zz = (tz * tz) % P
                    s = (4 * tx * yy) % P
                    m = (3 * tx * tx + A * zz * zz) % P
                    x3 = (m * m - 2 * s) % P
                    y3 = (m * (s - x3) - 8 * yy * yy) % P
                    z3 = (2 * ty * tz) % P
                    z3_zz = (z3 * zz) % P
                    lr = (z3_zz * qy0 - 2 * yy - m * (zz * qx0 - tx)) % P
                    li = (z3_zz * qy1) % P
                    f = fp2_mul(f, (lr, li))
                    tx, ty, tz = x3, y3, z3
            if bit == "1":
                if t_inf:
                    tx, ty, tz = px, py, 1
                    t_inf = False
                    continue
                zz = (tz * tz) % P
                zzz = (zz * tz) % P
                u2 = (px * zz) % P
                s2 = (py * zzz) % P
                h = (u2 - tx) % P
                r = (s2 - ty) % P
                if h == 0:
                    if r == 0:
                        if ty == 0:
                            t_inf = True
                        else:
                            yy = (ty * ty) % P
                            s = (4 * tx * yy) % P
                            m = (3 * tx * tx + A * zz * zz) % P
                            x3 = (m * m - 2 * s) % P
                            y3 = (m * (s - x3) - 8 * yy * yy) % P
                            z3 = (2 * ty * tz) % P
                            z3_zz = (z3 * zz) % P
                            lr = (z3_zz * qy0 - 2 * yy - m * (zz * qx0 - tx)) % P
                            li = (z3_zz * qy1) % P
                            f = fp2_mul(f, (lr, li))
                            tx, ty, tz = x3, y3, z3
                    else:
                        t_inf = True
                else:
                    hh = (h * h) % P
                    hhh = (h * hh) % P
                    v = (tx * hh) % P
                    x3 = (r * r - hhh - 2 * v) % P
                    y3 = (r * (v - x3) - ty * hhh) % P
                    z3 = (tz * h) % P
                    lr = (z3 * (qy0 - py) - r * (qx0 - px)) % P
                    li = (z3 * qy1) % P
                    f = fp2_mul(f, (lr, li))
                    tx, ty, tz = x3, y3, z3
        return _final_exp_frobenius(f)

    # General fallback when qx2 not in F_p
    t_pt = p_pt
    f_num = FP2_ONE
    f_den = FP2_ONE
    bits = bin(N)[3:]
    for bit in bits:
        if t_pt is None:
            f_num = fp2_sqr(f_num)
            f_den = fp2_sqr(f_den)
        else:
            x1, y1 = t_pt
            if y1 % P == 0:
                f_num = fp2_mul(fp2_sqr(f_num), ((qx2[0] - x1) % P, qx2[1]))
                f_den = fp2_sqr(f_den)
                t_pt = None
            else:
                lam = ((3 * x1 * x1 + A) * pow(2 * y1, -1, P)) % P
                x3 = (lam * lam - 2 * x1) % P
                y3 = (lam * (x1 - x3) - y1) % P
                f_num = fp2_mul(fp2_sqr(f_num), _line_eval_fp2(x1, y1, lam, qx2, qy2))
                f_den = fp2_mul(fp2_sqr(f_den), ((qx2[0] - x3) % P, qx2[1]))
                t_pt = (x3, y3)
        if bit == "1":
            if t_pt is None:
                t_pt = p_pt
                continue
            px, py = p_pt
            if t_pt[0] == px:
                if (t_pt[1] + py) % P == 0:
                    f_num = fp2_mul(f_num, ((qx2[0] - px) % P, qx2[1]))
                    t_pt = None
                    continue
                lam = ((3 * px * px + A) * pow(2 * py, -1, P)) % P
            else:
                lam = ((py - t_pt[1]) * pow(px - t_pt[0], -1, P)) % P
            x3 = (lam * lam - t_pt[0] - px) % P
            y3 = (lam * (t_pt[0] - x3) - t_pt[1]) % P
            f_num = fp2_mul(f_num, _line_eval_fp2(t_pt[0], t_pt[1], lam, qx2, qy2))
            f_den = fp2_mul(f_den, ((qx2[0] - x3) % P, qx2[1]))
            t_pt = (x3, y3)
    raw = fp2_mul(f_num, fp2_inv(f_den))
    return _final_exp_frobenius(raw)


# ---------------- T_2(F_p) compression & 2D Lagrange-Gauss lift ----------------
def t2_compress(z):
    """Map z = u + v*i in T_2(F_p) (u^2 + v^2 == 1 mod P, z != -1) to c = (u + 1)/v mod P.
    Satisfies z == (c + i) / (c - i) in F_{p^2}. Returns None if v == 0."""
    u, v = z[0] % P, z[1] % P
    if v == 0:
        return None
    return ((u + 1) * pow(v, -1, P)) % P


def t2_compress_batch(zs):
    """Montgomery batch-inverted t2_compress over a sequence of T_2(F_p) elements."""
    n = len(zs)
    out = [None] * n
    nz_idx = []
    prefs = []
    acc = 1
    for i, z in enumerate(zs):
        v = z[1] % P
        if v == 0:
            continue
        nz_idx.append(i)
        prefs.append(acc)
        acc = (acc * v) % P
    if not nz_idx:
        return out
    inv = pow(acc, -1, P)
    for k in range(len(nz_idx) - 1, -1, -1):
        idx = nz_idx[k]
        u, v = zs[idx][0] % P, zs[idx][1] % P
        vi = (inv * prefs[k]) % P
        inv = (inv * v) % P
        out[idx] = ((u + 1) * vi) % P
    return out


_HALF_EEA_LIM = 1 << ((P.bit_length() + 1) >> 1)


def gauss_lift_t2_basis(c: int):
    """Half-EEA + 0-2 Gauss polish returning reduced basis (v, u) with ||v|| <= ||u||
    of {(a, b) in Z^2 : a == b*c (mod P)}."""
    r0, r1 = P, c % P
    t0, t1 = 0, 1
    lim = _HALF_EEA_LIM
    while r1 > lim:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        t0, t1 = t1, t0 - q * t1
    u = (r0, t0)
    v = (r1, t1)
    nu = u[0] * u[0] + u[1] * u[1]
    nv = v[0] * v[0] + v[1] * v[1]
    if nv > nu:
        u, v = v, u
        nu, nv = nv, nu
    while True:
        dot = u[0] * v[0] + u[1] * v[1]
        q = (2 * dot + nv) // (2 * nv) if dot >= 0 else -((2 * (-dot) + nv) // (2 * nv))
        if q == 0:
            break
        u = (u[0] - q * v[0], u[1] - q * v[1])
        nu = u[0] * u[0] + u[1] * u[1]
        if nu >= nv:
            break
        u, v = v, u
        nu, nv = nv, nu
    return v, u


def gauss_lift_t2(c: int):
    """Return shortest nonzero (a, b) with a == b*c (mod P) and |a|, |b| ~ sqrt(P) (~2^64)."""
    v, _u = gauss_lift_t2_basis(c)
    return v


def norm_qi(a: int, b: int) -> int:
    """Norm of a + b*i in Z[i]."""
    return a * a + b * b


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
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
            break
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


def selftest():
    assert P % 4 == 3 and is_prime(P), "P invalid"
    assert is_prime(N), "N not prime"
    assert P + 1 == H * N, "P + 1 != H * N"
    assert ec_is_on_curve((GX, GY)), "G not on curve"
    assert ec_mul(N, (GX, GY)) is None, "N*G != O"
    phi_g = distort((GX, GY))
    g_t = tate_pairing((GX, GY), phi_g)
    assert g_t != FP2_ONE and fp2_pow(g_t, N) == FP2_ONE, "g_T order check failed"
    assert ec_in_subgroup((GX, GY)), "G not in prime subgroup"
    assert not ec_is_on_curve((GX + P, GY)), "unreduced x >= P must fail ec_is_on_curve"
    assert not ec_in_subgroup((GX + P, GY)), "unreduced x >= P must fail ec_in_subgroup"
    assert not ec_in_subgroup((0, 0)), "2-torsion (0,0) must not be in subgroup"
    assert tate_pairing((0, 0), phi_g) == FP2_ONE, "tate_pairing((0,0)) must not fail"
    k = 0x123456789ABCDEF % N
    q_pt = ec_mul(k, (GX, GY))
    q_t = tate_pairing(q_pt, phi_g)
    assert q_t == fp2_pow(g_t, k), "Tate pairing bilinearity failed!"
    c = t2_compress(q_t)
    assert c is not None
    # Verify (c + i)/(c - i) == q_t
    assert fp2_mul((c, 1), fp2_inv((c, P - 1))) == q_t, "T_2 compression check failed!"
    a, b = gauss_lift_t2(c)
    assert (a - b * c) % P == 0 and (a, b) != (0, 0), "2D Gauss lift congruence failed!"
    assert fp2_mul((a % P, b % P), fp2_inv((a % P, (-b) % P))) == q_t, "2D Gauss lift ratio failed!"
    print(f"[PASS] SS-128 algebra verified: p={P.bit_length()}b, n={N.bit_length()}b, Tate bilinearity OK")
    print(f"       2D Gauss lift: |a|={abs(a).bit_length()}b |b|={abs(b).bit_length()}b norm={norm_qi(a,b).bit_length()}b")


if __name__ == "__main__":
    selftest()
