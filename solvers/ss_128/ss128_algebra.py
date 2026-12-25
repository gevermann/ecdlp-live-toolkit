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


def ec_mul(k, pt):
    acc = None
    cur = pt
    k %= N
    while k > 0:
        if k & 1:
            acc = ec_add(acc, cur)
        cur = ec_add(cur, cur)
        k >>= 1
    return acc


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


def tate_pairing(p_pt, q_pt2=None):
    """Compute reduced Tate pairing e_N(P, phi(G)) in T_2(F_p) <= F_{p^2}^*."""
    if p_pt is None:
        return FP2_ONE
    if q_pt2 is None:
        q_pt2 = distort((GX, GY))
    qx2, qy2 = q_pt2
    t_pt = p_pt
    f_num = FP2_ONE
    f_den = FP2_ONE
    bits = bin(N)[3:]  # skip '0b1'
    for bit in bits:
        # Doubling step at T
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
            # Addition step T + P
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
    return fp2_pow(raw, FINAL_EXP)


# ---------------- T_2(F_p) compression & 2D Lagrange-Gauss lift ----------------
def t2_compress(z):
    """Map z = u + v*i in T_2(F_p) (u^2 + v^2 == 1 mod P, z != -1) to c = (u + 1)/v mod P.
    Satisfies z == (c + i) / (c - i) in F_{p^2}. Returns None if v == 0."""
    u, v = z[0] % P, z[1] % P
    if v == 0:
        return None
    return ((u + 1) * pow(v, -1, P)) % P


def gauss_lift_t2(c: int):
    """2D Lagrange-Gauss reduction of the lattice {(a, b) in Z^2 : a == b*c (mod P)}.

    Returns shortest nonzero (a, b) with a == b*c (mod P) and |a|, |b| ~ sqrt(P) (~2^64).
    """
    u = (P, 0)
    v = (c % P, 1)
    nu = u[0] * u[0] + u[1] * u[1]
    nv = v[0] * v[0] + v[1] * v[1]
    while nv > nu:
        u, v = v, u
        nu, nv = nv, nu
    while True:
        dot = u[0] * v[0] + u[1] * v[1]
        # Nearest integer round(dot / nv)
        q = (2 * dot + nv) // (2 * nv) if dot >= 0 else -((2 * (-dot) + nv) // (2 * nv))
        if q == 0:
            break
        u = (u[0] - q * v[0], u[1] - q * v[1])
        nu = u[0] * u[0] + u[1] * u[1]
        if nu >= nv:
            break
        u, v = v, u
        nu, nv = nv, nu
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
