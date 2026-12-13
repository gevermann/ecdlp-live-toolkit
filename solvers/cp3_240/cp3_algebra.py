#!/usr/bin/env python3
"""Clean-room MIT algebra and Tate pairing in F_{p^3}^* for CP3-240 (Cocks-Pinch k=3, 720-bit GT).

Curve:
  E / F_p : y^2 = x^3 - 35*x + 98   (CM D=7, p = 240 bits, n = 118 bits, k = 3)
  F_{p^3} = F_p[w] / (w^3 - beta)   (since p == 2 mod 3, wait: if p == 2 mod 3, x^3 - beta is NOT
  always irreducible; use an irreducible cubic w^3 + c1*w + c0 mod p!)
"""
import sys

P = 0xBACA1639F4241C52B76306849F4C38F5FDC91C3CA837DE60C77B984CE283
A = 0xBACA1639F4241C52B76306849F4C38F5FDC91C3CA837DE60C77B984CE260  # -35 mod P
B = 0x62  # 98
R = 0x2F785D58139BA7A7DA292704123D69
H_COF = 0x3EF543E4F5D9F4197DD10D3E3D2C218
GX = 0xACC83D8FC322DF37F2ED02576A3C04C0A00BC8E343A9F371D1AC982EC78E
GY = 0xB257E05E4F87387B8AC1F9F91605C4F4C1D89D87D2382263B1C64304793

E_FIN = (P**3 - 1) // R
assert (P**3 - 1) % R == 0
assert (P - 1) % R != 0


def _poly_mul(a, b, mod):
    r = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            r[i + j] = (r[i + j] + x * y) % mod
    return r


def _poly_mod(a, m, mod):
    a = list(a)
    inv = pow(m[-1], -1, mod)
    while len(a) >= len(m):
        c = (a[-1] * inv) % mod
        off = len(a) - len(m)
        for i in range(len(m)):
            a[off + i] = (a[off + i] - c * m[i]) % mod
        while a and a[-1] == 0:
            a.pop()
    return a or [0]


def _poly_powmod(base, exp, m, mod):
    res = [1]
    b = _poly_mod(base, m, mod)
    while exp:
        if exp & 1:
            res = _poly_mod(_poly_mul(res, b, mod), m, mod)
        b = _poly_mod(_poly_mul(b, b, mod), m, mod)
        exp >>= 1
    return res


def _poly_gcd(a, b, mod):
    while any(b):
        a, b = b, _poly_mod(a, b, mod)
    return a


def _find_irred_cubic():
    for c0 in range(1, 50):
        for c1 in range(1, 10):
            h = [c0, c1, 0, 1]  # w^3 + c1*w + c0
            wp = _poly_powmod([0, 1], P, h, P)
            if len(wp) < 2:
                wp += [0] * (2 - len(wp))
            wp[1] = (wp[1] - 1) % P
            if len(_poly_gcd(h, wp, P)) == 1:
                return (c0, c1)
    raise RuntimeError("no irreducible cubic found")


# Deterministic irreducible cubic: w^3 + C1*w + C0 = 0 over F_p
C0, C1 = _find_irred_cubic()


def fp3_add(a, b):
    return ((a[0] + b[0]) % P, (a[1] + b[1]) % P, (a[2] + b[2]) % P)


def fp3_sub(a, b):
    return ((a[0] - b[0]) % P, (a[1] - b[1]) % P, (a[2] - b[2]) % P)


def fp3_scale(a, s):
    s %= P
    return ((a[0] * s) % P, (a[1] * s) % P, (a[2] * s) % P)


def fp3_mul(a, b):
    # w^3 = -C1*w - C0,  w^4 = -C1*w^2 - C0*w
    a0, a1, a2 = a
    b0, b1, b2 = b
    c0 = a0 * b0
    c1 = a0 * b1 + a1 * b0
    c2 = a0 * b2 + a1 * b1 + a2 * b0
    c3 = a1 * b2 + a2 * b1
    c4 = a2 * b2
    return (
        (c0 - C0 * c3) % P,
        (c1 - C1 * c3 - C0 * c4) % P,
        (c2 - C1 * c4) % P,
    )


def fp3_sq(a):
    return fp3_mul(a, a)


def fp3_inv(a):
    # Invert a(w) in F_p[w]/(w^3 + C1*w + C0) via multiplication matrix cofactors
    a0, a1, a2 = a
    m00, m01, m02 = a0, a1, a2
    m10, m11, m12 = (-C0 * a2) % P, (a0 - C1 * a2) % P, a1
    m20, m21, m22 = (-C0 * a1) % P, (-C0 * a2 - C1 * a1) % P, (a0 - C1 * a2) % P
    c0 = (m11 * m22 - m12 * m21) % P
    c1 = (m12 * m20 - m10 * m22) % P
    c2 = (m10 * m21 - m11 * m20) % P
    det = (m00 * c0 + m01 * c1 + m02 * c2) % P
    inv_d = pow(det, -1, P)
    r0 = (m11 * m22 - m12 * m21) % P
    r1 = (m02 * m21 - m01 * m22) % P
    r2 = (m01 * m12 - m02 * m11) % P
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


def fp3_sqrt(a):
    # Since P == 3 mod 4, P^3 == 3 mod 4! So sqrt(a) = a^((P^3 + 1)//4) in ONE powering!
    r = fp3_pow(a, (P**3 + 1) // 4)
    if fp3_sq(r) == a:
        return r
    return None


def ec_add(P1, P2):
    if P1 is None:
        return P2
    if P2 is None:
        return P1
    x1, y1 = P1
    x2, y2 = P2
    if x1 == x2:
        if (y1 + y2) % P == 0:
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


def find_fp3_point():
    """Find a deterministic point T in E(F_{p^3}) \ E(F_p)."""
    for c1 in range(1, 50):
        xt = (1, c1, 0)
        rhs = fp3_add(fp3_add(fp3_mul(fp3_sq(xt), xt), fp3_scale(xt, A)), (B, 0, 0))
        yt = fp3_sqrt(rhs)
        if yt is not None:
            return (xt, yt)
    raise RuntimeError("no F_{p^3} point found")


def tate_pairing(P_pt, T_pt):
    """Reduced Tate pairing e_R(P, T) in G_T <= F_{p^3}^* (odd k=3 requires vertical denominators)."""
    if P_pt is None:
        return (1, 0, 0)
    xt, yt = T_pt
    fn = (1, 0, 0)
    fd = (1, 0, 0)
    S = P_pt
    for bit in bin(R)[3:]:
        xS, yS = S
        lam = (3 * xS * xS + A) * pow(2 * yS, -1, P) % P
        line = fp3_sub(fp3_sub(yt, (yS, 0, 0)), fp3_scale(fp3_sub(xt, (xS, 0, 0)), lam))
        S2 = ec_add(S, S)
        fn = fp3_mul(fp3_sq(fn), line)
        fd = fp3_sq(fd)
        if S2 is not None:
            fd = fp3_mul(fd, fp3_sub(xt, (S2[0], 0, 0)))
        S = S2
        if bit == "1" and S is not None:
            x1, y1 = S
            x2, y2 = P_pt
            if x1 == x2 and (y1 + y2) % P == 0:
                fn = fp3_mul(fn, fp3_sub(xt, (x1, 0, 0)))
                S = None
            else:
                lam = (y2 - y1) * pow(x2 - x1, -1, P) % P
                line = fp3_sub(fp3_sub(yt, (y1, 0, 0)), fp3_scale(fp3_sub(xt, (x1, 0, 0)), lam))
                S3 = ec_add(S, P_pt)
                fn = fp3_mul(fn, line)
                if S3 is not None:
                    fd = fp3_mul(fd, fp3_sub(xt, (S3[0], 0, 0)))
                S = S3
    return fp3_pow(fp3_mul(fn, fp3_inv(fd)), E_FIN)


def selftest():
    assert P % 4 == 3
    assert (GY * GY - (GX**3 + A * GX + B)) % P == 0, "G not on CP3-240"
    assert ec_mul(R, (GX, GY)) is None, "R*G != O"
    T = find_fp3_point()
    g1 = tate_pairing((GX, GY), T)
    assert g1 != (1, 0, 0), "degenerate pairing"
    assert fp3_pow(g1, R) == (1, 0, 0), "g1^R != 1"
    k = 0x123456789ABCDEF123456789ABCDE % R
    gk = tate_pairing(ec_mul(k, (GX, GY)), T)
    assert fp3_pow(g1, k) == gk, "Tate pairing bilinearity FAILED!"
    print(f"[PASS] CP3-240 curve + Tate pairing bilinearity in F_{{p^3}}^* (w^3 + {C1}*w + {C0}) verified!")


if __name__ == "__main__":
    selftest()
