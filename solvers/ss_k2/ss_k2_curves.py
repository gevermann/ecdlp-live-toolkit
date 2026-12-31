#!/usr/bin/env python3
"""Exact curve registry, Tate pairing, T_2(F_p) lift, and ECDSA signing for ecdlp.live ss-k2 curves.

Covers all broken supersingular k=2 curves on ecdlp.live (y^2 = x^3 + x, p == 3 mod 4, p + 1 == 4*n):
  - Warmup/test: ss-36, ss-52, ss-68 (note: ss-68 has cofactor h=216)
  - Targets:     ss-128, ss-192, ss-224, ss-256, ss-320

Zero external dependencies (pure Python 3.9+ stdlib).
"""
from __future__ import annotations

import hashlib
import secrets
from typing import Dict, Optional, Tuple

Point = Optional[Tuple[int, int]]
Fp2 = Tuple[int, int]

# Exact parameters verified against https://ecdlp.live/api/curve/<id>
CURVES: Dict[str, dict] = {
    "ss-36": dict(
        p=2**38 - 3213, a=1, b=0, n=0xFFFFFFCDD, h=4,
        G=(5, 0x12EF4E02F8), coord_bytes=5,
    ),
    "ss-52": dict(
        p=2**54 - 1341, a=1, b=0, n=0xFFFFFFFFFFEB1, h=4,
        G=(6, 0x12BD3AD70C8A42), coord_bytes=7,
    ),
    "ss-68": dict(
        p=0xC9A5EB21BF1AD0167, a=1, b=0, n=0xEEFD8873D903557, h=216,
        G=(0x19, 0x5FF68A210BAB86A18), coord_bytes=8,
    ),
    "ss-128": dict(
        p=0x91E871F6CE770231DF3FCC62D6EF8A9B, a=1, b=0,
        n=0x247A1C7DB39DC08C77CFF318B5BBE2A7, h=4,
        G=(0xB, 0x144770100B24A018C5569EB310504222), coord_bytes=16,
    ),
    "ss-192": dict(
        p=0xA51058BCD34160FC58257CBB0A1D6CAA51175124E9FB106B, a=1, b=0,
        n=0x2944162F34D0583F16095F2EC2875B2A9445D4493A7EC41B, h=4,
        G=(0xA, 0x1166767A3F18F3918C41770A3011B094E97AD0FBD9BB6BAE), coord_bytes=24,
    ),
    "ss-224": dict(
        p=0xB58D5EB90AE6AE40242A7206F06E0FC53ED251897CA7A10C8A91A81B, a=1, b=0,
        n=0x2D6357AE42B9AB90090A9C81BC1B83F14FB494625F29E84322A46A07, h=4,
        G=(0x5, 0x5161DAF40DE37B5BB1827FAA1C7FFFD6A9BAB585AD352E172D33E5F3), coord_bytes=28,
    ),
    "ss-256": dict(
        p=0xAF3284467EAE6496FAFDF4D5083DD823803C95D4BE09905C5002CFD9E54D458B, a=1, b=0,
        n=0x2BCCA1119FAB9925BEBF7D35420F7608E00F25752F8264171400B3F679535163, h=4,
        G=(0x5, 0x64929DDD8AAD8DB897B103B93D1CE2142F4D012A7DBAFA78D193B0728D79DF3E), coord_bytes=32,
    ),
    "ss-320": dict(
        p=0xE2AF2849C7F34136BC504EE7C6DF83C25199BC51672EF7E662E8A69D24194C40FFA0EB2FAA743DF3, a=1, b=0,
        n=0x38ABCA1271FCD04DAF1413B9F1B7E0F094666F1459CBBDF998BA29A7490653103FE83ACBEA9D0F7D, h=4,
        G=(0x6, 0x5AF0F2681583B15FFDB56EF4A3AFF97C00702E698634CC9CAA05C19026C34DF4BDCA77AE3FAB4676), coord_bytes=40,
    ),
}

TARGET_CURVES = ("ss-128", "ss-192", "ss-224", "ss-256", "ss-320")


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    for q in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43):
        if n == q:
            return True
        if n % q == 0:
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


class SsK2Curve:
    """Supersingular k=2 curve y^2 = x^3 + x over F_p (p == 3 mod 4), F_{p^2} = F_p[t]/(t^2 + 1)."""

    def __init__(self, cid: str):
        if cid not in CURVES:
            raise KeyError(f"unknown ss-k2 curve: {cid}")
        spec = CURVES[cid]
        self.id = cid
        self.p: int = spec["p"]
        self.a: int = spec["a"]
        self.b: int = spec["b"]
        self.n: int = spec["n"]
        self.h: int = spec["h"]
        self.G: Tuple[int, int] = spec["G"]
        self.coord_bytes: int = spec["coord_bytes"]
        self.final_exp: int = (self.p * self.p - 1) // self.n
        self._phi_G = self.distort(self.G)

    # ---- F_{p^2} = F_p[t]/(t^2 + 1) ----
    def fp2_mul(self, u: Fp2, v: Fp2) -> Fp2:
        p = self.p
        return ((u[0] * v[0] - u[1] * v[1]) % p, (u[0] * v[1] + u[1] * v[0]) % p)

    def fp2_sqr(self, u: Fp2) -> Fp2:
        p = self.p
        return (((u[0] - u[1]) * (u[0] + u[1])) % p, (2 * u[0] * u[1]) % p)

    def fp2_inv(self, u: Fp2) -> Fp2:
        p = self.p
        norm = (u[0] * u[0] + u[1] * u[1]) % p
        if norm == 0:
            raise ZeroDivisionError("fp2_inv(0)")
        inv_n = pow(norm, -1, p)
        return ((u[0] * inv_n) % p, (-u[1] * inv_n) % p)

    def fp2_pow(self, u: Fp2, e: int) -> Fp2:
        res: Fp2 = (1, 0)
        b = u
        while e > 0:
            if e & 1:
                res = self.fp2_mul(res, b)
            b = self.fp2_sqr(b)
            e >>= 1
        return res

    # ---- E(F_p) ----
    def on_curve(self, pt: Point) -> bool:
        if pt is None:
            return True
        p = self.p
        x, y = pt
        if not (0 <= x < p and 0 <= y < p):
            return False
        return (y * y - (x * x * x + self.a * x + self.b)) % p == 0

    def ec_add(self, p1: Point, p2: Point) -> Point:
        if p1 is None:
            return p2
        if p2 is None:
            return p1
        p = self.p
        x1, y1 = p1
        x2, y2 = p2
        if x1 == x2:
            if (y1 + y2) % p == 0:
                return None
            lam = ((3 * x1 * x1 + self.a) * pow(2 * y1, -1, p)) % p
        else:
            lam = ((y2 - y1) * pow(x2 - x1, -1, p)) % p
        x3 = (lam * lam - x1 - x2) % p
        return (x3, (lam * (x1 - x3) - y1) % p)

    def _ec_jdouble(self, pt):
        if pt is None:
            return None
        p = self.p
        x, y, z = pt
        if y == 0 or z == 0:
            return None
        yy = (y * y) % p
        zz = (z * z) % p
        s = (4 * x * yy) % p
        m = (3 * x * x + self.a * zz * zz) % p
        x3 = (m * m - 2 * s) % p
        y3 = (m * (s - x3) - 8 * yy * yy) % p
        z3 = (2 * y * z) % p
        return (x3, y3, z3)

    def _ec_jadd(self, p1, p2):
        if p1 is None:
            return p2
        if p2 is None:
            return p1
        p = self.p
        x1, y1, z1 = p1
        x2, y2, z2 = p2
        z1z1 = (z1 * z1) % p
        z2z2 = (z2 * z2) % p
        u1 = (x1 * z2z2) % p
        u2 = (x2 * z1z1) % p
        s1 = (y1 * z2 * z2z2) % p
        s2 = (y2 * z1 * z1z1) % p
        if u1 == u2:
            if s1 != s2:
                return None
            return self._ec_jdouble(p1)
        h = (u2 - u1) % p
        r = (s2 - s1) % p
        hh = (h * h) % p
        hhh = (h * hh) % p
        v = (u1 * hh) % p
        x3 = (r * r - hhh - 2 * v) % p
        y3 = (r * (v - x3) - s1 * hhh) % p
        z3 = (h * z1 * z2) % p
        return (x3, y3, z3)

    def ec_mul(self, k: int, pt: Point) -> Point:
        if pt is None:
            return None
        k %= self.n
        if k == 0:
            return None
        p = self.p
        acc = None
        cur = (pt[0] % p, pt[1] % p, 1)
        while k > 0:
            if k & 1:
                acc = self._ec_jadd(acc, cur)
            k >>= 1
            if k:
                cur = self._ec_jdouble(cur)
        if acc is None:
            return None
        zi = pow(acc[2], -1, p)
        zi2 = (zi * zi) % p
        return ((acc[0] * zi2) % p, (acc[1] * zi2 * zi) % p)

    def in_subgroup(self, pt: Point) -> bool:
        """Return True iff pt is an affine point on E(F_p) of exact prime order n."""
        if pt is None or not self.on_curve(pt):
            return False
        return self.ec_add(self.ec_mul(self.n - 1, pt), pt) is None

    def distort(self, pt: Tuple[int, int]) -> Tuple[Fp2, Fp2]:
        p = self.p
        return (((-pt[0]) % p, 0), (0, pt[1] % p))

    # ---- Reduced Tate pairing e_n(P, phi(G)) ----
    def _line_eval(self, x1: int, y1: int, lam: int, qx2: Fp2, qy2: Fp2) -> Fp2:
        p = self.p
        dx0 = (qx2[0] - x1) % p
        dx1 = qx2[1]
        return ((qy2[0] - y1 - lam * dx0) % p, (qy2[1] - lam * dx1) % p)

    def _final_exp_frobenius(self, f: Fp2) -> Fp2:
        p = self.p
        f0, f1 = f
        f0_2 = (f0 * f0) % p
        f1_2 = (f1 * f1) % p
        norm = (f0_2 + f1_2) % p
        if norm == 0:
            return (1, 0)
        inv_n = pow(norm, -1, p)
        u: Fp2 = (((f0_2 - f1_2) * inv_n) % p, ((-2 * f0 * f1) * inv_n) % p)
        if self.h == 4:
            u = self.fp2_sqr(u)
            return self.fp2_sqr(u)
        return self.fp2_pow(u, self.h)

    def tate_pairing(self, p_pt: Point, q_pt2: Optional[Tuple[Fp2, Fp2]] = None) -> Fp2:
        if p_pt is None:
            return (1, 0)
        if q_pt2 is None:
            q_pt2 = self._phi_G
        p = self.p
        qx2, qy2 = q_pt2
        if qx2[1] == 0:
            px, py = p_pt[0] % p, p_pt[1] % p
            qx0 = qx2[0] % p
            qy0, qy1 = qy2[0] % p, qy2[1] % p
            tx, ty, tz = px, py, 1
            t_inf = False
            f: Fp2 = (1, 0)
            for bit in bin(self.n)[3:]:
                f = self.fp2_sqr(f)
                if not t_inf:
                    if ty == 0:
                        t_inf = True
                    else:
                        yy = (ty * ty) % p
                        zz = (tz * tz) % p
                        s = (4 * tx * yy) % p
                        m = (3 * tx * tx + self.a * zz * zz) % p
                        x3 = (m * m - 2 * s) % p
                        y3 = (m * (s - x3) - 8 * yy * yy) % p
                        z3 = (2 * ty * tz) % p
                        z3_zz = (z3 * zz) % p
                        lr = (z3_zz * qy0 - 2 * yy - m * (zz * qx0 - tx)) % p
                        li = (z3_zz * qy1) % p
                        f = self.fp2_mul(f, (lr, li))
                        tx, ty, tz = x3, y3, z3
                if bit == "1":
                    if t_inf:
                        tx, ty, tz = px, py, 1
                        t_inf = False
                        continue
                    zz = (tz * tz) % p
                    zzz = (zz * tz) % p
                    u2 = (px * zz) % p
                    s2 = (py * zzz) % p
                    h = (u2 - tx) % p
                    r = (s2 - ty) % p
                    if h == 0:
                        if r == 0:
                            if ty == 0:
                                t_inf = True
                            else:
                                yy = (ty * ty) % p
                                s = (4 * tx * yy) % p
                                m = (3 * tx * tx + self.a * zz * zz) % p
                                x3 = (m * m - 2 * s) % p
                                y3 = (m * (s - x3) - 8 * yy * yy) % p
                                z3 = (2 * ty * tz) % p
                                z3_zz = (z3 * zz) % p
                                lr = (z3_zz * qy0 - 2 * yy - m * (zz * qx0 - tx)) % p
                                li = (z3_zz * qy1) % p
                                f = self.fp2_mul(f, (lr, li))
                                tx, ty, tz = x3, y3, z3
                        else:
                            t_inf = True
                    else:
                        hh = (h * h) % p
                        hhh = (h * hh) % p
                        v = (tx * hh) % p
                        x3 = (r * r - hhh - 2 * v) % p
                        y3 = (r * (v - x3) - ty * hhh) % p
                        z3 = (tz * h) % p
                        lr = (z3 * (qy0 - py) - r * (qx0 - px)) % p
                        li = (z3 * qy1) % p
                        f = self.fp2_mul(f, (lr, li))
                        tx, ty, tz = x3, y3, z3
            return self._final_exp_frobenius(f)

        t_pt = p_pt
        f_num: Fp2 = (1, 0)
        f_den: Fp2 = (1, 0)
        for bit in bin(self.n)[3:]:
            if t_pt is None:
                f_num = self.fp2_sqr(f_num)
                f_den = self.fp2_sqr(f_den)
            else:
                x1, y1 = t_pt
                if y1 % p == 0:
                    f_num = self.fp2_mul(self.fp2_sqr(f_num), ((qx2[0] - x1) % p, qx2[1]))
                    f_den = self.fp2_sqr(f_den)
                    t_pt = None
                else:
                    lam = ((3 * x1 * x1 + self.a) * pow(2 * y1, -1, p)) % p
                    x3 = (lam * lam - 2 * x1) % p
                    y3 = (lam * (x1 - x3) - y1) % p
                    f_num = self.fp2_mul(self.fp2_sqr(f_num), self._line_eval(x1, y1, lam, qx2, qy2))
                    f_den = self.fp2_mul(self.fp2_sqr(f_den), ((qx2[0] - x3) % p, qx2[1]))
                    t_pt = (x3, y3)
            if bit == "1":
                if t_pt is None:
                    t_pt = p_pt
                    continue
                px, py = p_pt
                if t_pt[0] == px:
                    if (t_pt[1] + py) % p == 0:
                        f_num = self.fp2_mul(f_num, ((qx2[0] - px) % p, qx2[1]))
                        t_pt = None
                        continue
                    lam = ((3 * px * px + self.a) * pow(2 * py, -1, p)) % p
                else:
                    lam = ((py - t_pt[1]) * pow(px - t_pt[0], -1, p)) % p
                x3 = (lam * lam - t_pt[0] - px) % p
                y3 = (lam * (t_pt[0] - x3) - t_pt[1]) % p
                f_num = self.fp2_mul(f_num, self._line_eval(t_pt[0], t_pt[1], lam, qx2, qy2))
                f_den = self.fp2_mul(f_den, ((qx2[0] - x3) % p, qx2[1]))
                t_pt = (x3, y3)
        raw = self.fp2_mul(f_num, self.fp2_inv(f_den))
        return self._final_exp_frobenius(raw)

    # ---- T_2(F_p) compression & 2D Lagrange-Gauss lift ----
    def t2_compress(self, z: Fp2) -> Optional[int]:
        u, v = z[0] % self.p, z[1] % self.p
        if v == 0:
            return None
        return ((u + 1) * pow(v, -1, self.p)) % self.p

    def gauss_lift(self, c: int) -> Tuple[int, int]:
        p = self.p
        u = (p, 0)
        v = (c % p, 1)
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
        return v

    def sign(self, d: int, msg: bytes) -> str:
        n = self.n
        nb = (n.bit_length() + 7) // 8
        z = (int.from_bytes(hashlib.sha256(msg).digest(), "big") >> max(0, 256 - n.bit_length())) % n
        while True:
            k = secrets.randbelow(n - 1) + 1
            pt = self.ec_mul(k, self.G)
            assert pt is not None
            r = pt[0] % n
            s = pow(k, -1, n) * (z + r * d) % n
            if r and s:
                break
        if s > n // 2:
            s = n - s
        Q = self.ec_mul(d, self.G)
        w = pow(s, -1, n)
        X = self.ec_add(self.ec_mul(z * w % n, self.G), self.ec_mul(r * w % n, Q))
        assert X is not None and X[0] % n == r
        return r.to_bytes(nb, "big").hex() + s.to_bytes(nb, "big").hex()

    def selftest(self) -> None:
        assert self.p % 4 == 3 and _is_prime(self.p), f"{self.id}: bad p"
        assert _is_prime(self.n), f"{self.id}: bad n"
        assert self.p + 1 == self.h * self.n, f"{self.id}: p+1 != h*n"
        assert self.on_curve(self.G), f"{self.id}: G not on curve"
        assert self.in_subgroup(self.G), f"{self.id}: G not in prime subgroup"
        assert not self.on_curve((self.G[0] + self.p, self.G[1])), f"{self.id}: unreduced x >= p must fail on_curve"
        assert not self.in_subgroup((self.G[0] + self.p, self.G[1])), f"{self.id}: unreduced x >= p must fail in_subgroup"
        assert not self.in_subgroup((0, 0)), f"{self.id}: (0,0) must not be in subgroup"
        assert self.tate_pairing((0, 0)) == (1, 0), f"{self.id}: tate_pairing((0,0)) failed"
        assert self.ec_mul(self.n, self.G) is None, f"{self.id}: n*G != O"
        g_t = self.tate_pairing(self.G)
        assert g_t != (1, 0) and self.fp2_pow(g_t, self.n) == (1, 0), f"{self.id}: g_t order"
        k = 0x13579BDF % self.n
        q_pt = self.ec_mul(k, self.G)
        q_t = self.tate_pairing(q_pt)
        assert q_t == self.fp2_pow(g_t, k), f"{self.id}: Tate bilinearity failed"
        c = self.t2_compress(q_t)
        assert c is not None
        a, b = self.gauss_lift(c)
        assert (a - b * c) % self.p == 0
        assert self.fp2_mul((a % self.p, b % self.p), self.fp2_inv((a % self.p, (-b) % self.p))) == q_t


def selftest_all() -> None:
    for cid in CURVES:
        c = SsK2Curve(cid)
        c.selftest()
        print(f"[PASS] {cid:6s} p={c.p.bit_length():3d}b n={c.n.bit_length():3d}b h={c.h:3d} Tate+T2+Gauss OK")


if __name__ == "__main__":
    selftest_all()
