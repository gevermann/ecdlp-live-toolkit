#!/usr/bin/env python3
"""Structure & hidden-SNFS trapdoor scanner for ss-512-trapdoor and robinson-1 (ss-512-j0).

Checks:
  1. Exact curve & subgroup invariants (p prime, p+1 == h*n, n prime, G on E, n*G == O).
  2. RFC 9380 SHA-512 SVDW public-key Q derivation check (supports both p == 3 and p == 1 mod 4).
  3. Exact factorization reporting for h, p-1, n-1, n+1 (trial division + Pollard p-1 + Williams p+1).
  4. Naive SNFS hits: k*p = c_d * m^d + small tail.
  5. Wide-window balanced base-m expansion scan around m ~ (k*p / c_d)^(1/d).
  6. Any-cofactor algebraic root hunter via Cantor-Zassenhaus in F_p + 2D Gauss-Lagrange reduction:
       Catches ANY k*p = b^d * f(a/b) regardless of how large the secret cofactor k is,
       filtered strictly for nontrivial b^d * f(a/b) != 0 in Z.
       Families:
         - Cyclotomics Phi_e(x)
         - Binomials a*x^d + c
         - Trinomials x^d + s*x^e + t
         - Lucas polynomials V_e(x) - c
  7. Cross-curve comparison (when --curve all): gcd(p1+-1, p2+-1), gcd(n1+-1, n2+-1), gcd(h1, h2).
  8. Optional --snfs-window to widen the base-m search (for deeper scans, use a C p%m filter).
"""
import argparse
import hashlib
import math
import random
import sys
import time

# 2026-12-18 drand round 34916212 test vector from ecdlp.live/api/curve/ss-512-trapdoor
CURVES = {
    "ss-512-trapdoor": {
        "alias": "Supersingular k=2 (opaque non-NUMS 512-bit p, y^2 = x^3 + x)",
        "p": 0xbbe964628f889b0348e7a03116afdc5c9c938672609c1e5b3a5aa9273535fcfd795b3325fdbe3144b353e36985c6b0e98b521d035f63468c900cf6f188c4492b,
        "a": 1,
        "b": 0,
        "n": 0x110500d62f8b146394371ae2312a1a9498b6ec51946d4435843ad65310345b4d3e5491ac66931d5ef80831c6b7b01cbc668b23212e21311c49887d14121,
        "h": 0xb0a7ac,
        "gx": 0x7397ed30b8dc4902a3c6acb885251332372bb9a71e813fc6b20bdd0b37f056b42a25043d3a0e37a1d4547053f1538c6ad8c0ed1d2cacc6702c4d7971adfed54a,
        "gy": 0xa67acfc97a57ad21cae84a1e1847b08c622a8bcb7f911732d03f13c303ea16e812a0c23f419e93682a383ded34476d0232c1bd3fc3b5412e7cfeb78ed1057402,
        "svdw": {
            "dst": b"ECDLP.LIVE-V1-with-SS512TRAPDOOR_XMD:SHA-512_SVDW_RO_",
            "msg": (
                b"ecdlp.live:v1:round:34916212:"
                + hashlib.sha256(
                    bytes.fromhex(
                        "8b3e336482f94b77266f64abf83d613297c21864a7395234a6c03a1f7aea195e"
                        "8b5a30932f98827e7da16ea3c3489b66"
                    )
                ).digest()
            ),
            "z": 4,
            "L": 96,
            "label": "live round 34916212",
            "qx": 0x220c3a09fcf7628ab1f3894982cca6149972cbe8c22cc1812fa7261febcb3f9f7158add18048bd3ff03e3bcb97e1b4007a5fbe814886129898e10008b9def447,
            "qy": 0x63fa784634530a1e00b9db35cacbb7ca7d00dc5e7e9b11a8157bcd64b8b01329f9c84f1d12b5ff2056d4ee1960bba83abed3283274df82a037ee0ed898f90728,
        },
    },
    "robinson-1": {
        "alias": "SS-512 (j=0) (opaque non-NUMS 512-bit p, y^2 = x^3 + 1)",
        "p": 0xd718623cbc0795598df2254cb82b0e63e1ecf89acb3f3e749fafcf3b32d8d5f872938fdef924d5760082eef0bcaf33a7cd0922b8febf22961ca833c625cd1219,
        "a": 0,
        "b": 1,
        "n": 0x7a2143eb6d27363dbbf78c4df736ff424a34b0dfce99a5ab362a92f359c7ab22285d9d67ce93bc7fbcb90ba557365eb94358070be18847e91a75e7d68743,
        "h": 0x1c2de,
        "gx": 0x1e498d5edfa0528b6c5a962cb56ad85d6765941588c914a1f021bd73bc924c97a87fe5493c59fb9034d5f57fb7c0ee2eabdc7a79d4db497cae977f07d65b3e61,
        "gy": 0x271618a0b2b2d16e36493c4e4d93184ddd57d8d9b9c4bb5235abbee9fc1dad583ab6c5bee4768dc4f7753273fc94f916d9a5b05ba0b5700d875cc7fed3af0f48,
        "svdw": {
            "dst": b"ECDLP.LIVE-V1-with-ROBINSON1_XMD:SHA-512_SVDW_RO_",
            "msg": b"ecdlp.live:v1:vault:robinson-1:Q",
            "z": -2,
            "L": 96,
            "label": "static vault Q",
            "qx": 0x445d89db83b414b2e8edb1f958aa0b8c94420b2f7f178a28c3a583ce3241a37803b9f8342b9ecc7a87a8d34bbf3e8bb68e208c7c0aa02f6ec521403aa8a9c485,
            "qy": 0xb8aa6fd8c72dedef2154fdbc2b0bfe95602bc4479f13f4d88d436c112ad4a8396987e08c9578b5cd4e57eb6ed69b3499699ad3fdf6867710697a80fb8274b756,
        },
    },
}

# Backwards-compatible module constants for ss-512-trapdoor
P = CURVES["ss-512-trapdoor"]["p"]
A = CURVES["ss-512-trapdoor"]["a"]
B = CURVES["ss-512-trapdoor"]["b"]
N = CURVES["ss-512-trapdoor"]["n"]
H = CURVES["ss-512-trapdoor"]["h"]
GX = CURVES["ss-512-trapdoor"]["gx"]
GY = CURVES["ss-512-trapdoor"]["gy"]


def bit_weight(x: int) -> int:
    return bin(abs(x)).count("1")


def naf_weight(x: int) -> int:
    w = 0
    k = abs(x)
    while k > 0:
        if k & 1:
            w += 1
            k -= 2 - (k & 3)
        k >>= 1
    return w


def sieve_primes(limit: int):
    ba = bytearray(b"\x01") * (limit + 1)
    ba[0:2] = b"\x00\x00"
    for i in range(2, math.isqrt(limit) + 1):
        if ba[i]:
            ba[i * i :: i] = b"\x00" * ((limit - i * i) // i + 1)
    return [i for i, v in enumerate(ba) if v]


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47):
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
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


def sqrt_mod_p(n: int, p: int) -> int:
    """Tonelli-Shanks square root mod odd prime p."""
    n %= p
    if n == 0:
        return 0
    if pow(n, (p - 1) >> 1, p) != 1:
        raise ValueError("not a quadratic residue")
    if p % 4 == 3:
        return pow(n, (p + 1) >> 2, p)
    q, s = p - 1, 0
    while (q & 1) == 0:
        q >>= 1
        s += 1
    z = 2
    while pow(z, (p - 1) >> 1, p) != p - 1:
        z += 1
    c = pow(z, q, p)
    r = pow(n, (q + 1) >> 1, p)
    t = pow(n, q, p)
    m = s
    while t != 1:
        i = 1
        tmp = (t * t) % p
        while tmp != 1:
            tmp = (tmp * tmp) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        r = (r * b) % p
        t = (t * b * b) % p
        c = (b * b) % p
        m = i
    return r


def ec_add(p1, p2, a: int, p: int):
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % p == 0:
            return None
        lam = ((3 * x1 * x1 + a) * pow(2 * y1, -1, p)) % p
    else:
        lam = ((y2 - y1) * pow(x2 - x1, -1, p)) % p
    x3 = (lam * lam - x1 - x2) % p
    return (x3, (lam * (x1 - x3) - y1) % p)


def ec_mul(k: int, pt, a: int, p: int):
    acc = None
    cur = pt
    while k > 0:
        if k & 1:
            acc = ec_add(acc, cur, a, p)
        cur = ec_add(cur, cur, a, p)
        k >>= 1
    return acc


def verify_derive_q(curve: dict) -> bool:
    """Verify RFC 9380 SHA-512 SVDW derivation matches the curve's public Q."""
    p, a, b, h = curve["p"], curve["a"], curve["b"], curve["h"]
    spec = curve["svdw"]
    dst = spec["dst"]
    msg = spec["msg"]
    L = spec["L"]
    len_b = 2 * L
    dst_p = dst + bytes([len(dst)])
    b0 = hashlib.sha512(bytes(128) + msg + len_b.to_bytes(2, "big") + b"\x00" + dst_p).digest()
    b1 = hashlib.sha512(b0 + b"\x01" + dst_p).digest()
    b2 = hashlib.sha512(bytes(x ^ y for x, y in zip(b0, b1)) + b"\x02" + dst_p).digest()
    b3 = hashlib.sha512(bytes(x ^ y for x, y in zip(b0, b2)) + b"\x03" + dst_p).digest()
    uni = (b1 + b2 + b3)[:len_b]
    u0 = int.from_bytes(uni[:L], "big") % p
    u1 = int.from_bytes(uni[L:], "big") % p

    z = spec["z"] % p
    g = lambda x: (x * x * x + a * x + b) % p
    is_sq = lambda x: x % p == 0 or pow(x % p, (p - 1) >> 1, p) == 1
    c1 = g(z)
    c2 = (-z * pow(2, -1, p)) % p
    t = (3 * z * z + 4 * a) % p
    c3 = sqrt_mod_p((-c1 * t) % p, p)
    if c3 & 1:
        c3 = p - c3
    c4 = (-4 * c1 * pow(t, -1, p)) % p

    def svdw(u: int):
        tv1i = (u * u * c1) % p
        tv2 = (1 + tv1i) % p
        tv1 = (1 - tv1i) % p
        prod = (tv1 * tv2) % p
        tv3 = 0 if prod == 0 else pow(prod, -1, p)
        tv4 = (u * tv1 * tv3 * c3) % p
        x1 = (c2 - tv4) % p
        e1 = is_sq(g(x1))
        x2 = (c2 + tv4) % p
        e2 = is_sq(g(x2)) and not e1
        x3 = (pow((tv2 * tv2 * tv3) % p, 2, p) * c4 + z) % p
        x = x1 if e1 else x2 if e2 else x3
        y = sqrt_mod_p(g(x), p)
        if (u & 1) != (y & 1):
            y = p - y
        return (x, y)

    Q = ec_mul(h, ec_add(svdw(u0), svdw(u1), a, p), a, p)
    return Q == (spec["qx"], spec["qy"])


def int_nth_root(x: int, d: int) -> int:
    hi = 1 << ((x.bit_length() + d - 1) // d + 1)
    lo = 0
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid ** d <= x:
            lo = mid
        else:
            hi = mid - 1
    return lo


def base_m_balanced(val: int, m: int):
    """Balanced base-m expansion digits in (-m/2, m/2]."""
    digits = []
    cur = val
    half = m // 2
    while cur != 0:
        r = cur % m
        cur //= m
        if r > half:
            r -= m
            cur += 1
        digits.append(r)
    return digits


def factor_small(n: int, primes):
    facs = {}
    for q in primes:
        if n % q == 0:
            e = 0
            while n % q == 0:
                n //= q
                e += 1
            facs[q] = e
        if q * q > n:
            break
    if n == 1:
        return facs, 1, True
    if is_prime(n):
        return facs, n, True
    return facs, n, False


def pollard_pm1_stage1(n: int, primes, b1: int = 200000):
    a = 2
    for i, q in enumerate(primes):
        if q > b1:
            break
        pe = q
        while pe * q <= b1:
            pe *= q
        a = pow(a, pe, n)
        if i % 400 == 399:
            g = math.gcd(a - 1, n)
            if 1 < g < n:
                return g
    g = math.gcd(a - 1, n)
    return g if 1 < g < n else None


def williams_pp1(n: int, primes, b1: int = 50000):
    def lucas_v(k: int, p_val: int, mod: int) -> int:
        v0, v1 = 2, p_val % mod
        for bit in bin(k)[3:]:
            if bit == "0":
                v1 = (v0 * v1 - p_val) % mod
                v0 = (v0 * v0 - 2) % mod
            else:
                v0 = (v0 * v1 - p_val) % mod
                v1 = (v1 * v1 - 2) % mod
        return v0

    for p_init in (3, 5, 7, 11):
        v = p_init
        for i, q in enumerate(primes):
            if q > b1:
                break
            pe = q
            while pe * q <= b1:
                pe *= q
            v = lucas_v(pe, v, n)
            if i % 400 == 399:
                g = math.gcd((v - 2) % n, n)
                if 1 < g < n:
                    return g
        g = math.gcd((v - 2) % n, n)
        if 1 < g < n:
            return g
    return None


def scan_small_snfs(p: int, max_deg=10, max_k=32, max_cd=64, coeff_bits_thresh=24):
    """Scan k*p = c_d*m^d + small tail across (d, k, c_d)."""
    hits = []
    for d in range(2, max_deg + 1):
        for k in range(1, max_k + 1):
            kp = k * p
            for cd in range(1, max_cd + 1):
                m0 = int_nth_root(kp // cd, d)
                for m in range(max(2, m0 - 2), m0 + 3):
                    rem = kp - cd * (m ** d)
                    if abs(rem).bit_length() <= coeff_bits_thresh:
                        hits.append((d, k, cd, m, rem))
    return hits


def scan_balanced_base_m(p: int, max_deg=12, max_k=8, window=2000):
    """Report largest bit-gap (m_bits - max|c_low|_bits) in balanced base-m expansions."""
    best = None
    for d in range(2, max_deg + 1):
        for k in range(1, max_k + 1):
            kp = k * p
            m0 = int_nth_root(kp, d)
            win = window if k == 1 else max(2, window // 10)
            for delta in range(-win, win + 1):
                m = m0 + delta
                if m < 2:
                    continue
                digs = base_m_balanced(kp, m)
                mx = max(abs(c) for c in digs)
                gap = m.bit_length() - mx.bit_length()
                if best is None or gap > best[0]:
                    best = (gap, mx.bit_length(), m.bit_length(), d, k, delta, len(digs))
    return best


# ---------- Polynomials over F_p (ascending degree lists) ----------
def poly_trim(a):
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    return a


def poly_divmod(a, b, p: int):
    a = [c % p for c in a]
    b = poly_trim([c % p for c in b])
    db = len(b) - 1
    if len(a) - 1 < db:
        return [0], poly_trim(a)
    inv_lc = pow(b[-1], -1, p)
    q = [0] * (len(a) - db)
    for i in range(len(a) - 1, db - 1, -1):
        c = (a[i] * inv_lc) % p
        q[i - db] = c
        if c:
            for j in range(db + 1):
                a[i - db + j] = (a[i - db + j] - c * b[j]) % p
    return poly_trim(q), poly_trim(a[:db]) if db > 0 else [0]


def poly_sub(a, b, p: int):
    m = max(len(a), len(b))
    return poly_trim([((a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0)) % p for i in range(m)])


def poly_mul_mod(a, b, f, p: int):
    r = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                r[i + j] += x * y
    return poly_divmod([c % p for c in r], f, p)[1]


def poly_gcd(a, b, p: int):
    a, b = poly_trim([c % p for c in a]), poly_trim([c % p for c in b])
    while b != [0]:
        a, b = b, poly_divmod(a, b, p)[1]
    if a != [0]:
        inv = pow(a[-1], -1, p)
        a = [(c * inv) % p for c in a]
    return a


def poly_pow_mod(base, exp: int, mod, p: int):
    res = [1]
    cur = poly_divmod(base, mod, p)[1]
    while exp > 0:
        if exp & 1:
            res = poly_mul_mod(res, cur, mod, p)
        cur = poly_mul_mod(cur, cur, mod, p)
        exp >>= 1
    return res


def poly_roots_fp(f, p: int, rng: random.Random):
    """Return all distinct roots of f(x) == 0 (mod p) via Cantor-Zassenhaus."""
    f = poly_trim([c % p for c in f])
    if len(f) <= 1:
        return []
    xp = poly_pow_mod([0, 1], p, f, p)
    g = poly_gcd(f, poly_sub(xp, [0, 1], p), p)
    if len(g) <= 1:
        return []
    roots = []
    stack = [g]
    half = (p - 1) >> 1
    while stack:
        h = stack.pop()
        d = len(h) - 1
        if d == 0:
            continue
        if d == 1:
            roots.append((-h[0] * pow(h[1], -1, p)) % p)
            continue
        while True:
            a = rng.randrange(p)
            q = poly_gcd(h, poly_sub(poly_pow_mod([a, 1], half, h, p), [1], p), p)
            if 0 < len(q) - 1 < d:
                stack.append(q)
                stack.append(poly_divmod(h, q, p)[0])
                break
    return roots


def short_vec_2d(r: int, p: int):
    """Gauss-Lagrange reduction on {(p, 0), (r, 1)} returning shortest (a, b) with b != 0."""
    u0, u1 = p, 0
    v0, v1 = r % p, 1
    while True:
        nu = u0 * u0 + u1 * u1
        nv = v0 * v0 + v1 * v1
        if nv < nu:
            u0, u1, v0, v1 = v0, v1, u0, u1
            nu, nv = nv, nu
        dot = u0 * v0 + u1 * v1
        mu = (2 * dot + nu) // (2 * nu)
        if mu == 0:
            break
        v0 -= mu * u0
        v1 -= mu * u1
    return (u0, u1) if u1 != 0 else (v0, v1)


def eval_hom_z(f, a: int, b: int) -> int:
    """Evaluate b^d * f(a/b) exactly over Z."""
    d = len(f) - 1
    acc = 0
    for i, c in enumerate(f):
        acc += c * (a ** i) * (b ** (d - i))
    return acc


def find_nontrivial_short_root(f, p: int, thresh_bits: int, rng: random.Random):
    """Return list of nontrivial (kind, a, b, k_bits) where p | b^d*f(a/b) != 0 and |a|,|b| <= 2^thresh_bits."""
    hits = []
    for r in poly_roots_fp(f, p, rng):
        sr = r if r <= p // 2 else r - p
        if abs(sr).bit_length() <= thresh_bits:
            val = eval_hom_z(f, sr, 1)
            if val != 0 and val % p == 0:
                hits.append(("int", sr, 1, abs(val // p).bit_length()))
                continue
        a, b = short_vec_2d(r, p)
        if b < 0:
            a, b = -a, -b
        if b > 0 and max(abs(a), abs(b)).bit_length() <= thresh_bits:
            val = eval_hom_z(f, a, b)
            if val != 0 and val % p == 0:
                hits.append(("rat", a, b, abs(val // p).bit_length()))
    return hits


def cyclotomic_poly(n: int):
    def poly_div_z(a, b):
        a = list(a)
        while len(a) > 1 and a[-1] == 0:
            a.pop()
        db = len(b) - 1
        q = [0] * max(1, len(a) - db)
        for i in range(len(a) - 1, db - 1, -1):
            c = a[i] // b[db]
            q[i - db] = c
            for j in range(db + 1):
                a[i - db + j] -= c * b[j]
        assert all(v == 0 for v in a)
        return q

    def poly_mul_z(a, b):
        r = [0] * (len(a) + len(b) - 1)
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                r[i + j] += x * y
        return r

    cache = {}

    def get(k):
        if k in cache:
            return cache[k]
        num = [-1] + [0] * (k - 1) + [1]
        den = [1]
        for d in range(1, k):
            if k % d == 0:
                den = poly_mul_z(den, get(d))
        res = poly_div_z(num, den)
        cache[k] = res
        return res

    return get(n)


def lucas_v_poly(n: int):
    if n == 0:
        return [2]
    if n == 1:
        return [0, 1]
    a, b = [2], [0, 1]
    for _ in range(2, n + 1):
        c = [0] * (len(b) + 1)
        for i, v in enumerate(b):
            c[i + 1] += v
        for i, v in enumerate(a):
            c[i] -= v
        a, b = b, c
    return b


def scan_any_k_roots(p: int, max_cyc: int = 120, thresh_bits: int = 230, seed: int = 42):
    """Scan sparse algebraic families for nontrivial small integer/rational roots mod p (any cofactor k)."""
    rng = random.Random(seed)
    results = {}

    t0 = time.time()
    cyc_hits = []
    cyc_count = 0
    for e in range(3, max_cyc + 1):
        phi = cyclotomic_poly(e)
        if len(phi) - 1 > 64:
            continue
        cyc_count += 1
        for h in find_nontrivial_short_root(phi, p, thresh_bits, rng):
            cyc_hits.append((f"Phi_{e}", h))
    results["cyclotomics"] = (cyc_count, time.time() - t0, cyc_hits)

    t0 = time.time()
    bi_hits = []
    bi_count = 0
    for d in range(2, 11):
        cmax = 64 if d <= 6 else 16
        amax = 4 if d <= 6 else 1
        for a in range(1, amax + 1):
            for c in range(-cmax, cmax + 1):
                if c == 0 or math.gcd(a, abs(c)) != 1:
                    continue
                if d == 2 and pow((-c * pow(a, -1, p)) % p, (p - 1) >> 1, p) != 1:
                    continue
                f = [c] + [0] * (d - 1) + [a]
                bi_count += 1
                for h in find_nontrivial_short_root(f, p, thresh_bits, rng):
                    bi_hits.append((f"{a}x^{d}{c:+d}", h))
    results["binomials"] = (bi_count, time.time() - t0, bi_hits)

    t0 = time.time()
    tri_hits = []
    tri_count = 0
    for d in range(3, 8):
        for e in range(1, d):
            for s in (-3, -2, -1, 1, 2, 3):
                for t in (-3, -2, -1, 1, 2, 3):
                    f = [0] * (d + 1)
                    f[0] = t
                    f[e] = s
                    f[d] = 1
                    tri_count += 1
                    for h in find_nontrivial_short_root(f, p, thresh_bits, rng):
                        tri_hits.append((f"x^{d}{s:+d}x^{e}{t:+d}", h))
    results["trinomials"] = (tri_count, time.time() - t0, tri_hits)

    t0 = time.time()
    luc_hits = []
    luc_count = 0
    for e in range(3, 25):
        vp = lucas_v_poly(e)
        for c in range(-5, 6):
            f = list(vp)
            f[0] -= c
            luc_count += 1
            for h in find_nontrivial_short_root(f, p, thresh_bits, rng):
                luc_hits.append((f"V_{e}{c:+d}", h))
    results["lucas"] = (luc_count, time.time() - t0, luc_hits)

    return results


def scan_curve(name: str, curve: dict, primes, args):
    p, a, b, n, h, gx, gy = (
        curve["p"], curve["a"], curve["b"], curve["n"], curve["h"], curve["gx"], curve["gy"]
    )
    print(f"\n=== {name}: {curve['alias']} ===")
    assert is_prime(p), f"{name}: p not prime"
    assert is_prime(n), f"{name}: n not prime"
    assert p + 1 == h * n, f"{name}: p + 1 != h * n"
    assert (gy * gy - (gx ** 3 + a * gx + b)) % p == 0, f"{name}: G not on curve"
    assert ec_mul(n, (gx, gy), a, p) is None, f"{name}: n * G != O"
    print(f"[PASS] Invariants: p={p.bit_length()}b (mod 4={p%4}, mod 3={p%3}), n={n.bit_length()}b prime, h=0x{h:x} ({h})")

    q_ok = verify_derive_q(curve)
    assert q_ok, f"{name}: RFC 9380 SVDW Q derivation mismatch"
    print(f"[PASS] RFC 9380 SHA-512 SVDW Q matches {curve['svdw']['label']}")
    print(f"       p HW={bit_weight(p)}/{p.bit_length()} ({bit_weight(p)/p.bit_length():.3f}), NAF={naf_weight(p)}")

    for label, val in [("h", h), ("p-1", p - 1), ("n-1", n - 1), ("n+1", n + 1)]:
        facs, rem, complete = factor_small(val, primes)
        if complete and rem > 1:
            rem_s = f"PRIME rem={rem} ({rem.bit_length()}b)"
        elif complete:
            rem_s = "COMPLETE"
        else:
            rem_s = f"COMP rem={rem.bit_length()}b"
        print(f"  {label:3s}: {facs} | {rem_s}")
        if not complete:
            g1 = pollard_pm1_stage1(rem, primes, b1=200000)
            if g1:
                print(f"       -> Pollard p-1 (B1=2e5) factor ({g1.bit_length()}b): {g1}")
            g2 = williams_pp1(rem, primes, b1=50000)
            if g2:
                print(f"       -> Williams p+1 (B1=5e4) factor ({g2.bit_length()}b): {g2}")

    hits = scan_small_snfs(p, max_deg=args.max_deg, max_k=args.max_k, max_cd=args.max_cd)
    print(f"  Naive SNFS (d<={args.max_deg}, k<={args.max_k}, c_d<={args.max_cd}): {len(hits)} hits")
    for hit in hits[:5]:
        print("    HIT:", hit)

    gap, mx_b, m_b, d_b, k_b, dl_b, terms_b = scan_balanced_base_m(
        p, max_deg=12, max_k=8, window=args.snfs_window
    )
    print(f"  Wide balanced base-m (win={args.snfs_window}): best gap={gap:+d}b (max|c|={mx_b}b vs m={m_b}b, d={d_b}, k={k_b}, delta={dl_b}, terms={terms_b})")

    if not args.skip_roots:
        print(f"  Any-cofactor F_p root + 2D Gauss hunt (|a|,|b| <= 2^{args.root_bits}):")
        root_res = scan_any_k_roots(p, max_cyc=args.max_cyc, thresh_bits=args.root_bits)
        for fam, (cnt, dt, fhits) in root_res.items():
            print(f"    {fam:11s}: {cnt:4d} polys ({dt:5.2f}s) -> {len(fhits)} nontrivial hits {fhits[:3]}")


def main():
    ap = argparse.ArgumentParser(description="ss-512-trapdoor & robinson-1 structure/hidden-SNFS scanner")
    ap.add_argument("--curve", choices=["ss-512-trapdoor", "robinson-1", "all"], default="all")
    ap.add_argument("--max-deg", type=int, default=10)
    ap.add_argument("--max-k", type=int, default=32)
    ap.add_argument("--max-cd", type=int, default=64)
    ap.add_argument("--snfs-window", type=int, default=2000)
    ap.add_argument("--max-cyc", type=int, default=120)
    ap.add_argument("--root-bits", type=int, default=230)
    ap.add_argument("--skip-roots", action="store_true")
    args = ap.parse_args()

    primes = sieve_primes(200000)
    selected = list(CURVES.keys()) if args.curve == "all" else [args.curve]
    for name in selected:
        scan_curve(name, CURVES[name], primes, args)

    if len(selected) == 2:
        c1, c2 = CURVES[selected[0]], CURVES[selected[1]]
        print(f"\n=== Cross-curve ({selected[0]} vs {selected[1]}) ===")
        print(f"  gcd(p1-1, p2-1) = {math.gcd(c1['p'] - 1, c2['p'] - 1)}")
        print(f"  gcd(p1+1, p2+1) = {math.gcd(c1['p'] + 1, c2['p'] + 1)}")
        print(f"  gcd(n1-1, n2-1) = {math.gcd(c1['n'] - 1, c2['n'] - 1)}")
        print(f"  gcd(n1+1, n2+1) = {math.gcd(c1['n'] + 1, c2['n'] + 1)}")
        print(f"  gcd(h1, h2)     = {math.gcd(c1['h'], c2['h'])}")


if __name__ == "__main__":
    main()
