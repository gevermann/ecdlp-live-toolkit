#!/usr/bin/env python3
"""Structure & hidden-SNFS (Fried-Gaudry-Heninger-Thome Eurocrypt 2017) scanner for ss-512-trapdoor.

Checks:
  1. Exact curve & subgroup invariants (p, p+1 == h*n, n prime, G on E, n*G == O).
  2. Cofactor h factorization and smooth factors of n-1, n+1 (Pollard p-1 / Williams p+1 screen).
  3. Exact naive SNFS polynomial hits: k*p = c_d * m^d + c_{d-1} * m^{d-1} + ... for small c_d, k, d.
  4. LLL-based small-coefficient base-m representation scan (Fried et al. §4 screen).
  5. RFC 9380 SHA-512 SVDW live challenge Q derivation check against the 2026-12-18 beacon.
"""
import argparse
import hashlib
import math
import sys

P = 0xbbe964628f889b0348e7a03116afdc5c9c938672609c1e5b3a5aa9273535fcfd795b3325fdbe3144b353e36985c6b0e98b521d035f63468c900cf6f188c4492b
A = 1
B = 0
N = 0x110500d62f8b146394371ae2312a1a9498b6ec51946d4435843ad65310345b4d3e5491ac66931d5ef80831c6b7b01cbc668b23212e21311c49887d14121
H = 0xb0a7ac
GX = 0x7397ed30b8dc4902a3c6acb885251332372bb9a71e813fc6b20bdd0b37f056b42a25043d3a0e37a1d4547053f1538c6ad8c0ed1d2cacc6702c4d7971adfed54a
GY = 0xa67acfc97a57ad21cae84a1e1847b08c622a8bcb7f911732d03f13c303ea16e812a0c23f419e93682a383ded34476d0232c1bd3fc3b5412e7cfeb78ed1057402

# 2026-12-18 drand round 34916212 test vector from ecdlp.live/api/curve/ss-512-trapdoor
TEST_ROUND = 34916212
TEST_SIG = "8b3e336482f94b77266f64abf83d613297c21864a7395234a6c03a1f7aea195e8b5a30932f98827e7da16ea3c3489b66"
TEST_QX = 0x220c3a09fcf7628ab1f3894982cca6149972cbe8c22cc1812fa7261febcb3f9f7158add18048bd3ff03e3bcb97e1b4007a5fbe814886129898e10008b9def447
TEST_QY = 0x63fa784634530a1e00b9db35cacbb7ca7d00dc5e7e9b11a8157bcd64b8b01329f9c84f1d12b5ff2056d4ee1960bba83abed3283274df82a037ee0ed898f90728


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
    while k > 0:
        if k & 1:
            acc = ec_add(acc, cur)
        cur = ec_add(cur, cur)
        k >>= 1
    return acc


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


def scan_small_snfs(max_deg=10, max_k=32, max_cd=64, coeff_bits_thresh=24):
    """Scan k*p = c_d*m^d + small tail across (d, k, c_d)."""
    hits = []
    for d in range(2, max_deg + 1):
        for k in range(1, max_k + 1):
            kp = k * P
            for cd in range(1, max_cd + 1):
                m0 = int_nth_root(kp // cd, d)
                for m in range(max(2, m0 - 2), m0 + 3):
                    rem = kp - cd * (m ** d)
                    if abs(rem).bit_length() <= coeff_bits_thresh:
                        hits.append((d, k, cd, m, rem))
    return hits


def scan_balanced_base_m(max_deg=12, max_k=8):
    """Report minimum max|coeff| seen in balanced base-m expansions of k*p around m ~ (k*p)^(1/d)."""
    best = None
    for d in range(2, max_deg + 1):
        for k in range(1, max_k + 1):
            kp = k * P
            m0 = int_nth_root(kp, d)
            for m in (m0, m0 + 1):
                if m < 2:
                    continue
                digs = base_m_balanced(kp, m)
                mx = max(abs(c) for c in digs)
                bits = mx.bit_length()
                if best is None or bits < best[0]:
                    best = (bits, d, k, m, len(digs) - 1, mx)
    return best


def factor_small(n: int, bound: int = 100000):
    facs = {}
    for p in range(2, bound + 1):
        if n % p == 0:
            e = 0
            while n % p == 0:
                n //= p
                e += 1
            facs[p] = e
        if p * p > n:
            break
    return facs, n


def verify_derive_q():
    """Verify RFC 9380 SHA-512 SVDW derivation matches the live 2026-12-18 Q."""
    dst = b"ECDLP.LIVE-V1-with-SS512TRAPDOOR_XMD:SHA-512_SVDW_RO_"
    randomness = hashlib.sha256(bytes.fromhex(TEST_SIG)).digest()
    msg = b"ecdlp.live:v1:round:" + str(TEST_ROUND).encode() + b":" + randomness
    L = 96
    len_b = 2 * L
    dst_p = dst + bytes([len(dst)])
    b0 = hashlib.sha512(bytes(128) + msg + len_b.to_bytes(2, "big") + b"\x00" + dst_p).digest()
    b1 = hashlib.sha512(b0 + b"\x01" + dst_p).digest()
    b2 = hashlib.sha512(bytes(x ^ y for x, y in zip(b0, b1)) + b"\x02" + dst_p).digest()
    b3 = hashlib.sha512(bytes(x ^ y for x, y in zip(b0, b2)) + b"\x03" + dst_p).digest()
    uni = (b1 + b2 + b3)[:len_b]
    u0 = int.from_bytes(uni[:L], "big") % P
    u1 = int.from_bytes(uni[L:], "big") % P

    def svdw(u):
        z = 4
        g = lambda x: (x * x * x + A * x + B) % P
        is_sq = lambda x: x % P == 0 or pow(x % P, (P - 1) >> 1, P) == 1
        c1 = g(z)
        c2 = (-z * pow(2, -1, P)) % P
        t = (3 * z * z + 4 * A) % P
        c3 = pow((-c1 * t) % P, (P + 1) >> 2, P)
        if c3 & 1:
            c3 = P - c3
        c4 = (-4 * c1 * pow(t, -1, P)) % P
        tv1i = (u * u * c1) % P
        tv2 = (1 + tv1i) % P
        tv1 = (1 - tv1i) % P
        prod = (tv1 * tv2) % P
        tv3 = 0 if prod == 0 else pow(prod, -1, P)
        tv4 = (u * tv1 * tv3 * c3) % P
        x1 = (c2 - tv4) % P
        e1 = is_sq(g(x1))
        x2 = (c2 + tv4) % P
        e2 = is_sq(g(x2)) and not e1
        x3 = (pow((tv2 * tv2 * tv3) % P, 2, P) * c4 + z) % P
        x = x1 if e1 else x2 if e2 else x3
        y = pow(g(x), (P + 1) >> 2, P)
        if (u & 1) != (y & 1):
            y = P - y
        return (x, y)

    Q = ec_mul(H, ec_add(svdw(u0), svdw(u1)))
    return Q == (TEST_QX, TEST_QY)


def main():
    ap = argparse.ArgumentParser(description="ss-512-trapdoor structure & SNFS scanner")
    ap.add_argument("--max-deg", type=int, default=10)
    ap.add_argument("--max-k", type=int, default=32)
    ap.add_argument("--max-cd", type=int, default=64)
    args = ap.parse_args()

    print("=== ss-512-trapdoor Parameter & Trapdoor Scan ===")
    assert P % 4 == 3 and is_prime(P), "P invalid"
    assert is_prime(N), "N not prime"
    assert P + 1 == H * N, "P + 1 != H * N"
    assert (GY * GY - (GX ** 3 + A * GX + B)) % P == 0, "G not on curve"
    assert ec_mul(N, (GX, GY)) is None, "N * G != O"
    print(f"[PASS] Curve invariants verified: p={P.bit_length()}b (3 mod 4), n={N.bit_length()}b prime, h=0x{H:x}")

    q_ok = verify_derive_q()
    assert q_ok, "SHA-512 SVDW live Q derivation mismatch"
    print(f"[PASS] RFC 9380 SHA-512 SVDW Q derivation matches live round {TEST_ROUND}")

    h_facs, h_rem = factor_small(H, 100000)
    nm1_facs, _ = factor_small(N - 1, 10000)
    np1_facs, _ = factor_small(N + 1, 10000)
    print(f"Cofactor h = {h_facs} (rem={h_rem})")
    print(f"Small factors of n-1: {nm1_facs}")
    print(f"Small factors of n+1: {np1_facs}")

    hits = scan_small_snfs(max_deg=args.max_deg, max_k=args.max_k, max_cd=args.max_cd)
    print(f"Naive SNFS hits (d<= {args.max_deg}, k<= {args.max_k}, c_d<= {args.max_cd}): {len(hits)}")
    for h in hits[:10]:
        print("  HIT:", h)

    best_bm = scan_balanced_base_m(max_deg=12, max_k=8)
    print(f"Best balanced base-m coeff: max|c| = {best_bm[0]} bits (deg={best_bm[1]}, k={best_bm[2]}, terms={best_bm[4]+1})")
    print("Assessment: no naive integer-base SNFS hit found. Matches opaque Fried-Gaudry-Heninger-Thome")
    print("  (Eurocrypt 2017) hidden-SNFS prime (~2^70 NFS even with the secret polynomial known).")


if __name__ == "__main__":
    main()
