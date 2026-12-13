#!/usr/bin/env python3
"""Clean-room MIT Conjugation-method polynomial selector for CP3-240 (F_{p^3}, 720-bit GT).

Outputs a CADO-NFS compatible .poly file (poly0 = f deg 6 O(1) coeffs, poly1 = g deg 3 ~sqrt(p) coeffs).
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cp3_algebra as c3

P = c3.P
R = c3.R


def gauss_reduce_2d(p, u):
    """Short vector (v0, v1) with v0 + v1*u == 0 mod p and |v0|, |v1| ~ sqrt(p)."""
    a0, a1 = p, 0
    b0, b1 = u % p, 1
    while True:
        na = a0 * a0 + a1 * a1
        nb = b0 * b0 + b1 * b1
        if nb > na:
            a0, a1, b0, b1 = b0, b1, a0, a1
            na, nb = nb, na
        mu = (a0 * b0 + a1 * b1) // nb
        # round to nearest
        if 2 * ((a0 * b0 + a1 * b1) - mu * nb) > nb:
            mu += 1
        elif 2 * ((a0 * b0 + a1 * b1) - mu * nb) < -nb:
            mu -= 1
        if mu == 0:
            break
        a0 -= mu * b0
        a1 -= mu * b1
    return b0, b1  # b0 == b1*u mod p -> b0 - b1*u == 0 mod p


def is_irred_mod_p(coeffs, p):
    """Check if degree-3 polynomial coeffs[0..3] is irreducible mod p."""
    if coeffs[-1] % p == 0:
        return False
    wp = c3._poly_powmod([0, 1], p, coeffs, p)
    if len(wp) < 2:
        wp += [0] * (2 - len(wp))
    wp[1] = (wp[1] - 1) % p
    return len(c3._poly_gcd(coeffs, wp, p)) == 1


def poly_mul_z(a, b):
    r = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            r[i + j] += x * y
    return r


def poly_add_z(a, b, sa=1, sb=1):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else 0) * sa + (b[i] if i < len(b) else 0) * sb for i in range(n)]


def _poly_eval_mod(coeffs, x, m):
    v = 0
    for c in reversed(coeffs):
        v = (v * x + c) % m
    return v


def _small_primes(limit=200):
    sieve = [True] * (limit + 1)
    sieve[0] = sieve[1] = False
    for i in range(2, math.isqrt(limit) + 1):
        if sieve[i]:
            for j in range(i * i, limit + 1, i):
                sieve[j] = False
    return [i for i, ok in enumerate(sieve) if ok]


SMALL_PRIMES = _small_primes(200)


def _prime_divisors(n):
    divs = []
    d = 2
    while d * d <= n:
        if n % d == 0:
            divs.append(d)
            while n % d == 0:
                n //= d
        d += 1
    if n > 1:
        divs.append(n)
    return divs


def is_irred_over_q_monic(coeffs):
    """Sufficient proof that a monic polynomial is irreducible over Q: irreducible mod some prime <= 200.

    Note: this is a one-sided test (no false positives, possible false negatives if the Galois group
    contains no deg-cycle or no witnessing prime lies below 200).
    """
    deg = len(coeffs) - 1
    assert coeffs[-1] == 1 and deg >= 2
    check_ks = {deg // q for q in _prime_divisors(deg)}
    for l in SMALL_PRIMES:
        f_mod = [c % l for c in coeffs]
        # Rabin irreducibility test mod l:
        # 1) gcd(f_mod, x^{l^{deg//q}} - x) == 1 for every prime divisor q of deg
        # 2) x^{l^deg} == x mod f_mod
        xp = [0, 1]
        for k in range(1, deg + 1):
            xp = c3._poly_powmod(xp, l, f_mod, l)
            if k in check_ks:
                diff = list(xp)
                if len(diff) < 2:
                    diff += [0] * (2 - len(diff))
                diff[1] = (diff[1] - 1) % l
                while diff and diff[-1] == 0:
                    diff.pop()
                if not diff or len(c3._poly_gcd(f_mod, diff, l)) > 1:
                    break
        else:
            diff = list(xp)
            if len(diff) < 2:
                diff += [0] * (2 - len(diff))
            diff[1] = (diff[1] - 1) % l
            if not any(diff):
                return True
    return False


def approx_alpha(coeffs, primes=SMALL_PRIMES):
    """First-order root-property score alpha(f) over primes <= 200 (negative is better).

    Note: uses the standard simple-root approximation roots*p/(p^2 - 1) for primes <= 200
    (does not compute higher p-adic valuations for ramified/repeated roots).
    """
    total = 0.0
    lc = coeffs[-1]
    for p in primes:
        roots = 0
        for r in range(p):
            if _poly_eval_mod(coeffs, r, p) == 0:
                roots += 1
        if lc % p == 0:
            roots += 1  # projective root at infinity
        avg_val = roots * p / (p * p - 1.0)
        rand_val = 1.0 / (p - 1.0)
        total += (rand_val - avg_val) * math.log(p)
    return total


def poly_log_l2(coeffs):
    """Log of L2 norm of polynomial (skew=1)."""
    return 0.5 * math.log(sum(c * c for c in coeffs))


def find_best_conj_poly(top_k=5):
    candidates = []
    log_sqrt_p = 0.5 * math.log(P)  # constant baseline (~83.18) subtracted so score is O(1)
    # Scan quadratics Q(t) = t^2 + qa*t + qb with disc = qa^2 - 4*qb a QR mod P (and not a square in Z)
    g0_list = [
        [c0, c1, c2, 1]
        for c2 in (-1, 0, 1)
        for c1 in (-2, -1, 0, 1, 2)
        for c0 in (-2, -1, 1, 2)
    ]
    g1_list = [
        [d0, d1, d2]
        for d2 in (-1, 0, 1)
        for d1 in (-1, 0, 1)
        for d0 in (-1, 0, 1)
        if (d0 or d1 or d2) and (d1 or d2)
    ]
    p60 = _small_primes(60)
    for qa in range(-4, 5):
        for qb in range(-12, 13):
            disc = qa * qa - 4 * qb
            if disc == 0:
                continue
            sd_z = math.isqrt(abs(disc))
            if disc > 0 and sd_z * sd_z == disc:
                continue
            dm = disc % P
            if pow(dm, (P - 1) // 2, P) != 1:
                continue
            sd = pow(dm, (P + 1) // 4, P)
            assert (sd * sd) % P == dm
            inv2 = (P + 1) // 2
            u = ((-qa + sd) * inv2) % P
            assert (u * u + qa * u + qb) % P == 0
            b0, b1 = gauss_reduce_2d(P, u)
            g_bits = max(abs(b0).bit_length(), abs(b1).bit_length())
            for g0 in g0_list:
                for g1 in g1_list:
                    f = poly_add_z(poly_mul_z(g0, g0), poly_mul_z(g0, g1), 1, qa)
                    f = poly_add_z(f, poly_mul_z(g1, g1), 1, qb)
                    if len(f) != 7 or f[6] != 1 or f[0] == 0:
                        continue
                    lf = poly_log_l2(f)
                    af60 = approx_alpha(f, p60)
                    if lf + af60 > 3.2:
                        continue
                    g = poly_add_z(g0, g1, b1, -b0)
                    if g[-1] < 0:
                        g = [-c for c in g]
                    if g[0] == 0 or g[-1] == 0:
                        continue
                    lg = poly_log_l2(g)
                    ag60 = approx_alpha(g, p60)
                    if (lf + af60) + (lg - log_sqrt_p + ag60) > 2.2:
                        continue
                    rem = c3._poly_mod([c % P for c in f], [c % P for c in g], P)
                    if any(rem):
                        continue
                    if not is_irred_over_q_monic(f):
                        continue
                    if not is_irred_mod_p([c % P for c in g], P):
                        continue
                    af = approx_alpha(f)
                    ag = approx_alpha(g)
                    # Normalized log-size + alpha score (baseline log(sqrt(P)) subtracted so alpha and size are balanced)
                    score = (lf + af) + (lg - log_sqrt_p + ag)
                    candidates.append((score, af, ag, max(abs(c) for c in f), g_bits, qa, qb, f, g))
    candidates.sort(key=lambda x: x[0])
    return candidates[:top_k]


def main():
    import argparse
    ap = argparse.ArgumentParser(description="CP3-240 Conjugation polynomial selector")
    ap.add_argument("--top", type=int, default=1, help="Number of top candidates to print")
    ap.add_argument("--out", type=str, default="", help="Write the #1 ranked polynomial to this .poly file")
    args = ap.parse_args()
    top = find_best_conj_poly(top_k=max(args.top, 5))
    assert top, "no conjugation polynomial found"
    for idx, (score, af, ag, f_inf, g_bits, qa, qb, f, g) in enumerate(top[:args.top]):
        text = (
            f"# CP3-240 Conjugation poly #{idx+1}: Q(t)=t^2+({qa})t+({qb}), "
            f"rel_score={score:.2f}, alpha_f={af:.2f}, alpha_g={ag:.2f}, |f|_inf={f_inf}, g_bits={g_bits}\n"
            f"# Non-linear irreducible g mod n (Conjugation k=3); CADO-NFS las: -sqside 1 -I 12 -lpb0 29 -lpb1 30 -mfb0 87 -mfb1 90\n"
            f"n: {P}\n"
            f"skew: 1.0\n"
            f"poly0: {','.join(str(x) for x in f)}\n"
            f"poly1: {','.join(str(x) for x in g)}\n"
        )
        if args.out and idx == 0:
            Path(args.out).write_text(text)
        print(text, end="")


if __name__ == "__main__":
    main()
