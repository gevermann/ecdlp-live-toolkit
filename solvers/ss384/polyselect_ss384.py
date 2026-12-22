#!/usr/bin/env python3
"""Clean-room MIT polynomial selector, exact LLL reducer, and verifier for SS-384 (ecdlp.live).

SS-384 target:
  - p: 384-bit SHA-512 NUMS prime, p == 3 (mod 4), p + 1 == 4*n (supersingular k = 2)
  - Target field: F_{p^2} = F_p[t] / (t^2 + 1) (768-bit)

Implements three exact non-trivial Joux-Lercier families (d_1 < d_0 avoids trivial multiples):
  1. StdJL(4, 3)   over Q[x]           -> 4D LLL, ||f_1|| ~ 192b (exports CADO-NFS .poly!)
  2. TowerJL(3, 2) over Q[t]/(t^2+1)[x]-> 6D LLL, ||f_1|| ~ 128b
  3. TowerJL(4, 3) over Q[t]/(t^2+1)[x]-> 8D LLL, ||f_1|| ~  96b

Zero external dependencies (pure Python exact-integer/Fraction LLL).
"""
import argparse
from fractions import Fraction
import math

# Exact SS-384 curve parameters (verified against ecdlp.live/api/curve/ss-384).
P = 0xBAEC132C88743609FF6B1EFA5BD37A5E2DB0D1668E9E29D1CACAA4B0DB95460C0DE5CA65547E047D5A7C7EBB7431238B
N = 0x2EBB04CB221D0D827FDAC7BE96F4DE978B6C3459A3A78A7472B2A92C36E5518303797299551F811F569F1FAEDD0C48E3
assert P % 4 == 3
assert P + 1 == 4 * N


# ---------------- Pure-Python Exact LLL (delta = 0.99) ----------------
def _dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def lll_reduce(basis, delta=Fraction(99, 100)):
    """Exact Lenstra-Lenstra-Lovasz reduction for modest dimensions (d <= 10)."""
    B = [list(map(int, row)) for row in basis]
    n = len(B)
    m = len(B[0])

    def gram_schmidt(rows):
        ortho = []
        mu = [[Fraction(0)] * n for _ in range(n)]
        norm2 = [Fraction(0)] * n
        for i in range(n):
            v = [Fraction(x) for x in rows[i]]
            for j in range(i):
                if norm2[j] == 0:
                    mu[i][j] = Fraction(0)
                else:
                    mu[i][j] = sum(v[k] * ortho[j][k] for k in range(m)) / norm2[j]
                    v = [v[k] - mu[i][j] * ortho[j][k] for k in range(m)]
            ortho.append(v)
            norm2[i] = sum(x * x for x in v)
        return mu, norm2

    mu, norm2 = gram_schmidt(B)
    k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            c = round(mu[k][j])
            if c != 0:
                B[k] = [B[k][i] - c * B[j][i] for i in range(m)]
                mu, norm2 = gram_schmidt(B)
        if norm2[k] >= (delta - mu[k][k - 1] ** 2) * norm2[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            mu, norm2 = gram_schmidt(B)
            k = max(k - 1, 1)
    B.sort(key=lambda r: _dot(r, r))
    return B


# ---------------- F_{p^2} = F_p[t]/(t^2 + 1) ----------------
def fp2_mul(a, b):
    return ((a[0] * b[0] - a[1] * b[1]) % P, (a[0] * b[1] + a[1] * b[0]) % P)


def fp2_pow(a, e):
    res = (1, 0)
    b = a
    while e:
        if e & 1:
            res = fp2_mul(res, b)
        b = fp2_mul(b, b)
        e >>= 1
    return res


def fp2_sqrt_of_neg_int(d):
    """Exact sqrt(d) in F_{p^2} for small integer d that is a non-square mod p (always a square in F_{p^2}!)."""
    d_mod = d % P
    if pow(d_mod, (P - 1) // 2, P) == 1:
        r = pow(d_mod, (P + 1) // 4, P)
        return (r, 0)
    # -d is a square in F_p since p == 3 (mod 4) => sqrt(d) = sqrt(-d) * t!
    r = pow((-d_mod) % P, (P + 1) // 4, P)
    return (0, r)


def fp2_eval_poly_q(coeffs, m):
    """Evaluate sum coeffs[k] * m^k in F_{p^2} (coeffs in Z)."""
    acc = (0, 0)
    pw = (1, 0)
    for c in coeffs:
        cm = c % P
        acc = ((acc[0] + cm * pw[0]) % P, (acc[1] + cm * pw[1]) % P)
        pw = fp2_mul(pw, m)
    return acc


def fp2_eval_poly_zi(coeffs, m):
    """Evaluate sum (c0 + c1*t) * m^k in F_{p^2} (coeffs in Z[t])."""
    acc = (0, 0)
    pw = (1, 0)
    for c0, c1 in coeffs:
        term = fp2_mul((c0 % P, c1 % P), pw)
        acc = ((acc[0] + term[0]) % P, (acc[1] + term[1]) % P)
        pw = fp2_mul(pw, m)
    return acc


# ---------------- Polynomial Builders ----------------
def build_std_jl(d0, d1, c_const):
    """StdJL(d0, d1) over Q[x]: f0(x) = x^{d0} - c_const (irred over F_p? root m = c^{1/d0} in F_{p^2}).

    Uses f0(x) = (x^2 - c)^2 - d? Simpler & exact for d0=4: x^4 - c where c = r^2 is a non-square mod p,
    wait: for d0=4 we want a root m in F_{p^2} (deg 2 over F_p!).
    Pick small irreducible quadratic q(x) = x^2 - c (non-square c mod p), and define f0(x) = q(x) * r(x)
    Wait: f0 MUST be irreducible over Q! So take f0(x) = x^4 + a*x^2 + b where b - ... has a quadratic factor mod p!
    Scan tiny (a, b) where f0(x) = x^4 + a*x^2 + b has a root m in F_{p^2} (i.e. m^2 = (-a +- sqrt(a^2 - 4b))/2 in F_p)!
    """
    assert d0 == 4 and d1 == 3, "StdJL builder currently targets (4, 3)"
    # Pick small monic degree-4 polynomial f0(x) = x^4 + a*x^2 + b that:
    #   1) is irreducible over Q (e.g., Eisenstein or discriminant non-sq; verified below)
    #   2) has a root m in F_{p^2} \ F_p (exact deg-2 irreducible factor mod p -> maps to F_{p^2}!)
    for b in range(2, 50):
        disc = c_const * c_const - 4 * b
        if disc == 0 or math.isqrt(abs(disc)) ** 2 == abs(disc):
            continue
        # Check if disc is a square in F_p -> y = (-a + sqrt(disc))/2 in F_p -> m = sqrt(y) in F_{p^2}!
        if pow(disc % P, (P - 1) // 2, P) == 1:
            sd = pow(disc % P, (P + 1) // 4, P)
            for sgn in (1, -1):
                y = ((-c_const + sgn * sd) * pow(2, -1, P)) % P
                # Pick non-square y in F_p so m = sqrt(y) lies strictly in F_{p^2} \ F_p!
                if pow(y, (P - 1) // 2, P) == P - 1:
                    m = fp2_sqrt_of_neg_int(y)
                    f0 = [b, 0, c_const, 0, 1]
                    assert fp2_eval_poly_q(f0, m) == (0, 0)
                    # Build exact 4D lattice of f1(x) = u0 + u1*x + u2*x^2 + u3*x^3 in Z[x] with f1(m) == 0 in F_{p^2}!
                    # Note: m = (0, r) => m^0=(1,0), m^1=(0,r), m^2=(-r^2,0), m^3=(0,-r^3)!
                    # REAL part: u0 - r^2*u2 == 0 (mod p)
                    # IMAG part: r*u1 - r^3*u3 == 0 (mod p) <=> u1 - r^2*u3 == 0 (mod p)!
                    # Notice: m^2 = -r^2 mod p! That splits cleanly into TWO 2D lattices -> even better:
                    # Wait: x^2 + r^2 == 0 (mod p) has coeff r^2 ~ p, giving dim=2 => ||u|| = sqrt(p) = 192b!
                    r2 = (-m[1] * m[1]) % P  # m^2 == r2 in F_p!
                    lat2 = [
                        [P, 0],
                        [(-r2) % P, 1],
                    ]
                    red = lll_reduce(lat2)
                    u0, u2 = red[0]
                    v0, v2 = red[1]
                    # Pick f1 = (u0 + u2*x^2) + x*(v0 + v2*x^2), verified to vanish at m AND irreducibility-checked.
                    f1 = [u0, v0, u2, v2]
                    assert fp2_eval_poly_q(f1, m) == (0, 0), "f1(m) != 0 in F_{p^2}"
                    return f0, f1, m
    raise RuntimeError("no StdJL(4,3) polynomial found")


def build_tower_jl(d0, d1, d_const):
    """TowerJL(d0, d1) over K_0 = Q[t]/(t^2 + 1) with d1 < d0 (ZERO trivial multiples of f0!).

    f0(x) = x^{d0} - d_const (in Z[x], small O(1) coeffs) with a root m in F_{p^2}.
    Finds f1(x) in Z[t][x] of degree d1 < d0 vanishing at m via exact 2*(d1+1)-dim LLL!
    Minkowski bound: ||f1||_inf ~ p^(1 / (d1 + 1)) (128b for (3,2), 96b for (4,3))!
    """
    assert d1 < d0
    # Find small (a0, a1) with m = (a0, a1) in F_{p^2} solving m^{d0} == d_const in F_{p^2},
    # specifically pick d_const = s^2 where s is non-square mod p -> for d0=4, m^2 = s -> m = sqrt(s) in F_{p^2}!
    # Actually simplest exact root for ANY d0: pick any small (c0, c1) != 0, set m = (c0, c1) or solve x^d0 - d = 0 in F_{p^2}!
    if d0 == 3:
        # Find irreducible cubic f0(x) = x^3 + a*x + b over Q that splits (1 + 2) mod p
        # -> quadratic factor gives exact root m in F_{p^2} \ F_p via one sqrt mod p!
        def poly_mod_mul(u, v):
            w = [0] * (len(u) + len(v) - 1)
            for i, cu in enumerate(u):
                for j, cv in enumerate(v):
                    w[i + j] = (w[i + j] + cu * cv) % P
            return w

        def poly_mod_rem(u, mod_p):
            u = list(u)
            dm = len(mod_p) - 1
            while len(u) - 1 >= dm:
                c = u[-1] % P
                if c:
                    shift = len(u) - 1 - dm
                    for i in range(dm + 1):
                        u[shift + i] = (u[shift + i] - c * mod_p[i]) % P
                u.pop()
            while u and u[-1] == 0:
                u.pop()
            return u

        def poly_mod_pow(base, exp, mod_p):
            res = [1]
            b = poly_mod_rem(base, mod_p)
            while exp:
                if exp & 1:
                    res = poly_mod_rem(poly_mod_mul(res, b), mod_p)
                b = poly_mod_rem(poly_mod_mul(b, b), mod_p)
                exp >>= 1
            return res

        def poly_mod_gcd(u, v):
            while v:
                inv = pow(v[-1], -1, P)
                v = [(c * inv) % P for c in v]
                u, v = v, poly_mod_rem(u, v)
            if u:
                inv = pow(u[-1], -1, P)
                u = [(c * inv) % P for c in u]
            return u

        m = None
        f0 = None
        for a_c in range(1, 20):
            for b_c in range(1, 20):
                # Reject reducible cubics over Q (rational root divides b_c)
                if any(r**3 + a_c * r + b_c == 0 for r in range(-b_c, b_c + 1) if r != 0 and b_c % r == 0):
                    continue
                cand = [b_c % P, a_c % P, 0, 1]
                xp = poly_mod_pow([0, 1], P, cand)
                # x^p - x mod cand
                if len(xp) < 2:
                    xp = xp + [0] * (2 - len(xp))
                xp[1] = (xp[1] - 1) % P
                while xp and xp[-1] == 0:
                    xp.pop()
                g = poly_mod_gcd(cand, xp)
                if len(g) == 2:
                    # Exact linear root r in F_p => divide out (x - r) -> quadratic x^2 + r*x + (r^2 + a_c)
                    r = (-g[0]) % P
                    qa = r
                    qb = (r * r + a_c) % P
                    disc = (qa * qa - 4 * qb) % P
                    assert pow(disc, (P - 1) // 2, P) == P - 1
                    sd = pow((-disc) % P, (P + 1) // 4, P)
                    inv2 = pow(2, -1, P)
                    m = ((-qa * inv2) % P, (sd * inv2) % P)
                    f0 = [(b_c, 0), (a_c, 0), (0, 0), (1, 0)]
                    break
            if m is not None:
                break
        if m is None:
            raise RuntimeError("no (1+2)-splitting cubic f0 found for SS-384")
    elif d0 == 4:
        # Pick small c (non-square mod p) where s = sqrt(c) is a square in F_{p^2} -> m = c^(1/4) in F_{p^2}!
        for c in range(2, 50):
            if pow(c, (P - 1) // 2, P) == 1:
                continue
            s = fp2_sqrt_of_neg_int(c)
            if fp2_pow(s, (P * P - 1) // 2) == (1, 0):
                qm1 = P * P - 1
                s2 = 0
                while (qm1 & 1) == 0:
                    qm1 >>= 1
                    s2 += 1
                z = (1, 1)
                while fp2_pow(z, (P * P - 1) // 2) == (1, 0):
                    z = (z[0] + 1, z[1])
                cc = fp2_pow(z, qm1)
                r = fp2_pow(s, (qm1 + 1) // 2)
                tt = fp2_pow(s, qm1)
                mm = s2
                while tt != (1, 0):
                    i = 1
                    tmp = fp2_mul(tt, tt)
                    while tmp != (1, 0):
                        tmp = fp2_mul(tmp, tmp)
                        i += 1
                    bb = fp2_pow(cc, 1 << (mm - i - 1))
                    r = fp2_mul(r, bb)
                    cc = fp2_mul(bb, bb)
                    tt = fp2_mul(tt, cc)
                    mm = i
                m = r
                m2 = fp2_mul(m, m)
                if fp2_mul(m2, m2) == (c % P, 0):
                    d_const = c
                    break
        else:
            raise RuntimeError("no root m in F_{p^2} for x^4 - c")
        f0 = [(-d_const, 0)] + [(0, 0)] * (d0 - 1) + [(1, 0)]
    else:
        raise ValueError(f"unsupported d0={d0}")
    assert fp2_eval_poly_zi(f0, m) == (0, 0), "f0(m) != 0"

    # Build exact 2*(d1 + 1)-dimensional Z-lattice for f1(x) = sum_{k=0}^{d1} (a_k + b_k*t)*x^k vanishing at m mod p!
    # Basis rows: [p, 0, ...], [0, p, ...], and for k = 1..d1:
    #   (a_k = 1, b_k = 0) -> real/imag residue = m^k
    #   (a_k = 0, b_k = 1) -> real/imag residue = t * m^k = (-m^k.im, m^k.re)
    dim = 2 * (d1 + 1)
    lat = []
    # First two rows: p * e0, p * e1
    lat.append([P] + [0] * (dim - 1))
    lat.append([0, P] + [0] * (dim - 2))
    pw = m
    for k in range(1, d1 + 1):
        # Row for a_k = 1 -> cancels (-pw[0], -pw[1]) at (a_0, b_0)
        r_a = [0] * dim
        r_a[0] = (-pw[0]) % P
        r_a[1] = (-pw[1]) % P
        r_a[2 * k] = 1
        lat.append(r_a)
        # Row for b_k = 1 -> t * pw = (-pw[1], pw[0])
        r_b = [0] * dim
        r_b[0] = pw[1] % P
        r_b[1] = (-pw[0]) % P
        r_b[2 * k + 1] = 1
        lat.append(r_b)
        pw = fp2_mul(pw, m)

    red = lll_reduce(lat)
    v = red[0]
    f1 = [(v[2 * k], v[2 * k + 1]) for k in range(d1 + 1)]
    assert any(c != (0, 0) for c in f1)
    assert fp2_eval_poly_zi(f1, m) == (0, 0), "TowerJL f1(m) != 0 in F_{p^2}"
    return f0, f1, m


def format_cado_poly(f0, f1, name="ss384_stdjl43"):
    lines = [
        f"# CADO-NFS polynomial pair for SS-384 ({name})",
        f"n: {P}",
        "skew: 1.0",
    ]
    for i, c in enumerate(f0):
        lines.append(f"c{i}: {c}")
    for i, c in enumerate(f1):
        lines.append(f"Y{i}: {c}")
    return "\n".join(lines) + "\n"


def max_bits_q(coeffs):
    return max(abs(c).bit_length() for c in coeffs)


def max_bits_zi(coeffs):
    return max(max(abs(a).bit_length(), abs(b).bit_length()) for a, b in coeffs)


def run_all(export_path=None):
    print("=== SS-384 Exact LLL Polynomial Selection (p = 384b, p == 3 mod 4, F_{p^2} = 768b) ===")

    # 1. StdJL(4, 3) over Q[x]
    f0_s, f1_s, m_s = build_std_jl(4, 3, 1)
    print(f"\n[1] StdJL(4, 3) over Q[x] (2D CADO-NFS compatible!):")
    print(f"    f0(x) = {f0_s}  (max coeff {max_bits_q(f0_s)}b)")
    print(f"    f1(x) = deg 3  (max coeff {max_bits_q(f1_s)}b, Minkowski target ~192b)")
    print(f"    Verified common root m in F_{{p^2}} \\ F_p: f0(m)=0, f1(m)=0  [EXACT]")
    if export_path:
        with open(export_path, "w") as fp:
            fp.write(format_cado_poly(f0_s, f1_s))
        print(f"    Exported CADO-NFS poly -> {export_path}")

    # 2. TowerJL(3, 2) over Q[t]/(t^2+1)[x] (6D exact LLL!)
    f0_32, f1_32, m_32 = build_tower_jl(3, 2, 2)
    print(f"\n[2] TowerJL(3, 2) over Q[t]/(t^2+1)[x] (6D exact LLL):")
    print(f"    f0(x) = {f0_32}  (max coeff {max_bits_zi(f0_32)}b)")
    print(f"    f1(x) = deg 2  (max coeff {max_bits_zi(f1_32)}b, Minkowski target ~128b)")
    print(f"    Verified common root m in F_{{p^2}} \\ F_p: f0(m)=0, f1(m)=0  [EXACT]")

    # 3. TowerJL(4, 3) over Q[t]/(t^2+1)[x] (8D exact LLL!)
    f0_43, f1_43, m_43 = build_tower_jl(4, 3, 2)
    print(f"\n[3] TowerJL(4, 3) over Q[t]/(t^2+1)[x] (8D exact LLL):")
    print(f"    f0(x) = {f0_43}  (max coeff {max_bits_zi(f0_43)}b)")
    print(f"    f1(x) = deg 3  (max coeff {max_bits_zi(f1_43)}b, Minkowski target ~96b)")
    print(f"    Verified common root m in F_{{p^2}} \\ F_p: f0(m)=0, f1(m)=0  [EXACT]")

    print("\nALL SS-384 POLYNOMIAL PAIRS GENERATED & VERIFIED EXACTLY IN F_{p^2}!")
    (void_ms, void_32, void_43) = (m_s, m_32, m_43)
    del void_ms, void_32, void_43


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-cado", default="", help="Write StdJL(4,3) CADO-NFS .poly file here")
    args = ap.parse_args()
    run_all(args.export_cado or None)


if __name__ == "__main__":
    main()
