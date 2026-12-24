#!/usr/bin/env python3
"""Clean-room MIT STNFS (Kim-Barbulescu) algebraic core & 4D norm sampler for MNT4-298.

MNT4-298 (retired libsnark / ark-mnt4-298, k = 4, 1,192-bit F_{p^4}):
  - p = x^2 + x + 1 (298b, p == 1 mod 16, p == 1 mod 3, p == 1 mod 5, p == 1 mod 7)
  - r = x^2 + 1     (298b prime, h = 1)
  - t = x + 1       (149b trace)
  - x = 0x1eef5546609756bec2a33f0dc9a1b671660000 = 2^17 * 3 * 7^2 * 43 * p_120

Key STNFS construction over K_2 = Q[s]/(s^2 - 17) (fundamental disc 17, smallest QNR mod p,
ring of integers O_{K_2} = Z[(1+s)/2], class number 1, fundamental unit 4+s of norm -1):
  - alpha = s (norm -17, QNR mod p -> alpha * (x/d) is a QNR in F_{p^2} -> defines F_{p^4}!)
  - g(Z) = Z^2 - s * (x / d)            (deg 2 over K_2; ||g|| ~ 149b - log2(d))
  - f(Z) = d^2 * Z^4 + s * d * Z^2 + 17 (deg 4 over K_2; Res_Z(g, f) == (17*p)^2 = 289*p^2 over K_2!)
  - Even in Z: exact C_2 automorphism Z -> -Z (and Frobenius order-4 C_4 in F_{p^4}!).

Note: x is divisible by 2^17 * 3 * 7^2 * 43, so small divisors d | x allow dividing
x by d (cutting N_g by ~2*log2(d) at the cost of up to ~4*log2(d) on N_f).
eval_norms_stnfs() below restricts to the index-2 subring Z[s] subset O_{K_2} = Z[(1+s)/2].

Zero external dependencies (pure Python 3.9+ stdlib).
"""
import argparse
import math
import random

# Exact ark-mnt4-298 / ecdlp.live parameters
P = 0x3bcf7bcd473a266249da7b0548ecaeec9635d1330ea41a9e35e51200e12c90cd65a71660001
A = 2
B = 0x3545a27639415585ea4d523234fc3edd2a2070a085c7b980f4e9cd21a515d4b0ef528ec0fd5
R = 0x3bcf7bcd473a266249da7b0548ecaeec9635cf44194fb494c07925d6ad3bb4334a400000001
GX = 0x7a2caf82a1ba85213fe6ca3875aee86aba8f73d69060c4079492b948dea216b5b9c8d2af46
GY = 0x2db619461cc82672f7f159fec2e89d0148dcc9862d36778c1afd96a71e29cba48e710a48ab2
X_PARAM = 0x1eef5546609756bec2a33f0dc9a1b671660000
D_DISC = 17  # smallest QNR mod p (s^2 = 17)

assert P == X_PARAM * X_PARAM + X_PARAM + 1
assert R == X_PARAM * X_PARAM + 1
assert pow(D_DISC, (P - 1) // 2, P) == P - 1
assert pow(-D_DISC % P, (P - 1) // 2, P) == P - 1


# ---------------- F_p, F_{p^2} = F_p[s]/(s^2 - 17), F_{p^4} = F_{p^2}[Z]/(Z^2 - s*x) ----------------
def fp2_add(u, v):
    return ((u[0] + v[0]) % P, (u[1] + v[1]) % P)


def fp2_sub(u, v):
    return ((u[0] - v[0]) % P, (u[1] - v[1]) % P)


def fp2_mul(u, v):
    return ((u[0] * v[0] + D_DISC * u[1] * v[1]) % P, (u[0] * v[1] + u[1] * v[0]) % P)


def fp2_conj(u):
    return (u[0], (-u[1]) % P)


def fp2_inv(u):
    norm = (u[0] * u[0] - D_DISC * u[1] * u[1]) % P
    inv = pow(norm, -1, P)
    return ((u[0] * inv) % P, ((-u[1]) * inv) % P)


def fp2_pow(u, e):
    res = (1, 0)
    b = u
    while e:
        if e & 1:
            res = fp2_mul(res, b)
        b = fp2_mul(b, b)
        e >>= 1
    return res


def fp4_add(u, v):
    return (fp2_add(u[0], v[0]), fp2_add(u[1], v[1]))


def fp4_sub(u, v):
    return (fp2_sub(u[0], v[0]), fp2_sub(u[1], v[1]))


def fp4_mul(u, v, xi):
    # (u0 + u1*Z)(v0 + v1*Z) mod (Z^2 - xi)
    return (
        fp2_add(fp2_mul(u[0], v[0]), fp2_mul(fp2_mul(u[1], v[1]), xi)),
        fp2_add(fp2_mul(u[0], v[1]), fp2_mul(u[1], v[0])),
    )


def fp4_pow(u, e, xi):
    res = ((1, 0), (0, 0))
    b = u
    while e:
        if e & 1:
            res = fp4_mul(res, b, xi)
        b = fp4_mul(b, b, xi)
        e >>= 1
    return res


# ---------------- E(F_p) ----------------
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
    return (x3, (lam * (x1 - x3) - y1) % P)


def ec_mul(k, Pt):
    acc = None
    b = Pt
    while k:
        if k & 1:
            acc = ec_add(acc, b)
        b = ec_add(b, b)
        k >>= 1
    return acc


# ---------------- Exact STNFS norms over K_2 = Q[s]/(s^2 - 17) ----------------
def k2_norm(u):
    # N_{K_2/Q}(u0 + u1*s) = u0^2 - 17*u1^2
    return u[0] * u[0] - D_DISC * u[1] * u[1]


def k2_mul_int(u, v):
    return (u[0] * v[0] + D_DISC * u[1] * v[1], u[0] * v[1] + u[1] * v[0])


def dickman_rho(u):
    """Numerical Dickman rho(u) via composite trapezoid rule on u*rho(u) = int_{u-1}^u rho(t) dt."""
    if u <= 1.0:
        return 1.0
    if u <= 2.0:
        return 1.0 - math.log(u)
    m = 200
    n_tot = int(math.ceil(u * m))
    h = 1.0 / m
    vals = [1.0] * (m + 1)
    for k in range(m + 1, n_tot + 1):
        uk = k * h
        if uk <= 2.0:
            vals.append(1.0 - math.log(uk))
            continue
        # Trapezoidal integral of vals[k-m .. k] with implicit endpoint rho(uk)
        s = 0.5 * vals[k - m] + sum(vals[k - m + 1:k])
        vals.append((h * s) / (uk - 0.5 * h))
    # Linear interpolation at exact u
    pos = u * m
    idx = int(pos)
    frac = pos - idx
    if idx + 1 >= len(vals):
        return vals[-1]
    return vals[idx] * (1.0 - frac) + vals[idx + 1] * frac


def eval_norms_stnfs(a, b, d=1):
    """Exact rational integer norms N_g(a + bZ) and N_f(a + bZ) for 4D element
    a = (a0, a1), b = (b0, b1) in the index-2 subring Z[s] subset O_{K_2} = Z[(1+s)/2]:
      g(Z) = Z^2 - s * (x / d)            -> N_{K_g/K_2}(a + bZ) = a^2 - b^2 * s * (x/d)
      f(Z) = d^2 * Z^4 + s * d * Z^2 + 17 -> N_{K_f/K_2}(a + bZ) = d^2*a^4 + s*d*a^2*b^2 + 17*b^4
    For homogeneous polynomial F(a, b) = b^deg * f(-a/b):
      g_hom(a, b) = a^2 - b^2 * s * (x / d)
      f_hom(a, b) = d^2 * a^4 + s * d * a^2 * b^2 + 17 * b^4
    Returns (|N_g|, |N_f|) in Z.
    """
    assert X_PARAM % d == 0
    xd = X_PARAM // d
    a2 = k2_mul_int(a, a)
    b2 = k2_mul_int(b, b)
    # g_hom = a^2 - xd * s * b^2
    sb2 = (D_DISC * b2[1], b2[0])
    ng_k2 = (a2[0] - xd * sb2[0], a2[1] - xd * sb2[1])
    # f_hom = d^2*a^4 + d*s*a^2*b^2 + 17*b^4
    a4 = k2_mul_int(a2, a2)
    b4 = k2_mul_int(b2, b2)
    a2b2 = k2_mul_int(a2, b2)
    sa2b2 = (D_DISC * a2b2[1], a2b2[0])
    d2 = d * d
    nf_k2 = (
        d2 * a4[0] + d * sa2b2[0] + D_DISC * b4[0],
        d2 * a4[1] + d * sa2b2[1] + D_DISC * b4[1],
    )
    return abs(k2_norm(ng_k2)), abs(k2_norm(nf_k2))


def sample_norms(d=1, H=32, trials=500, seed=298):
    rng = random.Random(seed)
    ng_bits = []
    nf_bits = []
    for _ in range(trials):
        a = (rng.randint(-H, H), rng.randint(-H, H))
        b = (rng.randint(-H, H), rng.randint(-H, H))
        if a == (0, 0) or b == (0, 0):
            continue
        if math.gcd(abs(a[0]), abs(a[1]), abs(b[0]), abs(b[1])) != 1:
            continue
        ng, nf = eval_norms_stnfs(a, b, d=d)
        ng_bits.append(math.log2(ng))
        nf_bits.append(math.log2(nf))
    ng_bits.sort()
    nf_bits.sort()
    med_g = ng_bits[len(ng_bits) // 2]
    med_f = nf_bits[len(nf_bits) // 2]
    return med_g, med_f, med_g + med_f


def selftest():
    # 1. Curve membership & prime order R * G == O
    G = (GX, GY)
    assert (GY * GY - (GX**3 + A * GX + B)) % P == 0
    assert ec_mul(R, G) is None
    assert ec_mul(1, G) is not None

    # 2. Tower F_{p^4} = F_{p^2}[Z]/(Z^2 - s*x) irreducibility & exact STNFS relation
    xi = (0, X_PARAM % P)  # s * x in F_{p^2}
    # xi is non-square in F_{p^2} iff xi^((p^2 - 1)/2) == -1
    assert fp2_pow(xi, (P * P - 1) // 2) == (P - 1, 0), "s*x is not a QNR in F_{p^2}!"
    # Z^2 = xi satisfies Z^4 + s*Z^2 + 17 == 0 (mod p)
    z2 = xi
    z4 = fp2_mul(z2, z2)
    sz2 = fp2_mul((0, 1), z2)
    check = fp2_add(fp2_add(z4, sz2), (17, 0))
    assert check == (0, 0), f"f(Z) != 0 mod p: {check}"

    # 3. Verify Frobenius order 4 in F_{p^4} (Z -> p-th power maps Z to +-s*Z? Actually Z^p = xi^((p-1)/2)*Z!)
    # Because N(xi) = -17*x^2 is QNR mod p, xi^((p^2 - 1)/2) = -1 => Z^(p^2) = -Z, order-4 C_4!
    Z = ((0, 0), (1, 0))
    assert fp4_pow(Z, P * P, xi) == ((0, 0), (P - 1, 0))
    assert fp4_pow(Z, P**4, xi) == Z

    # 4. Verify common root holds for divisors d | x (d in {1, 2, 4, 8, 16, 42, 43})
    for d in (1, 2, 4, 8, 16, 42, 43):
        assert X_PARAM % d == 0
        xd = X_PARAM // d
        xi_d = (0, xd % P)
        # f(Z) = d^2*Z^4 + s*d*Z^2 + 17 evaluated at Z^2 = s*(x/d)
        t4 = fp2_mul((d * d % P, 0), fp2_mul(xi_d, xi_d))
        t2 = fp2_mul((0, d % P), xi_d)
        assert fp2_add(fp2_add(t4, t2), (17, 0)) == (0, 0)

    # 5. Verify exact resultant over K_2: for g(Z) = Z^2 - s*x (roots +-r0),
    #    f(+-r0) = 17*(x^2 + x + 1) = 17*p, so Res_Z(g, f) = (17*p)^2 = 289*p^2
    #    and N_{K_2/Q}(Res_Z(g, f)) = 289^2 * p^4.
    f_at_r0 = k2_mul_int((1, 0), (X_PARAM * X_PARAM * D_DISC, 0))
    f_at_r0 = (f_at_r0[0] + X_PARAM * D_DISC + D_DISC, f_at_r0[1])
    assert f_at_r0 == (17 * P, 0)
    res_k2 = k2_mul_int(f_at_r0, f_at_r0)
    assert res_k2 == (289 * P * P, 0)
    assert k2_norm(res_k2) == (289 * 289) * (P ** 4)
    # Also confirm fundamental unit 4 + s of Q(sqrt(17)) has norm -1
    assert k2_norm((4, 1)) == -1

    # 6. Check divisor-d norm trade-off
    mg1, mf1, tot1 = sample_norms(d=1, H=32, trials=300)
    mg16, mf16, tot16 = sample_norms(d=16, H=32, trials=300)
    print(f"[PASS] mnt4_298_algebra selftest: R*G==O, K_2(disc=17) + F_{{p^4}} Z^2-s*x QNR, "
          f"f(Z)=d^2*Z^4+s*d*Z^2+17 == 0 (mod p) for 7 divisors d|x, C_4 Frobenius OK! "
          f"(H=32 norms: d=1 -> Ng={mg1:.0f}b Nf={mf1:.0f}b tot={tot1:.0f}b | "
          f"d=16 -> Ng={mg16:.0f}b Nf={mf16:.0f}b tot={tot16:.0f}b)")


def bench():
    print("=== MNT4-298 STNFS Norm Trade-off (H=32, 500 samples, B=(34,33)) ===")
    print("  d        log2(d)   med Ng    med Nf    Ng+Nf    log10(rho*rho)")
    rows = []
    for d in (1, 2, 4, 8, 16, 48, 64, 196, 1024, 16384, 131072, 131072 * 3, 131072 * 3 * 49, 131072 * 3 * 49 * 43):
        if X_PARAM % d != 0:
            continue
        mg, mf, tot = sample_norms(d=d, H=32, trials=500)
        lr = math.log10(dickman_rho(mg / 34.0) * dickman_rho(mf / 33.0))
        rows.append((d, mg, mf, tot, lr))
        print(f"  {d:<10d} {math.log2(d):5.1f}     {mg:5.1f}b    {mf:5.1f}b    {tot:5.1f}b      {lr:6.2f}")
    d1, mg1, mf1, _, r1 = rows[0]
    dm, mgm, mfm, _, rm = rows[-1]
    best = max(rows, key=lambda x: x[4])
    print(f"  Note: x = 2^17 * 3 * 7^2 * 43 * p_120; d={dm:,} cuts Ng {mg1:.1f}b->{mgm:.1f}b (+{mfm - mf1:.1f}b on Nf),")
    print(f"        but intermediate d={best[0]} (log10={best[4]:.2f}) wins over d={d1} ({r1:.2f}, "
          f"{10 ** (best[4] - r1):.2f}x) and d={dm:,} ({rm:.2f}, {10 ** (best[4] - rm):.2f}x).")


def main():
    ap = argparse.ArgumentParser(description="MNT4-298 STNFS algebraic core & 4D norm sampler")
    ap.add_argument("cmd", nargs="?", default="selftest", choices=("selftest", "bench"))
    args = ap.parse_args()
    if args.cmd == "bench":
        bench()
    else:
        selftest()


if __name__ == "__main__":
    main()
