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


# ---------------- Maximal order O_{K_2} = Z[w], w = (1 + s)/2 (w^2 = w + 4) ----------------
OK2_S = (-1, 2)       # s = -1 + 2*w
OK2_EPS = (3, 2)      # fundamental unit 4 + s = 3 + 2*w, N(eps) = -1
OK2_EPS_INV = (-5, 2) # -(4 - s) = -5 + 2*w, eps * eps_inv = 1


def ok2_add(u, v):
    return (u[0] + v[0], u[1] + v[1])


def ok2_sub(u, v):
    return (u[0] - v[0], u[1] - v[1])


def ok2_mul(u, v):
    # (u0 + u1*w)(v0 + v1*w) with w^2 = w + 4
    return (u[0] * v[0] + 4 * u[1] * v[1], u[0] * v[1] + u[1] * v[0] + u[1] * v[1])


def ok2_conj(u):
    # conjugate(u0 + u1*w) = (u0 + u1) - u1*w
    return (u[0] + u[1], -u[1])


def ok2_norm(u):
    # N_{K_2/Q}(u0 + u1*w) = u0^2 + u0*u1 - 4*u1^2
    return u[0] * u[0] + u[0] * u[1] - 4 * u[1] * u[1]


def ok2_pow(u, e):
    res = (1, 0)
    b = u
    while e > 0:
        if e & 1:
            res = ok2_mul(res, b)
        b = ok2_mul(b, b)
        e >>= 1
    return res


def ok2_from_zs(u):
    # u0 + u1*s = (u0 - u1) + 2*u1*w
    return (u[0] - u[1], 2 * u[1])


def ok2_to_zs(u):
    # Exact conversion to 1/2 Z[s]: returns (num0, num1, denom) with denom in {1, 2}
    if (u[1] & 1) == 0:
        k = u[1] >> 1
        return (u[0] + k, k, 1)
    return (2 * u[0] + u[1], u[1], 2)


def ok2_divexact(num, den):
    n = ok2_norm(den)
    if n == 0:
        raise ZeroDivisionError("division by zero in O_{K_2}")
    prod = ok2_mul(num, ok2_conj(den))
    if prod[0] % n != 0 or prod[1] % n != 0:
        raise ValueError(f"{den} does not divide {num} in O_{{K_2}}")
    return (prod[0] // n, prod[1] // n)


def ok2_balance_unit(u, max_steps=24):
    """Multiply u in O_{K_2} by fundamental unit powers eps^k to balance |sigma_1(u)| and |sigma_2(u)|."""
    s17 = math.sqrt(float(D_DISC))
    w1, w2 = 0.5 * (1.0 + s17), 0.5 * (1.0 - s17)

    def _sup(v):
        return max(abs(v[0] + v[1] * w1), abs(v[0] + v[1] * w2))

    best = u
    best_sup = _sup(u)
    for step in (OK2_EPS, OK2_EPS_INV):
        cur = u
        for _ in range(max_steps):
            cur = ok2_mul(cur, step)
            s = _sup(cur)
            if s < best_sup:
                best_sup = s
                best = cur
    return best


def ok2_to_fp2(u):
    """Map u0 + u1*w in O_{K_2} into F_{p^2} = F_p[s]/(s^2 - 17) via w = (1+s)/2."""
    inv2 = (P + 1) >> 1
    c0 = (u[0] + u[1] * inv2) % P
    c1 = (u[1] * inv2) % P
    return (c0, c1)


def balanced_ok2_divisors():
    """Key split/unit-balanced O_{K_2} divisors of X_PARAM = 2^17 * 3 * 7^2 * 43 * p_120."""
    pi2 = (1, 1)    # N = -2
    pi43 = (7, -4)  # N = -43
    return {
        "1": (1, 0),
        "196": (196, 0),
        "784": (784, 0),
        "1024": (1024, 0),
        "bal_pi2_9_pi43": ok2_balance_unit(ok2_mul(ok2_pow(pi2, 9), pi43)),
        "bal_pi2_10_3_7": ok2_balance_unit(ok2_mul(ok2_pow(pi2, 10), (21, 0))),
    }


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


def eval_norms_ok2(a, b, d1=(1, 0), d2=(1, 0)):
    """Exact rational integer norms N_g(a + bZ) and N_f(a + bZ) over the maximal order
    O_{K_2} = Z[w] (w = (1+s)/2, w^2 = w + 4) for factorized divisor d = d_1 * d_2:
      d_1 | X_PARAM in O_{K_2} (q_x = X_PARAM / d_1), d_2 in O_{K_2} (default 1)
      g_hom(a, b) = d_2 * a^2 - s * q_x * b^2
      f_hom(a, b) = (d_1 * d_2)^2 * a^4 + s * (d_1 * d_2) * a^2 * b^2 + 17 * b^4
    Satisfies Res_Z(g, f) = 289 * d_2^4 * p^2 in O_{K_2}.
    """
    qx = ok2_divexact((X_PARAM, 0), d1)
    d = ok2_mul(d1, d2)
    d_sq = ok2_mul(d, d)
    a2 = ok2_mul(a, a)
    b2 = ok2_mul(b, b)
    sqxb2 = ok2_mul(ok2_mul(OK2_S, qx), b2)
    d2a2 = ok2_mul(d2, a2)
    ng_k2 = ok2_sub(d2a2, sqxb2)
    a4 = ok2_mul(a2, a2)
    b4 = ok2_mul(b2, b2)
    a2b2 = ok2_mul(a2, b2)
    t4 = ok2_mul(d_sq, a4)
    t2 = ok2_mul(ok2_mul(OK2_S, d), a2b2)
    t0 = (D_DISC * b4[0], D_DISC * b4[1])
    nf_k2 = ok2_add(ok2_add(t4, t2), t0)
    return abs(ok2_norm(ng_k2)), abs(ok2_norm(nf_k2))


def sample_norms_ok2(d1=(1, 0), d2=(1, 0), H=32, H1=None, trials=500, seed=298):
    rng = random.Random(seed)
    h1 = H if H1 is None else H1
    ng_bits = []
    nf_bits = []
    for _ in range(trials):
        a = (rng.randint(-H, H), rng.randint(-h1, h1))
        b = (rng.randint(-H, H), rng.randint(-h1, h1))
        if a == (0, 0) or b == (0, 0):
            continue
        if math.gcd(abs(a[0]), abs(a[1]), abs(b[0]), abs(b[1])) != 1:
            continue
        ng, nf = eval_norms_ok2(a, b, d1=d1, d2=d2)
        ng_bits.append(math.log2(ng))
        nf_bits.append(math.log2(nf))
    ng_bits.sort()
    nf_bits.sort()
    med_g = ng_bits[len(ng_bits) // 2]
    med_f = nf_bits[len(nf_bits) // 2]
    return med_g, med_f, med_g + med_f


def sample_norms(d=1, H=32, H1=None, trials=500, seed=298):
    rng = random.Random(seed)
    h1 = H if H1 is None else H1
    ng_bits = []
    nf_bits = []
    for _ in range(trials):
        a = (rng.randint(-H, H), rng.randint(-h1, h1))
        b = (rng.randint(-H, H), rng.randint(-h1, h1))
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

    # 5. Verify exact resultant over K_2 and O_{K_2}: for g(Z) = Z^2 - s*x (roots +-r0),
    #    f(+-r0) = 17*(x^2 + x + 1) = 17*p, so Res_Z(g, f) = (17*p)^2 = 289*p^2
    #    and N_{K_2/Q}(Res_Z(g, f)) = 289^2 * p^4.
    f_at_r0 = k2_mul_int((1, 0), (X_PARAM * X_PARAM * D_DISC, 0))
    f_at_r0 = (f_at_r0[0] + X_PARAM * D_DISC + D_DISC, f_at_r0[1])
    assert f_at_r0 == (17 * P, 0)
    res_k2 = k2_mul_int(f_at_r0, f_at_r0)
    assert res_k2 == (289 * P * P, 0)
    assert k2_norm(res_k2) == (289 * 289) * (P ** 4)
    # Also confirm fundamental unit 4 + s = 3 + 2w of Q(sqrt(17)) has norm -1
    assert k2_norm((4, 1)) == -1
    assert ok2_norm(OK2_EPS) == -1
    assert ok2_mul(OK2_EPS, OK2_EPS_INV) == (1, 0)

    # 6. Maximal order O_{K_2} = Z[w] (w = (1+s)/2) consistency, d = d1*d2 splits & Res_Z(g, f)
    for d in (1, 16, 196):
        for a, b in (((3, -5), (7, 2)), ((-11, 4), (1, -9))):
            assert eval_norms_ok2(ok2_from_zs(a), ok2_from_zs(b), (d, 0), (1, 0)) == eval_norms_stnfs(a, b, d=d)
    divs = balanced_ok2_divisors()
    for d1, d2 in (
        (divs["bal_pi2_9_pi43"], (1, 0)),
        (divs["bal_pi2_10_3_7"], (1, 0)),
        ((49, 0), (4, 0)),
        ((784, 0), (7, -4)),
    ):
        qx = ok2_divexact((X_PARAM, 0), d1)
        assert ok2_mul(d1, qx) == (X_PARAM, 0)
        d = ok2_mul(d1, d2)
        d1_f = ok2_to_fp2(d1)
        d2_f = ok2_to_fp2(d2)
        d_f = fp2_mul(d1_f, d2_f)
        xi_split = fp2_mul(fp2_mul((0, 1), ok2_to_fp2(qx)), fp2_inv(d2_f))
        t4 = fp2_mul(fp2_mul(d_f, d_f), fp2_mul(xi_split, xi_split))
        t2 = fp2_mul(fp2_mul((0, 1), d_f), xi_split)
        assert fp2_add(fp2_add(t4, t2), (D_DISC, 0)) == (0, 0), f"f(Z) != 0 mod p for d1={d1}, d2={d2}"
        # Exact resultant in O_{K_2}: Res_Z(d2 Z^2 - s*qx, d^2 Z^4 + s*d Z^2 + 17) = 289 * d2^4 * p^2
        s_qx = ok2_mul(OK2_S, qx)
        term_sum = ok2_add(
            ok2_add(ok2_mul(ok2_mul(d, d), ok2_mul(s_qx, s_qx)),
                    ok2_mul(ok2_mul(d2, d), ok2_mul(OK2_S, s_qx))),
            ok2_mul((D_DISC, 0), ok2_mul(d2, d2)),
        )
        res_ok2 = ok2_mul(term_sum, term_sum)
        d2_4 = ok2_pow(d2, 4)
        exp_res = (289 * P * P * d2_4[0], 289 * P * P * d2_4[1])
        assert res_ok2 == exp_res, f"Res_Z(g, f) mismatch for d1={d1}, d2={d2}"
        assert ok2_norm(res_ok2) == (289 * 289) * (ok2_norm(d2) ** 4) * (P ** 4)

    # 7. Check divisor-d norm trade-off (Z[s] vs O_{K_2})
    mg1, mf1, tot1 = sample_norms(d=1, H=32, trials=300)
    mg16, mf16, tot16 = sample_norms(d=16, H=32, trials=300)
    mg_ok, mf_ok, tot_ok = sample_norms_ok2(d1=divs["bal_pi2_10_3_7"], d2=(1, 0), H=32, trials=300)
    print(f"[PASS] mnt4_298_algebra selftest: R*G==O, K_2(disc=17) & O_{{K_2}}=Z[(1+s)/2] + F_{{p^4}} Z^2-s*x QNR, "
          f"f(Z)=d^2*Z^4+s*d*Z^2+17 == 0 (mod p) + Res_Z(g,f)=289*d2^4*p^2 verified! "
          f"(H=32 norms: Z[s] d=1 -> {tot1:.0f}b, d=16 -> {tot16:.0f}b | "
          f"O_{{K_2}} bal_777+315w -> Ng={mg_ok:.0f}b Nf={mf_ok:.0f}b tot={tot_ok:.0f}b)")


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

    print("\n=== MNT4-298 Maximal Order O_{K_2} = Z[(1+s)/2] & Balanced d=d1*d2 (H=32, 500 samples, B=(34,33)) ===")
    print("  config                          d1              d2       med Ng    med Nf    Ng+Nf    log10(rho*rho)  vs Z[s] opt")
    divs = balanced_ok2_divisors()
    ok2_cfgs = [
        ("O_{K_2} d1=1, d2=1", (1, 0), (1, 0)),
        ("O_{K_2} d1=196, d2=1", divs["196"], (1, 0)),
        ("O_{K_2} bal(pi2^9*pi43)", divs["bal_pi2_9_pi43"], (1, 0)),
        ("O_{K_2} d1=784, d2=1", divs["784"], (1, 0)),
        ("O_{K_2} d1=1024, d2=1", divs["1024"], (1, 0)),
        ("O_{K_2} bal(pi2^10*3*7)", divs["bal_pi2_10_3_7"], (1, 0)),
        ("O_{K_2} d1=49, d2=4", (49, 0), (4, 0)),
    ]
    z_opt = best[4]
    ok2_rows = []
    for label, d1_el, d2_el in ok2_cfgs:
        mg, mf, tot = sample_norms_ok2(d1=d1_el, d2=d2_el, H=32, trials=500, seed=298)
        lr = math.log10(dickman_rho(mg / 34.0) * dickman_rho(mf / 33.0))
        sp = 10 ** (lr - z_opt)
        ok2_rows.append((label, d1_el, d2_el, mg, mf, tot, lr, sp))
        print(f"  {label:<31s} {str(d1_el):<15s} {str(d2_el):<8s} {mg:5.1f}b    {mf:5.1f}b    {tot:5.1f}b      {lr:6.2f}       {sp:5.2f}x")
    best_ok2 = max(ok2_rows, key=lambda x: x[6])
    print(f"  Square-box summary: {best_ok2[0]} achieves log10={best_ok2[6]:.2f} -> "
          f"{10 ** (best_ok2[6] - r1):.2f}x over square Z[s] d=1, {best_ok2[7]:.2f}x over square Z[s] opt (d={best[0]}).")

    # Fair equal-volume (aspect-balanced) comparison: |s| = sqrt(17) ~ 4.12 skews Z[s] square boxes!
    print("\n=== Fair Equal-Element-Count (~64^4) Aspect-Balanced Comparison (2000 samples, B=(34,33)) ===")
    fair_cfgs = [
        ("Z[s]   d=196  bal (64,16)", lambda: sample_norms(d=196, H=64, H1=16, trials=2000, seed=298)),
        ("O_{K2} d1=196 sq  (32,32)", lambda: sample_norms_ok2(d1=divs["196"], d2=(1, 0), H=32, H1=32, trials=2000, seed=298)),
        ("O_{K2} d1=196 bal (45,22)", lambda: sample_norms_ok2(d1=divs["196"], d2=(1, 0), H=45, H1=22, trials=2000, seed=298)),
        ("O_{K2} bal777 bal (45,22)", lambda: sample_norms_ok2(d1=divs["bal_pi2_10_3_7"], d2=(1, 0), H=45, H1=22, trials=2000, seed=298)),
    ]
    fair_res = []
    for label, fn in fair_cfgs:
        mg, mf, tot = fn()
        lr = math.log10(dickman_rho(mg / 34.0) * dickman_rho(mf / 33.0))
        fair_res.append((label, mg, mf, tot, lr))
    base_lr = fair_res[0][4]
    for label, mg, mf, tot, lr in fair_res:
        print(f"  {label:<28s} Ng={mg:5.1f}b  Nf={mf:5.1f}b  tot={tot:5.1f}b  log10={lr:6.2f}  ({10 ** (lr - base_lr):.2f}x vs Z[s] bal)")


def _lll_int(basis):
    """Exact integer-scaled Bareiss LLL (delta = 0.99) for small-dimension lattices."""
    B = [list(map(int, r)) for r in basis]
    n = len(B)
    if n <= 1:
        return B
    dim = len(B[0])

    def gs(rows):
        mu = [[0] * n for _ in range(n)]
        d = [1] * (n + 1)
        for i in range(n):
            ri = rows[i]
            for j in range(i + 1):
                rj = rows[j]
                u = sum(ri[t] * rj[t] for t in range(dim))
                for k in range(j):
                    u = (d[k + 1] * u - mu[i][k] * mu[j][k]) // d[k]
                if j < i:
                    mu[i][j] = u
                else:
                    d[i + 1] = u
        return mu, d

    mu, d = gs(B)
    k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            if 2 * abs(mu[k][j]) > d[j + 1]:
                q = (2 * mu[k][j] + d[j + 1]) // (2 * d[j + 1]) if mu[k][j] >= 0 else -((2 * (-mu[k][j]) + d[j + 1]) // (2 * d[j + 1]))
                if q:
                    for t in range(dim):
                        B[k][t] -= q * B[j][t]
                    mu, d = gs(B)
        if 100 * (d[k + 1] * d[k - 1] + mu[k][k - 1] * mu[k][k - 1]) >= 99 * d[k] * d[k]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            mu, d = gs(B)
            k = max(k - 1, 1)
    B.sort(key=lambda r: sum(x * x for x in r))
    return B


def init_split_bench(trials=12, seed=298):
    """Al Aswad & Pierrot (2023) / Zhu et al. (2025) sublattice-reduced initial splitting
    prototype for MNT4-298 (F_{p^4} over F_{p^2} = F_p[s]/(s^2 - 17), Z^2 = s*x).

    Given a target z = u0 + u1*Z in F_{p^4}^* with u1 != 0, scale by u1^{-1} in F_{p^2} to
    obtain w = u0 * u1^{-1} = w0 + w1*s, then LLL-reduce the 4D lattice of (a0, a1, b0, b1)
    in O_{K_2}^2 (w_k = (1+s)/2) satisfying a - b*w == 0 (mod p) (det = p^2).
    Any short vector produces a + b*Z == b * z_scaled (mod (p, g)) with |a|, |b| ~ sqrt(p)
    (~149b instead of ~298b naive lift!), cutting g-norm from p^4 (~1191b) to p^3 (~894b).
    """
    rng = random.Random(seed)
    xi = (0, X_PARAM)
    inv2 = pow(2, -1, P)
    # w_k = (1 + s) / 2 in F_{p^2}
    wk_fp2 = (inv2, inv2)
    naive_g_bits, sublat_g_bits = [], []
    ex = None
    for t in range(trials):
        sec = rng.randrange(2, R)
        z = fp4_pow(((2, 3), (1, 1)), sec, xi)
        u0, u1 = z
        if u1 == (0, 0):
            continue
        w = fp2_mul(u0, fp2_inv(u1))  # w = w0 + w1*s in F_{p^2}
        # Express w in {1, wk} basis: w = (w0 - w1) + 2*w1 * wk
        c0 = (w[0] - w[1]) % P
        c1 = (2 * w[1]) % P
        c0_ctr = c0 - P if c0 > P // 2 else c0
        c1_ctr = c1 - P if c1 > P // 2 else c1
        na_bits = max(abs(c0_ctr).bit_length(), abs(c1_ctr).bit_length())
        ng_naive, _ = eval_norms_ok2((c0_ctr, c1_ctr), (1, 0), d1=(1, 0), d2=(1, 0))
        naive_g_bits.append(ng_naive.bit_length())

        # Sublattice L_z in Z^4 for (a0, a1, b0, b1) with (a0 + a1*wk) - (b0 + b1*wk)*w == 0 mod p
        # Since wk^2 = wk + 4: wk * (c0 + c1*wk) = (4*c1) + (c0 + c1)*wk
        w_wk = ((4 * c1) % P, (c0 + c1) % P)
        lat = [
            [P, 0, 0, 0],
            [0, P, 0, 0],
            [c0, c1, 1, 0],
            [w_wk[0], w_wk[1], 0, 1],
        ]
        red = _lll_int(lat)
        vec = next((v for v in red if (v[2] % P != 0 or v[3] % P != 0)), red[0])
        a_el = (vec[0], vec[1])
        b_el = (vec[2], vec[3])
        # Verify exact projective equivalence mod p: (a0 + a1*wk) == (b0 + b1*wk) * w (mod p)
        a_fp2 = fp2_add((a_el[0] % P, 0), fp2_mul((a_el[1] % P, 0), wk_fp2))
        b_fp2 = fp2_add((b_el[0] % P, 0), fp2_mul((b_el[1] % P, 0), wk_fp2))
        assert a_fp2 == fp2_mul(b_fp2, w), f"trial {t}: sublattice lift failed congruence mod p"
        ng_sub, _ = eval_norms_ok2(a_el, b_el, d1=(1, 0), d2=(1, 0))
        sublat_g_bits.append(ng_sub.bit_length())
        if ex is None:
            ex = (na_bits, max(abs(x).bit_length() for x in vec), ng_naive.bit_length(), ng_sub.bit_length())
    med_n = sorted(naive_g_bits)[len(naive_g_bits) // 2]
    med_s = sorted(sublat_g_bits)[len(sublat_g_bits) // 2]
    print(f"=== MNT4-298 Sublattice Initial Splitting (Al Aswad-Pierrot / F_{{p^2}}, {len(sublat_g_bits)} targets) ===")
    if ex is not None:
        print(f"  Example target#0: coord {ex[0]}b -> {ex[1]}b | g-norm {ex[2]}b -> {ex[3]}b")
    print(f"  Median g-norm: naive {med_n}b -> sublattice-reduced {med_s}b ({med_n - med_s}b reduction, 100% verified mod p)")


def _dickman_table(u_max=20.0, m=100):
    """Precompute Dickman rho(u) lookup table up to u_max using composite trapezoid rule."""
    h = 1.0 / m
    vals = [1.0] * (m + 1)
    for k in range(m + 1, int(u_max * m) + 1):
        uk = k * h
        if uk <= 2.0:
            vals.append(1.0 - math.log(uk))
            continue
        s = 0.5 * vals[k - m] + sum(vals[k - m + 1:k])
        vals.append((h * s) / (uk - 0.5 * h))

    def _rho(u):
        if u <= 1.0:
            return 1.0
        pos = u * m
        idx = int(pos)
        if idx + 1 >= len(vals):
            return vals[-1]
        frac = pos - idx
        return vals[idx] * (1.0 - frac) + vals[idx + 1] * frac

    return _rho


def print_plan():
    """Self-consistent MNT4-298 STNFS special-Q factor-base & sieve-only lower-bound model.

    Models g-side special-Q lattice reduction (4D LLL shifts coeffs by q^(1/4):
    N_g / q stays ~base_ng net 0 bits, while degree-8 N_f grows by +2*log2(q) bits),
    honest C_2 (Z -> -Z) FB orbit folding, coprime nonzero sampling, and arithmetic-mean
    Dickman p_smooth. Explicitly uncalibrated (no 4D GPU sieve built yet; excludes cofac & LA).
    """
    rho = _dickman_table(u_max=20.0, m=100)
    rng = random.Random(298)
    ngs, nfs = [], []
    for _ in range(2000):
        a0, a1 = rng.randint(-45, 45), rng.randint(-22, 22)
        b0, b1 = rng.randint(-45, 45), rng.randint(-22, 22)
        if (a0 == 0 and a1 == 0) or (b0 == 0 and b1 == 0):
            continue
        if math.gcd(a0, a1, b0, b1) != 1:
            continue
        ng, nf = eval_norms_ok2((a0, a1), (b0, b1), d1=(777, 315), d2=(1, 0))
        if ng == 0 or nf == 0:
            continue
        ngs.append(abs(ng).bit_length())
        nfs.append(abs(nf).bit_length())
    valid = len(ngs)
    print(f"=== MNT4-298 STNFS Special-Q Model (O_{{K_2}}, C_2 Z->-Z, valid={valid}/2000) ===")
    print("  NOTE: self-consistent g-side special-Q sieve-only model (excludes cofac, 2-core & LA).")
    print("  LPB=(b_g,b_f) | C_2 FB | Best (H0,H1) | q_max | E[p_sm]  |  1x5090 sieve-h  | Est. cost @ $0.463–$0.55/hr")
    sieve_pts_s = 10.0e9
    for bg, bf in ((34, 33), (36, 35), (38, 37)):
        li_g = (2.0 ** bg) / (bg * math.log(2.0) - 1.0)
        li_f = (2.0 ** bf) / (bf * math.log(2.0) - 1.0)
        fb_orb = (li_g + li_f) / 2.0  # honest C_2 (Z -> -Z), NOT C_4
        best = None
        for h0 in (64, 128, 256, 512, 1024):
            h1 = h0 // 2
            vol = (2 * h0 + 1) ** 2 * (2 * h1 + 1) ** 2
            dh = math.log2(h0 / 45.0)
            for lq in range(24, 48):
                ps = sum(
                    rho(max(1.0, (ngb + 4.0 * dh) / float(bg))) *
                    rho(max(1.0, (nfb + 8.0 * dh + 2.0 * lq) / float(bf)))
                    for ngb, nfb in zip(ngs, nfs)
                ) / float(valid)
                n_sq = ((2.0 ** lq) / (lq * math.log(2.0) - 1.0)) / 2.0
                rels = n_sq * vol * ps
                if rels >= 2.0 * fb_orb:
                    gpu_h = (n_sq * vol) / (sieve_pts_s * 3600.0)
                    if best is None or gpu_h < best[0]:
                        best = (gpu_h, h0, h1, lq, ps)
                    break
        if best is not None:
            gpu_h, h0, h1, lq, ps = best
            print(
                f"    ({bg},{bf})     | {fb_orb/1e9:5.2f}B | ({h0:3d},{h1:3d})    | 2^{lq:<2d}  | "
                f"{ps:.2e} | {gpu_h/1e6:11,.2f}M h | ${gpu_h*0.463/1e6:,.1f}M – ${gpu_h*0.55/1e6:,.1f}M"
            )
        else:
            print(f"    ({bg},{bf})     | {fb_orb/1e9:5.2f}B | needs q > 2^47 in this 4D grid")


def main():
    ap = argparse.ArgumentParser(description="MNT4-298 STNFS algebraic core & 4D norm sampler")
    ap.add_argument("cmd", nargs="?", default="selftest", choices=("selftest", "bench", "init-split-bench", "plan"))
    args = ap.parse_args()
    if args.cmd == "bench":
        bench()
    elif args.cmd == "init-split-bench":
        init_split_bench()
    elif args.cmd == "plan":
        print_plan()
    else:
        selftest()


if __name__ == "__main__":
    main()
