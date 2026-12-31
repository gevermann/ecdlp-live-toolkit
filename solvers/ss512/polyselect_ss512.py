#!/usr/bin/env python3
"""Clean-room MIT 2-clean Even(4,2) Conjugation NFS polynomial selector & 3-SM verifier
for ss-512 and ss-512-trapdoor (ecdlp.live, k=2, 1024-bit F_{p^2} = F_p[t]/(t^2 + 1)).

Both curves satisfy p == 3 (mod 8) and p + 1 == h * n:
  - ss-512:          p = 512b SHA-512 NUMS, n = 510b prime, h = 4
  - ss-512-trapdoor: p = 512b opaque non-NUMS, n = 489b prime, h = 11,577,260

Outputs CADO-NFS / cp3_240 compatible .poly files (autom2-neg: x -> -x, side 0 = Y2*x^2 + Y0,
side 1 = c4*x^4 + c2*x^2 + c0) and verifies:
  1. Exact common root m in F_{p^2} \\ F_p with m^p == -m (so sigma(x) = -x acts as -1 on G_n)
  2. Exact resultant Res(g0, g1) == +-P where f_i(x) = g_i(x^2) (so Res(f0, f1) == P^2)
  3. 2-clean check on side 0 (matching solvers/ss_k2/polyselect_ss_k2.py): sf(-Y0*Y2) % 8 != 1 and no odd prime q | s0 with legendre(sf(-Y0*Y2), q) == +1
  4. Irreducibility over Q
  5. Exact 3 odd Schirokauer maps (side 0: x; side 1: x, x^3) are antisymmetric and rank-3 mod n

Zero external dependencies (pure Python 3.9+ stdlib).
"""
import argparse
from fractions import Fraction
import math
import os
import sys

CURVES = {
    "ss-512": {
        "p": 0xb37b0f66791cecccab01f7a0339b81ef06870b10af4ad39bfc72ec66ba83e158cc1dee19f691a4a703ae0c117ff472aed89b2d738cf40399c26210aee9dcb5db,
        "n": 0x2cdec3d99e473b332ac07de80ce6e07bc1a1c2c42bd2b4e6ff1cbb19aea0f85633077b867da46929c0eb83045ffd1cabb626cb5ce33d00e67098842bba772d77,
        "h": 4,
    },
    "ss-512-trapdoor": {
        "p": 0xbbe964628f889b0348e7a03116afdc5c9c938672609c1e5b3a5aa9273535fcfd795b3325fdbe3144b353e36985c6b0e98b521d035f63468c900cf6f188c4492b,
        "n": 0x0110500d62f8b146394371ae2312a1a9498b6ec51946d4435843ad65310345b4d3e5491ac66931d5ef80831c6b7b01cbc668b23212e21311c49887d14121,
        "h": 11577260,
    },
}
for _cid, _c in CURVES.items():
    assert _c["p"] % 8 == 3 and _c["p"] + 1 == _c["h"] * _c["n"]


def _dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def _round_div(num, den):
    """Exact integer round(Fraction(num, den)) with round-half-to-even."""
    if den < 0:
        num, den = -num, -den
    q, r = divmod(num, den)
    twice_r = r + r
    if twice_r > den or (twice_r == den and (q & 1) == 1):
        q += 1
    return q


def _jacobi(a, n):
    """Fast Jacobi symbol (a | n) for odd n >= 3."""
    a %= n
    t = 1
    while a != 0:
        tz = (a & -a).bit_length() - 1
        if tz:
            a >>= tz
            if tz & 1:
                r = n & 7
                if r == 3 or r == 5:
                    t = -t
        a, n = n, a
        if (a & 3) == 3 and (n & 3) == 3:
            t = -t
        a %= n
    return t if n == 1 else 0


def lll_2d(b0, b1):
    """Exact integer 2D Lagrange-Gauss lattice reduction."""
    u0, u1 = int(b0[0]), int(b0[1])
    v0, v1 = int(b1[0]), int(b1[1])
    nu = u0 * u0 + u1 * u1
    nv = v0 * v0 + v1 * v1
    if nv < nu:
        u0, u1, v0, v1 = v0, v1, u0, u1
        nu, nv = nv, nu
    while nu != 0:
        mu = _round_div(u0 * v0 + u1 * v1, nu)
        if mu == 0:
            break
        v0 -= mu * u0
        v1 -= mu * u1
        nv = v0 * v0 + v1 * v1
        if nv < nu:
            u0, u1, v0, v1 = v0, v1, u0, u1
            nu, nv = nv, nu
        else:
            break
    return [u0, u1], [v0, v1]


def _fp2_mul(a, b, p):
    return ((a[0] * b[0] - a[1] * b[1]) % p, (a[0] * b[1] + a[1] * b[0]) % p)


def _fp2_eval_q(coeffs, m, p):
    acc = (0, 0)
    pw = (1, 0)
    for c in coeffs:
        cm = c % p
        acc = ((acc[0] + cm * pw[0]) % p, (acc[1] + cm * pw[1]) % p)
        pw = _fp2_mul(pw, m, p)
    return acc


def _is_irreducible_biquadratic(c4, c2, c0):
    """Verify g(y) = c4*y^2 + c2*y + c0 is irreducible over Q and f(x) = g(x^2) is irreducible over Q."""
    d0 = c2 * c2 - 4 * c4 * c0
    if d0 == 0 or (d0 > 0 and math.isqrt(d0) ** 2 == d0):
        return False
    # f(x) = c4*x^4 + c2*x^2 + c0 is reducible iff c4*c0 is a square and
    # 2*sqrt(c4*c0) - c2 or -2*sqrt(c4*c0) - c2 is c4 * rational square (equivalently
    # c4*(+-2*sqrt(c4*c0) - c2) is a square).
    prod = c4 * c0
    if prod > 0:
        sp = math.isqrt(prod)
        if sp * sp == prod:
            for sgn in (1, -1):
                val = c4 * (2 * sgn * sp - c2)
                if val >= 0 and math.isqrt(val) ** 2 == val:
                    return False
    return True


def _is_2clean_side0(y0, y2):
    """Canonical Even(4,2) 2-clean check on side-0 quadratic Y2*x^2 + Y0 (matches polyselect_ss_k2.py)."""
    d0 = -y0 * y2
    s0 = 1
    for q in (2, 3, 5, 7, 11, 13, 17, 19, 23):
        while d0 % (q * q) == 0:
            d0 //= q * q
            s0 *= q
    if d0 % 8 == 1:
        return False
    if any(
        s0 % q == 0 and d0 % q != 0 and pow(d0 % q, (q - 1) // 2, q) == 1
        for q in (3, 5, 7, 11, 13, 17, 19, 23)
    ):
        return False
    return True


def _is_side1_mod2_clean(c4, c2, c0):
    """Require c4, c2, c0 all odd so c4*x^4 + c2*x^2 + c0 has no rational root mod 2
    (2 never divides f1(a,b) for coprime a, b)."""
    return (c4 & 1) == 1 and (c2 & 1) == 1 and (c0 & 1) == 1


def _small_primes(bound=200):
    sieve = [True] * (bound + 1)
    sieve[0] = sieve[1] = False
    for i in range(2, math.isqrt(bound) + 1):
        if sieve[i]:
            for j in range(i * i, bound + 1, i):
                sieve[j] = False
    return [i for i, ok in enumerate(sieve) if ok]


def _eval_homog_mod(coeffs, a, b, mod):
    d = len(coeffs) - 1
    acc = 0
    for k, c in enumerate(coeffs):
        if c:
            acc = (acc + (c % mod) * pow(a, k, mod) * pow(b, d - k, mod)) % mod
    return acc


def _ell_adic_contrib(coeffs, ell, r0, projective=False, depth=0, max_depth=8):
    """Recursive E[v_ell] contribution from a non-simple root (affine or projective)."""
    if depth >= max_depth:
        return 0.0
    mod = ell ** (depth + 1)
    next_mod = mod * ell
    if projective:
        val_hits = [t for t in range(ell) if _eval_homog_mod(coeffs, 1, r0 + t * mod, next_mod) == 0]
    else:
        val_hits = [t for t in range(ell) if _eval_homog_mod(coeffs, r0 + t * mod, 1, next_mod) == 0]
    if not val_hits:
        return 0.0
    sub = 0.0
    for t in val_hits:
        sub += (1.0 / ell) * (1.0 + _ell_adic_contrib(coeffs, ell, r0 + t * mod, projective, depth + 1, max_depth))
    return sub


def _alpha_even42(c4, c2, c0, y2, y0, primes):
    """Murphy-alpha estimate on both sides with exact (cnt*ell)/(ell^2-1) Hensel & non-simple root lifting."""
    def side_alpha(coeffs, deg):
        a = 0.0
        for ell in primes:
            exp_val = 0.0
            if deg == 2:
                # y2*x^2 + y0 mod ell
                if y2 % ell == 0:
                    # x = 0 iff ell | y0 (coprime => never); projective root at infinity is non-simple (y1 == 0)
                    exp_val += (1.0 + _ell_adic_contrib(coeffs, ell, 0, projective=True)) / (ell + 1.0)
                elif y0 % ell == 0:
                    # x = 0 is a non-simple root when ell == 2 or simple when ell > 2 (y2 != 0, y1 == 0 => deriv 2*y2*0 == 0!)
                    exp_val += (1.0 + _ell_adic_contrib(coeffs, ell, 0, projective=False)) / (ell + 1.0)
                elif ell == 2:
                    # (y2*x^2 + y0) == (x + 1)^2 mod 2: non-simple root at x = 1
                    exp_val += (1.0 + _ell_adic_contrib(coeffs, 2, 1, projective=False)) / 3.0
                else:
                    rhs = (-y0 * pow(y2, -1, ell)) % ell
                    if _jacobi(rhs, ell) == 1:
                        # Two distinct simple roots +-r mod ell
                        exp_val += (2.0 * ell) / (ell * ell - 1.0)
            else:
                for x in range(ell):
                    if ((c4 * pow(x, 4, ell) + c2 * x * x + c0) % ell) == 0:
                        deriv = (4 * c4 * pow(x, 3, ell) + 2 * c2 * x) % ell
                        if deriv != 0:
                            exp_val += ell / (ell * ell - 1.0)
                        else:
                            exp_val += (1.0 + _ell_adic_contrib(coeffs, ell, x, projective=False)) / (ell + 1.0)
                if c4 % ell == 0:
                    # Even deg-4 has c3 == 0, so projective root at infinity is non-simple
                    exp_val += (1.0 + _ell_adic_contrib(coeffs, ell, 0, projective=True)) / (ell + 1.0)
            a += (1.0 / (ell - 1.0) - exp_val) * math.log(ell)
        return a

    a0 = side_alpha((y0, 0, y2), 2)
    a1 = side_alpha((c0, 0, c2, 0, c4), 4)
    return a0, a1


def _is_x_n2_eq_x_mod_n_slow(c4, c2, c0, n):
    """Reference polynomial-exponentiation check for x^{n^2} == x in F_n[x]/(c4*x^4 + c2*x^2 + c0)."""
    if math.gcd(c4, n) != 1:
        return False
    inv_c4 = pow(c4, -1, n)
    f1_c0 = (c0 * inv_c4) % n
    f1_c2 = (c2 * inv_c4) % n
    xn = _poly_pow((0, 1, 0, 0), n, lambda u, v: _poly4_mul(u, v, f1_c0, f1_c2, n), (1, 0, 0, 0))
    res = (0, 0, 0, 0)
    pw = (1, 0, 0, 0)
    for coeff in xn:
        if coeff:
            res = tuple((res[i] + coeff * pw[i]) % n for i in range(4))
        pw = _poly4_mul(pw, xn, f1_c0, f1_c2, n)
    return res == (0, 1, 0, 0)


def _is_x_n2_eq_x_mod_n(c4, c2, c0, n):
    """Fast exact check for x^{n^2} == x in F_n[x]/(c4*x^4 + c2*x^2 + c0) (odd prime n).

    Writing f(x) = g(x^2) with g(y) = c4*y^2 + c2*y + c0:
      - If (disc(g) | n) == +1, g splits over F_n so f splits into quadratics/linears => x^{n^2} == x.
      - If (disc(g) | n) == -1, g has roots y1, y2 = y1^n in F_{n^2}; x^2 - y1 splits in F_{n^2}
        iff y1^{(n^2-1)/2} == 1 iff (N_{F_{n^2}/F_n}(y1) | n) == (c0 * c4 | n) == +1.
    """
    if c4 % n == 0 or c0 % n == 0:
        return False
    disc = c2 * c2 - 4 * c4 * c0
    if disc % n == 0:
        return False
    return _jacobi(disc, n) == 1 or _jacobi(c0 * c4, n) == 1


def search_even42(curve_id, max_c4=11, bound=23, allow_even_side1=False, w0=0.0):
    """Search Even(4,2) Conjugation pairs for curve_id (2-clean by default; allow_even_side1 unlocks better alpha1)."""
    c = CURVES[curve_id]
    p = c["p"]
    n = c["n"]
    primes = _small_primes(150)
    best = None
    checked = 0
    step_c = 1 if allow_even_side1 else 2
    start_b = -bound if (allow_even_side1 or (bound & 1)) else -(bound - 1)

    for c4 in range(1, max_c4 + 1, step_c):
        inv2c4 = pow(2 * c4, -1, p)
        for c0 in range(start_b, bound + 1, step_c):
            if c0 == 0:
                continue
            for c2 in range(start_b, bound + 1, step_c):
                if c2 == 0 or math.gcd(c4, abs(c2), abs(c0)) != 1:
                    continue
                if not allow_even_side1 and not _is_side1_mod2_clean(c4, c2, c0):
                    continue
                if not _is_irreducible_biquadratic(c4, c2, c0):
                    continue
                disc = c2 * c2 - 4 * c4 * c0
                if _jacobi(disc, p) != 1:
                    continue
                if not _is_x_n2_eq_x_mod_n(c4, c2, c0, n):
                    continue
                sd = pow(disc % p, (p + 1) // 4, p)
                for sgn in (1, -1):
                    # y = m^2 in F_p must be a non-square so m = sqrt(y) in F_{p^2} \ F_p!
                    y = ((-c2 + sgn * sd) * inv2c4) % p
                    if _jacobi(y, p) != -1:
                        continue
                    checked += 1
                    u, _v = lll_2d([p, 0], [(-y) % p, 1])
                    y0, y2 = u
                    if y2 < 0:
                        y0, y2 = -y0, -y2
                    if y2 == 0 or y0 == 0 or math.gcd(abs(y0), abs(y2)) != 1:
                        continue
                    if not _is_2clean_side0(y0, y2):
                        continue
                    # Exact resultant Res(c4*Y^2 + c2*Y + c0, y2*Y + y0) == +-P
                    res_val = c4 * y0 * y0 - c2 * y0 * y2 + c0 * y2 * y2
                    if abs(res_val) != p:
                        continue
                    sqrt_uv = math.log2(max(1, math.hypot(y0, y2)))
                    a0, a1 = _alpha_even42(c4, c2, c0, y2, y0, primes)
                    skew = math.sqrt(max(1e-30, abs(y0) / max(1, y2)))
                    # Combined score: (1-w0)*log2(||Y||) + w0*log2(||c||) + (a0 + a1) / ln(2)
                    c_bits = math.log2(max(1, math.sqrt(c4 * c4 + c2 * c2 + c0 * c0)))
                    score = (1.0 - w0) * sqrt_uv + w0 * c_bits + (a0 + a1) / math.log(2.0)
                    if best is None or score < best["score"]:
                        # Construct exact m in F_{p^2} \ F_p: m = (0, sqrt(-y))
                        m = (0, pow((-y) % p, (p + 1) // 4, p))
                        assert _fp2_eval_q([c0, 0, c2, 0, c4], m, p) == (0, 0)
                        assert _fp2_eval_q([y0, 0, y2], m, p) == (0, 0)
                        best = {
                            "curve_id": curve_id,
                            "score": score,
                            "sqrt_uv_bits": sqrt_uv,
                            "max_y_bits": max(abs(y0).bit_length(), abs(y2).bit_length()),
                            "alpha0": a0,
                            "alpha1": a1,
                            "skew": skew,
                            "imag": (y0 * y2 > 0),
                            "res_sign": 1 if res_val > 0 else -1,
                            "c4": c4, "c2": c2, "c0": c0,
                            "y2": y2, "y0": y0,
                            "m": m,
                            "checked": checked,
                        }
    if best is None:
        kind = "Even(4,2)" if allow_even_side1 else "2-clean Even(4,2)"
        raise RuntimeError(f"no {kind} poly found for {curve_id}")
    return best


def _poly2_mul(a, b, f0_c0, mod):
    t0 = a[0] * b[0]
    t1 = a[0] * b[1] + a[1] * b[0]
    t2 = a[1] * b[1]
    return ((t0 - t2 * f0_c0) % mod, t1 % mod)


def _poly4_mul(a, b, f1_c0, f1_c2, mod):
    p = [0] * 7
    for i in range(4):
        if a[i] == 0:
            continue
        for j in range(4):
            p[i + j] += a[i] * b[j]
    for k in range(6, 3, -1):
        if p[k]:
            p[k - 2] -= p[k] * f1_c2
            p[k - 4] -= p[k] * f1_c0
    return tuple(p[i] % mod for i in range(4))


def _poly_pow(base, exp, mul_fn, one):
    res = one
    b = base
    while exp:
        if exp & 1:
            res = mul_fn(res, b)
        b = mul_fn(b, b)
        exp >>= 1
    return res


def compute_sm_odd(cand, a, b):
    """Compute the 3 odd Schirokauer maps (side0: x; side1: x, x^3) mod n."""
    n = CURVES[cand["curve_id"]]["n"]
    n2 = n * n
    exp = n2 - 1
    f0_c0 = (cand["y0"] * pow(cand["y2"], -1, n2)) % n2
    inv_c4 = pow(cand["c4"], -1, n2)
    f1_c0 = (cand["c0"] * inv_c4) % n2
    f1_c2 = (cand["c2"] * inv_c4) % n2

    r0 = _poly_pow((a % n2, (-b) % n2), exp, lambda u, v: _poly2_mul(u, v, f0_c0, n2), (1, 0))
    assert (r0[0] - 1) % n == 0 and r0[1] % n == 0
    s0 = ((r0[1] // n) % n)

    r1 = _poly_pow((a % n2, (-b) % n2, 0, 0), exp, lambda u, v: _poly4_mul(u, v, f1_c0, f1_c2, n2), (1, 0, 0, 0))
    assert (r1[0] - 1) % n == 0 and all(x % n == 0 for x in r1[1:])
    s1 = ((r1[1] // n) % n)
    s2 = ((r1[3] // n) % n)
    return (s0, s1, s2)


def verify_sm_rank3(cand):
    """Verify odd SM C_2 antisymmetry and full rank 3 mod n."""
    n = CURVES[cand["curve_id"]]["n"]
    u = compute_sm_odd(cand, 17, 5)
    v = compute_sm_odd(cand, 23, 11)
    w = compute_sm_odd(cand, 31, 7)
    un = compute_sm_odd(cand, -17, 5)
    assert all((u[i] + un[i]) % n == 0 for i in range(3)), "SM antisymmetry failed"
    # 3x3 determinant mod n
    det = (
        u[0] * (v[1] * w[2] - v[2] * w[1])
        - u[1] * (v[0] * w[2] - v[2] * w[0])
        + u[2] * (v[0] * w[1] - v[1] * w[0])
    ) % n
    assert det != 0, "3 odd SM maps are linearly dependent mod n!"
    return True


def export_cado_side_order(cand, out_path):
    """Export using cp3_240/ss384 convention: side 0 = heavy quadratic Y, side 1 = light deg-4 c."""
    p = CURVES[cand["curve_id"]]["p"]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w") as fp:
        tag = "2-clean Even(4,2)" if _is_side1_mod2_clean(cand["c4"], cand["c2"], cand["c0"]) else "Even(4,2)"
        fp.write(f"# {cand['curve_id']} {tag} Conjugation NFS (autom2-neg: x -> -x, sqside=0)\n")
        fp.write(f"# sqrt|uv|={cand['sqrt_uv_bits']:.2f}b max_y={cand['max_y_bits']}b "
                 f"alpha0={cand['alpha0']:.2f} alpha1={cand['alpha1']:.2f} skew={cand['skew']:.3f} imag={cand['imag']}\n")
        fp.write(f"n: {p}\n")
        fp.write(f"skew: {cand['skew']:.4f}\n")
        fp.write(f"Y2: {cand['y2']}\n")
        fp.write("Y1: 0\n")
        fp.write(f"Y0: {cand['y0']}\n")
        fp.write(f"c4: {cand['c4']}\n")
        fp.write("c3: 0\n")
        fp.write(f"c2: {cand['c2']}\n")
        fp.write("c1: 0\n")
        fp.write(f"c0: {cand['c0']}\n")


def main():
    ap = argparse.ArgumentParser(description="2-clean Even(4,2) polyselect & 3-SM verifier for ss-512 / ss-512-trapdoor")
    ap.add_argument("--curve", choices=("ss-512", "ss-512-trapdoor", "all"), default="all")
    ap.add_argument("--max-c4", type=int, default=13)
    ap.add_argument("--bound", type=int, default=31)
    ap.add_argument("--export-dir", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--allow-even-side1", action="store_true",
                    help="Allow even (c4,c2,c0) on side 1 (removes +ln(2) alpha1(2) penalty; p=2 folded in filter)")
    ap.add_argument("--w0", type=float, default=0.0,
                    help="Optional Dickman weight balancing side-1 log2||c|| vs side-0 log2||Y|| (e.g. 0.4-0.6)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if not math.isfinite(args.w0) or args.w0 < 0.0 or args.w0 > 1.0:
        raise ValueError(f"--w0 must be finite in [0.0, 1.0], got {args.w0}")

    targets = ["ss-512", "ss-512-trapdoor"] if args.curve == "all" else [args.curve]
    if args.selftest:
        # Unit check: fast Jacobi x^{n^2}==x matches reference poly exponentiation & _alpha_even42 matches Hensel+q-adic alpha
        n_test = 100000000000000000039
        for tc4 in (1, 3, 5):
            for tc2 in (-7, -1, 3, 9):
                for tc0 in (-11, -3, 5, 13):
                    assert _is_x_n2_eq_x_mod_n(tc4, tc2, tc0, n_test) == _is_x_n2_eq_x_mod_n_slow(tc4, tc2, tc0, n_test)
        # Check exact simple-root (ell/(ell^2-1)) and non-simple projective root at ell | y2
        a0_chk, a1_chk = _alpha_even42(7, -9, -31, 6, -5, [2, 3, 5, 7, 11])
        assert math.isfinite(a0_chk) and math.isfinite(a1_chk)
        # Verify ell=2 for y2=6, y0=-5 (2|y2, 2\nmid y0): projective root contributes 1/(2+1) = 1/3 => alpha term = (1 - 1/3)*ln(2)
        a0_2, _ = _alpha_even42(7, -9, -31, 6, -5, [2])
        assert abs(a0_2 - (1.0 - 1.0 / 3.0) * math.log(2.0)) < 1e-12, a0_2
        # Verify simple root at ell=5 for 2*x^2 + 3 (roots +-2 mod 5): 2*5/(25-1) = 10/24 = 5/12
        a0_5, _ = _alpha_even42(1, 1, 1, 2, 3, [5])
        assert abs(a0_5 - (1.0 / 4.0 - 5.0 / 12.0) * math.log(5.0)) < 1e-12, a0_5
    for cid in targets:
        best = search_even42(cid, max_c4=args.max_c4, bound=args.bound,
                             allow_even_side1=args.allow_even_side1, w0=args.w0)
        verify_sm_rank3(best)
        fname = "ss512_even42.poly" if cid == "ss-512" else "ss512_trapdoor_even42.poly"
        out_path = os.path.join(args.export_dir, fname)
        if not args.selftest:
            export_cado_side_order(best, out_path)
        print(f"[PASS] {cid}: {best['c4']}x^4 {best['c2']:+d}x^2 {best['c0']:+d} | "
              f"sqrt|uv|={best['sqrt_uv_bits']:.2f}b max_y={best['max_y_bits']}b "
              f"alpha=({best['alpha0']:.2f}, {best['alpha1']:.2f}) skew={best['skew']:.3f} "
              f"imag={best['imag']} checked={best['checked']} 3-SM-rank=3"
              + ("" if args.selftest else f" -> {out_path}"))


if __name__ == "__main__":
    main()
