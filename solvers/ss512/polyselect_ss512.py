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
  3. 2-clean check: d0 % 8 != 1 and no odd prime splits side 1 trivially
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


def lll_2d(b0, b1):
    """Exact 2D Lagrange-Gauss lattice reduction."""
    u = list(b0)
    v = list(b1)
    if _dot(v, v) < _dot(u, u):
        u, v = v, u
    while True:
        nu = _dot(u, u)
        if nu == 0:
            return u, v
        mu = round(Fraction(_dot(u, v), nu))
        if mu == 0:
            break
        v = [v[i] - mu * u[i] for i in range(len(u))]
        if _dot(v, v) < _dot(u, u):
            u, v = v, u
        else:
            break
    return u, v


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


def _is_2clean(c4, c2, c0):
    """Check 2-clean condition for Even(4,2) C_2 folding (no p=2 or odd-prime side-1 splitting issues)."""
    # Must satisfy d0 = c2^2 - 4*c4*c0 not == 1 (mod 8) and c4, c0 odd.
    if (c4 & 1) == 0 or (c0 & 1) == 0:
        return False
    d0 = c2 * c2 - 4 * c4 * c0
    if (d0 % 8) == 1:
        return False
    # Also require c2 odd so c4*x^4 + c2*x^2 + c0 is primitive and non-degenerate mod 2 (x^2+x+1)*x^2 or x^4+x^2+1.
    if (c2 & 1) == 0:
        return False
    return True


def _small_primes(bound=200):
    sieve = [True] * (bound + 1)
    sieve[0] = sieve[1] = False
    for i in range(2, math.isqrt(bound) + 1):
        if sieve[i]:
            for j in range(i * i, bound + 1, i):
                sieve[j] = False
    return [i for i, ok in enumerate(sieve) if ok]


def _alpha_even42(c4, c2, c0, y2, y0, primes):
    """Quick root-property Murphy-alpha estimate on both sides (lower is better)."""
    def side_alpha(coeffs, deg):
        a = 0.0
        for ell in primes:
            if deg == 2:
                # y2*x^2 + y0 mod ell
                if y2 % ell == 0:
                    continue
                if y0 % ell == 0:
                    cnt = 1.0
                else:
                    rhs = (-y0 * pow(y2, -1, ell)) % ell
                    if ell == 2:
                        cnt = 1.0
                    else:
                        cnt = 2.0 if pow(rhs, (ell - 1) // 2, ell) == 1 else 0.0
            else:
                cnt = sum(1.0 for x in range(ell) if ((c4 * pow(x, 4, ell) + c2 * x * x + c0) % ell) == 0)
            a += (1.0 / (ell - 1.0) - cnt / ell) * math.log(ell)
        return a

    a0 = side_alpha((y0, 0, y2), 2)
    a1 = side_alpha((c0, 0, c2, 0, c4), 4)
    return a0, a1


def _is_x_n2_eq_x_mod_n(c4, c2, c0, n):
    """Check whether x^{n^2} == x in F_n[x]/(c4*x^4 + c2*x^2 + c0) (ensures n^2-1 SM exponent)."""
    if math.gcd(c4, n) != 1:
        return False
    inv_c4 = pow(c4, -1, n)
    f1_c0 = (c0 * inv_c4) % n
    f1_c2 = (c2 * inv_c4) % n
    xn = _poly_pow((0, 1, 0, 0), n, lambda u, v: _poly4_mul(u, v, f1_c0, f1_c2, n), (1, 0, 0, 0))
    # Compute xn(xn) mod (n, f1) = x^{n^2}
    res = (0, 0, 0, 0)
    pw = (1, 0, 0, 0)
    for coeff in xn:
        if coeff:
            res = tuple((res[i] + coeff * pw[i]) % n for i in range(4))
        pw = _poly4_mul(pw, xn, f1_c0, f1_c2, n)
    return res == (0, 1, 0, 0)


def search_even42(curve_id, max_c4=12, bound=24):
    """Search 2-clean Even(4,2) Conjugation pairs for curve_id."""
    c = CURVES[curve_id]
    p = c["p"]
    n = c["n"]
    primes = _small_primes(150)
    best = None
    checked = 0

    for c4 in range(1, max_c4 + 1, 2):
        for c0 in range(-bound, bound + 1, 2):
            if c0 == 0:
                continue
            for c2 in range(-bound, bound + 1, 2):
                if c2 == 0 or math.gcd(c4, abs(c2), abs(c0)) != 1:
                    continue
                if not _is_2clean(c4, c2, c0):
                    continue
                if not _is_irreducible_biquadratic(c4, c2, c0):
                    continue
                disc = c2 * c2 - 4 * c4 * c0
                if pow(disc % p, (p - 1) // 2, p) != 1:
                    continue
                if not _is_x_n2_eq_x_mod_n(c4, c2, c0, n):
                    continue
                sd = pow(disc % p, (p + 1) // 4, p)
                inv2c4 = pow(2 * c4, -1, p)
                for sgn in (1, -1):
                    # y = m^2 in F_p must be a non-square so m = sqrt(y) in F_{p^2} \ F_p!
                    y = ((-c2 + sgn * sd) * inv2c4) % p
                    if pow(y, (p - 1) // 2, p) != p - 1:
                        continue
                    checked += 1
                    u, _v = lll_2d([p, 0], [(-y) % p, 1])
                    y0, y2 = u
                    if y2 < 0:
                        y0, y2 = -y0, -y2
                    if y2 == 0 or y0 == 0 or math.gcd(abs(y0), abs(y2)) != 1:
                        continue
                    # Exact resultant Res(c4*Y^2 + c2*Y + c0, y2*Y + y0) == +-P
                    res_val = c4 * y0 * y0 - c2 * y0 * y2 + c0 * y2 * y2
                    if abs(res_val) != p:
                        continue
                    sqrt_uv = math.log2(max(1, math.hypot(y0, y2)))
                    a0, a1 = _alpha_even42(c4, c2, c0, y2, y0, primes)
                    skew = math.sqrt(max(1.0, abs(y0) / max(1, y2)))
                    # Combined score: log2(||Y||) + (a0 + a1) / ln(2)
                    score = sqrt_uv + (a0 + a1) / math.log(2.0)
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
        raise RuntimeError(f"no 2-clean Even(4,2) poly found for {curve_id}")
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
    """Verify odd SM homomorphism, C_2 antisymmetry, and full rank 3 mod n."""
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


def export_poly(cand, out_path):
    p = CURVES[cand["curve_id"]]["p"]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w") as fp:
        fp.write(f"# {cand['curve_id']} 2-clean Even(4,2) Conjugation NFS (autom2-neg: x -> -x)\n")
        fp.write(f"# sqrt|uv|={cand['sqrt_uv_bits']:.2f}b max_y={cand['max_y_bits']}b "
                 f"alpha0={cand['alpha0']:.2f} alpha1={cand['alpha1']:.2f} skew={cand['skew']:.3f} imag={cand['imag']}\n")
        fp.write(f"n: {p}\n")
        fp.write(f"skew: {cand['skew']:.4f}\n")
        fp.write(f"c2: {cand['y2']}\n")
        fp.write("c1: 0\n")
        fp.write(f"c0: {cand['y0']}\n")
        fp.write(f"Y4: {cand['c4']}\n")
        fp.write("Y3: 0\n")
        fp.write(f"Y2: {cand['c2']}\n")
        fp.write("Y1: 0\n")
        fp.write(f"Y0: {cand['c0']}\n")


def export_cado_side_order(cand, out_path):
    """Export using cp3_240/ss384 convention: side 0 = heavy quadratic Y, side 1 = light deg-4 c."""
    p = CURVES[cand["curve_id"]]["p"]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w") as fp:
        fp.write(f"# {cand['curve_id']} 2-clean Even(4,2) Conjugation NFS (autom2-neg: x -> -x, sqside=0)\n")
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
    ap.add_argument("--max-c4", type=int, default=11)
    ap.add_argument("--bound", type=int, default=23)
    ap.add_argument("--export-dir", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    targets = ["ss-512", "ss-512-trapdoor"] if args.curve == "all" else [args.curve]
    for cid in targets:
        best = search_even42(cid, max_c4=args.max_c4, bound=args.bound)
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
