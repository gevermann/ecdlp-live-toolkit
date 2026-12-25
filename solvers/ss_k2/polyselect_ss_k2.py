#!/usr/bin/env python3
"""Generalized Even(4,2) Conjugation polynomial selector for all ss-k2 curves (p == 3 mod 4).

Reuses the exact LLL reducer, Murphy-alpha estimator, and irreducibility checks from
solvers/ss384/polyselect_ss384.py, and exports verified CADO-NFS / cp3_240 (autom2-neg)
.poly files for ss-128, ss-192, ss-224, ss-256, and ss-320.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ss384"))

import polyselect_ss384 as ps384  # noqa: E402
from ss_k2_curves import CURVES, TARGET_CURVES, SsK2Curve  # noqa: E402


def select_even42(
    cid: str, max_a2: int = 4, even_bound: int = 12, w0: float = 0.6, clean2: bool = False
) -> dict:
    spec = CURVES[cid]
    ps384.P = spec["p"]
    ps384.N = spec["n"]
    if not clean2:
        ev = ps384.build_even_conj42(max_a2=max_a2, max_a1=even_bound, max_a0=even_bound, w0=w0)
        ev["cid"] = cid
        ev["p"] = spec["p"]
        ev["n"] = spec["n"]
        return ev

    # 2-clean search: require c4, c2, c0 all odd (so 2 never divides c(a,b) for coprime (a,b)),
    # d0 % 8 != 1 (so 2 never splits in O_{K_0}), no odd split primes p | s0, and x^{N^2} == x (mod N, c(x)).
    import math
    from filter_ss_k2 import _poly_pow_mod

    P = spec["p"]
    N = spec["n"]
    best = None
    checked = 0
    for a2 in range(1, max_a2 + 1, 2):
        for a1 in range(-even_bound | 1, even_bound + 1, 2):
            for a0 in range(-even_bound | 1, even_bound + 1, 2):
                if a0 == 0 or math.gcd(a2, math.gcd(abs(a1), abs(a0))) != 1:
                    continue
                if not ps384._is_irreducible_biquadratic(a2, a1, a0):
                    continue
                disc = a1 * a1 - 4 * a2 * a0
                if pow(disc % P, (P - 1) // 2, P) != 1:
                    continue
                checked += 1
                sd = pow(disc % P, (P + 1) // 4, P)
                inv2a2 = pow(2 * a2, -1, P)
                for sgn in (1, -1):
                    y0 = ((-a1 + sgn * sd) * inv2a2) % P
                    if pow(y0, (P - 1) // 2, P) != P - 1:
                        continue
                    u0, u2 = ps384.lll_reduce([[P, 0], [(-y0) % P, 1]])[0]
                    if u0 == 0 or u2 == 0:
                        continue
                    if u2 < 0:
                        u0, u2 = -u0, -u2
                    prod = -u0 * u2
                    if prod >= 0 and math.isqrt(prod) ** 2 == prod:
                        continue
                    if math.gcd(abs(u0), abs(u2)) != 1:
                        continue
                    res_g = a2 * u0 * u0 - a1 * u0 * u2 + a0 * u2 * u2
                    if res_g % P != 0:
                        continue
                    d0 = -u0 * u2
                    s0 = 1
                    for q in (2, 3, 5, 7, 11, 13, 17, 19, 23):
                        while d0 % (q * q) == 0:
                            d0 //= q * q
                            s0 *= q
                    if d0 % 8 == 1:
                        continue
                    if any(
                        s0 % q == 0 and d0 % q != 0 and pow(d0 % q, (q - 1) // 2, q) == 1
                        for q in (3, 5, 7, 11, 13, 17, 19, 23)
                    ):
                        continue
                    if a2 % N == 0:
                        continue
                    inv_a2 = pow(a2, -1, N)
                    f1_n = [(a0 * inv_a2) % N, 0, (a1 * inv_a2) % N, 0, 1]
                    if _poly_pow_mod([0, 1, 0, 0], N * N, f1_n, N) != [0, 1, 0, 0]:
                        continue
                    f0 = [a0, 0, a1, 0, a2]
                    f1 = [u0, 0, u2]
                    skew = math.sqrt(abs(u0) / abs(u2))
                    skew_bits = 0.5 * math.log2(max(1.0, abs(u0) * abs(u2)))
                    f0_s = max(abs(a2) * skew * skew, abs(a1), abs(a0) / (skew * skew))
                    f0_bits = math.log2(max(f0_s, 1.0))
                    al0 = ps384._murphy_alpha(f0)
                    al1 = ps384._murphy_alpha(f1)
                    eff = skew_bits + al1 / math.log(2) + w0 * (f0_bits + al0 / math.log(2))
                    imag = u0 > 0
                    rk = eff - (0.05 if imag else 0.0)
                    if best is None or rk < best["rank_key"]:
                        m = (0, pow((-y0) % P, (P + 1) // 4, P))
                        best = {
                            "rank_key": rk, "eff": eff, "skew_bits": skew_bits,
                            "f0_bits": f0_bits, "skew": skew, "al0": al0, "al1": al1, "imag": imag,
                            "f0": f0, "f1": f1, "m": m, "res_cof": abs(res_g) // P,
                            "checked": checked, "cid": cid, "p": P, "n": N, "clean2": True,
                        }
    if best is None:
        raise RuntimeError(f"no 2-clean Even(4,2) poly found for {cid}")
    return best


def format_poly(ev: dict) -> str:
    cid = ev["cid"]
    f0 = ev["f0"]
    f1 = ev["f1"]
    p = ev["p"]
    skew = ev["skew"]
    tag = " (2-clean, x^{N^2}==x)" if ev.get("clean2") else ""
    skip_note = ", skip_side1=none (c4, c2, c0 all odd)" if ev.get("clean2") else ""
    lines = [
        f"# CADO-NFS / cp3_240 Even(4,2) Conjugation polynomial pair for {cid}{tag}",
        f"# x -> -x (cp3_240 --galois autom2-neg / CADO-NFS -galois autom2.2), sqside=0 (Y=g heavy side)",
        f"# imag={ev['imag']} (unit_rank_g={0 if ev['imag'] else 1}), Res/p={ev['res_cof']}, al0={ev['al0']:+.2f}, al1={ev['al1']:+.2f}{skip_note}",
        f"n: {p}",
        f"skew: {skew:.4f}",
    ]
    for i, c in enumerate(f0):
        lines.append(f"c{i}: {c}")
    for i, c in enumerate(f1):
        lines.append(f"Y{i}: {c}")
    return "\n".join(lines) + "\n"


def parse_poly(path: Path) -> dict:
    """Parse a CADO-NFS / cp3_240 Even(4,2) .poly file into exact integer coefficients."""
    p = 0
    skew = 1.0
    c: dict[int, int] = {}
    y: dict[int, int] = {}
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        key, val = [tok.strip() for tok in s.split(":", 1)]
        if key == "n":
            p = int(val)
        elif key == "skew":
            skew = float(val)
        elif key.startswith("c") and key[1:].isdigit():
            c[int(key[1:])] = int(val)
        elif key.startswith("Y") and key[1:].isdigit():
            y[int(key[1:])] = int(val)
    f0 = [c.get(i, 0) for i in range(max(c) + 1)]
    f1 = [y.get(i, 0) for i in range(max(y) + 1)]
    assert len(f0) == 5 and f0[1] == 0 and f0[3] == 0, f"{path}: expected even deg-4 c(x)"
    assert len(f1) == 3 and f1[1] == 0, f"{path}: expected even deg-2 Y(x)"
    return {"p": p, "skew": skew, "c": f0, "Y": f1}


def verify_poly(cid: str, path: Path) -> tuple[int, int]:
    """Verify exact common root m = (0, s) in F_{p^2} \\ F_p for an exported Even(4,2) .poly."""
    curve = SsK2Curve(cid)
    poly = parse_poly(path)
    assert poly["p"] == curve.p, f"{path}: p mismatch"
    y0, _, y2 = poly["Y"]
    p = curve.p
    y_ratio = (-y0 * pow(y2, -1, p)) % p
    # Since y0/y2 = -m^2 and m = s*t with t^2 = -1 => m^2 = -s^2 => s^2 = y0/y2 mod p
    s_sq = (y0 * pow(y2, -1, p)) % p
    assert pow(s_sq, (p - 1) // 2, p) == 1, f"{path}: Y(x) does not split over F_p[t]!"
    s = pow(s_sq, (p + 1) // 4, p)
    m = (0, s)
    ps384.P = p
    assert ps384.fp2_eval_poly_q(poly["c"], m) == (0, 0), f"{path}: c(m) != 0"
    assert ps384.fp2_eval_poly_q(poly["Y"], m) == (0, 0), f"{path}: Y(m) != 0"
    assert ps384.fp2_eval_poly_q(poly["c"], (0, (-s) % p)) == (0, 0)
    assert ps384.fp2_eval_poly_q(poly["Y"], (0, (-s) % p)) == (0, 0)
    assert y_ratio != 0
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate & verify Even(4,2) Conjugation polys for ss-k2 curves")
    ap.add_argument("--curves", default=",".join(TARGET_CURVES), help="Comma-separated curve ids")
    ap.add_argument("--out-dir", default=str(HERE / "polys"), help="Output directory for .poly files")
    ap.add_argument("--max-a2", type=int, default=4)
    ap.add_argument("--even-bound", type=int, default=12)
    ap.add_argument("--w0", type=float, default=0.6)
    ap.add_argument("--clean2", action="store_true", help="Require 2-clean odd c(x), d0%%8!=1, no s0_odd splits, x^{N^2}==x")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for cid in [x.strip() for x in args.curves.split(",") if x.strip()]:
        fname = f"{cid.replace('-', '')}_conj42_even.poly"
        out_path = out_dir / fname
        if args.verify_only:
            verify_poly(cid, out_path)
            print(f"[PASS] {cid:6s} verified {out_path}")
            continue
        ev = select_even42(cid, max_a2=args.max_a2, even_bound=args.even_bound, w0=args.w0, clean2=args.clean2)
        out_path.write_text(format_poly(ev), encoding="utf-8")
        verify_poly(cid, out_path)
        print(
            f"[PASS] {cid:6s} p={ev['p'].bit_length()}b "
            f"c={ev['f0']} Y_bits={max(abs(x).bit_length() for x in ev['f1'])}b "
            f"sqrt|uv|={ev['skew_bits']:.2f}b skew={ev['skew']:.3f} "
            f"al0={ev['al0']:+.2f} al1={ev['al1']:+.2f} imag={ev['imag']} Res/p={ev['res_cof']} -> {out_path}"
        )


if __name__ == "__main__":
    main()
