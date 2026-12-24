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


def select_even42(cid: str, max_a2: int = 4, even_bound: int = 12, w0: float = 0.6) -> dict:
    spec = CURVES[cid]
    ps384.P = spec["p"]
    ps384.N = spec["n"]
    ev = ps384.build_even_conj42(max_a2=max_a2, max_a1=even_bound, max_a0=even_bound, w0=w0)
    ev["cid"] = cid
    ev["p"] = spec["p"]
    ev["n"] = spec["n"]
    return ev


def format_poly(ev: dict) -> str:
    cid = ev["cid"]
    f0 = ev["f0"]
    f1 = ev["f1"]
    p = ev["p"]
    skew = ev["skew"]
    lines = [
        f"# CADO-NFS / cp3_240 Even(4,2) Conjugation polynomial pair for {cid}",
        f"# x -> -x (cp3_240 --galois autom2-neg / CADO-NFS -galois autom2.2), sqside=0 (Y=g heavy side)",
        f"# imag={ev['imag']} (unit_rank_g={0 if ev['imag'] else 1}), Res/p={ev['res_cof']}, al0={ev['al0']:+.2f}, al1={ev['al1']:+.2f}",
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
        ev = select_even42(cid, max_a2=args.max_a2, even_bound=args.even_bound, w0=args.w0)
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
