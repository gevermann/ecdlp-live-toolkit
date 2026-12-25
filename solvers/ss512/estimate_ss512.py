#!/usr/bin/env python3
"""Clean-room MIT ss-512 / ss-512-trapdoor 2-core filter & LA budget estimator.

Anchored to verified RTX 5090 las_gpu I=17 measurements (docs/UNBROKEN_SOTA.md):
  - ss-512          (7x^4 - 9x^2 - 31,  37/35, mfb0=127): 0.36 rel/sq, 1.130 s/rel, 11.70 Bp/s
  - ss-512-trapdoor (13x^4 + 17x^2 + 19, 37/35, mfb0=127): 0.43 rel/sq, 0.960 s/rel, 11.57 Bp/s

Models duplicate attrition, C_2 2-fold orbit folding, singleton/2-core shrinkage,
and Block Wiedemann GF(N) linear algebra cost over 512-bit words (8x64b).
Zero external dependencies (pure Python 3.9+ stdlib).
"""
from __future__ import annotations

import argparse
import json
import math
import sys

CALIBRATED = {
    "ss-512": {
        "poly": "7x^4-9x^2-31",
        "p_bits": 512,
        "n_bits": 510,
        "lpb": (37, 35),
        "rel_per_sq": 0.36,
        "sec_per_rel": 1.130,
        "bpts_per_s": 11.70,
        "rels_lo": 1.5e9,
        "rels_hi": 3.0e9,
        # Scaled from ss-384's large-matrix 22.23 eff-Gnz/s (solvers/ss384/README.md:122) by (6/8)^2 = 0.5625
        # for 8x64 vs 6x64 CIOS Montgomery multiplication (total batched throughput, NOT per-lane).
        "la_eff_gnz_s": 12.5,
    },
    "ss-512-trapdoor": {
        "poly": "13x^4+17x^2+19",
        "p_bits": 512,
        "n_bits": 489,
        "lpb": (37, 35),
        "rel_per_sq": 0.43,
        "sec_per_rel": 0.960,
        "bpts_per_s": 11.57,
        "rels_lo": 1.5e9,
        "rels_hi": 3.0e9,
        "la_eff_gnz_s": 12.5,
    },
}


def validate_params(dup_frac: float, merge_keep: float, avg_deg: float, q_decay: float) -> None:
    if not all(math.isfinite(x) for x in (dup_frac, merge_keep, avg_deg, q_decay)):
        raise ValueError("all numeric parameters must be finite")
    if not (0.0 <= dup_frac < 1.0):
        raise ValueError("dup_frac must satisfy 0 <= dup_frac < 1")
    if merge_keep <= 0.0:
        raise ValueError("merge_keep must be > 0")
    if avg_deg <= 0.0:
        raise ValueError("avg_deg must be > 0")
    if q_decay <= 0.0:
        raise ValueError("q_decay must be > 0")


def estimate_curve(cid: str, dup_frac: float = 0.15, merge_keep: float = 0.012,
                   avg_deg: float = 100.0, q_decay: float = 1.0,
                   dph_lo: float = 0.463, dph_hi: float = 0.55) -> dict:
    """Estimate 1x RTX 5090 sieve + Block Wiedemann LA budget using ss-384's 3*N_m^2*deg/eff_Gnz_s rule."""
    validate_params(dup_frac, merge_keep, avg_deg, q_decay)
    cfg = CALIBRATED[cid]
    sieve_h_lo = (cfg["rels_lo"] * cfg["sec_per_rel"] * q_decay) / 3600.0
    sieve_h_hi = (cfg["rels_hi"] * cfg["sec_per_rel"] * q_decay) / 3600.0
    uniq_lo = cfg["rels_lo"] * (1.0 - dup_frac)
    uniq_hi = cfg["rels_hi"] * (1.0 - dup_frac)
    # Sub-LPB + C_2 folding + Markowitz merge ratio (ss-384 achieved ~1.0-1.4% of R_uniq -> 10M-14M rows).
    nm_lo = uniq_lo * merge_keep
    nm_hi = uniq_hi * merge_keep
    # Exact solvers/ss384/README.md:122 convention: eff-Gnz/s already includes batch width W.
    la_h_lo = (3.0 * nm_lo * nm_lo * avg_deg) / (cfg["la_eff_gnz_s"] * 1e9 * 3600.0)
    la_h_hi = (3.0 * nm_hi * nm_hi * avg_deg) / (cfg["la_eff_gnz_s"] * 1e9 * 3600.0)
    tot_h_lo = sieve_h_lo + la_h_lo
    tot_h_hi = sieve_h_hi + la_h_hi
    return {
        "cid": cid,
        "poly": cfg["poly"],
        "merge_keep": merge_keep,
        "avg_deg": avg_deg,
        "q_decay": q_decay,
        "sieve_h": (sieve_h_lo, sieve_h_hi),
        "nm_m": (nm_lo / 1e6, nm_hi / 1e6),
        "la_h": (la_h_lo, la_h_hi),
        "la_pct": (100.0 * la_h_lo / tot_h_lo, 100.0 * la_h_hi / tot_h_hi),
        "tot_h": (tot_h_lo, tot_h_hi),
        "cost": (tot_h_lo * dph_lo, tot_h_hi * dph_hi),
    }


def sweep_sensitivity(cid: str, dup_frac: float = 0.15, q_decay: float = 1.0) -> list[dict]:
    rows = []
    for mk in (0.008, 0.012, 0.018, 0.025, 0.035):
        for deg in (80.0, 100.0, 120.0):
            rows.append(estimate_curve(cid, dup_frac=dup_frac, merge_keep=mk, avg_deg=deg, q_decay=q_decay))
    return rows


def selftest() -> int:
    r1 = estimate_curve("ss-512")
    r2 = estimate_curve("ss-512-trapdoor")
    # Anchor consistency against docs/UNBROKEN_SOTA.md sieve-only ranges:
    assert 470000 <= r1["sieve_h"][0] <= 472000 and 940000 <= r1["sieve_h"][1] <= 943000, r1["sieve_h"]
    assert 399000 <= r2["sieve_h"][0] <= 401000 and 799000 <= r2["sieve_h"][1] <= 801000, r2["sieve_h"]
    assert r2["sieve_h"][0] < r1["sieve_h"][0]
    assert r1["la_h"][0] > 0.0 and r1["la_h"][1] > r1["la_h"][0]
    sw = sweep_sensitivity("ss-512")
    sw2 = sweep_sensitivity("ss-512", q_decay=2.0)
    assert len(sw) == 15 and sw[-1]["la_h"][1] > sw[0]["la_h"][1]
    assert abs(sw2[0]["sieve_h"][0] - 2.0 * sw[0]["sieve_h"][0]) < 1e-6
    for bad in ((1.0, 0.012, 100.0, 1.0), (0.15, 0.0, 100.0, 1.0),
                (0.15, 0.012, 0.0, 1.0), (0.15, 0.012, 100.0, 0.0),
                (0.15, 0.012, 100.0, float("nan")), (0.15, 0.012, 100.0, float("inf"))):
        try:
            validate_params(*bad)
            raise AssertionError(f"expected ValueError for {bad}")
        except ValueError:
            pass
    print(f"[PASS] estimate_ss512 selftest: ss-512 sieve={r1['sieve_h'][0]/1e3:.1f}k-{r1['sieve_h'][1]/1e3:.1f}k h (+LA {r1['la_h'][0]/1e3:.1f}k-{r1['la_h'][1]/1e3:.1f}k h), "
          f"trapdoor sieve={r2['sieve_h'][0]/1e3:.1f}k-{r2['sieve_h'][1]/1e3:.1f}k h (+LA {r2['la_h'][0]/1e3:.1f}k-{r2['la_h'][1]/1e3:.1f}k h), sweep={len(sw)} pts OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="ss-512 / ss-512-trapdoor 2-core filter & LA budget estimator")
    ap.add_argument("cmd", nargs="?", default="report", choices=("report", "sweep", "selftest"))
    ap.add_argument("--dup-frac", type=float, default=0.15)
    ap.add_argument("--merge-keep", type=float, default=0.012)
    ap.add_argument("--avg-deg", type=float, default=100.0)
    ap.add_argument("--q-decay", type=float, default=1.0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    if args.cmd == "selftest":
        return selftest()
    try:
        validate_params(args.dup_frac, args.merge_keep, args.avg_deg, args.q_decay)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if args.cmd == "sweep":
        if args.json:
            payload = {
                cid: sweep_sensitivity(cid, dup_frac=args.dup_frac, q_decay=args.q_decay)
                for cid in ("ss-512-trapdoor", "ss-512")
            }
            print(json.dumps(payload, indent=2, allow_nan=False))
            return 0
        for cid in ("ss-512-trapdoor", "ss-512"):
            print(f"=== {cid} 2-core/LA sensitivity sweep (dup={args.dup_frac:.2f}, q_decay={args.q_decay:.2f}x) ===")
            print("  keep  | deg |   N_m (M)   |     LA GPU-h     |  LA %  |   Total GPU-h")
            for r in sweep_sensitivity(cid, dup_frac=args.dup_frac, q_decay=args.q_decay):
                print(
                    f"  {r['merge_keep']:.3f} | {r['avg_deg']:3.0f} | "
                    f"{r['nm_m'][0]:4.1f}–{r['nm_m'][1]:4.1f}  | "
                    f"{r['la_h'][0]:6,.0f}–{r['la_h'][1]:6,.0f} | "
                    f"{r['la_pct'][0]:4.1f}%–{r['la_pct'][1]:4.1f}% | "
                    f"{r['tot_h'][0]:7,.0f}–{r['tot_h'][1]:7,.0f}"
                )
        return 0
    results = [
        estimate_curve(cid, dup_frac=args.dup_frac, merge_keep=args.merge_keep,
                       avg_deg=args.avg_deg, q_decay=args.q_decay)
        for cid in ("ss-512-trapdoor", "ss-512")
    ]
    if args.json:
        print(json.dumps(results, indent=2, allow_nan=False))
        return 0
    for r in results:
        print(f"=== {r['cid']} ({r['poly']}) ===")
        print(f"  Sieve (1x 5090, q_decay={r['q_decay']:.2f}x): {r['sieve_h'][0]:,.0f} – {r['sieve_h'][1]:,.0f} GPU-h")
        print(f"  Est. 2-core N_m: {r['nm_m'][0]:.1f}M – {r['nm_m'][1]:.1f}M rows (avg_deg={args.avg_deg:.0f})")
        print(f"  LA (model, uncalibrated): {r['la_h'][0]:,.0f} – {r['la_h'][1]:,.0f} GPU-h ({r['la_pct'][0]:.2f}%–{r['la_pct'][1]:.2f}%)")
        print(f"  Total: {r['tot_h'][0]:,.0f} – {r['tot_h'][1]:,.0f} GPU-h (${r['cost'][0]:,.0f} – ${r['cost'][1]:,.0f} @ $0.463–$0.55/hr)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
