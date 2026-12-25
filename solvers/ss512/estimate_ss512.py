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
import math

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
        "la_eff_gnz_s": 18.0,  # ~0.46x of ss-384's 39.28 eff-Gnz/s (8x64 vs 6x64 limb ratio scaled)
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
        "la_eff_gnz_s": 18.0,
    },
}


def estimate_curve(cid: str, dup_frac: float = 0.15, merge_keep: float = 0.18,
                   avg_deg: float = 120.0, dph_lo: float = 0.463, dph_hi: float = 0.55) -> dict:
    cfg = CALIBRATED[cid]
    sieve_h_lo = (cfg["rels_lo"] * cfg["sec_per_rel"]) / 3600.0
    sieve_h_hi = (cfg["rels_hi"] * cfg["sec_per_rel"]) / 3600.0
    uniq_lo = cfg["rels_lo"] * (1.0 - dup_frac)
    uniq_hi = cfg["rels_hi"] * (1.0 - dup_frac)
    # After C_2 folding & Markowitz merge to target density avg_deg
    nm_lo = uniq_lo * merge_keep
    nm_hi = uniq_hi * merge_keep
    # Block Wiedemann (batch width W=64, ~2 * N_m / W iterations of SpMV over N_m * avg_deg nonzeros):
    # Wait: ss-384's 39.28 eff-Gnz/s already measures effective nnz/s per lane of batched SpMV,
    # so total scalar-equivalent nonzero-ops = 2 * N_m * (N_m * avg_deg) / W_eff?
    # Better: anchor directly to ss-384's measured 300-588 h at N_m=10M-14M, scaling quadratically in N_m
    # and linearly in avg_deg & limb-width ratio (8x64 vs 6x64 = 1.33x, ~0.46x effective Gnz/s).
    # For ss-512, LA is only ~10-30% of sieve at tuned N_m (docs/UNBROKEN_SOTA.md); keep model honest.
    la_bw_h_lo = (2.0 * nm_lo * nm_lo * avg_deg) / (cfg["la_eff_gnz_s"] * 1e9 * 3600.0 * 64.0)
    la_bw_h_hi = (2.0 * nm_hi * nm_hi * avg_deg) / (cfg["la_eff_gnz_s"] * 1e9 * 3600.0 * 64.0)
    la_h_lo = la_bw_h_lo
    la_h_hi = la_bw_h_hi
    tot_h_lo = sieve_h_lo + la_h_lo
    tot_h_hi = sieve_h_hi + la_h_hi
    return {
        "cid": cid,
        "poly": cfg["poly"],
        "sieve_h": (sieve_h_lo, sieve_h_hi),
        "nm_m": (nm_lo / 1e6, nm_hi / 1e6),
        "la_h": (la_h_lo, la_h_hi),
        "tot_h": (tot_h_lo, tot_h_hi),
        "cost": (tot_h_lo * dph_lo, tot_h_hi * dph_hi),
    }


def selftest() -> int:
    r1 = estimate_curve("ss-512")
    r2 = estimate_curve("ss-512-trapdoor")
    # Anchor consistency against docs/UNBROKEN_SOTA.md sieve-only ranges:
    assert 470000 <= r1["sieve_h"][0] <= 472000 and 940000 <= r1["sieve_h"][1] <= 943000, r1["sieve_h"]
    assert 399000 <= r2["sieve_h"][0] <= 401000 and 799000 <= r2["sieve_h"][1] <= 801000, r2["sieve_h"]
    assert r2["sieve_h"][0] < r1["sieve_h"][0]
    assert r1["la_h"][0] > 0.0 and r1["la_h"][1] > r1["la_h"][0]
    print(f"[PASS] estimate_ss512 selftest: ss-512 sieve={r1['sieve_h'][0]/1e3:.1f}k-{r1['sieve_h'][1]/1e3:.1f}k h (+LA {r1['la_h'][0]/1e3:.1f}k-{r1['la_h'][1]/1e3:.1f}k h), "
          f"trapdoor sieve={r2['sieve_h'][0]/1e3:.1f}k-{r2['sieve_h'][1]/1e3:.1f}k h (+LA {r2['la_h'][0]/1e3:.1f}k-{r2['la_h'][1]/1e3:.1f}k h)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="ss-512 / ss-512-trapdoor 2-core filter & LA budget estimator")
    ap.add_argument("cmd", nargs="?", default="report", choices=("report", "selftest"))
    ap.add_argument("--dup-frac", type=float, default=0.15)
    ap.add_argument("--merge-keep", type=float, default=0.18)
    ap.add_argument("--avg-deg", type=float, default=120.0)
    args = ap.parse_args()
    if args.cmd == "selftest":
        return selftest()
    for cid in ("ss-512-trapdoor", "ss-512"):
        r = estimate_curve(cid, dup_frac=args.dup_frac, merge_keep=args.merge_keep, avg_deg=args.avg_deg)
        print(f"=== {cid} ({r['poly']}) ===")
        print(f"  Sieve (1x 5090): {r['sieve_h'][0]:,.0f} – {r['sieve_h'][1]:,.0f} GPU-h")
        print(f"  Est. 2-core N_m: {r['nm_m'][0]:.1f}M – {r['nm_m'][1]:.1f}M rows (avg_deg={args.avg_deg:.0f})")
        print(f"  LA (model, uncalibrated): {r['la_h'][0]:,.0f} – {r['la_h'][1]:,.0f} GPU-h")
        print(f"  Total: {r['tot_h'][0]:,.0f} – {r['tot_h'][1]:,.0f} GPU-h (${r['cost'][0]:,.0f} – ${r['cost'][1]:,.0f} @ $0.463–$0.55/hr)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
