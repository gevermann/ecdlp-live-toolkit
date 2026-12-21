#!/usr/bin/env python3
"""Early excess & LPB-window progress estimator for CP3-240 autom3.2g shards.

DEPRECATED: Superseded by analyze_rels.py (which handles both legacy and I-tagged
shard names, Taken: lines, and non-Galois shards cleanly). Kept for historical reference.

Samples canonical autom3.2g .rels.gz shards (each represents 3 emitted relations),
measures per-(lpb0, lpb1) retention rates (e.g. 29/30, 30/31, 31/32), and estimates
both raw emitted relations and proximity to purge closure at each LPB window.
"""
from __future__ import annotations

import argparse
import gzip
import math
from pathlib import Path
import random
from typing import Dict, List, Tuple


WINDOWS: List[Tuple[int, int]] = [
    (29, 30),
    (30, 31),
    (31, 32),
]

# Approximate prime counts pi(2^b) for reference (ideals on deg 6/3 average ~1.0x pi(2^b) per side)
def approx_pi(bits: int) -> float:
    n = 1 << bits
    return n / (math.log(n) - 1.0)


def main() -> int:
    ap = argparse.ArgumentParser(description="Check CP3-240 autom3.2g relation counts and LPB 30/31 retention.")
    ap.add_argument("--shards-dir", type=Path, default=Path("data/cp3_240_shards/fleet"))
    ap.add_argument("--sample", type=int, default=200, help="Number of shards to sample (0 = all)")
    ap.add_argument("--mult", type=int, default=3, help="Galois orbit multiplier (default: 3 for autom3.2g)")
    args = ap.parse_args()

    files = sorted(args.shards_dir.rglob("*.rels.gz"))
    if not files:
        print(f"No .rels.gz shards found in {args.shards_dir}")
        return 0

    total_bytes = sum(f.stat().st_size for f in files)
    rng = random.Random(42)
    samp = files if (args.sample <= 0 or len(files) <= args.sample) else rng.sample(files, args.sample)

    s_bytes = 0
    s_rels = 0
    win_hits: Dict[Tuple[int, int], int] = {w: 0 for w in WINDOWS}

    for f in samp:
        s_bytes += f.stat().st_size
        with gzip.open(f, "rt", encoding="ascii", errors="replace") as fh:
            for line in fh:
                if not line or line[0] == "#" or ":" not in line:
                    continue
                parts = line.rstrip("\n").split(":")
                if len(parts) != 3:
                    continue
                s_rels += 1
                m0 = max((int(tok, 16).bit_length() for tok in parts[1].split(",") if tok), default=0)
                m1 = max((int(tok, 16).bit_length() for tok in parts[2].split(",") if tok), default=0)
                for b0, b1 in WINDOWS:
                    if m0 <= b0 and m1 <= b1:
                        win_hits[(b0, b1)] += 1

    scale = (total_bytes / s_bytes) if s_bytes > 0 else 0.0
    est_sieved = s_rels * scale
    est_emitted = est_sieved * args.mult

    print(f"Shards: {len(files):,} ({total_bytes/1e6:.1f} MB) | Sampled: {len(samp):,} ({s_rels:,} sieved rels)")
    print(f"Est. total sieved: {est_sieved/1e6:.2f}M | Est. emitted ({args.mult}x): {est_emitted/1e6:.2f}M\n")
    print(f"{'LPB Window':<12} {'Retention':>10} {'Est. Emitted':>14} {'~Ideals (pi0+pi1)':>18} {'Emitted / Ideals':>17}")
    print("-" * 76)
    for b0, b1 in WINDOWS:
        frac = (win_hits[(b0, b1)] / s_rels) if s_rels else 0.0
        em = est_emitted * frac
        ideals = approx_pi(b0) + approx_pi(b1)
        ratio = em / ideals if ideals else 0.0
        print(f"({b0}, {b1})     {frac*100:>9.1f}% {em/1e6:>13.2f}M {ideals/1e6:>17.1f}M {ratio:>16.3f}x")
    print("\nNote: purge typically closes around 0.40x–0.50x (emitted / total ideals) after singleton pruning.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
