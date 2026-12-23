#!/usr/bin/env python3
"""Empirical joint-tuple 2-core, sieve, RAM, and U384 LA estimator for ss-384.

Grounded in:
  - Measured RTX 5090 (sm_120, CUDA 12.8) las_gpu v4 rates on ss384_conj42_even.poly
    (Even(4,2) 3x^4 + 3x^2 + 16, sqside=0, autom2-neg, 0.502 special-Qs/prime).
  - Full I=16 Checkpoint A dataset across q=[128,000,000, 285,000,000):
    785 disjoint shards, 253,361,590 raw / 227,236,195 unique relations (dup=10.31%),
    verified with filter_ss384 --markowitz -> after_purge=0 (~100 GiB peak RAM).
  - Exact empirical joint-tuple 2-core fixed-point analysis on real shard relations.

Why the earlier Molloy-Reed independent-Poisson estimate (estimate_2core) failed:
  With mfb0=98, mfb1=112 fixed-norm cofactorization, large primes within a relation are
  strongly anti-correlated. On 995,225 real relations from [128M, 285M):
    - P(#non-q odd primes >= 2^30 == 0) = 3.24%  (Poisson predicted 10.03%, 3.1x high)
    - P(max_non_q <= 2^28)               = 0.43%  (Poisson predicted  3.90%, 9.1x high)
    - P(max_non_q <= 2^26)               = 0.09%  (Poisson predicted  0.58%, 6.5x high)
  As a result, survival is NOT a smooth ramp from 200M unique relations — it is a sharp
  first-order phase transition near R_uniq ~ 1.02B-1.10B, jumping from 0% to 14%-30%.

Pass --rels <shard.rels[.gz] ...> to run the empirical joint-tuple fixed point directly
on real relation files (pure Python 3.9+ stdlib, zero external dependencies).
"""
import argparse
from collections import Counter
import gzip
import math
import os
import re

# Measured autom2-neg (x -> -x) side-0 special-Q density per prime:
# 10,159 sqs in [32,000,000, 32,350,000) vs pi(32.35M) - pi(32M) ~= 20,247 primes.
SQ_DENSITY_PER_PRIME = 0.502

# Average C_2-folded degree-1 ideal orbits per prime:
#   side 0: Y2*x^2 + Y0 (deg 2, even)        -> 0.5000 orbits/prime
#   side 1: 3*x^4 + 3*x^2 + 16 (deg 4, even) -> 0.4718 orbits/prime (0.9435 roots/prime)
SIDE0_ORBITS_PER_PRIME = 0.5000
SIDE1_ORBITS_PER_PRIME = 0.4718

# Measured filter_ss384 peak RAM per unique relation (flat CSR + dedup + col_rows).
FILTER_BYTES_PER_UNIQ_REL = 470.0

# Measured RTX 5090 (sm_120, CUDA 12.8) las_gpu v4 points on ss384_conj42_even.poly:
MEASURED_SIEVE = {
    14: {"lpb0": 34, "lpb1": 32, "lim0": 16_000_000, "lim1": 8_000_000,
         "q_ref": 32e6, "rel_per_sq": 2.36, "rel_per_s": 239.3, "gpu_s_per_rel": 0.00418,
         "sample_sqs": 10_159, "sample_rels": 23_975, "sample_uniq": 23_940, "sample_dups": 35},
    15: {"lpb0": 35, "lpb1": 33, "lim0": 32_000_000, "lim1": 16_000_000,
         "q_ref": 64e6, "rel_per_sq": 14.18, "rel_per_s": 399.1, "gpu_s_per_rel": 0.00251},
    16: {"lpb0": 36, "lpb1": 34, "lim0": 64_000_000, "lim1": 32_000_000,
         "q_ref": 128e6, "rel_per_sq": 67.25, "rel_per_s": 490.8, "gpu_s_per_rel": 0.00204,
         "sample_sqs": 1_087, "sample_rels": 73_098, "sample_uniq": 73_097, "sample_dups": 1,
         "decay_pts": [
             (128e6, 67.25, 490.8),
             (200e6, 63.09, 450.2),
             (286e6, 55.97, 421.9),
             (512e6, 50.06, 376.8),
         ]},
}

# Verified full Checkpoint A summary (785 disjoint shards, q=[128M, 285M), Even(4,2) I=16):
CHECKPOINT_A = {
    "q_lo": 128_000_000,
    "q_hi": 285_000_000,
    "shards": 785,
    "raw_rels": 253_361_590,
    "dups": 26_125_395,
    "uniq_rels": 227_236_195,
    "after_purge": 0,
}

# Embedded empirical joint-tuple sub-LPB cliff results (n=32,950 sampled across [128M, 285M)):
# (b0, b1, keep_frac, cliff_r_uniq, cliff_s, surv_r, surv_c)
EMPIRICAL_SUBLPB_CLIFFS = [
    (36, 34, 1.0000, 1_020e6, 0.144, 146.9e6, 99.3e6),
    (35, 34, 0.7863,   972e6, 0.157, 119.6e6, 86.0e6),
    (35, 33, 0.6298,   983e6, 0.202, 125.2e6, 91.1e6),
    (34, 33, 0.4649,   946e6, 0.249, 109.7e6, 85.1e6),
    (34, 32, 0.3626,   979e6, 0.262,  92.9e6, 73.0e6),
    (33, 32, 0.2499,   968e6, 0.292,  70.7e6, 59.6e6),
    (33, 31, 0.1935, 1_020e6, 0.188,  37.1e6, 32.6e6),
    (32, 32, 0.1602, 1_013e6, 0.345,  56.0e6, 49.7e6),
    (32, 31, 0.1238, 1_050e6, 0.383,  49.8e6, 44.8e6),
    (31, 31, 0.0738, 1_161e6, 0.403,  34.6e6, 33.0e6),
]

# Legacy top-octave hit counts retained solely for --show-poisson diagnostics:
MEASURED_OCTAVE_HITS = {
    14: {
        "min_b0": 27, "min_b1": 25,
        "s0": {27: 6208 / 23940, 28: 6506 / 23940, 29: 6826 / 23940, 30: 6749 / 23940,
               31: 6819 / 23940, 32: 6812 / 23940, 33: 6463 / 23940, 34: 6560 / 23940},
        "s1": {25: 4490 / 23940, 26: 4470 / 23940, 27: 4600 / 23940, 28: 4625 / 23940,
               29: 4820 / 23940, 30: 4776 / 23940, 31: 4996 / 23940, 32: 5010 / 23940},
    },
    16: {
        "min_b0": 29, "min_b1": 27,
        "s0": {29: 10235 / 36963, 30: 10219 / 36963, 31: 10101 / 36963, 32: 9819 / 36963,
               33: 9459 / 36963, 34: 9046 / 36963, 35: 8350 / 36963, 36: 7989 / 36963},
        "s1": {27: 7061 / 36963, 28: 6992 / 36963, 29: 7122 / 36963, 30: 7206 / 36963,
               31: 7454 / 36963, 32: 7419 / 36963, 33: 7538 / 36963, 34: 7538 / 36963},
    },
}

_SHARD_Q_RE = re.compile(r"_(\d+)_(\d+)\.rels(?:\.gz)?$")


def approx_li_primes(x):
    """Smooth logarithmic-integral prime count estimate pi(x) ~ x / (ln(x) - 1)."""
    if x < 4:
        return 0.0
    return x / (math.log(x) - 1.0)


def c2_folded_fb_ideals(lpb0, lpb1):
    """Expected C_2-folded ideal column count up to (2^lpb0, 2^lpb1)."""
    n0 = approx_li_primes(2.0 ** lpb0) * SIDE0_ORBITS_PER_PRIME
    n1 = approx_li_primes(2.0 ** lpb1) * SIDE1_ORBITS_PER_PRIME
    return n0, n1


def fit_power_law_decay(pts, idx):
    """Fit power-law y(q) = c * q^(-alpha) across measured (q, rel_sq, rel_s) points."""
    xs = [math.log(p[0]) for p in pts]
    ys = [math.log(p[idx]) for p in pts]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    alpha = -num / den
    c = math.exp(my + alpha * mx)
    return alpha, c


def integrate_sieve_time_s(raw_rels, q_ref, rel_per_sq_ref, rel_per_s_ref,
                           alpha_sq, alpha_rate, sq_density=SQ_DENSITY_PER_PRIME):
    """Integrate sieve time across [q_ref, q_max] using real autom2-neg special-Q density and decay."""
    if raw_rels <= 0.0:
        return 0.0, q_ref
    if not math.isfinite(sq_density) or sq_density <= 0.0:
        raise ValueError("sq_density must be finite and > 0")
    rels_acc = 0.0
    time_s = 0.0
    q = q_ref
    step_mul = 1.015
    for _ in range(4000):
        q_next = q * step_mul
        q_mid = math.sqrt(q * q_next)
        d_sq = sq_density * max(0.0, approx_li_primes(q_next) - approx_li_primes(q))
        ratio = q_mid / q_ref
        r_sq = rel_per_sq_ref * (ratio ** (-alpha_sq))
        r_s = rel_per_s_ref * (ratio ** (-alpha_rate))
        d_rels = d_sq * r_sq
        if rels_acc + d_rels >= raw_rels:
            frac = (raw_rels - rels_acc) / max(d_rels, 1e-30)
            time_s += (d_rels * frac) / r_s
            q = q + (q_next - q) * frac
            return time_s, q
        rels_acc += d_rels
        time_s += d_rels / r_s
        q = q_next
    raise RuntimeError(f"integrate_sieve_time_s did not reach raw_rels={raw_rels:.3e} within 4000 steps")


def estimate_2core(logI, unique_rels):
    """DEPRECATED independent-Poisson 2-core model (retained only for --show-poisson).

    Massively overestimates survival on fixed-norm mfb0=98/mfb1=112 relations because it
    ignores anti-correlation among large primes within a single relation.
    """
    if unique_rels <= 0.0:
        return 0.0, 0.0, 0.0
    octs = MEASURED_OCTAVE_HITS[logI]
    bins = []
    for b, h in octs["s0"].items():
        bins.append((max(1.0, (approx_li_primes(2.0 ** b) - approx_li_primes(2.0 ** (b - 1))) * SIDE0_ORBITS_PER_PRIME), h))
    for b, h in octs["s1"].items():
        bins.append((max(1.0, (approx_li_primes(2.0 ** b) - approx_li_primes(2.0 ** (b - 1))) * SIDE1_ORBITS_PER_PRIME), h))
    for b in range(17, octs["min_b0"]):
        bins.append((max(1.0, (approx_li_primes(2.0 ** b) - approx_li_primes(2.0 ** (b - 1))) * SIDE0_ORBITS_PER_PRIME), 0.27))
    for b in range(17, octs["min_b1"]):
        bins.append((max(1.0, (approx_li_primes(2.0 ** b) - approx_li_primes(2.0 ** (b - 1))) * SIDE1_ORBITS_PER_PRIME), 0.19))
    small_fixed = approx_li_primes(2.0 ** 16) * (SIDE0_ORBITS_PER_PRIME + SIDE1_ORBITS_PER_PRIME)

    s = 1.0
    for _ in range(300):
        exp_sum = 0.0
        for M, h in bins:
            exp_sum += h * math.exp(-(h * unique_rels / M) * s)
        s = math.exp(-exp_sum)
    surv_rels = unique_rels * s
    surv_cols = small_fixed
    for M, h in bins:
        x = (h * unique_rels / M) * s
        surv_cols += M * (1.0 - (1.0 + x) * math.exp(-x))
    return s, surv_rels, surv_cols


def _open_rel_file(path):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path, "r")


def load_rel_bit_tuples(paths, stride=1, max_samples=0, q_lo=None, q_hi=None):
    """Load odd-exponent (non-square, non-special-Q) prime bit-lengths >= 17 from .rels[.gz]."""
    if stride <= 0:
        raise ValueError("stride must be >= 1")
    tuples = []
    seen = 0
    for path in paths:
        m = _SHARD_Q_RE.search(os.path.basename(path))
        file_q_lo = int(m.group(1)) if m else q_lo
        file_q_hi = int(m.group(2)) if m else q_hi
        with _open_rel_file(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                seen += 1
                if (seen - 1) % stride != 0:
                    continue
                if line.startswith("Taken:"):
                    line = line[6:].strip()
                parts = line.split(":")
                if len(parts) != 3:
                    continue
                c0 = Counter(int(x, 16) for x in parts[1].split(",") if x)
                c1 = Counter(int(x, 16) for x in parts[2].split(",") if x)
                o0 = [p for p, ex in c0.items() if ex & 1]
                o1 = [p for p, ex in c1.items() if ex & 1]
                dropped_q = False
                b0 = []
                for p in o0:
                    if not dropped_q and file_q_lo is not None and file_q_hi is not None and file_q_lo <= p < file_q_hi:
                        dropped_q = True
                        continue
                    if p >= (1 << 17):
                        b0.append(p.bit_length())
                b1 = [p.bit_length() for p in o1 if p >= (1 << 17)]
                tuples.append((b0, b1))
                if max_samples > 0 and len(tuples) >= max_samples:
                    return tuples
    return tuples


def prepare_empirical_model(tuples, max_b0=36, max_b1=34):
    """Filter tuples to (max_b0, max_b1) and group identical >=25-bit patterns for fast solving."""
    if not tuples:
        raise ValueError("tuples must be non-empty")
    sub = [
        (b0, b1) for b0, b1 in tuples
        if (max(b0) if b0 else 0) <= max_b0 and (max(b1) if b1 else 0) <= max_b1
    ]
    keep = len(sub) / len(tuples)
    if not sub:
        return None
    m0 = {b: max(1.0, (approx_li_primes(2.0 ** b) - approx_li_primes(2.0 ** (b - 1))) * SIDE0_ORBITS_PER_PRIME)
          for b in range(17, 39)}
    m1 = {b: max(1.0, (approx_li_primes(2.0 ** b) - approx_li_primes(2.0 ** (b - 1))) * SIDE1_ORBITS_PER_PRIME)
          for b in range(17, 39)}
    h0, h1, pat = Counter(), Counter(), Counter()
    for b0, b1 in sub:
        for b in b0:
            h0[b] += 1
        for b in b1:
            h1[b] += 1
        key = (tuple(sorted(b for b in b0 if b >= 25)), tuple(sorted(b for b in b1 if b >= 25)))
        pat[key] += 1
    bins, bin_map = [], {}
    for side, hdict, mdict in ((0, h0, m0), (1, h1, m1)):
        for b, cnt in sorted(hdict.items()):
            bin_map[(side, b)] = len(bins)
            bins.append((mdict[b], cnt / len(sub)))
    pats = []
    for (t0, t1), w in pat.items():
        c = Counter()
        for b in t0:
            c[bin_map[(0, b)]] += 1
        for b in t1:
            c[bin_map[(1, b)]] += 1
        pats.append((tuple(c.items()), w))
    return {"keep": keep, "n_sub": len(sub), "bins": bins, "pats": pats}


def solve_empirical_2core(model, r_uniq_total, max_iters=200, tol=1e-5):
    """Solve the exact empirical joint-tuple 2-core fixed point s = E[prod (1 - exp(-c_k s))]."""
    r_eff = r_uniq_total * model["keep"]
    bins = model["bins"]
    pats = model["pats"]
    inv_n = 1.0 / model["n_sub"]
    ck = [h * r_eff / M for M, h in bins]
    s = 1.0
    for _ in range(max_iters):
        pk = [1.0 - math.exp(-c * s) for c in ck]
        tot = 0.0
        for items, w in pats:
            pr = w
            for k, cnt in items:
                v = pk[k]
                pr *= v if cnt == 1 else (v ** cnt)
            tot += pr
        s_new = tot * inv_n
        if abs(s_new - s) < tol:
            s = s_new
            break
        s = s_new
    surv_r = r_eff * s
    surv_c = approx_li_primes(2.0 ** 16) * (SIDE0_ORBITS_PER_PRIME + SIDE1_ORBITS_PER_PRIME)
    for (M, _), c in zip(bins, ck):
        x = c * s
        surv_c += M * (1.0 - (1.0 + x) * math.exp(-x))
    return s, surv_r, surv_c


def find_empirical_cliff(model, lo=100e6, hi=4_000e6, steps=12, threshold=0.01):
    """Binary-search the minimum R_uniq where empirical joint-tuple survival exceeds threshold."""
    if solve_empirical_2core(model, hi)[0] < threshold:
        return None
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if solve_empirical_2core(model, mid)[0] >= threshold:
            hi = mid
        else:
            lo = mid
    s, sr, sc = solve_empirical_2core(model, hi)
    return hi, s, sr, sc


def parse_lpb_pair(spec):
    parts = spec.split("/")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"expected B0/B1 pair, got {spec!r}")
    b0, b1 = int(parts[0]), int(parts[1])
    if not (20 <= b0 <= 38 and 20 <= b1 <= 38):
        raise argparse.ArgumentTypeError(f"LPB bounds must be in 20..38, got {spec!r}")
    return (b0, b1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rels", nargs="+", default=[],
                    help="Run empirical joint-tuple 2-core directly on real .rels[.gz] shard(s)")
    ap.add_argument("--stride", type=int, default=10,
                    help="Line sampling stride when reading --rels (default: 10)")
    ap.add_argument("--max-samples", type=int, default=50_000,
                    help="Max relations to sample with --rels (default: 50000; 0=unlimited)")
    ap.add_argument("--lpb-cutoffs", nargs="+", type=parse_lpb_pair,
                    default=[(36, 34), (35, 33), (34, 32), (33, 31), (32, 31)],
                    help="Sub-LPB B0/B1 cutoffs to test with --rels")
    ap.add_argument("--q-lo", type=int, default=None, help="Fallback special-Q lower bound for --rels")
    ap.add_argument("--q-hi", type=int, default=None, help="Fallback special-Q upper bound for --rels")
    ap.add_argument("--bwc-gnz", type=float, default=44.45,
                    help="Measured bwc_u384 eff-Gnz/s on RTX 5090 (default 44.45 batch4, n=262k, deg=24)")
    ap.add_argument("--la-overhead", type=float, default=2.0,
                    help="Multiplier on LA time for real skewed matrix vs uniform deg=24 (default 2.0)")
    ap.add_argument("--dup-frac", type=float, default=0.20,
                    help="Assumed full-span duplicate fraction in [0, 1) (default 0.20; Checkpoint A measured 10.3%%)")
    ap.add_argument("--merge-deg", type=int, default=80,
                    help="Post-merge average matrix row weight (default 80)")
    ap.add_argument("--show-poisson", action="store_true",
                    help="Also print the deprecated independent-Poisson estimate_2core table for comparison")
    args = ap.parse_args()

    if not math.isfinite(args.bwc_gnz) or args.bwc_gnz <= 0.0:
        ap.error("--bwc-gnz must be finite and > 0")
    if not math.isfinite(args.la_overhead) or args.la_overhead <= 0.0:
        ap.error("--la-overhead must be finite and > 0")
    if not (0.0 <= args.dup_frac < 1.0):
        ap.error("--dup-frac must be in [0, 1)")
    if args.merge_deg <= 0:
        ap.error("--merge-deg must be > 0")

    if args.rels:
        tuples = load_rel_bit_tuples(args.rels, stride=args.stride, max_samples=args.max_samples,
                                     q_lo=args.q_lo, q_hi=args.q_hi)
        if not tuples:
            ap.error("no relations parsed from --rels")
        r_ref = CHECKPOINT_A["uniq_rels"]
        print(f"Empirical joint-tuple 2-core ({len(tuples):,} sampled real relations, ref R_uniq={r_ref/1e6:.1f}M):")
        print("B0/B1 | keep%  | R_keep@ref | FB_ideals | cliff_R_uniq |   s%  | surv_r | surv_c | excess | s@ref")
        for b0, b1 in args.lpb_cutoffs:
            model = prepare_empirical_model(tuples, b0, b1)
            if model is None or model["keep"] < 0.002:
                keep = 0.0 if model is None else model["keep"]
                print(f"{b0}/{b1} | {keep*100:5.2f}% | {r_ref*keep/1e6:9.1f}M | (insufficient sample)")
                continue
            n0, n1 = c2_folded_fb_ideals(b0, b1)
            s_ref, _, _ = solve_empirical_2core(model, r_ref)
            cliff = find_empirical_cliff(model)
            if cliff is None:
                print(f"{b0}/{b1} | {model['keep']*100:5.2f}% | {r_ref*model['keep']/1e6:9.1f}M | "
                      f"{(n0+n1)/1e6:8.1f}M |       >4000M |     - |      - |      - |      - | {s_ref*100:4.2f}%")
                continue
            r_c, s_c, sr_c, sc_c = cliff
            print(f"{b0}/{b1} | {model['keep']*100:5.2f}% | {r_ref*model['keep']/1e6:9.1f}M | "
                  f"{(n0+n1)/1e6:8.1f}M | {r_c/1e6:11.0f}M | {s_c*100:5.1f}% | {sr_c/1e6:5.1f}M | "
                  f"{sc_c/1e6:5.1f}M | {(sr_c-sc_c)/1e6:+6.1f}M | {s_ref*100:4.2f}%")
        return

    alpha_sq, _ = fit_power_law_decay(MEASURED_SIEVE[16]["decay_pts"], 1)
    alpha_rate, _ = fit_power_law_decay(MEASURED_SIEVE[16]["decay_pts"], 2)
    cfg = MEASURED_SIEVE[16]
    eff_gnz = args.bwc_gnz / args.la_overhead

    s_done, q_done = integrate_sieve_time_s(
        CHECKPOINT_A["raw_rels"], cfg["q_ref"], cfg["rel_per_sq"], cfg["rel_per_s"], alpha_sq, alpha_rate
    )
    print(f"ss-384 Even(4,2) I=16 empirical estimator "
          f"(sq_density={SQ_DENSITY_PER_PRIME:.3f}/prime, alpha_sq={alpha_sq:.3f}, alpha_rate={alpha_rate:.3f}, "
          f"dup={args.dup_frac:.0%}, bwc_u384={eff_gnz:.2f} eff-Gnz/s):")
    print(f"\nVerified Checkpoint A (q=[{CHECKPOINT_A['q_lo']/1e6:.0f}M, {CHECKPOINT_A['q_hi']/1e6:.0f}M), "
          f"{CHECKPOINT_A['shards']} shards): "
          f"raw={CHECKPOINT_A['raw_rels']/1e6:.2f}M, dup={CHECKPOINT_A['dups']/CHECKPOINT_A['raw_rels']*100:.2f}%, "
          f"uniq={CHECKPOINT_A['uniq_rels']/1e6:.2f}M, after_purge={CHECKPOINT_A['after_purge']}")
    print(f"  Model calibration check: raw=253.36M -> q_max={q_done/1e6:.1f}M (actual 285.0M), {s_done/3600:.1f} GPU-h")

    print("\nMeasured empirical joint-tuple sub-LPB cliffs (32,950 real relations across [128M, 285M)):")
    print("B0/B1 | keep%  | FB_ideals | cliff_R_uniq |   s%  | surv_r | surv_c | excess | total_sieve_h | rem_sieve_h | filter_RAM")
    for b0, b1, keep, r_c, s_c, sr_c, sc_c in EMPIRICAL_SUBLPB_CLIFFS:
        n0, n1 = c2_folded_fb_ideals(b0, b1)
        raw_tot = r_c / (1.0 - args.dup_frac)
        s_tot, _ = integrate_sieve_time_s(
            raw_tot, cfg["q_ref"], cfg["rel_per_sq"], cfg["rel_per_s"], alpha_sq, alpha_rate
        )
        ram_gib = (r_c * FILTER_BYTES_PER_UNIQ_REL) / (1024.0 ** 3)
        print(f"{b0}/{b1} | {keep*100:5.2f}% | {(n0+n1)/1e6:8.1f}M | {r_c/1e6:11.0f}M | "
              f"{s_c*100:5.1f}% | {sr_c/1e6:5.1f}M | {sc_c/1e6:5.1f}M | {(sr_c-sc_c)/1e6:+6.1f}M | "
              f"{s_tot/3600:12.0f}h | {(s_tot-s_done)/3600:10.0f}h | ~{ram_gib:4.0f} GiB")

    print(f"\nbwc_u384 LA scaling at {eff_gnz:.2f} eff-Gnz/s, avg post-merge deg={args.merge_deg}:")
    for nm in (10e6, 14e6, 20e6, 30e6, 50e6, 80e6):
        la_h = (3.0 * nm * (nm * args.merge_deg)) / (eff_gnz * 1e9) / 3600.0
        print(f"  N_m={nm/1e6:4.0f}M -> {la_h:8.1f} GPU-h")

    if args.show_poisson:
        print("\n[DEPRECATED] Independent-Poisson estimate_2core (known to fail badly on mfb0=98/mfb1=112):")
        for uniq_r in (200e6, 227.2e6, 400e6, 800e6, 1_000e6):
            s_rel, surv_r, surv_c = estimate_2core(16, uniq_r)
            print(f"  R_uniq={uniq_r/1e6:6.1f}M -> Poisson s={s_rel*100:5.2f}% "
                  f"(surv_r={surv_r/1e6:6.1f}M, surv_c={surv_c/1e6:6.1f}M)")


if __name__ == "__main__":
    main()
