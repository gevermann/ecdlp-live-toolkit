#!/usr/bin/env python3
"""Asymptotic C_2-folded factor-base, 2-core relation, RTX 5090 sieve, and U384 LA estimator for ss-384.

Grounded in measured RTX 5090 (sm_120, CUDA 12.8) las_gpu v4 rates and 97,073 collected
relations (23,975 at I=14 + 73,098 at I=16 in [128M, 128.04M)) on ss384_conj42_even.poly
(Even(4,2) 3x^4 + 3x^2 + 16, sqside=0, autom2-neg), plus measured bwc_u384.cu eff-Gnz/s
(uniform deg=24 synthetic benchmark; expect ~1.5x-3x overhead on skewed post-merge matrices).

Key empirical update (autom2-neg special-Q folding):
  q=[32M, 32.35M) yielded 10,159 side-0 special-Qs vs ~20,247 primes -> 0.502 sqs/prime
  (NOT 1.0), flipping the optimal target from I=14 (q_max > 2^32) to I=16 (q_max ~252-321M).

Zero external dependencies (pure Python 3.9+ stdlib).
"""
import argparse
import math

# Measured autom2-neg (x -> -x) side-0 special-Q density per prime:
# 10,159 sqs in [32,000,000, 32,350,000) vs pi(32.35M) - pi(32M) ~= 20,247 primes.
SQ_DENSITY_PER_PRIME = 0.502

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

# Measured C_2-folded top-octave hit counts per unique relation (exact autom2-neg orbits):
MEASURED_OCTAVE_HITS = {
    14: {
        "min_b0": 27, "min_b1": 25,
        "s0": {27: 6208 / 23940, 28: 6506 / 23940, 29: 6826 / 23940, 30: 6749 / 23940,
               31: 6819 / 23940, 32: 6812 / 23940, 33: 6463 / 23940, 34: 6560 / 23940},
        "s1": {25: 4490 / 23940, 26: 4470 / 23940, 27: 4600 / 23940, 28: 4625 / 23940,
               29: 4820 / 23940, 30: 4776 / 23940, 31: 4996 / 23940, 32: 5010 / 23940},
    },
    # I=16 octave hits measured from initial 36,963-rel [128M, 128.02M) sample (within ~1% of 73k sample).
    16: {
        "min_b0": 29, "min_b1": 27,
        "s0": {29: 10235 / 36963, 30: 10219 / 36963, 31: 10101 / 36963, 32: 9819 / 36963,
               33: 9459 / 36963, 34: 9046 / 36963, 35: 8350 / 36963, 36: 7989 / 36963},
        "s1": {27: 7061 / 36963, 28: 6992 / 36963, 29: 7122 / 36963, 30: 7206 / 36963,
               31: 7454 / 36963, 32: 7419 / 36963, 33: 7538 / 36963, 34: 7538 / 36963},
    },
}


def approx_li_primes(x):
    """Smooth logarithmic-integral prime count estimate pi(x) ~ x / (ln(x) - 1)."""
    if x < 4:
        return 0.0
    return x / (math.log(x) - 1.0)


def c2_folded_fb_ideals(lpb0, lpb1):
    """Expected C_2-folded ideal column count up to (2^lpb0, 2^lpb1)."""
    n0 = approx_li_primes(2.0 ** lpb0) / 2.0
    n1 = approx_li_primes(2.0 ** lpb1) / 2.0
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
    """Molloy-Reed iterative 2-core estimate grounded in measured top-octave hit rates.

    Includes both measured top-8-octave bins and approximate intermediate/small-prime pools
    (not yet validated by purging a real 200M-rel dataset; omits late-q special-Q singletons,
    which are negligible at I=16 but further penalize I=14 at q_max > 1B).
    """
    if unique_rels <= 0.0:
        return 0.0, 0.0, 0.0
    octs = MEASURED_OCTAVE_HITS[logI]
    bins = []
    for b, h in octs["s0"].items():
        bins.append((max(1.0, (approx_li_primes(2.0 ** b) - approx_li_primes(2.0 ** (b - 1))) / 2.0), h))
    for b, h in octs["s1"].items():
        bins.append((max(1.0, (approx_li_primes(2.0 ** b) - approx_li_primes(2.0 ** (b - 1))) / 2.0), h))
    # Intermediate octaves (17..min_b-1) using approximate flat tail densities matching the sample
    for b in range(17, octs["min_b0"]):
        bins.append((max(1.0, (approx_li_primes(2.0 ** b) - approx_li_primes(2.0 ** (b - 1))) / 2.0), 0.27))
    for b in range(17, octs["min_b1"]):
        bins.append((max(1.0, (approx_li_primes(2.0 ** b) - approx_li_primes(2.0 ** (b - 1))) / 2.0), 0.19))
    small_fixed = approx_li_primes(2.0 ** 16)  # ~6.5k C_2-folded ideals across both sides (2 * li(2^16)/2)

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bwc-gnz", type=float, default=44.45,
                    help="Measured bwc_u384 eff-Gnz/s on RTX 5090 (default 44.45 batch4, n=262k, deg=24)")
    ap.add_argument("--la-overhead", type=float, default=1.0,
                    help="Multiplier on LA time for real skewed matrix vs uniform deg=24 (default 1.0)")
    ap.add_argument("--dup-frac", type=float, default=0.0,
                    help="Assumed full-span duplicate fraction in [0, 1) (default 0.0; try 0.20)")
    ap.add_argument("--merge-shrink", type=float, default=0.35,
                    help="Post-clique-merge dimension ratio N_merge / surv_cols (default 0.35)")
    ap.add_argument("--merge-deg", type=int, default=80,
                    help="Post-merge average matrix row weight (default 80)")
    args = ap.parse_args()
    if not math.isfinite(args.bwc_gnz) or args.bwc_gnz <= 0.0:
        ap.error("--bwc-gnz must be finite and > 0")
    if not math.isfinite(args.la_overhead) or args.la_overhead <= 0.0:
        ap.error("--la-overhead must be finite and > 0")
    if not (0.0 <= args.dup_frac < 1.0):
        ap.error("--dup-frac must be in [0, 1)")
    if not math.isfinite(args.merge_shrink) or args.merge_shrink <= 0.0:
        ap.error("--merge-shrink must be finite and > 0")
    if args.merge_deg <= 0:
        ap.error("--merge-deg must be > 0")

    alpha_sq, _ = fit_power_law_decay(MEASURED_SIEVE[16]["decay_pts"], 1)
    alpha_rate, _ = fit_power_law_decay(MEASURED_SIEVE[16]["decay_pts"], 2)
    eff_gnz = args.bwc_gnz / args.la_overhead
    print(f"ss-384 Even(4,2) RTX 5090 2-core estimator (sq_density={SQ_DENSITY_PER_PRIME:.3f}/prime, "
          f"alpha_sq={alpha_sq:.3f}, alpha_rate={alpha_rate:.3f}, dup_frac={args.dup_frac:.0%}, "
          f"bwc_u384={eff_gnz:.2f} eff-Gnz/s, merge_shrink={args.merge_shrink:.2f}, merge_deg={args.merge_deg}):\n")

    plan_grid = {
        14: [50e6, 75e6, 100e6, 150e6],
        16: [200e6, 300e6, 400e6],
    }
    for logI in (14, 16):
        cfg = MEASURED_SIEVE[logI]
        n0, n1 = c2_folded_fb_ideals(cfg["lpb0"], cfg["lpb1"])
        print(f"I={logI} lpb={cfg['lpb0']}/{cfg['lpb1']} (C2-folded prime space ~{(n0+n1)/1e6:.0f}M, "
              f"measured {cfg['rel_per_sq']:.2f} rel/sq, {cfg['rel_per_s']:.1f} rel/s):")
        for uniq_r in plan_grid[logI]:
            raw_r = uniq_r / (1.0 - args.dup_frac)
            s_rel, surv_r, surv_c = estimate_2core(logI, uniq_r)
            sieve_s, q_max = integrate_sieve_time_s(
                raw_r, cfg["q_ref"], cfg["rel_per_sq"], cfg["rel_per_s"], alpha_sq, alpha_rate
            )
            sieve_h = sieve_s / 3600.0
            mat_n = surv_c * args.merge_shrink
            la_h = (3.0 * mat_n * (mat_n * args.merge_deg)) / (eff_gnz * 1e9) / 3600.0
            note = " [>2^32!]" if q_max > 2**32 else ""
            print(f"  R_uniq={uniq_r/1e6:4.0f}M (raw={raw_r/1e6:5.1f}M) -> 2core={surv_c/1e6:4.1f}M "
                  f"(s={s_rel*100:4.1f}%, ex={(surv_r-surv_c)/1e6:+5.1f}M, N_m={mat_n/1e6:4.2f}M) "
                  f"q_max={q_max/1e6:5.0f}M ({q_max/cfg['q_ref']:5.1f}x){note} | "
                  f"sieve={sieve_h:5.1f}h  LA={la_h:5.1f}h  total={sieve_h+la_h:5.1f} GPU-h")
        print()


if __name__ == "__main__":
    main()
