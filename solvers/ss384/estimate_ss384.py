#!/usr/bin/env python3
"""Asymptotic C_2-folded factor-base, raw-relation, RTX 5090 sieve, and U384 LA estimator for ss-384.

Grounded in measured RTX 5090 (sm_120, CUDA 12.8) las_gpu v4 rates on ss384_conj42_even.poly
(Even(4,2) 3x^4 + 3x^2 + 16, sqside=0, autom2-neg) and bwc_u384.cu eff-Gnz/s (note: uniform
deg=24 synthetic benchmark; expect ~1.5x-3x overhead on skewed post-merge matrices).

Zero external dependencies (pure Python 3.9+ stdlib).
"""
import argparse
import math

# Measured RTX 5090 (sm_120, CUDA 12.8) las_gpu v4 points on ss384_conj42_even.poly:
MEASURED_SIEVE = {
    14: {"lpb0": 34, "lpb1": 32, "lim0": 16_000_000, "lim1": 8_000_000,
         "q_ref": 32e6, "rel_per_sq": 2.52, "rel_per_s": 258.7, "gpu_s_per_rel": 0.00387},
    15: {"lpb0": 35, "lpb1": 33, "lim0": 32_000_000, "lim1": 16_000_000,
         "q_ref": 64e6, "rel_per_sq": 14.18, "rel_per_s": 399.1, "gpu_s_per_rel": 0.00251},
    16: {"lpb0": 36, "lpb1": 34, "lim0": 64_000_000, "lim1": 32_000_000,
         "q_ref": 128e6, "rel_per_sq": 66.25, "rel_per_s": 505.6, "gpu_s_per_rel": 0.00198,
         "decay_pts": [(128e6, 66.25, 505.6), (256e6, 57.21, 436.9), (512e6, 48.41, 391.4)]},
}


def approx_li_primes(x):
    """Smooth logarithmic-integral prime count estimate pi(x) ~ x / (ln(x) - 1)."""
    if x < 4:
        return 0.0
    return x / (math.log(x) - 1.0)


def c2_folded_fb_ideals(lpb0, lpb1):
    """Expected C_2-folded ideal column count up to (2^lpb0, 2^lpb1).

    For Even(4,2) (x -> -x):
      - Each side averages ~1 root mod p for generic primes.
      - C_2 folds every non-fixed ideal pair into 1 orbit -> 1/2 factor on BOTH sides.
    """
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
                           alpha_sq, alpha_rate):
    """Integrate sieve time across [q_ref, q_max] using real special-Q density and decay.

    For Even(4,2), the quadratic Y-side (side 0) averages ~1 degree-1 ideal per prime q.
    We advance q in log-space chunks until cumulative yielded relations reaches raw_rels,
    integrating exact work dq / (rel_s(q) * ln q) so harmonic decay at large q-spans is modeled.
    """
    if raw_rels <= 0.0:
        return 0.0, q_ref
    rels_acc = 0.0
    time_s = 0.0
    q = q_ref
    # Log-step ~1.5% per step so integral is accurate across both 1.2x and 50x spans
    step_mul = 1.015
    for _ in range(2000):
        q_next = q * step_mul
        q_mid = math.sqrt(q * q_next)
        # Approximate count of side-0 special-Q ideals in [q, q_next] (~1 root/prime)
        d_sq = max(0.0, approx_li_primes(q_next) - approx_li_primes(q))
        ratio = q_mid / q_ref
        r_sq = rel_per_sq_ref * (ratio ** (-alpha_sq))
        r_s = rel_per_s_ref * (ratio ** (-alpha_rate))
        d_rels = d_sq * r_sq
        if rels_acc + d_rels >= raw_rels:
            frac = (raw_rels - rels_acc) / max(d_rels, 1e-30)
            time_s += (d_rels * frac) / r_s
            q = q + (q_next - q) * frac
            rels_acc = raw_rels
            break
        rels_acc += d_rels
        time_s += d_rels / r_s
        q = q_next
    return time_s, q


def estimate_plan(logI, active_frac_range=(0.002, 0.005, 0.010), merge_deg=80,
                  bwc_u384_gnz=44.45, raw_mult=25.0):
    """Estimate raw rels, active filtered matrix size, sieve GPU-hrs, and U384 LA GPU-hrs.

    Note: In real CADO-NFS DLP campaigns (e.g. ss-320 / cp3-240), only a small fraction of
    the full lpb prime space appears in >=2 relations; after singleton removal, clique
    merging, and duplicate elimination, the final LA matrix dimension `N` is typically
    ~0.2%-1.0% of raw C_2-folded prime space at degree `merge_deg` (~60-120), with raw_mult
    (~25x placeholder; unmeasured on ss-384) capturing duplicates + singleton loss.
    """
    if bwc_u384_gnz <= 0.0:
        raise ValueError("bwc_u384_gnz must be > 0")
    cfg = MEASURED_SIEVE[logI]
    n0, n1 = c2_folded_fb_ideals(cfg["lpb0"], cfg["lpb1"])
    total_folded_space = n0 + n1

    alpha_sq, _ = fit_power_law_decay(MEASURED_SIEVE[16]["decay_pts"], 1)
    alpha_rate, _ = fit_power_law_decay(MEASURED_SIEVE[16]["decay_pts"], 2)

    scenarios = []
    for af in active_frac_range:
        mat_n = total_folded_space * af
        raw_rels = mat_n * raw_mult
        sieve_s, q_max = integrate_sieve_time_s(
            raw_rels, cfg["q_ref"], cfg["rel_per_sq"], cfg["rel_per_s"], alpha_sq, alpha_rate
        )
        avg_rate = raw_rels / sieve_s if sieve_s > 0.0 else cfg["rel_per_s"]
        sieve_gpu_h = sieve_s / 3600.0
        nnz = mat_n * merge_deg
        # Full Wiedemann upper bound = 3*N SpMVs (2N krylov + N mksol)
        la_gpu_h = (3.0 * mat_n * nnz) / (bwc_u384_gnz * 1e9) / 3600.0
        scenarios.append({
            "active_frac": af,
            "mat_n": mat_n,
            "nnz": nnz,
            "raw_rels": raw_rels,
            "q_max": q_max,
            "q_span": q_max / cfg["q_ref"],
            "avg_rel_s": avg_rate,
            "sieve_gpu_h": sieve_gpu_h,
            "la_gpu_h": la_gpu_h,
            "total_gpu_h": sieve_gpu_h + la_gpu_h,
        })
    return {
        "I": logI,
        "lpb": (cfg["lpb0"], cfg["lpb1"]),
        "folded_space": total_folded_space,
        "decay_alpha_sq": alpha_sq,
        "decay_alpha_rate": alpha_rate,
        "eff_gnz": bwc_u384_gnz,
        "raw_mult": raw_mult,
        "scenarios": scenarios,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bwc-gnz", type=float, default=44.45,
                    help="Measured bwc_u384 eff-Gnz/s on RTX 5090 (default 44.45 batch4, n=262k, deg=24)")
    ap.add_argument("--merge-deg", type=int, default=80,
                    help="Post-merge average matrix row weight (default 80)")
    ap.add_argument("--raw-mult", type=float, default=25.0,
                    help="raw_rels / mat_n multiplier capturing duplicates+singletons (default 25)")
    args = ap.parse_args()
    if args.bwc_gnz <= 0.0:
        ap.error("--bwc-gnz must be > 0")
    if args.merge_deg <= 0:
        ap.error("--merge-deg must be > 0")
    if args.raw_mult <= 0.0:
        ap.error("--raw-mult must be > 0")

    alpha_sq, _ = fit_power_law_decay(MEASURED_SIEVE[16]["decay_pts"], 1)
    alpha_rate, _ = fit_power_law_decay(MEASURED_SIEVE[16]["decay_pts"], 2)
    print(f"ss-384 Even(4,2) RTX 5090 estimator (measured decay: alpha_sq={alpha_sq:.3f}, "
          f"alpha_rate={alpha_rate:.3f}; bwc_u384={args.bwc_gnz:.2f} eff-Gnz/s [uniform deg=24], "
          f"merge_deg={args.merge_deg}, raw_mult={args.raw_mult:.1f}):\n")
    for logI in (14, 15, 16):
        res = estimate_plan(logI, active_frac_range=(0.002, 0.005, 0.010),
                            merge_deg=args.merge_deg, bwc_u384_gnz=args.bwc_gnz,
                            raw_mult=args.raw_mult)
        print(f"I={logI} lpb={res['lpb'][0]}/{res['lpb'][1]} (C2-folded prime space ~{res['folded_space']/1e6:.0f}M):")
        for sc in res["scenarios"]:
            print(f"  af={sc['active_frac']*100:4.2f}% -> N={sc['mat_n']/1e6:5.2f}M nnz={sc['nnz']/1e6:6.1f}M "
                  f"raw={sc['raw_rels']/1e6:6.1f}M (q_max={sc['q_max']/1e6:6.0f}M, {sc['q_span']:4.1f}x) | "
                  f"sieve={sc['sieve_gpu_h']:5.1f}h  LA={sc['la_gpu_h']:6.1f}h  total={sc['total_gpu_h']:6.1f} GPU-h")
        print()


if __name__ == "__main__":
    main()
