#!/usr/bin/env python3
"""End-to-end production pipeline driver for MNT6-159 SexTNFS (Mp2d14 + H=32 3-tier).

Stages:
  1. sieve   : invoke sieve6d_h32_159 (CUDA H=32 3-tier sieve, --d14 or --base)
  2. cofac   : invoke cofac128_159 (CUDA td128 + PRP + Floyd Pollard-Rho)
  3. merge   : invoke merge_mnt6_159.py (C_6/Phi_6 folding, purge, Z[omega_6] deg-2 merge, .phi6 + .sm)
  4. la      : invoke bwc_phi6_slab_192 (or bwc_phi6_192) over U192 mod R

Provides --plan (exact RTX 5090 budget breakdown) and --selftest (verifies stage wiring offline).
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BWC_DIR = os.path.normpath(os.path.join(HERE, "..", "bwc_gfr"))

# Grounded RTX 5090 (sm_120) budget for Mp2d14, H=32, (34, 33), Bg=2^28, Minkowski LLL + 6D sphere.
PLAN_MP2D14 = {
    "poly": "Mp2d14 (g = Z^2 - K_D14, f = 196 Z^4 - 56 Z^2 + 5)",
    "fb_orb": 192_800_000,
    "q_max_log2": 29.07,
    "sieve_gpu_h": 3814,
    "cofac_gpu_h": 273,
    "la_gpu_h_10pct": 191,
    "la_gpu_h_14pct": 386,
    "total_gpu_h_10pct": 4278,
    "total_gpu_h_14pct": 4473,
}


def build_stage_cmds(args):
    sieve_bin = os.path.join(HERE, "sieve6d_h32_159")
    cofac_bin = os.path.join(HERE, "cofac128_159")
    merge_py = os.path.join(HERE, "merge_mnt6_159.py")
    bwc_bin = os.path.join(BWC_DIR, "bwc_phi6_slab_192")
    poly_flag = "--d14" if args.poly == "mp2d14" else "--base"
    work = args.work_dir
    phi6_out = os.path.join(work, f"mnt6_159_{args.poly}.phi6")
    sm_out = os.path.join(work, f"mnt6_159_{args.poly}.sm")
    cm_out = os.path.join(work, f"mnt6_159_{args.poly}.colmap")
    return [
        ("sieve", [sieve_bin, poly_flag, "--bg", str(args.bg)]),
        ("cofac", [cofac_bin]),
        ("merge", [sys.executable, merge_py, "build", os.path.join(work, "rels.gz"),
                   "--poly", args.poly, "--phi6-out", phi6_out, "--sm-out", sm_out, "--col-map-out", cm_out]),
        ("la", [bwc_bin]),
    ]


def print_plan():
    p = PLAN_MP2D14
    print(f"=== MNT6-159 SOTA Pipeline Plan ({p['poly']}) ===")
    print(f"  Non-free C_6 FB orbits (34,33): {p['fb_orb']:,}  |  q_max: 2^{p['q_max_log2']:.2f}")
    print(f"  Sieve (H=32 3-tier, 11.86 Bpts/s): {p['sieve_gpu_h']:,} GPU-h")
    print(f"  Cofac (cofac128_159):              {p['cofac_gpu_h']:,} GPU-h")
    print(f"  LA (bwc_phi6_slab_192, W=1, m=8):  {p['la_gpu_h_10pct']:,}–{p['la_gpu_h_14pct']:,} GPU-h")
    print(f"  Total (RTX 5090):                  {p['total_gpu_h_10pct']:,}–{p['total_gpu_h_14pct']:,} GPU-h")
    print(f"  Est. cost @ $0.11/hr:              ${p['total_gpu_h_10pct'] * 0.11:.0f}–${p['total_gpu_h_14pct'] * 0.11:.0f}")
    print(f"  Est. cost @ $0.15/hr:              ${p['total_gpu_h_10pct'] * 0.15:.0f}–${p['total_gpu_h_14pct'] * 0.15:.0f}")
    print("  Note: sieve6d_h32_159 and cofac128_159 currently run as isolated benchmarks; wire")
    print("        candidate-buffer IPC before launching a full multi-GPU campaign.")


def selftest():
    r = subprocess.run([sys.executable, os.path.join(HERE, "merge_mnt6_159.py"), "selftest"],
                       capture_output=True, text=True, check=True)
    print(r.stdout.strip())
    r2 = subprocess.run([sys.executable, os.path.join(HERE, "collect_mnt6_159.py"), "selftest"],
                        capture_output=True, text=True, check=True)
    print(r2.stdout.strip())
    print("[PASS] pipeline_mnt6_159 selftest OK!")


def main():
    ap = argparse.ArgumentParser(description="MNT6-159 SexTNFS production pipeline driver")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--poly", choices=("phi8", "mp2d14"), default="mp2d14")
    ap.add_argument("--bg", type=int, default=1 << 28)
    ap.add_argument("--work-dir", default="/tmp/mnt6_159_work")
    args = ap.parse_args()
    if args.plan:
        print_plan()
        return
    if args.selftest:
        selftest()
        return
    cmds = build_stage_cmds(args)
    for name, cmd in cmds:
        print(f"[{name}] {' '.join(cmd)}")
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
