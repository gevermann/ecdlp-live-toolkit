#!/usr/bin/env python3
"""End-to-end production pipeline driver for MNT6-159 SexTNFS (Mp2d14 + H=32 3-tier).

Stages:
  1. sieve   : invoke sieve6d_h32_159 (CUDA H=32 3-tier real-lg emitter + Minkowski special-Q)
  2. cofac   : invoke cofac_ipc_159 (MNT6C159 binary IPC consumer -> GMP smooth factorizer)
  3. merge   : invoke merge_mnt6_159.py (C_6/Phi_6 folding, purge, Z[omega_6] deg-2 merge, .phi6 + .sm)
  4. la      : invoke bwc_phi6_slab_192 solve --phi6 <m.phi6> --sm <m.sm> --out <x.txt> --bm hgcd
"""
import argparse
import json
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
    cofac_bin = os.path.join(HERE, "cofac_ipc_159")
    merge_py = os.path.join(HERE, "merge_mnt6_159.py")
    bwc_bin = os.path.join(BWC_DIR, "bwc_phi6_slab_192")
    poly_flag = "--d14" if args.poly == "mp2d14" else "--base"
    work = args.work_dir
    cands_out = os.path.join(work, f"mnt6_159_{args.poly}.m6c")
    rels_out = os.path.join(work, f"mnt6_159_{args.poly}.rels")
    phi6_out = os.path.join(work, f"mnt6_159_{args.poly}.phi6")
    sm_out = os.path.join(work, f"mnt6_159_{args.poly}.sm")
    cm_out = os.path.join(work, f"mnt6_159_{args.poly}.colmap")
    sieve_cmd = [sieve_bin, poly_flag, "--bg", str(args.bg), "--dump-cands", cands_out]
    if args.q_ell:
        sieve_cmd.extend(["--q-ell", str(args.q_ell)])
    sieve_cmd.extend(["--x5-lo", str(args.x5_lo), "--emit-lg", str(args.emit_lg),
                      "--emit-tg", str(args.emit_tg), "--max-cands", str(args.max_cands)])
    x_out = os.path.join(work, f"mnt6_159_{args.poly}.x")
    return [
        ("sieve", sieve_cmd),
        ("cofac", [cofac_bin, "run", "--in", cands_out, "--out", rels_out, "--lpb-g", "34", "--lpb-f", "33"]),
        ("merge", [sys.executable, merge_py, "build", rels_out,
                   "--poly", args.poly, "--phi6-out", phi6_out, "--sm-out", sm_out, "--col-map-out", cm_out]),
        ("la", [bwc_bin, "solve", "--phi6", phi6_out, "--sm", sm_out, "--out", x_out, "--bm", "hgcd"]),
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
    print("  Note: stages 1-4 (sieve6d_h32_159 real-lg --dump-cands -> cofac_ipc_159 -> merge_mnt6_159")
    print("        -> bwc_phi6_slab_192 solve --bm hgcd) are all wired; full-campaign multi-SQ looping")
    print("        and slabbed W=1 multi-GPU LA scaling remain before a multi-thousand GPU-h run.")


def selftest():
    import struct, tempfile
    r = subprocess.run([sys.executable, os.path.join(HERE, "merge_mnt6_159.py"), "selftest"],
                       capture_output=True, text=True, check=True)
    print(r.stdout.strip())
    r2 = subprocess.run([sys.executable, os.path.join(HERE, "collect_mnt6_159.py"), "selftest"],
                        capture_output=True, text=True, check=True)
    print(r2.stdout.strip())
    cofac_bin = os.path.join(HERE, "cofac_ipc_159")
    if os.path.exists(cofac_bin):
        r3 = subprocess.run([cofac_bin, "selftest"], capture_output=True, text=True, check=True)
        print(r3.stdout.strip())
        # Full closed-loop IPC test: MNT6C159 -> cofac_ipc_159 -> merge_mnt6_159 -> .phi6 + .sm
        with tempfile.TemporaryDirectory() as td:
            m6c = os.path.join(td, "t.m6c")
            rels = os.path.join(td, "t.rels")
            phi6 = os.path.join(td, "t.phi6")
            sm = os.path.join(td, "t.sm")
            # Write exact 336B CandHeader (poly=mp2d14, q_ell=12433, identity V) + real (34,33)-smooth candidate
            V = [1 if i == j else 0 for i in range(6) for j in range(6)]
            hdr = struct.pack("<IIIIQQQQ36q", 0x3143364D, 1, 1, 0, 12433, 0, 0, 1, *V)
            rec = struct.pack("<6q", 84, 0, 0, 1, 0, 0)
            with open(m6c, "wb") as fp:
                fp.write(hdr + rec)
            r4 = subprocess.run([cofac_bin, "run", "--in", m6c, "--out", rels,
                                 "--lpb-g", "34", "--lpb-f", "33", "--td-lim", "20000"], capture_output=True, text=True, check=True)
            print(r4.stdout.strip())
            with open(rels) as fp:
                lines = [ln.strip() for ln in fp if ln.strip()]
            assert len(lines) == 1 and lines[0].startswith("84,0,0,1,0,0:"), f"unexpected rel: {lines}"
            # Verify merge_mnt6_159 strict=True matches every prime ideal of the 228b (34,33)-smooth
            # Q-rational relation (84,0,0,1,0,0) and proves its omega_6^1-eigenspace projection is 0!
            sys.path.insert(0, HERE)
            import merge_mnt6_159 as mm
            parsed = mm.parse_rel6d_line(lines[0], base=16)
            assert parsed is not None
            folded = mm.fold_relation_phi6(parsed[0], parsed[1], parsed[2], poly="mp2d14", strict=True)
            assert folded == {}, f"expected Q-rational relation to vanish under omega_6^1, got {folded}"
            print(f"[PASS] closed-loop IPC (MNT6C159 -> cofac_ipc_159 -> merge_mnt6_159 [strict=True]): "
                  f"rel={lines[0]} (omega_6^1 proj == 0 OK!)")
    print("[PASS] pipeline_mnt6_159 selftest OK!")


def plan_sq_shards(q_lo, q_hi, shard_span, num_workers, work_dir, max_shards=100_000):
    """Partition [q_lo, q_hi) into disjoint special-Q shards with atomic .done sentinels."""
    if q_lo <= 0 or q_hi <= q_lo or shard_span <= 0 or num_workers <= 0:
        raise ValueError("invalid shard range parameters")
    n_shards = (q_hi - q_lo + shard_span - 1) // shard_span
    if n_shards > max_shards:
        raise ValueError(f"shard count {n_shards} exceeds max_shards={max_shards}; increase --shard-span")
    shards = []
    sid = 0
    cur = q_lo
    while cur < q_hi:
        hi = min(q_hi, cur + shard_span)
        worker = sid % num_workers
        shards.append({
            "shard_id": sid,
            "worker": worker,
            "q_lo": cur,
            "q_hi": hi,
            "cands": os.path.join(work_dir, f"mnt6_s{sid:04d}.m6c"),
            "rels": os.path.join(work_dir, f"mnt6_s{sid:04d}.rels"),
            "done": os.path.join(work_dir, f"mnt6_s{sid:04d}.done"),
        })
        sid += 1
        cur = hi
    return shards


def main():
    ap = argparse.ArgumentParser(description="MNT6-159 SexTNFS production pipeline driver")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--plan-shards", action="store_true")
    ap.add_argument("--q-lo", type=int, default=1_000_000)
    ap.add_argument("--q-hi", type=int, default=1_400_000)
    ap.add_argument("--shard-span", type=int, default=50_000)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--poly", choices=("phi8", "mp2d14"), default="mp2d14")
    ap.add_argument("--bg", type=int, default=1 << 28)
    ap.add_argument("--q-ell", type=int, default=0)
    ap.add_argument("--x5-lo", type=int, default=0)
    ap.add_argument("--emit-lg", type=int, default=18)
    ap.add_argument("--emit-tg", type=int, default=36)
    ap.add_argument("--max-cands", type=int, default=4096)
    ap.add_argument("--work-dir", default="/tmp/mnt6_159_work")
    args = ap.parse_args()
    if (args.q_ell < 0 or args.q_ell >= (1 << 32) or args.x5_lo < 0 or args.x5_lo >= 32 or
            args.max_cands <= 0 or args.max_cands > 16777216 or
            args.bg < 100 or args.bg >= (1 << 30) or
            args.emit_lg <= 0 or args.emit_lg > 64 or
            args.emit_tg <= 0 or args.emit_tg > 255):
        print("ERROR: invalid numeric CLI parameters", file=sys.stderr)
        sys.exit(2)
    if args.json and not args.plan_shards:
        print("ERROR: --json is only supported with --plan-shards", file=sys.stderr)
        sys.exit(2)
    if args.plan_shards:
        try:
            shards = plan_sq_shards(args.q_lo, args.q_hi, args.shard_span, args.num_workers, args.work_dir)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            sys.exit(2)
        if args.json:
            print(json.dumps(shards, indent=2))
            return
        print(f"=== MNT6-159 Special-Q Shard Plan ({len(shards)} shards, {args.num_workers} workers) ===")
        for s in shards[:8]:
            print(f"  s{s['shard_id']:04d} (w{s['worker']}): [{s['q_lo']:,}, {s['q_hi']:,}) -> {s['done']}")
        if len(shards) > 8:
            print(f"  ... ({len(shards) - 8} more)")
        return
    if args.plan:
        print_plan()
        return
    if args.selftest:
        selftest()
        return
    cmds = build_stage_cmds(args)
    if not args.dry_run:
        os.makedirs(args.work_dir, exist_ok=True)
    for name, cmd in cmds:
        print(f"[{name}] {' '.join(cmd)}")
        if args.dry_run:
            continue
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
