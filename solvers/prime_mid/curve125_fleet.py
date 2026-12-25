#!/usr/bin/env python3
"""Clean-room MIT multi-GPU DP-drain & checkpointed fleet runner for curve125_ws.

Launches disjoint SplitMix64 seed shards concurrently across 1..N RTX 5090 GPUs,
verifies every drained .dpbin shard with `curve125_replay verify`, and writes
PID-scoped atomic .done sentinels so interrupted campaigns resume with zero overlap.

Zero external dependencies (pure Python 3.9+ stdlib).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import queue
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CURVE125_N_ORD = 0x07fffffffffffffff86372349fbba0eb  # 123-bit prime subgroup order (matches curve125_replay.cpp N_ORD)
C125_MAGIC = 0x35323143
C125_VERSION = 3
C125_TAB_SZ = 256
C125_HDR_BYTES = 24
C125_REC_BYTES = 56


def plan_shards(num_shards, walks_per_shard, seed_base):
    return [(sid, seed_base + sid * walks_per_shard) for sid in range(num_shards)]


def rho_collision_prob(total_dps, dp_bits, n_ord=CURVE125_N_ORD):
    """Exact DP-based negation-map Pollard rho collision probability.

    Each DP represents ~2^dp_bits walk steps (S = D * 2^dp_bits) on the 2-fold negation-map
    space M = n_ord / 2, giving exponent lam = S^2 / (2M) = D*(D-1)/2 * 2^(2*dp_bits + 1) / n_ord.
    """
    if total_dps <= 1:
        return 0.0
    lam = (total_dps * (total_dps - 1) * 0.5) * ((2.0 ** (2 * dp_bits + 1)) / float(n_ord))
    if lam > 700.0:
        return 1.0
    return -math.expm1(-lam)


def read_dp_header_count(dp_path):
    """Validate the 24-byte C125 v3 .dpbin header and exact file size; return (dp_bits, count) or None."""
    try:
        st_size = dp_path.stat().st_size
        if st_size < C125_HDR_BYTES:
            return None
        with open(dp_path, "rb") as fp:
            raw = fp.read(C125_HDR_BYTES)
    except OSError:
        return None
    if len(raw) < C125_HDR_BYTES:
        return None
    magic, version, dp_bits, tab_sz, count = struct.unpack("<IIIIQ", raw)
    if (magic != C125_MAGIC or version != C125_VERSION or tab_sz != C125_TAB_SZ or
            not (1 <= dp_bits <= 125) or st_size != C125_HDR_BYTES + C125_REC_BYTES * count):
        return None
    return dp_bits, count


def build_solve_cmd(rep_bin, out_dir, qx=None, qy=None):
    cmd = [str(rep_bin), "solve-many", "--in-dir", str(out_dir)]
    if qx and qy:
        cmd.extend(["--qx", qx, "--qy", qy])
    return cmd


def build_worker_cmd(ws_bin, out_file, dp_bits, steps, blocks, batches, seed_base, device, dp_cap,
                     qx=None, qy=None, no_escape=False):
    cmd = [
        str(ws_bin), "run",
        "--out", str(out_file),
        "--dp-bits", str(dp_bits),
        "--steps", str(steps),
        "--blocks", str(blocks),
        "--batches", str(batches),
        "--seed-base", str(seed_base),
        "--device", str(device),
        "--dp-cap", str(dp_cap),
    ]
    if qx and qy:
        cmd.extend(["--qx", qx, "--qy", qy])
    if no_escape:
        cmd.append("--no-escape")
    return cmd


def main():
    ap = argparse.ArgumentParser(description="curve125 multi-GPU DP-drain fleet runner")
    ap.add_argument("cmd", nargs="?", default="plan", choices=("plan", "run", "status", "solve", "selftest"))
    ap.add_argument("--out-dir", default="/tmp/curve125_dps")
    ap.add_argument("--devs", default="0")
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--dp-bits", type=int, default=16)
    ap.add_argument("--steps", type=int, default=2048)
    ap.add_argument("--blocks", type=int, default=170)
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--dp-cap", type=int, default=65536)
    ap.add_argument("--seed-base", type=int, default=1_000_000)
    ap.add_argument("--qx", default=None)
    ap.add_argument("--qy", default=None)
    ap.add_argument("--no-escape", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ws_bin = HERE / "curve125_ws"
    rep_bin = HERE / "curve125_replay"
    try:
        devs = [int(x.strip()) for x in args.devs.split(",") if x.strip() != ""]
    except ValueError:
        print("ERROR: --devs must be comma-separated non-negative integers", file=sys.stderr)
        sys.exit(2)
    if (not devs or any(d < 0 for d in devs) or args.num_shards <= 0 or args.blocks <= 0 or
            args.steps <= 0 or (args.steps & 1) or args.batches <= 0 or args.dp_cap <= 0 or
            not (1 <= args.dp_bits <= 30) or args.seed_base < 0 or
            bool(args.qx) != bool(args.qy)):
        print("ERROR: invalid CLI parameters", file=sys.stderr)
        sys.exit(2)

    walks_per_shard = args.blocks * 15 * 32 * 2 * 6
    shards = plan_shards(args.num_shards, walks_per_shard, args.seed_base)

    if args.cmd == "selftest":
        assert len(shards) == args.num_shards
        if len(shards) >= 2:
            assert shards[1][1] - shards[0][1] == walks_per_shard
        cmd = build_worker_cmd(ws_bin, Path(args.out_dir) / "s0.dpbin",
                               args.dp_bits, args.steps, args.blocks, args.batches,
                               shards[0][1], devs[0], args.dp_cap, args.qx, args.qy, args.no_escape)
        assert cmd[1] == "run" and "--seed-base" in cmd
        scmd = build_solve_cmd(rep_bin, Path(args.out_dir), args.qx, args.qy)
        assert scmd[1] == "solve-many" and "--in-dir" in scmd
        p_zero = rho_collision_prob(0, 20)
        e_dps_20 = math.sqrt(math.pi * float(CURVE125_N_ORD) / 4.0) / (2.0 ** 20)
        p_exp_20 = rho_collision_prob(e_dps_20, 20)
        p_half = rho_collision_prob(int(math.sqrt(math.log(2.0) * CURVE125_N_ORD) / (2.0 ** 20)), 20)
        assert p_zero == 0.0 and 0.49 < p_half < 0.51, (p_zero, p_half)
        assert 0.54 < p_exp_20 < 0.55, p_exp_20  # 1 - exp(-pi/4) = 0.5441
        print(f"[PASS] curve125_fleet selftest: {args.num_shards} disjoint shards ({walks_per_shard:,} walks/shard), "
              f"rho_col_half={p_half:.4f}, rho_col_exp={p_exp_20:.4f}, solve-many cmd OK")
        return

    if args.cmd == "status":
        out_dir = Path(args.out_dir)
        dp_files = sorted(p for p in out_dir.glob("*.dpbin") if p.is_file()) if out_dir.is_dir() else []
        done_files = sorted(p for p in out_dir.glob("*.done") if p.is_file()) if out_dir.is_dir() else []
        tot_dps = 0
        bad_files = []
        dp_bits_set = set()
        for f in dp_files:
            info = read_dp_header_count(f)
            if info is None:
                bad_files.append(f.name)
                continue
            dp_bits_set.add(info[0])
            tot_dps += info[1]
        if bad_files:
            print(f"WARN: skipped {len(bad_files)} invalid/corrupt .dpbin shard(s): {', '.join(bad_files[:5])}",
                  file=sys.stderr)
        if len(dp_bits_set) > 1:
            print(f"ERROR: inconsistent dp_bits across shards: {sorted(dp_bits_set)}", file=sys.stderr)
            sys.exit(2)
        db = next(iter(dp_bits_set)) if dp_bits_set else args.dp_bits
        p_col = rho_collision_prob(tot_dps, db)
        e_dps = math.sqrt(math.pi * float(CURVE125_N_ORD) / 4.0) / (2.0 ** db)
        print(f"=== curve125_fleet status: {out_dir} ===")
        print(f"  Shards: {len(dp_files) - len(bad_files)} valid / {len(dp_files)} .dpbin ({len(bad_files)} bad), {len(done_files)} .done")
        print(f"  DPs:    {tot_dps:,} / ~{e_dps:,.0f} expected (dp_bits={db})")
        print(f"  P(collision): {p_col * 100.0:.6f}%")
        if bad_files:
            sys.exit(1)
        return

    if args.cmd == "solve":
        out_dir = Path(args.out_dir)
        scmd = build_solve_cmd(rep_bin, out_dir, args.qx, args.qy)
        print(f"[solve] {' '.join(scmd)}")
        if not args.dry_run:
            if not out_dir.is_dir():
                print(f"ERROR: --out-dir does not exist or is not a directory: {out_dir}", file=sys.stderr)
                sys.exit(2)
            rc = subprocess.run(scmd).returncode
            sys.exit(rc)
        return

    if args.cmd == "plan":
        print(f"=== curve125_fleet plan: {args.num_shards} shards across devs={devs} ===")
        print(f"  walks/shard={walks_per_shard:,} | steps/batch={args.steps} x {args.batches} | dp_bits={args.dp_bits}")
        for sid, sb in shards[:8]:
            print(f"  shard {sid:04d} (dev {devs[sid % len(devs)]}): seed_base={sb}")
        if len(shards) > 8:
            print(f"  ... ({len(shards) - 8} more)")
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        for sid, sb in shards:
            dev = devs[sid % len(devs)]
            dp_path = out_dir / f"c125_s{sid:04d}_{sb}.dpbin"
            cmd = build_worker_cmd(ws_bin, dp_path, args.dp_bits, args.steps, args.blocks,
                                   args.batches, sb, dev, args.dp_cap, args.qx, args.qy, args.no_escape)
            vcmd = [str(rep_bin), "verify", str(dp_path), "--spot", "32"]
            if not args.no_escape:
                vcmd.extend(["--esc", str(dp_path) + ".esc"])
            if args.qx and args.qy:
                vcmd.extend(["--qx", args.qx, "--qy", args.qy])
            print(f"[shard {sid:04d}] {' '.join(cmd)}")
            print(f"[verify {sid:04d}] {' '.join(vcmd)}")
        return

    work_q: queue.Queue = queue.Queue()
    for item in shards:
        work_q.put(item)

    def worker(dev):
        while True:
            try:
                sid, sb = work_q.get_nowait()
            except queue.Empty:
                return
            dp_path = out_dir / f"c125_s{sid:04d}_{sb}.dpbin"
            done_path = out_dir / f"c125_s{sid:04d}_{sb}.done"
            if done_path.exists() and dp_path.exists():
                print(f"[skip] shard {sid:04d} (dev {dev}) already done: {dp_path}")
                continue
            cmd = build_worker_cmd(ws_bin, dp_path, args.dp_bits, args.steps, args.blocks,
                                   args.batches, sb, dev, args.dp_cap, args.qx, args.qy, args.no_escape)
            vcmd = [str(rep_bin), "verify", str(dp_path), "--spot", "32"]
            if not args.no_escape:
                vcmd.extend(["--esc", str(dp_path) + ".esc"])
            if args.qx and args.qy:
                vcmd.extend(["--qx", args.qx, "--qy", args.qy])
            print(f"[shard {sid:04d} dev {dev}] {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, check=True)
            subprocess.run(vcmd, check=True)
            tmp_done = done_path.with_name(f"{done_path.name}.{os.getpid()}.tmp")
            tmp_done.write_text(f"{dp_path.name} seed_base={sb} dp_bits={args.dp_bits}\n")
            os.replace(tmp_done, done_path)

    with ThreadPoolExecutor(max_workers=len(devs)) as ex:
        futs = [ex.submit(worker, d) for d in devs]
        for f in futs:
            f.result()
    print(f"[PASS] curve125_fleet finished {args.num_shards} shards across {len(devs)} GPU(s) -> {out_dir}")


if __name__ == "__main__":
    main()
