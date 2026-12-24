#!/usr/bin/env python3
"""Clean-room MIT multi-GPU DP-drain & checkpointed fleet runner for curve125_ws.

Launches disjoint SplitMix64 seed shards across 1..N RTX 5090 GPUs, verifies every
drained .dpbin shard with `curve125_replay verify`, and writes atomic .done sentinels
so interrupted campaigns resume with zero duplicate work.

Zero external dependencies (pure Python 3.9+ stdlib).
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def plan_shards(num_shards, walks_per_shard, seed_base):
    out = []
    for sid in range(num_shards):
        out.append((sid, seed_base + sid * walks_per_shard))
    return out


def build_worker_cmd(ws_bin, out_file, dp_bits, steps, blocks, batches, seed_base, device, dp_cap):
    return [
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


def main():
    ap = argparse.ArgumentParser(description="curve125 multi-GPU DP-drain fleet runner")
    ap.add_argument("cmd", nargs="?", default="plan", choices=("plan", "run", "selftest"))
    ap.add_argument("--out-dir", default="/tmp/curve125_dps")
    ap.add_argument("--devs", default="0")
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--dp-bits", type=int, default=16)
    ap.add_argument("--steps", type=int, default=2048)
    ap.add_argument("--blocks", type=int, default=170)
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--dp-cap", type=int, default=65536)
    ap.add_argument("--seed-base", type=int, default=1_000_000)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ws_bin = HERE / "curve125_ws"
    rep_bin = HERE / "curve125_replay"
    devs = [int(x.strip()) for x in args.devs.split(",") if x.strip() != ""]
    if not devs or args.num_shards <= 0 or args.blocks <= 0 or args.steps <= 0 or (args.steps & 1):
        print("ERROR: invalid devs/num-shards/blocks/even steps", file=sys.stderr)
        sys.exit(2)
    walks_per_shard = args.blocks * 15 * 32 * 2 * 6
    shards = plan_shards(args.num_shards, walks_per_shard, args.seed_base)

    if args.cmd == "selftest":
        assert len(shards) == args.num_shards
        assert shards[1][1] - shards[0][1] == walks_per_shard
        cmd = build_worker_cmd(ws_bin, Path(args.out_dir) / "s0.dpbin",
                               args.dp_bits, args.steps, args.blocks, args.batches,
                               shards[0][1], devs[0], args.dp_cap)
        assert cmd[1] == "run" and "--seed-base" in cmd
        print(f"[PASS] curve125_fleet selftest: {args.num_shards} disjoint shards ({walks_per_shard:,} walks/shard)")
        return

    if args.cmd == "plan":
        print(f"=== curve125_fleet plan: {args.num_shards} shards across devs={devs} ===")
        print(f"  walks/shard={walks_per_shard:,} | steps/batch={args.steps} x {args.batches} | dp_bits={args.dp_bits}")
        for sid, sb in shards[:8]:
            dev = devs[sid % len(devs)]
            print(f"  shard {sid:04d} (dev {dev}): seed_base={sb}")
        if len(shards) > 8:
            print(f"  ... ({len(shards) - 8} more)")
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for sid, sb in shards:
        dev = devs[sid % len(devs)]
        dp_path = out_dir / f"c125_s{sid:04d}_{sb}.dpbin"
        done_path = out_dir / f"c125_s{sid:04d}_{sb}.done"
        if done_path.exists() and dp_path.exists():
            print(f"[skip] shard {sid:04d} already done: {dp_path}")
            continue
        cmd = build_worker_cmd(ws_bin, dp_path, args.dp_bits, args.steps, args.blocks,
                               args.batches, sb, dev, args.dp_cap)
        vcmd = [str(rep_bin), "verify", str(dp_path)]
        print(f"[shard {sid:04d}] {' '.join(cmd)}")
        if args.dry_run:
            print(f"[verify {sid:04d}] {' '.join(vcmd)}")
            continue
        subprocess.run(cmd, check=True)
        subprocess.run(vcmd, check=True)
        tmp_done = done_path.with_suffix(".done.tmp")
        tmp_done.write_text(f"{dp_path.name} seed_base={sb} dp_bits={args.dp_bits}\n")
        os.replace(tmp_done, done_path)
    print(f"[PASS] curve125_fleet finished {args.num_shards} shards -> {out_dir}")


if __name__ == "__main__":
    main()
