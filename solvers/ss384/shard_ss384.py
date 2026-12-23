#!/usr/bin/env python3
"""Clean-room MIT checkpointed, sharded I=16 special-Q campaign runner for ss-384.

Partitions [q_start, q_end) deterministically across M workers (1x-8x RTX 5090s with
zero overlap), skips completed shards (.done sentinel), records per-shard rel/s & ETA,
and drives solvers/cp3_240/las_gpu with the measured I=16 optimal parameters.

Zero external dependencies (pure Python 3.9+ stdlib).
"""
from __future__ import annotations

import argparse
import gzip
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import List, Tuple

_Q_MAX = 1 << 52
_RE_DONE = re.compile(r"#\s*Done GPU:\s*(\d+)\s*rels from\s*(\d+)\s*sqs.*in\s*([0-9.]+)s wall")


def plan_shards(q_start: int, q_end: int, shard_size: int) -> List[Tuple[int, int, int]]:
    """Return deterministic list of (shard_id, q_lo, q_hi) covering [q_start, q_end)."""
    if q_start < 2 or q_end <= q_start or q_end > _Q_MAX or shard_size <= 0:
        raise ValueError(f"require 2 <= q_start < q_end <= {_Q_MAX} and shard_size > 0")
    out: List[Tuple[int, int, int]] = []
    q = q_start
    sid = 0
    while q < q_end:
        qn = min(q_end, q + shard_size)
        out.append((sid, q, qn))
        q = qn
        sid += 1
    return out


def build_las_cmd(
    las_bin: Path,
    poly: Path,
    q_lo: int,
    q_hi: int,
    out_path: Path,
    device: int | None = None,
) -> List[str]:
    cmd = [
        str(las_bin),
        "--poly", str(poly),
        "--sqside", "0",
        "--galois", "autom2-neg",
        "--q0", str(q_lo),
        "--q1", str(q_hi),
        "-I", "16",
        "--lim0", "64000000",
        "--lim1", "32000000",
        "--lpb0", "36",
        "--lpb1", "34",
        "--mfb0", "98",
        "--mfb1", "112",
        "--lambda0", "2.9",
        "--lambda1", "3.4",
        "--out", str(out_path),
    ]
    if device is not None:
        cmd.extend(["--device", str(device)])
    return cmd


def cmd_plan(args: argparse.Namespace) -> int:
    shards = plan_shards(args.q_start, args.q_end, args.shard_size)
    mine = [s for s in shards if s[0] % args.num_shards == args.shard_idx]
    print(f"ss-384 I=16 plan: [{args.q_start}, {args.q_end}) step={args.shard_size} "
          f"total_shards={len(shards)} worker={args.shard_idx}/{args.num_shards} assigned={len(mine)}")
    for sid, ql, qh in mine[:10]:
        print(f"  shard {sid:04d}: q=[{ql}, {qh})")
    if len(mine) > 10:
        print(f"  ... ({len(mine) - 10} more)")
    return 0


def compress_file_atomic(src: Path, dst: Path, pid: int, compresslevel: int = 6) -> None:
    """Compress src into dst via a PID-scoped temporary file in dst's directory."""
    tmp_gz = dst.with_name(f"{dst.name}.{pid}.tmp")
    try:
        with src.open("rb") as fi, gzip.open(tmp_gz, "wb", compresslevel=compresslevel) as fo:
            shutil.copyfileobj(fi, fo, length=1 << 20)
        tmp_gz.replace(dst)
    finally:
        tmp_gz.unlink(missing_ok=True)


def shard_is_done(out_dir: Path, sid: int, ql: int, qh: int) -> bool:
    """Return True iff .done exists and its recorded artifact (.rels or .rels.gz) exists."""
    done_path = out_dir / f"ss384_i16_s{sid:04d}_{ql}_{qh}.done"
    if not done_path.exists():
        return False
    meta = {}
    for tok in done_path.read_text(encoding="utf-8").strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            meta[k] = v
    ext = ".rels.gz" if meta.get("gzip") == "1" else ".rels"
    return (out_dir / f"ss384_i16_s{sid:04d}_{ql}_{qh}{ext}").exists()


def cmd_run(args: argparse.Namespace) -> int:
    shards = plan_shards(args.q_start, args.q_end, args.shard_size)
    mine = [s for s in shards if s[0] % args.num_shards == args.shard_idx]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    las_bin = Path(args.las_bin)
    poly = Path(args.poly)
    ext = ".rels.gz" if args.gzip else ".rels"
    alt_ext = ".rels" if args.gzip else ".rels.gz"

    total_rels = 0
    total_wall = 0.0
    ran = 0
    skipped = 0
    pid = os.getpid()
    pending = sum(1 for sid, ql, qh in mine if not shard_is_done(out_dir, sid, ql, qh))
    for sid, ql, qh in mine:
        rels_path = out_dir / f"ss384_i16_s{sid:04d}_{ql}_{qh}{ext}"
        alt_path = out_dir / f"ss384_i16_s{sid:04d}_{ql}_{qh}{alt_ext}"
        done_path = out_dir / f"ss384_i16_s{sid:04d}_{ql}_{qh}.done"
        if shard_is_done(out_dir, sid, ql, qh):
            skipped += 1
            continue
        tmp_rels = out_dir / f"ss384_i16_s{sid:04d}_{ql}_{qh}.rels.{pid}.tmp"
        tmp_done = done_path.with_name(f"{done_path.name}.{pid}.tmp")
        cmd = build_las_cmd(las_bin, poly, ql, qh, tmp_rels, device=args.device)
        t0 = time.monotonic()
        if args.dry_run:
            cmd_show = build_las_cmd(las_bin, poly, ql, qh, rels_path, device=args.device)
            print(f"[DRY-RUN] shard {sid:04d}: {' '.join(cmd_show)}" + (" (gzip)" if args.gzip else ""))
            ran += 1
            continue
        try:
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True)
            except OSError as exc:
                print(f"[FAIL] shard {sid:04d} failed to launch {las_bin}: {exc}", file=sys.stderr)
                return 1
            dt = time.monotonic() - t0
            if proc.returncode != 0:
                print(f"[FAIL] shard {sid:04d} rc={proc.returncode}\n{proc.stderr}", file=sys.stderr)
                return proc.returncode
            # Forward any las_gpu stderr warnings (e.g. GPU buffer overflows) so they are not lost.
            warn_lines = [ln for ln in proc.stderr.splitlines() if "WARNING" in ln]
            for ln in warn_lines:
                print(f"[WARN] shard {sid:04d}: {ln}", file=sys.stderr)
            # las_gpu prints "# Done GPU: ..." to stderr
            m = _RE_DONE.search(proc.stderr) or _RE_DONE.search(proc.stdout)
            if m is None:
                print(f"[FAIL] shard {sid:04d} missing '# Done GPU:' summary line", file=sys.stderr)
                return 1
            n_rels = int(m.group(1))
            shard_rate = n_rels / max(dt, 1e-9)
            if args.gzip:
                compress_file_atomic(tmp_rels, rels_path, pid)
                tmp_rels.unlink(missing_ok=True)
            else:
                tmp_rels.replace(rels_path)
            tmp_done.write_text(
                f"rels={n_rels} wall_s={dt:.3f} rel_per_s={shard_rate:.2f} "
                f"q_lo={ql} q_hi={qh} warnings={len(warn_lines)} gzip={1 if args.gzip else 0}\n",
                encoding="utf-8",
            )
            tmp_done.replace(done_path)
            alt_path.unlink(missing_ok=True)
        finally:
            tmp_rels.unlink(missing_ok=True)
            tmp_done.unlink(missing_ok=True)
        total_rels += n_rels
        total_wall += dt
        ran += 1
        rate = total_rels / max(total_wall, 1e-9)
        rem = max(0, pending - ran)
        eta_s = (total_wall / ran) * rem if ran > 0 else 0.0
        print(
            f"[OK] shard {sid:04d} q=[{ql},{qh}) rels={n_rels} wall={dt:.2f}s "
            f"rate={shard_rate:.1f} rel/s cum_rate={rate:.1f} rel/s eta={eta_s:.0f}s"
        )
    print(f"[DONE] ran={ran} skipped={skipped} total_rels={total_rels} total_wall={total_wall:.1f}s")
    return 0


def cmd_selftest() -> int:
    shards = plan_shards(128_000_000, 128_500_000, 200_000)
    assert shards == [
        (0, 128_000_000, 128_200_000),
        (1, 128_200_000, 128_400_000),
        (2, 128_400_000, 128_500_000),
    ], shards
    # Disjoint partition check across 8 workers
    seen = []
    for wi in range(8):
        seen.extend(s[0] for s in shards if s[0] % 8 == wi)
    assert sorted(seen) == [0, 1, 2]
    cmd = build_las_cmd(Path("las_gpu"), Path("p.poly"), 128_000_000, 128_200_000, Path("o.rels"), device=3)
    assert "--galois" in cmd and "autom2-neg" in cmd and "-I" in cmd and "16" in cmd
    assert "--device" in cmd and cmd[cmd.index("--device") + 1] == "3"
    # Verify exact las_gpu.cu stderr summary line format
    sample = "# Done GPU: 12345 rels from 184 sqs (67.09 rel/sq, 12000.0M pts, surv=987654) in 23.45s wall (0.002 gpu-s/rel, 511.7M pts/s)"
    m = _RE_DONE.search(sample)
    assert m is not None and int(m.group(1)) == 12345 and int(m.group(2)) == 184
    for bad in ((1, 100, 10), (100, 100, 10), (10, _Q_MAX + 1, 10), (10, 100, 0)):
        try:
            plan_shards(*bad)
            raise AssertionError(f"expected ValueError for {bad}")
        except ValueError:
            pass
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        src = tdir / "s.rels"
        dst = tdir / "s.rels.gz"
        payload = b"17,5:7,5:b\n" * 50
        src.write_bytes(payload)
        compress_file_atomic(src, dst, os.getpid())
        assert gzip.decompress(dst.read_bytes()) == payload
        assert not list(tdir.glob("*.tmp"))
        # Verify shard_is_done honors recorded gzip= metadata
        (tdir / "ss384_i16_s0000_128000000_128020000.done").write_text(
            "rels=10 wall_s=1.0 rel_per_s=10.0 q_lo=128000000 q_hi=128020000 warnings=0 gzip=1\n",
            encoding="utf-8",
        )
        (tdir / "ss384_i16_s0000_128000000_128020000.rels").write_bytes(b"stale")
        assert not shard_is_done(tdir, 0, 128000000, 128020000)
        (tdir / "ss384_i16_s0000_128000000_128020000.rels.gz").write_bytes(dst.read_bytes())
        assert shard_is_done(tdir, 0, 128000000, 128020000)
    print("[PASS] shard_ss384 selftest: deterministic disjoint 8-worker partitioning, gzip commit & las_gpu cmd verified!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")

    for name in ("plan", "run"):
        sp = sub.add_parser(name)
        sp.add_argument("--q-start", type=int, default=128_000_000)
        sp.add_argument("--q-end", type=int, default=286_000_000)
        sp.add_argument("--shard-size", type=int, default=200_000)
        sp.add_argument("--shard-idx", type=int, default=0)
        sp.add_argument("--num-shards", type=int, default=1)
        if name == "run":
            sp.add_argument("--las-bin", default="solvers/cp3_240/las_gpu")
            sp.add_argument("--poly", default="solvers/ss384/ss384_conj42_even.poly")
            sp.add_argument("--out-dir", default="data/ss384_i16")
            sp.add_argument("--device", type=int, default=None)
            sp.add_argument("--gzip", action="store_true", help="Compress completed shards to .rels.gz atomically")
            sp.add_argument("--dry-run", action="store_true")

    args = ap.parse_args()
    if args.cmd == "selftest":
        return cmd_selftest()
    if args.num_shards <= 0 or not (0 <= args.shard_idx < args.num_shards):
        ap.error("require num_shards > 0 and 0 <= shard_idx < num_shards")
    if args.q_start < 2 or args.q_end <= args.q_start or args.q_end > _Q_MAX or args.shard_size <= 0:
        ap.error(f"require 2 <= q_start < q_end <= {_Q_MAX} and shard_size > 0")
    if args.cmd == "run" and args.device is not None and args.device < 0:
        ap.error("require --device >= 0")
    return cmd_plan(args) if args.cmd == "plan" else cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
