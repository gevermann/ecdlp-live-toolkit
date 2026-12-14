#!/usr/bin/env python3
"""Clean-room MIT resumable CADO-NFS sieving launcher for CP3-240.

Tuned defaults for CP3-240 (k=3, Conjugation deg 6/3, 720-bit F_{p^3}^*):
  - Single-side special-q (sqside=1) to keep duplicate rate ~3.3% (vs ~29.8% cross-side)
  - Asymmetric factor base bounds (lim0=4M, lim1=8M at I=12; 10M/16M at I=13/14)
  - 31/32-bit large prime bounds (lpb0=31, lpb1=32, mfb0=90, mfb1=93)
  - Tuned cofactor thresholds (lambda0=2.80, lambda1=2.85, ncurves0=10, ncurves1=10)
  - Pre-allocated bucket margin (-bkmult) and 2 threads/worker wall-clock optimum
  - Optional adaptive q-banded schedule (--auto-band: I=14 <250M, I=13 250M..1B, I=12 >=1B)
  - Optional precomputed factor bases (-fb0/-fb1) and cofactor strategy (-file-cofact)
  - Atomic shard writes (.tmp.<pid>.<tid>.gz -> .rels.gz) for preemption-safe resumability
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import gzip
import os
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
DEFAULT_POLY = HERE / "cp3_240.poly"

# Tuned CP3-240 sieving defaults (general I=12; BAND_HIGH_Q uses lambda0=2.90 for q >= 1B)
DEFAULT_SQSIDE = 1
DEFAULT_I = 12
DEFAULT_LIM0 = 4_000_000
DEFAULT_LIM1 = 8_000_000
DEFAULT_LPB0 = 31
DEFAULT_LPB1 = 32
DEFAULT_MFB0 = 90
DEFAULT_MFB1 = 93
DEFAULT_LAMBDA0 = 2.80
DEFAULT_LAMBDA1 = 2.85
DEFAULT_NCURVES0 = 10
DEFAULT_NCURVES1 = 10
DEFAULT_BKMULT = "1,1s:1.8"
DEFAULT_THREADS_PER_WORKER = 2

BAND_BOUNDARIES = (250_000_000, 1_000_000_000)

_PRINT_LOCK = threading.Lock()


@dataclass(frozen=True)
class SieveBand:
    """Empirically tuned sieving parameters for a special-q magnitude band (sqside=1)."""
    name: str
    log_i: int
    lim0: int
    lim1: int
    mfb0: int
    mfb1: int
    lambda0: float
    lambda1: float
    ncurves0: int
    ncurves1: int
    bkmult: str


BAND_LOW_Q = SieveBand(
    name="low_q_I14",
    log_i=14, lim0=10_000_000, lim1=16_000_000,
    mfb0=90, mfb1=93, lambda0=2.75, lambda1=2.85,
    ncurves0=10, ncurves1=10, bkmult="1,1s:1.4,2s:1.4,3s:1.4",
)
BAND_MID_Q = SieveBand(
    name="mid_q_I13",
    log_i=13, lim0=10_000_000, lim1=16_000_000,
    mfb0=90, mfb1=93, lambda0=2.80, lambda1=2.85,
    ncurves0=10, ncurves1=10, bkmult="1,1s:1.4,2s:1.4",
)
BAND_HIGH_Q = SieveBand(
    name="high_q_I12",
    log_i=12, lim0=4_000_000, lim1=8_000_000,
    mfb0=90, mfb1=93, lambda0=2.90, lambda1=2.85,
    ncurves0=10, ncurves1=10, bkmult="1,1s:1.8",
)


def select_q_band(q0: int) -> SieveBand:
    """Select the empirically tuned sieving band for a special-q lower bound q0."""
    if q0 < BAND_BOUNDARIES[0]:
        return BAND_LOW_Q
    if q0 < BAND_BOUNDARIES[1]:
        return BAND_MID_Q
    return BAND_HIGH_Q


def partition_q_ranges(q_start: int, q_end: int, q_step: int, split_bands: bool = False) -> List[Tuple[int, int]]:
    """Partition [q_start, q_end) into [q0, q1) shard intervals of width <= q_step.

    When split_bands=True, intervals are first split at BAND_BOUNDARIES so no
    shard straddles two different sieving bands.
    """
    if q_start < 2:
        raise ValueError(f"q_start must be >= 2, got {q_start}")
    if q_end <= q_start:
        raise ValueError(f"q_end ({q_end}) must be > q_start ({q_start})")
    if q_step <= 0:
        raise ValueError(f"q_step must be > 0, got {q_step}")

    cuts = [q_start]
    if split_bands:
        for b in BAND_BOUNDARIES:
            if q_start < b < q_end:
                cuts.append(b)
    cuts.append(q_end)

    ranges: List[Tuple[int, int]] = []
    for seg_start, seg_end in zip(cuts, cuts[1:]):
        cur = seg_start
        while cur < seg_end:
            nxt = min(cur + q_step, seg_end)
            ranges.append((cur, nxt))
            cur = nxt
    return ranges


def shard_filename(sqside: int, q0: int, q1: int) -> str:
    return f"cp3_sq{sqside}_{q0}_{q1}.rels.gz"


def build_makefb_cmd(
    makefb_bin: Path,
    poly_path: Path,
    lim: int,
    side: int,
    out_path: Path,
    threads: int,
    maxbits: int = DEFAULT_I,
) -> List[str]:
    if side not in (0, 1):
        raise ValueError(f"side must be 0 or 1, got {side}")
    if lim <= 0 or threads <= 0 or maxbits <= 0:
        raise ValueError("lim, threads, and maxbits must be positive")
    return [
        str(makefb_bin),
        "-poly", str(poly_path),
        "-lim", str(lim),
        "-maxbits", str(maxbits),
        "-side", str(side),
        "-t", str(threads),
        "-out", str(out_path),
    ]


def build_las_cmd(
    las_bin: Path,
    poly_path: Path,
    q0: int,
    q1: int,
    out_path: Path,
    *,
    sqside: int = DEFAULT_SQSIDE,
    log_i: int = DEFAULT_I,
    lim0: int = DEFAULT_LIM0,
    lim1: int = DEFAULT_LIM1,
    lpb0: int = DEFAULT_LPB0,
    lpb1: int = DEFAULT_LPB1,
    mfb0: int = DEFAULT_MFB0,
    mfb1: int = DEFAULT_MFB1,
    lambda0: Optional[float] = DEFAULT_LAMBDA0,
    lambda1: Optional[float] = DEFAULT_LAMBDA1,
    ncurves0: Optional[int] = DEFAULT_NCURVES0,
    ncurves1: Optional[int] = DEFAULT_NCURVES1,
    bkmult: Optional[str] = DEFAULT_BKMULT,
    threads: int = DEFAULT_THREADS_PER_WORKER,
    fb0: Optional[Path] = None,
    fb1: Optional[Path] = None,
    strategy_file: Optional[Path] = None,
    extra_args: Sequence[str] = (),
) -> List[str]:
    """Construct a CADO-NFS `las` command line for CP3-240."""
    if sqside not in (0, 1):
        raise ValueError(f"sqside must be 0 or 1, got {sqside}")
    if q1 <= q0 or q0 < 2:
        raise ValueError(f"invalid special-q range [{q0}, {q1})")
    if threads <= 0:
        raise ValueError(f"threads must be > 0, got {threads}")
    if log_i <= 0 or lim0 <= 0 or lim1 <= 0 or lpb0 <= 0 or lpb1 <= 0 or mfb0 <= 0 or mfb1 <= 0:
        raise ValueError("log_i, lim0/1, lpb0/1, and mfb0/1 must all be positive")
    if (lambda0 is not None and lambda0 <= 0) or (lambda1 is not None and lambda1 <= 0):
        raise ValueError("lambda0 and lambda1 must be > 0 when specified")
    if (ncurves0 is not None and ncurves0 <= 0) or (ncurves1 is not None and ncurves1 <= 0):
        raise ValueError("ncurves0 and ncurves1 must be > 0 when specified")

    cmd: List[str] = [
        str(las_bin),
        "-poly", str(poly_path),
        "-I", str(log_i),
        "-lim0", str(lim0),
        "-lim1", str(lim1),
        "-lpb0", str(lpb0),
        "-lpb1", str(lpb1),
        "-mfb0", str(mfb0),
        "-mfb1", str(mfb1),
        "-sqside", str(sqside),
        "-q0", str(q0),
        "-q1", str(q1),
        "-t", str(threads),
        "-out", str(out_path),
    ]
    if lambda0 is not None:
        cmd.extend(["-lambda0", f"{lambda0:g}"])
    if lambda1 is not None:
        cmd.extend(["-lambda1", f"{lambda1:g}"])
    # CADO las ignores -ncurves0/1 when -file-cofact is supplied
    if strategy_file is None:
        if ncurves0 is not None:
            cmd.extend(["-ncurves0", str(ncurves0)])
        if ncurves1 is not None:
            cmd.extend(["-ncurves1", str(ncurves1)])
    else:
        cmd.extend(["-file-cofact", str(strategy_file)])
    clean_bkmult = bkmult.strip() if bkmult is not None else ""
    if clean_bkmult:
        cmd.extend(["-bkmult", clean_bkmult])
    if fb0 is not None:
        cmd.extend(["-fb0", str(fb0)])
    if fb1 is not None:
        cmd.extend(["-fb1", str(fb1)])
    cmd.extend(extra_args)
    return cmd


def count_rels_gz(path: Path) -> int:
    """Count non-comment relation lines in a .rels.gz shard."""
    n = 0
    with gzip.open(path, "rt", encoding="ascii", errors="replace") as fh:
        for line in fh:
            if line and line[0] != "#" and ":" in line:
                n += 1
    return n


def format_cost_metrics(
    rels: int,
    wall_secs: float,
    total_threads: int,
    hourly_rate: Optional[float] = None,
) -> str:
    """Format throughput and optional $/1M metrics."""
    if wall_secs <= 0.0:
        return f"rels={rels}"
    rps = rels / wall_secs
    cpu_s_per_rel = (wall_secs * total_threads / rels) if rels > 0 else float("inf")
    parts = [f"rels={rels}", f"{rps:.1f} rel/s", f"{cpu_s_per_rel:.3f} CPU-s/rel"]
    if hourly_rate is not None and hourly_rate > 0 and rels > 0:
        usd_per_1m = (hourly_rate / 3600.0) * (1_000_000.0 / rps)
        parts.append(f"${usd_per_1m:.2f}/1M")
    return " | ".join(parts)


def ensure_factor_bases(
    build_dir: Path,
    poly_path: Path,
    fb_dir: Path,
    lim0: int,
    lim1: int,
    threads: int,
    maxbits: int = DEFAULT_I,
    dry_run: bool = False,
) -> Tuple[Path, Path]:
    """Build or reuse precomputed factor bases fb0/fb1 via CADO `makefb`."""
    makefb_bin = build_dir / "sieve" / "makefb"
    stem = poly_path.stem
    fb0 = fb_dir / f"{stem}.roots0.{lim0}.b{maxbits}.gz"
    fb1 = fb_dir / f"{stem}.roots1.{lim1}.b{maxbits}.gz"
    fb_dir.mkdir(parents=True, exist_ok=True)
    for side, lim, target in ((0, lim0, fb0), (1, lim1, fb1)):
        if target.exists() and target.stat().st_size > 0:
            continue
        tmp = target.parent / f"{target.name}.tmp.{os.getpid()}.{threading.get_ident()}.gz"
        cmd = build_makefb_cmd(makefb_bin, poly_path, lim, side, tmp, threads, maxbits=maxbits)
        if dry_run:
            with _PRINT_LOCK:
                print("[dry-run]", shlex.join(cmd))
            continue
        try:
            subprocess.run(cmd, check=True)
            os.replace(tmp, target)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    return fb0, fb1


def _run_one_shard(
    las_bin: Path,
    poly_path: Path,
    out_dir: Path,
    q0: int,
    q1: int,
    *,
    sqside: int,
    log_i: int,
    lim0: int,
    lim1: int,
    lpb0: int,
    lpb1: int,
    mfb0: int,
    mfb1: int,
    lambda0: Optional[float],
    lambda1: Optional[float],
    ncurves0: Optional[int],
    ncurves1: Optional[int],
    bkmult: Optional[str],
    threads: int,
    fb0: Optional[Path],
    fb1: Optional[Path],
    strategy_file: Optional[Path],
    extra_args: Sequence[str],
    dry_run: bool,
) -> Tuple[int, int, int, float, bool]:
    final_path = out_dir / shard_filename(sqside, q0, q1)
    if final_path.exists() and final_path.stat().st_size > 0:
        return q0, q1, 0, 0.0, True

    # Keep .gz suffix so CADO fopen_maybe_compressed() writes gzipped output
    tmp_path = out_dir / f"{final_path.name}.tmp.{os.getpid()}.{threading.get_ident()}.gz"
    cmd = build_las_cmd(
        las_bin,
        poly_path,
        q0,
        q1,
        tmp_path,
        sqside=sqside,
        log_i=log_i,
        lim0=lim0,
        lim1=lim1,
        lpb0=lpb0,
        lpb1=lpb1,
        mfb0=mfb0,
        mfb1=mfb1,
        lambda0=lambda0,
        lambda1=lambda1,
        ncurves0=ncurves0,
        ncurves1=ncurves1,
        bkmult=bkmult,
        threads=threads,
        fb0=fb0,
        fb1=fb1,
        strategy_file=strategy_file,
        extra_args=extra_args,
    )
    if dry_run:
        with _PRINT_LOCK:
            print("[dry-run]", shlex.join(cmd))
        return q0, q1, 0, 0.0, False

    t0 = time.monotonic()
    try:
        subprocess.run(cmd, check=True)
        os.replace(tmp_path, final_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    dt = time.monotonic() - t0
    rels = count_rels_gz(final_path)
    return q0, q1, rels, dt, False


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Resumable cost-tuned CADO-NFS siever for CP3-240.")
    p.add_argument("--cado-build", type=Path, required=True, help="Path to CADO-NFS build directory")
    p.add_argument("--poly", type=Path, default=DEFAULT_POLY, help="Path to cp3_240.poly")
    p.add_argument("--out-dir", type=Path, required=True, help="Directory for output .rels.gz shards")
    p.add_argument("--q-start", type=int, required=True, help="Start of special-q range (inclusive)")
    p.add_argument("--q-end", type=int, required=True, help="End of special-q range (exclusive)")
    p.add_argument("--q-step", type=int, default=100_000, help="Special-q width per shard (default: 100000)")
    p.add_argument("--sqside", type=int, choices=(0, 1), default=DEFAULT_SQSIDE, help="Special-q side (default: 1)")
    p.add_argument("--auto-band", action="store_true", help="Select (I, lim0/1, mfb0/1, lambda0/1, ncurves, bkmult) per shard from tuned sqside=1 q-bands")
    p.add_argument("-I", "--log-i", type=int, default=None, help=f"Sieve region log-width I (default: {DEFAULT_I})")
    p.add_argument("--lim0", type=int, default=None, help=f"Factor base bound side 0 (default: {DEFAULT_LIM0})")
    p.add_argument("--lim1", type=int, default=None, help=f"Factor base bound side 1 (default: {DEFAULT_LIM1})")
    p.add_argument("--lpb0", type=int, default=DEFAULT_LPB0, help="Large prime bits side 0 (default: 31)")
    p.add_argument("--lpb1", type=int, default=DEFAULT_LPB1, help="Large prime bits side 1 (default: 32)")
    p.add_argument("--mfb0", type=int, default=None, help=f"Cofactor bound bits side 0 (default: {DEFAULT_MFB0})")
    p.add_argument("--mfb1", type=int, default=None, help=f"Cofactor bound bits side 1 (default: {DEFAULT_MFB1})")
    p.add_argument("--lambda0", type=float, default=None, help=f"Cofactor lambda0 (default: {DEFAULT_LAMBDA0})")
    p.add_argument("--lambda1", type=float, default=None, help=f"Cofactor lambda1 (default: {DEFAULT_LAMBDA1})")
    p.add_argument("--ncurves0", type=int, default=None, help=f"ECM curves side 0 (default: {DEFAULT_NCURVES0})")
    p.add_argument("--ncurves1", type=int, default=None, help=f"ECM curves side 1 (default: {DEFAULT_NCURVES1})")
    p.add_argument("--bkmult", type=str, default=None, help=f"Bucket allocation multiplier (default: {DEFAULT_BKMULT})")
    p.add_argument("--workers", type=int, default=None, help="Concurrent las processes (default: cpu_count // threads-per-worker; note I=14 uses ~0.6 GB/worker)")
    p.add_argument("--threads-per-worker", type=int, default=DEFAULT_THREADS_PER_WORKER, help="Threads per las process (default: 2)")
    p.add_argument("--precompute-fb", action="store_true", help="Precompute and reuse fb0/fb1 via makefb")
    p.add_argument("--fb-dir", type=Path, default=None, help="Directory for precomputed factor bases (default: out-dir/fb)")
    p.add_argument("--strategy-file", type=Path, default=None, help="Optional CADO cofactor strategy file (-file-cofact)")
    p.add_argument("--hourly-rate", type=float, default=None, help="Machine hourly cost in USD for live $/1M reporting")
    p.add_argument("--extra-las-arg", action="append", default=[], help="Extra flag/value passed verbatim to las (repeatable)")
    p.add_argument("--dry-run", action="store_true", help="Print commands without executing las/makefb")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    a = parse_args(argv)
    if a.threads_per_worker <= 0:
        print("ERROR: --threads-per-worker must be > 0", file=sys.stderr)
        return 1
    workers = a.workers if a.workers is not None else max(1, (os.cpu_count() or 4) // a.threads_per_worker)
    if workers <= 0:
        print("ERROR: --workers must be > 0", file=sys.stderr)
        return 1

    band_overrides = [
        name for name, val in (
            ("-I/--log-i", a.log_i), ("--lim0", a.lim0), ("--lim1", a.lim1),
            ("--mfb0", a.mfb0), ("--mfb1", a.mfb1),
            ("--lambda0", a.lambda0), ("--lambda1", a.lambda1),
            ("--ncurves0", a.ncurves0), ("--ncurves1", a.ncurves1),
            ("--bkmult", a.bkmult),
        ) if val is not None
    ]
    if a.auto_band:
        if a.sqside != 1:
            print("ERROR: --auto-band is tuned for --sqside 1 only", file=sys.stderr)
            return 1
        if band_overrides:
            print(f"ERROR: --auto-band cannot be combined with explicit overrides: {', '.join(band_overrides)}", file=sys.stderr)
            return 1

    log_i = a.log_i if a.log_i is not None else DEFAULT_I
    lim0 = a.lim0 if a.lim0 is not None else DEFAULT_LIM0
    lim1 = a.lim1 if a.lim1 is not None else DEFAULT_LIM1
    mfb0 = a.mfb0 if a.mfb0 is not None else DEFAULT_MFB0
    mfb1 = a.mfb1 if a.mfb1 is not None else DEFAULT_MFB1
    lambda0 = a.lambda0 if a.lambda0 is not None else DEFAULT_LAMBDA0
    lambda1 = a.lambda1 if a.lambda1 is not None else DEFAULT_LAMBDA1
    ncurves0 = a.ncurves0 if a.ncurves0 is not None else DEFAULT_NCURVES0
    ncurves1 = a.ncurves1 if a.ncurves1 is not None else DEFAULT_NCURVES1
    bkmult = a.bkmult if a.bkmult is not None else DEFAULT_BKMULT

    if (
        log_i <= 0 or lim0 <= 0 or lim1 <= 0
        or a.lpb0 <= 0 or a.lpb1 <= 0 or mfb0 <= 0 or mfb1 <= 0
        or lambda0 <= 0 or lambda1 <= 0 or ncurves0 <= 0 or ncurves1 <= 0
    ):
        print("ERROR: -I, --lim0/1, --lpb0/1, --mfb0/1, --lambda0/1, and --ncurves0/1 must all be > 0", file=sys.stderr)
        return 1
    try:
        shards = partition_q_ranges(a.q_start, a.q_end, a.q_step, split_bands=a.auto_band)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    las_bin = a.cado_build / "sieve" / "las"
    makefb_bin = a.cado_build / "sieve" / "makefb"
    if not a.dry_run and not las_bin.exists():
        print(f"ERROR: las binary not found at {las_bin}", file=sys.stderr)
        return 1
    if a.precompute_fb and not a.dry_run and not makefb_bin.exists():
        print(f"ERROR: makefb binary not found at {makefb_bin}", file=sys.stderr)
        return 1
    if not a.poly.exists():
        print(f"ERROR: poly file not found at {a.poly}", file=sys.stderr)
        return 1
    if a.strategy_file is not None and not a.strategy_file.exists():
        print(f"ERROR: strategy file not found at {a.strategy_file}", file=sys.stderr)
        return 1

    a.out_dir.mkdir(parents=True, exist_ok=True)
    total_threads = workers * a.threads_per_worker

    # Resolve per-shard parameters (either explicit CLI flags or --auto-band)
    shard_params: List[Tuple[int, int, int, int, int, int, int, float, float, int, int, str]] = []
    needed_fb_keys = set()
    for q0, q1 in shards:
        if a.auto_band:
            b = select_q_band(q0)
            p_tup = (q0, q1, b.log_i, b.lim0, b.lim1, b.mfb0, b.mfb1, b.lambda0, b.lambda1, b.ncurves0, b.ncurves1, b.bkmult)
        else:
            p_tup = (q0, q1, log_i, lim0, lim1, mfb0, mfb1, lambda0, lambda1, ncurves0, ncurves1, bkmult)
        shard_params.append(p_tup)
        final_path = a.out_dir / shard_filename(a.sqside, q0, q1)
        if not (final_path.exists() and final_path.stat().st_size > 0):
            needed_fb_keys.add((p_tup[3], p_tup[4], p_tup[2]))

    fb_cache: Dict[Tuple[int, int, int], Tuple[Path, Path]] = {}
    if a.precompute_fb:
        fb_dir = a.fb_dir or (a.out_dir / "fb")
        for l0, l1, mb in sorted(needed_fb_keys):
            fb_cache[(l0, l1, mb)] = ensure_factor_bases(a.cado_build, a.poly, fb_dir, l0, l1, total_threads, maxbits=mb, dry_run=a.dry_run)

    t_start = time.monotonic()
    total_rels = 0
    done_shards = 0
    skipped_shards = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = []
        for q0, q1, s_i, s_lim0, s_lim1, s_mfb0, s_mfb1, s_lam0, s_lam1, s_nc0, s_nc1, s_bkm in shard_params:
            fb0, fb1 = fb_cache.get((s_lim0, s_lim1, s_i), (None, None))
            futs.append(
                pool.submit(
                    _run_one_shard,
                    las_bin,
                    a.poly,
                    a.out_dir,
                    q0,
                    q1,
                    sqside=a.sqside,
                    log_i=s_i,
                    lim0=s_lim0,
                    lim1=s_lim1,
                    lpb0=a.lpb0,
                    lpb1=a.lpb1,
                    mfb0=s_mfb0,
                    mfb1=s_mfb1,
                    lambda0=s_lam0,
                    lambda1=s_lam1,
                    ncurves0=s_nc0,
                    ncurves1=s_nc1,
                    bkmult=s_bkm,
                    threads=a.threads_per_worker,
                    fb0=fb0,
                    fb1=fb1,
                    strategy_file=a.strategy_file,
                    extra_args=a.extra_las_arg,
                    dry_run=a.dry_run,
                )
            )
        try:
            for fut in as_completed(futs):
                q0, q1, rels, dt, skipped = fut.result()
                if skipped:
                    skipped_shards += 1
                    continue
                done_shards += 1
                total_rels += rels
                if not a.dry_run:
                    wall = time.monotonic() - t_start
                    metrics = format_cost_metrics(total_rels, wall, total_threads, a.hourly_rate)
                    print(
                        f"[cp3-240] shard [{q0},{q1}) +{rels} rels ({dt:.1f}s) | "
                        f"done={done_shards}/{len(shards) - skipped_shards} | {metrics}",
                        flush=True,
                    )
        except Exception:
            for f in futs:
                f.cancel()
            raise

    if not a.dry_run:
        wall = time.monotonic() - t_start
        metrics = format_cost_metrics(total_rels, wall, total_threads, a.hourly_rate)
        print(f"[cp3-240] Finished: {done_shards} new shards, {skipped_shards} skipped | {metrics}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
