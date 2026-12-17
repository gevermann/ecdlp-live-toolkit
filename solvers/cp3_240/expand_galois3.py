#!/usr/bin/env python3
"""Expand canonical order-3 Galois (autom3.2g) CADO-NFS relation shards into all 3 conjugates.

For autom3.2 (x -> -1 - 1/x), each sieved relation (a, b) with primes P0 : P1 has
three distinct Galois-conjugate relations with identical norms |F(a,b)| and |G(a,b)|:
  1. (a, b)
  2. (b, -a - b)  [normalized so b >= 0]
  3. (-a - b, a)  [normalized so b >= 0]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import os
from pathlib import Path
from typing import Iterable, List, Tuple


def autom3_2_orbit(a: int, b: int) -> List[Tuple[int, int]]:
    """Return the 3 canonical (b >= 0, or b == 0 and a >= 0) conjugates under autom3.2."""
    raw = [
        (a, b),
        (b, -a - b),
        (-a - b, a),
    ]
    out: List[Tuple[int, int]] = []
    for x, y in raw:
        if y < 0 or (y == 0 and x < 0):
            x, y = -x, -y
        out.append((x, y))
    return out


def expand_shard(src: Path, dst: Path) -> Tuple[int, int]:
    """Expand one .rels.gz shard into dst .rels.gz (atomic write). Returns (in_rels, out_rels)."""
    in_n = 0
    out_n = 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".tmp.{os.getpid()}")
    try:
        with gzip.open(src, "rt", encoding="ascii", errors="replace") as fin, \
             gzip.open(tmp, "wt", encoding="ascii") as fout:
            for line in fin:
                if not line or line[0] == "#" or ":" not in line:
                    continue
                if not line.endswith("\n"):
                    line += "\n"
                ab, rest = line.split(":", 1)
                a_s, b_s = ab.split(",", 1)
                a, b = int(a_s), int(b_s)
                in_n += 1
                for ca, cb in autom3_2_orbit(a, b):
                    fout.write(f"{ca},{cb}:{rest}")
                    out_n += 1
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return in_n, out_n


def _expand_job(pair: Tuple[Path, Path]) -> Tuple[int, int]:
    src, dst = pair
    if dst.exists() and dst.stat().st_size > 0 and dst.stat().st_mtime >= src.stat().st_mtime:
        return 0, 0
    return expand_shard(src, dst)


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Expand autom3.2g .rels.gz shards 3x before dup1.")
    ap.add_argument("--in-dir", type=Path, required=True, help="Directory with autom3.2g .rels.gz shards")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for 3x expanded .rels.gz shards")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 4), help="Parallel worker processes")
    args = ap.parse_args(list(argv) if argv is not None else None)
    shards = sorted(args.in_dir.rglob("*.rels.gz"))
    jobs = [(src, args.out_dir / src.relative_to(args.in_dir)) for src in shards]
    tot_in = 0
    tot_out = 0
    workers = max(1, min(args.workers, len(jobs) or 1))
    if workers == 1:
        for idx, pair in enumerate(jobs, 1):
            i_n, o_n = _expand_job(pair)
            tot_in += i_n
            tot_out += o_n
            if idx % 500 == 0 or idx == len(jobs):
                print(f"[{idx}/{len(jobs)}] expanded {tot_in:,} -> {tot_out:,} rels", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for idx, (i_n, o_n) in enumerate(ex.map(_expand_job, jobs, chunksize=8), 1):
                tot_in += i_n
                tot_out += o_n
                if idx % 500 == 0 or idx == len(jobs):
                    print(f"[{idx}/{len(jobs)}] expanded {tot_in:,} -> {tot_out:,} rels", flush=True)
    print(f"Done: {len(shards):,} shards ({workers} workers) | {tot_in:,} sieved -> {tot_out:,} emitted rels")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
