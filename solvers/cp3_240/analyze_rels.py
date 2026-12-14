#!/usr/bin/env python3
"""Clean-room MIT relation deduplication and LPB-window analyzer for CP3-240.

Scans CADO-NFS `.rels` / `.rels.gz` shards without requiring `dup1`/`dup2` pipes:
  - Canonicalizes `(a, b)` pairs (fixing sign so `b > 0`, or `b == 0 and a >= 0`)
  - Reports exact total relations, unique relations, and duplicate rate
  - Computes per-window `(lpb0, lpb1)` relation counts, distinct rational primes
    per side (note: not ideal/column count, as primes split into multiple ideals),
    and average prime factors per relation (counted with multiplicity)
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import gzip
from pathlib import Path
import sys
from typing import Iterable, List, Optional, Sequence, Set, Tuple


@dataclass
class WindowStats:
    lpb0: int
    lpb1: int
    rels: int = 0
    total_prime_hits: int = 0
    primes0: Set[int] = field(default_factory=set)
    primes1: Set[int] = field(default_factory=set)

    @property
    def unique_primes(self) -> int:
        """Distinct rational primes seen across side 0 + side 1 (not ideal count)."""
        return len(self.primes0) + len(self.primes1)

    @property
    def avg_primes_per_rel(self) -> float:
        """Average prime factors per relation (counted with multiplicity)."""
        return (self.total_prime_hits / self.rels) if self.rels > 0 else 0.0


@dataclass
class AnalysisResult:
    files: int
    total_rels: int
    unique_rels: int
    duplicates: int
    malformed: int
    windows: List[WindowStats]

    @property
    def dup_rate(self) -> float:
        return (self.duplicates / self.total_rels) if self.total_rels > 0 else 0.0


def canonical_ab(a: int, b: int) -> Tuple[int, int]:
    """Canonicalize projective `(a, b)` pair so `(-a, -b)` maps to `(a, b)`."""
    if b < 0 or (b == 0 and a < 0):
        return -a, -b
    return a, b


def _parse_hex_primes(field_str: str) -> List[int]:
    primes: List[int] = []
    for raw in field_str.split(","):
        tok = raw.strip()
        if not tok:
            continue
        p = int(tok, 16)
        if p <= 1:
            raise ValueError(f"invalid prime token {tok!r} (parsed as {p})")
        primes.append(p)
    return primes


def parse_relation_line(line: str) -> Optional[Tuple[Tuple[int, int], List[int], List[int]]]:
    """Parse a CADO-NFS relation line `a,b:hex_p0,...:hex_p1,...`.

    Returns `(canonical_(a,b), primes_side0, primes_side1)` or None for comments/blank lines.
    Raises ValueError on malformed non-comment lines.
    """
    s = line.strip()
    if not s or s.startswith("#"):
        return None
    if s.startswith("Taken:"):
        s = s[6:].strip()
    parts = s.split(":")
    if len(parts) != 3:
        raise ValueError(f"expected 3 colon-separated fields: {s[:80]!r}")
    ab_parts = parts[0].split(",")
    if len(ab_parts) != 2:
        raise ValueError(f"expected a,b pair: {parts[0]!r}")
    a = int(ab_parts[0], 10)
    b = int(ab_parts[1], 10)
    p0 = _parse_hex_primes(parts[1])
    p1 = _parse_hex_primes(parts[2])
    return canonical_ab(a, b), p0, p1


def iter_shard_files(paths: Sequence[Path]) -> List[Path]:
    """Collect deduplicated `.rels` and `.rels.gz` files from files or directories."""
    out: List[Path] = []
    seen: Set[Path] = set()
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"input path does not exist: {p}")
        if p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                out.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and (child.name.endswith(".rels.gz") or child.name.endswith(".rels")):
                    rp = child.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        out.append(child)
    return out


def _open_rel_file(path: Path):
    if path.name.endswith(".gz"):
        return gzip.open(path, "rt", encoding="ascii", errors="replace")
    return path.open("rt", encoding="ascii", errors="replace")


def analyze_shards(
    files: Iterable[Path],
    windows: Sequence[Tuple[int, int]] = ((31, 32), (30, 31), (29, 30)),
) -> AnalysisResult:
    """Deduplicate relations across shard files and gather LPB-window statistics."""
    for w0, w1 in windows:
        if w0 < 2 or w1 < 2:
            raise ValueError(f"LPB bounds must be >= 2, got ({w0}, {w1})")

    seen: Set[Tuple[int, int]] = set()
    wstats = [WindowStats(lpb0=w0, lpb1=w1) for w0, w1 in windows]
    wbounds = [(1 << w0, 1 << w1) for w0, w1 in windows]

    n_files = 0
    total = 0
    unique = 0
    dups = 0
    malformed = 0

    for fp in files:
        n_files += 1
        try:
            with _open_rel_file(fp) as fh:
                for line in fh:
                    try:
                        parsed = parse_relation_line(line)
                    except ValueError:
                        malformed += 1
                        continue
                    if parsed is None:
                        continue
                    ab, p0, p1 = parsed
                    total += 1
                    if ab in seen:
                        dups += 1
                        continue
                    seen.add(ab)
                    unique += 1
                    max0 = max(p0) if p0 else 0
                    max1 = max(p1) if p1 else 0
                    n_hits = len(p0) + len(p1)
                    for ws, (b0, b1) in zip(wstats, wbounds):
                        if max0 < b0 and max1 < b1:
                            ws.rels += 1
                            ws.total_prime_hits += n_hits
                            ws.primes0.update(p0)
                            ws.primes1.update(p1)
        except (EOFError, OSError, gzip.BadGzipFile) as exc:
            raise RuntimeError(f"failed reading shard {fp}: {exc}") from exc

    return AnalysisResult(
        files=n_files,
        total_rels=total,
        unique_rels=unique,
        duplicates=dups,
        malformed=malformed,
        windows=wstats,
    )


def parse_windows(spec: str) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split("/")
        if len(parts) != 2:
            raise ValueError(f"invalid lpb0/lpb1 window {item!r}")
        w0, w1 = int(parts[0]), int(parts[1])
        if w0 < 2 or w1 < 2:
            raise ValueError(f"LPB bounds must be >= 2, got {item!r}")
        out.append((w0, w1))
    if not out:
        raise ValueError("at least one lpb0/lpb1 window is required")
    return out


def format_report(res: AnalysisResult) -> str:
    lines = [
        f"Files: {res.files} | Total: {res.total_rels:,} | Unique: {res.unique_rels:,} | "
        f"Dups: {res.duplicates:,} ({res.dup_rate * 100:.2f}%) | Malformed: {res.malformed:,}"
    ]
    for ws in res.windows:
        lines.append(
            f"  [lpb {ws.lpb0}/{ws.lpb1}] rels={ws.rels:,} | "
            f"distinct_primes={ws.unique_primes:,} (s0={len(ws.primes0):,}, s1={len(ws.primes1):,}) | "
            f"avg_factors/rel={ws.avg_primes_per_rel:.2f}"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Deduplicate and analyze CP3-240 CADO-NFS relation shards.")
    p.add_argument("paths", nargs="+", type=Path, help="Shard files or directories containing .rels/.rels.gz")
    p.add_argument("--windows", default="31/32,30/31,29/30", help="Comma-separated lpb0/lpb1 windows (default: 31/32,30/31,29/30)")
    a = p.parse_args(argv)

    try:
        windows = parse_windows(a.windows)
        files = iter_shard_files(a.paths)
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if not files:
        print("No .rels or .rels.gz files found.", file=sys.stderr)
        return 1
    try:
        res = analyze_shards(files, windows)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(format_report(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
