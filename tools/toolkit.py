#!/usr/bin/env python3
"""Unified stdlib CLI for ecdlp-live-toolkit: doctor, list, bench-cmd, verify-curves, lint-docs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parent.parent
CURVES_JSON = ROOT / "docs" / "curves.json"
REQUIRED_FIELDS = {
    "id",
    "track",
    "bits",
    "eff_bits",
    "status",
    "attack_class",
    "solver_dir",
    "table_note",
    "best_live_at",
    "build_cmd",
    "bench_cmd",
}
LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]+)?\)")


def load_catalog() -> dict:
    return json.loads(CURVES_JSON.read_text(encoding="utf-8"))


def cmd_doctor(_args: argparse.Namespace) -> int:
    print("ecdlp-live-toolkit doctor")
    print("=" * 40)
    tools = [
        ("python3", "required"),
        ("cc", "CPU solvers"),
        ("c++", "C++20 solvers"),
        ("make", "builds"),
        ("nvcc", "CUDA GPU solvers"),
        ("go", "optional drand_pubsub"),
        ("lean", "optional Lean 4 formal proofs"),
        ("z3", "optional SMT PTX checks"),
    ]
    for name, role in tools:
        path = shutil.which(name)
        status = path if path else "missing"
        print(f"  {name:10s} [{role:28s}] {status}")

    tdir = ROOT / "runner" / "tables"
    tables = sorted(p.name for p in tdir.glob("*")) if tdir.is_dir() else []
    print(f"\nLocal tables in runner/tables/: {len(tables)}")
    for t in tables:
        print(f"  - {t}")
    if not tables:
        print("  (none yet — see docs/TABLES.md)")

    try:
        import z3  # type: ignore # noqa: F401
        print("\nPython z3 module: available")
    except Exception:
        print("\nPython z3 module: not installed (formal/verify_field_ptx.py uses built-in simulator)")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    cat = load_catalog()
    curves = cat["curves"]
    if args.status:
        curves = [c for c in curves if c["status"] == args.status]
    if args.track:
        curves = [c for c in curves if c["track"] == args.track]
    print(f"Curve catalog snapshot: {cat['snapshot_date']} ({len(curves)} curves)")
    print(f"{'CURVE':16s} {'EFF':>3s} {'STATUS':9s} {'CLASS':24s} {'SOLVER':22s} {'AT #1'}")
    print("-" * 100)
    for c in sorted(curves, key=lambda x: (x["status"] != "broken", x["eff_bits"], x["id"])):
        sdir = c.get("solver_dir") or "-"
        best = c.get("best_live_at") or "-"
        print(
            f"{c['id']:16s} {c['eff_bits']:3d} {c['status']:9s} "
            f"{c['attack_class']:24s} {sdir:22s} {best}"
        )
    return 0


def cmd_bench_cmd(args: argparse.Namespace) -> int:
    cat = load_catalog()
    for c in cat["curves"]:
        if c["id"] == args.curve:
            sdir = c.get("solver_dir") or "-"
            best = c.get("best_live_at") or "-"
            tnote = c.get("table_note") or "-"
            bcmd = c.get("build_cmd") or "-"
            rcmd = c.get("bench_cmd") or "-"
            print(f"# {c['id']} ({c['attack_class']}, {c['status']}, AT #1: {best})")
            print(f"# Solver: {sdir} | Table: {tnote}")
            print(f"Build: {bcmd}")
            print(f"Bench: {rcmd}")
            return 0
    print(f"ERROR: unknown curve '{args.curve}' (see 'python3 tools/toolkit.py list')", file=sys.stderr)
    return 1


def cmd_verify_curves(_args: argparse.Namespace) -> int:
    cat = load_catalog()
    assert cat.get("schema_version") == 1, "bad schema_version"
    curves = cat.get("curves", [])
    assert isinstance(curves, list) and curves, "empty curves list"
    seen = set()
    errors = []
    for c in curves:
        cid = c.get("id", "<missing>")
        missing = REQUIRED_FIELDS - set(c.keys())
        if missing:
            errors.append(f"{cid}: missing fields {sorted(missing)}")
        if cid in seen:
            errors.append(f"{cid}: duplicate curve id")
        seen.add(cid)
        if c.get("status") not in {"broken", "unbroken"}:
            errors.append(f"{cid}: invalid status {c.get('status')!r}")
        if c.get("track") not in {"prime", "supersingular", "pairing", "char3"}:
            errors.append(f"{cid}: invalid track {c.get('track')!r}")
        raw_sdir = c.get("solver_dir")
        if raw_sdir is not None:
            if not isinstance(raw_sdir, str) or not raw_sdir.strip() or not (ROOT / raw_sdir).is_dir():
                errors.append(f"{cid}: solver_dir does not exist: {raw_sdir!r}")
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"[PASS] docs/curves.json: {len(curves)} curves valid, all solver_dir paths exist.")
    return 0


def cmd_lint_docs(_args: argparse.Namespace) -> int:
    skip_dirs = {"data", "bin", "private"}
    solvers_root = ROOT / "solvers"
    solver_readmes = sorted(
        p for p in solvers_root.rglob("README.md")
        if not any(part in skip_dirs for part in p.relative_to(solvers_root).parts[:-1])
    )
    md_files = [
        ROOT / "README.md",
        ROOT / "CONTRIBUTING.md",
        ROOT / "CREDITS.md",
        *sorted((ROOT / "docs").glob("*.md")),
        *sorted((ROOT / "formal").glob("*.md")),
        *solver_readmes,
    ]
    md_files = [p for p in md_files if p.is_file()]
    broken = []
    checked = 0
    for md in md_files:
        text = md.read_text(encoding="utf-8")
        # Skip fenced code blocks
        in_fence = False
        for lineno, line in enumerate(text.splitlines(), 1):
            if line.strip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for m in LINK_RE.finditer(line):
                target = m.group(1).strip()
                if not target or target.startswith(("http://", "https://", "mailto:", "file://")):
                    continue
                resolved = (md.parent / target).resolve()
                checked += 1
                if not resolved.exists():
                    broken.append(f"{md.relative_to(ROOT)}:{lineno}: broken link -> {target}")
    if broken:
        for b in broken:
            print(f"ERROR: {b}", file=sys.stderr)
        return 1
    print(f"[PASS] lint-docs: {len(md_files)} markdown files, {checked} relative links verified.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified CLI for ecdlp-live-toolkit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="Inspect compilers, optional proof tools, and local tables")
    pl = sub.add_parser("list", help="List curves from docs/curves.json")
    pl.add_argument("--status", choices=["broken", "unbroken"])
    pl.add_argument("--track", choices=["prime", "supersingular", "pairing", "char3"])
    pb = sub.add_parser("bench-cmd", help="Print exact build & benchmark commands for a curve")
    pb.add_argument("curve")
    sub.add_parser("verify-curves", help="Validate docs/curves.json schema and paths")
    sub.add_parser("lint-docs", help="Check relative markdown links across docs and READMEs")
    args = ap.parse_args()
    dispatch = {
        "doctor": cmd_doctor,
        "list": cmd_list,
        "bench-cmd": cmd_bench_cmd,
        "verify-curves": cmd_verify_curves,
        "lint-docs": cmd_lint_docs,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
