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
LINK_RE = re.compile(r"\[[^\]]+\]\(([^()]*(?:\([^()]*\)[^()]*)*)\)")


def _inline_code_spans(line: str) -> list:
    """Return [(start, end), ...) ranges for inline backtick code spans."""
    spans = []
    i = 0
    n = len(line)
    while i < n:
        if line[i] != "`":
            i += 1
            continue
        bs = 0
        k = i - 1
        while k >= 0 and line[k] == "\\":
            bs += 1
            k -= 1
        if bs % 2 == 1:
            i += 1
            continue
        j = i
        while j < n and line[j] == "`":
            j += 1
        run_len = j - i
        pos = j
        found_end = -1
        while pos < n:
            if line[pos] != "`":
                pos += 1
                continue
            end_pos = pos
            while end_pos < n and line[end_pos] == "`":
                end_pos += 1
            if end_pos - pos == run_len:
                found_end = end_pos
                break
            pos = end_pos
        if found_end == -1:
            i = j
            continue
        spans.append((i, found_end))
        i = found_end
    return spans


def _is_inside_code_span(pos: int, spans: list) -> bool:
    return any(s <= pos < e for s, e in spans)


def _extract_link_target(raw_dest: str) -> str:
    """Unwrap <...> targets and strip optional Markdown link titles and #fragments."""
    s = raw_dest.strip()
    if s.startswith("<"):
        close = s.find(">")
        if close != -1:
            target = s[1:close].strip()
        else:
            target = s[1:].strip()
    else:
        target = s.split(None, 1)[0] if s else ""
    return target.split("#", 1)[0].strip()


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
    errors = []
    if cat.get("schema_version") != 1:
        print("ERROR: bad schema_version", file=sys.stderr)
        return 1
    curves = cat.get("curves", [])
    if not isinstance(curves, list) or not curves:
        print("ERROR: empty curves list", file=sys.stderr)
        return 1
    root_resolved = ROOT.resolve()
    seen = set()
    for c in curves:
        if not isinstance(c, dict):
            errors.append(f"curve entry must be an object: {c!r}")
            continue
        cid = c.get("id", "<missing>")
        missing = REQUIRED_FIELDS - set(c.keys())
        if missing:
            errors.append(f"{cid}: missing fields {sorted(missing)}")
        for field in ("id", "attack_class", "table_note", "best_live_at"):
            val = c.get(field)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{cid}: {field} must be a non-empty string: {val!r}")
        if isinstance(cid, str):
            if cid in seen:
                errors.append(f"{cid}: duplicate curve id")
            seen.add(cid)
        bits = c.get("bits")
        eff_bits = c.get("eff_bits")
        bits_ok = isinstance(bits, int) and not isinstance(bits, bool) and bits > 0
        eff_ok = isinstance(eff_bits, int) and not isinstance(eff_bits, bool) and eff_bits > 0
        if not bits_ok:
            errors.append(f"{cid}: bits must be a positive int: {bits!r}")
        if not eff_ok:
            errors.append(f"{cid}: eff_bits must be a positive int: {eff_bits!r}")
        if bits_ok and eff_ok and bits < eff_bits:
            errors.append(f"{cid}: bits ({bits}) must be >= eff_bits ({eff_bits})")
        status = c.get("status")
        if status not in {"broken", "unbroken"}:
            errors.append(f"{cid}: invalid status {status!r}")
        if c.get("track") not in {"prime", "supersingular", "pairing", "char3"}:
            errors.append(f"{cid}: invalid track {c.get('track')!r}")
        raw_sdir = c.get("solver_dir")
        if raw_sdir is None:
            if status == "broken":
                errors.append(f"{cid}: broken curve must specify solver_dir")
        elif not isinstance(raw_sdir, str) or not raw_sdir.strip():
            errors.append(f"{cid}: solver_dir must be a non-empty string or null: {raw_sdir!r}")
        elif Path(raw_sdir).is_absolute():
            errors.append(f"{cid}: solver_dir must be relative: {raw_sdir!r}")
        else:
            sdir_resolved = (ROOT / raw_sdir).resolve()
            try:
                sdir_resolved.relative_to(root_resolved)
            except ValueError:
                errors.append(f"{cid}: solver_dir escapes repository root: {raw_sdir!r}")
            else:
                if not sdir_resolved.is_dir():
                    errors.append(f"{cid}: solver_dir does not exist: {raw_sdir!r}")

    runner_dir = str(ROOT / "runner")
    if runner_dir not in sys.path:
        sys.path.insert(0, runner_dir)
    import derive_q  # noqa: E402

    missing_derived = sorted(set(derive_q.ALL_CURVES) - seen)
    if missing_derived:
        errors.append(f"docs/curves.json missing derive_q.ALL_CURVES ids: {missing_derived}")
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
    root_resolved = ROOT.resolve()
    for md in md_files:
        text = md.read_text(encoding="utf-8")
        # Skip fenced code blocks
        in_fence = False
        fence_char = ""
        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("```") or stripped.startswith("~~~"):
                ch = stripped[0]
                if not in_fence:
                    in_fence = True
                    fence_char = ch
                elif ch == fence_char:
                    in_fence = False
                    fence_char = ""
                continue
            if in_fence:
                continue
            spans = _inline_code_spans(line)
            for m in LINK_RE.finditer(line):
                if _is_inside_code_span(m.start(), spans):
                    continue
                target = _extract_link_target(m.group(1))
                if not target or target.startswith(("http://", "https://", "mailto:", "file://")):
                    continue
                resolved = (md.parent / target).resolve()
                checked += 1
                try:
                    resolved.relative_to(root_resolved)
                except ValueError:
                    broken.append(f"{md.relative_to(ROOT)}:{lineno}: link escapes repository root -> {target}")
                    continue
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
