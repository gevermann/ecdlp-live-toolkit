#!/usr/bin/env python3
"""Pre-flight check: can each deployed solver binary actually read its shipped table?

Why this exists
---------------
`pre build` ends with `replay check 8/8`, and that looks like a table validity check.
It is not one. It replays eight entries of a table the *same binary* just built, so it
only ever tests new code against itself. It cannot see that a binary's walk no longer
matches a table shipped earlier.

`pre serve` now catches the common case itself: before printing `ready` it replays
SELFCHECK stored entries against its own walk and refuses to start if they do not match,
so a DPBITS mismatch fails in milliseconds. This script is therefore a second line of
defence rather than the only one -- but it is still the stronger check, because it proves
the pair actually *solves*, end to end, rather than that eight sampled trails replay.

It also still covers what the startup check cannot: solvers with no self-check (pre80 and
the CUDA builds), binaries compiled with -DSELFCHECK=0, and any failure that lets a table
replay correctly yet not solve.

Without a self-check, a mismatched pair fails in the worst possible way: serve loads the
table, prints `ready`, and then searches forever for distinguished points its walk will
never produce -- no error, no exit, no timeout -- and because runner/daily.py's PreServer
blocks on `readline()` with no timeout either, the curve is silently lost for the night.

Run it after deploying a solver, after rebuilding one, and before trusting a table you
did not build on that box.

Usage
-----
    python3 tools/check_tables.py                      # check ./bin + ./tables
    python3 tools/check_tables.py --root ~/ecdlp-deploy
    python3 tools/check_tables.py --timeout 120        # slow box or a 2 GB table
    python3 tools/check_tables.py --only pre36,pre52

Fully offline: the target comes from archived drand round 34685812, and the answer is
checked with d*G == Q, so no network, no leaderboard, and nothing submitted. Exits
non-zero if any pair fails, so it works as a deployment gate.
"""
import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

derive_q = ecdlp = None   # set by load_registries()


def load_registries(root):
    """Import derive_q and ecdlp from the repo's runner/, or from a flat deployment root.

    A deployed box keeps them beside daily.py (~/ecdlp-deploy/derive_q.py), not under
    runner/, so this tool has to work with either layout.
    """
    global derive_q, ecdlp
    for cand in (ROOT / "runner", root):
        if (cand / "derive_q.py").is_file() and (cand / "ecdlp.py").is_file():
            sys.path.insert(0, str(cand))
            import derive_q as _d
            import ecdlp as _e
            derive_q, ecdlp = _d, _e
            return cand
    sys.exit(f"could not find derive_q.py and ecdlp.py in {ROOT / 'runner'} or {root}")

# Archived drand quicknet beacon for 2026-12-10 00:00:00 UTC, same vector as
# tests/test_e2e_offline.py. Any round works; this one is pinned so the check is
# offline and reproducible.
ROUND = 34685812
SIGNATURE = (
    "9578fad75fbdda4a24278a995939f237fb3bdd0698554f55"
    "685b930c7623fff17ef7c2831351d0dc13a5e592f7f5ff8b"
)

# Solvers that are not a plain `serve <table> [threads]` CPU binary: they need a GPU,
# an external table path, or extra args. Always skipped (run 'pre80 selftest <table>' or 'pre96 selftest').
# Note: `pre64` may be either CPU (`solvers/small/pre.c -DBITS=64`) or CUDA (`solvers/small/pre64.cu`),
# so `_is_cuda_pre64()` inspects its usage banner rather than skipping CPU `pre64` unconditionally.
NON_CPU = {"pre80", "pre96"}


def _is_cuda_pre64(exe):
    """Return True if exe is a CUDA pre64.cu binary (requires [dev]), False for CPU pre.c."""
    try:
        r = subprocess.run(
            [str(exe)], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=5
        )
    except Exception:
        return False
    banner = (r.stdout or "") + (r.stderr or "")
    return "selftest|serve <table> [dev]" in banner or "pre64 bench" in banner


def curve_of(name):
    """bin/ name -> ecdlp.live curve id. pre36 -> ecdlp-36, pre_ss52 -> ss-52.

    Kept as a rule rather than a table so a newly added curve needs no edit here.
    """
    if not name.startswith("pre"):
        return None
    rest = name[3:]
    if rest.startswith("_ss"):
        return "ss-" + rest[3:]
    return "ecdlp-" + rest if rest.isdigit() else None


def readline_timeout(proc, timeout):
    """Read one line from proc.stdout, or return None if it does not arrive in time."""
    box = []

    def reader():
        try:
            box.append(proc.stdout.readline())
        except Exception:
            box.append(None)

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    t.join(timeout)
    return box[0] if box else None


def check_pair(exe, table, cid, qx, qy, threads, timeout):
    """Solve one real target against an already-built table. Returns (ok, detail)."""
    proc = subprocess.Popen(
        [str(exe), "serve", str(table), str(threads)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True,
    )
    try:
        line = readline_timeout(proc, timeout)
        if line is None or line.strip() != "ready":
            # A solver with a startup self-check refuses a table its walk did not build:
            # it exits non-zero having written nothing to stdout. That is the failure this
            # script exists to catch, so report what the binary actually said rather than
            # "expected 'ready'", which tells an operator nothing.
            rc = proc.poll()
            if rc is None:
                time.sleep(0.2)          # it may be exiting as we look
                rc = proc.poll()
            if rc is not None and rc != 0:
                why = (proc.stderr.read() or "").strip()
                tail = why.splitlines()[-6:] if why else []
                return False, ("refused at startup, exit %d%s" % (
                    rc, (":\n      " + "\n      ".join(tail)) if tail else
                    " (no diagnostic on stderr)"))
            if line is None:
                return False, f"no 'ready' line within {timeout}s (table load wedged?)"
            return False, f"first stdout line was {line.strip()!r}, expected 'ready'"

        t0 = time.perf_counter()
        proc.stdin.write(f"{qx:x} {qy:x}\n")
        proc.stdin.flush()
        line = readline_timeout(proc, timeout)
        ms = (time.perf_counter() - t0) * 1000.0
        if line is None:
            return False, (
                f"no answer within {timeout}s -- the binary's walk does not match this "
                f"table. Rebuilt binary against an older shipped table, or vice versa; "
                f"rebuild the table from the same source as the binary."
            )
        try:
            d = int(line.strip(), 10)
        except ValueError:
            return False, f"unparseable answer {line.strip()!r}"

        C = ecdlp.Curve(cid)
        if C.mul(d, C.G) != (qx, qy):
            return False, f"returned d={d} but d*G != Q (wrong answer, not a timeout)"
        return True, f"d*G == Q in {ms:.1f} ms"
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=".", help="deployment root holding bin/ and tables/")
    ap.add_argument("--timeout", type=float, default=60.0,
                    help="seconds to allow per step (default 60; a mismatch hangs forever in "
                     "solvers without a startup self-check, "
                         "so anything well above a real solve separates the two)")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--only", default="", help="comma-separated bin/ names to check")
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    bindir, tabdir = root / "bin", root / "tables"
    if not bindir.is_dir():
        sys.exit(f"no bin/ under {root}")
    regs = load_registries(root)

    only = [s for s in args.only.split(",") if s]
    names = sorted(only) if only else sorted(
        p.name for p in bindir.iterdir() if p.is_file() and os.access(p, os.X_OK)
    )

    qs = {}
    checked = failed = 0
    print(f"root {root}  threads {args.threads}  timeout {args.timeout:g}s  "
          f"target from archived round {ROUND}\nregistries {regs}")

    for name in names:
        exe, cid = bindir / name, curve_of(name)
        if cid is None:
            continue
        if name in NON_CPU or (name == "pre64" and _is_cuda_pre64(exe)):
            hint = f"{name} selftest <table>" if name in ("pre80", "pre64") else f"{name} selftest"
            print(f"  {name:<10} SKIP  not a plain CPU serve binary (run '{hint}' directly)")
            continue
        table = tabdir / f"{name}.bin"
        if not exe.is_file():
            print(f"  {name:<10} SKIP  no such binary")
            continue
        if not table.is_file():
            print(f"  {name:<10} SKIP  no table at {table}")
            continue
        if cid not in derive_q.CURVES or cid not in ecdlp.CURVES:
            print(f"  {name:<10} SKIP  {cid} missing from derive_q/ecdlp registries")
            continue

        if cid not in qs:
            qs[cid] = derive_q.derive_q(cid, ROUND, SIGNATURE, check=True)
        qx, qy = qs[cid]

        checked += 1
        ok, detail = check_pair(exe, table, cid, qx, qy, args.threads, args.timeout)
        print(f"  {name:<10} {'PASS' if ok else 'FAIL'}  {cid:<9} {detail}")
        if not ok:
            failed += 1

    if not checked:
        print("nothing to check: no (binary, table) pair found")
        return 1
    print(f"{checked - failed}/{checked} pairs usable")
    if failed:
        print("FAILED -- do not rely on the failing solver.")
        print("  'refused at startup' means its own self-check rejected the table: fix the pair,")
        print("  and note it failed loudly, which is the good case.")
        print("  Any other failure means it would hang at T0 rather than error.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
