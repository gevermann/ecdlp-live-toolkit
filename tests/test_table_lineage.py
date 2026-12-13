#!/usr/bin/env python3
"""Regression test for the binary/table lineage trap, and for the checker that catches it.

The trap
--------
A precomputed-rho table is only meaningful to a binary whose walk matches the one that
built it. Change the walk -- a different DPBITS, HSHIFT, R, or r-adding table -- and the
old table becomes unreadable.

`pre serve` now notices: it replays SELFCHECK stored entries before printing `ready` and
refuses to start if they do not match. Built with `-DSELFCHECK=0` -- and in the solvers
that have no such check -- the old behaviour remains, and it is the reason this test
exists: serve loads the table, prints `ready`, and then hunts forever for distinguished
points its walk cannot produce. No error, no exit, no timeout, and runner/daily.py's
PreServer waits on `readline()` with no timeout of its own, so the curve is quietly lost.

`pre build`'s `replay check 8/8` cannot catch this: it replays entries of a table the
same binary just built, which is new code checked against itself.

What this test asserts
----------------------
  1. A binary solves a real archived target against a table *it* built.   (control)
  2. A binary with a different walk refuses to start on that table, exits non-zero, never
     prints `ready`, and says why -- naming DPBITS.
  2b. The same mismatch with `-DSELFCHECK=0` still hangs silently, which is the failure
     mode the startup check removes. Asserted so the trap cannot quietly come back.
  3. tools/check_tables.py reports PASS for the matched pair and FAIL, with a non-zero
     exit, for the mismatched one.

Two lineages are manufactured from one source by compiling with different -DDPBITS,
which is exactly the kind of walk change that caused this in practice.

Run from the repository root:
  python3 tests/test_table_lineage.py
"""
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runner"))

import derive_q      # noqa: E402
import ecdlp         # noqa: E402

# Same archived beacon as tests/test_e2e_offline.py and tools/check_tables.py.
ROUND = 34685812
SIGNATURE = (
    "9578fad75fbdda4a24278a995939f237fb3bdd0698554f55"
    "685b930c7623fff17ef7c2831351d0dc13a5e592f7f5ff8b"
)
CID = "ecdlp-36"
EXPECTED_D = 0xB775A3AF7

# A matched 36-bit solve is milliseconds; a mismatch never finishes. Anything in
# between separates them, and 12 s leaves room for a slow or sanitized CI runner (a matched solve is <1 ms).
MISMATCH_BUDGET = 12.0


def build(src, out, flags):
    subprocess.run(["cc", "-O3", *flags, str(src), "-lpthread", "-o", str(out)], check=True)


def solve(exe, table, qx, qy, budget):
    """Return (d, seconds) or (None, seconds) if no answer inside budget."""
    p = subprocess.Popen([str(exe), "serve", str(table), "4"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True)
    try:
        assert p.stdout.readline().strip() == "ready", "solver did not come up"
        t0 = time.perf_counter()
        p.stdin.write(f"{qx:x} {qy:x}\n")
        p.stdin.flush()
        try:
            out, _ = p.communicate(timeout=budget)
        except subprocess.TimeoutExpired:
            return None, time.perf_counter() - t0
        line = out.strip().split("\n")[0] if out.strip() else ""
        return (int(line, 10) if line else None), time.perf_counter() - t0
    finally:
        p.kill()
        p.wait()


def main():
    t0 = time.time()
    src = ROOT / "solvers" / "small" / "pre.c"
    qx, qy = derive_q.derive_q(CID, ROUND, SIGNATURE, check=True)
    C = ecdlp.Curve(CID)
    assert C.mul(EXPECTED_D, C.G) == (qx, qy), "archived vector is inconsistent"

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # Two lineages from one source: DPBITS 5 and 6 define different DP sets.
        a, b = tmp / "pre_a", tmp / "pre_b"
        build(src, a, [f"-DBITS=36", "-DDPBITS=5"])
        build(src, b, [f"-DBITS=36", "-DDPBITS=6"])

        tbl = tmp / "pre36.bin"
        subprocess.run([str(a), "build", str(tbl), "15", "4"], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # 1. control: the builder reads its own table
        d, secs = solve(a, tbl, qx, qy, MISMATCH_BUDGET)
        assert d == EXPECTED_D, f"matched lineage got {d}, expected {EXPECTED_D:#x}"
        print(f"[PASS] matched binary+table solved {CID} in {secs * 1000:.1f} ms")

        # 2. the fix: a different walk is now REFUSED at startup, not served.
        #    This assertion used to be `d is None` -- the trap was silent and this test
        #    documented the hang. serve now replays SELFCHECK stored entries before
        #    printing ready, so a mismatched pair fails in milliseconds instead.
        t1 = time.perf_counter()
        r = subprocess.run([str(b), "serve", str(tbl), "4"], stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=MISMATCH_BUDGET)
        refuse_secs = time.perf_counter() - t1
        assert r.returncode != 0, (
            f"mismatched binary exited 0 -- it should refuse to serve a table its walk "
            f"did not build\n{r.stdout}\n{r.stderr}")
        assert "ready" not in r.stdout, (
            f"mismatched binary printed ready; runner/daily.py would then block on "
            f"readline() forever\n{r.stdout!r}")
        assert "was not built by this binary's walk" in r.stderr, (
            f"refusal did not say why\n{r.stderr!r}")
        assert "DPBITS" in r.stderr, f"refusal did not name DPBITS\n{r.stderr!r}"
        print(f"[PASS] mismatched binary+table refused at startup in {refuse_secs:.2f}s "
              f"(exit {r.returncode}), naming DPBITS -- no hang")

        # 2b. and the trap is still real underneath: the same mismatch with the check
        #     compiled out hangs exactly as it always did. This is what the check prevents,
        #     so it is worth asserting rather than describing.
        b_off = tmp / "pre_b_nocheck"
        build(src, b_off, ["-DBITS=36", "-DDPBITS=6", "-DSELFCHECK=0"])
        d, secs = solve(b_off, tbl, qx, qy, MISMATCH_BUDGET)
        assert d is None, f"-DSELFCHECK=0 mismatch returned {d}; expected the silent hang"
        print(f"[PASS] with -DSELFCHECK=0 the same pair still hangs silently for "
              f"{secs:.1f}s -- that is the failure the check removes")

        # 3. the checker catches it: PASS for matched, FAIL + non-zero for mismatched
        for exe, want_rc, label in ((a, 0, "matched"), (b, 1, "mismatched")):
            dep = tmp / f"dep_{label}"
            (dep / "bin").mkdir(parents=True)
            (dep / "tables").mkdir(parents=True)
            (dep / "bin" / "pre36").write_bytes(exe.read_bytes())
            (dep / "bin" / "pre36").chmod(0o755)
            (dep / "tables" / "pre36.bin").write_bytes(tbl.read_bytes())
            r = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "check_tables.py"),
                 "--root", str(dep), "--timeout", str(MISMATCH_BUDGET)],
                capture_output=True, text=True)
            assert r.returncode == want_rc, (
                f"check_tables.py on the {label} pair exited {r.returncode}, "
                f"expected {want_rc}\n{r.stdout}\n{r.stderr}")
            assert ("PASS" if want_rc == 0 else "FAIL") in r.stdout, r.stdout
            print(f"[PASS] check_tables.py reported the {label} pair correctly "
                  f"(exit {r.returncode})")

    print(f"[PASS] table lineage suite ({time.time() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
