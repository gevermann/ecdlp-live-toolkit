#!/usr/bin/env python3
"""Phase 5 (NO_SUBMIT) contest dry-run & end-to-end verification harness.

Strictly NO_SUBMIT: performs zero network requests and never submits anything to ecdlp.live.

Gates verified:
  - Gate C: PreServer 'solve_mnt6.py serve' protocol (ready, PING, INFO, off-curve ERR,
            raw 'Qx Qy' hex solve, clean QUIT with rc==0 and empty stderr).
  - Gate D: ECDSA P1363 low-s signature generation + local verification using the recovered
            scalar d on a realistic challenge message (NO_SUBMIT).
  - Gate E: Fresh unseen test point Q_fresh = [k_fresh]G solved end-to-end with wall-clock
            timing breakdown (Stage 5a, Stage 5b/5c, total) and exact k == k_fresh verification.
"""
from __future__ import annotations

import argparse
import hashlib
import secrets
import subprocess
import sys
import time
from pathlib import Path

import mnt6_algebra as m6

import os

# Converted MNT6HT01 table; override with MNT6_TABLE (or its directory with MNT6_RAULLEN_DIR)
DEFAULT_TABLE = os.environ.get(
    "MNT6_TABLE",
    os.path.join(os.environ.get("MNT6_RAULLEN_DIR", str(Path(__file__).resolve().parents[3] / "data" / "tables" / "mnt6_124")), "mnt6_raullen_fb.bin"),
)


def ecdsa_sign_p1363_low_s(d: int, msg: bytes) -> tuple[str, int, int]:
    """Sign msg under MNT6-124 E(F_p) with P1363 low-s ECDSA and verify locally."""
    n = m6.R
    nb = (n.bit_length() + 7) // 8  # 16 bytes for 124-bit curve
    G = (m6.GX, m6.GY)
    Q = m6.ec_mul(d, G)
    z = (int.from_bytes(hashlib.sha256(msg).digest(), "big") >> (256 - n.bit_length())) % n
    while True:
        k = secrets.randbelow(n - 1) + 1
        r = m6.ec_mul(k, G)[0] % n
        s = (pow(k, -1, n) * (z + r * d)) % n
        if r and s:
            break
    if s > n // 2:
        s = n - s
    # Local ECDSA verification
    w = pow(s, -1, n)
    p1 = m6.ec_mul((z * w) % n, G)
    p2 = m6.ec_mul((r * w) % n, Q)
    X = m6.ec_add(p1, p2)
    assert X is not None and (X[0] % n) == r, "Local ECDSA verification failed!"
    sig_hex = r.to_bytes(nb, "big").hex() + s.to_bytes(nb, "big").hex()
    return sig_hex, r, s


def run_gate_c_d_serve(table_path: str, qx: int, qy: int, k_expected: int, threads: int) -> float:
    """Spawn solve_mnt6.py serve, test protocol + solve (qx, qy) over stdin/stdout, verify ECDSA."""
    script = str(Path(__file__).resolve().parent / "solve_mnt6.py")
    t_start = time.perf_counter()
    proc = subprocess.Popen(
        [sys.executable, script, "serve", "--table", table_path, "--threads", str(threads)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:
        ready = proc.stdout.readline().strip()
        t_ready_ms = (time.perf_counter() - t_start) * 1000.0
        assert ready == "ready", f"Expected 'ready', got {ready!r}"

        def ask(line: str) -> tuple[str, float]:
            t0 = time.perf_counter()
            proc.stdin.write(line + "\n")
            proc.stdin.flush()
            resp = proc.stdout.readline().strip()
            return resp, time.perf_counter() - t0

        r_ping, dt_ping = ask("PING")
        assert r_ping == "PONG", f"PING failed: {r_ping!r}"

        r_info, _ = ask("INFO")
        assert r_info.startswith("MNT6HT01 "), f"INFO failed: {r_info!r}"

        r_err, _ = ask("1 2")
        assert r_err == "ERR point_not_on_curve", f"Off-curve check failed: {r_err!r}"

        print(f"[Gate C] PreServer ready in {t_ready_ms:.1f}ms | PING={dt_ping*1000:.2f}ms | {r_info}", flush=True)

        # Solve real point Q via raw 'Qx Qy' hex PreServer protocol
        r_solve, dt_solve = ask(f"{qx:x} {qy:x}")
        assert not r_solve.startswith("ERR"), f"PreServer solve returned error: {r_solve}"
        k_got = int(r_solve, 16)
        assert k_got == k_expected, f"Scalar mismatch: got {hex(k_got)}, expected {hex(k_expected)}"
        assert m6.ec_mul(k_got, (m6.GX, m6.GY)) == (qx, qy), "[k]G != Q!"
        print(f"[Gate C] PreServer 'Qx Qy' solve PASS in {dt_solve:.2f}s -> k={hex(k_got)}", flush=True)

        # Gate D: ECDSA P1363 low-s dry-run signing (NO_SUBMIT)
        msg = b"ecdlp.live:mnt6-124:dryrun:2026-12-19:dryrun"
        sig_hex, r_sig, s_sig = ecdsa_sign_p1363_low_s(k_got, msg)
        assert s_sig <= m6.R // 2
        print(f"[Gate D] ECDSA P1363 low-s dry-run PASS (NO_SUBMIT): sig={sig_hex} (len={len(sig_hex)//2}B)", flush=True)

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        rc = proc.wait(timeout=10)
        stderr_out = proc.stderr.read()
        assert rc == 0 and stderr_out == "", f"serve clean exit failed: rc={rc}, stderr={stderr_out!r}"
        print("[Gate C] Clean QUIT exit rc=0, stderr='' PASS", flush=True)
        return dt_solve
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def run_gate_e_fresh(table_path: str, k_fresh: int, threads: int) -> dict:
    """Gate E: Solve a brand-new unseen point Q_fresh = [k_fresh]G with full timing breakdown."""
    import solve_mnt6 as s6
    import descent_engine as de

    qx, qy = m6.ec_mul(k_fresh, (m6.GX, m6.GY))
    print(f"\n[Gate E] Fresh trial target k_fresh = {hex(k_fresh)}", flush=True)
    print(f"[Gate E] Q_fresh = ({hex(qx)}, {hex(qy)})", flush=True)
    tbl = s6.MmapFBTable(table_path)
    dlib = de.DescentLib(table_path)
    try:
        solver = de.DescentSolver(tbl, dlib, n_threads=threads, verbose=True)
        t0 = time.perf_counter()
        k_got = solver.solve_point(qx, qy, max_p_bits=70)
        dt_tot = time.perf_counter() - t0
        assert k_got == k_fresh, f"Gate E mismatch: got {hex(k_got)}, expected {hex(k_fresh)}"
        assert m6.ec_mul(k_got, (m6.GX, m6.GY)) == (qx, qy)
        msg = b"ecdlp.live:mnt6-124:fresh-trial:2026-12-19:dryrun"
        sig_hex, _, _ = ecdsa_sign_p1363_low_s(k_got, msg)
        print(
            f"[Gate E] FRESH TRIAL PASS in {dt_tot:.2f}s "
            f"(t_5a={solver.stats['t_5a']:.2f}s, t_5b={solver.stats['t_5b']:.2f}s, "
            f"t_5c={solver.stats['t_5c']:.2f}s, nodes={solver.stats['nodes']}, "
            f"max_depth={solver.stats['max_depth']}, max_q_bits={solver.stats['max_q_bits']})",
            flush=True,
        )
        print(f"[Gate E] Fresh trial ECDSA sig (NO_SUBMIT): {sig_hex}", flush=True)
        return {"dt_tot": dt_tot, **solver.stats}
    finally:
        dlib.close()
        tbl.close()


def main():
    ap = argparse.ArgumentParser(description="MNT6-124 Phase 5 (NO_SUBMIT) contest dry-run harness")
    ap.add_argument("--table", type=str, default=DEFAULT_TABLE)
    ap.add_argument("--threads", type=int, default=28)
    ap.add_argument("--skip-fresh", action="store_true", help="Run only Gate C + Gate D on verified cached point")
    args = ap.parse_args()

    print("=== MNT6-124 PHASE 5 CONTEST DRY-RUN (STRICT NO_SUBMIT) ===", flush=True)
    # Gate C + Gate D via PreServer serve on verified known-k point
    k_known = 0x123456789ABCDEF0123456789ABCDEF % m6.R
    qx_k, qy_k = m6.ec_mul(k_known, (m6.GX, m6.GY))
    run_gate_c_d_serve(args.table, qx_k, qy_k, k_known, args.threads)

    if not args.skip_fresh:
        k_fresh = 0x20261219CAFE1234567890ABCDEF123 % m6.R
        run_gate_e_fresh(args.table, k_fresh, args.threads)

    print("\n=== ALL PHASE 5 (NO_SUBMIT) GATES PASSED ===", flush=True)


if __name__ == "__main__":
    main()
