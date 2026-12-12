#!/usr/bin/env python3
"""Incremental MNT4-126 STNFS table enricher (clean-room MIT, zero linear algebra).

Fills missing ideals in [min_p, max_p] (default 2^23..2^27) by finding direct 0-child
4D special-q relations against the existing 2,631,061-ideal base table and appending
verified 32-byte records (<4B3I2Q>) to <table_stem>.extra.bin.

The original base table (mnt4_126_fb_logs.bin) is never modified, keeping its SHA-256
intact. solve_mnt4.py automatically loads <table_stem>.extra.bin if present.

Usage:
  python3 solvers/mnt4_126/enrich_table.py [--min-p 8388608] [--max-p 134217728] [--threads 8]
"""
import argparse
import ctypes
import math
import os
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import solve_mnt4 as sm  # noqa: E402


def iter_missing_ideals(min_p: int, max_p: int, side_filter: str, logs: dict):
    """Yield missing C4-canonical ideals (side, ell, rw, rr) in [min_p, max_p]."""
    # Segmented sieve in 1M chunks so memory stays tiny
    seg = 1_000_000
    small_lim = int(math.isqrt(max_p)) + 1
    base_primes = sm._sieve_primes(small_lim)
    lo = max(5, min_p)
    while lo <= max_p:
        hi = min(max_p, lo + seg - 1)
        size = hi - lo + 1
        is_p = bytearray(b"\x01") * size
        for p in base_primes:
            start = max(p * p, ((lo + p - 1) // p) * p)
            if start <= hi:
                is_p[start - lo : size : p] = b"\x00" * (((hi - start) // p) + 1)
        for idx, flag in enumerate(is_p):
            if not flag:
                continue
            ell = lo + idx
            if ell in (2, 3, 13, 29):
                continue
            if pow(29 % ell, (ell - 1) >> 1, ell) != 1:
                continue
            s29 = sm.sqrt_mod(29, ell)
            if s29 is None:
                continue
            inv2 = (ell + 1) >> 1
            w0 = ((1 + s29) * inv2) % ell
            w1 = (1 - w0) % ell
            seen_ell = set()
            for wl in (w0, w1):
                tl = (17 - 5 * wl) % ell
                if side_filter in ("both", "0"):
                    rg = sm.sqrt_mod((sm.X_PARAM * tl) % ell, ell)
                    if rg is not None and rg != 0:
                        for rx in (rg, ell - rg):
                            rk, _ = sm.canon_orbit_c4(0, ell, wl, rx)
                            if rk not in logs and rk not in seen_ell:
                                seen_ell.add(rk)
                                yield rk
                if side_filter in ("both", "1") and ell % 6 == 1:
                    s3 = sm.sqrt_mod(ell - 3, ell)
                    if s3 is not None and s3 != 0:
                        for num in ((ell - 1 + s3) % ell, (ell - 1 + ell - s3) % ell):
                            y = (((num * inv2) % ell) * tl) % ell
                            rf = sm.sqrt_mod(y, ell)
                            if rf is not None and rf != 0:
                                for rx in (rf, ell - rf):
                                    rk, _ = sm.canon_orbit_c4(1, ell, wl, rx)
                                    if rk not in logs and rk not in seen_ell:
                                        seen_ell.add(rk)
                                        yield rk
        lo = hi + 1


def try_direct_solve(rk, logs, sm_w2, sm_w6, lib, nthreads):
    """Attempt a direct 0-child 4D sieve solve for rk against current logs."""
    side, q, wq, rq = rk
    B = sm.lll_4d_q(q, wq, rq)
    B_flat = (ctypes.c_int64 * 16)(*[B[i][j] for i in range(4) for j in range(4)])
    max_out = 2048
    out_buf = (ctypes.c_int64 * (4 * max_out))()
    nc = lib.mnt4_sieve_4d(B_flat, 64, 32, 32, 24, 38, 6 if side == 1 else 8, max_out, nthreads, out_buf)
    if nc == 0:
        return None
    filt_buf = (ctypes.c_int64 * (4 * nc))()
    lim = 1 << 27
    nf_ok = lib.mnt4_filter_5b(
        out_buf, nc, side, ctypes.c_uint64(q), ctypes.c_uint64(lim), ctypes.c_uint64(lim),
        12000, nthreads, filt_buf,
    )
    for idx in range(nf_ok):
        c0, c1, d0, d1 = filt_buf[idx*4], filt_buf[idx*4+1], filt_buf[idx*4+2], filt_buf[idx*4+3]
        if (c0 + c1 * wq) % q == 0 and (d0 + d1 * wq) % q == 0:
            continue
        ng, nf = sm.eval_norms(c0, c1, d0, d1)
        if (ng if side == 0 else nf) % q != 0:
            continue
        f_id = sm.factor_ideals(c0, c1, d0, d1, 1, nf // q if side == 1 else nf, lim, lib=lib, rho_steps=12000)
        if f_id is None or (side == 1 and any(k == rk for k, _, _ in f_id)):
            continue
        g_id = sm.factor_ideals(c0, c1, d0, d1, 0, ng // q if side == 0 else ng, lim, lib=lib, rho_steps=12000)
        if g_id is None or (side == 0 and any(k == rk for k, _, _ in g_id)):
            continue
        if all(k in logs for k, _, _ in g_id + f_id):
            gl = sum(exp * sm.W4_POW[jp] * logs[k] for k, jp, exp in g_id) % sm.R
            fl = sum(exp * sm.W4_POW[jp] * logs[k] for k, jp, exp in f_id) % sm.R
            s2, s6 = sm.sm_lf_26(c0, c1, d0, d1)
            smv = (s2 * sm_w2 + s6 * sm_w6) % sm.R
            return ((fl + smv - gl) % sm.R) if side == 0 else ((gl - fl - smv) % sm.R)
    return None


def main():
    ap = argparse.ArgumentParser(description="Enrich MNT4-126 STNFS log table with missing ideals")
    ap.add_argument("--table", type=Path, default=ROOT / "runner" / "tables" / "mnt4_126_fb_logs.bin")
    ap.add_argument("--min-p", type=int, default=1 << 23)
    ap.add_argument("--max-p", type=int, default=1 << 27)
    ap.add_argument("--side", choices=("both", "0", "1"), default="both")
    ap.add_argument("--threads", type=int, default=max(2, (os.cpu_count() or 8) - 2))
    ap.add_argument("--max-ideals", type=int, default=0, help="Stop after adding N ideals (0 = unlimited)")
    ap.add_argument("--nice", type=int, default=15)
    a = ap.parse_args()

    try:
        os.nice(a.nice)
    except OSError:
        pass

    logs, sm_w2, sm_w6 = sm.load_table(a.table)
    lib = sm.load_sieve_lib(use_metal=False)
    extra_path = a.table.with_suffix(".extra.bin")
    print(
        f"[enrich] starting sweep [{a.min_p:,}, {a.max_p:,}] side={a.side} threads={a.threads} -> {extra_path}",
        flush=True,
    )
    t0 = time.time()
    tried = 0
    added = 0
    with open(extra_path, "ab") as ef:
        for rk in iter_missing_ideals(a.min_p, a.max_p, a.side, logs):
            tried += 1
            val = try_direct_solve(rk, logs, sm_w2, sm_w6, lib, a.threads)
            if val is not None:
                logs[rk] = val
                sd, ell, rw, rr = rk
                ef.write(struct.pack("<4B3I2Q", sd, 0, 0, 0, ell, rw, rr, val & ((1 << 64) - 1), val >> 64))
                added += 1
                if added % 25 == 0:
                    ef.flush()
                    el = time.time() - t0
                    print(
                        f"[enrich] +{added:,} ideals ({added / el:.1f}/s, tried={tried:,}, hit={100*added/tried:.1f}%, cur_p={ell:,}, total={len(logs):,})",
                        flush=True,
                    )
                if a.max_ideals and added >= a.max_ideals:
                    break
        ef.flush()
    el = time.time() - t0
    print(f"[enrich] done: +{added:,} ideals in {el:.1f}s ({added / max(el, 1e-6):.1f}/s, total={len(logs):,})", flush=True)


if __name__ == "__main__":
    main()
