#!/usr/bin/env python3
"""Incremental MNT4-126 STNFS table enricher (clean-room MIT, zero linear algebra).

Supports two modes:
  --mode harvest  (default, ~50-100x faster):
      Sweeps small-norm 4D lattices (I_4 and known small special-q lattices from the
      existing table) with mnt4_filter_5b_batch (uncapped hits) and resolves every
      1-missing-ideal relation directly plus 2-missing-ideal relations via a BFS
      snowball queue. Every 0-missing relation and redundant snowball edge is checked
      modulo R as a continuous online algebraic invariant.
  --mode targeted:
      Iterates missing C4-canonical ideals in [min_p, max_p] and searches each
      ideal's own 4D special-q lattice for a direct 0-child relation.

The original base table (mnt4_126_fb_logs.bin) is never modified, keeping its SHA-256
intact. Verified 32-byte records (<4B3I2Q>) are appended to <table_stem>.extra.bin,
which solve_mnt4.py automatically loads if present.

Usage:
  python3 solvers/mnt4_126/enrich_table.py --mode harvest --threads 6 --nice 15
  python3 solvers/mnt4_126/enrich_table.py --mode targeted --min-p 8388608 --max-p 134217728
"""
import argparse
from collections import defaultdict, deque
import ctypes
import math
import os
import queue
import struct
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import solve_mnt4 as sm  # noqa: E402

MAX_STORABLE_ELL = (1 << 32) - 1


def iter_missing_ideals(min_p: int, max_p: int, side_filter: str, logs: dict):
    """Yield missing C4-canonical ideals (side, ell, rw, rr) in [min_p, max_p]."""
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


def try_direct_solve(rk, logs, sm_w2, sm_w6, lib, nthreads, big_box=False, logs_lock=None):
    """Attempt a direct 0-child 4D sieve solve for rk against current logs."""
    side, q, wq, rq = rk
    mult = 256.0 if (side == 1 and q < (1 << 32)) else 16.0
    B_flat = (ctypes.c_int64 * 16)()
    if hasattr(lib, "mnt4_lll_4d_q") and lib.mnt4_lll_4d_q(
        ctypes.c_uint64(q), ctypes.c_uint64(wq), ctypes.c_uint64(rq), ctypes.c_double(mult), B_flat
    ) == 1:
        pass
    else:
        B = sm.lll_4d_q(q, wq, rq, mult=mult)
        B_flat = (ctypes.c_int64 * 16)(*[B[i][j] for i in range(4) for j in range(4)])
    if big_box:
        H0, H1, H2, H3, tg, tf, max_out = 96, 48, 48, 32, 42, (6 if side == 1 else 8), 4096
    else:
        H0, H1, H2, H3, tg, tf, max_out = 64, 32, 32, 24, 38, (6 if side == 1 else 8), 2048
    out_buf = (ctypes.c_int64 * (4 * max_out))()
    nc = lib.mnt4_sieve_4d(B_flat, H0, H1, H2, H3, tg, tf, max_out, nthreads, out_buf)
    if nc == 0:
        return None
    filt_buf = (ctypes.c_int64 * (4 * nc))()
    lim = 1 << 28
    if hasattr(lib, "mnt4_filter_5b_batch"):
        nf_ok = lib.mnt4_filter_5b_batch(
            out_buf, nc, side, ctypes.c_uint64(q), ctypes.c_uint64(lim), ctypes.c_uint64(lim),
            12000, 16, nthreads, filt_buf,
        )
    else:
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
        if logs_lock is not None:
            with logs_lock:
                if not all(k in logs for k, _, _ in g_id + f_id):
                    continue
                gl = sum(exp * sm.W4_POW[jp] * logs[k] for k, jp, exp in g_id) % sm.R
                fl = sum(exp * sm.W4_POW[jp] * logs[k] for k, jp, exp in f_id) % sm.R
        else:
            if not all(k in logs for k, _, _ in g_id + f_id):
                continue
            gl = sum(exp * sm.W4_POW[jp] * logs[k] for k, jp, exp in g_id) % sm.R
            fl = sum(exp * sm.W4_POW[jp] * logs[k] for k, jp, exp in f_id) % sm.R
        s2, s6 = sm.sm_lf_26(c0, c1, d0, d1)
        smv = (s2 * sm_w2 + s6 * sm_w6) % sm.R
        return ((fl + smv - gl) % sm.R) if side == 0 else ((gl - fl - smv) % sm.R)
    return None


def _write_record(ef, rk, val: int):
    sd, ell, rw, rr = rk
    ef.write(struct.pack("<4B3I2Q", sd, 0, 0, 0, ell, rw, rr, val & ((1 << 64) - 1), val >> 64))


def _record_and_cascade(rk, val: int, logs: dict, pending: dict, ef, stats: dict, max_ideals: int):
    """Store rk -> val, persist to .extra.bin, and BFS-cascade into 2-missing pending edges."""
    if rk in logs or rk[1] > MAX_STORABLE_ELL:
        return 0
    q = deque([(rk, val, False)])
    newly = 0
    while q:
        cur_k, cur_v, from_cascade = q.popleft()
        if cur_k in logs:
            if logs[cur_k] != cur_v:
                raise RuntimeError(f"Algebraic mismatch on {cur_k}: {logs[cur_k]:#x} != {cur_v:#x}")
            continue
        logs[cur_k] = cur_v
        _write_record(ef, cur_k, cur_v)
        newly += 1
        stats["added"] += 1
        if from_cascade:
            stats["cascaded"] += 1
        if cur_k[1] > stats["max_ell"]:
            stats["max_ell"] = cur_k[1]
        edges = pending.pop(cur_k, None)
        if edges:
            for other_k, c_self, c_other, rhs in edges:
                rem = (rhs - c_self * cur_v) % sm.R
                other_v = (rem * pow(c_other, -1, sm.R)) % sm.R
                if other_k in logs:
                    if logs[other_k] != other_v:
                        raise RuntimeError(
                            f"Snowball consistency mismatch on {other_k}: {logs[other_k]:#x} != {other_v:#x}"
                        )
                    stats["checked"] += 1
                elif other_k[1] <= MAX_STORABLE_ELL:
                    q.append((other_k, other_v, True))
        if max_ideals and stats["added"] >= max_ideals:
            break
    return newly


def _process_harvest_batch(B, box, thresh_g, thresh_f, side, q, lim, rho_steps, max_out,
                           logs, sm_w2, sm_w6, lib, nthreads, pending, max_pending, ef, stats, max_ideals):
    """Sieve one 4D lattice, filter all smooth relations, and harvest 1- and 2-missing ideals."""
    H0, H1, H2, H3 = box
    B_flat = (ctypes.c_int64 * 16)(*[B[i][j] for i in range(4) for j in range(4)])
    out_buf = (ctypes.c_int64 * (4 * max_out))()
    nc = lib.mnt4_sieve_4d(B_flat, H0, H1, H2, H3, thresh_g, thresh_f, max_out, nthreads, out_buf)
    if nc == 0:
        return 0
    filt_buf = (ctypes.c_int64 * (4 * nc))()
    nf_ok = lib.mnt4_filter_5b_batch(
        out_buf, nc, side, ctypes.c_uint64(q), ctypes.c_uint64(lim), ctypes.c_uint64(lim),
        rho_steps, 0, nthreads, filt_buf,
    )
    stats["sieved"] += nc
    stats["smooth"] += nf_ok
    added_here = 0
    for idx in range(nf_ok):
        c0, c1, d0, d1 = filt_buf[idx*4], filt_buf[idx*4+1], filt_buf[idx*4+2], filt_buf[idx*4+3]
        ng, nf = sm.eval_norms(c0, c1, d0, d1)
        f_id = sm.factor_ideals(c0, c1, d0, d1, 1, nf, lim, lib=lib, rho_steps=rho_steps)
        if f_id is None:
            continue
        g_id = sm.factor_ideals(c0, c1, d0, d1, 0, ng, lim, lib=lib, rho_steps=rho_steps)
        if g_id is None:
            continue
        coeffs = {}
        for k, jp, exp in g_id:
            coeffs[k] = (coeffs.get(k, 0) + exp * sm.W4_POW[jp]) % sm.R
        for k, jp, exp in f_id:
            coeffs[k] = (coeffs.get(k, 0) - exp * sm.W4_POW[jp]) % sm.R
        s2, s6 = sm.sm_lf_26(c0, c1, d0, d1)
        rhs = (s2 * sm_w2 + s6 * sm_w6) % sm.R
        missing = []
        for k, c in coeffs.items():
            if c == 0:
                continue
            v = logs.get(k)
            if v is not None:
                rhs = (rhs - c * v) % sm.R
            else:
                missing.append((k, c))
        nm = len(missing)
        if nm == 0:
            if rhs != 0:
                raise RuntimeError(f"0-missing relation check failed at {(c0, c1, d0, d1)}: rhs={rhs:#x}")
            stats["checked"] += 1
        elif nm == 1:
            k0, c0_coef = missing[0]
            if k0[1] <= MAX_STORABLE_ELL:
                val = (rhs * pow(c0_coef, -1, sm.R)) % sm.R
                added_here += _record_and_cascade(k0, val, logs, pending, ef, stats, max_ideals)
                if max_ideals and stats["added"] >= max_ideals:
                    break
        elif nm == 2 and stats["pending_edges"] < max_pending:
            (k0, c0_coef), (k1, c1_coef) = missing
            if k0[1] <= MAX_STORABLE_ELL and k1[1] <= MAX_STORABLE_ELL:
                pending[k0].append((k1, c0_coef, c1_coef, rhs))
                pending[k1].append((k0, c1_coef, c0_coef, rhs))
                stats["pending_edges"] += 1
    return added_here


def run_harvest(a, logs, sm_w2, sm_w6, lib, extra_path: Path):
    """High-throughput relation harvester + 2-missing snowball solver."""
    if not hasattr(lib, "mnt4_filter_5b_batch"):
        raise RuntimeError("libsieve_mnt4 is missing mnt4_filter_5b_batch; rebuild with make -C solvers/mnt4_126")
    lim = min(a.lim, MAX_STORABLE_ELL)
    pending = defaultdict(list)
    stats = {"added": 0, "cascaded": 0, "checked": 0, "sieved": 0, "smooth": 0, "pending_edges": 0, "max_ell": 0}
    t0 = time.time()
    last_log = t0

    # Collect known small ideals from the loaded table to sweep as fresh small-norm lattices
    h_side = int(a.harvest_side)
    known_q = sorted(
        (rk for rk in logs.keys() if rk[0] == h_side and a.start_q <= rk[1] <= a.max_q),
        key=lambda rk: rk[1],
    )
    print(
        f"[harvest] starting: side={h_side} lim={lim:,} threads={a.threads} known_q={len(known_q):,} "
        f"(q in [{a.start_q:,}, {a.max_q:,}]) -> {extra_path}",
        flush=True,
    )

    with open(extra_path, "ab") as ef:
        # Phase 0: I_4 skewed box (smallest norms in the entire number field)
        if a.start_q <= 1:
            I4 = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
            _process_harvest_batch(
                I4, (512, 128, 12, 12), 34, 6, 0, 1, lim, 6000, 65536,
                logs, sm_w2, sm_w6, lib, a.threads, pending, a.max_pending, ef, stats, a.max_ideals,
            )
            ef.flush()
            el = time.time() - t0
            print(
                f"[harvest] I_4 box done in {el:.1f}s: +{stats['added']:,} ideals "
                f"(cascade={stats['cascaded']:,}, smooth={stats['smooth']:,}, "
                f"checked={stats['checked']:,}, pending={len(pending):,}, total={len(logs):,})",
                flush=True,
            )

        # Phase 1: pipelined GPU sieve + CPU filter/cascade over known small special-q lattices
        mult = 256.0 if h_side == 1 else 16.0
        tg, tf = (38, 0) if h_side == 1 else (40, 6)
        H0, H1, H2, H3 = 96, 48, 32, 24
        max_out = 8192
        rho_steps = 6000
        q_pipe = queue.Queue(maxsize=2)
        stop_ev = threading.Event()

        def _sieve_producer():
            try:
                for qi, rk in enumerate(known_q, 1):
                    if stop_ev.is_set():
                        break
                    side, q, wq, rq = rk
                    B_flat = (ctypes.c_int64 * 16)()
                    if hasattr(lib, "mnt4_lll_4d_q") and lib.mnt4_lll_4d_q(
                        ctypes.c_uint64(q), ctypes.c_uint64(wq), ctypes.c_uint64(rq), ctypes.c_double(mult), B_flat
                    ) == 1:
                        pass
                    else:
                        B = sm.lll_4d_q(q, wq, rq, mult=mult)
                        B_flat = (ctypes.c_int64 * 16)(*[B[i][j] for i in range(4) for j in range(4)])
                    out_buf = (ctypes.c_int64 * (4 * max_out))()
                    nc = lib.mnt4_sieve_4d(B_flat, H0, H1, H2, H3, tg, tf, max_out, a.threads, out_buf)
                    q_pipe.put((qi, side, q, out_buf, nc))
            finally:
                q_pipe.put(None)

        prod_thr = threading.Thread(target=_sieve_producer, daemon=True)
        prod_thr.start()
        try:
            while True:
                item = q_pipe.get()
                if item is None:
                    break
                qi, side, q, out_buf, nc = item
                if nc > 0:
                    filt_buf = (ctypes.c_int64 * (4 * nc))()
                    nf_ok = lib.mnt4_filter_5b_batch(
                        out_buf, nc, side, ctypes.c_uint64(q), ctypes.c_uint64(lim), ctypes.c_uint64(lim),
                        rho_steps, 0, a.threads, filt_buf,
                    )
                    stats["sieved"] += nc
                    stats["smooth"] += nf_ok
                    for idx in range(nf_ok):
                        c0, c1, d0, d1 = filt_buf[idx*4], filt_buf[idx*4+1], filt_buf[idx*4+2], filt_buf[idx*4+3]
                        ng, nf = sm.eval_norms(c0, c1, d0, d1)
                        f_id = sm.factor_ideals(c0, c1, d0, d1, 1, nf, lim, lib=lib, rho_steps=rho_steps)
                        if f_id is None:
                            continue
                        g_id = sm.factor_ideals(c0, c1, d0, d1, 0, ng, lim, lib=lib, rho_steps=rho_steps)
                        if g_id is None:
                            continue
                        coeffs = {}
                        for k, jp, exp in g_id:
                            coeffs[k] = (coeffs.get(k, 0) + exp * sm.W4_POW[jp]) % sm.R
                        for k, jp, exp in f_id:
                            coeffs[k] = (coeffs.get(k, 0) - exp * sm.W4_POW[jp]) % sm.R
                        s2, s6 = sm.sm_lf_26(c0, c1, d0, d1)
                        rhs = (s2 * sm_w2 + s6 * sm_w6) % sm.R
                        missing = []
                        for k, c in coeffs.items():
                            if c == 0:
                                continue
                            v = logs.get(k)
                            if v is not None:
                                rhs = (rhs - c * v) % sm.R
                            else:
                                missing.append((k, c))
                        nm = len(missing)
                        if nm == 0:
                            if rhs != 0:
                                raise RuntimeError(f"0-missing relation check failed at {(c0, c1, d0, d1)}: rhs={rhs:#x}")
                            stats["checked"] += 1
                        elif nm == 1:
                            k0, c0_coef = missing[0]
                            if k0[1] <= MAX_STORABLE_ELL:
                                val = (rhs * pow(c0_coef, -1, sm.R)) % sm.R
                                _record_and_cascade(k0, val, logs, pending, ef, stats, a.max_ideals)
                                if a.max_ideals and stats["added"] >= a.max_ideals:
                                    break
                        elif nm == 2 and stats["pending_edges"] < a.max_pending:
                            (k0, c0_coef), (k1, c1_coef) = missing
                            if k0[1] <= MAX_STORABLE_ELL and k1[1] <= MAX_STORABLE_ELL:
                                pending[k0].append((k1, c0_coef, c1_coef, rhs))
                                pending[k1].append((k0, c1_coef, c0_coef, rhs))
                                stats["pending_edges"] += 1
                if a.max_ideals and stats["added"] >= a.max_ideals:
                    stop_ev.set()
                    break
                now = time.time()
                if qi % 10 == 0 or now - last_log >= 15.0:
                    ef.flush()
                    last_log = now
                    el = now - t0
                    print(
                        f"[harvest] q#{qi:,} (q={q:,}): +{stats['added']:,} ideals ({stats['added']/el:.1f}/s, "
                        f"cascade={stats['cascaded']:,}, smooth={stats['smooth']:,}, checked={stats['checked']:,}, "
                        f"pending_keys={len(pending):,}, total={len(logs):,})",
                        flush=True,
                    )
        finally:
            stop_ev.set()
            prod_thr.join(timeout=5.0)
        ef.flush()

    el = time.time() - t0
    print(
        f"[harvest] done: +{stats['added']:,} ideals in {el:.1f}s ({stats['added']/max(el, 1e-6):.1f}/s, "
        f"cascade={stats['cascaded']:,}, checked={stats['checked']:,}, total={len(logs):,})",
        flush=True,
    )


def run_targeted(a, logs, sm_w2, sm_w6, lib, extra_path: Path):
    """Targeted sweep over missing ideals in [min_p, max_p] (multi-worker GPU+CPU)."""
    has_cuda = hasattr(lib, "mnt4_cuda_sieve4d_available") and lib.mnt4_cuda_sieve4d_available() == 1
    big_box = bool(a.big_box or has_cuda)
    n_workers = max(1, a.workers)
    thr_per = max(2, a.threads // n_workers)
    print(
        f"[enrich] starting targeted sweep [{a.min_p:,}, {a.max_p:,}] side={a.side} "
        f"workers={n_workers}x{thr_per}t big_box={big_box} -> {extra_path}",
        flush=True,
    )
    t0 = time.time()
    state = {"tried": 0, "added": 0, "last_p": a.min_p}
    lock = threading.Lock()
    stop_ev = threading.Event()
    work_q = queue.Queue(maxsize=n_workers * 8)

    with open(extra_path, "ab") as ef:
        def _worker():
            while True:
                rk = work_q.get()
                if rk is None:
                    break
                if stop_ev.is_set():
                    continue
                val = try_direct_solve(rk, logs, sm_w2, sm_w6, lib, thr_per, big_box=big_box, logs_lock=lock)
                with lock:
                    state["tried"] += 1
                    state["last_p"] = max(state["last_p"], rk[1])
                    if val is not None and rk not in logs:
                        logs[rk] = val
                        _write_record(ef, rk, val)
                        state["added"] += 1
                        if state["added"] % 50 == 0:
                            ef.flush()
                            el = time.time() - t0
                            print(
                                f"[enrich] +{state['added']:,} ideals ({state['added']/el:.1f}/s, "
                                f"tried={state['tried']:,}, hit={100*state['added']/state['tried']:.1f}%, "
                                f"cur_p={state['last_p']:,}, total={len(logs):,})",
                                flush=True,
                            )
                        if a.max_ideals and state["added"] >= a.max_ideals:
                            stop_ev.set()

        threads = [threading.Thread(target=_worker, daemon=True) for _ in range(n_workers)]
        for th in threads:
            th.start()
        with lock:
            initial_known = set(logs.keys())
        try:
            for rk in iter_missing_ideals(a.min_p, a.max_p, a.side, initial_known):
                while not stop_ev.is_set():
                    try:
                        work_q.put(rk, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                if stop_ev.is_set():
                    break
        finally:
            stop_ev.set()
            for _ in threads:
                while True:
                    try:
                        work_q.put(None, timeout=0.1)
                        break
                    except queue.Full:
                        try:
                            work_q.get_nowait()
                        except queue.Empty:
                            pass
            for th in threads:
                th.join()
        ef.flush()
    el = time.time() - t0
    print(
        f"[enrich] done: +{state['added']:,} ideals in {el:.1f}s "
        f"({state['added'] / max(el, 1e-6):.1f}/s, total={len(logs):,})",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description="Enrich MNT4-126 STNFS log table with missing ideals")
    ap.add_argument("--mode", choices=("harvest", "targeted"), default="harvest")
    ap.add_argument("--table", type=Path, default=ROOT / "runner" / "tables" / "mnt4_126_fb_logs.bin")
    ap.add_argument("--lim", type=int, default=1 << 30, help="Max prime bound for harvested ideals (harvest mode)")
    ap.add_argument("--harvest-side", choices=("0", "1"), default="1", help="Known special-q side to sweep in harvest mode")
    ap.add_argument("--start-q", type=int, default=0, help="Min known special-q to sweep (0 includes I_4 box)")
    ap.add_argument("--max-q", type=int, default=1 << 23, help="Max known special-q to sweep (harvest mode)")
    ap.add_argument("--max-pending", type=int, default=400_000, help="Max 2-missing relations cached for snowball")
    ap.add_argument("--min-p", type=int, default=1 << 23, help="Min prime (targeted mode)")
    ap.add_argument("--max-p", type=int, default=1 << 27, help="Max prime (targeted mode)")
    ap.add_argument("--side", choices=("both", "0", "1"), default="both", help="Ideal side (targeted mode)")
    ap.add_argument("--threads", type=int, default=max(2, (os.cpu_count() or 8) - 2))
    ap.add_argument("--workers", type=int, default=4, help="Concurrent worker threads (targeted mode)")
    ap.add_argument("--big-box", action="store_true", help="Use wider (96,48,48,32) box in targeted mode")
    ap.add_argument("--metal", action="store_true", help="Use Apple Metal GPU 4D sieve (when available)")
    ap.add_argument("--max-ideals", type=int, default=0, help="Stop after adding N ideals (0 = unlimited)")
    ap.add_argument("--nice", type=int, default=15)
    a = ap.parse_args()

    try:
        os.nice(a.nice)
    except OSError:
        pass

    logs, sm_w2, sm_w6 = sm.load_table(a.table)
    lib = sm.load_sieve_lib(use_metal=a.metal)
    extra_path = a.table.with_suffix(".extra.bin")
    if a.mode == "harvest":
        run_harvest(a, logs, sm_w2, sm_w6, lib, extra_path)
    else:
        run_targeted(a, logs, sm_w2, sm_w6, lib, extra_path)


if __name__ == "__main__":
    main()
