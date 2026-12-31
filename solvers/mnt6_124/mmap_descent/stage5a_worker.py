#!/usr/bin/env python3
"""Self-contained CPU-only Stage 5a worker for MNT6-124 cluster search.

Reads one JSON job line from stdin (or CLI args), runs mnt6_stage5a_kf_shortball_batch
rounds under nice -n 10, and streams single-line JSON events to stdout.
Exits immediately on SIGTERM/SIGINT/SIGHUP or stdin EOF (no orphan processes).
"""
import argparse
import ctypes
import json
import os
import random
import signal
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mnt6_algebra as m6

P = m6.P
R = m6.R
M_MOD = m6.M_PARAM % P


def _set_pdeathsig():
    """Ensure kernel sends SIGKILL if parent (e.g. sshd) dies."""
    if sys.platform != "linux":
        return
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl.argtypes = [
            ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong,
        ]
        libc.prctl.restype = ctypes.c_int
        PR_SET_PDEATHSIG = 1
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
    except Exception:
        pass


def _watch_stdin_eof():
    """If coordinator closes stdin pipe, immediately terminate C++ worker threads."""
    try:
        while True:
            chunk = os.read(0, 64)
            if not chunk:
                os._exit(0)
    except Exception:
        os._exit(0)


def kf_torus_lattice_12d(z):
    z0, z1 = z
    denom = ((z0[0] + 1) % P, z0[1], z0[2])
    t = m6.fp3_mul(z1, m6.fp3_inv(denom))
    B = []
    for j in range(3):
        ej = [1 if i == j else 0 for i in range(3)]
        tw = m6.fp3_mul(t, tuple(ej))
        B.append(ej + list(tw) + [0, 0, 0, 0, 0, 0])
    for j in range(3):
        row = [0] * 12
        row[3 + j] = P
        B.append(row)
    for j in range(3):
        ej = [1 if i == j else 0 for i in range(3)]
        mtw = tuple((M_MOD * c) % P for c in m6.fp3_mul(t, tuple(ej)))
        B.append([0, 0, 0] + list(mtw) + ej + [0, 0, 0])
    neg_m = (-M_MOD) % P
    for j in range(3):
        row = [0] * 12
        row[3 + j] = neg_m
        row[9 + j] = 1
        B.append(row)
    return B


def verify_kf_torus(uv, z):
    u0 = tuple(x % P for x in uv[0:3])
    u1 = tuple(x % P for x in uv[3:6])
    u2 = tuple(x % P for x in uv[6:9])
    u3 = tuple(x % P for x in uv[9:12])
    a = tuple((u0[i] + M_MOD * u2[i]) % P for i in range(3))
    b = tuple((u1[i] + M_MOD * u3[i]) % P for i in range(3))
    num = (a, b)
    den = (a, tuple((-x) % P for x in b))
    return m6.fp6_mul(num, m6.fp6_inv(den)) == z


def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def main():
    _set_pdeathsig()
    # Keep default SIGTERM/SIGHUP/SIGINT so kernel kills C++ threads instantly
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGHUP, signal.SIG_DFL)
    try:
        os.nice(10)
    except OSError:
        pass

    ext = ".dylib" if sys.platform == "darwin" else ".so"
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.uname().nodename)
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--so", default=str(HERE / f"libdescent_mnt6_cpu{ext}"))
    args = ap.parse_args()

    # Read single JSON job line from stdin BEFORE starting EOF watcher
    job_line = sys.stdin.readline()
    if not job_line:
        return
    job = json.loads(job_line)

    threading.Thread(target=_watch_stdin_eof, daemon=True).start()

    target_gt = (tuple(int(x) for x in job["target_gt"][0]), tuple(int(x) for x in job["target_gt"][1]))
    t_g = (tuple(int(x) for x in job["t_g"][0]), tuple(int(x) for x in job["t_g"][1]))
    max_p_bits = int(job.get("max_p_bits", 70))
    cof_lim_bits = int(job.get("cof_lim_bits", 345))
    ecm_B1 = int(job.get("ecm_B1", 8000))
    ecm_curves = int(job.get("ecm_curves", 6))
    n_threads = max(1, int(job.get("threads", args.threads)))
    batch_size = max(1, int(job.get("batch_size", n_threads)))
    max_rounds = int(job.get("max_rounds", 200))
    seed = int(job.get("seed", 20261220))
    host = job.get("host", args.host)
    excluded = {int(x) for x in job.get("exclude_s", ())}

    lib = ctypes.CDLL(args.so)
    lib.mnt6_stage5a_kf_shortball_batch.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.mnt6_stage5a_kf_shortball_batch.restype = ctypes.c_int

    emit({"type": "ready", "host": host, "threads": n_threads, "batch_size": batch_size})

    rng = random.Random(seed)
    t0 = time.perf_counter()
    out_idx = ctypes.c_int(-1)
    out_u = (ctypes.c_int64 * 12)()
    out_fac = ctypes.create_string_buffer(8192)

    for rnd in range(1, max_rounds + 1):
        s_list = []
        z_list = []
        parts = []
        for _ in range(batch_size):
            s = None
            for _attempt in range(1024):
                cand = rng.randrange(1, R)
                if cand not in excluded:
                    s = cand
                    break
            if s is None:
                emit({"type": "done", "host": host, "rounds": rnd - 1, "elapsed_s": time.perf_counter() - t0})
                return
            z = m6.fp6_mul(target_gt, m6.fp6_pow(t_g, s))
            B = kf_torus_lattice_12d(z)
            s_list.append(s)
            z_list.append(z)
            parts.append(" ".join(str(x) for row in B for x in row))
        bases_str = " ".join(parts).encode()

        rc = lib.mnt6_stage5a_kf_shortball_batch(
            bases_str, batch_size, cof_lim_bits, max_p_bits, ecm_B1, ecm_curves,
            n_threads, ctypes.byref(out_idx), out_u, out_fac, 8192,
        )
        dt = time.perf_counter() - t0
        if rc == 1:
            idx = int(out_idx.value)
            if 0 <= idx < batch_size:
                uv = [int(out_u[i]) for i in range(12)]
                s = s_list[idx]
                z = z_list[idx]
                if verify_kf_torus(uv, z):
                    fac_str = out_fac.value.decode().strip()
                    pe = [[tok.split(":")[0], int(tok.split(":")[1])] for tok in fac_str.split()]
                    emit({
                        "type": "hit",
                        "host": host,
                        "round": rnd,
                        "bases_done": rnd * batch_size,
                        "elapsed_s": dt,
                        "s": str(s),
                        "uv": uv,
                        "pe": pe,
                    })
                    return
        emit({
            "type": "progress",
            "host": host,
            "round": rnd,
            "bases_done": rnd * batch_size,
            "elapsed_s": dt,
        })

    emit({"type": "done", "host": host, "rounds": max_rounds, "elapsed_s": time.perf_counter() - t0})


if __name__ == "__main__":
    main()

