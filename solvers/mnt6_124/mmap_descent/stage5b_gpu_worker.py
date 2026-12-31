#!/usr/bin/env python3
"""Persistent GPU worker for cluster-distributed MNT6-124 Stage 5b descent.

Loads the descent shared library and mnt6_raullen_fb.bin ONCE into memory/VRAM,
then serves JSON-lines commands over stdin/stdout with millisecond dispatch latency.
"""
import argparse
import ctypes
import json
import os
import signal
import socket
import sys
import time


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
        libc.prctl(1, signal.SIGKILL, 0, 0, 0)  # PR_SET_PDEATHSIG
    except Exception:
        pass


def _redirect_stdout_to_stderr():
    """Keep JSON-lines protocol on a private dup of stdout so C/CUDA printf goes to stderr."""
    if sys.stdout is None or sys.stdout.closed:
        raise RuntimeError("stdout is closed")
    sys.stdout.flush()
    # Ensure fd 2 is open before dup(1); otherwise dup(1) would allocate fd 2 and dup2(2, 1)
    # would point stdout/stderr back at the JSON protocol stream.
    try:
        os.fstat(2)
    except OSError:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        if devnull_fd != 2:
            os.dup2(devnull_fd, 2)
            os.close(devnull_fd)
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    return os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)


def load_lib(so_path: str, fb_path: str):
    lib = ctypes.CDLL(so_path)
    lib.mnt6_fb_open.argtypes = [ctypes.c_char_p]
    lib.mnt6_fb_open.restype = ctypes.c_int
    lib.mnt6_fb_close.argtypes = []
    lib.mnt6_fb_close.restype = None
    lib.mnt6_fb_add_extra.argtypes = [ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
    lib.mnt6_fb_add_extra.restype = None
    lib.mnt6_fb_clear_extra.argtypes = []
    lib.mnt6_fb_clear_extra.restype = None
    lib.mnt6_stage5b_search.argtypes = [
        ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.mnt6_stage5b_search.restype = ctypes.c_int

    has_cuda = False
    if not os.environ.get("MNT6_NO_CUDA") and hasattr(lib, "mnt6_cuda_available"):
        lib.mnt6_cuda_available.argtypes = []
        lib.mnt6_cuda_available.restype = ctypes.c_int
        has_cuda = bool(lib.mnt6_cuda_available())

    rc = lib.mnt6_fb_open(fb_path.encode())
    if rc != 0:
        raise RuntimeError(f"mnt6_fb_open({fb_path}) failed rc={rc}")
    return lib, has_cuda


def main():
    _set_pdeathsig()
    proto_out = _redirect_stdout_to_stderr()

    def emit(obj):
        proto_out.write(json.dumps(obj) + "\n")
        proto_out.flush()

    ap = argparse.ArgumentParser()
    ap.add_argument("--so", type=str, required=True)
    ap.add_argument("--table", type=str, required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--name", type=str, default=socket.gethostname())
    args = ap.parse_args()

    t0 = time.perf_counter()
    try:
        lib, has_cuda = load_lib(args.so, args.table)
    except Exception as exc:
        emit({"type": "error", "host": args.name, "error": str(exc)})
        proto_out.close()
        sys.exit(2)

    init_ms = (time.perf_counter() - t0) * 1000.0
    emit({
        "type": "ready",
        "host": args.name,
        "has_cuda": has_cuda,
        "threads": args.threads,
        "init_ms": round(init_ms, 1),
    })

    try:
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except Exception as exc:
                emit({"ok": False, "id": None, "error": f"bad_json: {exc}"})
                continue
            if not isinstance(msg, dict):
                emit({"ok": False, "id": None, "error": f"expected_json_object: {type(msg).__name__}"})
                continue

            cmd = msg.get("cmd")
            req_id = msg.get("id", 0)
            if cmd == "quit":
                emit({"ok": True, "id": req_id, "bye": True})
                break
            elif cmd == "ping":
                emit({"ok": True, "id": req_id, "pong": True, "has_cuda": has_cuda})
            elif cmd == "add_extra":
                try:
                    for item in msg.get("items", ()):
                        side, ell, wl, rl = int(item[0]), int(item[1]), int(item[2]), int(item[3])
                        if 0 < ell < (1 << 64):
                            lib.mnt6_fb_add_extra(side, ell, wl, rl)
                    emit({"ok": True, "id": req_id})
                except Exception as exc:
                    emit({"ok": False, "id": req_id, "error": str(exc)})
            elif cmd == "clear_extra":
                try:
                    lib.mnt6_fb_clear_extra()
                    emit({"ok": True, "id": req_id})
                except Exception as exc:
                    emit({"ok": False, "id": req_id, "error": str(exc)})
            elif cmd == "search":
                try:
                    q_side = int(msg["q_side"])
                    q = int(msg["q"])
                    basis6 = msg["basis6"]
                    H = msg["H"]
                    tg = int(msg["tg"])
                    tf = int(msg["tf"])
                    max_p_g = int(msg["max_p_g"])
                    max_p_f = int(msg["max_p_f"])
                    max_miss = int(msg["max_miss"])
                    max_cands = int(msg.get("max_cands", 12))
                    if max_cands <= 0:
                        raise ValueError(f"max_cands must be > 0, got {max_cands}")
                    n_threads = max(1, min(int(msg.get("n_threads", args.threads)), max(1, args.threads)))
                    max_ms = int(msg.get("max_ms", 15000))

                    if not (isinstance(basis6, list) and len(basis6) == 6 and all(isinstance(r, list) and len(r) == 6 for r in basis6)):
                        raise ValueError("basis6 must be a 6x6 list")
                    if not (isinstance(H, list) and len(H) == 6):
                        raise ValueError("H must be a length-6 list")
                    b_arr = (ctypes.c_int64 * 36)(*[int(x) for row in basis6 for x in row])
                    h_arr = (ctypes.c_int * 6)(*[int(x) for x in H])
                    extra_items = [
                        (int(item[0]), int(item[1]), int(item[2]), int(item[3]))
                        for item in msg.get("extra", ())
                    ]
                    for side, ell, wl, rl in extra_items:
                        if 0 < ell < (1 << 64):
                            lib.mnt6_fb_add_extra(side, ell, wl, rl)
                    out_ab = (ctypes.c_int64 * (max_cands * 6))()
                    out_nm = (ctypes.c_int * max_cands)()
                    out_mm = (ctypes.c_uint64 * max_cands)()

                    ts = time.perf_counter()
                    n_ret = lib.mnt6_stage5b_search(
                        q_side, q & 0xFFFFFFFFFFFFFFFF, q >> 64,
                        b_arr, h_arr,
                        tg, tf, max_p_g, max_p_f,
                        max_miss, max_cands, n_threads, max_ms,
                        out_ab, out_nm, out_mm,
                    )
                    dt = time.perf_counter() - ts
                    if int(n_ret) < 0:
                        emit({"ok": False, "id": req_id, "error": f"search_rc={int(n_ret)}"})
                        continue

                    cands = []
                    for i in range(min(max_cands, max(0, int(n_ret)))):
                        a = [int(out_ab[6 * i + 0]), int(out_ab[6 * i + 1]), int(out_ab[6 * i + 2])]
                        b = [int(out_ab[6 * i + 3]), int(out_ab[6 * i + 4]), int(out_ab[6 * i + 5])]
                        cands.append([a, b, int(out_nm[i]), int(out_mm[i])])

                    emit({
                        "ok": True,
                        "id": req_id,
                        "host": args.name,
                        "dt": round(dt, 4),
                        "cands": cands,
                    })
                except Exception as exc:
                    emit({"ok": False, "id": req_id, "error": str(exc)})
            else:
                emit({"ok": False, "id": req_id, "error": f"unknown_cmd: {cmd}"})
    finally:
        lib.mnt6_fb_close()
        proto_out.close()


if __name__ == "__main__":
    main()
