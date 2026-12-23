#!/usr/bin/env python3
"""Persistent GPU worker for cluster-distributed MNT6-124 Stage 5b descent.

Loads the descent shared library and mnt6_raullen_fb.bin ONCE into memory/VRAM,
then serves JSON-lines commands over stdin/stdout with millisecond dispatch latency.
"""
import argparse
import ctypes
import json
import os
import socket
import sys
import time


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
        print(json.dumps({"type": "error", "host": args.name, "error": str(exc)}), flush=True)
        sys.exit(2)

    init_ms = (time.perf_counter() - t0) * 1000.0
    print(json.dumps({
        "type": "ready",
        "host": args.name,
        "has_cuda": has_cuda,
        "threads": args.threads,
        "init_ms": round(init_ms, 1),
    }), flush=True)

    try:
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except Exception as exc:
                print(json.dumps({"ok": False, "error": f"bad_json: {exc}"}), flush=True)
                continue

            cmd = msg.get("cmd")
            if cmd == "quit":
                print(json.dumps({"ok": True, "bye": True}), flush=True)
                break
            elif cmd == "ping":
                print(json.dumps({"ok": True, "pong": True, "has_cuda": has_cuda}), flush=True)
            elif cmd == "add_extra":
                for item in msg.get("items", ()):
                    side, ell, wl, rl = int(item[0]), int(item[1]), int(item[2]), int(item[3])
                    if ell < (1 << 64):
                        lib.mnt6_fb_add_extra(side, ell, wl, rl)
                print(json.dumps({"ok": True}), flush=True)
            elif cmd == "clear_extra":
                lib.mnt6_fb_clear_extra()
                print(json.dumps({"ok": True}), flush=True)
            elif cmd == "search":
                req_id = msg.get("id", 0)
                for item in msg.get("extra", ()):
                    side, ell, wl, rl = int(item[0]), int(item[1]), int(item[2]), int(item[3])
                    if ell < (1 << 64):
                        lib.mnt6_fb_add_extra(side, ell, wl, rl)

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
                n_threads = min(int(msg.get("n_threads", args.threads)), args.threads)
                max_ms = int(msg.get("max_ms", 15000))

                b_arr = (ctypes.c_int64 * 36)(*[int(x) for row in basis6 for x in row])
                h_arr = (ctypes.c_int * 6)(*[int(x) for x in H])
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

                cands = []
                for i in range(max(0, int(n_ret))):
                    a = [int(out_ab[6 * i + 0]), int(out_ab[6 * i + 1]), int(out_ab[6 * i + 2])]
                    b = [int(out_ab[6 * i + 3]), int(out_ab[6 * i + 4]), int(out_ab[6 * i + 5])]
                    cands.append([a, b, int(out_nm[i]), int(out_mm[i])])

                print(json.dumps({
                    "ok": True,
                    "id": req_id,
                    "host": args.name,
                    "dt": round(dt, 4),
                    "cands": cands,
                }), flush=True)
            else:
                print(json.dumps({"ok": False, "error": f"unknown_cmd: {cmd}"}), flush=True)
    finally:
        lib.mnt6_fb_close()


if __name__ == "__main__":
    main()
