#!/usr/bin/env python3
"""CPU-vs-CUDA parity, M3 correctness, and fast-cancellation smoke tests for MNT4-126."""
import ctypes
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "solvers" / "mnt4_126"))

import solve_mnt4 as m4


def test_cancelable_stage5a(lib):
    if not hasattr(lib, "mnt4_stage5a_gmp_cancelable"):
        print("[SKIP] mnt4_stage5a_gmp_cancelable not built (no GMP)")
        return
    T_pair = m4.find_twist_point()
    gamma = m4.tate_pairing((m4.GX, m4.GY), T_pair)
    h = m4.fp4_pow(gamma, 0x123456789ABCDEF)
    cancel_ev = threading.Event()

    def _trip():
        time.sleep(0.15)
        cancel_ev.set()

    threading.Thread(target=_trip, daemon=True).start()
    t0 = time.time()
    # Use impossibly tight max_p_bits=20 so it would never find a split without cancellation
    res = m4.find_initial_split(h, gamma, lib, max_p_bits=20, nprocs=2, use_metal=False, cancel_ev=cancel_ev)
    dt = time.time() - t0
    assert res is None, f"expected None on cancel, got {res}"
    assert dt < 2.0, f"cancel took too long: {dt:.2f}s"
    print(f"[PASS] mnt4_stage5a_gmp_cancelable aborted in {dt:.2f}s")


def test_cuda_rho128_parity(lib):
    if not hasattr(lib, "mnt4_cuda_rho128_available") or lib.mnt4_cuda_rho128_available() != 1:
        print("[SKIP] CUDA rho128 not available on this host")
        return
    lib.mnt4_cuda_rho128_batch.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.mnt4_cuda_rho128_batch.restype = ctypes.c_int

    primes = [
        1000003, 1000033, 10000019, 10000079,
        1073741827, 1073741831, 4294967311, 4294967357,
        1099511627791, 1099511627807,
    ]
    composites = []
    for i in range(len(primes)):
        for j in range(i + 1, len(primes)):
            n = primes[i] * primes[j]
            if n.bit_length() <= 125:
                composites.append(n)
    cnt = len(composites)
    n_lo = (ctypes.c_uint64 * cnt)(*[n & ((1 << 64) - 1) for n in composites])
    n_hi = (ctypes.c_uint64 * cnt)(*[n >> 64 for n in composites])
    f_lo = (ctypes.c_uint64 * cnt)()
    f_hi = (ctypes.c_uint64 * cnt)()
    ok = (ctypes.c_uint8 * cnt)()

    rc = lib.mnt4_cuda_rho128_batch(n_lo, n_hi, cnt, 500000, f_lo, f_hi, ok)
    assert rc == cnt, f"mnt4_cuda_rho128_batch returned {rc}, expected {cnt}"
    n_factored = 0
    for i, n in enumerate(composites):
        if ok[i]:
            f = int(f_lo[i]) | (int(f_hi[i]) << 64)
            assert 1 < f < n and n % f == 0, f"invalid CUDA factor {f} for {n}"
            n_factored += 1
    assert n_factored >= cnt - 2, f"too few composites factored: {n_factored}/{cnt}"
    print(f"[PASS] CUDA rho128 parity: {n_factored}/{cnt} composites factored and verified")


def test_cuda_sieve4d_parity(lib):
    if not hasattr(lib, "mnt4_cuda_sieve4d_available") or lib.mnt4_cuda_sieve4d_available() != 1:
        print("[SKIP] CUDA sieve4d not available on this host")
        return
    # Special-q on g-side: find a prime q > 2^25 with q == 3 mod 4 where both w^2-w-7 and x^2-X*tau split
    q = 33554467
    wq = rq = None
    while True:
        if q % 4 == 3 and pow(2, q - 1, q) == 1 and pow(3, q - 1, q) == 1 and pow(29, (q - 1) // 2, q) == 1:
            s29 = pow(29, (q + 1) // 4, q)
            cand_w = ((1 + s29) * pow(2, -1, q)) % q
            rhs = (m4.X_PARAM * (17 - 5 * cand_w)) % q
            if pow(rhs, (q - 1) // 2, q) == 1:
                wq = cand_w
                rq = pow(rhs, (q + 1) // 4, q)
                break
        q += 2
    assert (wq * wq - wq - 7) % q == 0
    assert (rq * rq - m4.X_PARAM * (17 - 5 * wq)) % q == 0
    bf = (ctypes.c_int64 * 16)()
    assert lib.mnt4_lll_4d_q(ctypes.c_uint64(q), ctypes.c_uint64(wq), ctypes.c_uint64(rq), ctypes.c_double(16.0), bf) == 1
    max_out = 512
    out_buf = (ctypes.c_int64 * (4 * max_out))()
    nc = lib.mnt4_sieve_4d(bf, 64, 32, 32, 24, 38, 8, max_out, 4, out_buf)
    assert nc > 0, "CUDA sieve_4d returned 0 candidates"
    # Verify every returned lattice vector divides q on g-side
    checked = 0
    for i in range(min(nc, 64)):
        c0, c1, d0, d1 = out_buf[i*4], out_buf[i*4+1], out_buf[i*4+2], out_buf[i*4+3]
        ng, _ = m4.eval_norms(c0, c1, d0, d1)
        assert ng % q == 0, f"candidate {i} norm not divisible by q={q}"
        checked += 1
    print(f"[PASS] CUDA sieve4d parity: {nc} candidates, {checked}/{checked} verified divisible by q")


def _find_test_special_q():
    q = 33554467
    while True:
        if q % 4 == 3 and pow(2, q - 1, q) == 1 and pow(3, q - 1, q) == 1 and pow(29, (q - 1) // 2, q) == 1:
            s29 = pow(29, (q + 1) // 4, q)
            wq = ((1 + s29) * pow(2, -1, q)) % q
            rhs = (m4.X_PARAM * (17 - 5 * wq)) % q
            if pow(rhs, (q - 1) // 2, q) == 1:
                rq = pow(rhs, (q + 1) // 4, q)
                return q, wq, rq
        q += 2


def test_cpu_sieve4d_eval_norms_and_rho(lib):
    q, wq, rq = _find_test_special_q()
    bf = (ctypes.c_int64 * 16)()
    assert lib.mnt4_lll_4d_q(ctypes.c_uint64(q), ctypes.c_uint64(wq), ctypes.c_uint64(rq), ctypes.c_double(16.0), bf) == 1
    out_buf = (ctypes.c_int64 * (4 * 512))()
    nc = lib.mnt4_sieve_4d(bf, 64, 32, 32, 24, 38, 8, 512, 2, out_buf)
    assert nc > 0, "CPU sieve_4d returned 0 candidates"
    for i in range(min(nc, 64)):
        c0, c1, d0, d1 = out_buf[i * 4], out_buf[i * 4 + 1], out_buf[i * 4 + 2], out_buf[i * 4 + 3]
        ng, _ = m4.eval_norms(c0, c1, d0, d1)
        assert ng % q == 0, f"CPU candidate {i} norm not divisible by q={q}"

    # Verify >= 2^26 eval_norms_u256 GMP exact fallback (was i128 overflow before M3)
    if hasattr(lib, "mnt4_eval_norms_u256"):
        lib.mnt4_eval_norms_u256.argtypes = [
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ]
        for vec in [
            (12345, -6789, 23456, 7890),
            (1 << 26, -(1 << 26), (1 << 26) + 7, -(1 << 26) - 3),
            (1 << 28, -((1 << 27) + 12345), (1 << 28) - 99, 1 << 27),
        ]:
            ng_b = (ctypes.c_uint64 * 4)()
            nf_b = (ctypes.c_uint64 * 4)()
            lib.mnt4_eval_norms_u256(*vec, ng_b, nf_b)
            c_ng = sum(int(ng_b[i]) << (64 * i) for i in range(4))
            c_nf = sum(int(nf_b[i]) << (64 * i) for i in range(4))
            py_ng, py_nf = m4.eval_norms(*vec)
            assert (c_ng, c_nf) == (py_ng, py_nf), f"eval_norms mismatch for {vec}"

    # Verify Pollard rho 128 and 256 correctness and max_steps bounds
    lib.mnt4_pollard_rho128.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.mnt4_pollard_rho128.restype = ctypes.c_int
    n128 = 1099511627791 * 1099511627807
    fl, fh = ctypes.c_uint64(), ctypes.c_uint64()
    assert lib.mnt4_pollard_rho128(n128 & ((1 << 64) - 1), n128 >> 64, 500000, ctypes.byref(fl), ctypes.byref(fh)) == 1
    f128 = int(fl.value) | (int(fh.value) << 64)
    assert 1 < f128 < n128 and n128 % f128 == 0
    assert lib.mnt4_pollard_rho128(n128 & ((1 << 64) - 1), n128 >> 64, 1, ctypes.byref(fl), ctypes.byref(fh)) == 0
    for small_n in (35, 391):
        assert lib.mnt4_pollard_rho128(small_n, 0, 500000, ctypes.byref(fl), ctypes.byref(fh)) == 1, (
            f"mnt4_pollard_rho128 failed to split {small_n}"
        )
        f_sm = int(fl.value) | (int(fh.value) << 64)
        assert 1 < f_sm < small_n and small_n % f_sm == 0, f"invalid factor {f_sm} for {small_n}"

    lib.mnt4_pollard_rho256.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.mnt4_pollard_rho256.restype = ctypes.c_int
    n256 = 1073741827 * 1267650600228229401496703205653  # 30b * 100b prime = 130b
    n_arr = (ctypes.c_uint64 * 4)(*[(n256 >> (64 * i)) & ((1 << 64) - 1) for i in range(4)])
    f_arr = (ctypes.c_uint64 * 4)()
    assert lib.mnt4_pollard_rho256(n_arr, 500000, f_arr) == 1
    f256 = sum(int(f_arr[i]) << (64 * i) for i in range(4))
    assert 1 < f256 < n256 and n256 % f256 == 0
    assert lib.mnt4_pollard_rho256(n_arr, 1, f_arr) == 0
    print(f"[PASS] CPU sieve4d ({nc} cands), eval_norms_u256 (>2^26 GMP exact), and rho128/256 bounds OK")


def test_solve_mnt4_serve_and_cuda_env():
    # _parse_gpus preserves CUDA_VISIBLE_DEVICES when --gpus is omitted
    old_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = "2,3"
        assert m4._parse_gpus(None) == ["2", "3"]
        assert m4._parse_gpus("0") == ["0"]
    finally:
        if old_cvd is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = old_cvd

    # serve and --worker-protocol must return ERR on invalid/off-curve targets without crashing
    with tempfile.TemporaryDirectory() as td:
        tbl = Path(td) / "tiny.bin"
        tbl.write_bytes(struct.pack("<I4Q", 0, 1, 0, 1, 0))
        tbl.with_suffix(".gamma.json").write_text(json.dumps({"log_gamma": "1"}))
        script = str(ROOT / "solvers" / "mnt4_126" / "solve_mnt4.py")
        p = subprocess.Popen(
            [sys.executable, script, "serve", "--table", str(tbl)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        out, err = p.communicate(input="1 1\nnot_hex not_hex\n1 2\n", timeout=30)
        assert p.returncode == 0, f"serve exited with {p.returncode}: stderr={err}"
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        assert lines[0] == "ready", f"unexpected serve header: {lines}"
        assert sum(1 for ln in lines if ln.startswith("ERR ")) == 3, f"expected 3 ERR responses, got: {lines}"

        p2 = subprocess.Popen(
            [sys.executable, script, "serve", "--table", str(tbl), "--worker-protocol"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
        )
        hdr = p2.stdout.readline().strip()
        assert hdr == "ready", f"unexpected worker-protocol header: {hdr!r}"
        p2.stdin.write("REQ 7 1 1\nREQ 8 zz zz\n")
        p2.stdin.flush()
        r1 = p2.stdout.readline().strip()
        r2 = p2.stdout.readline().strip()
        p2.stdin.close()
        rc2 = p2.wait(timeout=15)
        assert rc2 == 0, f"worker-protocol serve exited with {rc2}: stderr={p2.stderr.read()}"
        assert r1.startswith("ERR 7 "), f"expected ERR 7, got: {r1!r}"
        assert r2.startswith("ERR 8 "), f"expected ERR 8, got: {r2!r}"
    print("[PASS] solve_mnt4 serve ERR protocol and CUDA_VISIBLE_DEVICES preservation OK")


def main():
    lib = m4.load_sieve_lib(use_metal=False)
    test_cancelable_stage5a(lib)
    test_cuda_rho128_parity(lib)
    test_cuda_sieve4d_parity(lib)
    test_cpu_sieve4d_eval_norms_and_rho(lib)
    test_solve_mnt4_serve_and_cuda_env()


if __name__ == "__main__":
    main()
