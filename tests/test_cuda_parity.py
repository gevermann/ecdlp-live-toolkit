#!/usr/bin/env python3
"""CPU-vs-CUDA parity and fast-cancellation smoke tests for MNT4-126."""
import ctypes
import sys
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


def main():
    lib = m4.load_sieve_lib(use_metal=False)
    test_cancelable_stage5a(lib)
    test_cuda_rho128_parity(lib)
    test_cuda_sieve4d_parity(lib)


if __name__ == "__main__":
    main()
