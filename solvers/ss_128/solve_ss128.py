#!/usr/bin/env python3
"""Clean-room MIT low-latency online solver for ss-128 (supersingular k=2, T_2(F_p) 2D Gauss lift).

Supports:
  - Compact SS128FB1 binary virtual-log table (~20 bytes/ideal, cached pre-beacon log_g)
  - 2D Lagrange-Gauss T_2(F_p) lift: z * g_T^e == (a + b*i)/(a - b*i) with |a|, |b| ~ 2^64
  - OneMissTable birthday collision table (eliminates 1 missing prime ideal in O(1))
  - Preloaded --serve daemon for sub-228ms midnight sprint integration with runner/daily.py
"""
import argparse
from collections import Counter
import math
import random
import struct
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ss128_algebra as s128

P = s128.P
N = s128.N
SS128_MAGIC = b"SS128FB1"


# ---------------- Compact SS128FB1 Binary Log Table ----------------
def save_ss128_table(tbl, path):
    """Write SS128FB1 binary table: magic(8) + N(16) + log_g(16) + n_logs(4) + entries(24 each)."""
    logs = tbl["logs"]
    log_g = (tbl.get("log_g") or 0) % N
    out = bytearray()
    out += SS128_MAGIC
    out += struct.pack(
        "<QQQQI",
        N & ((1 << 64) - 1), N >> 64,
        log_g & ((1 << 64) - 1), log_g >> 64,
        len(logs),
    )
    for (p_val, r_val), lv in logs.items():
        if not (0 <= p_val < (1 << 32)):
            raise ValueError(f"p_val out of u32 range: {p_val}")
        r_enc = 0xFFFFFFFF if r_val == -1 else r_val
        lv %= N
        out += struct.pack("<IIQQ", p_val, r_enc, lv & ((1 << 64) - 1), lv >> 64)
    Path(path).write_bytes(bytes(out))


def load_ss128_table(path):
    """Load SS128FB1 compact binary log table into memory."""
    data = Path(path).read_bytes()
    if len(data) < 44 or data[:8] != SS128_MAGIC:
        raise ValueError(f"invalid SS128FB1 magic/header in {path}")
    n_lo, n_hi, lg_lo, lg_hi, n_logs = struct.unpack_from("<QQQQI", data, 8)
    if (n_lo | (n_hi << 64)) != N:
        raise ValueError("SS128FB1 order N mismatch")
    expected = 44 + 24 * n_logs
    if len(data) != expected:
        raise ValueError(f"SS128FB1 size mismatch: got {len(data)}, expected {expected}")
    log_g = (lg_lo | (lg_hi << 64)) % N
    logs = {}
    for p_val, r_enc, lv_lo, lv_hi in struct.iter_unpack("<IIQQ", memoryview(data)[44:]):
        r_val = -1 if r_enc == 0xFFFFFFFF else r_enc
        logs[(p_val, r_val)] = (lv_lo | (lv_hi << 64)) % N
    res = {"logs": logs}
    if log_g != 0:
        res["log_g"] = log_g
    else:
        res["log_g"] = None
    return res


# ---------------- Fast Integer Factoring (Smooth Screen) ----------------
_SMALL_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97]


def _rho_split(n):
    if n % 2 == 0:
        return 2
    for c in range(1, 32):
        y, r, q, g = 2, 1, 1, 1
        m = 64
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % n
                    q = (q * abs(x - y)) % n
                g = math.gcd(q, n)
                k += m
            r <<= 1
        if g == n:
            while True:
                ys = (ys * ys + c) % n
                g = math.gcd(abs(x - ys), n)
                if g > 1:
                    break
        if 1 < g < n:
            return g
    return None


def factor_if_smooth(n, max_prime_bits=24):
    """Return Counter({prime: exp}) if n is completely max_prime_bits-smooth, else None."""
    n = abs(n)
    if n <= 1:
        return Counter()
    facs = Counter()
    for p in _SMALL_PRIMES:
        while n % p == 0:
            facs[p] += 1
            n //= p
    if n == 1:
        return facs
    stack = [n]
    while stack:
        cur = stack.pop()
        if cur <= 1:
            continue
        if s128.is_prime(cur):
            if cur.bit_length() > max_prime_bits:
                return None
            facs[cur] += 1
            continue
        d = _rho_split(cur)
        if d is None or d == cur or d == 1:
            return None
        stack.append(d)
        stack.append(cur // d)
    return facs


def ideals_from_qi_lift(a, b, facs):
    """Extract degree-1 Z[i] ideals (p, r_root) with r_root == a/b (mod p) for (a + b*i).
    In Z[i], N(a + b*i) = a^2 + b^2 only splits at p == 1 mod 4 (or ramifies at p == 2).
    Returns list of (p, r_root, mult) or None if a prime factor doesn't cleanly map."""
    out = []
    for p, mult in facs.items():
        if p == 2:
            # (1 + i) divides a + b*i iff a == b (mod 2)
            out.append((2, 1, mult))
            continue
        if p % 4 == 3:
            # Inert prime dividing both a and b contributes rational content (cancels in ratio)
            if a % p == 0 and b % p == 0:
                continue
            return None
        if b % p == 0:
            r_root = p  # projective root
        else:
            r_root = (a * pow(b, -1, p)) % p
        out.append((p, r_root, mult))
    return out


# ---------------- One-Missing-Ideal Birthday Collision Table ----------------
class OneMissTable:
    """Eliminates a single missing ideal q in O(1) across two shifts z * g^e1 and z * g^e2.

    Relation: base_log + c * log(q) == log(z) (mod N).
    When two hits share key=(p, r) with c1 != c2 mod N:
        log(q) = (base2 - base1) * (c1 - c2)^(-1) mod N
        log(z) = (base1 + c1 * log(q)) mod N
    """
    def __init__(self, max_bits=28):
        self.max_bits = max_bits
        self.partials = {}

    def add(self, key, coeff, base_log):
        if key[0].bit_length() > self.max_bits:
            return None
        c = coeff % N
        b = base_log % N
        if c == 0:
            return None
        prev = self.partials.get(key)
        if prev is None:
            self.partials[key] = (b, c)
            return None
        b1, c1 = prev
        dc = (c1 - c) % N
        if dc == 0:
            return None
        log_q = ((b - b1) * pow(dc, -1, N)) % N
        log_z = (b1 + c1 * log_q) % N
        return log_z, log_q


def lift_log_from_table(z, g_t, tbl, max_prime_bits=24, max_trials=50000, log_g=None, memo=None, seed=None):
    """Find log(z) mod N via T_2 2D Gauss lifts against tbl (with 1-miss birthday table).

    For (a + b*i) / (a - b*i) == z * g_T^e (mod P):
      log(a + b*i) - log(a - b*i) == log(z) + e * log_g (mod N).
    Note: conjugate ideal (p, -r) replaces r with (p - r) % p.
    """
    logs = tbl["logs"]
    if memo is None:
        memo = {}
    if log_g is None:
        log_g = tbl.get("log_g")
    if log_g is not None and (log_g % N) == 0:
        log_g = None
    rng = random.Random(seed)
    one_miss = OneMissTable(max_bits=max_prime_bits + 4)

    for _ in range(max_trials):
        e = rng.randrange(0, N)
        z_rand = s128.fp2_mul(z, s128.fp2_pow(g_t, e))
        c = s128.t2_compress(z_rand)
        if c is None:
            continue
        a, b = s128.gauss_lift_t2(c)
        if a == 0 and b == 0:
            continue
        nrm = s128.norm_qi(a, b)
        facs = factor_if_smooth(nrm, max_prime_bits=max_prime_bits)
        if facs is None:
            continue
        ideals = ideals_from_qi_lift(a, b, facs)
        if ideals is None:
            continue
        # Accumulate log(a + b*i) - log(a - b*i)
        known_sum = 0
        unknown = Counter()
        for p, r, mult in ideals:
            r_conj = r if (p == 2 or r == p) else (p - r) % p
            # (a + bi) term (+mult)
            k_pos = (p, r)
            lv = logs.get(k_pos)
            if lv is None:
                lv = memo.get(k_pos)
            if lv is not None:
                known_sum = (known_sum + mult * lv) % N
            else:
                unknown[k_pos] += mult
            # -(a - bi) term (-mult)
            k_neg = (p, r_conj)
            lv2 = logs.get(k_neg)
            if lv2 is None:
                lv2 = memo.get(k_neg)
            if lv2 is not None:
                known_sum = (known_sum - mult * lv2) % N
            else:
                unknown[k_neg] -= mult
        # Drop any cancelled unknowns
        unknown = {k: v % N for k, v in unknown.items() if (v % N) != 0}
        if not unknown:
            if log_g is not None:
                return (known_sum - e * log_g) % N
            return known_sum, e
        if len(unknown) == 1 and log_g is not None:
            key, coeff = next(iter(unknown.items()))
            eff_base = (known_sum - e * log_g) % N
            hit = one_miss.add(key, coeff, eff_base)
            if hit is not None:
                log_z, log_q = hit
                memo[key] = log_q
                return log_z
    raise RuntimeError(f"lift_log_from_table exhausted {max_trials} trials")


def solve_ss128(qx, qy, tbl, max_prime_bits=24, max_trials=50000):
    """Solve ECDLP on ss-128 for Q = (qx, qy) using precomputed SS128FB1 table."""
    q_pt = (qx % P, qy % P)
    if not s128.ec_is_on_curve(q_pt):
        raise ValueError("target Q is not on ss-128")
    if not s128.ec_in_subgroup(q_pt):
        raise ValueError("target Q is not in the prime-order subgroup")
    phi_g = s128.distort((s128.GX, s128.GY))
    g_t = s128.tate_pairing((s128.GX, s128.GY), phi_g)
    q_t = s128.tate_pairing(q_pt, phi_g)
    log_g = tbl.get("log_g")
    if not log_g or (log_g % N) == 0:
        log_ge, e_g = lift_log_from_table(g_t, g_t, tbl, max_prime_bits=max_prime_bits, max_trials=max_trials, log_g=None)
        log_g = (log_ge * pow((e_g + 1) % N, -1, N)) % N
        tbl["log_g"] = log_g
    log_q = lift_log_from_table(q_t, g_t, tbl, max_prime_bits=max_prime_bits, max_trials=max_trials, log_g=log_g)
    d = (log_q * pow(log_g, -1, N)) % N
    if s128.ec_mul(d, (s128.GX, s128.GY)) == q_pt:
        return d
    if s128.ec_mul(N - d, (s128.GX, s128.GY)) == q_pt:
        return N - d
    raise RuntimeError(f"recovered d={hex(d)} failed d*G == Q check")


def selftest():
    s128.selftest()
    # Test SS128FB1 binary table round-trip (with cached log_g)
    synth_tbl = {
        "logs": {(2, 1): 111, (5, 2): 222, (5, 3): 333, (13, 5): 444},
        "log_g": 0xCAFEBABE123456789ABCDEF % N,
    }
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ss128_test.bin"
        save_ss128_table(synth_tbl, p)
        loaded = load_ss128_table(p)
        assert loaded == synth_tbl, f"SS128FB1 round-trip failed: {loaded} != {synth_tbl}"
        # Regression test: unset/0 log_g round-trips as None (not missing/0 crash)
        unset_tbl = {"logs": {(2, 1): 111}, "log_g": None}
        save_ss128_table(unset_tbl, p)
        loaded_unset = load_ss128_table(p)
        assert loaded_unset["log_g"] is None, loaded_unset
    # Regression test: Q=(0,0) rejected cleanly as non-subgroup point (no ZeroDivisionError/ValueError in Tate pairing)
    try:
        solve_ss128(0, 0, synth_tbl)
        raise AssertionError("expected ValueError for 2-torsion Q=(0,0)")
    except ValueError as exc:
        assert "subgroup" in str(exc)
    # Regression test: log_g == 0 is treated as unset (triggers recompute, not pow(0, -1, N) ValueError)
    try:
        solve_ss128(s128.GX, s128.GY, {"logs": {}, "log_g": 0}, max_trials=2)
        raise AssertionError("expected RuntimeError(exhausted), not silent 0")
    except RuntimeError as exc:
        assert "exhausted" in str(exc), exc
    # Test OneMissTable algebraic elimination
    om = OneMissTable(max_bits=28)
    z_true, lq_true = 987654321 % N, 123456789 % N
    assert om.add((17, 4), 1, (z_true - lq_true) % N) is None
    hit = om.add((17, 4), 3, (z_true - 3 * lq_true) % N)
    assert hit == (z_true, lq_true), f"OneMissTable failed: {hit}"
    # Test factor_if_smooth + ideals_from_qi_lift
    facs = factor_if_smooth(s128.norm_qi(13, 8), max_prime_bits=24)  # 169 + 64 = 233 (prime, 1 mod 4)
    assert facs is not None and 233 in facs
    ids = ideals_from_qi_lift(13, 8, facs)
    assert ids == [(233, (13 * pow(8, -1, 233)) % 233, 1)]
    print("[PASS] SS128FB1 round-trip, OneMissTable & Z[i] ideal extraction verified!")


def main():
    ap = argparse.ArgumentParser(description="ss-128 T_2(F_p) 2D Gauss lift solver")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--table", type=str, default="", help="Path to SS128FB1 binary log table")
    ap.add_argument("--qx", type=str, default="")
    ap.add_argument("--qy", type=str, default="")
    ap.add_argument("--serve", action="store_true", help="Preload table and answer 'Qx Qy' hex lines on stdin")
    ap.add_argument("--max-prime-bits", type=int, default=24)
    args = ap.parse_args()

    if args.selftest or not args.table:
        selftest()
        return

    t0 = time.time()
    tbl = load_ss128_table(args.table)
    print(f"Loaded SS128FB1 table: {len(tbl['logs']):,} ideals, log_g={'cached' if tbl.get('log_g') else 'unset'} ({(time.time()-t0)*1e3:.1f} ms)", file=sys.stderr, flush=True)

    if args.serve:
        print("ready", flush=True)
        for line in sys.stdin:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            try:
                d = solve_ss128(int(parts[0], 0), int(parts[1], 0), tbl, max_prime_bits=args.max_prime_bits)
                print(f"{d:x}", flush=True)
            except Exception as exc:
                print(f"ERROR {exc}", flush=True)
    elif args.qx and args.qy:
        d = solve_ss128(int(args.qx, 0), int(args.qy, 0), tbl, max_prime_bits=args.max_prime_bits)
        print(f"{d:x}", flush=True)
    else:
        selftest()


if __name__ == "__main__":
    main()
