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
import ctypes
import math
import os
import platform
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
_U64_MASK = (1 << 64) - 1


def _load_ss128_fast():
    if os.environ.get("SS128_NO_FAST") == "1":
        return None
    ext = "dylib" if platform.system() == "Darwin" else "so"
    lib_path = HERE / f"libss128_fast.{ext}"
    if not lib_path.exists():
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
    except OSError:
        return None

    u64_p = ctypes.POINTER(ctypes.c_uint64)
    u32_p = ctypes.POINTER(ctypes.c_uint32)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    vp = ctypes.c_void_p

    lib.ss128_tate_pairing.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        u64_p, u64_p, u64_p, u64_p,
    ]
    lib.ss128_tate_pairing.restype = None

    lib.ss128_t2_compress_batch.argtypes = [
        ctypes.c_size_t, u64_p, u64_p, u64_p, u64_p, u64_p, u64_p, u8_p,
    ]
    lib.ss128_t2_compress_batch.restype = None

    lib.ss128_gauss_lift_batch.argtypes = [
        ctypes.c_size_t, u64_p, u64_p,
        u64_p, u64_p, u8_p, u64_p, u64_p, u8_p,
        u64_p, u64_p, u8_p, u64_p, u64_p, u8_p,
    ]
    lib.ss128_gauss_lift_batch.restype = None

    lib.ss128_ctx_create.argtypes = [
        ctypes.c_uint32, u32_p, u32_p, u64_p, u64_p, ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.ss128_ctx_create.restype = vp

    lib.ss128_ctx_set_log_g.argtypes = [vp, ctypes.c_uint64, ctypes.c_uint64]
    lib.ss128_ctx_set_log_g.restype = None

    lib.ss128_ctx_free.argtypes = [vp]
    lib.ss128_ctx_free.restype = None

    lib.ss128_batch_strip_product.argtypes = [
        vp, ctypes.c_size_t,
        u64_p, u64_p, u64_p, u64_p, ctypes.c_uint32,
        u64_p, u64_p, u64_p, u64_p,
    ]
    lib.ss128_batch_strip_product.restype = None

    lib.ss128_lift_log.argtypes = [
        vp,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32,
        ctypes.c_int, u64_p, u64_p, u64_p, u64_p,
    ]
    lib.ss128_lift_log.restype = ctypes.c_int
    return lib


_FAST_LIB = _load_ss128_fast()


class _FastCtx:
    def __init__(self, lib, logs, log_g):
        self._lib = lib
        n = len(logs)
        p_arr = (ctypes.c_uint32 * max(1, n))()
        r_arr = (ctypes.c_uint32 * max(1, n))()
        l0_arr = (ctypes.c_uint64 * max(1, n))()
        l1_arr = (ctypes.c_uint64 * max(1, n))()
        for idx, ((pv, rv), lv) in enumerate(logs.items()):
            if not (0 <= pv < (1 << 32)):
                raise ValueError(f"p_val out of u32 range: {pv}")
            p_arr[idx] = pv
            r_arr[idx] = 0xFFFFFFFF if rv == -1 else rv
            lv_m = lv % N
            l0_arr[idx] = lv_m & _U64_MASK
            l1_arr[idx] = lv_m >> 64
        lg = (log_g or 0) % N
        self.handle = lib.ss128_ctx_create(
            n, p_arr, r_arr, l0_arr, l1_arr, lg & _U64_MASK, lg >> 64,
        )
        self.n_logs = n
        self.log_g = lg

    def set_log_g(self, log_g):
        lg = (log_g or 0) % N
        if lg != self.log_g:
            self._lib.ss128_ctx_set_log_g(self.handle, lg & _U64_MASK, lg >> 64)
            self.log_g = lg

    def __del__(self):
        if getattr(self, "handle", None) and getattr(self, "_lib", None):
            self._lib.ss128_ctx_free(self.handle)
            self.handle = None


def _get_fast_ctx(logs, log_g, fb_prod_cache):
    if _FAST_LIB is None:
        return None
    if fb_prod_cache is not None:
        fc = fb_prod_cache.get("_fast_ctx")
        if fc is not None and fc.n_logs == len(logs):
            fc.set_log_g(log_g)
            return fc
    fc = _FastCtx(_FAST_LIB, logs, log_g)
    if fb_prod_cache is not None:
        fb_prod_cache["_fast_ctx"] = fc
    return fc


def _fast_tate_pairing(p_pt, g_pt=(s128.GX, s128.GY)):
    if _FAST_LIB is None:
        return s128.tate_pairing(p_pt, s128.distort(g_pt))
    if p_pt is None:
        return s128.FP2_ONE
    r_lo = ctypes.c_uint64()
    r_hi = ctypes.c_uint64()
    i_lo = ctypes.c_uint64()
    i_hi = ctypes.c_uint64()
    px, py = p_pt[0] % P, p_pt[1] % P
    gx, gy = g_pt[0] % P, g_pt[1] % P
    _FAST_LIB.ss128_tate_pairing(
        px & _U64_MASK, px >> 64, py & _U64_MASK, py >> 64,
        gx & _U64_MASK, gx >> 64, gy & _U64_MASK, gy >> 64,
        ctypes.byref(r_lo), ctypes.byref(r_hi), ctypes.byref(i_lo), ctypes.byref(i_hi),
    )
    return (r_lo.value | (r_hi.value << 64), i_lo.value | (i_hi.value << 64))


def _fast_t2_compress_batch(zs):
    if _FAST_LIB is None or not zs:
        return s128.t2_compress_batch(zs)
    n = len(zs)
    u0 = (ctypes.c_uint64 * n)()
    u1 = (ctypes.c_uint64 * n)()
    v0 = (ctypes.c_uint64 * n)()
    v1 = (ctypes.c_uint64 * n)()
    o0 = (ctypes.c_uint64 * n)()
    o1 = (ctypes.c_uint64 * n)()
    ok = (ctypes.c_uint8 * n)()
    for i, (u, v) in enumerate(zs):
        u %= P
        v %= P
        u0[i] = u & _U64_MASK
        u1[i] = u >> 64
        v0[i] = v & _U64_MASK
        v1[i] = v >> 64
    _FAST_LIB.ss128_t2_compress_batch(n, u0, u1, v0, v1, o0, o1, ok)
    return [(o0[i] | (o1[i] << 64)) if ok[i] else None for i in range(n)]


def _fast_gauss_lift_batch(cs):
    if _FAST_LIB is None or not cs:
        return [s128.gauss_lift_t2_basis(c) for c in cs]
    n = len(cs)
    c0 = (ctypes.c_uint64 * n)()
    c1 = (ctypes.c_uint64 * n)()
    va0 = (ctypes.c_uint64 * n)()
    va1 = (ctypes.c_uint64 * n)()
    van = (ctypes.c_uint8 * n)()
    vb0 = (ctypes.c_uint64 * n)()
    vb1 = (ctypes.c_uint64 * n)()
    vbn = (ctypes.c_uint8 * n)()
    ua0 = (ctypes.c_uint64 * n)()
    ua1 = (ctypes.c_uint64 * n)()
    uan = (ctypes.c_uint8 * n)()
    ub0 = (ctypes.c_uint64 * n)()
    ub1 = (ctypes.c_uint64 * n)()
    ubn = (ctypes.c_uint8 * n)()
    for i, c in enumerate(cs):
        cm = c % P
        c0[i] = cm & _U64_MASK
        c1[i] = cm >> 64
    _FAST_LIB.ss128_gauss_lift_batch(
        n, c0, c1,
        va0, va1, van, vb0, vb1, vbn,
        ua0, ua1, uan, ub0, ub1, ubn,
    )
    out = []
    for i in range(n):
        va = (va0[i] | (va1[i] << 64)) * (-1 if van[i] else 1)
        vb = (vb0[i] | (vb1[i] << 64)) * (-1 if vbn[i] else 1)
        ua = (ua0[i] | (ua1[i] << 64)) * (-1 if uan[i] else 1)
        ub = (ub0[i] | (ub1[i] << 64)) * (-1 if ubn[i] else 1)
        out.append(((va, vb), (ua, ub)))
    return out


def _fast_batch_strip_product(fast_ctx, norms, odd_exp=64):
    if fast_ctx is None or not norms:
        return None
    n = len(norms)
    w0 = (ctypes.c_uint64 * n)()
    w1 = (ctypes.c_uint64 * n)()
    w2 = (ctypes.c_uint64 * n)()
    w3 = (ctypes.c_uint64 * n)()
    for i, val in enumerate(norms):
        if val < 0 or val >= (1 << 256):
            return None
        w0[i] = val & _U64_MASK
        w1[i] = (val >> 64) & _U64_MASK
        w2[i] = (val >> 128) & _U64_MASK
        w3[i] = (val >> 192) & _U64_MASK
    o0 = (ctypes.c_uint64 * n)()
    o1 = (ctypes.c_uint64 * n)()
    o2 = (ctypes.c_uint64 * n)()
    o3 = (ctypes.c_uint64 * n)()
    _FAST_LIB.ss128_batch_strip_product(
        fast_ctx.handle, n, w0, w1, w2, w3, odd_exp, o0, o1, o2, o3,
    )
    return [o0[i] | (o1[i] << 64) | (o2[i] << 128) | (o3[i] << 192) for i in range(n)]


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


# ---------------- Fast Integer Factoring & Bernstein Batch Strip ----------------
_SMALL_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97]


def _product_tree(vals):
    tree = [vals]
    cur = vals
    while len(cur) > 1:
        nxt = [cur[i] * cur[i + 1] if i + 1 < len(cur) else cur[i] for i in range(0, len(cur), 2)]
        tree.append(nxt)
        cur = nxt
    return tree


def _batch_strip_product(norms, fb_prod, odd_exp=256):
    """Strip all prime factors dividing fb_prod (up to p^odd_exp) from each norm via remainder tree."""
    if not norms:
        return []
    tree = _product_tree(norms)
    rems = [fb_prod % tree[-1][0]]
    for lvl in range(len(tree) - 2, -1, -1):
        nodes = tree[lvl]
        rems = [rems[i >> 1] % v for i, v in enumerate(nodes)]
    return [n // math.gcd(n, pow(r, odd_exp, n)) for n, r in zip(norms, rems)]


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
        p_val = key[1] if len(key) == 3 else key[0]
        if p_val.bit_length() > self.max_bits:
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


def _get_fb_prod(logs, memo, fb_prod_cache):
    n_logs = len(logs)
    n_memo = len(memo)
    if (
        fb_prod_cache is not None
        and fb_prod_cache.get("n_logs") == n_logs
        and fb_prod_cache.get("n_memo") == n_memo
        and "prod" in fb_prod_cache
    ):
        return fb_prod_cache["prod"]
    # Omit 2 (stripped via >>= 1 before the remainder tree); 3 is inert in Z[i].
    # For coprime (a, b) with 2 stripped, min prime factor is 5 and 5^64 ~= 2^148.6 > typical ~130b norms
    # (for skewed bases with ||v|| < 2^54, u or u+-v can reach ~2^255; rare 5^>=65 cof is handled gracefully).
    primes = {p for p, _r in logs if p > 2}
    primes.update(p for p, _r in memo if p > 2)
    prod = _product_tree(sorted(primes))[-1][0] if primes else 1
    if fb_prod_cache is not None:
        fb_prod_cache["n_logs"] = n_logs
        fb_prod_cache["n_memo"] = n_memo
        fb_prod_cache["prod"] = prod
    return prod


def lift_log_from_table(
    z,
    g_t,
    tbl,
    max_prime_bits=24,
    max_trials=50000,
    log_g=None,
    memo=None,
    seed=None,
    fb_prod_cache=None,
    batch_size=256,
    use_fast=True,
):
    """Find log(z) mod N via T_2 2D Gauss lifts against tbl.

    Uses incremental g_t stepping (1 fp2_mul per trial instead of fp2_pow),
    rational-content stripping gcd(a, b), Bernstein remainder-tree batch
    smoothness screening, and a C_2-folded OneMissTable birthday table.

    For (a + b*i) / (a - b*i) == z * g_T^e (mod P):
      log(a + b*i) - log(a - b*i) == log(z) + e * log_g (mod N).
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    logs = tbl["logs"]
    if memo is None:
        memo = {}
    if log_g is None:
        log_g = tbl.get("log_g")
    if log_g is not None and (log_g % N) == 0:
        log_g = None

    if use_fast and _FAST_LIB is not None and not memo and max_trials > 0:
        fc = _get_fast_ctx(logs, log_g, fb_prod_cache)
        seed_u64 = (
            (int(seed) & _U64_MASK) or 1
            if seed is not None
            else (random.SystemRandom().randrange(1, 1 << 64))
        )
        out_a_lo = ctypes.c_uint64()
        out_a_hi = ctypes.c_uint64()
        out_b_lo = ctypes.c_uint64()
        out_b_hi = ctypes.c_uint64()
        z0, z1 = z[0] % P, z[1] % P
        gt0, gt1 = g_t[0] % P, g_t[1] % P
        rc = _FAST_LIB.ss128_lift_log(
            fc.handle,
            z0 & _U64_MASK, z0 >> 64, z1 & _U64_MASK, z1 >> 64,
            gt0 & _U64_MASK, gt0 >> 64, gt1 & _U64_MASK, gt1 >> 64,
            max_prime_bits, max_trials, seed_u64, batch_size,
            1 if log_g is not None else 0,
            ctypes.byref(out_a_lo), ctypes.byref(out_a_hi),
            ctypes.byref(out_b_lo), ctypes.byref(out_b_hi),
        )
        a_val = out_a_lo.value | (out_a_hi.value << 64)
        b_val = out_b_lo.value | (out_b_hi.value << 64)
        if rc == 1:
            return a_val
        if rc == 2:
            return a_val, b_val
        if rc < 0:
            raise ValueError(f"ss128_lift_log failed with invalid argument (rc={rc})")
        raise RuntimeError(f"lift_log_from_table exhausted {max_trials} trials")

    rng = random.Random(seed)
    one_miss = OneMissTable(max_bits=max_prime_bits + 4)
    fb_prod = _get_fb_prod(logs, memo, fb_prod_cache)
    one_miss_bits = max_prime_bits + 4

    # Randomize starting point once, then step incrementally by 1 fp2_mul per trial.
    e_cur = rng.randrange(1, N)
    cand = s128.fp2_mul(z, s128.fp2_pow(g_t, e_cur))
    checked = 0
    while checked < max_trials:
        lim = min(batch_size, max_trials - checked)
        b_zs = []
        b_es = []
        for _ in range(lim):
            checked += 1
            b_zs.append(cand)
            b_es.append(e_cur)
            cand = s128.fp2_mul(cand, g_t)
            e_cur = (e_cur + 1) % N
        cs = s128.t2_compress_batch(b_zs)
        b_cands = []
        b_norms = []
        for e_val, c in zip(b_es, cs):
            if c is None:
                continue
            v, u = s128.gauss_lift_t2_basis(c)
            # Test all 4 short basis combos {v, u, u+v, u-v} per lift (4x norms per half-EEA!)
            for a0, b0 in (v, u, (u[0] + v[0], u[1] + v[1]), (u[0] - v[0], u[1] - v[1])):
                if a0 == 0 and b0 == 0:
                    continue
                g_ab = math.gcd(abs(a0), abs(b0))
                if g_ab > 1:
                    a0 //= g_ab
                    b0 //= g_ab
                nrm = s128.norm_qi(a0, b0)
                if nrm <= 0:
                    continue
                n_odd = nrm >> ((nrm & -nrm).bit_length() - 1) if (nrm & 1) == 0 else nrm
                b_cands.append((e_val, a0, b0, nrm))
                b_norms.append(n_odd)
        # For coprime (a, b) in Z[i] with 2 stripped, min odd prime is 5 (5^64 ~= 2^148.6).
        cofs = _batch_strip_product(b_norms, fb_prod, odd_exp=64)
        for (e_hit, a, b, nrm), cof in zip(b_cands, cofs):
            if cof == 1:
                facs = factor_if_smooth(nrm, max_prime_bits=max_prime_bits)
                if facs is None:
                    continue
            elif (
                log_g is not None
                and cof.bit_length() <= one_miss_bits
                and (cof & 3) == 1
                and s128.is_prime(cof)
            ):
                facs = factor_if_smooth(nrm // cof, max_prime_bits=max_prime_bits)
                if facs is None:
                    continue
                facs[cof] += 1
            else:
                continue
            ideals = ideals_from_qi_lift(a, b, facs)
            if ideals is None:
                continue
            # Accumulate log(a + b*i) - log(a - b*i), C_2-folding missing split pairs
            # so a single missing prime p yields len(unknown) == 1 for OneMissTable.
            known_sum = 0
            unknown = Counter()
            for p, r, mult in ideals:
                r_conj = r if (p == 2 or r == p) else (p - r) % p
                k_pos = (p, r)
                k_neg = (p, r_conj)
                lv1 = logs.get(k_pos)
                if lv1 is None:
                    lv1 = memo.get(k_pos)
                lv2 = logs.get(k_neg)
                if lv2 is None:
                    lv2 = memo.get(k_neg)
                if lv1 is not None:
                    known_sum = (known_sum + mult * lv1) % N
                if lv2 is not None:
                    known_sum = (known_sum - mult * lv2) % N
                if lv1 is None and lv2 is None:
                    if k_pos == k_neg:
                        continue
                    if r <= r_conj:
                        unknown[("anti", p, r)] += mult
                    else:
                        unknown[("anti", p, r_conj)] -= mult
                elif lv1 is None:
                    unknown[("one", p, r)] += mult
                elif lv2 is None:
                    unknown[("one", p, r_conj)] -= mult
            # Drop any cancelled unknowns
            unknown = {k: v % N for k, v in unknown.items() if (v % N) != 0}
            if not unknown:
                if log_g is not None:
                    return (known_sum - e_hit * log_g) % N
                if (e_hit + 1) % N == 0 and z == g_t:
                    continue
                return known_sum, e_hit
            if len(unknown) == 1 and log_g is not None:
                key, coeff = next(iter(unknown.items()))
                eff_base = (known_sum - e_hit * log_g) % N
                hit = one_miss.add(key, coeff, eff_base)
                if hit is not None:
                    log_z, log_q = hit
                    if key[0] == "one":
                        memo[(key[1], key[2])] = log_q
                    return log_z
    raise RuntimeError(f"lift_log_from_table exhausted {max_trials} trials")


_G_T_CACHE = {}
_INV_LOG_G_CACHE = {}


def _get_gt_consts():
    key = (s128.GX, s128.GY)
    val = _G_T_CACHE.get(key)
    if val is None:
        phi_g = s128.distort(key)
        val = (phi_g, s128.tate_pairing(key, phi_g))
        _G_T_CACHE[key] = val
    return val


def _inv_log_g(log_g):
    lg = log_g % N
    inv = _INV_LOG_G_CACHE.get(lg)
    if inv is None:
        inv = pow(lg, -1, N)
        if len(_INV_LOG_G_CACHE) >= 64:
            _INV_LOG_G_CACHE.clear()
        _INV_LOG_G_CACHE[lg] = inv
    return inv


def solve_ss128(qx, qy, tbl, max_prime_bits=24, max_trials=50000, fb_prod_cache=None, use_fast=True):
    """Solve ECDLP on ss-128 for Q = (qx, qy) using precomputed SS128FB1 table."""
    q_pt = (qx % P, qy % P)
    if not s128.ec_is_on_curve(q_pt):
        raise ValueError("target Q is not on ss-128")
    if not s128.ec_in_subgroup(q_pt):
        raise ValueError("target Q is not in the prime-order subgroup")
    phi_g, g_t = _get_gt_consts()
    q_t = _fast_tate_pairing(q_pt) if (use_fast and _FAST_LIB is not None) else s128.tate_pairing(q_pt, phi_g)
    log_g = tbl.get("log_g")
    if not log_g or (log_g % N) == 0:
        log_ge, e_g = lift_log_from_table(
            g_t, g_t, tbl, max_prime_bits=max_prime_bits, max_trials=max_trials,
            log_g=None, fb_prod_cache=fb_prod_cache, use_fast=use_fast,
        )
        log_g = (log_ge * pow((e_g + 1) % N, -1, N)) % N
        tbl["log_g"] = log_g
    inv_log_g = _inv_log_g(log_g)
    log_q = lift_log_from_table(
        q_t, g_t, tbl, max_prime_bits=max_prime_bits, max_trials=max_trials,
        log_g=log_g, fb_prod_cache=fb_prod_cache, use_fast=use_fast,
    )
    d = (log_q * inv_log_g) % N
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
    # Test OneMissTable algebraic elimination (legacy 2-tuple + tagged C_2-folded 3-tuple)
    om = OneMissTable(max_bits=28)
    z_true, lq_true = 987654321 % N, 123456789 % N
    assert om.add((17, 4), 1, (z_true - lq_true) % N) is None
    hit = om.add((17, 4), 3, (z_true - 3 * lq_true) % N)
    assert hit == (z_true, lq_true), f"OneMissTable failed: {hit}"
    assert om.add(("anti", 17, 4), 1, (z_true - lq_true) % N) is None
    assert om.add(("anti", 17, 4), -1, (z_true + lq_true) % N) == (z_true, lq_true)
    # Test Bernstein batch strip helper
    fb_p = _product_tree([2, 3, 5, 7, 11, 13])[-1][0]
    assert _batch_strip_product([2 * 3 * 5 * 5, 5 * 17, 13 * 13 * 29 * 31], fb_p) == [1, 17, 29 * 31]
    # Test factor_if_smooth + ideals_from_qi_lift
    facs = factor_if_smooth(s128.norm_qi(13, 8), max_prime_bits=24)  # 169 + 64 = 233 (prime, 1 mod 4)
    assert facs is not None and 233 in facs
    ids = ideals_from_qi_lift(13, 8, facs)
    assert ids == [(233, (13 * pow(8, -1, 233)) % 233, 1)]

    # Deterministic C++20/GMP vs pure-Python parity tests (when libss128_fast is built)
    if _FAST_LIB is not None:
        phi_g, g_t = _get_gt_consts()
        assert _fast_tate_pairing((s128.GX, s128.GY)) == g_t
        for k_chk in (2, 7, 42, 0x123456789ABCDEF % N):
            pt_chk = s128.ec_mul(k_chk, (s128.GX, s128.GY))
            assert _fast_tate_pairing(pt_chk) == s128.tate_pairing(pt_chk, phi_g)

        prng = random.Random(20270101)
        test_zs = [(1, 0), (P - 1, 0)]
        cur_z = g_t
        for _ in range(30):
            test_zs.append(cur_z)
            cur_z = s128.fp2_mul(cur_z, g_t)
        assert _fast_t2_compress_batch(test_zs) == s128.t2_compress_batch(test_zs)

        test_cs = [0, 1, 2, (1 << 64) - 1, 1 << 64, (1 << 64) + 1, P - 1]
        test_cs.extend(c for c in _fast_t2_compress_batch(test_zs) if c is not None)
        test_cs.extend(prng.randrange(0, P) for _ in range(32))
        fast_bases = _fast_gauss_lift_batch(test_cs)
        py_bases = [s128.gauss_lift_t2_basis(c) for c in test_cs]
        assert fast_bases == py_bases, "C++ vs Python gauss_lift_t2_basis parity mismatch"

        strip_tbl = {(2, 1): 1, (5, 2): 2, (13, 5): 3, (17, 4): 4, (29, 12): 5}
        strip_cache = {}
        fc_strip = _get_fast_ctx(strip_tbl, 0, strip_cache)
        fb_p_strip = _get_fb_prod(strip_tbl, {}, strip_cache)
        test_norms = [2 * 3 * 5 * 5, 5 * 17 * 17 * 37, 13 * 13 * 29 * 31 * 41, (5**7) * (13**3) * ((1 << 130) + 17)]
        assert _fast_batch_strip_product(fc_strip, test_norms, 64) == _batch_strip_product(test_norms, fb_p_strip, 64)

        # End-to-end lift parity on a consistent synthetic SS128FB1 table for Q = 42 * G
        k_e2e = 42
        q_e2e = s128.ec_mul(k_e2e, (s128.GX, s128.GY))
        qt_e2e = _fast_tate_pairing(q_e2e)
        log_g_e2e = 0x112233445566778899AABBCCDDEEFF % N

        # Screen 1024 steps quickly via fast sieve + GMP remainder tree
        lim_sieve = 100000
        sv = bytearray(b"\x01") * lim_sieve
        sv[0:2] = b"\x00\x00"
        for p_i in range(2, math.isqrt(lim_sieve) + 1):
            if sv[p_i]:
                sv[p_i * p_i : lim_sieve : p_i] = b"\x00" * ((lim_sieve - 1 - p_i * p_i) // p_i + 1)
        small_fb = {(p_i, 1): 1 for p_i in range(3, lim_sieve, 2) if sv[p_i]}
        sc_cache = {}
        fc_sc = _get_fast_ctx(small_fb, 0, sc_cache)

        def _find_smooth_lift_at(z_pt, start_e):
            cand_pt = s128.fp2_mul(z_pt, s128.fp2_pow(g_t, start_e))
            zs_b, es_b = [], []
            for off in range(1024):
                zs_b.append(cand_pt)
                es_b.append((start_e + off) % N)
                cand_pt = s128.fp2_mul(cand_pt, g_t)
            cs_b = _fast_t2_compress_batch(zs_b)
            bases_b = _fast_gauss_lift_batch([c for c in cs_b if c is not None])
            cands_b, norms_b = [], []
            bi = 0
            for e_here, c_val in zip(es_b, cs_b):
                if c_val is None:
                    continue
                vb, ub = bases_b[bi]
                bi += 1
                for a0, b0 in (vb, ub, (ub[0] + vb[0], ub[1] + vb[1]), (ub[0] - vb[0], ub[1] - vb[1])):
                    if a0 == 0 and b0 == 0:
                        continue
                    g0 = math.gcd(abs(a0), abs(b0))
                    a1, b1 = a0 // g0, b0 // g0
                    nrm = s128.norm_qi(a1, b1)
                    n_odd = nrm >> ((nrm & -nrm).bit_length() - 1) if (nrm & 1) == 0 else nrm
                    cands_b.append((e_here, a1, b1, nrm))
                    norms_b.append(n_odd)
            cofs_b = _fast_batch_strip_product(fc_sc, norms_b, 64)
            order = sorted(range(len(cands_b)), key=lambda idx: cofs_b[idx])
            for idx in order[:80]:
                e_here, a1, b1, nrm = cands_b[idx]
                cof = cofs_b[idx]
                if cof.bit_length() > 92:
                    continue
                if cof.bit_length() > 31 and s128.is_prime(cof):
                    continue
                if factor_if_smooth(cof, max_prime_bits=31) is None:
                    continue
                fac_s = factor_if_smooth(nrm, max_prime_bits=31)
                if fac_s is not None:
                    ids_s = ideals_from_qi_lift(a1, b1, fac_s)
                    if ids_s is not None and any(p > 2 for p, _, _ in ids_s):
                        return e_here, ids_s
            raise AssertionError("failed to find synthetic smooth lift for selftest")

        # Python RNG start e for seed=12345, and C++ SplitMix64 start e for seed=12345
        e_py_start = random.Random(12345).randrange(1, N)
        sm_st = (12345 + 0x9E3779B97F4A7C15) & _U64_MASK
        z1 = ((sm_st ^ (sm_st >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
        z1 = ((z1 ^ (z1 >> 27)) * 0x94D049BB133111EB) & _U64_MASK
        w_hi = z1 ^ (z1 >> 31)
        sm_st2 = (sm_st + 0x9E3779B97F4A7C15) & _U64_MASK
        z2 = ((sm_st2 ^ (sm_st2 >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
        z2 = ((z2 ^ (z2 >> 27)) * 0x94D049BB133111EB) & _U64_MASK
        w_lo = z2 ^ (z2 >> 31)
        e_cpp_start = (((w_hi << 64) | w_lo) % (N - 1)) + 1

        e_py, ids_py = _find_smooth_lift_at(qt_e2e, e_py_start)
        e_cpp, ids_cpp = _find_smooth_lift_at(qt_e2e, e_cpp_start)
        e2e_logs = {}

        def _populate_consistent_hit(e_val, ids_list):
            target_sum = ((k_e2e + e_val) * log_g_e2e) % N
            # Pick a prime with multiplicity 1 (or any odd prime) not yet fixed
            piv_idx = None
            for idx_i, (pv, rv, mult) in enumerate(ids_list):
                if pv > 2 and (pv, rv) not in e2e_logs and (pv, (pv - rv) % pv) not in e2e_logs:
                    piv_idx = idx_i
                    break
            assert piv_idx is not None
            cur_sum = 0
            for idx_i, (pv, rv, mult) in enumerate(ids_list):
                if idx_i == piv_idx or pv == 2:
                    continue
                rc = rv if rv == pv else (pv - rv) % pv
                if (pv, rv) not in e2e_logs:
                    e2e_logs[(pv, rv)] = (pv * 1337 + rv) % N
                if (pv, rc) not in e2e_logs:
                    e2e_logs[(pv, rc)] = (pv * 7331 + rc) % N
                cur_sum = (cur_sum + mult * (e2e_logs[(pv, rv)] - e2e_logs[(pv, rc)])) % N
            pv, rv, mult = ids_list[piv_idx]
            rc = rv if rv == pv else (pv - rv) % pv
            e2e_logs[(pv, rc)] = 100
            need_diff = ((target_sum - cur_sum) * pow(mult, -1, N)) % N
            e2e_logs[(pv, rv)] = (100 + need_diff) % N

        _populate_consistent_hit(e_py, ids_py)
        _populate_consistent_hit(e_cpp, ids_cpp)
        e2e_tbl = {"logs": e2e_logs, "log_g": log_g_e2e}
        lq_fast = lift_log_from_table(qt_e2e, g_t, e2e_tbl, max_prime_bits=31, max_trials=1024, log_g=log_g_e2e, seed=12345, use_fast=True)
        lq_py = lift_log_from_table(qt_e2e, g_t, e2e_tbl, max_prime_bits=31, max_trials=1024, log_g=log_g_e2e, seed=12345, use_fast=False)
        assert lq_fast == lq_py == (k_e2e * log_g_e2e) % N, f"lift parity mismatch: {lq_fast} vs {lq_py}"

    print("[PASS] SS128FB1 round-trip, C_2 OneMissTable, batch strip & Z[i] ideal extraction verified!" + (" (C++20/GMP parity OK!)" if _FAST_LIB is not None else " (pure-Python)"))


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

    fb_prod_cache = {}
    if args.serve:
        if _FAST_LIB is not None:
            _get_fast_ctx(tbl["logs"], tbl.get("log_g"), fb_prod_cache)
        else:
            _get_fb_prod(tbl["logs"], {}, fb_prod_cache)
        print("ready", flush=True)
        for line in sys.stdin:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            try:
                d = solve_ss128(
                    int(parts[0], 0), int(parts[1], 0), tbl,
                    max_prime_bits=args.max_prime_bits, fb_prod_cache=fb_prod_cache,
                )
                print(f"{d:x}", flush=True)
            except Exception as exc:
                print(f"ERROR {exc}", flush=True)
    elif args.qx and args.qy:
        d = solve_ss128(
            int(args.qx, 0), int(args.qy, 0), tbl,
            max_prime_bits=args.max_prime_bits, fb_prod_cache=fb_prod_cache,
        )
        print(f"{d:x}", flush=True)
    else:
        selftest()


if __name__ == "__main__":
    main()
