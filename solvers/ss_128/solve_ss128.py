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
import subprocess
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
def _atomic_write_bytes(path, data):
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        mode = out_path.stat().st_mode & 0o777
    else:
        cur_umask = os.umask(0)
        os.umask(cur_umask)
        mode = 0o666 & ~cur_umask
    fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), prefix=f".{out_path.name}.", suffix=".tmp")
    replaced = False
    try:
        try:
            f = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, out_path)
        replaced = True
    finally:
        if not replaced:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def save_ss128_table(tbl, path):
    """Write SS128FB1 binary table atomically: magic(8) + N(16) + log_g(16) + n_logs(4) + entries(24 each)."""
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
    _atomic_write_bytes(path, bytes(out))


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


# ---------------- Offline SS128FB1 Table Builder ----------------
def _primes_1mod4_upto(max_prime):
    if max_prime < 5:
        return []
    lim = int(max_prime)
    sieve = bytearray(b"\x01") * (lim + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, math.isqrt(lim) + 1):
        if sieve[i]:
            sieve[i * i : lim + 1 : i] = b"\x00" * ((lim - i * i) // i + 1)
    return [p for p in range(5, lim + 1, 4) if sieve[p]]


def _sqrt_neg1_mod_p(p):
    r = s128._py_nt.tonelli_shanks(p - 1, p, raise_on_nonresidue=True)
    return min(r, p - r)


def _parse_rel_line(line, max_prime=None):
    raw = line.strip()
    if not raw or raw.startswith("#"):
        return None
    if ":" not in raw:
        raise ValueError(f"malformed relation line (missing ':'): {raw!r}")
    e_str, rhs = raw.split(":", 1)
    e_val = int(e_str.strip(), 0) % N
    rhs = rhs.strip()
    if not rhs:
        raise ValueError(f"malformed relation line (empty terms): {raw!r}")
    parts = [tok.strip() for tok in rhs.split(",")]
    if any(not tok for tok in parts):
        raise ValueError(f"malformed relation line (empty comma token): {raw!r}")
    if len(parts) % 2 != 0:
        raise ValueError(f"malformed relation line (odd p,coeff count): {raw!r}")
    terms = {}
    for i in range(0, len(parts), 2):
        p = int(parts[i], 0)
        coeff = int(parts[i + 1], 0)
        if p < 5 or (p & 3) != 1 or p >= (1 << 32) or not s128.is_prime(p):
            raise ValueError(f"invalid split prime p={p} in relation line")
        if max_prime is not None and p > max_prime:
            raise ValueError(f"relation prime p={p} exceeds max_prime={max_prime}")
        if coeff == 0:
            continue
        nv = terms.get(p, 0) + coeff
        if nv == 0:
            terms.pop(p, None)
        else:
            terms[p] = nv
    if not terms:
        if e_val != 0:
            raise ValueError(f"empty terms with nonzero e={e_val}")
        return None
    return e_val, terms


def _rel_dedup_key(e_val, terms):
    return (e_val % N, tuple(sorted(terms.items())))


def _load_relations(paths, max_prime=None):
    rels = []
    seen = set()
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                try:
                    parsed = _parse_rel_line(line, max_prime=max_prime)
                except ValueError as exc:
                    raise ValueError(f"{path}:{lineno}: {exc}") from exc
                if parsed is None:
                    continue
                key = _rel_dedup_key(*parsed)
                if key not in seen:
                    seen.add(key)
                    rels.append(parsed)
    return rels


def _save_relations(rels, path):
    lines = ["# ss-128 antisymmetric relations: e:p,sgn*mult,... (p == 1 mod 4, log_g = 1)\n"]
    for e_val, terms in rels:
        if not terms:
            continue
        body = ",".join(f"{p},{coeff}" for p, coeff in sorted(terms.items()))
        lines.append(f"{e_val % N}:{body}\n")
    _atomic_write_bytes(path, "".join(lines).encode("utf-8"))


def collect_ss128_relations(
    max_prime,
    target_rels,
    existing_rels=None,
    seed=None,
    batch_size=512,
    max_trials=50_000_000,
    use_fast=True,
    fb_primes=None,
    r_min_map=None,
    progress_cb=None,
):
    """Collect smooth antisymmetric Z[i] relations for g_T^e == (a + bi)/(a - bi)."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if max_prime < 5 or max_prime >= (1 << 32):
        raise ValueError(f"max_prime must be in [5, 2^32 - 1], got {max_prime}")
    if fb_primes is None:
        fb_primes = _primes_1mod4_upto(max_prime)
    if r_min_map is None:
        r_min_map = {p: _sqrt_neg1_mod_p(p) for p in fb_primes}
    fb_max_bits = int(max_prime).bit_length()

    rels = list(existing_rels) if existing_rels else []
    seen = {_rel_dedup_key(e, t) for e, t in rels}
    start_len = len(rels)
    if len(rels) >= target_rels or max_trials <= 0:
        return rels, {"lifts": 0, "norms": 0, "elapsed_s": 0.0, "collected_new": 0, "used_fast": False}

    _phi_g, g_t = _get_gt_consts()
    active_fast = bool(use_fast and _FAST_LIB is not None)
    fb_prod = _product_tree(fb_primes)[-1][0] if fb_primes else 1
    fast_ctx = _FastCtx(_FAST_LIB, {(p, 1): 0 for p in fb_primes}, 0) if active_fast else None

    rng = random.Random(seed)
    e_cur = rng.randrange(1, N)
    cand = s128.fp2_pow(g_t, e_cur)
    checked = 0
    total_norms = 0
    t0 = time.time()
    last_report = t0

    while len(rels) < target_rels and checked < max_trials:
        lim = min(batch_size, max_trials - checked)
        b_zs = []
        b_es = []
        for _ in range(lim):
            checked += 1
            b_zs.append(cand)
            b_es.append(e_cur)
            cand = s128.fp2_mul(cand, g_t)
            e_cur = (e_cur + 1) % N
        if active_fast:
            cs = _fast_t2_compress_batch(b_zs)
            nz_cs = [c for c in cs if c is not None]
            bases = _fast_gauss_lift_batch(nz_cs)
        else:
            cs = s128.t2_compress_batch(b_zs)
            bases = [s128.gauss_lift_t2_basis(c) for c in cs if c is not None]

        b_cands = []
        b_norms = []
        bi = 0
        for e_val, c in zip(b_es, cs):
            if c is None:
                continue
            v, u = bases[bi]
            bi += 1
            for a0, b0 in (v, u, (u[0] + v[0], u[1] + v[1]), (u[0] - v[0], u[1] - v[1])):
                if a0 == 0 and b0 == 0:
                    continue
                g_ab = math.gcd(abs(a0), abs(b0))
                if g_ab > 1:
                    a0 //= g_ab
                    b0 //= g_ab
                if (b0 % P) == 0:
                    continue
                nrm = s128.norm_qi(a0, b0)
                if nrm <= 1:
                    continue
                n_odd = nrm >> ((nrm & -nrm).bit_length() - 1) if (nrm & 1) == 0 else nrm
                if n_odd <= 1:
                    continue
                b_cands.append((e_val, a0, b0, n_odd))
                b_norms.append(n_odd)

        total_norms += len(b_norms)
        if not b_norms:
            continue
        cofs = _fast_batch_strip_product(fast_ctx, b_norms, odd_exp=64) if active_fast else None
        if cofs is None:
            cofs = _batch_strip_product(b_norms, fb_prod, odd_exp=64)

        for (e_hit, a, b, n_odd), cof in zip(b_cands, cofs):
            if cof != 1:
                continue
            facs = factor_if_smooth(n_odd, max_prime_bits=fb_max_bits)
            if facs is None:
                continue
            terms = {}
            ok = True
            for p, mult in facs.items():
                if p == 2:
                    continue
                if (p & 3) != 1 or p > max_prime or (b % p) == 0:
                    ok = False
                    break
                r_min = r_min_map.get(p)
                if r_min is None:
                    ok = False
                    break
                r = (a * pow(b, -1, p)) % p
                if r == r_min:
                    sgn = 1
                elif r == p - r_min:
                    sgn = -1
                else:
                    raise RuntimeError(f"internal error: root r={r} does not match sqrt(-1) mod {p}")
                terms[p] = sgn * mult
            if not ok or not terms:
                continue
            key = _rel_dedup_key(e_hit, terms)
            if key in seen:
                continue
            seen.add(key)
            rels.append((e_hit, terms))
            if len(rels) >= target_rels:
                break

        if progress_cb is not None:
            now = time.time()
            if now - last_report >= 5.0:
                progress_cb(len(rels), target_rels, checked, total_norms, now - t0)
                last_report = now

    elapsed = time.time() - t0
    return rels, {
        "lifts": checked,
        "norms": total_norms,
        "elapsed_s": elapsed,
        "collected_new": len(rels) - start_len,
        "used_fast": active_fast,
    }


def _peel_singletons(rels):
    rows = []
    rhss = []
    col_rows = {}
    for e_val, terms in rels:
        clean = {p: c % N for p, c in terms.items() if (c % N) != 0}
        if not clean:
            if (e_val % N) != 0:
                raise ValueError(f"inconsistent empty relation with e={e_val % N}")
            continue
        r_idx = len(rows)
        rows.append(clean)
        rhss.append(e_val % N)
        for p in clean:
            col_rows.setdefault(p, set()).add(r_idx)

    alive = [True] * len(rows)
    queue = [p for p, rset in col_rows.items() if len(rset) == 1]
    peel_stack = []
    while queue:
        p = queue.pop()
        rset = col_rows.get(p)
        if not rset or len(rset) != 1:
            continue
        r_idx = next(iter(rset))
        if not alive[r_idx]:
            col_rows.pop(p, None)
            continue
        alive[r_idx] = False
        row = rows[r_idx]
        coeff = row[p]
        peel_stack.append((p, coeff, dict(row), rhss[r_idx]))
        for q in row:
            qs = col_rows.get(q)
            if qs is None:
                continue
            qs.discard(r_idx)
            if len(qs) == 0:
                col_rows.pop(q, None)
            elif len(qs) == 1:
                queue.append(q)

    core_rels = [(rhss[i], rows[i]) for i in range(len(rows)) if alive[i]]
    core_cols = sorted(col_rows.keys())
    return core_rels, core_cols, peel_stack


def _solve_linear_gauss_mod_n(core_rels, core_cols):
    col_rows = {p: set() for p in core_cols}
    active_rows = []
    active_rhs = []
    for e_val, terms in core_rels:
        row = {p: c % N for p, c in terms.items() if (c % N) != 0}
        if not row:
            if (e_val % N) != 0:
                raise ValueError("inconsistent empty core relation")
            continue
        r_idx = len(active_rows)
        active_rows.append(row)
        active_rhs.append(e_val % N)
        for p in row:
            col_rows[p].add(r_idx)

    pivots = []
    used_rows = set()
    while col_rows:
        piv_col = min(col_rows, key=lambda c: len(col_rows[c]))
        targets = col_rows.pop(piv_col)
        if not targets:
            raise ValueError(f"underdetermined system: rank {len(pivots)} < {len(core_cols)} (missing pivot for p={piv_col})")
        piv_row = min(targets, key=lambda r: len(active_rows[r]))
        targets.discard(piv_row)
        used_rows.add(piv_row)
        piv_dict = active_rows[piv_row]
        inv_piv = pow(piv_dict.pop(piv_col), -1, N)
        for c in piv_dict:
            col_rows[c].discard(piv_row)
            piv_dict[c] = (piv_dict[c] * inv_piv) % N
        piv_rhs = (active_rhs[piv_row] * inv_piv) % N
        active_rows[piv_row] = {}
        active_rhs[piv_row] = 0
        pivots.append((piv_col, piv_dict, piv_rhs))

        for r in targets:
            row_r = active_rows[r]
            factor = row_r.pop(piv_col)
            for c, cv in piv_dict.items():
                if c in row_r:
                    nv = (row_r[c] - factor * cv) % N
                    if nv == 0:
                        del row_r[c]
                        col_rows[c].discard(r)
                    else:
                        row_r[c] = nv
                else:
                    nv = (-factor * cv) % N
                    if nv != 0:
                        row_r[c] = nv
                        col_rows[c].add(r)
            active_rhs[r] = (active_rhs[r] - factor * piv_rhs) % N

    for r_idx in range(len(active_rows)):
        if r_idx not in used_rows and active_rhs[r_idx] % N != 0:
            raise ValueError(f"inconsistent linear system mod N at excess row {r_idx}")

    sol = {}
    for piv_col, piv_dict, piv_rhs in reversed(pivots):
        acc = piv_rhs
        for c, cv in piv_dict.items():
            acc = (acc - cv * sol[c]) % N
        sol[piv_col] = acc
    return sol


def _solve_linear_bwc_mod_n(core_rels, core_cols, solve_mat_path):
    exe = Path(solve_mat_path)
    if not exe.is_file() or not os.access(str(exe), os.X_OK):
        raise FileNotFoundError(f"solve_mat_gfr binary not executable: {exe}")
    nrows = len(core_rels)
    ncols = len(core_cols)
    if ncols == 0:
        return {}
    if nrows < ncols + 1:
        raise ValueError(f"solve_mat_gfr requires nrows >= ncols + 1 (got nrows={nrows}, ncols={ncols})")
    col_idx = {p: i for i, p in enumerate(core_cols)}

    with tempfile.TemporaryDirectory(prefix="ss128_bwc_") as td:
        mat_p = Path(td) / "sys.mat"
        sm_p = Path(td) / "sys.sm"
        with open(mat_p, "w", encoding="utf-8") as fm, open(sm_p, "w", encoding="utf-8") as fs:
            fm.write(f"{nrows} {ncols}\n")
            fs.write(f"{nrows} 1 0x{N:x}\n")
            for e_val, terms in core_rels:
                entries = []
                for p, raw_c in sorted(terms.items()):
                    c = raw_c % N
                    if c == 0:
                        continue
                    signed_c = c - N if c > N // 2 else c
                    if not (-(1 << 31) <= signed_c < (1 << 31)):
                        raise ValueError(f"coefficient {signed_c} out of int32 range for solve_mat_gfr")
                    entries.append(f"{col_idx[p]}:{signed_c}")
                fm.write(f"{len(entries)}")
                if entries:
                    fm.write(" " + " ".join(entries))
                fm.write("\n")
                fs.write(f"0x{(-e_val) % N:x}\n")

        exe_resolved = str(exe.resolve())

        def _run_bwc(seed):
            out_p = Path(td) / f"sys_{seed}.sol"
            proc = subprocess.run(
                [exe_resolved, "--mat", str(mat_p), "--sm", str(sm_p), "--out", str(out_p), "--seed", str(seed)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout).strip()
                raise RuntimeError(f"solve_mat_gfr failed (rc={proc.returncode}): {detail}")
            vals = [int(ln.strip(), 0) % N for ln in out_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if len(vals) != ncols + 1:
                raise RuntimeError(f"solve_mat_gfr output length mismatch: got {len(vals)}, expected {ncols + 1}")
            x_sm = vals[ncols]
            if x_sm == 0:
                raise RuntimeError("solve_mat_gfr returned zero SM component")
            inv_sm = pow(x_sm, -1, N)
            return {p: (vals[i] * inv_sm) % N for i, p in enumerate(core_cols)}

        # Run two distinct seeds to detect rank-deficient consistent cores (nullity >= 2).
        sol = _run_bwc(1)
        sol_chk = _run_bwc(2)
        if sol != sol_chk:
            raise ValueError("underdetermined system: solve_mat_gfr returned distinct solutions across seeds")

    for r_idx, (e_val, terms) in enumerate(core_rels):
        acc = sum(c * sol[p] for p, c in terms.items()) % N
        if acc != (e_val % N):
            raise RuntimeError(f"solve_mat_gfr core verification failed at row {r_idx}")
    return sol


def _default_solve_mat_path():
    return HERE.parent / "ss_k2" / "solve_mat_gfr"


def _solve_ss128_relations(rels, solver="auto", solve_mat_path=None):
    core_rels, core_cols, peel_stack = _peel_singletons(rels)
    if solve_mat_path is None:
        solve_mat_path = _default_solve_mat_path()
    chosen = solver
    if len(core_cols) == 0:
        sol = {}
        chosen = "peel"
    else:
        if chosen == "auto":
            exe = Path(solve_mat_path)
            if (
                len(core_cols) > 400
                and len(core_rels) >= len(core_cols) + 1
                and exe.is_file()
                and os.access(str(exe), os.X_OK)
            ):
                chosen = "bwc"
            else:
                chosen = "gauss"
        if chosen == "bwc":
            sol = _solve_linear_bwc_mod_n(core_rels, core_cols, solve_mat_path)
        elif chosen == "gauss":
            sol = _solve_linear_gauss_mod_n(core_rels, core_cols)
        else:
            raise ValueError(f"unknown solver: {solver}")

    peeled_solved = 0
    peeled_skipped = 0
    for p, coeff, row, rhs in reversed(peel_stack):
        if any(q not in sol for q in row if q != p):
            peeled_skipped += 1
            continue
        acc = rhs
        for q, qv in row.items():
            if q != p:
                acc = (acc - qv * sol[q]) % N
        sol[p] = (acc * pow(coeff, -1, N)) % N
        peeled_solved += 1

    return sol, {
        "solver": chosen,
        "core_rows": len(core_rels),
        "core_cols": len(core_cols),
        "peeled_solved": peeled_solved,
        "peeled_skipped": peeled_skipped,
    }


def verify_ss128_relations(rels, sol):
    verified = 0
    skipped = 0
    for idx, (e_val, terms) in enumerate(rels):
        if any(p not in sol for p in terms):
            skipped += 1
            continue
        acc = sum(c * sol[p] for p, c in terms.items()) % N
        if acc != (e_val % N):
            raise ValueError(f"relation {idx} residual nonzero mod N: got {acc}, expected {e_val % N}")
        verified += 1
    return verified, skipped


def build_ss128_table_dict(sol, r_min_map=None):
    logs = {}
    for p in sorted(sol):
        r_min = r_min_map[p] if (r_min_map is not None and p in r_min_map) else _sqrt_neg1_mod_p(p)
        logs[(p, r_min)] = sol[p] % N
        logs[(p, p - r_min)] = 0
    return {"logs": logs, "log_g": 1}


def _build_table_main(argv):
    ap = argparse.ArgumentParser(
        prog="solve_ss128.py build-table",
        description="Collect Z[i] relations, solve antisymmetric logs mod N, and write SS128FB1 table",
    )
    ap.add_argument("--out", type=str, required=True, help="Output SS128FB1 table path (atomic write)")
    bound_grp = ap.add_mutually_exclusive_group()
    bound_grp.add_argument("--max-prime", type=int, default=None, help="Inclusive factor-base prime bound B (p == 1 mod 4)")
    bound_grp.add_argument("--max-prime-bits", type=int, default=16, help="Exclusive bit-length bound: p < 2^bits (default: 16)")
    ap.add_argument("--seed", type=int, default=None, help="PRNG seed for relation collection")
    ap.add_argument("--batch-size", type=int, default=512, help="Lifts per Bernstein batch (default: 512)")
    ap.add_argument("--max-trials", type=int, default=50_000_000, help="Max g_T^e lifts to test (0 skips collection)")
    ap.add_argument("--extra-rels", type=int, default=16, help="Surplus relations above factor-base size (default: 16)")
    ap.add_argument("--rels-out", type=str, default="", help="Save collected relations (e:p,sgn*mult,...) for resume/pooling")
    ap.add_argument("--from-rels", type=str, action="append", default=[], help="Load pre-collected relations file (repeatable)")
    ap.add_argument("--solver", choices=("auto", "gauss", "bwc"), default="auto", help="Linear solver mod N (default: auto)")
    ap.add_argument("--solve-mat", type=str, default="", help="Path to solve_mat_gfr binary (default: ../ss_k2/solve_mat_gfr)")
    ap.add_argument("--verify-rels", action="store_true", help="Verify every solved relation residual is 0 mod N before saving")
    ap.add_argument("--verify-solves", type=int, default=0, help="Solve K planted targets via solve_ss128 after saving")
    args = ap.parse_args(argv)

    if args.max_prime is not None:
        max_prime = args.max_prime
    else:
        if not (3 <= args.max_prime_bits <= 31):
            print(f"ERROR: --max-prime-bits must be in [3, 31], got {args.max_prime_bits}", file=sys.stderr)
            return 1
        max_prime = (1 << args.max_prime_bits) - 1
    if max_prime < 5 or max_prime >= (1 << 32):
        print(f"ERROR: max prime bound must be in [5, 2^32 - 1], got {max_prime}", file=sys.stderr)
        return 1
    if args.batch_size <= 0 or args.extra_rels < 0 or args.max_trials < 0 or args.verify_solves < 0:
        print("ERROR: --batch-size must be > 0 and --extra-rels/--max-trials/--verify-solves must be >= 0", file=sys.stderr)
        return 1

    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(1, 1 << 64)
    try:
        rels = _load_relations(args.from_rels, max_prime=max_prime) if args.from_rels else []
    except Exception as exc:
        print(f"ERROR loading relations: {exc}", file=sys.stderr)
        return 1
    if args.from_rels:
        print(f"Loaded {len(rels):,} unique relations from {len(args.from_rels)} file(s)", file=sys.stderr, flush=True)

    fb_primes = None
    r_min_map = None
    target_rels = 0
    if args.max_trials > 0:
        fb_primes = _primes_1mod4_upto(max_prime)
        if not fb_primes:
            print(f"ERROR: no primes p == 1 mod 4 up to {max_prime}", file=sys.stderr)
            return 1
        target_rels = len(fb_primes) + args.extra_rels
        if len(rels) < target_rels:
            r_min_map = {p: _sqrt_neg1_mod_p(p) for p in fb_primes}
    if args.max_trials > 0 and len(rels) < target_rels:
        print(
            f"Collecting ss-128 relations: B={max_prime:,} ({len(fb_primes):,} split primes), "
            f"target={target_rels:,}, seed={seed}, fast={'on' if _FAST_LIB is not None else 'off'}",
            file=sys.stderr,
            flush=True,
        )

        def _progress(cur, tgt, lifts, norms, dt):
            rate = norms / dt if dt > 0 else 0.0
            print(
                f"  [collect] {cur:,}/{tgt:,} rels | {lifts:,} lifts ({norms:,} norms, {rate:,.0f} norms/s) | {dt:.1f}s",
                file=sys.stderr,
                flush=True,
            )

        rels, stats = collect_ss128_relations(
            max_prime=max_prime,
            target_rels=target_rels,
            existing_rels=rels,
            seed=seed,
            batch_size=args.batch_size,
            max_trials=args.max_trials,
            fb_primes=fb_primes,
            r_min_map=r_min_map,
            progress_cb=_progress,
        )
        rate = stats["norms"] / stats["elapsed_s"] if stats["elapsed_s"] > 0 else 0.0
        print(
            f"Collected {stats['collected_new']:,} new rels (total {len(rels):,}) in {stats['elapsed_s']:.2f}s "
            f"({stats['lifts']:,} lifts, {stats['norms']:,} norms, {rate:,.0f} norms/s)",
            file=sys.stderr,
            flush=True,
        )

    if not rels:
        print("ERROR: insufficient relations (0 collected/loaded)", file=sys.stderr)
        return 1

    if args.rels_out:
        _save_relations(rels, args.rels_out)
        print(f"Saved {len(rels):,} relations -> {args.rels_out}", file=sys.stderr, flush=True)

    if args.max_trials > 0 and len(rels) < target_rels:
        print(
            f"ERROR: insufficient relations collected: got {len(rels):,} < target {target_rels:,} "
            f"(exhausted max_trials={args.max_trials:,})",
            file=sys.stderr,
        )
        return 1

    solve_mat_path = args.solve_mat if args.solve_mat else _default_solve_mat_path()
    try:
        t_sol = time.time()
        sol, info = _solve_ss128_relations(rels, solver=args.solver, solve_mat_path=solve_mat_path)
        dt_sol = time.time() - t_sol
    except Exception as exc:
        print(f"ERROR solving linear system mod N: {exc}", file=sys.stderr)
        return 1
    if not sol:
        print("ERROR: linear solver produced 0 solved primes", file=sys.stderr)
        return 1
    print(
        f"Solved {len(sol):,} split primes via {info['solver']} in {dt_sol:.2f}s "
        f"(core={info['core_rows']:,}x{info['core_cols']:,}, peeled={info['peeled_solved']:,}, "
        f"isolated_skipped={info['peeled_skipped']:,})",
        file=sys.stderr,
        flush=True,
    )

    if args.verify_rels:
        try:
            n_ok, n_skip = verify_ss128_relations(rels, sol)
        except Exception as exc:
            print(f"ERROR relation verification failed: {exc}", file=sys.stderr)
            return 1
        print(f"Verified {n_ok:,}/{len(rels):,} relations == 0 mod N (skipped {n_skip:,} with isolated unsolved primes)", file=sys.stderr, flush=True)

    tbl = build_ss128_table_dict(sol, r_min_map=r_min_map)
    save_ss128_table(tbl, args.out)
    print(f"Wrote SS128FB1 table ({len(tbl['logs']):,} entries, log_g=1) -> {args.out}", file=sys.stderr, flush=True)

    if args.verify_solves > 0:
        loaded = load_ss128_table(args.out)
        verify_rng = random.Random(seed ^ 0xA5A55A5A)
        fb_bits = max_prime.bit_length()
        cache = {}
        for i in range(args.verify_solves):
            d_true = verify_rng.randrange(2, N)
            q_pt = s128.ec_mul(d_true, (s128.GX, s128.GY))
            t0 = time.time()
            try:
                d_got = solve_ss128(
                    q_pt[0], q_pt[1], loaded,
                    max_prime_bits=fb_bits, max_trials=500_000, fb_prod_cache=cache,
                )
            except Exception as exc:
                print(f"ERROR verify-solves target {i + 1}/{args.verify_solves} failed: {exc}", file=sys.stderr)
                return 1
            if d_got != d_true:
                print(f"ERROR verify-solves mismatch on target {i + 1}: got {d_got:x}, expected {d_true:x}", file=sys.stderr)
                return 1
            print(f"  [verify-solve] {i + 1}/{args.verify_solves} OK ({(time.time() - t0) * 1e3:.1f} ms)", file=sys.stderr, flush=True)
    return 0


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

    # Test offline table builder helpers (peeling, isolated pair guard, rel I/O, Gauss mod N, log_g=1 solve)
    iso_rels = [
        (10, {5: 1, 13: 1}),       # isolated pair -> must remain unsolved (not falsely assigned!)
        (107, {17: 1, 29: 2}),     # coupled to core (17=27, 29=40, 37=60) -> solved via back-substitution
        (100, {29: 1, 37: 1}),
        (260, {29: 2, 37: 3}),
        (160, {29: 1, 37: 2}),
    ]
    sol_iso, iso_info = _solve_ss128_relations(iso_rels, solver="gauss")
    assert 5 not in sol_iso and 13 not in sol_iso, f"isolated pair leaked: {sol_iso}"
    assert sol_iso == {17: 27, 29: 40, 37: 60}, sol_iso
    assert iso_info["peeled_solved"] == 1 and iso_info["peeled_skipped"] == 1
    assert verify_ss128_relations(iso_rels, sol_iso) == (4, 1)

    with tempfile.TemporaryDirectory() as td:
        rp = Path(td) / "rels.txt"
        _save_relations(iso_rels, rp)
        reloaded_rels = _load_relations([rp], max_prime=100)
        assert reloaded_rels == iso_rels, (reloaded_rels, iso_rels)

        # Verify real linear solver + SS128FB1 writer (log_g=1) + lift_log_from_table recovery on d > 1
        d_bt = 1337
        q_bt = s128.ec_mul(d_bt, (s128.GX, s128.GY))
        phi_g_bt, g_t_bt = _get_gt_consts()
        qt_bt = _fast_tate_pairing(q_bt) if _FAST_LIB is not None else s128.tate_pairing(q_bt, phi_g_bt)
        bt_rng = random.Random(20270102)
        e_bt_start = bt_rng.randrange(1, N)
        lim_bt = 100000
        sv_bt = bytearray(b"\x01") * lim_bt
        sv_bt[0:2] = b"\x00\x00"
        for p_i in range(2, math.isqrt(lim_bt) + 1):
            if sv_bt[p_i]:
                sv_bt[p_i * p_i : lim_bt : p_i] = b"\x00" * ((lim_bt - 1 - p_i * p_i) // p_i + 1)
        fb_bt_list = [p_i for p_i in range(5, lim_bt, 4) if sv_bt[p_i]]
        fb_bt_prod = _product_tree(fb_bt_list)[-1][0]
        fc_bt = _FastCtx(_FAST_LIB, {(p_i, 1): 0 for p_i in fb_bt_list}, 0) if _FAST_LIB is not None else None
        cand_bt = s128.fp2_mul(qt_bt, s128.fp2_pow(g_t_bt, e_bt_start))
        zs_bt, es_bt = [], []
        for off in range(1024):
            zs_bt.append(cand_bt)
            es_bt.append((e_bt_start + off) % N)
            cand_bt = s128.fp2_mul(cand_bt, g_t_bt)
        cs_bt = _fast_t2_compress_batch(zs_bt) if _FAST_LIB is not None else s128.t2_compress_batch(zs_bt)
        bases_bt = _fast_gauss_lift_batch([c for c in cs_bt if c is not None]) if _FAST_LIB is not None else [s128.gauss_lift_t2_basis(c) for c in cs_bt if c is not None]
        cands_bt, norms_bt = [], []
        bi_bt = 0
        for e_here, c_val in zip(es_bt, cs_bt):
            if c_val is None:
                continue
            vb, ub = bases_bt[bi_bt]
            bi_bt += 1
            for a0, b0 in (vb, ub, (ub[0] + vb[0], ub[1] + vb[1]), (ub[0] - vb[0], ub[1] - vb[1])):
                if a0 == 0 and b0 == 0:
                    continue
                g0 = math.gcd(abs(a0), abs(b0))
                a1, b1 = a0 // g0, b0 // g0
                if (b1 % P) == 0:
                    continue
                nrm = s128.norm_qi(a1, b1)
                n_odd = nrm >> ((nrm & -nrm).bit_length() - 1) if (nrm & 1) == 0 else nrm
                if n_odd <= 1:
                    continue
                cands_bt.append((e_here, a1, b1, n_odd))
                norms_bt.append(n_odd)
        cofs_bt = _fast_batch_strip_product(fc_bt, norms_bt, 64) if fc_bt is not None else None
        if cofs_bt is None:
            cofs_bt = _batch_strip_product(norms_bt, fb_bt_prod, 64)
        hit_e = None
        hit_terms = None
        hit_max_p = 0
        for idx in sorted(range(len(cands_bt)), key=lambda i: cofs_bt[i])[:80]:
            e_here, a1, b1, n_odd = cands_bt[idx]
            cof = cofs_bt[idx]
            if cof.bit_length() > 92:
                continue
            if cof.bit_length() > 31 and s128.is_prime(cof):
                continue
            if factor_if_smooth(cof, max_prime_bits=31) is None:
                continue
            facs_bt = factor_if_smooth(n_odd, max_prime_bits=31)
            if facs_bt is not None and facs_bt and all((pv & 3) == 1 and pv < (1 << 31) for pv in facs_bt):
                t_bt = {}
                for pv, mult in facs_bt.items():
                    rm = _sqrt_neg1_mod_p(pv)
                    rr = (a1 * pow(b1, -1, pv)) % pv
                    t_bt[pv] = mult if rr == rm else -mult
                hit_e = e_here
                hit_terms = t_bt
                hit_max_p = max(t_bt)
                break
        assert hit_terms is not None, "failed to find 31b-smooth lift for build-table selftest"
        # Plant exact x_p consistent with log_g=1 and Q = d_bt * G on the hit primes
        planted = {}
        hp_list = sorted(hit_terms)
        for pv in hp_list[1:]:
            planted[pv] = bt_rng.randrange(1, N)
        acc_known = sum(hit_terms[pv] * planted[pv] for pv in hp_list[1:]) % N
        p0 = hp_list[0]
        planted[p0] = (((d_bt + hit_e) - acc_known) * pow(hit_terms[p0] % N, -1, N)) % N
        # Build full-rank random sparse relations over hp_list so the real linear solver recovers planted x_p
        bt_rels = []
        for _ in range(len(hp_list) + 8):
            row_t = {pv: bt_rng.choice((-2, -1, 1, 2)) for pv in hp_list}
            rhs_e = sum(cv * planted[pv] for pv, cv in row_t.items()) % N
            bt_rels.append((rhs_e, row_t))
        bt_sol, _ = _solve_ss128_relations(bt_rels, solver="gauss")
        assert bt_sol == planted
        assert verify_ss128_relations(bt_rels, bt_sol) == (len(bt_rels), 0)
        bt_tbl = build_ss128_table_dict(bt_sol)
        assert bt_tbl["log_g"] == 1
        bt_path = Path(td) / "bt.bin"
        save_ss128_table(bt_tbl, bt_path)
        bt_loaded = load_ss128_table(bt_path)
        assert bt_loaded["log_g"] == 1
        lq_bt = lift_log_from_table(
            qt_bt, g_t_bt, bt_loaded,
            max_prime_bits=hit_max_p.bit_length(), max_trials=1024,
            log_g=1, seed=20270102, use_fast=False,
        )
        assert lq_bt == d_bt, f"build-table lift mismatch: {lq_bt} != {d_bt}"
        assert (lq_bt * _inv_log_g(bt_loaded["log_g"])) % N == d_bt

    print("[PASS] SS128FB1 round-trip, C_2 OneMissTable, batch strip, Z[i] ideals & build-table pipeline verified!" + (" (C++20/GMP parity OK!)" if _FAST_LIB is not None else " (pure-Python)"))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "build-table":
        raise SystemExit(_build_table_main(sys.argv[2:]))
    ap = argparse.ArgumentParser(description="ss-128 T_2(F_p) 2D Gauss lift solver (also supports 'build-table' subcommand)")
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
