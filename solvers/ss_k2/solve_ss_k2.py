#!/usr/bin/env python3
"""Unified end-to-end Even(4,2) Conjugation NFS solver & SSK2FB01 table builder for ss-k2 curves.

Supports all broken supersingular k=2 targets on ecdlp.live:
  ss-128, ss-192, ss-224, ss-256, ss-320

Commands:
  build-table  Map a solved (mat/sm/col_map/solution) into a compact binary SSK2FB01 log table
               with cached virtual log of g_T = e_n(G, phi(G)).
  solve        Recover private key d from Q = (Qx, Qy) using the SSK2FB01 table via:
                 Tate pairing -> T_2(F_p) -> side-0 2D rational lift (tiny curves, p <= 80b)
                 or side-1 exact integer 4D LLL + recursive las_cpu descent (ss-128+).
  serve        Preload SSK2FB01 table, print 'ready', and answer 'Qx Qy' hex lines on stdin.
  selftest     Offline end-to-end verification of table round-trip, virtual log consistency,
               and blind scalar recovery d*G == Q (plus Sylvester/LLL unit checks).
"""
from __future__ import annotations

import argparse
from collections import Counter
import ctypes
import math
import os
from pathlib import Path
import platform
import random
import struct
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from filter_ss_k2 import Even42SmCtx, _poly_pow_mod, parse_rel_line  # noqa: E402
from polyselect_ss_k2 import verify_poly  # noqa: E402
from ss_k2_curves import SsK2Curve, _is_prime  # noqa: E402

MAGIC = b"SSK2FB01"
DEFAULT_LAS = HERE.parent / "cp3_240" / "las_cpu"
_COMBOS_4D = [
    (c0, c1, c2, c3)
    for c0 in (-1, 0, 1)
    for c1 in (-1, 0, 1)
    for c2 in (-1, 0, 1)
    for c3 in (-1, 0, 1)
    if (c0, c1, c2, c3) > (0, 0, 0, 0)
]


def _load_ss_k2_fast():
    if os.environ.get("SSK2_NO_FAST") == "1":
        return None
    ext = "dylib" if platform.system() == "Darwin" else "so"
    lib_path = HERE / f"libss_k2_fast.{ext}"
    if not lib_path.exists():
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
    except OSError:
        return None

    c_str = ctypes.c_char_p
    vp = ctypes.c_void_p
    u32 = ctypes.c_uint32
    u64 = ctypes.c_uint64
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    u32_p = ctypes.POINTER(u32)
    u64_p = ctypes.POINTER(u64)

    lib.ss_k2_int_lll_4d_hex.argtypes = [c_str, c_str, ctypes.c_size_t]
    lib.ss_k2_int_lll_4d_hex.restype = ctypes.c_int

    lib.ss_k2_fast_res_even4_deg3_hex.argtypes = [c_str, c_str, ctypes.c_size_t]
    lib.ss_k2_fast_res_even4_deg3_hex.restype = ctypes.c_int

    lib.ss_k2_ctx_create.argtypes = [
        c_str, c_str, c_str, c_str, c_str,
        c_str, c_str, c_str, c_str, c_str,
        c_str, c_str, c_str, c_str, c_str,
        c_str, c_str, ctypes.c_int, ctypes.c_int,
        u32, u32_p, u32_p, u32, u64_p,
        c_str, c_str, c_str,
        u32, u8_p, u32_p, u32_p, c_str,
        u32, u32, ctypes.c_int, ctypes.c_int, u32, u32, ctypes.c_int,
    ]
    lib.ss_k2_ctx_create.restype = vp

    lib.ss_k2_ctx_free.argtypes = [vp]
    lib.ss_k2_ctx_free.restype = None

    lib.ss_k2_ctx_lookup_vlog.argtypes = [vp, ctypes.c_uint8, u32, u32, c_str, ctypes.c_size_t]
    lib.ss_k2_ctx_lookup_vlog.restype = ctypes.c_int

    lib.ss_k2_descend_ideal.argtypes = [vp, ctypes.c_uint8, u32, u32, c_str, ctypes.c_size_t]
    lib.ss_k2_descend_ideal.restype = ctypes.c_int

    lib.ss_k2_find_vlog.argtypes = [
        vp, c_str, c_str, c_str, c_str, c_str, ctypes.c_int,
        u64, u32, u32, c_str, ctypes.c_size_t,
        u64_p, u64_p, u64_p, u64_p,
    ]
    lib.ss_k2_find_vlog.restype = ctypes.c_int
    return lib


_SSK2_FAST_LIB = _load_ss_k2_fast()


# ---------------- Compact Binary Table (SSK2FB01) ----------------
def save_table(
    path: Path,
    cid: str,
    n: int,
    nb: int,
    log_g: int,
    sm_logs: Tuple[int, int, int],
    vlogs: Dict[Tuple[int, int, int], int],
) -> None:
    cid_b = cid.encode("ascii")
    out = bytearray()
    out += MAGIC
    out += struct.pack("<BII", len(cid_b), nb, len(vlogs))
    out += cid_b
    out += (n % (1 << (8 * nb))).to_bytes(nb, "little")
    out += (log_g % n).to_bytes(nb, "little")
    for s in sm_logs:
        out += (s % n).to_bytes(nb, "little")
    for (side, p, r), lv in vlogs.items():
        out += struct.pack("<BII", side, p, r)
        out += (lv % n).to_bytes(nb, "little")
    path.write_bytes(bytes(out))


def load_table(path: Path) -> dict:
    data = Path(path).read_bytes()
    if len(data) < 17 or data[:8] != MAGIC:
        raise ValueError(f"invalid SSK2FB01 magic in {path}")
    off = 8
    cid_len, nb, n_entries = struct.unpack_from("<BII", data, off)
    off += 9
    cid = data[off : off + cid_len].decode("ascii")
    off += cid_len
    n = int.from_bytes(data[off : off + nb], "little")
    off += nb
    log_g = int.from_bytes(data[off : off + nb], "little")
    off += nb
    sm_logs = tuple(int.from_bytes(data[off + i * nb : off + (i + 1) * nb], "little") for i in range(3))
    off += 3 * nb
    rec_sz = 9 + nb
    if off + n_entries * rec_sz != len(data):
        raise ValueError(f"SSK2FB01 size mismatch: got {len(data)}, expected {off + n_entries * rec_sz}")
    vlogs: Dict[Tuple[int, int, int], int] = {}
    mv = memoryview(data)
    for _ in range(n_entries):
        side, p, r = struct.unpack_from("<BII", mv, off)
        off += 9
        lv = int.from_bytes(mv[off : off + nb], "little")
        off += nb
        vlogs[(side, p, r)] = lv
    return {"cid": cid, "n": n, "log_g": log_g, "sm_logs": sm_logs, "vlogs": vlogs}


# ---------------- Fast Factoring / Smoothness Check ----------------
def _rho_split(n: int) -> int:
    if (n & 1) == 0:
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
    return n


def _small_primes(limit: int = 2000) -> List[int]:
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, math.isqrt(limit) + 1):
        if sieve[i]:
            sieve[i * i : limit + 1 : i] = b"\x00" * ((limit - i * i) // i + 1)
    return [i for i, ok in enumerate(sieve) if ok]


_SPRIMES = _small_primes(2000)


def factor_if_smooth(val: int, max_p: int, fb_primes: Optional[set] = None) -> Optional[List[int]]:
    """Factor |val| completely if every prime factor <= max_p (and in fb_primes if supplied)."""
    n = abs(val)
    if n == 0:
        return None
    facs: List[int] = []
    for p in _SPRIMES:
        if p > max_p:
            break
        while n % p == 0:
            facs.append(p)
            n //= p
        if n == 1:
            return facs
    stack = [n]
    while stack:
        x = stack.pop()
        if x == 1:
            continue
        if _is_prime(x):
            if x > max_p or (fb_primes is not None and x > 2 and x not in fb_primes):
                return None
            facs.append(x)
            continue
        d = _rho_split(x)
        if d == x:
            return None
        stack.append(d)
        stack.append(x // d)
    return facs


def rational_reconstruct_half(w: int, p: int) -> Tuple[int, int]:
    """Shortest (u, v) with v > 0, gcd(|u|, v) == 1, u == v*w (mod p), |u|, v <= sqrt(p)."""
    w %= p
    if w == 0:
        return 0, 1
    limit = math.isqrt(p)
    r0, r1 = p, w
    t0, t1 = 0, 1
    while r1 > limit:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        t0, t1 = t1, t0 - q * t1
    u, v = r1, t1
    if v < 0:
        u, v = -u, -v
    return u, v


# ---------------- Virtual Log Evaluation & Table Build ----------------
def eval_rel_vlog(
    sm_ctx: Even42SmCtx,
    vlogs: Dict[Tuple[int, int, int], int],
    sm_logs: Tuple[int, int, int],
    a: int,
    b: int,
    p0: List[int],
    p1: List[int],
) -> Optional[int]:
    N = sm_ctx.N
    folded = sm_ctx.fold_relation_exact(a, b, p0, p1)
    if folded is None:
        return None
    acc = 0
    for k, w in folded.items():
        lv = vlogs.get(k)
        if lv is None:
            return None
        acc = (acc + w * lv) % N
    s0, s1, s2 = sm_ctx.compute_sm_odd(a, b)
    acc = (acc + s0 * sm_logs[0] + s1 * sm_logs[1] + s2 * sm_logs[2]) % N
    return acc


def load_solution_hex(path: Path) -> List[int]:
    out = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if s:
            out.append(int(s, 16))
    return out


def load_col_map(path: Path) -> Tuple[str, int, int, List[Tuple[int, int, int]]]:
    lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    cid, ncols_s, nsm_s = lines[0].split()
    cols = []
    for ln in lines[1:]:
        side, p, r = ln.split()
        cols.append((int(side), int(p), int(r)))
    assert len(cols) == int(ncols_s)
    return cid, int(ncols_s), int(nsm_s), cols


def propagate_known_logs(
    sm_ctx: Even42SmCtx,
    rel_paths: List[Path],
    vlogs: Dict[Tuple[int, int, int], int],
    sm_logs: Tuple[int, int, int],
    rounds: int = 8,
) -> int:
    """Propagate logs from solved core outward to 1-missing-ideal relations (massively boosts coverage)."""
    N = sm_ctx.N
    rels = []
    for rp in rel_paths:
        with open(rp, "r", encoding="utf-8") as fh:
            for ln in fh:
                parsed = parse_rel_line(ln)
                if parsed is None:
                    continue
                a, b, p0, p1 = parsed
                folded = sm_ctx.fold_relation_exact(a, b, p0, p1)
                if folded:
                    rels.append((a, b, folded))
    added_total = 0
    for rnd in range(rounds):
        added = 0
        for a, b, folded in rels:
            missing = []
            for k, w in folded.items():
                if k not in vlogs:
                    missing.append((k, w))
                    if len(missing) > 1:
                        break
            if len(missing) != 1:
                continue
            mk, mw = missing[0]
            if abs(mw) != 1:
                continue
            acc = 0
            for k, w in folded.items():
                if k != mk:
                    acc = (acc + w * vlogs[k]) % N
            s0, s1, s2 = sm_ctx.compute_sm_odd(a, b)
            acc = (acc + s0 * sm_logs[0] + s1 * sm_logs[1] + s2 * sm_logs[2]) % N
            vlogs[mk] = (-acc if mw == 1 else acc) % N
            added += 1
        added_total += added
        if added == 0:
            break
    return added_total


def _product_tree(vals: List[int]) -> List[List[int]]:
    tree = [vals]
    cur = vals
    while len(cur) > 1:
        nxt = [cur[i] * cur[i + 1] if i + 1 < len(cur) else cur[i] for i in range(0, len(cur), 2)]
        tree.append(nxt)
        cur = nxt
    return tree


def _batch_smooth_filter(norms: List[int], fb_prod: int) -> List[int]:
    """Exact Bernstein product/remainder-tree screen: return indices whose odd/FB part divides fb_prod^k.

    Removes all prime powers in s0_primes (incl. 2) in O(batch * log^2) without ever running Pollard rho
    on non-smooth composites. For 128b norms with 17k FB primes, screens thousands of norms/sec in Python.
    """
    if not norms:
        return []
    tree = _product_tree(norms)
    rems = [fb_prod % tree[-1][0]]
    for level in range(len(tree) - 2, -1, -1):
        nodes = tree[level]
        nxt = []
        for i, v in enumerate(nodes):
            r = rems[i >> 1]
            nxt.append(r % v)
        rems = nxt
    hits = []
    for i, (n, r) in enumerate(zip(norms, rems)):
        # Repeated squaring mod n checks if every prime factor of n divides fb_prod:
        # pow(r, 2^k, n) == 0 iff rad(n) | fb_prod (here 2^8 = 256 covers prime powers up to p^256!).
        if pow(r, 256, n) == 0:
            hits.append(i)
    return hits


def build_side0_table_vlog(
    sm_ctx: Even42SmCtx,
    m_root: Tuple[int, int],
    vlogs: Dict[Tuple[int, int, int], int],
    sm_logs: Tuple[int, int, int],
    z: Tuple[int, int],
    max_trials: int = 500000,
    seed: int = 1,
    g_t: Optional[Tuple[int, int]] = None,
    log_g: Optional[int] = None,
    batch_size: int = 2048,
    fb_prod_cache: Optional[List[int]] = None,
) -> Optional[Tuple[int, int]]:
    """Compute virtual log of z in G_N via randomized side-0 linear lift z * g_T^e ~ u - v*m.

    Uses incremental stepping (1 fp2_mul per trial) and Bernstein remainder-tree smoothness
    screening over the side-0 factor base (never calls Pollard rho on non-smooth composites).
    """
    curve = sm_ctx.curve
    P = sm_ctx.P
    N = sm_ctx.N
    Y0, _, Y2 = sm_ctx.poly["Y"]
    inv_m1 = pow(m_root[1], -1, P)

    s0_primes = {p for (side, p, _r) in vlogs if side == 0}
    if not s0_primes:
        return None
    max_p0 = max(s0_primes)
    if fb_prod_cache is not None and fb_prod_cache:
        fb_prod = fb_prod_cache[0]
    else:
        fb_all = sorted(s0_primes | {2})
        # Balanced tree product is much faster than linear math.prod for large lists
        fb_prod = _product_tree(fb_all)[-1][0]
        if fb_prod_cache is not None:
            fb_prod_cache.append(fb_prod)

    rng = random.Random(seed)
    # Randomize starting point once, then step incrementally by 1 fp2_mul per candidate!
    if g_t is not None and log_g is not None:
        e_cur = rng.randrange(1, N)
        step = g_t
        cand = curve.fp2_mul(z, curve.fp2_pow(g_t, e_cur))
        is_log_g = False
    else:
        e_cur = rng.randrange(1, N)
        step = z
        cand = curve.fp2_pow(z, e_cur)
        is_log_g = True

    checked = 0
    one_miss: Dict[Tuple[int, int, int], Tuple[int, int]] = {}
    while checked < max_trials:
        b_cands = []
        b_norms = []
        lim = min(batch_size, max_trials - checked)
        for _ in range(lim):
            checked += 1
            if cand[1] != 0:
                u_fp = cand[0]
                v_fp = (cand[1] * inv_m1) % P
                w = (u_fp * pow(v_fp, -1, P)) % P
                a, b = rational_reconstruct_half(w, P)
                a_c, b_c = a, -b
                if math.gcd(abs(a_c), abs(b_c)) == 1:
                    norm0 = abs(Y2 * a_c * a_c + Y0 * b_c * b_c)
                    if norm0 > 0:
                        b_cands.append((e_cur, a_c, b_c, norm0, checked))
                        b_norms.append(norm0)
            cand = curve.fp2_mul(cand, step)
            e_cur = (e_cur + 1) % N
        for idx in _batch_smooth_filter(b_norms, fb_prod):
            e_hit, a_c, b_c, norm0, try_num = b_cands[idx]
            facs0 = factor_if_smooth(norm0, max_p0, s0_primes)
            if facs0 is None:
                continue
            folded = sm_ctx.fold_side0_exact(a_c, b_c, facs0)
            missing = [k for k in folded if k not in vlogs]
            if not missing:
                acc = sum(wt * vlogs[k] for k, wt in folded.items()) % N
                # Side-0-only lift lives in K_0, so include ONLY side-0's SM term sm_logs[0]!
                s0, _, _ = sm_ctx.compute_sm_odd(a_c, b_c)
                acc = (acc + s0 * sm_logs[0]) % N
                if not is_log_g:
                    return (acc - e_hit * log_g) % N, try_num
                return (acc * pow(e_hit, -1, N)) % N, try_num
            if len(missing) == 1 and not is_log_g:
                mk = missing[0]
                mc = folded[mk] % N
                if mc == 0:
                    continue
                acc = sum(wt * vlogs[k] for k, wt in folded.items() if k != mk) % N
                s0, _, _ = sm_ctx.compute_sm_odd(a_c, b_c)
                eff_base = (acc + s0 * sm_logs[0] - e_hit * log_g) % N
                prev = one_miss.get(mk)
                if prev is None:
                    one_miss[mk] = (eff_base, mc)
                else:
                    b1, c1 = prev
                    dc = (c1 - mc) % N
                    if dc != 0:
                        log_q = ((eff_base - b1) * pow(dc, -1, N)) % N
                        return (b1 + c1 * log_q) % N, try_num
    return None


# ---------------- Exact 4D Integer LLL, Sylvester Resultant & Side-1 Descent ----------------
def _int_lll_4d_fast(basis: Sequence[Sequence[int]]) -> Optional[List[List[int]]]:
    if _SSK2_FAST_LIB is None:
        return None
    in_b = " ".join(f"{int(x):x}" for row in basis for x in row).encode("ascii")
    cap = max(4096, len(in_b) * 2 + 128)
    out_buf = ctypes.create_string_buffer(cap)
    rc = _SSK2_FAST_LIB.ss_k2_int_lll_4d_hex(in_b, out_buf, cap)
    if rc < -1:
        cap = -rc + 64
        out_buf = ctypes.create_string_buffer(cap)
        rc = _SSK2_FAST_LIB.ss_k2_int_lll_4d_hex(in_b, out_buf, cap)
    if rc < 0:
        return None
    vals = [int(tok, 16) for tok in out_buf.value.decode("ascii").split()]
    if len(vals) != 16:
        return None
    return [vals[i * 4 : (i + 1) * 4] for i in range(4)]


def int_lll_4d(basis: Sequence[Sequence[int]], use_fast: bool = True) -> List[List[int]]:
    """Exact integer-scaled 4x4 LLL (de Weger / Cohen Alg 2.6.7 incremental Bareiss updates)."""
    if use_fast:
        fast_res = _int_lll_4d_fast(basis)
        if fast_res is not None:
            return fast_res
    B = [list(r) for r in basis]
    mu = [[0] * 4 for _ in range(4)]
    d = [1] * 5
    for i in range(4):
        ri = B[i]
        for j in range(i + 1):
            rj = B[j]
            u = ri[0] * rj[0] + ri[1] * rj[1] + ri[2] * rj[2] + ri[3] * rj[3]
            for t in range(j):
                u = (d[t + 1] * u - mu[i][t] * mu[j][t]) // d[t]
            if j < i:
                mu[i][j] = u
            else:
                d[i + 1] = u

    k = 1
    while k < 4:
        # Size-reduce B[k] against B[j] for j = k-1 down to 0 (incremental O(j) row update)
        bk = B[k]
        mk = mu[k]
        for j in range(k - 1, -1, -1):
            dj1 = d[j + 1]
            mkj = mk[j]
            if 2 * abs(mkj) > dj1:
                if mkj >= 0:
                    q = (2 * mkj + dj1) // (2 * dj1)
                else:
                    q = -((2 * (-mkj) + dj1) // (2 * dj1))
                if q:
                    bj = B[j]
                    bk[0] -= q * bj[0]
                    bk[1] -= q * bj[1]
                    bk[2] -= q * bj[2]
                    bk[3] -= q * bj[3]
                    mk[j] -= q * dj1
                    mj = mu[j]
                    for t in range(j):
                        mk[t] -= q * mj[t]
        # Lovasz condition (delta = 0.99): 100 * (d[k+1]*d[k-1] + mu[k][k-1]^2) >= 99 * d[k]^2
        lam = mk[k - 1]
        dk = d[k]
        dk_m1 = d[k - 1]
        dk_p1 = d[k + 1]
        b_new = dk_p1 * dk_m1 + lam * lam
        if 100 * b_new >= 99 * dk * dk:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            mm = mu[k - 1]
            for j in range(k - 1):
                mk[j], mm[j] = mm[j], mk[j]
            for i in range(k + 1, 4):
                mi = mu[i]
                t = mi[k - 1]
                mik = mi[k]
                mi[k - 1] = (lam * t + dk_m1 * mik) // dk
                mi[k] = (dk_p1 * t - lam * mik) // dk
            d[k] = b_new // dk
            k = max(k - 1, 1)
    B.sort(key=lambda r: r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3])
    return B


def sylvester_resultant(f_asc: Sequence[int], g_asc: Sequence[int]) -> int:
    """Exact integer resultant Res(f, g) via Bareiss fraction-free determinant.

    Polynomials are given in ascending degree order: f_asc = [f0, ..., fd].
    """
    df = len(f_asc) - 1
    dg = len(g_asc) - 1
    while df > 0 and f_asc[df] == 0:
        df -= 1
    while dg > 0 and g_asc[dg] == 0:
        dg -= 1
    if df == 0:
        return f_asc[0] ** dg
    if dg == 0:
        return g_asc[0] ** df
    n = df + dg
    f_desc = [f_asc[i] for i in range(df, -1, -1)]
    g_desc = [g_asc[i] for i in range(dg, -1, -1)]
    M: List[List[int]] = []
    for r in range(dg):
        M.append([0] * r + f_desc + [0] * (dg - 1 - r))
    for r in range(df):
        M.append([0] * r + g_desc + [0] * (df - 1 - r))
    sign = 1
    prev = 1
    for k in range(n):
        if M[k][k] == 0:
            sw = next((i for i in range(k + 1, n) if M[i][k] != 0), None)
            if sw is None:
                return 0
            M[k], M[sw] = M[sw], M[k]
            sign = -sign
        piv = M[k][k]
        for i in range(k + 1, n):
            mik = M[i][k]
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * piv - mik * M[k][j]) // prev
        prev = piv
    return sign * M[n - 1][n - 1]


def poly_gcd_mod_p(u: Sequence[int], v: Sequence[int], p: int) -> List[int]:
    """Monic polynomial gcd(u, v) in F_p[x] (ascending degree order)."""

    def trim(a: Sequence[int]) -> List[int]:
        out = [x % p for x in a]
        while out and out[-1] == 0:
            out.pop()
        return out

    uu = trim(u)
    vv = trim(v)
    while vv:
        inv = pow(vv[-1], -1, p)
        vv = [(x * inv) % p for x in vv]
        while len(uu) >= len(vv):
            c = uu[-1]
            sh = len(uu) - len(vv)
            for i, vi in enumerate(vv):
                uu[sh + i] = (uu[sh + i] - c * vi) % p
            uu = trim(uu)
        uu, vv = vv, uu
    if uu:
        inv = pow(uu[-1], -1, p)
        uu = [(x * inv) % p for x in uu]
    return uu


def _batch_strip_product(norms: List[int], fb_prod: int) -> List[int]:
    """Return each norm with all prime factors dividing fb_prod stripped out (up to p^256)."""
    if not norms:
        return []
    tree = _product_tree(norms)
    rems = [fb_prod % tree[-1][0]]
    for lvl in range(len(tree) - 2, -1, -1):
        nodes = tree[lvl]
        rems = [rems[i >> 1] % v for i, v in enumerate(nodes)]
    return [n // math.gcd(n, pow(r, 256, n)) for n, r in zip(norms, rems)]


def fast_res_even4_deg3(c0: int, c2: int, c4: int, h0: int, h1: int, h2: int, h3: int) -> int:
    """Exact Res(c4*x^4 + c2*x^2 + c0, h3*x^3 + h2*x^2 + h1*x + h0) via y = x^2 substitution."""
    q0 = h0 * h0
    q1 = 2 * h0 * h2 - h1 * h1
    q2 = h2 * h2 - 2 * h1 * h3
    q3 = -h3 * h3
    t2 = c4 * q2 - c2 * q3
    t1 = c4 * q1 - c0 * q3
    t0 = c4 * q0
    u1 = c4 * t1 - c2 * t2
    u0 = c4 * t0 - c0 * t2
    return (c4 * u0 * u0 - c2 * u0 * u1 + c0 * u1 * u1) // (c4 * c4)


def exact_side1_ideal_weights(
    c_poly: Sequence[int], hv: Sequence[int], cnt: Dict[int, int]
) -> Optional[List[Tuple[Tuple[int, int, int], int]]]:
    """Compute signed C_2-folded side-1 ideal valuations for h(x) with Hensel check for e > 1."""
    c0, _, c2, _, c4 = c_poly
    deg_h = len(hv) - 1
    while deg_h > 0 and hv[deg_h] == 0:
        deg_h -= 1
    ideals: List[Tuple[Tuple[int, int, int], int]] = []
    for p, e in cnt.items():
        if c4 % p == 0 and (e > 1 or hv[deg_h] % p == 0):
            return None
        gp = poly_gcd_mod_p(c_poly, hv, p)
        if len(gp) != 2:
            return None
        r = (-gp[0]) % p
        if e > 1:
            deriv = (4 * c4 * r * r * r + 2 * c2 * r) % p
            if deriv == 0:
                return None
            mod = p
            rl = r
            for _ in range(e):
                mod *= p
                fv = (c4 * rl * rl * rl * rl + c2 * rl * rl + c0) % mod
                rl = (rl - fv * pow(deriv, -1, mod)) % mod
            pe = p**e
            hval = 0
            for coeff in reversed(hv[: deg_h + 1]):
                hval = (hval * rl + coeff) % pe
            if hval != 0:
                return None
        if r == 0:
            continue
        if r <= (p >> 1):
            ideals.append(((1, p, r), e))
        else:
            ideals.append(((1, p, p - r), -e))
    return ideals


def _unit_test_side1_math() -> None:
    """Quick self-check for Sylvester resultant, fast_res_even4_deg3, C4=9 & 4D integer LLL."""
    c_test = [-11, 0, 15, 0, 5]
    assert sylvester_resultant(c_test, [0, 0, 0, 1]) == (-11) ** 3
    h_test = [7, -3, 2, 1]
    assert sylvester_resultant(c_test, [2 * x for x in h_test]) == 16 * sylvester_resultant(c_test, h_test)
    assert fast_res_even4_deg3(c_test[0], c_test[2], c_test[4], *h_test) == sylvester_resultant(c_test, h_test)
    # Res(c, x^3 - x) = c(0) * c(1) * c(-1) * (-1)^4 (check abs value)
    assert abs(sylvester_resultant(c_test, [0, -1, 0, 1])) == abs((-11) * (5 + 15 - 11) * (5 + 15 - 11))
    # Verify exact LLL on a 128-bit congruence lattice
    p_demo = 0xFFFFFFFD  # small prime stand-in
    w_demo = 123456789
    s2_demo = 19
    B = int_lll_4d([[p_demo, 0, 0, 0], [w_demo, 1, 0, 0], [(-s2_demo) % p_demo, 0, 1, 0], [(w_demo * s2_demo) % p_demo, 0, 0, 1]])
    for hv in B:
        assert ((hv[0] + hv[2] * s2_demo) - (hv[1] + hv[3] * s2_demo) * w_demo) % p_demo == 0
    # Regression test: composite C4 = 9 on ss192_conj42_even.poly handles 3 || rn properly (does not skip 3)
    c192 = [19, 0, -7, 0, 9]
    hv_3 = [9, -18, 11, -2]  # (1 - x)*(3 - x)*(3 - 2x) -> Res = 21*685*781 = 11234685 (3 || rn!)
    rn_3 = abs(fast_res_even4_deg3(c192[0], c192[2], c192[4], *hv_3))
    assert rn_3 == 11234685 and (rn_3 % 3 == 0) and (rn_3 % 9 != 0)
    ids_3 = exact_side1_ideal_weights(c192, hv_3, {3: 1, 5: 1, 7: 1, 11: 1, 71: 1, 137: 1})
    assert ids_3 == [((1, 3, 1), 1), ((1, 5, 2), -1), ((1, 7, 1), 1), ((1, 11, 4), -1), ((1, 71, 34), -1), ((1, 137, 3), 1)], ids_3
    # Projective / multi-valuation at p | C4 is rejected cleanly
    assert exact_side1_ideal_weights(c192, [1, 1, 1, 3], {3: 1}) is None
    assert exact_side1_ideal_weights(c192, hv_3, {3: 2}) is None

    # C++20/GMP vs pure-Python parity tests (when libss_k2_fast is built)
    if _SSK2_FAST_LIB is not None:
        # 1. Exact bit-for-bit 4D LLL parity across ss-128, ss-192, ss-256, ss-320
        for cid_chk in ("ss-128", "ss-192", "ss-256", "ss-320"):
            c_obj = SsK2Curve(cid_chk)
            poly_chk = HERE / "polys" / f"{cid_chk.replace('-', '')}_conj42_even.poly"
            m_chk = verify_poly(cid_chk, poly_chk)
            s2_chk = (-m_chk[1] * m_chk[1]) % c_obj.p
            inv_m1_chk = pow(m_chk[1], -1, c_obj.p)
            gt_chk = c_obj.tate_pairing(c_obj.G)
            w_chk = (gt_chk[0] * pow((gt_chk[1] * inv_m1_chk) % c_obj.p, -1, c_obj.p)) % c_obj.p
            lat_chk = [
                [c_obj.p, 0, 0, 0],
                [w_chk, 1, 0, 0],
                [(-s2_chk) % c_obj.p, 0, 1, 0],
                [(w_chk * s2_chk) % c_obj.p, 0, 0, 1],
            ]
            b_fast = int_lll_4d(lat_chk, use_fast=True)
            b_py = int_lll_4d(lat_chk, use_fast=False)
            assert b_fast == b_py, f"4D LLL parity mismatch on {cid_chk}"

        # 2. fast_res_even4_deg3 parity on C++ vs Python
        out_r = ctypes.create_string_buffer(256)
        in_r = " ".join(f"{x:x}" for x in (19, -7, 9, 9, -18, 11, -2)).encode("ascii")
        assert _SSK2_FAST_LIB.ss_k2_fast_res_even4_deg3_hex(in_r, out_r, 256) > 0
        assert int(out_r.value.decode("ascii"), 16) == fast_res_even4_deg3(19, -7, 9, 9, -18, 11, -2)

        # Verify end-to-end Side1DescentCtx.find_vlog C++ vs pure-Python parity on ss-128 (known smooth step at offset 1334)
        p128_path = HERE / "polys" / "ss128_conj42_even.poly"
        sm128 = Even42SmCtx("ss-128", p128_path)
        m128 = verify_poly("ss-128", p128_path)
        c128 = sm128.curve
        g_t128 = c128.tate_pairing(c128.G)
        k_e2e = 42
        q_e2e = c128.ec_mul(k_e2e, c128.G)
        q_t128 = c128.tate_pairing(q_e2e)
        log_g_e2e = 0x112233445566778899AABBCCDDEEFF % sm128.N
        sm_logs_e2e = (101, 202, 303)
        c_poly128 = [sm128.C0, 0, sm128.C2, 0, sm128.C4]
        s2_128 = (-m128[1] * m128[1]) % sm128.P
        inv_m1_128 = pow(m128[1], -1, sm128.P)

        e_py_s = random.Random(7).randrange(1, sm128.N)
        sm_st = 7
        words_c = []
        for _ in range(6):
            sm_st = (sm_st + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
            z_c = ((sm_st ^ (sm_st >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
            z_c = ((z_c ^ (z_c >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
            words_c.append(z_c ^ (z_c >> 31))
        e_cpp_s = (sum(w_c << (64 * i) for i, w_c in enumerate(words_c)) % (sm128.N - 1)) + 1

        eh = (e_py_s + 1334) % sm128.N
        cand_hit = c128.fp2_mul(q_t128, c128.fp2_pow(g_t128, eh))
        v_fp = (cand_hit[1] * inv_m1_128) % sm128.P
        w_hit = (cand_hit[0] * pow(v_fp, -1, sm128.P)) % sm128.P
        B_hit = int_lll_4d([[sm128.P, 0, 0, 0], [w_hit, 1, 0, 0], [(-s2_128) % sm128.P, 0, 1, 0], [(w_hit * s2_128) % sm128.P, 0, 0, 1]], use_fast=True)
        hit_hv = None
        hit_ids = None
        for a0, a1, a2, a3 in _COMBOS_4D:
            hv = [a0 * B_hit[0][j] + a1 * B_hit[1][j] + a2 * B_hit[2][j] + a3 * B_hit[3][j] for j in range(4)]
            if hv[3] == 0 or math.gcd(sm128.C4, abs(hv[3])) != 1:
                continue
            rn = abs(fast_res_even4_deg3(sm128.C0, sm128.C2, sm128.C4, *hv))
            if rn == 0 or (rn & 1) == 0 or (rn % sm128.C4) == 0:
                continue
            facs = factor_if_smooth(rn, 1 << 28)
            if facs is not None:
                ids = exact_side1_ideal_weights(c_poly128, hv, Counter(facs))
                if ids and any(k[0] == 1 for k, _ in ids):
                    hit_hv, hit_ids = hv, ids
                    break
        assert hit_hv is not None and hit_ids is not None

        e2e_vlogs: Dict[Tuple[int, int, int], int] = {}
        pw1 = _poly_pow_mod([x % sm128.N2 for x in hit_hv], sm128.exp1, sm128.f1, sm128.N2)
        sm_term = ((pw1[1] // sm128.N) * sm_logs_e2e[1] + (pw1[3] // sm128.N) * sm_logs_e2e[2]) % sm128.N
        piv_i = 0
        acc_known = 0
        for i, (k, w) in enumerate(hit_ids):
            if i == piv_i:
                continue
            e2e_vlogs[k] = (k[1] * 1337 + k[2]) % sm128.N
            acc_known = (acc_known + w * e2e_vlogs[k]) % sm128.N
        pk, pw = hit_ids[piv_i]
        target_sum = ((k_e2e + eh) * log_g_e2e) % sm128.N
        e2e_vlogs[pk] = ((target_sum - acc_known - sm_term) * pow(pw % sm128.N, -1, sm128.N)) % sm128.N

        ctx_e2e = Side1DescentCtx(
            sm128, p128_path, m128, e2e_vlogs, sm_logs_e2e, strip_bits=18, cof_max_bits=56,
        )
        qt_py = c128.fp2_mul(q_t128, c128.fp2_pow(g_t128, 1334))
        shift_cpp = (eh - e_cpp_s) % sm128.N
        qt_cpp = c128.fp2_mul(q_t128, c128.fp2_pow(g_t128, shift_cpp))
        lv_fast_sh, _, _ = ctx_e2e.find_vlog(qt_cpp, g_t=g_t128, log_g=log_g_e2e, seed=7, max_steps=4, batch_size=4, use_fast=True)
        lv_py_sh, _, _ = ctx_e2e.find_vlog(qt_py, g_t=g_t128, log_g=log_g_e2e, seed=7, max_steps=4, batch_size=4, use_fast=False)
        assert lv_fast_sh is not None and lv_py_sh is not None
        lv_fast = (lv_fast_sh - shift_cpp * log_g_e2e) % sm128.N
        lv_py = (lv_py_sh - 1334 * log_g_e2e) % sm128.N
        assert lv_fast == lv_py == (k_e2e * log_g_e2e) % sm128.N, f"ss_k2 find_vlog parity mismatch: {lv_fast} vs {lv_py}"


class Side1DescentCtx:
    """Reusable side-1 4D LLL individual-log engine with recursive las_cpu special-Q descent."""

    def __init__(
        self,
        sm_ctx: Even42SmCtx,
        poly_path: Path,
        m_root: Tuple[int, int],
        vlogs: Dict[Tuple[int, int, int], int],
        sm_logs: Tuple[int, int, int],
        las_path: Path = DEFAULT_LAS,
        strip_bits: int = 18,
        cof_max_bits: int = 56,
        desc_lpb: int = 22,
        desc_mfb: int = 44,
        desc_lim0: int = 262144,
        desc_lim1: int = 131072,
        threads: int = 8,
    ) -> None:
        self.sm_ctx = sm_ctx
        self.poly_path = poly_path
        self.m_root = m_root
        self.vlogs = vlogs
        self.sm_logs = sm_logs
        self.las_path = Path(las_path)
        self.strip_bits = strip_bits
        self.strip_lim = 1 << strip_bits
        self.cof_max_bits = cof_max_bits
        self.desc_lpb = desc_lpb
        self.desc_mfb = desc_mfb
        self.desc_max_p = 1 << desc_lpb
        self.desc_lim0 = desc_lim0
        self.desc_lim1 = desc_lim1
        self.threads = threads

        self.P = sm_ctx.P
        self.N = sm_ctx.N
        self.c_poly = [sm_ctx.C0, 0, sm_ctx.C2, 0, sm_ctx.C4]
        self.s2 = (-m_root[1] * m_root[1]) % self.P
        self.inv_m1 = pow(m_root[1], -1, self.P)
        self._p_prod_py: Optional[int] = None
        self._fast_handle = None
        if _SSK2_FAST_LIB is not None:
            s0_items = sorted(sm_ctx.s0_odd_split.items())
            n_s0 = len(s0_items)
            s0_qs = (ctypes.c_uint32 * max(1, n_s0))(*(q for q, _ in s0_items)) if n_s0 else (ctypes.c_uint32 * 1)()
            s0_rs = (ctypes.c_uint32 * max(1, n_s0))(*(r for _, r in s0_items)) if n_s0 else (ctypes.c_uint32 * 1)()
            skip_items = sorted(sm_ctx.skip_side1_primes)
            n_sk = len(skip_items)
            sk_arr = (ctypes.c_uint64 * max(1, n_sk))(*skip_items) if n_sk else (ctypes.c_uint64 * 1)()
            v_items = list(vlogs.items())
            n_vl = len(v_items)
            v_sides = (ctypes.c_uint8 * max(1, n_vl))(*(k[0] for k, _ in v_items)) if n_vl else (ctypes.c_uint8 * 1)()
            v_ps = (ctypes.c_uint32 * max(1, n_vl))(*(k[1] for k, _ in v_items)) if n_vl else (ctypes.c_uint32 * 1)()
            v_rs = (ctypes.c_uint32 * max(1, n_vl))(*(k[2] for k, _ in v_items)) if n_vl else (ctypes.c_uint32 * 1)()
            v_hex = " ".join(f"{lv % self.N:x}" for _, lv in v_items).encode("ascii")
            self._fast_handle = _SSK2_FAST_LIB.ss_k2_ctx_create(
                str(poly_path).encode("utf-8"),
                f"{self.P:x}".encode("ascii"),
                f"{self.N:x}".encode("ascii"),
                f"{self.s2:x}".encode("ascii"),
                f"{self.inv_m1:x}".encode("ascii"),
                f"{sm_ctx.Y0:x}".encode("ascii"),
                f"{sm_ctx.Y2:x}".encode("ascii"),
                f"{sm_ctx.C0:x}".encode("ascii"),
                f"{sm_ctx.C2:x}".encode("ascii"),
                f"{sm_ctx.C4:x}".encode("ascii"),
                f"{sm_ctx.exp0:x}".encode("ascii"),
                f"{sm_ctx.exp1:x}".encode("ascii"),
                f"{sm_ctx.f0[0]:x}".encode("ascii"),
                f"{sm_ctx.f1[0]:x}".encode("ascii"),
                f"{sm_ctx.f1[2]:x}".encode("ascii"),
                f"{sm_ctx.d0:x}".encode("ascii"),
                f"{sm_ctx.s0_scale:x}".encode("ascii"),
                1 if sm_ctx.d0_mod4 == 1 else sm_ctx.d0_mod4,
                1 if sm_ctx.d0_splits_2 else 0,
                n_s0, s0_qs, s0_rs,
                n_sk, sk_arr,
                f"{sm_logs[0] % self.N:x}".encode("ascii"),
                f"{sm_logs[1] % self.N:x}".encode("ascii"),
                f"{sm_logs[2] % self.N:x}".encode("ascii"),
                n_vl, v_sides, v_ps, v_rs, v_hex,
                strip_bits, cof_max_bits,
                desc_lpb, desc_mfb, desc_lim0, desc_lim1, threads,
            )

    def __del__(self) -> None:
        if getattr(self, "_fast_handle", None) and _SSK2_FAST_LIB is not None:
            _SSK2_FAST_LIB.ss_k2_ctx_free(self._fast_handle)
            self._fast_handle = None

    @property
    def p_prod(self) -> int:
        if self._p_prod_py is not None:
            return self._p_prod_py
        sm_ctx = self.sm_ctx
        skip = sm_ctx.skip_side1_primes | {sm_ctx.C4}
        c4, c2, c0 = sm_ctx.C4, sm_ctx.C2, sm_ctx.C0
        disc_c = c2 * c2 - 4 * c4 * c0

        def _has_lin_root_even42(pv: int) -> bool:
            c4m = c4 % pv
            if c4m == 0:
                c2m = c2 % pv
                if c2m == 0:
                    return (c0 % pv) == 0
                u0 = ((-c0 % pv) * pow(c2m, -1, pv)) % pv
                return u0 == 0 or pow(u0, (pv - 1) >> 1, pv) == 1
            d = disc_c % pv
            if d == 0:
                u0 = (-c2 * pow(2 * c4m, -1, pv)) % pv
                return u0 == 0 or pow(u0, (pv - 1) >> 1, pv) == 1
            if pow(d, (pv - 1) >> 1, pv) != 1:
                return False
            if (pv & 3) == 3:
                sq = pow(d, (pv + 1) >> 2, pv)
            else:
                q_ts, s_ts = pv - 1, 0
                while (q_ts & 1) == 0:
                    q_ts >>= 1
                    s_ts += 1
                z_ts = 2
                while pow(z_ts, (pv - 1) >> 1, pv) != pv - 1:
                    z_ts += 1
                c_ts = pow(z_ts, q_ts, pv)
                r_ts = pow(d, (q_ts + 1) >> 1, pv)
                t_ts = pow(d, q_ts, pv)
                m_ts = s_ts
                while t_ts != 1:
                    t2, i_ts = t_ts, 0
                    while t2 != 1:
                        t2 = (t2 * t2) % pv
                        i_ts += 1
                    b_ts = pow(c_ts, 1 << (m_ts - i_ts - 1), pv)
                    r_ts = (r_ts * b_ts) % pv
                    c_ts = (b_ts * b_ts) % pv
                    t_ts = (t_ts * c_ts) % pv
                    m_ts = i_ts
                sq = r_ts
            inv2c4 = pow(2 * c4m, -1, pv)
            u1 = ((-c2 + sq) * inv2c4) % pv
            if u1 == 0 or pow(u1, (pv - 1) >> 1, pv) == 1:
                return True
            u2 = ((-c2 - sq) * inv2c4) % pv
            return u2 == 0 or pow(u2, (pv - 1) >> 1, pv) == 1

        p_ok = [p for p in range(3, self.strip_lim, 2) if p not in skip and _is_prime(p) and _has_lin_root_even42(p)]
        self._p_prod_py = _product_tree(p_ok)[-1][0] if p_ok else 1
        return self._p_prod_py

    def descend_ideal(self, key: Tuple[int, int, int], depth: int = 0) -> Optional[int]:
        if key in self.vlogs:
            return self.vlogs[key]
        if self._fast_handle is not None and _SSK2_FAST_LIB is not None and depth == 0:
            out_buf = ctypes.create_string_buffer(256)
            rc = _SSK2_FAST_LIB.ss_k2_descend_ideal(self._fast_handle, key[0], key[1], key[2], out_buf, 256)
            if rc == 1:
                val = int(out_buf.value.decode("ascii"), 16)
                self.vlogs[key] = val
                return val
            return None
        if depth >= 3 or not self.las_path.exists():
            return None
        side, p, _r = key
        if p > (1 << 28):
            return None
        for I_val in (11, 12):
            cmd = [
                str(self.las_path),
                "--poly", str(self.poly_path),
                "--sqside", str(side),
                "--galois", "autom2-neg",
                "--q0", str(p),
                "--q1", str(p + 1),
                "-I", str(I_val),
                "--lim0", str(self.desc_lim0),
                "--lim1", str(self.desc_lim1),
                "--lpb0", str(self.desc_lpb),
                "--lpb1", str(self.desc_lpb),
                "--mfb0", str(self.desc_mfb),
                "--mfb1", str(self.desc_mfb),
                "--threads", str(self.threads),
            ]
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
            cands_1 = []
            for ln in out.splitlines():
                parsed = parse_rel_line(ln)
                if parsed is None:
                    continue
                a, b, p0, p1 = parsed
                folded = self.sm_ctx.fold_relation_exact(a, b, p0, p1)
                if folded is None or key not in folded or abs(folded[key]) != 1:
                    continue
                miss = [k for k in folded if k != key and k not in self.vlogs]
                if not miss:
                    acc = sum(wt * self.vlogs[k] for k, wt in folded.items() if k != key) % self.N
                    s0, s1, s2m = self.sm_ctx.compute_sm_odd(a, b)
                    acc = (acc + s0 * self.sm_logs[0] + s1 * self.sm_logs[1] + s2m * self.sm_logs[2]) % self.N
                    val = (-acc if folded[key] == 1 else acc) % self.N
                    self.vlogs[key] = val
                    return val
                if len(miss) == 1 and depth < 2 and miss[0][1] < self.desc_max_p:
                    cands_1.append((miss[0], a, b, folded))
            for mk, a, b, folded in cands_1[:3]:
                if self.descend_ideal(mk, depth + 1) is not None and all(
                    k == key or k in self.vlogs for k in folded
                ):
                    acc = sum(wt * self.vlogs[k] for k, wt in folded.items() if k != key) % self.N
                    s0, s1, s2m = self.sm_ctx.compute_sm_odd(a, b)
                    acc = (acc + s0 * self.sm_logs[0] + s1 * self.sm_logs[1] + s2m * self.sm_logs[2]) % self.N
                    val = (-acc if folded[key] == 1 else acc) % self.N
                    self.vlogs[key] = val
                    return val
        return None

    def _try_candidate(
        self,
        hv: List[int],
        rn: int,
        cof: int,
        st: Counter,
        eh: int = 0,
        log_g: Optional[int] = None,
        one_miss: Optional[Dict[Tuple[int, int, int], Tuple[int, int]]] = None,
        allow_descend: bool = True,
        deferred: Optional[List[Tuple[int, List[int], int, int, int]]] = None,
    ) -> Tuple[Optional[int], bool]:
        """Try one side-1 candidate. Returns (value, is_shifted_log_z)."""
        st["cof_pass"] += 1
        c_facs = [] if cof == 1 else factor_if_smooth(cof, 1 << 28)
        if c_facs is None:
            return None, False
        st["cfac_ok"] += 1
        g = rn // cof
        s_facs = [] if g == 1 else factor_if_smooth(g, self.strip_lim)
        if s_facs is None:
            return None, False
        cnt = Counter(s_facs + c_facs)
        ideals = exact_side1_ideal_weights(self.c_poly, hv, cnt)
        if ideals is None:
            st["nonlin"] += 1
            return None, False
        missing = sorted({k for k, _ in ideals if k not in self.vlogs})
        if len(missing) > 2:
            st["too_many_miss"] += 1
            return None, False
        if not missing:
            pw1 = _poly_pow_mod([x % self.sm_ctx.N2 for x in hv], self.sm_ctx.exp1, self.sm_ctx.f1, self.sm_ctx.N2)
            if (pw1[0] - 1) % self.N != 0 or any(pw1[i] % self.N != 0 for i in (1, 2, 3)):
                return None, False
            acc = sum(sgn * self.vlogs[key] for key, sgn in ideals) % self.N
            sm_term = ((pw1[1] // self.N) * self.sm_logs[1] + (pw1[3] // self.N) * self.sm_logs[2]) % self.N
            return (acc + sm_term) % self.N, False
        if len(missing) == 1 and log_g is not None and one_miss is not None:
            pw1 = _poly_pow_mod([x % self.sm_ctx.N2 for x in hv], self.sm_ctx.exp1, self.sm_ctx.f1, self.sm_ctx.N2)
            if (pw1[0] - 1) % self.N != 0 or any(pw1[i] % self.N != 0 for i in (1, 2, 3)):
                return None, False
            mk = missing[0]
            mc = sum(sgn for k, sgn in ideals if k == mk) % self.N
            if mc != 0:
                acc_known = sum(sgn * self.vlogs[k] for k, sgn in ideals if k != mk) % self.N
                sm_term = ((pw1[1] // self.N) * self.sm_logs[1] + (pw1[3] // self.N) * self.sm_logs[2]) % self.N
                eff_base = (acc_known + sm_term - eh * log_g) % self.N
                prev = one_miss.get(mk)
                if prev is None:
                    one_miss[mk] = (eff_base, mc)
                else:
                    b1, c1 = prev
                    dc = (c1 - mc) % self.N
                    if dc != 0:
                        log_q = ((eff_base - b1) * pow(dc, -1, self.N)) % self.N
                        st["one_miss_hit"] += 1
                        return (b1 + c1 * log_q) % self.N, True
        if not allow_descend:
            if deferred is not None and len(deferred) < 32:
                deferred.append((max(k[1] for k in missing), hv, rn, cof, eh))
            return None, False
        acc = 0
        for key, sgn in ideals:
            lv = self.descend_ideal(key)
            if lv is None:
                st["desc_fail"] += 1
                return None, False
            acc = (acc + sgn * lv) % self.N
        pw1 = _poly_pow_mod([x % self.sm_ctx.N2 for x in hv], self.sm_ctx.exp1, self.sm_ctx.f1, self.sm_ctx.N2)
        if (pw1[0] - 1) % self.N != 0 or any(pw1[i] % self.N != 0 for i in (1, 2, 3)):
            return None, False
        return (acc + (pw1[1] // self.N) * self.sm_logs[1] + (pw1[3] // self.N) * self.sm_logs[2]) % self.N, False

    def find_vlog(
        self,
        z: Tuple[int, int],
        g_t: Optional[Tuple[int, int]] = None,
        log_g: Optional[int] = None,
        seed: int = 1,
        max_steps: int = 12000,
        batch_size: int = 2048,
        use_fast: bool = True,
    ) -> Tuple[Optional[int], Dict[str, int], float]:
        if use_fast and self._fast_handle is not None and _SSK2_FAST_LIB is not None:
            t0 = time.time()
            is_g = 1 if (g_t is None or log_g is None) else 0
            out_buf = ctypes.create_string_buffer(256)
            c_tot = ctypes.c_uint64()
            c_cp = ctypes.c_uint64()
            c_om = ctypes.c_uint64()
            c_df = ctypes.c_uint64()
            rc = _SSK2_FAST_LIB.ss_k2_find_vlog(
                self._fast_handle,
                f"{z[0] % self.P:x}".encode("ascii"),
                f"{z[1] % self.P:x}".encode("ascii"),
                f"{(g_t[0] % self.P) if g_t else 0:x}".encode("ascii"),
                f"{(g_t[1] % self.P) if g_t else 0:x}".encode("ascii"),
                f"{(log_g % self.N) if log_g is not None else 0:x}".encode("ascii"),
                is_g,
                (int(seed) & ((1 << 64) - 1)) or 1,
                max_steps,
                batch_size,
                out_buf,
                256,
                ctypes.byref(c_tot),
                ctypes.byref(c_cp),
                ctypes.byref(c_om),
                ctypes.byref(c_df),
            )
            dt = time.time() - t0
            st_d = {
                "tot": c_tot.value,
                "cof_pass": c_cp.value,
                "one_miss_hit": c_om.value,
                "desc_fail": c_df.value,
            }
            if rc == 1:
                return int(out_buf.value.decode("ascii"), 16), st_d, dt
            return None, st_d, dt

        curve = self.sm_ctx.curve
        rng = random.Random(seed)
        e = rng.randrange(1, self.N)
        is_g = g_t is None or log_g is None
        eff_log_g = None if is_g else log_g
        step_pt = z if is_g else g_t
        cand = curve.fp2_pow(z, e) if is_g else curve.fp2_mul(z, curve.fp2_pow(g_t, e))
        st: Counter = Counter()
        one_miss: Dict[Tuple[int, int, int], Tuple[int, int]] = {}
        t0 = time.time()
        buf_h: List[List[int]] = []
        buf_n: List[int] = []
        buf_e: List[int] = []
        c0, c2, c4 = self.c_poly[0], self.c_poly[2], self.c_poly[4]
        skip_s1 = self.sm_ctx.skip_side1_primes
        for step_i in range(max_steps):
            u_fp = cand[0]
            v_fp = (cand[1] * self.inv_m1) % self.P
            if v_fp != 0:
                w = (u_fp * pow(v_fp, -1, self.P)) % self.P
                B = int_lll_4d(
                    [
                        [self.P, 0, 0, 0],
                        [w, 1, 0, 0],
                        [(-self.s2) % self.P, 0, 1, 0],
                        [(w * self.s2) % self.P, 0, 0, 1],
                    ]
                )
                for a0, a1, a2, a3 in _COMBOS_4D:
                    hv = [a0 * B[0][j] + a1 * B[1][j] + a2 * B[2][j] + a3 * B[3][j] for j in range(4)]
                    if hv[3] == 0 or math.gcd(c4, abs(hv[3])) != 1:
                        continue
                    rn = abs(fast_res_even4_deg3(c0, c2, c4, hv[0], hv[1], hv[2], hv[3]))
                    if rn == 0 or (rn & 1) == 0 or (rn % c4) == 0:
                        continue
                    if skip_s1 and any(rn % sp == 0 for sp in skip_s1):
                        continue
                    buf_h.append(hv)
                    buf_n.append(rn)
                    buf_e.append(e)
            cand = curve.fp2_mul(cand, step_pt)
            e = (e + 1) % self.N
            if len(buf_n) >= batch_size or step_i == max_steps - 1:
                st["tot"] += len(buf_n)
                cofs = _batch_strip_product(buf_n, self.p_prod)
                deferred: List[Tuple[int, List[int], int, int, int]] = []
                # Pass 1: try 0-miss and O(1) C_2-folded OneMissTable collisions first (no las_cpu spawn)
                for hv, rn, cof, eh in zip(buf_h, buf_n, cofs, buf_e):
                    if cof.bit_length() <= self.cof_max_bits:
                        lv, is_shifted = self._try_candidate(
                            hv, rn, cof, st, eh=eh, log_g=eff_log_g,
                            one_miss=(None if is_g else one_miss),
                            allow_descend=False, deferred=deferred,
                        )
                        if lv is not None:
                            dt = time.time() - t0
                            if is_shifted:
                                return lv, dict(st), dt
                            if is_g and eh == 0:
                                continue
                            val = (lv * pow(eh, -1, self.N)) % self.N if is_g else (lv - eh * log_g) % self.N
                            return val, dict(st), dt
                # Pass 2: descend smallest-prime deferred candidates via las_cpu
                if deferred:
                    deferred.sort(key=lambda item: item[0])
                    for _mp, hv, rn, cof, eh in deferred:
                        lv, is_shifted = self._try_candidate(
                            hv, rn, cof, st, eh=eh, log_g=eff_log_g,
                            one_miss=None, allow_descend=True,
                        )
                        if lv is not None:
                            dt = time.time() - t0
                            if is_shifted:
                                return lv, dict(st), dt
                            if is_g and eh == 0:
                                continue
                            val = (lv * pow(eh, -1, self.N)) % self.N if is_g else (lv - eh * log_g) % self.N
                            return val, dict(st), dt
                buf_h.clear()
                buf_n.clear()
                buf_e.clear()
        return None, dict(st), time.time() - t0


def _resolve_mode(mode: str, p: int) -> str:
    if mode == "auto":
        return "side0" if p.bit_length() <= 80 else "side1"
    return mode


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified Even(4,2) Conjugation NFS solver for ss-k2 curves")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build-table")
    pb.add_argument("--curve", required=True)
    pb.add_argument("--poly", required=True)
    pb.add_argument("--col-map", required=True)
    pb.add_argument("--sol", required=True)
    pb.add_argument("--rels", nargs="+", default=[])
    pb.add_argument("--out", required=True)
    pb.add_argument("--max-trials", type=int, default=200000)
    pb.add_argument("--mode", choices=["auto", "side0", "side1"], default="auto")
    pb.add_argument("--las", default=str(DEFAULT_LAS))
    pb.add_argument("--max-steps", type=int, default=60000)
    pb.add_argument("--threads", type=int, default=8)
    pb.add_argument("--no-double-check", action="store_true")

    ps = sub.add_parser("solve")
    ps.add_argument("--table", required=True)
    ps.add_argument("--poly", required=True)
    ps.add_argument("--qx", required=True)
    ps.add_argument("--qy", required=True)
    ps.add_argument("--max-trials", type=int, default=200000)
    ps.add_argument("--mode", choices=["auto", "side0", "side1"], default="auto")
    ps.add_argument("--las", default=str(DEFAULT_LAS))
    ps.add_argument("--max-steps", type=int, default=60000)
    ps.add_argument("--threads", type=int, default=8)

    pv = sub.add_parser("serve")
    pv.add_argument("--table", required=True)
    pv.add_argument("--poly", required=True)
    pv.add_argument("--max-trials", type=int, default=200000)
    pv.add_argument("--mode", choices=["auto", "side0", "side1"], default="auto")
    pv.add_argument("--las", default=str(DEFAULT_LAS))
    pv.add_argument("--max-steps", type=int, default=60000)
    pv.add_argument("--threads", type=int, default=8)

    pt = sub.add_parser("selftest")
    pt.add_argument("--table", required=True)
    pt.add_argument("--poly", required=True)
    pt.add_argument("--max-trials", type=int, default=200000)
    pt.add_argument("--mode", choices=["auto", "side0", "side1"], default="auto")
    pt.add_argument("--las", default=str(DEFAULT_LAS))
    pt.add_argument("--max-steps", type=int, default=60000)
    pt.add_argument("--threads", type=int, default=8)
    pt.add_argument("--count", type=int, default=0)

    sub.add_parser("unit-test")

    args = ap.parse_args()

    if args.cmd == "unit-test":
        _unit_test_side1_math()
        c192 = SsK2Curve("ss-192")
        assert c192.tate_pairing((0, 0)) == (1, 0)
        assert not c192.in_subgroup((0, 0))
        print("[PASS] solve_ss_k2 unit-test: fast_res_even4_deg3, C4=9 (3||rn), Q=(0,0) subgroup & LLL OK!")
        return

    if args.cmd == "build-table":
        t0 = time.time()
        poly_path = Path(args.poly)
        sm_ctx = Even42SmCtx(args.curve, poly_path)
        m_root = verify_poly(args.curve, poly_path)
        mode = _resolve_mode(args.mode, sm_ctx.P)
        cid, ncols, nsm, cols = load_col_map(Path(args.col_map))
        assert cid == args.curve and nsm == 3
        sol = load_solution_hex(Path(args.sol))
        assert len(sol) == ncols + nsm
        vlogs = {cols[i]: sol[i] for i in range(ncols)}
        sm_logs = (sol[ncols], sol[ncols + 1], sol[ncols + 2])
        if args.rels:
            added = propagate_known_logs(sm_ctx, [Path(p) for p in args.rels], vlogs, sm_logs)
            print(
                f"[build-table] propagated +{added} ideal logs -> {len(vlogs)} total "
                f"({sum(1 for k in vlogs if k[0]==0)} side-0, {sum(1 for k in vlogs if k[0]==1)} side-1)"
            )
            checked = 0
            with open(args.rels[0], "r", encoding="utf-8") as fh:
                for ln in fh:
                    parsed = parse_rel_line(ln)
                    if parsed is None:
                        continue
                    val = eval_rel_vlog(sm_ctx, vlogs, sm_logs, *parsed)
                    if val is None:
                        continue
                    assert val == 0, f"relation consistency FAILED: got {val}"
                    checked += 1
                    if checked >= 25:
                        break
            print(f"[build-table] verified {checked} relations == 0 mod N")
        g_t = sm_ctx.curve.tate_pairing(sm_ctx.curve.G)
        if mode == "side0":
            res = build_side0_table_vlog(sm_ctx, m_root, vlogs, sm_logs, g_t, max_trials=args.max_trials, seed=42)
            if res is None:
                raise RuntimeError("failed to compute log(g_T) — collect slightly larger FB / more rels")
            log_g, tries = res
            print(f"[build-table] side0 log_g computed in {tries} trial(s)!")
        else:
            s1_ctx = Side1DescentCtx(sm_ctx, poly_path, m_root, vlogs, sm_logs, las_path=Path(args.las), threads=args.threads)
            lg1, st1, dt1 = s1_ctx.find_vlog(g_t, seed=1, max_steps=args.max_steps)
            if lg1 is None:
                raise RuntimeError(f"failed to compute side1 log(g_T) ({st1})")
            print(f"[build-table] side1 log_g #1 computed in {dt1:.2f}s ({st1})")
            if not args.no_double_check:
                lg2, st2, dt2 = s1_ctx.find_vlog(g_t, seed=2, max_steps=args.max_steps)
                if lg2 != lg1:
                    raise RuntimeError(f"side1 log_g mismatch! {lg1} != {lg2}")
                print(f"[build-table] side1 log_g #2 EXACT MATCH in {dt2:.2f}s ({st2})")
            log_g = lg1
        assert log_g != 0, "degenerate log_g == 0 (trivial kernel vector!)"
        nb = (sm_ctx.N.bit_length() + 7) // 8
        save_table(Path(args.out), args.curve, sm_ctx.N, nb, log_g, sm_logs, vlogs)
        print(f"[build-table] wrote {args.out} ({Path(args.out).stat().st_size:,} B) in {time.time()-t0:.2f}s")
        return

    tbl = load_table(Path(args.table))
    cid = tbl["cid"]
    poly_path = Path(args.poly)
    sm_ctx = Even42SmCtx(cid, poly_path)
    m_root = verify_poly(cid, poly_path)
    mode = _resolve_mode(args.mode, sm_ctx.P)
    curve = sm_ctx.curve
    g_t = curve.tate_pairing(curve.G)
    vlogs = tbl["vlogs"]
    sm_logs = tbl["sm_logs"]
    log_g = tbl["log_g"]
    inv_log_g = pow(log_g, -1, curve.n)

    fb_prod_cache: List[int] = []
    s1_ctx: Optional[Side1DescentCtx] = None
    if mode == "side1":
        s1_ctx = Side1DescentCtx(sm_ctx, poly_path, m_root, vlogs, sm_logs, las_path=Path(args.las), threads=args.threads)

    def solve_one(qx: int, qy: int) -> Tuple[int, float, str]:
        ts = time.perf_counter()
        Q = (qx, qy)
        if not curve.on_curve(Q):
            raise ValueError("Q not on curve")
        if not curve.in_subgroup(Q):
            raise ValueError("target Q is not in the prime-order subgroup")
        if Q == curve.G:
            return 1, (time.perf_counter() - ts) * 1e3, "trivial"
        q_t = curve.tate_pairing(Q)
        if mode == "side0":
            res = build_side0_table_vlog(
                sm_ctx, m_root, vlogs, sm_logs, q_t,
                max_trials=args.max_trials, seed=random.randrange(1, 1 << 32),
                g_t=g_t, log_g=log_g, fb_prod_cache=fb_prod_cache,
            )
            if res is None:
                raise RuntimeError("individual log lift exhausted max_trials")
            log_q, tries = res
            detail = f"{tries} tries"
        else:
            assert s1_ctx is not None
            log_q, st, _dt = s1_ctx.find_vlog(
                q_t, g_t=g_t, log_g=log_g, seed=random.randrange(1, 1 << 32), max_steps=args.max_steps
            )
            if log_q is None:
                raise RuntimeError(f"side-1 4D LLL descent exhausted {args.max_steps} steps ({st})")
            detail = f"{st.get('tot', 0)} norms"
        d = (log_q * inv_log_g) % curve.n
        if curve.ec_mul(d, curve.G) != Q:
            if curve.ec_mul((curve.n - d) % curve.n, curve.G) == Q:
                d = (curve.n - d) % curve.n
            else:
                raise RuntimeError(f"verification FAILED: d*G != Q ({detail})")
        return d, (time.perf_counter() - ts) * 1e3, detail

    if args.cmd == "solve":
        d, ms, detail = solve_one(int(args.qx, 0), int(args.qy, 0))
        print(f"{d:x}")
        print(f"[{cid}] ({mode}) solved & verified d*G == Q in {ms:.2f} ms ({detail})", file=sys.stderr)
    elif args.cmd == "serve":
        print(
            f"[{cid}] ({mode}) loaded {len(vlogs):,} vlogs "
            f"({sum(1 for k in vlogs if k[0]==0):,} side-0, {sum(1 for k in vlogs if k[0]==1):,} side-1)",
            file=sys.stderr, flush=True,
        )
        print("ready", flush=True)
        for line in sys.stdin:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            try:
                d, _, _ = solve_one(int(parts[0], 0), int(parts[1], 0))
                print(f"{d:x}", flush=True)
            except Exception as exc:
                print(f"ERROR {exc}", flush=True)
    elif args.cmd == "selftest":
        _unit_test_side1_math()
        count = args.count if args.count > 0 else (5 if mode == "side0" else 3)
        for idx in range(count):
            k_true = random.randrange(2, curve.n - 1)
            Q = curve.ec_mul(k_true, curve.G)
            assert Q is not None
            d, ms, detail = solve_one(Q[0], Q[1])
            assert d == k_true, f"mismatch: {d} != {k_true}"
            print(f"[PASS] ({mode}) selftest #{idx+1}: exact d recovered & verified in {ms:.1f} ms ({detail})", flush=True)


if __name__ == "__main__":
    main()
