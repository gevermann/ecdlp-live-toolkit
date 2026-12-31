#!/usr/bin/env python3
"""Phase 3 Stage 5a / 5b / 5c Descent Engine for MNT6-124 (Raullen SexTNFS tower).

Uses libdescent_mnt6.so (C++20 + GMP + pthreads) for 6D line-sieving and cofactor factorization,
and exact Hensel-lifted ideal factorization + C_6-folded Schirokauer map back-substitution.
"""
from __future__ import annotations

import ctypes
import math
import json
import os
import random
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import mnt6_algebra as m6
import solve_mnt6 as s6


def _default_lib_path() -> str:
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    return str(Path(__file__).resolve().parent / f"libdescent_mnt6{ext}")


def _atomic_write_json(path: str, payload) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(payload, f)
        os.replace(tmp, path)
    except Exception:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass
        raise

P = m6.P
R = m6.R
M_PARAM = m6.M_PARAM
OMEGA6 = m6.OMEGA6
W6_POW = m6.W6_POW

DEFAULT_THREADS = min(28, max(1, (os.cpu_count() or 4) - 2))


# ---------------- Fast modular root-finding & Hensel-exact ideal factorization ----------------
def sqrt_mod(a: int, p: int) -> Optional[int]:
    a %= p
    if a == 0:
        return 0
    if p == 2:
        return a
    if pow(a, (p - 1) >> 1, p) != 1:
        return None
    if (p & 3) == 3:
        return pow(a, (p + 1) >> 2, p)
    q = p - 1
    s = (q & -q).bit_length() - 1
    q >>= s
    z = 2
    while pow(z, (p - 1) >> 1, p) != p - 1:
        z += 1
    m = s
    c = pow(z, q, p)
    t = pow(a, q, p)
    r = pow(a, (q + 1) >> 1, p)
    while t != 1:
        i = 1
        tt = (t * t) % p
        while tt != 1:
            tt = (tt * tt) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m = i
        c = (b * b) % p
        t = (t * c) % p
        r = (r * b) % p
    return r


def find_h_roots(p: int) -> list[int]:
    """Return all 3 roots of h(w) = w^3 + w^2 - 2w - 1 == 0 mod p (for p % 7 in {1, 6})."""
    if p % 7 not in (1, 6):
        return []
    if p < 64:
        return [w for w in range(p) if (w * w * w + w * w - 2 * w - 1) % p == 0]

    def mul3(a, b):
        t0 = (a[0] * b[0]) % p
        t1 = (a[0] * b[1] + a[1] * b[0]) % p
        t2 = (a[0] * b[2] + a[1] * b[1] + a[2] * b[0]) % p
        t3 = (a[1] * b[2] + a[2] * b[1]) % p
        t4 = (a[2] * b[2]) % p
        return ((t0 + t3 - t4) % p, (t1 + 2 * t3 - t4) % p, (t2 - t3 + 3 * t4) % p)

    def pow3(a, e):
        res = (1, 0, 0)
        while e:
            if e & 1:
                res = mul3(res, a)
            a = mul3(a, a)
            e >>= 1
        return res

    def poly_gcd(a, b):
        while a and a[-1] == 0:
            a.pop()
        while b and b[-1] == 0:
            b.pop()
        while b:
            inv = pow(b[-1], p - 2, p)
            while len(a) >= len(b):
                d = len(a) - len(b)
                f = (a[-1] * inv) % p
                for i in range(len(b)):
                    a[d + i] = (a[d + i] - f * b[i]) % p
                while a and a[-1] == 0:
                    a.pop()
            a, b = b, a
        return a

    H = [p - 1, p - 2, 1, 1]
    w0 = None
    for shift in range(60):
        pw = pow3((shift % p, 1, 0), (p - 1) >> 1)
        g = poly_gcd(H[:], [(pw[0] - 1) % p, pw[1], pw[2]])
        while g and g[-1] == 0:
            g.pop()
        if len(g) == 2:
            w0 = ((-g[0]) * pow(g[1], p - 2, p)) % p
            break
        elif len(g) == 3:
            w0 = (g[1] * pow(g[2], p - 2, p) - 1) % p
            break
    if w0 is None:
        return []
    w1 = (w0 * w0 - 2) % p
    w2 = (w1 * w1 - 2) % p
    return [w0, w1, w2]


def find_z_roots(side: int, p: int) -> list[int]:
    if side == 0:
        mm = M_PARAM % p
        if mm == 0:
            return []
        r0 = sqrt_mod(mm, p)
        if r0 is None:
            return []
        return [r0, p - r0] if r0 != 0 else [0]
    else:
        if (p & 3) != 1:
            return []
        im = sqrt_mod(p - 1, p)
        if im is None:
            return []
        out = []
        for s in (1, -1):
            c = (4 + s * im) % p
            rt = sqrt_mod(c, p)
            if rt is not None:
                out.append(rt)
                if rt != 0:
                    out.append(p - rt)
        return out


def _hensel_lift_h(w: int, p: int, pe: int) -> int:
    mod = p
    cur = w % p
    while mod < pe:
        nxt = min(pe, mod * mod)
        fval = (cur * cur * cur + cur * cur - 2 * cur - 1) % nxt
        df = (3 * cur * cur + 2 * cur - 2) % nxt
        cur = (cur - fval * pow(df, -1, nxt)) % nxt
        mod = nxt
    return cur


def _hensel_lift_z(side: int, r: int, p: int, pe: int) -> int:
    mod = p
    cur = r % p
    while mod < pe:
        nxt = min(pe, mod * mod)
        if side == 0:
            fval = (cur * cur - M_PARAM) % nxt
            df = (2 * cur) % nxt
        else:
            c2 = (cur * cur) % nxt
            fval = (c2 * c2 - 8 * c2 + 17) % nxt
            df = (4 * c2 * cur - 16 * cur) % nxt
        cur = (cur - fval * pow(df, -1, nxt)) % nxt
        mod = nxt
    return cur


def factor_elem_ideals_exact(
    side: int, a: tuple[int, int, int], b: tuple[int, int, int], pe_list: list[tuple[int, int]]
) -> Optional[list[tuple[tuple[int, int, int, int], int, int]]]:
    """Exact Hensel-lifted ideal factorization of (a + bZ) on side (0=g, 1=f).

    Returns list of (canon_key, j_pos, valuation) for all nonzero-vlog degree-1 ideals.
    Handles:
      - Primes inert/ramified in K_3 (p % 7 not in (1, 6)) -> vlog == 0 mod R.
      - Primes ramified/inert in K_g/K_3 -> vlog == 0 mod R.
      - K_3-ideal content P_i^{v_i} where P_i = (p, w - w_i) divides BOTH a(w) and b(w):
        P_i is fixed by Z -> -Z, so P_i*O_K contributes deg_Z * v_i to norm valuation
        and provably 0 mod R to the virtual log (even when f(Z) has <4 roots mod p!).
    Returns None if any remaining norm valuation cannot be accounted for by split degree-1 ideals.
    """
    deg_z = 2 if side == 0 else 4
    out = []
    for p, exp in pe_list:
        if p % 7 not in (1, 6):
            continue
        if side == 0:
            mm = M_PARAM % p
            if mm == 0 or pow(mm, (p - 1) >> 1, p) != 1:
                continue
        w_roots = find_h_roots(p)
        if len(w_roots) != 3:
            return None
        r_roots = find_z_roots(side, p)

        # Fast path for exp == 1 (99% of large primes)
        if exp == 1:
            if not r_roots:
                return None
            hits = []
            for wl in w_roots:
                av = (a[0] + a[1] * wl + a[2] * wl * wl) % p
                bv = (b[0] + b[1] * wl + b[2] * wl * wl) % p
                if bv == 0:
                    if av == 0:
                        return None  # P_i divides both => exp >= deg_z >= 2, impossible for exp==1
                    continue
                for rl in r_roots:
                    if (av + bv * rl) % p == 0:
                        hits.append((wl, rl))
            if len(hits) != 1:
                return None
            wl, rl = hits[0]
            key, j_pos = m6.canon_orbit_c6(side, p, wl, rl)
            out.append((key, j_pos, 1))
            continue

        # General Hensel-lifted path for exp >= 2 (handles K_3 content P_i^{v_i} cleanly!)
        pe = p ** (exp + 1)
        tot_v = 0
        for wl in w_roots:
            wL = _hensel_lift_h(wl, p, pe)
            aL = (a[0] + a[1] * wL + a[2] * wL * wL) % pe
            bL = (b[0] + b[1] * wL + b[2] * wL * wL) % pe
            # Peel K_3 ideal content P_i^{v_i} dividing both a(wL) and b(wL)
            vi = 0
            while vi < exp and aL % p == 0 and bL % p == 0:
                aL //= p
                bL //= p
                vi += 1
            if vi > 0:
                tot_v += deg_z * vi  # P_i*O_K is fixed by Z->-Z => vlog == 0 mod R!
            # Remaining primitive part (aL, bL) at P_i:
            if bL % p == 0:
                continue  # aL % p != 0 => unit at all ideals above P_i
            if not r_roots:
                continue
            rem_exp = exp - tot_v
            if rem_exp <= 0:
                continue
            r_target = ((-aL) * pow(bL, -1, p)) % p
            for rl in r_roots:
                if rl == r_target:
                    rL = _hensel_lift_z(side, rl, p, p ** (rem_exp + 1))
                    val = (aL + bL * rL)
                    v = 0
                    while v < rem_exp and val % p == 0:
                        val //= p
                        v += 1
                    if v > 0:
                        key, j_pos = m6.canon_orbit_c6(side, p, wl, rl)
                        out.append((key, j_pos, v))
                        tot_v += v
                    break
        # Degree-1 element a+bZ: leftover norm valuation cannot sit on a higher-degree
        # prime.  On side==1, len(r_roots)==2 means f(Z) has an irreducible quadratic
        # factor fixed by Z -> -Z, but {1, Z} is a basis of that residue field, so
        # a+bZ vanishes there only when P_i divides both a and b — already peeled as
        # K_3 content.  On side==0, len(r_roots)==2 is the normal full split of Z^2-M.
        # Either way, tot_v != exp is an incomplete factorization.
        if tot_v != exp:
            return None
    return out


class DescentLib:
    """ctypes wrapper around libdescent_mnt6.so (Phase 3 CPU / Phase 4 CUDA drop-in ABI)."""

    def __init__(self, fb_path: str, so_path: str = ""):
        if not so_path:
            so_path = os.environ.get("MNT6_DESCENT_LIB") or _default_lib_path()
        self.lib = ctypes.CDLL(so_path)
        self.lib.mnt6_fb_open.argtypes = [ctypes.c_char_p]
        self.lib.mnt6_fb_open.restype = ctypes.c_int
        self.lib.mnt6_fb_close.argtypes = []
        self.lib.mnt6_fb_close.restype = None
        self.lib.mnt6_fb_add_extra.argtypes = [ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        self.lib.mnt6_fb_add_extra.restype = None
        self.lib.mnt6_fb_clear_extra.argtypes = []
        self.lib.mnt6_fb_clear_extra.restype = None
        self.lib.mnt6_factor_str.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        self.lib.mnt6_factor_str.restype = ctypes.c_int
        self.lib.mnt6_stage5b_search.argtypes = [
            ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
        ]
        self.lib.mnt6_stage5b_search.restype = ctypes.c_int
        self.lib.mnt6_stage5a_kf_shortball_batch.argtypes = [
            ctypes.c_char_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int64), ctypes.c_char_p, ctypes.c_int,
        ]
        self.lib.mnt6_stage5a_kf_shortball_batch.restype = ctypes.c_int

        self.has_cuda = False
        if not os.environ.get("MNT6_NO_CUDA") and hasattr(self.lib, "mnt6_cuda_available"):
            self.lib.mnt6_cuda_available.argtypes = []
            self.lib.mnt6_cuda_available.restype = ctypes.c_int
            self.has_cuda = bool(self.lib.mnt6_cuda_available())

        rc = self.lib.mnt6_fb_open(fb_path.encode())
        if rc != 0:
            raise RuntimeError(f"mnt6_fb_open({fb_path}) failed rc={rc}")

    def close(self):
        self.lib.mnt6_fb_close()

    def add_extra(self, side: int, ell: int, wl: int, rl: int):
        if ell < (1 << 64):
            self.lib.mnt6_fb_add_extra(side, ell, wl, rl)

    def clear_extra(self):
        self.lib.mnt6_fb_clear_extra()

    def factor_smooth(self, n: int, max_p_bits: int, rho_steps: int = 65536) -> Optional[list[tuple[int, int]]]:
        buf = ctypes.create_string_buffer(8192)
        rc = self.lib.mnt6_factor_str(str(abs(n)).encode(), max_p_bits, rho_steps, buf, 8192)
        if rc != 1:
            return None
        s = buf.value.decode().strip()
        if not s:
            return []
        out = []
        for tok in s.split():
            p_s, e_s = tok.split(":")
            out.append((int(p_s), int(e_s)))
        return out

    def stage5b_search(
        self,
        q_side: int,
        q: int,
        basis6: list[list[int]],
        H: tuple[int, int, int, int, int, int],
        thresh_g: int,
        thresh_f: int,
        max_p_g: int,
        max_p_f: int,
        max_missing: int,
        max_cands: int = 12,
        n_threads: int = DEFAULT_THREADS,
        max_ms: int = 15000,
    ) -> list[tuple[tuple[int, int, int], tuple[int, int, int], int, int]]:
        b_arr = (ctypes.c_int64 * 36)(*[int(x) for row in basis6 for x in row])
        h_arr = (ctypes.c_int * 6)(*[int(x) for x in H])
        out_ab = (ctypes.c_int64 * (max_cands * 6))()
        out_nm = (ctypes.c_int * max_cands)()
        out_mm = (ctypes.c_uint64 * max_cands)()
        n_ret = self.lib.mnt6_stage5b_search(
            q_side, q & 0xFFFFFFFFFFFFFFFF, q >> 64,
            b_arr, h_arr, thresh_g, thresh_f, max_p_g, max_p_f,
            max_missing, max_cands, n_threads, max_ms,
            out_ab, out_nm, out_mm,
        )
        res = []
        for i in range(n_ret):
            a = (int(out_ab[i * 6 + 0]), int(out_ab[i * 6 + 1]), int(out_ab[i * 6 + 2]))
            b = (int(out_ab[i * 6 + 3]), int(out_ab[i * 6 + 4]), int(out_ab[i * 6 + 5]))
            res.append((a, b, int(out_nm[i]), int(out_mm[i])))
        return res

    def stage5a_kf_shortball_batch(
        self,
        bases_str: bytes,
        n_bases: int,
        cof_lim_bits: int = 235,
        max_p_bits: int = 72,
        ecm_B1: int = 12000,
        ecm_curves: int = 16,
        n_threads: int = DEFAULT_THREADS,
    ) -> Optional[tuple[int, list[int], list[tuple[int, int]]]]:
        out_idx = ctypes.c_int(-1)
        out_u = (ctypes.c_int64 * 12)()
        out_fac = ctypes.create_string_buffer(8192)
        rc = self.lib.mnt6_stage5a_kf_shortball_batch(
            bases_str, n_bases, cof_lim_bits, max_p_bits, ecm_B1, ecm_curves,
            n_threads, ctypes.byref(out_idx), out_u, out_fac, 8192,
        )
        if rc != 1:
            return None
        s = out_fac.value.decode().strip()
        pe = []
        for tok in s.split():
            p_s, e_s = tok.split(":")
            pe.append((int(p_s), int(e_s)))
        return int(out_idx.value), [int(out_u[i]) for i in range(12)], pe


def weighted_sq_lll(q: int, wq: int, rq: int, W: int = 256) -> list[list[int]]:
    wq %= q
    w2 = (wq * wq) % q
    rq %= q
    B = [
        [q, 0, 0, 0, 0, 0],
        [(-wq) % q, 1, 0, 0, 0, 0],
        [(-w2) % q, 0, 1, 0, 0, 0],
        [(-rq) % q, 0, 0, W, 0, 0],
        [(-(wq * rq)) % q, 0, 0, 0, W, 0],
        [(-(w2 * rq)) % q, 0, 0, 0, 0, W],
    ]
    red = s6._lll_reduce(B)
    vecs = [[v[0], v[1], v[2], v[3] // W, v[4] // W, v[5] // W] for v in red]
    vecs.sort(key=lambda v: (abs(v[3]) + abs(v[4]) + abs(v[5]), abs(v[0]) + abs(v[1]) + abs(v[2])))
    return vecs


def stage5a_lll_basis(z) -> list[list[int]]:
    z0, z1 = z
    c = m6.fp3_mul(m6.fp3_add(z0, (1, 0, 0)), m6.fp3_inv(z1))
    Mc = s6._fp3_mul_matrix_mod_p(c)
    W = math.isqrt(M_PARAM)
    B = [[P if i == j else 0 for j in range(6)] for i in range(3)] + [
        [Mc[i][0], Mc[i][1], Mc[i][2], W if i == 0 else 0, W if i == 1 else 0, W if i == 2 else 0]
        for i in range(3)
    ]
    red = s6._lll_reduce(B)
    return [[v[0], v[1], v[2], v[3] // W, v[4] // W, v[5] // W] for v in red]


# ---------------- Stage 5a seed schedule ----------------
# Seed collision fix (2026-12-21): previously cur_seed = seed + attempt*0x9E3779B9 and the
# cluster used w_seed = cur_seed + idx*0x9E3779B9, so attempt a+1 on worker i reused the seed of
# attempt a on worker i+1.  Now every (target seed, log_gt call, attempt) gets its own 32-bit
# Stage 5a seed from a splitmix64 bijection, and the cluster derives worker seeds from it with a
# second bijection (see cluster_stage5a.stage5a_worker_seed), so seeds never repeat across
# attempts, workers, or separate log_gt calls within one process.
_SM64_MASK = (1 << 64) - 1
_STAGE5A_CALL_COUNTER = 0


def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & _SM64_MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _SM64_MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _SM64_MASK
    return (z ^ (z >> 31)) & _SM64_MASK


def stage5a_attempt_seed(seed: int, attempt: int, call_nonce: int = 0) -> int:
    """Deterministic, collision-free 32-bit Stage 5a seed for retry attempt (0-based).

    Key layout (injective for attempt < 2^16, call_nonce < 2^16):
        bits  0..15  attempt
        bits 16..31  call_nonce (per log_gt invocation)
        bits 32..63  target seed (low 32 bits)
    splitmix64 is a bijection on 64 bits, so distinct keys give distinct 64-bit outputs; the
    output is folded to 32 bits by xor, and any fold collision is resolved by re-mixing with a
    probe counter until the value is unused in this process (tracked in _STAGE5A_USED_SEEDS).
    """
    if not (0 <= attempt < (1 << 16)):
        raise ValueError(f"attempt out of range for seed schedule: {attempt}")
    key = ((int(seed) & 0xFFFFFFFF) << 32) | ((int(call_nonce) & 0xFFFF) << 16) | attempt
    probe = 0
    while True:
        h = _splitmix64(key ^ ((probe * 0xD1B54A32D192ED03) & _SM64_MASK)) if probe else _splitmix64(key)
        cand = ((h >> 32) ^ h) & 0xFFFFFFFF
        if cand not in _STAGE5A_USED_SEEDS:
            _STAGE5A_USED_SEEDS.add(cand)
            return cand
        probe += 1


_STAGE5A_USED_SEEDS: set[int] = set()


# ---------------- Stage 5a / 5b / 5c Descent Solver ----------------
class _BudgetExhausted(Exception):
    pass


class Stage5bSuspended(RuntimeError):
    """Raised when a Stage 5b attempt hits its time or stagnation cap with roots remaining."""

    def __init__(
        self,
        reason: str,
        missing_roots: list[tuple[int, int, int, int]],
        solved_count: int,
        total_roots: int,
        stagnated: bool = False,
    ):
        super().__init__(reason)
        self.reason = reason
        self.missing_roots = list(missing_roots)
        self.solved_count = int(solved_count)
        self.total_roots = int(total_roots)
        self.stagnated = bool(stagnated)


class DescentSolver:
    def __init__(self, tbl: s6.MmapFBTable, dlib: DescentLib, n_threads: int = DEFAULT_THREADS, verbose: bool = True,
                 cache_path: Optional[str] = None, cluster_stage5a: Optional[bool] = None,
                 cluster_stage5b: Optional[bool] = None):
        self.tbl = tbl
        self.dlib = dlib
        self.n_threads = n_threads
        self.verbose = verbose
        self._lock = threading.RLock()
        self.cluster_stage5a = (os.environ.get("MNT6_CLUSTER_5A") == "1") if cluster_stage5a is None else bool(cluster_stage5a)
        if cluster_stage5b is None:
            env_5b = os.environ.get("STAGE5B_CLUSTER", os.environ.get("MNT6_CLUSTER_5B", "0"))
            self.cluster_stage5b = (env_5b == "1")
        else:
            self.cluster_stage5b = bool(cluster_stage5b)
        self.cache_path = cache_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "descent_cache.json")
        self.extra_logs: dict[tuple[int, int, int, int], int] = {}
        if self.cache_path and os.path.exists(self.cache_path):
            try:
                with open(self.cache_path) as cf:
                    raw = json.load(cf)
                for k, v in raw.items():
                    s, e, w, r = map(int, k.split(","))
                    val = int(v, 0) if isinstance(v, str) else int(v)
                    self.extra_logs[(s, e, w, r)] = val % R
                    self.dlib.add_extra(s, e, w, r)
            except Exception:
                pass
        self.p_twist = m6.find_twist_point()
        self.t_g = m6.tate_pairing((m6.GX, m6.GY), self.p_twist)
        self.log_t_g: Optional[int] = None
        # Stats for reporting
        self.stats = {"nodes": 0, "max_depth": 0, "max_q_bits": 0, "t_5a": 0.0, "t_5b": 0.0, "t_5c": 0.0}
        self._pool5b = None
        if self.cluster_stage5b and self.dlib.has_cuda:
            from cluster_stage5b import Stage5bClusterPool
            self._pool5b = Stage5bClusterPool(self.dlib, local_threads=self.n_threads, verbose=self.verbose)
            self._pool5b.start(initial_extra=list(self.extra_logs.keys()))

    def close(self):
        if self._pool5b is not None:
            self._pool5b.close()
            self._pool5b = None

    def get_vlog(self, canon_key: tuple[int, int, int, int]) -> Optional[int]:
        with self._lock:
            v = self.extra_logs.get(canon_key)
        if v is not None:
            return v
        side, ell, wl, rl = canon_key
        if ell <= 0xFFFFFFFF:
            return self.tbl.lookup_canonical(side, ell, wl, rl)
        return None

    def put_vlog(self, canon_key: tuple[int, int, int, int], val: int):
        val %= R
        side, ell, wl, rl = canon_key
        with self._lock:
            self.extra_logs[canon_key] = val
            if self._pool5b is not None:
                self._pool5b.add_extra(side, ell, wl, rl)
            else:
                self.dlib.add_extra(side, ell, wl, rl)
            if self.cache_path:
                try:
                    _atomic_write_json(
                        self.cache_path,
                        {",".join(map(str, k)): hex(v) for k, v in self.extra_logs.items()},
                    )
                except Exception as exc:
                    if self.verbose:
                        print(f"  [cache] failed writing {self.cache_path}: {exc}", flush=True)

    @staticmethod
    def _child_allowed(parent_side: int, parent_q: int, child_side: int, child_q: int) -> bool:
        pqb, cqb = parent_q.bit_length(), child_q.bit_length()
        if child_side == parent_side:
            if child_q < parent_q:
                return True
            # small parents: allow a missing same-side child up to 2 bits larger (depth/visiting caps prevent loops)
            return parent_q < (1 << 34) and child_q < (parent_q << 2)
        if parent_side == 1:  # f -> g: allow +3 bits (strictly shrinking with g->f -4 bits)
            return cqb <= max(37, pqb + 3)
        else:                 # g -> f: require at least -4 bits (and <=31b when pqb<=37)
            return cqb <= (min(pqb - 2, 31) if pqb <= 35 else pqb - 4)

    def _box_schedule(self, side: int, q_bits: int, depth: int):
        """Return list of (W, H, tg, tf, max_p_g, max_p_f, max_miss, max_ms) configs."""
        if self.dlib.has_cuda:
            # Phase 4 RTX 5090 GPU 6D sieve + 2-stage exact-cofactor ranking:
            # - H_big (526.8M pts, ~21ms GPU) for >=34b ideals
            # - H_leaf (222.1M pts, ~12ms GPU, tg=52, tf=12) for <=33b leaves so sg=52..61 hits are never dropped!
            H_2B  = (48, 32, 22, 16, 12, 9)
            H_big = (36, 24, 16, 12, 10, 8)
            H_leaf = (28, 20, 14, 11, 9, 7)
            if side == 1:
                if q_bits >= 60:
                    mf = max(50, min(q_bits - 5, 61))
                    return [
                        (64,   H_2B,  60, 10, 52, mf, 6, 8000),
                        (96,   H_2B,  60, 10, 52, mf, 6, 8000),
                        (128,  H_2B,  60, 10, 52, mf, 6, 8000),
                        (192,  H_2B,  60, 10, 52, mf, 6, 8000),
                        (48,   H_2B,  60, 10, 52, mf, 6, 8000),
                        (160,  H_2B,  60, 10, 52, mf, 6, 8000),
                        (256,  H_2B,  60, 10, 52, mf, 6, 8000),
                        (80,   H_2B,  60, 10, 52, mf, 6, 8000),
                        (32,   H_2B,  60, 10, 52, mf, 6, 8000),
                        (320,  H_2B,  60, 10, 52, mf, 6, 8000),
                        (384,  H_2B,  60, 10, 52, mf, 6, 8000),
                        (512,  H_2B,  60, 10, 52, mf, 6, 8000),
                        (24,   H_2B,  60, 10, 52, mf, 6, 8000),
                        (16,   H_2B,  60, 10, 52, mf, 6, 8000),
                    ]
                elif q_bits >= 56:
                    mf = max(48, min(q_bits - 3, 55))
                    return [
                        (64,   H_2B,  58, 10, 50, mf, 5, 6500),
                        (96,   H_2B,  58, 10, 50, mf, 5, 6500),
                        (128,  H_2B,  58, 10, 50, mf, 5, 6500),
                        (48,   H_2B,  58, 10, 50, mf, 5, 6500),
                        (192,  H_2B,  58, 10, 50, mf, 5, 6500),
                        (32,   H_2B,  58, 10, 50, mf, 5, 6500),
                        (256,  H_2B,  58, 10, 50, mf, 5, 6500),
                        (80,   H_2B,  58, 10, 50, mf, 5, 6500),
                        (160,  H_2B,  58, 10, 50, mf, 5, 6500),
                        (320,  H_2B,  58, 10, 50, mf, 5, 6500),
                        (24,   H_2B,  58, 10, 50, mf, 5, 6500),
                        (384,  H_2B,  58, 10, 50, mf, 5, 6500),
                    ]
                elif q_bits >= 48:
                    mf = max(44, min(q_bits - 2, 52))
                    return [
                        (64,   H_big, 54, 10, 48, mf, 5, 4500),
                        (96,   H_big, 54, 10, 48, mf, 5, 4500),
                        (128,  H_big, 54, 10, 48, mf, 5, 4500),
                        (48,   H_big, 54, 10, 48, mf, 5, 4500),
                        (192,  H_big, 54, 10, 48, mf, 5, 4500),
                        (32,   H_big, 54, 10, 48, mf, 5, 4500),
                        (256,  H_big, 54, 10, 48, mf, 5, 4500),
                        (80,   H_big, 54, 10, 48, mf, 5, 4500),
                        (160,  H_big, 54, 10, 48, mf, 5, 4500),
                        (24,   H_big, 54, 10, 48, mf, 5, 4500),
                        (320,  H_big, 54, 10, 48, mf, 5, 4500),
                        (512,  H_big, 54, 10, 48, mf, 5, 4500),
                    ]
                elif q_bits >= 37:
                    mg = min(45, max(37, q_bits + 3))
                    mf = max(36, min(q_bits - 2, 42))
                    return [
                        (64,   H_big, 56, 12, mg, mf, 6, 3500),
                        (32,   H_big, 56, 12, mg, mf, 6, 3500),
                        (128,  H_big, 56, 12, mg, mf, 6, 3500),
                        (48,   H_big, 56, 12, mg, mf, 6, 3500),
                        (96,   H_big, 56, 12, mg, mf, 6, 3500),
                        (256,  H_big, 56, 12, mg, mf, 6, 3500),
                        (16,   H_big, 56, 12, mg, mf, 6, 3500),
                    ]
                elif q_bits >= 33:
                    mg = max(37, q_bits + 3)
                    mf = max(31, q_bits - 1)
                    return [
                        (32,   H_big,  52, 10, mg, mf, 4, 4000),
                        (64,   H_big,  52, 10, mg, mf, 4, 4000),
                        (96,   H_big,  52, 10, mg, mf, 4, 4000),
                        (16,   H_big,  52, 10, mg, mf, 4, 4000),
                        (128,  H_big,  52, 10, mg, mf, 4, 4000),
                        (48,   H_big,  52, 10, mg, mf, 4, 4000),
                    ]
                else:  # <=32b f-side
                    mf = 31
                    return [
                        (16,   H_big,  52, 10, 37, mf, 3, 4000),
                        (32,   H_big,  52, 10, 37, mf, 3, 4000),
                        (24,   H_big,  52, 10, 37, mf, 3, 4000),
                        (64,   H_big,  52, 10, 37, mf, 3, 4000),
                        (8,    H_big,  52, 10, 37, mf, 3, 4000),
                        (128,  H_big,  52, 10, 37, mf, 3, 4000),
                    ]
            else:  # g-side on GPU (Stage 1 + Stage 2 CUDA: 2M surv in ~1.5s!)
                if q_bits >= 40:
                    mg = max(35, min(q_bits - 2, 45))
                    mf = max(31, min(q_bits - 3, 42))
                    return [
                        (4,    H_big, 50, 10, mg, mf, 4, 4000),
                        (8,    H_big, 50, 10, mg, mf, 4, 4000),
                        (2,    H_big, 50, 10, mg, mf, 4, 4000),
                        (6,    H_big, 50, 10, mg, mf, 4, 4000),
                        (12,   H_big, 50, 10, mg, mf, 4, 4000),
                        (3,    H_big, 50, 10, mg, mf, 4, 4000),
                        (16,   H_big, 50, 10, mg, mf, 4, 4000),
                        (1,    H_big, 50, 10, mg, mf, 4, 4000),
                    ]
                elif q_bits >= 34:
                    mg = max(32, min(q_bits - 1, 38))
                    mf = max(31, min(q_bits - 2, 34)) if q_bits <= 35 else max(31, min(q_bits - 4, 34))
                    return [
                        (4,    H_big,  52, 10, mg, mf, 3, 4000),
                        (2,    H_big,  52, 10, mg, mf, 3, 4000),
                        (6,    H_big,  52, 10, mg, mf, 3, 4000),
                        (8,    H_big,  52, 10, mg, mf, 3, 4000),
                        (12,   H_big,  52, 10, mg, mf, 3, 4000),
                        (16,   H_big,  52, 10, mg, mf, 3, 4000),
                        (1,    H_big,  52, 10, mg, mf, 3, 4000),
                    ]
                else:  # <=33b g-side leaf on GPU: tg=44, tf=10 hits n_miss=0 on first W!
                    mg = min(33, q_bits) if q_bits >= 32 else 32
                    mf = 31
                    mm = 0 if depth >= 8 else (1 if depth >= 7 else 2)
                    # H_2B + mixed small/large W: small W closes e.g. q=905258929, W=32 closes e.g. q=1136799007
                    return [
                        (2,    H_2B,  58, 10, mg, mf, mm, 15000),
                        (32,   H_2B,  58, 10, mg, mf, mm, 15000),
                        (4,    H_2B,  58, 10, mg, mf, mm, 15000),
                        (16,   H_2B,  58, 10, mg, mf, mm, 15000),
                        (64,   H_2B,  58, 10, mg, mf, mm, 15000),
                        (1,    H_2B,  58, 10, mg, mf, mm, 15000),
                        (48,   H_2B,  58, 10, mg, mf, mm, 15000),
                        (8,    H_2B,  58, 10, mg, mf, mm, 15000),
                        (96,   H_2B,  58, 10, mg, mf, mm, 15000),
                        (3,    H_big, 52, 10, mg, mf, mm, 12000),
                    ]

        H = (28, 20, 14, 11, 9, 7)
        if side == 1:
            if q_bits >= 60:
                mf = max(50, min(q_bits - 6, 60))
                return [
                    (256, H, 54, 10, 50, mf, 6, 15000),
                    (512, H, 54, 10, 50, mf, 6, 15000),
                    (128, H, 54, 10, 50, mf, 6, 15000),
                    (1024,H, 54, 10, 50, mf, 7, 15000),
                    (64,  H, 52, 10, 50, mf, 7, 15000),
                ]
            elif q_bits >= 48:
                mf = max(42, min(q_bits - 5, 52))
                return [
                    (128, H, 54, 10, 46, mf, 6, 12000),
                    (256, H, 54, 10, 46, mf, 6, 12000),
                    (64,  H, 52, 10, 46, mf, 6, 12000),
                    (512, H, 54, 10, 46, mf, 6, 12000),
                    (32,  H, 52, 10, 46, mf, 6, 14000),
                    (16,  H, 52, 10, 46, mf, 6, 14000),
                    (8,   H, 52, 10, 46, mf, 6, 14000),
                    (1024,H, 54, 10, 46, mf, 6, 14000),
                ]
            elif q_bits >= 37:
                mf = max(36, min(q_bits - 2, 42))
                return [
                    (32,  H, 52, 10, 43, mf, 6, 14000),
                    (64,  H, 52, 10, 43, mf, 6, 14000),
                    (16,  H, 52, 10, 43, mf, 6, 14000),
                    (128, H, 52, 10, 43, mf, 6, 14000),
                    (256, H, 52, 10, 43, mf, 6, 14000),
                ]
            elif q_bits >= 33:
                mf = max(31, q_bits - 1)
                return [
                    (32,  H, 50, 10, 42, mf, 4, 9500),
                    (64,  H, 50, 10, 42, mf, 4, 9500),
                    (16,  H, 50, 10, 42, mf, 4, 9500),
                    (128, H, 50, 10, 42, mf, 4, 9500),
                ]
            else:  # <=32b f-side
                mf = 31
                return [
                    (16,  H, 48, 10, 38, mf, 3, 8000),
                    (32,  H, 48, 10, 38, mf, 3, 8000),
                    (8,   H, 48, 10, 38, mf, 3, 8000),
                    (64,  H, 48, 10, 38, mf, 3, 8000),
                ]
        else:  # g-side
            if q_bits >= 40:
                mg = max(35, min(q_bits - 2, 40))
                mf = max(31, min(q_bits - 3, 36))
                return [
                    (4,  H, 52, 12, mg, mf, 4, 9000),
                    (8,  H, 52, 12, mg, mf, 4, 9000),
                    (2,  H, 52, 12, mg, mf, 4, 9000),
                    (16, H, 52, 12, mg, mf, 4, 9000),
                ]
            elif q_bits >= 34:
                mg = max(32, min(q_bits - 1, 37))
                mf = max(31, q_bits - 2)
                return [
                    (2,  H, 50, 12, mg, mf, 4, 10000),
                    (4,  H, 50, 12, mg, mf, 4, 10000),
                    (8,  H, 50, 12, mg, mf, 4, 10000),
                    (16, H, 50, 12, mg, mf, 4, 10000),
                ]
            else:  # <=33b g-side leaf: each W takes ~6.5s and yields ~0.6 hits; try 5 W's for >95% hit rate!
                mg = 32
                mf = 31
                mm = 0 if depth >= 5 else (1 if depth >= 4 else 2)
                return [
                    (2,  H, 52, 12, mg, mf, mm, 8000),
                    (4,  H, 52, 12, mg, mf, mm, 8000),
                    (8,  H, 52, 12, mg, mf, mm, 8000),
                    (16, H, 52, 12, mg, mf, mm, 8000),
                    (1,  H, 52, 12, mg, mf, mm, 8000),
                    (32, H, 50, 12, mg, mf, mm, 8000),
                ]

    def _parse_cands_for_ideal(
        self, canon_key, side, q, max_p_g, max_p_f, max_try_cands, cands, cancel_event,
    ) -> list:
        """Validate/factor raw (a, b, n_miss_est, max_miss) search hits and compute their missing children.
        Returns parsed tuples (sort_key, a, b, g_id, f_id, target_coeff, missing_uniq), unsorted."""
        parsed_cands = []
        for a, b, n_miss_est, _ in cands[:max_try_cands]:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("cancelled")
            ng, nf = m6.eval_norms(a, b)
            if ng == 0 or nf == 0:
                continue
            if (ng if side == 0 else nf) % q != 0:
                continue
            if side == 0:
                ng_rem, eq = ng, 0
                while ng_rem % q == 0:
                    ng_rem //= q; eq += 1
                pe_g = self.dlib.factor_smooth(ng_rem, max_p_g, rho_steps=65536)
                if pe_g is None:
                    continue
                pe_g = sorted(pe_g + [(q, eq)])
                pe_f = self.dlib.factor_smooth(nf, max_p_f, rho_steps=65536)
                if pe_f is None:
                    continue
            else:
                nf_rem, eq = nf, 0
                while nf_rem % q == 0:
                    nf_rem //= q; eq += 1
                pe_f = self.dlib.factor_smooth(nf_rem, max_p_f, rho_steps=65536)
                if pe_f is None:
                    continue
                pe_f = sorted(pe_f + [(q, eq)])
                pe_g = self.dlib.factor_smooth(ng, max_p_g, rho_steps=65536)
                if pe_g is None:
                    continue
            g_id = factor_elem_ideals_exact(0, a, b, pe_g)
            f_id = factor_elem_ideals_exact(1, a, b, pe_f)
            if g_id is None or f_id is None:
                continue

            target_coeff = 0
            missing = []
            bad = False
            for s_cur, id_list, sgn in ((0, g_id, 1), (1, f_id, -1)):
                for key, jp, e in id_list:
                    if key == canon_key:
                        target_coeff = (target_coeff + sgn * e * W6_POW[jp]) % R
                    else:
                        if self.get_vlog(key) is None:
                            if not self._child_allowed(side, q, key[0], key[1]):
                                bad = True
                                break
                            missing.append(key)
                if bad:
                    break
            if bad or target_coeff == 0:
                continue
            missing_uniq = sorted(set(missing), key=lambda k: k[1])
            n_hard_g = sum(1 for k in missing_uniq if k[0] == 0 and k[1].bit_length() <= 31)
            max_b = max((k[1].bit_length() for k in missing_uniq), default=0)
            parsed_cands.append(((len(missing_uniq) > 0, n_hard_g, len(missing_uniq), max_b), a, b, g_id, f_id, target_coeff, missing_uniq))
        return parsed_cands

    def _descend_parsed_cands(
        self, canon_key, side, q, q_bits, depth, parsed_cands,
        visiting, failed, force_descend, budget, cancel_event,
    ) -> Optional[int]:
        """Try parsed candidates in order (caller sorts); descend missing children; return vlog or None."""
        dbg = os.environ.get("MNT6_DEBUG") == "1" and depth == 0
        cand_no = 0
        for _, a, b, g_id, f_id, target_coeff, missing_uniq in parsed_cands:
            cand_no += 1
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("cancelled")
            if not force_descend:
                v_now = self.get_vlog(canon_key)
                if v_now is not None:
                    return v_now
            with self._lock:
                skip_failed = any(ch in failed and failed[ch] <= depth + 1 for ch in missing_uniq)
            if skip_failed:
                if dbg:
                    bad = [ch for ch in missing_uniq if ch in failed and failed[ch] <= depth + 1]
                    print(f"  [5b-dbg d=0] ({side}, {q_bits}b q={q}) cand#{cand_no} n_miss={len(missing_uniq)} "
                          f"children={[(c[0], c[1].bit_length(), c[1]) for c in missing_uniq]} -> skip_failed "
                          f"(known-failed {[(c[0], c[1].bit_length(), c[1]) for c in bad]})", flush=True)
                continue
            if dbg:
                print(f"  [5b-dbg d=0] ({side}, {q_bits}b q={q}) cand#{cand_no} n_miss={len(missing_uniq)} "
                      f"children={[(c[0], c[1].bit_length(), c[1]) for c in missing_uniq]} budget={budget[0] if budget is not None else '-'}", flush=True)
            ok_children = True
            fail_reason = None
            fail_child = None
            child_budget = budget
            if depth == 0 and budget is None:
                if self.dlib.has_cuda:
                    nm = len(missing_uniq)
                    # Fix 1 (2026-12-23): n_miss>=3 root branches burned ~64-90 searches (~75-100 s) each
                    # on the 48b root of the 62b replay split; give them a much smaller budget.
                    hard_budget = int(os.environ.get("MNT6_5B_ROOT_HARD_BUDGET", "64"))  # tuned 2026-12-24 (was 16)
                    child_budget = [110 if nm == 1 else (90 if nm == 2 else hard_budget)]
                else:
                    child_budget = [18 if len(missing_uniq) <= 2 else 12]
            for child in missing_uniq:
                try:
                    self.descend_ideal(child, depth=depth + 1, visiting=visiting, failed=failed,
                                       budget=child_budget, cancel_event=cancel_event)
                except _BudgetExhausted:
                    fail_reason, fail_child = "budget_exhausted", child
                    if depth == 0:
                        if self.verbose:
                            print(f"  [5b d=0] branch budget exhausted on ({side}, {q_bits}b q={q}) cand (n_miss={len(missing_uniq)}), trying next", flush=True)
                        ok_children = False
                        break
                    raise
                except Exception as exc_child:
                    if cancel_event is not None and cancel_event.is_set():
                        raise RuntimeError("cancelled") from exc_child
                    fail_reason, fail_child = "child_failed", child
                    if dbg:
                        print(f"  [5b-dbg d=0] ({side}, {q_bits}b q={q}) cand#{cand_no} child "
                              f"({child[0]}, {child[1].bit_length()}b q={child[1]}) raised: {str(exc_child)[:120]}", flush=True)
                    ok_children = False
                    break
            if not ok_children:
                if dbg:
                    fc = fail_child
                    print(f"  [5b-dbg d=0] ({side}, {q_bits}b q={q}) cand#{cand_no} n_miss={len(missing_uniq)} -> {fail_reason} "
                          f"on child {(fc[0], fc[1].bit_length(), fc[1]) if fc else None} "
                          f"budget_left={child_budget[0] if child_budget is not None else '-'}", flush=True)
                continue

            t5c = time.perf_counter()
            other_sum = m6.sm_contrib(a, b, self.tbl.sm_vlogs)
            for key, jp, e in g_id:
                if key != canon_key:
                    other_sum = (other_sum + e * W6_POW[jp] * self.get_vlog(key)) % R
            for key, jp, e in f_id:
                if key != canon_key:
                    other_sum = (other_sum - e * W6_POW[jp] * self.get_vlog(key)) % R
            val = ((-other_sum) * pow(target_coeff, -1, R)) % R
            with self._lock:
                self.stats["t_5c"] += time.perf_counter() - t5c
            if not force_descend:
                self.put_vlog(canon_key, val)
            if dbg:
                print(f"  [5b-dbg d=0] ({side}, {q_bits}b q={q}) cand#{cand_no} n_miss={len(missing_uniq)} -> solved", flush=True)
            return val
        if dbg:
            print(f"  [5b-dbg d=0] ({side}, {q_bits}b q={q}) all {cand_no} candidates of this batch exhausted", flush=True)
        return None

    def _try_cands_for_ideal(
        self, canon_key, side, q, q_bits, depth, max_p_g, max_p_f, max_try_cands,
        cands, visiting, failed, force_descend, budget, cancel_event,
    ) -> Optional[int]:
        parsed_cands = self._parse_cands_for_ideal(
            canon_key, side, q, max_p_g, max_p_f, max_try_cands, cands, cancel_event)
        parsed_cands.sort(key=lambda x: x[0])
        return self._descend_parsed_cands(
            canon_key, side, q, q_bits, depth, parsed_cands,
            visiting, failed, force_descend, budget, cancel_event,
        )

    def descend_ideal(self, ideal_key: tuple[int, int, int, int], depth: int = 0,
                      visiting: Optional[set] = None, failed: Optional[dict] = None,
                      force_descend: bool = False, budget: Optional[list] = None,
                      cancel_event: Optional[threading.Event] = None) -> int:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("cancelled")
        side, q, wq, rq = ideal_key
        canon_key, _ = m6.canon_orbit_c6(side, q, wq, rq)
        if not force_descend:
            v = self.get_vlog(canon_key)
            if v is not None:
                return v
        if visiting is None:
            visiting = set()
        if failed is None:
            failed = {}
        with self._lock:
            is_known_failed = (canon_key in failed and failed[canon_key] <= depth)
        if is_known_failed:
            raise RuntimeError(f"known failed {canon_key} at d<={depth}")
        if canon_key in visiting:
            raise RuntimeError(f"cycle on {canon_key}")
        if depth > 7:
            raise RuntimeError(f"max_depth=7 exceeded on {canon_key} ({q.bit_length()}b)")
        visiting.add(canon_key)
        with self._lock:
            self.stats["nodes"] += 1
            if depth > self.stats["max_depth"]:
                self.stats["max_depth"] = depth
            if q.bit_length() > self.stats["max_q_bits"]:
                self.stats["max_q_bits"] = q.bit_length()
        try:
            q_bits = q.bit_length()
            sched = self._box_schedule(side, q_bits, depth)
            is_small_g_leaf = (side == 0 and q_bits <= 33)
            if is_small_g_leaf and depth >= 1 and self.dlib.has_cuda:
                # tuned 2026-12-24: default side-0 leaf W order; override with MNT6_5B_S0_LEAF_W_ORDER
                # (set it to "default" to restore the raw _box_schedule order).
                _order = os.environ.get("MNT6_5B_S0_LEAF_W_ORDER", "").strip()
                if not _order:
                    _order = "2,4,16,32,64,1,48,8,96,3"
                elif _order.lower() == "default":
                    _order = ""
                if _order:
                    try:
                        _want = [int(x) for x in _order.replace(";", ",").split(",") if x.strip()]
                        _by_w = {}
                        for _e in sched:
                            _by_w.setdefault(_e[0], []).append(_e)
                        _new = []
                        for _w in _want:
                            _new.extend(_by_w.pop(_w, []))
                        for _e in sched:
                            if _e[0] in _by_w:
                                _new.append(_e)
                                _by_w.pop(_e[0])
                        sched = _new
                    except ValueError:
                        pass
            # Fix 2b: depth-6 used max_miss=0 (fully-known relations only), which doomed hard depth-6
            # leaves to 0-candidate loops.  Allow max_miss=1 at depth 6 when the branch budget allows.
            d6_miss = 0
            if depth >= 6 and os.environ.get("MNT6_5B_D6_MAXMISS1", "1") == "1":
                min_left = int(os.environ.get("MNT6_5B_D6_MIN_BUDGET", "4"))
                if budget is None or budget[0] >= min_left:
                    d6_miss = 1
            if is_small_g_leaf and depth >= 1:
                mm_cap = d6_miss if depth >= 6 else (1 if depth >= 5 else 2)
                lim = (6 if depth >= 4 else 8) if self.dlib.has_cuda else 3
                sched = [(W, H, tg, tf, mg, mf, min(mm, mm_cap), min(ms, 6000)) for (W, H, tg, tf, mg, mf, mm, ms) in sched[:lim]]
                max_try_cands = 2
            elif depth == 1:
                sched = sched[:5] if self.dlib.has_cuda else sched[:3]
                max_try_cands = 4 if self.dlib.has_cuda else 3
            elif depth == 2:
                sched = sched[:4] if self.dlib.has_cuda else sched[:2]
                max_try_cands = 3 if self.dlib.has_cuda else 2
            elif depth >= 3:
                mm_cap = d6_miss if depth >= 6 else (1 if depth >= 5 else 2)
                lim = 3 if self.dlib.has_cuda else 2
                sched = [(W, H, tg, tf, mg, mf, min(mm, mm_cap), min(ms, 6000)) for (W, H, tg, tf, mg, mf, mm, ms) in sched[:lim]]
                max_try_cands = 2
            else:
                max_try_cands = 10

            if self._pool5b is None:
                sched_idx = 0
                # Fix 1: depth-0 multi-W candidate collection.  Search the first K box sizes, pool all
                # candidates, and descend them best-first (n_miss<=2 before n_miss>=3) instead of
                # exhausting every candidate of W#1 before looking at W#2.
                root_collect = int(os.environ.get("MNT6_5B_ROOT_COLLECT_W", "5"))
                if depth == 0 and root_collect > 1 and len(sched) > 1:
                    pooled = []
                    seen_ab = set()
                    n_collected_w = 0
                    for W, H, tg, tf, max_p_g, max_p_f, max_miss, max_ms in sched:
                        if cancel_event is not None and cancel_event.is_set():
                            raise RuntimeError("cancelled")
                        sched_idx += 1
                        n_collected_w += 1
                        t0 = time.perf_counter()
                        red = weighted_sq_lll(q, wq, rq, W=W)
                        cands = self.dlib.stage5b_search(
                            side, q, red, H, tg, tf, max_p_g, max_p_f, max_miss,
                            max_cands=12, n_threads=self.n_threads, max_ms=max_ms
                        )
                        self.stats["t_5b"] += time.perf_counter() - t0
                        if self.verbose:
                            print(f"  [5b d=0] ({side}, {q_bits}b q={q}) W={W} -> {len(cands)} cands "
                                  f"(best n_miss={cands[0][2] if cands else '-'}) [collect {n_collected_w}/{len(sched)}]", flush=True)
                        fresh = []
                        for c in cands:
                            key_ab = (tuple(c[0]), tuple(c[1]))
                            if key_ab in seen_ab:
                                continue
                            seen_ab.add(key_ab)
                            fresh.append(c)
                        if fresh:
                            pooled.extend(self._parse_cands_for_ideal(
                                canon_key, side, q, max_p_g, max_p_f, len(fresh), fresh, cancel_event))
                        if any(len(pc[6]) <= 1 for pc in pooled):
                            break  # an n_miss<=1 candidate is in hand: stop collecting
                        # tuned 2026-12-24: after root_collect W, stop only if an n_miss<=2 candidate is
                        # pooled; if the best is n_miss>=3 (or nothing yet), keep scanning the remaining
                        # W of the root schedule before burning branch budgets on n_miss>=3 candidates.
                        if n_collected_w >= root_collect and any(len(pc[6]) <= 2 for pc in pooled):
                            break
                    if pooled:
                        # easy candidates first: n_miss<=2 group before n_miss>=3, then
                        # (n_miss, max child bits, sum child bits, #hard small g children)
                        def _root_rank(pc):
                            miss = pc[6]
                            nm = len(miss)
                            bits = [k[1].bit_length() for k in miss]
                            n_hard_g = pc[0][1]
                            return (nm >= 3, nm, max(bits, default=0), sum(bits), n_hard_g)
                        pooled.sort(key=_root_rank)
                        if self.verbose:
                            print(f"  [5b d=0] ({side}, {q_bits}b q={q}) pooled {len(pooled)} cands from {n_collected_w} W: "
                                  f"n_miss={[len(pc[6]) for pc in pooled]}", flush=True)
                        val = self._descend_parsed_cands(
                            canon_key, side, q, q_bits, depth, pooled,
                            visiting, failed, force_descend, budget, cancel_event,
                        )
                        if val is not None:
                            return val
                # Fix 2a: cap consecutive empty-W retries on <=33b side-0 leaves.
                leaf_empty_cap = int(os.environ.get("MNT6_5B_LEAF_EMPTY_CAP", "3"))
                empty_streak = 0
                sched_rest = sched[sched_idx:]
                for pos_w, (W, H, tg, tf, max_p_g, max_p_f, max_miss, max_ms) in enumerate(sched_rest):
                    if cancel_event is not None and cancel_event.is_set():
                        raise RuntimeError("cancelled")
                    if budget is not None:
                        if budget[0] <= 0:
                            raise _BudgetExhausted()
                        budget[0] -= 1
                    eff_ms = max_ms if (depth == 0 or is_small_g_leaf) else min(max_ms, 8000 if depth == 1 else 6000)
                    t0 = time.perf_counter()
                    red = weighted_sq_lll(q, wq, rq, W=W)
                    cands = self.dlib.stage5b_search(
                        side, q, red, H, tg, tf, max_p_g, max_p_f, max_miss,
                        max_cands=12, n_threads=self.n_threads, max_ms=eff_ms
                    )
                    self.stats["t_5b"] += time.perf_counter() - t0
                    if self.verbose:
                        print(f"  [5b d={depth}] ({side}, {q_bits}b q={q}) W={W} -> {len(cands)} cands "
                              f"(best n_miss={cands[0][2] if cands else '-'})", flush=True)
                    val = self._try_cands_for_ideal(
                        canon_key, side, q, q_bits, depth, max_p_g, max_p_f, max_try_cands,
                        cands, visiting, failed, force_descend, budget, cancel_event,
                    )
                    if val is not None:
                        return val
                    if is_small_g_leaf and depth >= 1 and leaf_empty_cap > 0:
                        empty_streak = empty_streak + 1 if not cands else 0
                        if empty_streak >= leaf_empty_cap:
                            if self.verbose:
                                print(f"  [5b d={depth}] ({side}, {q_bits}b q={q}) {empty_streak} consecutive empty W -> stop leaf", flush=True)
                            if os.environ.get("MNT6_DEBUG") == "1":
                                untried = [e[0] for e in sched_rest[pos_w + 1:]]
                                tried = [e[0] for e in sched_rest[:pos_w + 1]]
                                print(f"  [5b-dbg leafcap] d={depth} ({side}, {q_bits}b q={q}) cap={leaf_empty_cap} "
                                      f"tried W={tried} untried W={untried} budget_left={budget[0] if budget is not None else '-'}", flush=True)
                            break
            else:
                idx = 0
                while idx < len(sched):
                    if cancel_event is not None and cancel_event.is_set():
                        raise RuntimeError("cancelled")
                    if not force_descend:
                        v_now = self.get_vlog(canon_key)
                        if v_now is not None:
                            return v_now
                    rem = len(sched) - idx
                    batch_n = self._pool5b.suggest_batch_size(rem)
                    if depth >= 2:
                        batch_n = min(batch_n, 3)
                    if budget is not None:
                        with self._lock:
                            if budget[0] <= 0:
                                raise _BudgetExhausted()
                            batch_n = min(batch_n, budget[0])
                    batch_entries = sched[idx:idx + batch_n]
                    idx += batch_n

                    comp_q: queue.Queue = queue.Queue()
                    jobs = []
                    meta = {}
                    prio = depth * 10 + (0 if side == 1 else 1)
                    for entry in batch_entries:
                        W, H, tg, tf, max_p_g, max_p_f, max_miss, max_ms = entry
                        eff_ms = max_ms if (depth == 0 or is_small_g_leaf) else min(max_ms, 8000 if depth == 1 else 6000)
                        red = weighted_sq_lll(q, wq, rq, W=W)
                        params = {
                            "q_side": side, "q": q, "basis6": red, "H": H,
                            "tg": tg, "tf": tf, "max_p_g": max_p_g, "max_p_f": max_p_f,
                            "max_miss": max_miss, "max_cands": 12, "max_ms": eff_ms,
                        }
                        job = self._pool5b.submit_search(params, priority=prio, on_complete=comp_q.put)
                        jobs.append(job)
                        meta[job.job_id] = (W, max_p_g, max_p_f)

                    try:
                        for _ in range(len(jobs)):
                            while True:
                                if cancel_event is not None and cancel_event.is_set():
                                    raise RuntimeError("cancelled")
                                try:
                                    job = comp_q.get(timeout=0.5)
                                    break
                                except queue.Empty:
                                    continue
                            if cancel_event is not None and cancel_event.is_set():
                                raise RuntimeError("cancelled")
                            W, max_p_g, max_p_f = meta[job.job_id]
                            with self._lock:
                                self.stats["t_5b"] += job.dt
                                if budget is not None and job.worker_name not in ("cancelled", "closed"):
                                    budget[0] -= 1
                            if job.error is not None or job.result is None:
                                continue
                            cands = job.result
                            if self.verbose:
                                print(f"  [5b d={depth} @{job.worker_name}] ({side}, {q_bits}b q={q}) W={W} -> {len(cands)} cands "
                                      f"(best n_miss={cands[0][2] if cands else '-'}, {job.dt:.2f}s)", flush=True)
                            if not cands:
                                continue
                            val = self._try_cands_for_ideal(
                                canon_key, side, q, q_bits, depth, max_p_g, max_p_f, max_try_cands,
                                cands, visiting, failed, force_descend, budget, cancel_event,
                            )
                            if val is not None:
                                for j2 in jobs:
                                    j2.cancelled.set()
                                return val
                    finally:
                        for j2 in jobs:
                            j2.cancelled.set()

            with self._lock:
                failed[canon_key] = min(failed.get(canon_key, 99), depth)
            raise RuntimeError(f"failed to descend {canon_key} at depth={depth}")
        finally:
            visiting.discard(canon_key)

    def find_initial_split(self, target_gt, max_p_bits: int = 60, max_rounds: int = 400, seed: int = 20261218,
                           exclude_s=None):
        """Stage 5a via K_f degree-3 torus lift: find s and u(Z) with
        target_gt * T_G^s == phi(u(Z))/phi(u(-Z)) and N_f(u) 2^{max_p_bits}-smooth.
        Uses tiered max_p acceptance (<=60b first, relaxing to <=63b then <=66b if needed)."""
        cof_lim = int(os.environ.get("MNT6_COF_LIM", "335"))
        if self.cluster_stage5a:
            from cluster_stage5a import stage5a_cluster_split
            s, uv, pe, ideals, dt, _winner, _hstats = stage5a_cluster_split(
                target_gt, self.t_g, verify_kf_torus, factor_deg3_f_ideals,
                max_p_bits=min(max_p_bits, 62), cof_lim_bits=cof_lim, ecm_B1=6000, ecm_curves=8,
                max_rounds=max_rounds, seed=seed, verbose=self.verbose, exclude_s=exclude_s,
            )
        else:
            batch_sz = max(self.n_threads * 4, 112)
            s, uv, pe, ideals, dt = stage5a_kf_split(
                target_gt, self.t_g, self.dlib,
                max_p_bits=max_p_bits, cof_lim_bits=cof_lim, ecm_B1=6000, ecm_curves=8,
                batch_size=batch_sz, max_rounds=max_rounds,
                n_threads=self.n_threads, seed=seed, verbose=self.verbose, exclude_s=exclude_s,
            )
        self.stats["t_5a"] += dt
        return s, uv, pe, ideals

    def _suspended_splits_path(self) -> Optional[str]:
        env_p = os.environ.get("MNT6_SUSPENDED_SPLITS_PATH", "").strip()
        if env_p:
            return env_p
        if self.cache_path:
            return os.path.join(os.path.dirname(self.cache_path), "suspended_splits.json")
        return None

    def _save_suspended_splits(self, suspended: list[dict]):
        path = self._suspended_splits_path()
        if not path:
            return
        try:
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            payload = []
            for entry in suspended:
                payload.append({
                    "s": str(entry["s"]),
                    "uv": [int(x) for x in entry["uv"]],
                    "ideals": [[str(p), str(cw), str(cz), int(j), int(e)] for (p, cw, cz, j, e) in entry["ideals"]],
                    "missing_roots": [[int(side), str(p), str(cw), str(cz)] for (side, p, cw, cz) in entry["missing_roots"]],
                    "solved_count": int(entry["solved_count"]),
                    "total_roots": int(entry["total_roots"]),
                    "attempt": int(entry["attempt"]),
                    "reason": str(entry["reason"]),
                    "resumed_count": int(entry["resumed_count"]),
                    "abandoned": bool(entry["abandoned"]),
                })
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(payload, f, indent=1)
            os.replace(tmp, path)
        except Exception:
            pass

    def _log_kf_deg3_u(
        self,
        uv: list[int],
        ideals: list[tuple[int, int, int, int, int]],
        timeout_s: Optional[float] = None,
        stagnation_timeout_s: Optional[float] = None,
    ) -> int:
        """Stage 5b+5c: descend all missing f-side ideals of u(Z) and return 2 * log_f(u) mod R."""
        all_roots = sorted(
            {(1, p, cw, cz) for (p, cw, cz, _, _) in ideals},
            key=lambda k: k[1],
        )
        missing = [k for k in all_roots if self.get_vlog(k) is None]
        if missing:
            max_root_b = max((k[1].bit_length() for k in missing), default=0)
            # Sub-64-bit roots get a longer default cap; 64-bit and larger stay at 180s.
            # The 1500s default is intentional multi-GPU cluster tuning: Stage 5b work
            # is parallelized across GPUs, so one element gets a larger wall-clock
            # budget than a typical single-node 180s run. Single-node operators may
            # lower MNT6_5B_ATTEMPT_TIMEOUT_S.
            default_to = "180" if max_root_b >= 64 else "1500"
            # timeout_s is None: use the configured default cap.  An explicit timeout
            # of 0 (expired log_gt window) must fire immediately; it must never mean
            # "unlimited".  A non-positive configured default still disables the cap.
            if timeout_s is None:
                attempt_timeout_s = float(os.environ.get("MNT6_5B_ATTEMPT_TIMEOUT_S", default_to))
                timeout_enabled = attempt_timeout_s > 0
            else:
                attempt_timeout_s = float(timeout_s)
                timeout_enabled = True
            cancel_ev = threading.Event()
            done_ev = threading.Event()
            timed_out = [False]
            stagnated = [False]
            timer = None
            watchdog = None
            if timeout_enabled:
                def _on_attempt_timeout():
                    timed_out[0] = True
                    cancel_ev.set()
                if attempt_timeout_s <= 0:
                    _on_attempt_timeout()
                else:
                    timer = threading.Timer(attempt_timeout_s, _on_attempt_timeout)
                    timer.daemon = True
                    timer.start()
            if stagnation_timeout_s is not None and stagnation_timeout_s > 0:
                poll_s = max(0.05, min(1.0, stagnation_timeout_s / 4.0))

                def _stagnation_watch():
                    last_progress = time.monotonic()
                    prev_rem = sum(1 for k in missing if self.get_vlog(k) is None)
                    while not done_ev.wait(poll_s):
                        cur_rem = sum(1 for k in missing if self.get_vlog(k) is None)
                        if cur_rem < prev_rem:
                            prev_rem = cur_rem
                            last_progress = time.monotonic()
                        elif cur_rem > 0 and (time.monotonic() - last_progress) >= stagnation_timeout_s:
                            stagnated[0] = True
                            cancel_ev.set()
                            return

                watchdog = threading.Thread(target=_stagnation_watch, name="5b-stagnation", daemon=True)
                watchdog.start()

            first_err = None
            try:
                if self._pool5b is not None and self._pool5b.num_workers >= 2 and len(missing) >= 2:
                    # LPT order (largest prime first) minimizes tail latency across heterogeneous GPUs
                    missing_lpt = list(reversed(missing))
                    n_conc = min(len(missing_lpt), self._pool5b.num_workers)
                    shared_failed: dict = {}
                    if self.verbose:
                        bits_str = ",".join(f"{k[1].bit_length()}b" for k in missing_lpt)
                        stag_str = f", stag={stagnation_timeout_s:.0f}s" if stagnation_timeout_s else ""
                        print(f"  [5b-cluster] descending {len(missing_lpt)} root ideals ({bits_str}) across {n_conc} concurrent workers ({self._pool5b.num_workers} GPUs, cap={attempt_timeout_s:.0f}s{stag_str})", flush=True)
                    with ThreadPoolExecutor(max_workers=n_conc) as ex:
                        try:
                            futs = {
                                ex.submit(self.descend_ideal, key, 0, None, shared_failed, False, None, cancel_ev): key
                                for key in missing_lpt
                            }
                            for fut in as_completed(futs):
                                try:
                                    fut.result()
                                except Exception as exc:
                                    if first_err is None:
                                        first_err = exc
                                        cancel_ev.set()
                        except BaseException:
                            cancel_ev.set()
                            raise
                else:
                    if self.verbose and self._pool5b is not None:
                        bits_str = ",".join(f"{k[1].bit_length()}b" for k in missing)
                        stag_str = f", stag={stagnation_timeout_s:.0f}s" if stagnation_timeout_s else ""
                        print(f"  [5b-cluster] descending {len(missing)} root ideal(s) ({bits_str}) sequentially ({self._pool5b.num_workers} GPUs, cap={attempt_timeout_s:.0f}s{stag_str})", flush=True)
                    for key in missing:
                        if cancel_ev.is_set():
                            break
                        try:
                            self.descend_ideal(key, depth=0, cancel_event=cancel_ev)
                        except Exception as exc:
                            if first_err is None:
                                first_err = exc
                            cancel_ev.set()
                            break
            finally:
                done_ev.set()
                if timer is not None:
                    timer.cancel()
                if watchdog is not None:
                    watchdog.join(timeout=1.0)
            if self._pool5b is not None and self.verbose:
                print(f"  [5b-cluster] summary: {self._pool5b.summary()}", flush=True)
            still_missing = [k for k in all_roots if self.get_vlog(k) is None]
            solved_count = len(all_roots) - len(still_missing)
            if still_missing:
                if stagnated[0]:
                    raise Stage5bSuspended(
                        f"Stage 5b stagnation timeout ({stagnation_timeout_s:.0f}s with no new root solved)",
                        still_missing,
                        solved_count,
                        len(all_roots),
                        stagnated=True,
                    )
                if timed_out[0]:
                    raise Stage5bSuspended(
                        f"Stage 5b attempt timeout ({attempt_timeout_s:.0f}s) exceeded",
                        still_missing,
                        solved_count,
                        len(all_roots),
                        stagnated=False,
                    )
                if first_err is not None:
                    raise first_err
        t5c = time.perf_counter()
        u0, u1, u2, u3 = [tuple(uv[3 * i:3 * (i + 1)]) for i in range(4)]
        lf = (-m6.sm_f_deg3_contrib(u0, u1, u2, u3, self.tbl.sm_vlogs)) % R
        for p, cw, cz, j, e in ideals:
            v = self.get_vlog((1, p, cw, cz))
            assert v is not None, f"missing vlog for {(1, p, cw, cz)}"
            lf = (lf + e * W6_POW[j] * v) % R
        log_z = (2 * lf) % R
        self.stats["t_5c"] += time.perf_counter() - t5c
        return log_z

    def log_gt(self, target_gt, max_p_bits: int = 70, seed: int = 20261218, max_split_attempts: int = 6) -> int:
        """Compute virtual log of target_gt in G_T (up to global constant c, modulo R)."""
        raw_max_splits = os.environ.get("MNT6_MAX_SPLITS", "").strip()
        if raw_max_splits:
            max_split_attempts = int(raw_max_splits)
        elif max_split_attempts == 6:
            max_split_attempts = 12  # default raised from 6 when the caller did not override
        max_fresh_5b = int(os.environ.get("MNT6_MAX_FRESH_5B_ATTEMPTS", "3").strip() or "3")
        raw_window_s = os.environ.get("MNT6_WINDOW_S", os.environ.get("FAILSAFE_S", "")).strip()
        window_s = float(raw_window_s) if raw_window_s else 5400.0
        fresh_min_rem_s = float(os.environ.get("MNT6_FRESH_5A_MIN_REM_S", "400").strip() or "400")
        stagnation_s = float(os.environ.get("MNT6_5B_STAGNATION_TIMEOUT_S", "300").strip() or "300")
        # 1500s is the intentional multi-GPU cluster default for a Stage 5b element.
        # Descent work is parallelized across GPUs, so the wall-clock budget is larger
        # than a typical single-node 180s cap. Single-node operators may lower
        # MNT6_5B_ATTEMPT_TIMEOUT_S. Do not treat 1500 as an accidental override.
        base_5b_to = float(os.environ.get("MNT6_5B_ATTEMPT_TIMEOUT_S", "1500").strip() or "1500")
        t0 = time.monotonic()

        def _rem_s() -> float:
            if window_s <= 0:
                return float("inf")
            return max(0.0, window_s - (time.monotonic() - t0))

        def _finish_log(s_val: int, log_z: int) -> int:
            if s_val == 0:
                return log_z
            assert self.log_t_g is not None
            return (log_z - s_val * self.log_t_g) % R

        global _STAGE5A_CALL_COUNTER
        last_err = None
        seen_s: set[int] = set()  # s values already tried in Stage 5b (failed or suspended)
        suspended: list[dict] = []
        _STAGE5A_CALL_COUNTER = (_STAGE5A_CALL_COUNTER + 1) & 0xFFFF
        call_nonce = _STAGE5A_CALL_COUNTER

        def _rank_entry(entry: dict) -> tuple[int, int, int]:
            missing = [k for k in entry["all_roots"] if self.get_vlog(k) is None]
            entry["missing_roots"] = missing
            entry["solved_count"] = len(entry["all_roots"]) - len(missing)
            max_miss_b = max((k[1].bit_length() for k in missing), default=0)
            return (len(missing), max_miss_b, -entry["solved_count"])

        def _active_suspended() -> list[dict]:
            return [e for e in suspended if not e["abandoned"]]

        def _run_resume_phase() -> Optional[int]:
            nonlocal last_err
            while True:
                active = _active_suspended()
                if not active:
                    return None
                active.sort(key=_rank_entry)
                entry = active[0]
                rank = _rank_entry(entry)
                rem = _rem_s()
                if window_s > 0 and rem <= 0:
                    return None
                resume_to = min(base_5b_to, rem) if window_s > 0 else base_5b_to
                prev_missing = rank[0]
                if self.verbose:
                    bits_str = ",".join(f"{k[1].bit_length()}b" for k in entry["missing_roots"]) or "none"
                    print(
                        f"  [5b-resume] resuming split s={entry['s']} "
                        f"(missing={prev_missing} [{bits_str}], solved={entry['solved_count']}/{entry['total_roots']}, "
                        f"cap={resume_to:.0f}s, stag={stagnation_s:.0f}s)",
                        flush=True,
                    )
                try:
                    log_z = self._log_kf_deg3_u(
                        entry["uv"],
                        entry["ideals"],
                        timeout_s=resume_to,
                        stagnation_timeout_s=stagnation_s,
                    )
                    return _finish_log(entry["s"], log_z)
                except Stage5bSuspended as exc:
                    last_err = exc
                    entry["missing_roots"] = exc.missing_roots
                    entry["solved_count"] = exc.solved_count
                    entry["reason"] = exc.reason
                    entry["resumed_count"] += 1
                    made_progress = len(exc.missing_roots) < prev_missing
                    if exc.stagnated or not made_progress:
                        entry["abandoned"] = True
                        if self.verbose:
                            print(
                                f"  [5b-resume] abandoning split s={entry['s']} ({exc.reason}; "
                                f"still missing {len(exc.missing_roots)})",
                                flush=True,
                            )
                    else:
                        if self.verbose:
                            print(
                                f"  [5b-resume] split s={entry['s']} made progress "
                                f"({prev_missing} -> {len(exc.missing_roots)} missing); re-ranking",
                                flush=True,
                            )
                    self._save_suspended_splits(suspended)
                except Exception as exc:
                    last_err = exc
                    entry["abandoned"] = True
                    entry["reason"] = str(exc)
                    if self.verbose:
                        print(f"  [5b-resume] split s={entry['s']} failed ({exc}); abandoning", flush=True)
                    self._save_suspended_splits(suspended)

        attempt = 0
        fresh_5b_attempts = 0
        while attempt < max_split_attempts:
            # An expired window must stop fresh Stage 5a/5b work.  rem==0 used to
            # become fresh_to=0.0, which _log_kf_deg3_u treated as "no timeout".
            if window_s > 0 and _rem_s() <= 0:
                break
            # Fresh Stage 5a+5b attempts run up to max_fresh_5b, unless time is short and suspended splits remain.
            if fresh_5b_attempts >= max_fresh_5b:
                res = _run_resume_phase()
                if res is not None:
                    return res
                # Start another fresh Stage 5a search only when no suspended split remains and enough time is left.
                if _active_suspended() or _rem_s() < fresh_min_rem_s:
                    break
            elif _active_suspended() and _rem_s() < fresh_min_rem_s:
                res = _run_resume_phase()
                if res is not None:
                    return res
                if _rem_s() < fresh_min_rem_s:
                    break

            cur_seed = stage5a_attempt_seed(seed, attempt, call_nonce)
            attempt += 1
            if self.verbose:
                print(f"  [5a] split attempt {attempt}/{max_split_attempts} seed=0x{cur_seed:08x}"
                      f" exclude_s={len(seen_s)}", flush=True)
            try:
                s, uv, pe, ideals = self.find_initial_split(target_gt, max_p_bits=max_p_bits, seed=cur_seed,
                                                            exclude_s=seen_s)
            except RuntimeError as exc:
                last_err = exc
                if self.verbose:
                    print(f"  [5a] split attempt {attempt}/{max_split_attempts} found no split ({exc}); retrying Stage 5a with fresh seed", flush=True)
                continue
            if int(s) in seen_s:
                # Defensive: a Stage 5a implementation that ignored exclude_s.
                last_err = RuntimeError(f"Stage 5a returned already-seen s={s}")
                if self.verbose:
                    print(f"  [5a] split attempt {attempt}/{max_split_attempts} returned already-seen s={s}; retrying", flush=True)
                continue

            fresh_5b_attempts += 1
            rem = _rem_s()
            fresh_to = min(base_5b_to, rem) if (window_s > 0 and rem < base_5b_to) else None
            try:
                log_z = self._log_kf_deg3_u(uv, ideals, timeout_s=fresh_to)
            except Stage5bSuspended as exc:
                last_err = exc
                seen_s.add(int(s))
                all_roots = sorted({(1, p, cw, cz) for (p, cw, cz, _, _) in ideals}, key=lambda k: k[1])
                entry = {
                    "s": int(s),
                    "uv": list(uv),
                    "ideals": list(ideals),
                    "all_roots": all_roots,
                    "missing_roots": list(exc.missing_roots),
                    "solved_count": exc.solved_count,
                    "total_roots": exc.total_roots,
                    "attempt": attempt,
                    "reason": exc.reason,
                    "resumed_count": 0,
                    "abandoned": False,
                }
                suspended.append(entry)
                self._save_suspended_splits(suspended)
                if self.verbose:
                    bits_str = ",".join(f"{k[1].bit_length()}b" for k in exc.missing_roots)
                    print(
                        f"  [5b] split attempt {attempt}/{max_split_attempts} suspended ({exc.reason}); "
                        f"saved s={s} (solved={exc.solved_count}/{exc.total_roots}, missing=[{bits_str}])",
                        flush=True,
                    )
                continue
            except Exception as exc:
                last_err = exc
                seen_s.add(int(s))
                if self.verbose:
                    print(f"  [5b] split attempt {attempt}/{max_split_attempts} failed ({exc}); retrying Stage 5a with fresh seed", flush=True)
                continue
            return _finish_log(int(s), log_z)

        # Resume any suspended splits if the Stage 5a ceiling was hit with work still available.
        res = _run_resume_phase()
        if res is not None:
            return res
        raise RuntimeError(f"log_gt failed after {attempt} splits ({len(suspended)} suspended): {last_err}")

    def ensure_log_tg(self, max_p_bits: int = 70) -> int:
        if self.log_t_g is not None:
            return self.log_t_g
        data_dir = os.path.dirname(self.cache_path) if self.cache_path else os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
        log_tg_path = os.path.join(data_dir, "log_tg.json")
        if os.path.exists(log_tg_path):
            with open(log_tg_path) as tf:
                d = json.load(tf)
            self.log_t_g = int(d["log_t_g"], 0) if isinstance(d["log_t_g"], str) else int(d["log_t_g"])
            if self.verbose:
                print(f"[T_G] Loaded cached log(T_G) = {hex(self.log_t_g)}", flush=True)
            return self.log_t_g

        split_path = os.path.join(data_dir, "tg_split.json")
        if os.path.exists(split_path):
            with open(split_path) as sf:
                d = json.load(sf)
            s = int(d["s"], 0) if isinstance(d["s"], str) else int(d["s"])
            uv = [int(x) for x in d["uv"]]
            ideals = [(int(p), int(cw), int(cz), int(j), int(e)) for p, cw, cz, j, e in d["ideals"]]
            if self.verbose:
                print(f"[5a T_G] Loaded saved split s={s} ({len(ideals)} ideals)", flush=True)
        else:
            s, uv, pe, ideals = self.find_initial_split(self.t_g, max_p_bits=max_p_bits, max_rounds=120, seed=1337)
            _atomic_write_json(
                split_path,
                {"s": hex(s), "uv": uv, "ideals": [[str(p), str(cw), str(cz), j, e] for p, cw, cz, j, e in ideals]},
            )

        log_z = self._log_kf_deg3_u(uv, ideals)
        self.log_t_g = (log_z * pow((1 + s) % R, -1, R)) % R
        _atomic_write_json(log_tg_path, {"log_t_g": hex(self.log_t_g), "s": hex(s)})
        if self.verbose:
            print(f"[T_G] Recovered and saved log(T_G) = {hex(self.log_t_g)}", flush=True)
        return self.log_t_g

    def solve_point(self, qx: int, qy: int, max_p_bits: int = 70) -> int:
        if (qy * qy - (qx * qx * qx + m6.A * qx + m6.B)) % P != 0:
            raise ValueError("Point Q is not on MNT6-124 curve")
        self.ensure_log_tg(max_p_bits=max_p_bits)
        t_q = m6.tate_pairing((qx, qy), self.p_twist)
        log_tq = self.log_gt(t_q, max_p_bits=max_p_bits, seed=(qx ^ qy) & 0xFFFFFFFF)
        k = (log_tq * pow(self.log_t_g, -1, R)) % R
        if m6.ec_mul(k, (m6.GX, m6.GY)) == (qx, qy):
            return k
        if m6.ec_mul(R - k, (m6.GX, m6.GY)) == (qx, qy):
            return R - k
        raise RuntimeError(f"Recovered k={hex(k)} failed [k]G == Q verification!")


def kf_torus_lattice_12d(z) -> list[list[int]]:
    """Build 12x12 lattice basis for u = u0 + u1*Z + u2*Z^2 + u3*Z^3 in K_f
    satisfying phi(u(Z)) / phi(u(-Z)) == z in F_{p^6}^* (torus T_2(F_{p^3}))."""
    z0, z1 = z
    denom = ((z0[0] + 1) % m6.P, z0[1], z0[2])
    t = m6.fp3_mul(z1, m6.fp3_inv(denom))
    m_mod = M_PARAM % m6.P
    B = []
    # Rows 0..2: u0 = w^j, u1 = t * w^j mod P
    for j in range(3):
        ej = [1 if i == j else 0 for i in range(3)]
        tw = m6.fp3_mul(t, tuple(ej))
        B.append(ej + list(tw) + [0, 0, 0, 0, 0, 0])
    # Rows 3..5: u1 = P * w^j
    for j in range(3):
        row = [0] * 12
        row[3 + j] = m6.P
        B.append(row)
    # Rows 6..8: u2 = w^j, u1 = (M * t * w^j) mod P
    for j in range(3):
        ej = [1 if i == j else 0 for i in range(3)]
        mtw = tuple((m_mod * c) % m6.P for c in m6.fp3_mul(t, tuple(ej)))
        B.append([0, 0, 0] + list(mtw) + ej + [0, 0, 0])
    # Rows 9..11: u3 = w^j, u1 = (-M) * w^j mod P
    neg_m = (-m_mod) % m6.P
    for j in range(3):
        row = [0] * 12
        row[3 + j] = neg_m
        row[9 + j] = 1
        B.append(row)
    return B


def verify_kf_torus(uv: list[int], z) -> bool:
    """Verify phi(u(Z)) / phi(u(-Z)) == z in F_{p^6}^*."""
    m_mod = M_PARAM % m6.P
    u0 = tuple(x % m6.P for x in uv[0:3])
    u1 = tuple(x % m6.P for x in uv[3:6])
    u2 = tuple(x % m6.P for x in uv[6:9])
    u3 = tuple(x % m6.P for x in uv[9:12])
    a = tuple((u0[i] + m_mod * u2[i]) % m6.P for i in range(3))
    b = tuple((u1[i] + m_mod * u3[i]) % m6.P for i in range(3))
    num = (a, b)
    den = (a, tuple((-x) % m6.P for x in b))
    return m6.fp6_mul(num, m6.fp6_inv(den)) == z


def factor_deg3_f_ideals(uv: list[int], pe: list[tuple[int, int]]):
    """Exact Hensel-lifted ideal factorization of degree-3 K_f element u = u0 + u1*Z + u2*Z^2 + u3*Z^3.

    Handles:
      - Primes p % 7 not in (1, 6) (inert/ramified in K_3) -> vlog == 0 mod R.
      - Primes where f(Z) = Z^4 - 8Z^2 + 17 has < 4 roots mod p -> all factors fixed by Z -> -Z -> vlog == 0 mod R.
      - Higher valuations e >= 2 via Hensel lifting of (wl, rl) mod p^(e+1) + peeling K_3 content P_i^{v_i}.
    """
    u = [tuple(uv[3 * i:3 * (i + 1)]) for i in range(4)]
    ideals = []
    for p, exp in pe:
        if p % 7 not in (1, 6):
            continue
        ws = find_h_roots(p)
        if len(ws) != 3:
            return None
        rs = find_z_roots(1, p)
        if len(rs) == 0:
            # When p % 4 == 3 and (17/p) == 1, f(Z) splits into two conjugate quadratics
            # (Z^2 + sZ + t)(Z^2 - sZ + t) swapped by Z -> -Z, whose vlogs are NOT 0 mod R.
            if (p & 3) == 3 and pow(17 % p, (p - 1) >> 1, p) == 1:
                return None
            # Otherwise all factors of f(Z) = Z^4 - 8Z^2 + 17 mod p are even (deg 2 or deg 4), fixed by Z -> -Z => vlog == 0 mod R.
            continue
        if len(rs) not in (2, 4):
            return None

        if exp == 1:
            hits = []
            for wl in ws:
                w2 = (wl * wl) % p
                ev = [(u[k][0] + u[k][1] * wl + u[k][2] * w2) % p for k in range(4)]
                for rl in rs:
                    r2 = (rl * rl) % p
                    if (ev[0] + ev[1] * rl + ev[2] * r2 + ev[3] * r2 * rl) % p == 0:
                        hits.append((wl, rl))
            if len(hits) != 1:
                return None
            wl, rl = hits[0]
            (_, _, cw, cz), j = m6.canon_orbit_c6(1, p, wl, rl)
            ideals.append((p, cw, cz, j, 1))
            continue

        # General Hensel-lifted path for exp >= 2
        pe_mod = p ** (exp + 1)
        tot_v = 0
        for wl in ws:
            wL = _hensel_lift_h(wl, p, pe_mod)
            wL2 = (wL * wL) % pe_mod
            evL = [(u[k][0] + u[k][1] * wL + u[k][2] * wL2) % pe_mod for k in range(4)]
            # Peel K_3 content P_i^{vi} dividing all 4 coefficients evL[0..3]
            vi = 0
            while vi < exp and all(c % p == 0 for c in evL):
                evL = [c // p for c in evL]
                vi += 1
            if vi > 0:
                tot_v += 4 * vi  # P_i*O_{K_f} has norm p^4 and is fixed by Z->-Z => vlog == 0 mod R!
            rem_exp = exp - tot_v
            if rem_exp <= 0:
                continue
            r_mod = p ** (rem_exp + 1)
            for rl in rs:
                if (evL[0] + evL[1] * rl + evL[2] * rl * rl + evL[3] * rl * rl * rl) % p != 0:
                    continue
                rL = _hensel_lift_z(1, rl, p, r_mod)
                rL2 = (rL * rL) % r_mod
                rL3 = (rL2 * rL) % r_mod
                val = (evL[0] + evL[1] * rL + evL[2] * rL2 + evL[3] * rL3) % r_mod
                v = 0
                while v < rem_exp and val % p == 0:
                    val //= p
                    v += 1
                if v > 0:
                    (_, _, cw, cz), j = m6.canon_orbit_c6(1, p, wl, rl)
                    ideals.append((p, cw, cz, j, v))
                    tot_v += v
        if tot_v != exp:
            return None
    return ideals


def stage5a_split_score(ideals) -> tuple[int, int, int, int]:
    """Stage 5a split quality, lower is better (Stage 5b cost grows steeply with the largest missing prime):
    (max prime bits, #primes > 35b, sum of bits of primes > 31b, #primes > 31b).
    Only the ideals whose vlog is still unknown matter for Stage 5b, but at split time that is not
    known here, so score all split primes (known ones are typically <= 31-45b and cached/in-table)."""
    bits = [p.bit_length() for p, _, _, _, _ in ideals]
    big = [b for b in bits if b > 31]
    return (max(bits, default=0), sum(1 for b in bits if b > 35), sum(big), len(big))


def stage5a_kf_split(
    target_gt,
    t_g,
    dlib: DescentLib,
    max_p_bits: int = 60,
    cof_lim_bits: int = 335,
    ecm_B1: int = 6000,
    ecm_curves: int = 8,
    batch_size: int = 112,
    max_rounds: int = 400,
    n_threads: int = DEFAULT_THREADS,
    seed: int = 20261218,
    verbose: bool = True,
    exclude_s=None,
):
    """Stage 5a via K_f degree-3 torus lift (tiered Montgomery ECM + incremental 12D LLL + tiered max_p).
    Returns (s, uv, pe, ideals, elapsed_s) with target_gt * t_g^s == phi(u(Z))/phi(u(-Z))."""
    rng = random.Random(seed)
    t0 = time.perf_counter()
    # Easy win (2026-12-23): hunt strictly <=60b for (almost) the whole round budget before
    # accepting a deferred 61-63b split.  The old default (20000 bases, ~110 s) promoted the
    # deferred 62b split of attempt 1 while Stage 5b on it then burned >489 s.
    # Tiers are expressed as fractions of the round budget so a smaller max_rounds still relaxes
    # near its end.  With batch_size=112, max_rounds=400: 41440 / 43680 bases.
    budget_bases = max_rounds * batch_size
    tier1_bases = int(os.environ.get("MNT6_TIER1_BASES", str(int(budget_bases * 0.925))))
    tier2_bases = int(os.environ.get("MNT6_TIER2_BASES", str(int(budget_bases * 0.975))))
    # Once a <=60b split is found, keep hunting this many more bases for a better-scoring <=60b
    # split (0 disables).  ~180 b/s => 2240 bases ~ 12 s.
    extra_60_bases = int(os.environ.get("MNT6_5A_EXTRA60_BASES", "2240"))
    tier1_cap = min(max_p_bits, 60)
    tier2_cap = min(max_p_bits, 63)
    tier3_cap = min(max_p_bits, 66)
    deferred = None  # best (score, s, uv, pe, ideals) with score = stage5a_split_score(...) if found > tier1_cap
    best60 = None    # best (score, s, uv, pe, ideals) with max_p <= tier1_cap
    best60_bases = 0
    bases_done = 0
    for rnd in range(1, max_rounds + 1):
        cur_cap = tier1_cap if bases_done < tier1_bases else (tier2_cap if bases_done < tier2_bases else tier3_cap)
        # If we crossed into a relaxed tier and already have a deferred split meeting cur_cap, use it immediately!
        # A <=60b split in hand always beats any deferred >60b split.
        if best60 is not None and (bases_done - best60_bases >= extra_60_bases or bases_done >= tier1_bases):
            dt = time.perf_counter() - t0
            score, s, uv, pe, ideals = best60
            if verbose:
                print(f"  [5a] USING best <={tier1_cap}b split at {bases_done} bases ({dt:.2f}s): max_p={score[0]}b,"
                      f" n_gt35={score[1]}, sum_big={score[2]}, n_big={score[3]}, s={s}", flush=True)
            return s, uv, pe, ideals, dt
        if best60 is None and deferred is not None and deferred[0][0] <= cur_cap:
            dt = time.perf_counter() - t0
            score, s, uv, pe, ideals = deferred
            if verbose:
                print(f"  [5a] PROMOTED deferred split at {bases_done} bases ({dt:.2f}s)! max_p={score[0]}b,"
                      f" n_gt35={score[1]}, sum_big={score[2]}, n_big={score[3]}, s={s}", flush=True)
            return s, uv, pe, ideals, dt
        # Search up to tier2_cap so we can capture a 61-63b backup while hunting <=60b.
        # (Safe now: the C++ batch scans all bases and returns its best split, so a 61-63b
        # split can no longer hide a <=60b split in the same batch.)
        search_cap = max(cur_cap, tier2_cap)
        if best60 is not None and bases_done - best60_bases >= extra_60_bases:
            dt = time.perf_counter() - t0
            score, s, uv, pe, ideals = best60
            if verbose:
                print(f"  [5a] HIT (best <={tier1_cap}b after +{bases_done - best60_bases} extra bases) at {bases_done} bases"
                      f" in {dt:.2f}s! max_p={score[0]}b, n_gt35={score[1]}, sum_big={score[2]}, n_big={score[3]}, s={s}", flush=True)
            return s, uv, pe, ideals, dt
        s_list = []
        z_list = []
        parts = []
        for _ in range(batch_size):
            s = rng.randrange(1, R)
            z = m6.fp6_mul(target_gt, m6.fp6_pow(t_g, s))
            B = kf_torus_lattice_12d(z)
            s_list.append(s)
            z_list.append(z)
            parts.append(" ".join(str(x) for row in B for x in row))
        bases_str = " ".join(parts).encode()
        res = dlib.stage5a_kf_shortball_batch(
            bases_str, batch_size, cof_lim_bits, search_cap, ecm_B1, ecm_curves, n_threads
        )
        bases_done += batch_size
        dt = time.perf_counter() - t0
        if res is not None:
            idx, uv, pe = res
            s = s_list[idx]
            z = z_list[idx]
            if exclude_s and int(s) in exclude_s:
                if verbose:
                    print(f"  [5a] round {rnd}: skipping already-failed s={s}", flush=True)
                continue
            if not verify_kf_torus(uv, z):
                continue
            ideals = factor_deg3_f_ideals(uv, pe)
            if ideals is None:
                continue
            score = stage5a_split_score(ideals)
            max_b, n_big = score[0], score[3]
            if max_b <= tier1_cap:
                if best60 is None:
                    best60_bases = bases_done
                    if verbose:
                        print(f"  [5a] HIT round {rnd} ({bases_done} bases, {bases_done/dt:.1f} b/s) in {dt:.2f}s! max_p={max_b}b,"
                              f" n_gt35={score[1]}, sum_big={score[2]}, n_big={n_big}, s={s}"
                              + (f"; hunting {extra_60_bases} more bases for a better <={tier1_cap}b split" if extra_60_bases > 0 else ""), flush=True)
                if best60 is None or score < best60[0]:
                    best60 = (score, s, uv, pe, ideals)
                if extra_60_bases <= 0 or score[0] <= tier1_cap - 4:
                    # clearly easy (<=56b) or extra hunting disabled: take it now
                    score, s, uv, pe, ideals = best60
                    dt = time.perf_counter() - t0
                    return s, uv, pe, ideals, dt
                continue
            if max_b <= cur_cap:
                if verbose:
                    print(f"  [5a] HIT round {rnd} ({bases_done} bases, {bases_done/dt:.1f} b/s) in {dt:.2f}s! max_p={max_b}b, n_big={n_big}, s={s}", flush=True)
                return s, uv, pe, ideals, dt
            if deferred is None or score < deferred[0]:
                deferred = (score, s, uv, pe, ideals)
                if verbose:
                    print(f"  [5a] deferred {max_b}b split at {bases_done} bases ({dt:.1f}s), still hunting <={cur_cap}b...", flush=True)
        elif verbose and (rnd % 25 == 0):
            print(f"  [5a] round {rnd}/{max_rounds} ({bases_done} bases in {dt:.1f}s, {bases_done/dt:.1f} b/s, cap<={cur_cap}b)...", flush=True)
    if best60 is not None:
        dt = time.perf_counter() - t0
        score, s, uv, pe, ideals = best60
        if verbose:
            print(f"  [5a] USING best <={tier1_cap}b split at end of budget ({dt:.2f}s): max_p={score[0]}b, n_big={score[3]}, s={s}", flush=True)
        return s, uv, pe, ideals, dt
    if deferred is not None:
        dt = time.perf_counter() - t0
        score, s, uv, pe, ideals = deferred
        if verbose:
            print(f"  [5a] USING deferred split at end of budget ({dt:.2f}s): max_p={score[0]}b,"
                  f" n_gt35={score[1]}, sum_big={score[2]}, n_big={score[3]}, s={s}", flush=True)
        return s, uv, pe, ideals, dt
    raise RuntimeError(f"Stage 5a failed to find <= {tier3_cap}b split in {max_rounds} rounds")
