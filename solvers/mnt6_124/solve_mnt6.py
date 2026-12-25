#!/usr/bin/env python3
"""Clean-room MIT end-to-end online descent solver for MNT6-124 (SexTNFS, K_{3,7} + Phi_8).

Uses the precomputed 24,623,467-ideal C6-folded SexTNFS virtual-log table published under
Apache-2.0 by Raullen Chai & Xinxin Fan (MachineFi Labs), downloaded on demand via fetch_table.py:
  https://github.com/raullenchai/open-research/tree/main/mnt6-124

Pipeline:
  1. Tate pairing e_R(P, T) in G_T <= F_{p^6}^* (Miller's loop with twist point T)
  2. Stage-5A: multi-core 12D Minkowski-embedded LLL torus-compressed f-side smoothing
     finding C(Z) in O_{K_f} with C(Z)/C(-Z) == z * g_T^k (mod p, Z^2 - M) and N_f(C) smooth
  3. Stage-5B: multi-core C++20 6D special-q line-sieve + ECM cofactorization (libdescent_mnt6)
     recursively descending split degree-1 ideals into the 24.62M C6-folded virtual-log table
  4. Recombines virtual logs + exact C6-projected Schirokauer maps (sm0, sm1, sm2) mod R,
     recovers d = vlog(e_R(Q, T)) / vlog(e_R(G, T)) mod R, and verifies d * G == Q on E(F_p).

Usage:
  python3 solvers/mnt6_124/solve_mnt6.py selftest
  python3 solvers/mnt6_124/solve_mnt6.py verify-rels [--table-dir PATH] [--limit N]
  python3 solvers/mnt6_124/solve_mnt6.py solve <Qx_hex> <Qy_hex> [--table-dir PATH] [--threads N]
"""
import argparse
import ctypes
from fractions import Fraction
import json
import math
import os
import secrets
import struct
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import mnt6_algebra as m6

P = m6.P
R = m6.R
M = m6.M_PARAM
U = m6.U_PARAM
W6_POW = m6.W6_POW
DEFAULT_TABLE_DIR = ROOT / "data" / "tables" / "mnt6_124"


# ---------------- C++ Descent Engine Wrapper ----------------
_LIB = None


def get_descent_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    lib_path = HERE / f"libdescent_mnt6{ext}"
    if not lib_path.exists():
        raise RuntimeError(
            f"Missing {lib_path}; build it with: make -C solvers/mnt6_124"
        )
    lib = ctypes.CDLL(str(lib_path))
    lib.mnt6_table_load.argtypes = [ctypes.c_char_p]
    lib.mnt6_table_load.restype = ctypes.c_int
    lib.mnt6_table_lookup.argtypes = [
        ctypes.c_uint8, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int),
    ]
    lib.mnt6_table_lookup.restype = ctypes.c_int
    lib.mnt6_table_get_sm.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.mnt6_table_get_sm.restype = None
    lib.mnt6_factor_str.argtypes = [
        ctypes.c_char_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
    ]
    lib.mnt6_factor_str.restype = ctypes.c_int
    if hasattr(lib, "mnt6_ecm_split_str"):
        lib.mnt6_ecm_split_str.argtypes = [
            ctypes.c_char_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_int,
        ]
        lib.mnt6_ecm_split_str.restype = ctypes.c_int
    lib.mnt6_stage5a_search.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int),
    ]
    lib.mnt6_stage5a_search.restype = ctypes.c_int
    lib.mnt6_stage5b_search_u128.argtypes = [
        ctypes.c_uint8,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_double,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int),
    ]
    lib.mnt6_stage5b_search_u128.restype = ctypes.c_int
    if hasattr(lib, "mnt6_cuda_5a_available_host"):
        lib.mnt6_cuda_5a_available_host.argtypes = []
        lib.mnt6_cuda_5a_available_host.restype = ctypes.c_int
    if hasattr(lib, "mnt6_cuda_sieve6d_sq_available_host"):
        lib.mnt6_cuda_sieve6d_sq_available_host.argtypes = []
        lib.mnt6_cuda_sieve6d_sq_available_host.restype = ctypes.c_int
    if hasattr(lib, "mnt6_cuda_cofac_available_host"):
        lib.mnt6_cuda_cofac_available_host.argtypes = []
        lib.mnt6_cuda_cofac_available_host.restype = ctypes.c_int
    if hasattr(lib, "mnt6_cuda_warmup"):
        lib.mnt6_cuda_warmup.argtypes = []
        lib.mnt6_cuda_warmup.restype = None
    if hasattr(lib, "mnt6_table_add_known_prime"):
        lib.mnt6_table_add_known_prime.argtypes = [ctypes.c_uint8, ctypes.c_uint32]
        lib.mnt6_table_add_known_prime.restype = None
    _LIB = lib
    return lib


class Mnt6Table:
    """Fast C++-backed handle for Raullen's 24.62M-ideal C6-folded virtual-log table."""

    def __init__(self, table_dir: Path):
        self.table_dir = Path(table_dir)
        self.lib = get_descent_lib()
        t0 = time.time()
        n = self.lib.mnt6_table_load(str(self.table_dir).encode())
        if n <= 0:
            raise RuntimeError(
                f"Failed to load MNT6-124 table from {self.table_dir} (rc={n}). "
                f"Run: python3 solvers/mnt6_124/fetch_table.py"
            )
        self.n_known = n
        self.sm_vlogs = []
        for i in range(3):
            lo, hi = ctypes.c_uint64(), ctypes.c_uint64()
            self.lib.mnt6_table_get_sm(i, ctypes.byref(lo), ctypes.byref(hi))
            self.sm_vlogs.append(((hi.value << 64) | lo.value) % R)
        self.load_secs = time.time() - t0

    def lookup(self, side: int, ell: int, wl: int, rl: int):
        """Return vlog(ideal) mod R if present in the 24.62M table, else None."""
        if ell > 3037000000:
            return None
        lo, hi = ctypes.c_uint64(), ctypes.c_uint64()
        k = ctypes.c_int()
        ok = self.lib.mnt6_table_lookup(
            side, ell, wl % ell, rl % ell,
            ctypes.byref(lo), ctypes.byref(hi), ctypes.byref(k),
        )
        if not ok:
            return None
        rep_vlog = ((hi.value << 64) | lo.value) % R
        return (rep_vlog * W6_POW[k.value]) % R


# ---------------- Fast Number-Theoretic Helpers (Arbitrary 64-bit Primes) ----------------
def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if a >= n:
            break
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _rho_split(n: int) -> int:
    if n % 2 == 0:
        return 2
    for c in range(1, 64):
        y, r, q, g = 2, 1, 1, 1
        m = 128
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
    raise RuntimeError(f"Pollard-rho failed to split {n}")


def factor_int(n: int, max_bits: int = 84) -> dict:
    """Return {prime: exponent} for positive integer n (uses C++ GMP+ECM for large smooth norms)."""
    n = abs(n)
    res = {}
    if n <= 1:
        return res
    # Use C++ GMP+ECM fast factorer when n is large
    if n.bit_length() > 90:
        try:
            lib = get_descent_lib()
            lo = (ctypes.c_uint64 * 128)()
            hi = (ctypes.c_uint64 * 128)()
            cnt = lib.mnt6_factor_str(str(n).encode(), max_bits, lo, hi, 128)
            if cnt > 0:
                rem = n
                for i in range(cnt):
                    p = (int(hi[i]) << 64) | int(lo[i])
                    if p > 1 and rem % p == 0:
                        e = 0
                        while rem % p == 0:
                            rem //= p
                            e += 1
                        res[p] = res.get(p, 0) + e
                if rem == 1:
                    return res
                n = rem
        except Exception:
            pass
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97):
        if n % p == 0:
            e = 0
            while n % p == 0:
                n //= p
                e += 1
            res[p] = e
    stack = [n] if n > 1 else []
    while stack:
        cur = stack.pop()
        if cur <= 1:
            continue
        if is_prime(cur):
            res[cur] = res.get(cur, 0) + 1
        else:
            d = _rho_split(cur)
            stack.append(d)
            stack.append(cur // d)
    return res


def tonelli_shanks(n: int, p: int):
    n %= p
    if n == 0:
        return 0
    if p == 2:
        return n
    if pow(n, (p - 1) // 2, p) != 1:
        return None
    if p % 4 == 3:
        return pow(n, (p + 1) // 4, p)
    q, s = p - 1, 0
    while (q & 1) == 0:
        q >>= 1
        s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m, c, t, r = s, pow(z, q, p), pow(n, q, p), pow(n, (q + 1) // 2, p)
    while t != 1:
        i, tt = 1, (t * t) % p
        while tt != 1:
            tt = (tt * tt) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c, t, r = i, (b * b) % p, (t * b * b) % p, (r * b) % p
    return r


def _poly_mul(a, b, p):
    res = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                res[i + j] = (res[i + j] + x * y) % p
    return res


def _poly_mod(a, m, p):
    a = list(a)
    while a and a[-1] == 0:
        a.pop()
    while len(a) >= len(m):
        if a[-1] != 0:
            fac = (a[-1] * pow(m[-1], -1, p)) % p
            off = len(a) - len(m)
            for i in range(len(m)):
                a[off + i] = (a[off + i] - fac * m[i]) % p
        a.pop()
    while a and a[-1] == 0:
        a.pop()
    return a


def _poly_gcd(a, b, p):
    a = list(a)
    b = list(b)
    while a and a[-1] == 0:
        a.pop()
    while b and b[-1] == 0:
        b.pop()
    while b:
        a, b = b, _poly_mod(a, b, p)
    if a:
        inv = pow(a[-1], -1, p)
        a = [(x * inv) % p for x in a]
    return a


def _poly_powmod(base, e, m, p):
    res = [1]
    b = _poly_mod(base, m, p)
    while e:
        if e & 1:
            res = _poly_mod(_poly_mul(res, b, p), m, p)
        b = _poly_mod(_poly_mul(b, b, p), m, p)
        e >>= 1
    return res


def cubic_roots_k3(p: int):
    """Find all 3 roots of w^3 + w^2 - 2w - 1 == 0 mod p (requires p % 7 in (1, 6))."""
    if p % 7 not in (1, 6):
        return []
    f = [(-1) % p, (-2) % p, 1, 1]
    roots = []

    def split(poly):
        while poly and poly[-1] == 0:
            poly.pop()
        deg = len(poly) - 1
        if deg <= 0:
            return
        if deg == 1:
            roots.append((-poly[0] * pow(poly[1], -1, p)) % p)
            return
        for a in range(1, 200):
            pw = _poly_powmod([a % p, 1], (p - 1) // 2, poly, p)
            if not pw:
                pw = [p - 1]
            else:
                pw[0] = (pw[0] - 1) % p
            g = _poly_gcd(poly, pw, p)
            if 1 <= len(g) - 1 < deg:
                split(g)
                q_poly = [0] * (deg - (len(g) - 1) + 1)
                rem = list(poly)
                inv_lead = pow(g[-1], -1, p)
                for i in range(len(q_poly) - 1, -1, -1):
                    c = (rem[i + len(g) - 1] * inv_lead) % p
                    q_poly[i] = c
                    for j in range(len(g)):
                        rem[i + j] = (rem[i + j] - c * g[j]) % p
                split(q_poly)
                return
        raise RuntimeError(f"Cantor-Zassenhaus failed for p={p}")

    split(f)
    return sorted(roots)


def poly_roots_z(side: int, p: int):
    """Find all non-zero roots of g(Z) = Z^2 - M (side=0) or f(Z) = (Z^2 - 4)^2 + 1 (side=1) mod p."""
    if side == 0:
        r = tonelli_shanks(M % p, p)
        if r is None or r == 0:
            return []
        return sorted({r, p - r})
    else:
        if p % 4 != 1:
            return []
        im = tonelli_shanks(p - 1, p)
        if im is None:
            return []
        out = set()
        for c in ((4 + im) % p, (4 - im) % p):
            r = tonelli_shanks(c, p)
            if r is not None and r != 0:
                out.add(r)
                out.add(p - r)
        return sorted(out)


def _hensel_lift_w(w0: int, p: int, e: int) -> int:
    """Hensel lift root w of w^3 + w^2 - 2w - 1 == 0 mod p^e."""
    w = w0 % p
    mod = p
    for _ in range(e - 1):
        mod *= p
        fval = (w * w * w + w * w - 2 * w - 1) % mod
        df = (3 * w * w + 2 * w - 2) % mod
        w = (w - fval * pow(df, -1, mod)) % mod
    return w


def _hensel_lift_r(side: int, r0: int, p: int, e: int) -> int:
    """Hensel lift root r of g(Z) or f(Z) == 0 mod p^e."""
    r = r0 % p
    mod = p
    for _ in range(e - 1):
        mod *= p
        if side == 0:
            fval = (r * r - M) % mod
            df = (2 * r) % mod
        else:
            r2 = (r * r) % mod
            fval = (r2 * r2 - 8 * r2 + 17) % mod
            df = (4 * r2 * r - 16 * r) % mod
        r = (r - fval * pow(df, -1, mod)) % mod
    return r


def factor_elem_ideals_exact(side: int, coeffs, norm_val: int):
    """Map all non-free prime factors of norm_val to exact C6-canonical degree-1 ideals.

    `coeffs` is (a, b) for degree-1 (a + b*Z) or (c0, c1, c2, c3) for degree-3 f-side.
    Returns list of (canon_key, k_idx, val) where canon_key = (side, ell, rep_w, rep_r)
    and contribution is val * W6_POW[k_idx] * vlog(canon_key).
    Raises ValueError if an unexpected non-free higher-degree ideal divides the element.
    """
    pfac = factor_int(norm_val)
    out = []
    deg = len(coeffs) - 1
    for ell, exp in pfac.items():
        if ell in (2, 7) or ell % 7 not in (1, 6):
            continue  # inert or ramified in K_3 -> fixed by C_3 -> free (vlog = 0)
        if side == 0 and M % ell == 0:
            continue  # ramified in K_g -> fixed by C_2 -> free
        if side == 1 and ell == 17:
            continue  # ramified in K_f -> fixed by C_2 -> free

        w_roots = cubic_roots_k3(ell)
        r_roots = poly_roots_z(side, ell)
        if not r_roots:
            # Check if f(Z) splits into conjugate quadratics (NOT fixed by Z -> -Z)
            if side == 1 and deg > 1 and ell % 4 == 3 and pow(17 % ell, (ell - 1) // 2, ell) == 1:
                raise ValueError(f"Non-free degree-2 ideal above ell={ell} on degree-3 element")
            continue

        # Evaluate C(w, r) mod ell for each (w, r) pair
        hits = []
        for wl in w_roots:
            cvals = [(c[0] + c[1] * wl + c[2] * wl * wl) % ell for c in coeffs]
            if all(v == 0 for v in cvals):
                # Divisible by K_3 ideal (ell, alpha - wl), which is fixed by Z -> -Z (free!)
                continue
            for rl in r_roots:
                acc = 0
                rp = 1
                for cv in cvals:
                    acc = (acc + cv * rp) % ell
                    rp = (rp * rl) % ell
                if acc == 0:
                    hits.append((wl, rl))

        if not hits:
            continue

        if exp == 1 and len(hits) == 1:
            wl, rl = hits[0]
            key, k_idx = m6.canon_orbit_c6(side, ell, wl, rl)
            out.append((key, k_idx, 1))
        else:
            # Exact p-adic valuation via Hensel lifting mod ell^exp
            mod_e = ell ** exp
            for wl, rl in hits:
                wl_l = _hensel_lift_w(wl, ell, exp)
                rl_l = _hensel_lift_r(side, rl, ell, exp)
                val_e = 0
                rp = 1
                w2_l = (wl_l * wl_l) % mod_e
                for c in coeffs:
                    cv = (c[0] + c[1] * wl_l + c[2] * w2_l) % mod_e
                    val_e = (val_e + cv * rp) % mod_e
                    rp = (rp * rl_l) % mod_e
                v = 0
                tmp = val_e
                while v < exp and tmp % ell == 0:
                    tmp //= ell
                    v += 1
                if v > 0:
                    key, k_idx = m6.canon_orbit_c6(side, ell, wl, rl)
                    out.append((key, k_idx, v))
    return out


# ---------------- Pure-Python Helpers (Integer-Gram LLL + Batch Product-Tree Smoothness) ----------------
def _lll_reduce(basis, delta=Fraction(99, 100)):
    """Exact LLL maintaining the integer Gram matrix G[i][j] and incremental mu/Bnorm updates.
    Eliminates rebuilding all n^2 Fraction Gram-Schmidt projections inside the inner loop."""
    n, m = len(basis), len(basis[0])
    B = [list(v) for v in basis]
    G = [[sum(B[i][t] * B[j][t] for t in range(m)) for j in range(n)] for i in range(n)]
    mu = [[Fraction(0)] * n for _ in range(n)]
    Bnorm = [Fraction(0)] * n

    def gs_row(i):
        for j in range(i):
            if Bnorm[j] > 0:
                s = Fraction(G[i][j])
                for t in range(j):
                    s -= mu[i][t] * mu[j][t] * Bnorm[t]
                mu[i][j] = s / Bnorm[j]
            else:
                mu[i][j] = Fraction(0)
        s = Fraction(G[i][i])
        for j in range(i):
            s -= mu[i][j] * mu[i][j] * Bnorm[j]
        Bnorm[i] = s

    for i in range(n):
        gs_row(i)

    k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            if abs(mu[k][j]) > Fraction(1, 2):
                q = round(mu[k][j])
                if q != 0:
                    for t in range(m):
                        B[k][t] -= q * B[j][t]
                    # Update symmetric integer Gram matrix row/col k
                    g_jj = G[j][j]
                    g_kj_old = G[k][j]
                    for i in range(n):
                        if i != k:
                            g_ki = G[k][i] - q * G[j][i]
                            G[k][i] = g_ki
                            G[i][k] = g_ki
                    G[k][k] += q * (q * g_jj - 2 * g_kj_old)
                    # Incremental O(j) Gram-Schmidt row update: Bo[k] and Bnorm[k] are invariant
                    mu[k][j] -= q
                    for l in range(j):
                        mu[k][l] -= q * mu[j][l]
        if Bnorm[k] >= (delta - mu[k][k - 1] ** 2) * Bnorm[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            G[k], G[k - 1] = G[k - 1], G[k]
            for i in range(n):
                G[i][k], G[i][k - 1] = G[i][k - 1], G[i][k]
            for i in range(k - 1, n):
                gs_row(i)
            k = max(k - 1, 1)
    return B


def build_product_tree(values):
    """Build a binary product tree from a sequence of integers (returns list of levels; root is tree[-1][0])."""
    if not values:
        return [[1]]
    level = list(values)
    tree = [level]
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 2):
            if i + 1 < len(level):
                nxt.append(level[i] * level[i + 1])
            else:
                nxt.append(level[i])
        tree.append(nxt)
        level = nxt
    return tree


def batch_smooth_screen(norms, sqfree_prod):
    """Screen a batch of candidate norms against a precomputed squarefree factor-base product P.

    For each norm n in norms, computes allowed_n = gcd(n, P) via a single product-tree reduction
    (Bernstein's algorithm), then strips prime powers of allowed_n to identify smooth candidates.
    Returns list of booleans indicating whether each norm is completely P-smooth.
    """
    if not norms:
        return []
    tree = build_product_tree([abs(x) or 1 for x in norms])
    # Top-down remainder tree mod prod_norms (single P % prod_norms at root)
    rems = [sqfree_prod % tree[-1][0] if tree[-1][0] > 0 else 0]
    for lvl in range(len(tree) - 2, -1, -1):
        nodes = tree[lvl]
        nxt_rems = []
        for i, r_parent in enumerate(rems):
            li, ri = 2 * i, 2 * i + 1
            nxt_rems.append(r_parent % nodes[li] if nodes[li] > 0 else 0)
            if ri < len(nodes):
                nxt_rems.append(r_parent % nodes[ri] if nodes[ri] > 0 else 0)
        rems = nxt_rems
    out = []
    for n_raw, rem_p in zip(norms, rems):
        n = abs(n_raw)
        if n == 0:
            out.append(False)
            continue
        if n == 1:
            out.append(True)
            continue
        g = math.gcd(n, rem_p)
        if g <= 1:
            out.append(False)
            continue
        # Repeatedly strip factors shared with g to handle prime powers p^e || n
        rem = n
        while rem > 1:
            s = math.gcd(rem, g)
            if s == 1:
                break
            while rem % s == 0:
                rem //= s
            g = s
        out.append(rem == 1)
    return out


class OneMissTableC6:
    """One-missing-ideal birthday collision table with C6 Galois folding (6x speedup).

    Any hit on any of the 6 Galois conjugates of an unknown ideal (side, ell, wl, rl)
    maps to the same canonical orbit key with coefficient multiplied by W6_POW[k_idx].
    When two shifts of the same target hit the same canonical orbit with c1 != c2 mod R:
        vlog(rep) = (base2 - base1) * (c1 - c2)^(-1) mod R
        vlog(z)   = (base1 + c1 * vlog(rep)) mod R
    """
    def __init__(self, max_bits: int = 74):
        self.max_bits = max_bits
        self.partials = {}  # canon_key -> (base_log, coeff)

    def add(self, canon_key, coeff: int, base_log: int):
        if canon_key[1].bit_length() > self.max_bits:
            return None
        c = coeff % R
        b = base_log % R
        if c == 0:
            return None
        prev = self.partials.get(canon_key)
        if prev is None:
            self.partials[canon_key] = (b, c)
            return None
        b1, c1 = prev
        dc = (c1 - c) % R
        if dc == 0:
            return None
        vlog_rep = ((b - b1) * pow(dc, -1, R)) % R
        vlog_z = (b1 + c1 * vlog_rep) % R
        return vlog_z, vlog_rep


def stage5b_special_q_lattice(ell, wl, rl):
    wl %= ell
    w2 = (wl * wl) % ell
    rl %= ell
    basis = [
        [ell, 0, 0, 0, 0, 0],
        [(-wl) % ell, 1, 0, 0, 0, 0],
        [(-w2) % ell, 0, 1, 0, 0, 0],
        [(-rl) % ell, 0, 0, 1, 0, 0],
        [(-(wl * rl)) % ell, 0, 0, 0, 1, 0],
        [(-(w2 * rl)) % ell, 0, 0, 0, 0, 1],
    ]
    return _lll_reduce(basis)


# ---------------- Stage-5A / Stage-5B End-to-End Solver ----------------
def _pack_fp6(z):
    arr = (ctypes.c_uint64 * 12)()
    vals = [z[0][0], z[0][1], z[0][2], z[1][0], z[1][1], z[1][2]]
    for i, v in enumerate(vals):
        arr[2 * i] = v & ((1 << 64) - 1)
        arr[2 * i + 1] = v >> 64
    return arr


def _effective_cpus() -> int:
    """Return usable CPU count respecting MNT6_THREADS, sched_getaffinity, and Linux cgroup v2/v1 quotas."""
    try:
        env_t = os.environ.get("MNT6_THREADS", "").strip()
        if env_t:
            v = int(env_t)
            if v > 0:
                return v
    except Exception:
        pass
    n = os.cpu_count() or 8
    try:
        if hasattr(os, "sched_getaffinity"):
            aff = len(os.sched_getaffinity(0))
            if aff > 0:
                n = min(n, aff)
    except Exception:
        pass
    try:
        p2 = Path("/sys/fs/cgroup/cpu.max")
        if p2.exists():
            parts = p2.read_text().strip().split()
            if len(parts) == 2 and parts[0] != "max":
                q = max(1, (int(parts[0]) + int(parts[1]) - 1) // int(parts[1]))
                n = min(n, q)
        else:
            q_p = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
            per_p = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
            if q_p.exists() and per_p.exists():
                qv = int(q_p.read_text().strip())
                pv = int(per_p.read_text().strip())
                if qv > 0 and pv > 0:
                    n = min(n, max(1, (qv + pv - 1) // pv))
    except Exception:
        pass
    return n


class Mnt6Solver:
    def __init__(self, table_dir: Path = DEFAULT_TABLE_DIR, threads: int = 0):
        self.table = Mnt6Table(table_dir)
        self.lib = self.table.lib
        self.threads = threads if threads > 0 else _effective_cpus()
        self.memo = {}  # canon_key -> vlog mod R
        self.base_vlog = None
        self.T = m6.find_twist_point()
        self.g_T = m6.tate_pairing((m6.GX, m6.GY), self.T)

    def lookup_or_memo(self, side: int, ell: int, wl: int, rl: int):
        key, k_idx = m6.canon_orbit_c6(side, ell, wl, rl)
        if key in self.memo:
            return (self.memo[key] * W6_POW[k_idx]) % R
        v = self.table.lookup(side, ell, wl, rl)
        if v is not None:
            rep_v = (v * W6_POW[(6 - k_idx) % 6]) % R
            self.memo[key] = rep_v
            return v
        return None

    def descend_ideal(
        self,
        side: int,
        ell: int,
        wl: int,
        rl: int,
        depth: int = 0,
        visiting=None,
        failed=None,
        deadline=None,
        max_depth: int = 6,
    ) -> int:
        """Recursively compute vlog(side, ell, wl, rl) mod R via Stage-5B 6D special-q lattice sieve."""
        v = self.lookup_or_memo(side, ell, wl, rl)
        if v is not None:
            return v
        if deadline is not None and time.time() > deadline:
            raise TimeoutError(f"timeout descending side={side} q={ell}")
        if depth > max_depth:
            raise RuntimeError(f"max_depth={max_depth} exceeded at side={side} q={ell}")
        if visiting is None:
            visiting = set()
        if failed is None:
            failed = set()

        key, k_idx = m6.canon_orbit_c6(side, ell, wl, rl)
        if key in visiting or key in failed:
            raise RuntimeError(f"skip/cycle at {key}")
        visiting.add(key)

        try:
            bits = ell.bit_length()
            indent = "  " * depth
            print(
                f"{indent}[5B d={depth}] descending side={side} q={ell} ({bits}b) ...",
                file=sys.stderr, flush=True,
            )

            # Progressive search schedule: start fast and widen box / skew if needed
            if bits >= 48:
                schedules = [
                    (8.0, 1 << (bits - 3), 6, 5),
                    (16.0, 1 << (bits - 2), 8, 6),
                    (4.0, ell - 1, 10, 7),
                    (32.0, ell - 1, 10, 7),
                ]
            elif bits >= 38:
                schedules = [
                    (8.0, 1 << (bits - 3), 6, 6),
                    (16.0, 1 << (bits - 2), 8, 7),
                    (4.0, ell - 1, 10, 8),
                    (32.0, ell - 1, 10, 8),
                ]
            else:
                schedules = [
                    (8.0, 3037000000, 6, 7),
                    (16.0, 3037000000, 8, 8),
                    (4.0, max(3037000000, ell - 1), 10, 9),
                    (32.0, max(3037000000, ell - 1), 10, 9),
                ]

            a_out = (ctypes.c_int64 * 3)()
            b_out = (ctypes.c_int64 * 3)()
            tested = ctypes.c_int()
            mask64 = (1 << 64) - 1
            wl_m = wl % ell
            rl_m = rl % ell

            for skew, max_child, max_out, box_r in schedules:
                if deadline is not None and time.time() > deadline:
                    raise TimeoutError(f"timeout descending side={side} q={ell}")
                t0 = time.time()
                mc = min(max_child, ell - 1) if max_child > 3037000000 else max_child
                ok = self.lib.mnt6_stage5b_search_u128(
                    side,
                    ell & mask64, ell >> 64,
                    wl_m & mask64, wl_m >> 64,
                    rl_m & mask64, rl_m >> 64,
                    skew,
                    mc & mask64, mc >> 64,
                    max_out, box_r, self.threads,
                    a_out, b_out, ctypes.byref(tested),
                )
                dt = time.time() - t0
                if not ok:
                    continue
                a = tuple(int(x) for x in a_out)
                b = tuple(int(x) for x in b_out)
                print(
                    f"{indent}[5B d={depth}]   hit in {dt:.2f}s (surv={tested.value:,}, skew={skew}) "
                    f"a={a} b={b}",
                    file=sys.stderr, flush=True,
                )

                ng, nf = m6.eval_norms(a, b)
                ideals_g = factor_elem_ideals_exact(0, (a, b), ng)
                ideals_f = factor_elem_ideals_exact(1, (a, b), nf)
                sm0, sm1, sm2 = m6.sm_projected(a, b)
                sm_sum = (
                    sm0 * self.table.sm_vlogs[0]
                    + sm1 * self.table.sm_vlogs[1]
                    + sm2 * self.table.sm_vlogs[2]
                ) % R

                # Relation: sum_g(W6_POW[k] * vlog(rep)) - sum_f(W6_POW[k] * vlog(rep)) + sm_sum == 0 (mod R)
                self_coeff = 0
                other_sum = sm_sum
                children = []
                for _, id_list, sign in ((0, ideals_g, 1), (1, ideals_f, -1)):
                    for ikey, ik, iv in id_list:
                        w = (sign * iv * W6_POW[ik]) % R
                        if ikey == key:
                            self_coeff = (self_coeff + w) % R
                        else:
                            children.append((ikey, w))
                if self_coeff == 0:
                    print(
                        f"{indent}[5B d={depth}]   target ideal cancelled in relation; trying next schedule",
                        file=sys.stderr, flush=True,
                    )
                    continue

                # Descend largest unknown children first so failures fast-abort before wasting work
                children.sort(key=lambda cw: cw[0][1], reverse=True)
                try:
                    for ikey, w in children:
                        child_v = self.descend_ideal(
                            ikey[0], ikey[1], ikey[2], ikey[3],
                            depth=depth + 1,
                            visiting=visiting,
                            failed=failed,
                            deadline=deadline,
                            max_depth=max_depth,
                        )
                        other_sum = (other_sum + w * child_v) % R
                except TimeoutError:
                    raise
                except RuntimeError as ex:
                    print(
                        f"{indent}[5B d={depth}]   child descent failed ({ex}); retrying next candidate",
                        file=sys.stderr, flush=True,
                    )
                    continue

                rep_vlog = ((-other_sum) * pow(self_coeff, -1, R)) % R
                self.memo[key] = rep_vlog
                if hasattr(self.lib, "mnt6_table_add_known_prime") and ell <= 0xFFFFFFFF:
                    self.lib.mnt6_table_add_known_prime(side, ell)
                return (rep_vlog * W6_POW[k_idx]) % R

            if depth <= 2 and (deadline is None or time.time() <= deadline):
                failed.add(key)
            raise RuntimeError(f"Stage-5B descent failed for side={side} q={ell} ({bits}b)")
        finally:
            visiting.discard(key)

    def vlog_gt(self, z, max_bits: int = 74, max_trials: int = 500000, root_budget: float = 30.0):
        """Compute virtual log of z in G_T <= F_{p^6}^* via Stage-5A + Stage-5B (with C6 1-miss birthday table)."""
        z_arr = _pack_fp6(z)
        g_arr = _pack_fp6(self.g_T)
        last_err = None
        one_miss = OneMissTableC6(max_bits=max_bits)

        for attempt in range(1, 9):
            k_lo, k_hi = ctypes.c_uint64(), ctypes.c_uint64()
            c_out = (ctypes.c_int64 * 12)()
            trials = ctypes.c_int()
            seed = secrets.randbits(64)
            t0 = time.time()
            ok = self.lib.mnt6_stage5a_search(
                z_arr, g_arr, max_bits, self.threads, max_trials, seed,
                ctypes.byref(k_lo), ctypes.byref(k_hi), c_out, ctypes.byref(trials),
            )
            dt = time.time() - t0
            if not ok:
                raise RuntimeError(f"Stage-5A did not find a {max_bits}-bit smooth lift in {trials.value:,} trials ({dt:.1f}s)")

            k = (k_hi.value << 64) | k_lo.value
            c = [int(x) for x in c_out]
            c0, c1, c2, c3 = tuple(c[0:3]), tuple(c[3:6]), tuple(c[6:9]), tuple(c[9:12])
            nf = m6.eval_norm_f_deg3(c0, c1, c2, c3)
            print(
                f"[5A] found {max_bits}-bit smooth lift in {dt:.2f}s ({trials.value:,} LLLs, "
                f"log2(N_f)={nf.bit_length()}b, attempt #{attempt})",
                file=sys.stderr, flush=True,
            )

            # Verify C(Z)/C(-Z) == z * g_T^k in F_{p^6}^*
            z_rand = m6.fp6_mul(z, m6.fp6_pow(self.g_T, k))
            A3 = m6.fp3_add(tuple(v % P for v in c0), m6.fp3_scale(tuple(v % P for v in c2), M % P))
            B3 = m6.fp3_add(tuple(v % P for v in c1), m6.fp3_scale(tuple(v % P for v in c3), M % P))
            assert m6.fp6_mul((A3, m6.fp3_neg(B3)), z_rand) == (A3, B3), "Stage-5A lift algebraic check failed!"

            ideals_f = factor_elem_ideals_exact(1, (c0, c1, c2, c3), nf)
            sm1, sm2 = m6.sm_projected_f_deg3(c0, c1, c2, c3)
            vlog_c = (-sm1 * self.table.sm_vlogs[1] - sm2 * self.table.sm_vlogs[2]) % R

            # Pre-check table/memo to detect exact 1-miss C6 birthday collisions before calling Stage-5B
            unknown = []
            for ikey, ik, iv in ideals_f:
                known_v = self.lookup_or_memo(ikey[0], ikey[1], ikey[2], ikey[3])
                if known_v is not None:
                    vlog_c = (vlog_c + iv * W6_POW[ik] * known_v) % R
                else:
                    unknown.append((ikey, ik, iv))

            if not unknown:
                return (2 * vlog_c) % R, k

            if len(unknown) == 1 and (self.base_vlog is not None or k == 0):
                ikey, ik, iv = unknown[0]
                eff_base = (2 * vlog_c - k * (self.base_vlog or 0)) % R
                coeff = (2 * iv * W6_POW[ik]) % R
                hit = one_miss.add(ikey, coeff, eff_base)
                if hit is not None:
                    vlog_z, vlog_rep = hit
                    self.memo[ikey] = vlog_rep
                    print(
                        f"[1-miss C6 collision!] solved q={ikey[1]} ({ikey[1].bit_length()}b) in O(1) with zero Stage-5B!",
                        file=sys.stderr, flush=True,
                    )
                    return vlog_z, 0

            # Descend largest unknown roots first with per-root budget
            ordered = sorted(unknown, key=lambda item: item[0][1], reverse=True)
            visiting = set()
            failed = set()
            try:
                for ikey, ik, iv in ordered:
                    dl = time.time() + root_budget if root_budget > 0 else None
                    ivlog = self.descend_ideal(
                        ikey[0], ikey[1], ikey[2], ikey[3],
                        depth=0, visiting=visiting, failed=failed, deadline=dl,
                    )
                    vlog_c = (vlog_c + iv * W6_POW[ik] * ivlog) % R
                return (2 * vlog_c) % R, k
            except (RuntimeError, TimeoutError) as ex:
                last_err = ex
                print(
                    f"[5B] split attempt #{attempt} failed ({ex}); retrying with fresh Stage-5A split...",
                    file=sys.stderr, flush=True,
                )
        raise RuntimeError(f"Stage-5A/5B failed after 8 split attempts: {last_err}")

    def get_base_vlog(self, max_bits: int = 74, root_budget: float = 30.0) -> int:
        if self.base_vlog is not None:
            return self.base_vlog
        cache_path = self.table.table_dir / "g_t_vlog_cache.json"
        if cache_path.exists():
            data = json.loads(cache_path.read_text())
            if data.get("twist") == [list(self.T[0]), list(self.T[1])]:
                self.base_vlog = int(data["vlog_g_t"], 16)
                return self.base_vlog
        # For z = g_T: z * g_T^k = g_T^(k + 1) => (k + 1) * vlog(g_T) == 2 * vlog(C)
        v_rand, k = self.vlog_gt(self.g_T, max_bits=max_bits, root_budget=root_budget)
        vlog_g = (v_rand * pow((k + 1) % R, -1, R)) % R
        payload = json.dumps({
            "twist": [list(self.T[0]), list(self.T[1])],
            "vlog_g_t": hex(vlog_g),
        }, indent=2)
        tmp_fd, tmp_name = tempfile.mkstemp(
            prefix=".g_t_vlog_", suffix=".json.tmp", dir=str(self.table.table_dir),
        )
        try:
            with os.fdopen(tmp_fd, "w") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, cache_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        self.base_vlog = vlog_g
        return vlog_g

    def solve(self, Qx: int, Qy: int, max_bits: int = 74, root_budget: float = 30.0) -> int:
        Q = (Qx % P, Qy % P)
        if (Q[1] * Q[1] - (pow(Q[0], 3, P) + m6.A * Q[0] + m6.B)) % P != 0:
            raise ValueError("Target point Q is not on MNT6-124!")
        t_start = time.time()
        vlog_g = self.get_base_vlog(max_bits=max_bits, root_budget=root_budget)
        z_Q = m6.tate_pairing(Q, self.T)
        v_rand, k = self.vlog_gt(z_Q, max_bits=max_bits, root_budget=root_budget)
        # v_rand == vlog(z_Q) + k * vlog(g_T) (mod R)
        vlog_q = (v_rand - k * vlog_g) % R
        d = (vlog_q * pow(vlog_g, -1, R)) % R
        if m6.ec_mul(d, (m6.GX, m6.GY)) == Q:
            print(f"[SOLVED] d = {hex(d)} verified (d*G == Q) in {time.time() - t_start:.2f}s!", file=sys.stderr, flush=True)
            return d
        if m6.ec_mul(R - d, (m6.GX, m6.GY)) == Q:
            d = R - d
            print(f"[SOLVED] d = {hex(d)} verified (d*G == Q) in {time.time() - t_start:.2f}s!", file=sys.stderr, flush=True)
            return d
        raise RuntimeError(f"Recovered scalar d={hex(d)} failed d*G == Q check!")


def verify_rels_from_scratch(table_dir: Path, limit: int = 50):
    """Independently re-derive ideals + SMs from (a0, a1) on verify_rels.bin and check sum == 0 mod R."""
    tbl = Mnt6Table(table_dir)
    vr = (table_dir / "verify_rels.bin").read_bytes()
    magic, n_rels, n_sm, _ = struct.unpack_from("<4I", vr, 0)
    assert magic == 0x56524631 and n_sm == 3
    off = 16
    checked = 0
    t0 = time.time()
    n_check = min(limit, n_rels)
    for i in range(n_check):
        a = struct.unpack_from("<3q", vr, off); off += 24
        b = struct.unpack_from("<3q", vr, off); off += 24
        (ne,) = struct.unpack_from("<I", vr, off); off += 4 + 8 * ne
        sms_file = [((hi << 64) | lo) for lo, hi in (struct.unpack_from("<2Q", vr, off + 16 * j) for j in range(3))]
        off += 48
        ng, nf = m6.eval_norms(a, b)
        ideals_g = factor_elem_ideals_exact(0, (a, b), ng)
        ideals_f = factor_elem_ideals_exact(1, (a, b), nf)
        sm0, sm1, sm2 = m6.sm_projected(a, b)
        assert [sm0, sm1, sm2] == sms_file, f"SM mismatch on rel {i}"
        acc = (
            sm0 * tbl.sm_vlogs[0] + sm1 * tbl.sm_vlogs[1] + sm2 * tbl.sm_vlogs[2]
        ) % R
        for ikey, ik, iv in ideals_g:
            v = tbl.lookup(ikey[0], ikey[1], ikey[2], ikey[3])
            assert v is not None, f"Missing g-ideal {ikey} in rel {i}"
            acc = (acc + iv * W6_POW[ik] * v) % R
        for ikey, ik, iv in ideals_f:
            v = tbl.lookup(ikey[0], ikey[1], ikey[2], ikey[3])
            assert v is not None, f"Missing f-ideal {ikey} in rel {i}"
            acc = (acc - iv * W6_POW[ik] * v) % R
        assert acc == 0, f"Re-derived relation {i} did NOT sum to 0 mod R! acc={hex(acc)}"
        checked += 1
    print(f"[PASS] Re-derived {checked}/{n_check} relations from (a0, a1) -> ideals + SMs -> 0 mod R in {time.time() - t0:.2f}s!")


def selftest(table_dir: Path):
    m6.selftest()
    # Verify Stage-5B 6D special-q lattice reduction on a deterministic 20-bit split prime
    q_ell = 1000003
    while True:
        if q_ell % 7 in (1, 6) and is_prime(q_ell):
            rg = tonelli_shanks(M % q_ell, q_ell)
            if rg is not None:
                wl = cubic_roots_k3(q_ell)[0]
                rl = rg
                break
        q_ell += 2
    red_q = stage5b_special_q_lattice(q_ell, wl, rl)
    for v in red_q:
        ng_q, _ = m6.eval_norms((v[0], v[1], v[2]), (v[3], v[4], v[5]))
        assert ng_q % q_ell == 0, f"special-q vector norm not divisible by q={q_ell}"
    print(f"[PASS] Stage-5B 6D special-q LLL verified (q={q_ell}, shortest max|coord|={max(abs(x) for x in red_q[0])})")
    # Verify batch squarefree product-tree smoothness screening
    fb_p = [2, 3, 5, 7, 11, 13, 17, 19, 23]
    sq_p = build_product_tree(fb_p)[-1][0]
    screen_res = batch_smooth_screen([0, 2**5 * 3**3 * 23, 7 * 11 * 101, 1, 19**4, 29], sq_p)
    assert screen_res == [False, True, False, True, True, False], f"batch_smooth_screen mismatch: {screen_res}"
    # Verify OneMissTableC6 algebraic elimination
    om6 = OneMissTableC6(max_bits=74)
    zt, lrt = 1357913579 % R, 2468024680 % R
    ck = (1, 1000003, 7, 13)
    assert om6.add(ck, (2 * W6_POW[1]) % R, (zt - 2 * W6_POW[1] * lrt) % R) is None
    hit6 = om6.add(ck, (4 * W6_POW[3]) % R, (zt - 4 * W6_POW[3] * lrt) % R)
    assert hit6 == (zt, lrt), f"OneMissTableC6 mismatch: {hit6} != {(zt, lrt)}"
    print("[PASS] Batch product-tree smoothness screen & OneMissTableC6 verified!")
    # Verify gmp_ecm_split includes all prime powers p^e <= B1_limit at B1_limit=1500
    # (regression: previously skipped 2^13, 3^8, 5^5, 7^4, 13^3 > 1500)
    try:
        lib = get_descent_lib()
    except RuntimeError:
        lib = None
    if lib is not None and hasattr(lib, "mnt6_ecm_split_str"):
        p_ecm1 = 1125899911766017  # 2^13 || (p_ecm1 - 1)
        p_ecm2 = 1125899906842679
        buf = ctypes.create_string_buffer(256)
        rc_ecm = lib.mnt6_ecm_split_str(str(p_ecm1 * p_ecm2).encode(), 4, 1500, buf, 256)
        assert rc_ecm == 1, f"mnt6_ecm_split_str failed at B1_limit=1500 (rc={rc_ecm})"
        fac_ecm = int(buf.value.decode())
        assert fac_ecm in (p_ecm1, p_ecm2), f"unexpected ECM factor {fac_ecm}"
        print(f"[PASS] C++ gmp_ecm_split B1_limit=1500 prime-power regression verified (split {fac_ecm})")
    if (table_dir / "vlogs.bin").exists() and (table_dir / "verify_rels.bin").exists():
        verify_rels_from_scratch(table_dir, limit=25)


def main():
    ap = argparse.ArgumentParser(description="MNT6-124 SexTNFS online descent solver")
    sub = ap.add_subparsers(dest="cmd")

    p_st = sub.add_parser("selftest", help="Run algebra, lattice, and relation verification selftests")
    p_st.add_argument("--table-dir", type=Path, default=DEFAULT_TABLE_DIR)

    p_vr = sub.add_parser("verify-rels", help="Re-derive ideals + SMs on verify_rels.bin and check 0 mod R")
    p_vr.add_argument("--table-dir", type=Path, default=DEFAULT_TABLE_DIR)
    p_vr.add_argument("--limit", type=int, default=50)

    p_sv = sub.add_parser("solve", help="Solve ECDLP on MNT6-124 for target point Q = (Qx, Qy)")
    p_sv.add_argument("Qx", type=str, help="Target Qx in hex (with or without 0x)")
    p_sv.add_argument("Qy", type=str, help="Target Qy in hex (with or without 0x)")
    p_sv.add_argument("--table-dir", type=Path, default=DEFAULT_TABLE_DIR)
    p_sv.add_argument("--threads", type=int, default=0)
    p_sv.add_argument("--max-bits", type=int, default=74)
    p_sv.add_argument("--root-budget", type=float, default=30.0)

    p_srv = sub.add_parser("serve", help="Persistent solver reading 'Qx Qy' hex lines from stdin")
    p_srv.add_argument("--table-dir", type=Path, default=DEFAULT_TABLE_DIR)
    p_srv.add_argument("--threads", type=int, default=0)
    p_srv.add_argument("--max-bits", type=int, default=74)
    p_srv.add_argument("--root-budget", type=float, default=30.0)

    args = ap.parse_args()
    if args.cmd == "verify-rels":
        verify_rels_from_scratch(args.table_dir, limit=args.limit)
    elif args.cmd == "solve":
        Qx = int(args.Qx, 16)
        Qy = int(args.Qy, 16)
        solver = Mnt6Solver(table_dir=args.table_dir, threads=args.threads)
        d = solver.solve(Qx, Qy, max_bits=args.max_bits, root_budget=args.root_budget)
        print(f"{d:032x}", flush=True)
    elif args.cmd == "serve":
        solver = Mnt6Solver(table_dir=args.table_dir, threads=args.threads)
        lib = getattr(solver, "lib", None)
        if lib is not None and hasattr(lib, "mnt6_cuda_warmup"):
            lib.mnt6_cuda_warmup()
        solver.get_base_vlog(max_bits=args.max_bits, root_budget=args.root_budget)
        print("ready", flush=True)
        for line in sys.stdin:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            Qx = int(parts[0], 16)
            Qy = int(parts[1], 16)
            d = solver.solve(Qx, Qy, max_bits=args.max_bits, root_budget=args.root_budget)
            print(f"{d:032x}", flush=True)
    else:
        selftest(getattr(args, "table_dir", DEFAULT_TABLE_DIR))


if __name__ == "__main__":
    main()
