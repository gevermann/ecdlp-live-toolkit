#!/usr/bin/env python3
"""Clean-room MIT Phase-B STNFS descent solver for MNT4-126 on CPU / Apple Silicon.

Uses the precomputed 2,631,061-ideal C4-folded STNFS log table published under Apache-2.0
by Raullen Chai & MachineFi Labs (downloaded on demand via fetch_table.py; not bundled):
  https://github.com/raullenchai/open-research/tree/main/mnt4-126/table

Pipeline:
  1. Tate pairing e_r(P, T) in G_T <= F_{p^4}^* (Miller's loop with twist point T)
  2. Stage 5A: multi-core 8D LLL degree-3 f-side initial split of target in G_T (N_f ~ 2^270)
  3. Stage 5B: multi-core C++20 4D special-q lattice sieve (libsieve_mnt4) + recursive descent
     against the 2.63M-ideal table + exact Schirokauer maps (sm2, sm6)
  4. Recovers d mod r and verifies d*G == Q on E(F_p).

Usage:
  python3 solvers/mnt4_126/solve_mnt4.py selftest
  python3 solvers/mnt4_126/solve_mnt4.py solve <Qx_hex> <Qy_hex> [--table PATH]
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
import json
import math
import multiprocessing as mp
import os
import queue
import secrets
import struct
import subprocess
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

# MNT4-126 curve & STNFS tower parameters
P = 0x33596BA8606BB014D1F9F66E65D97751
A = 0x33596BA8606BB014D1F9F66E65D9774E
B = 0x229A572EE5271AECDB2B04AC17A13BB9
R = 0x33596BA8606BB01544A140EA0926D901
R2 = R * R
GX = 0x04
GY = 0x19E86A464E2088C96DEC50506C955514
X_PARAM = -8261653936315654576
OMEGA4 = P % R
W4_POW = (1, OMEGA4, R - 1, (R - OMEGA4) % R)
E_MOD = ((P * P - 1) * ((P * P + 1) // R)) % R
E_SM = R**4 - 1
FREE_G = frozenset((2, 3, 13, 29, 13331, 52883, 56341039))
FREE_F = frozenset((2, 3, 29))

XTAU = ((X_PARAM * 17) % P, (X_PARAM * (-5)) % P)
EPS = (2, 1)


# ---------------- F_p, F_{p^2}, F_{p^4}, E(F_p) ----------------
def fp2_add(a, b): return ((a[0] + b[0]) % P, (a[1] + b[1]) % P)
def fp2_sub(a, b): return ((a[0] - b[0]) % P, (a[1] - b[1]) % P)
def fp2_neg(a): return ((-a[0]) % P, (-a[1]) % P)
def fp2_mul(a, b):
    return ((a[0] * b[0] + 7 * a[1] * b[1]) % P, (a[0] * b[1] + a[1] * b[0] + a[1] * b[1]) % P)
def fp2_conj(a): return ((a[0] + a[1]) % P, (-a[1]) % P)
def fp2_inv(a):
    n = (a[0] * a[0] + a[0] * a[1] - 7 * a[1] * a[1]) % P
    inv = pow(n, -1, P)
    c = fp2_conj(a)
    return ((c[0] * inv) % P, (c[1] * inv) % P)

def fp4_mul(u, v):
    return (
        fp2_add(fp2_mul(u[0], v[0]), fp2_mul(fp2_mul(u[1], v[1]), XTAU)),
        fp2_add(fp2_mul(u[0], v[1]), fp2_mul(u[1], v[0])),
    )

def fp4_inv(u):
    d = fp2_sub(fp2_mul(u[0], u[0]), fp2_mul(XTAU, fp2_mul(u[1], u[1])))
    id_ = fp2_inv(d)
    return (fp2_mul(u[0], id_), fp2_mul(fp2_neg(u[1]), id_))

def fp4_pow(u, e):
    res = ((1, 0), (0, 0))
    b = u
    while e:
        if e & 1:
            res = fp4_mul(res, b)
        b = fp4_mul(b, b)
        e >>= 1
    return res

def fp4_frob(u):
    return (fp2_conj(u[0]), fp2_neg(fp2_mul(EPS, fp2_conj(u[1]))))

def phi_gt_deg3(v):
    u0 = fp2_add((v[0] % P, v[1] % P), fp2_mul((v[4] % P, v[5] % P), XTAU))
    u1 = fp2_add((v[2] % P, v[3] % P), fp2_mul((v[6] % P, v[7] % P), XTAU))
    el = (u0, u1)
    easy = fp4_mul(fp4_frob(fp4_frob(el)), fp4_inv(el))
    return fp4_pow(easy, (P * P + 1) // R)

def ec_add(p1, p2):
    if p1 is None: return p2
    if p2 is None: return p1
    x1, y1 = p1; x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % P == 0: return None
        lam = (3 * x1 * x1 + A) * pow(2 * y1, -1, P) % P
    else:
        lam = (y2 - y1) * pow(x2 - x1, -1, P) % P
    x3 = (lam * lam - x1 - x2) % P
    return (x3, (lam * (x1 - x3) - y1) % P)

def ec_mul(k, pt):
    res, cur = None, pt
    k %= R
    while k:
        if k & 1: res = ec_add(res, cur)
        cur = ec_add(cur, cur)
        k >>= 1
    return res


# ---------------- Tate Pairing e_r(P, T) in G_T <= F_{p^4}^* ----------------
def fp2_sqrt(a):
    """Square root in F_{p^2} = F_p[w]/(w^2 - w - 7) if it exists, else None."""
    # Norm n = a0^2 + a0*a1 - 7*a1^2 must be a square in F_p
    n = (a[0] * a[0] + a[0] * a[1] - 7 * a[1] * a[1]) % P
    sn = sqrt_mod(n, P)
    if sn is None:
        return None
    # In F_{p^2}, solve (x0 + x1 w)^2 = a0 + a1 w; trace of x is 2*x0 + x1
    # Note (2*x0 + x1)^2 - 29*x1^2 = 4*n, and (2*x0 + x1)^2 + 29*x1^2 = 4*a0 + 2*a1?
    # Simpler: a^((p^2 - 1)/2) == 1 check via Tonelli-Shanks in F_{p^2} or direct formula:
    # Let t = (a0 + a1/2) + (a1/2)*(2w - 1) where (2w - 1)^2 = 29.
    inv2 = (P + 1) // 2
    u = (a[0] + a[1] * inv2) % P
    v = (a[1] * inv2) % P
    # Now a = u + v*sqrt(29), norm = u^2 - 29*v^2 = n = sn^2.
    # Want (x + y*sqrt(29))^2 = u + v*sqrt(29) => x^2 = (u + sn)/2 or (u - sn)/2.
    for cand_s in (sn, (-sn) % P):
        x2 = ((u + cand_s) * inv2) % P
        x = sqrt_mod(x2, P)
        if x is not None:
            if x == 0:
                y2 = (v * pow(29, -1, P)) % P
                # Actually if x == 0, 29*y^2 = u
                y = sqrt_mod((u * pow(29, -1, P)) % P, P)
                if y is None:
                    continue
            else:
                y = (v * pow(2 * x, -1, P)) % P
            # Convert back: x + y*(2w - 1) = (x - y) + (2y)*w
            r0 = (x - y) % P
            r1 = (2 * y) % P
            if fp2_mul((r0, r1), (r0, r1)) == a:
                return (r0, r1)
    return None


def find_twist_point():
    """Find a deterministic point T = (x_T, y_T * x) on E(F_{p^4}) with x_T in F_{p^2}, y_T in F_{p^2}."""
    inv_xtau = fp2_inv(XTAU)
    for k in range(1, 200):
        xT = (k, 1)
        rhs = fp2_add(fp2_mul(fp2_mul(xT, xT), xT), fp2_add((A * xT[0] % P, A * xT[1] % P), (B, 0)))
        # Want y^2 = rhs with y = y_1 * x => y_1^2 * XTAU = rhs => y_1^2 = rhs / XTAU in F_{p^2}
        y1 = fp2_sqrt(fp2_mul(rhs, inv_xtau))
        if y1 is not None:
            return xT, y1
    raise RuntimeError("failed to find twist point T")


def tate_pairing(pt, T_pair):
    """Compute reduced Tate pairing e_r(pt, T) in G_T <= F_{p^4}^*."""
    xT, yT1 = T_pair  # T = (xT, yT1 * x)
    # Line l(T) = (yT1 * x - yR) - lam * (xT - xR) = (-(yR + lam*(xT - xR)), yT1)
    f = ((1, 0), (0, 0))
    cur = pt
    bits = bin(R)[3:]
    for bit in bits:
        xR, yR = cur
        lam = (3 * xR * xR + A) * pow(2 * yR, -1, P) % P
        # Tangent line at cur evaluated at T
        dx = ((xT[0] - xR) % P, xT[1])
        u0 = ((-yR - lam * dx[0]) % P, (-lam * dx[1]) % P)
        f = fp4_mul(fp4_mul(f, f), (u0, yT1))
        x3 = (lam * lam - 2 * xR) % P
        y3 = (lam * (xR - x3) - yR) % P
        cur = (x3, y3)
        if bit == "1":
            xR, yR = cur
            if xR == pt[0] and (yR + pt[1]) % P == 0:
                cur = None
                continue
            lam = (pt[1] - yR) * pow(pt[0] - xR, -1, P) % P
            dx = ((xT[0] - xR) % P, xT[1])
            u0 = ((-yR - lam * dx[0]) % P, (-lam * dx[1]) % P)
            f = fp4_mul(f, (u0, yT1))
            x3 = (lam * lam - xR - pt[0]) % P
            y3 = (lam * (xR - x3) - yR) % P
            cur = (x3, y3)
    # Final exponentiation: (p^4 - 1) / r = (p^2 - 1) * (p^2 + 1) / r
    easy = fp4_mul(fp4_frob(fp4_frob(f)), fp4_inv(f))
    return fp4_pow(easy, (P * P + 1) // R)


# ---------------- Number Theory & Tower Algebra ----------------
def is_prime(n):
    if n < 2: return False
    for p0 in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p0: return True
        if n % p0 == 0: return False
    d, s = n - 1, 0
    while (d & 1) == 0: d >>= 1; s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0: continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1: continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1: break
        else:
            return False
    return True

def sqrt_mod(a, p):
    a %= p
    if a == 0: return 0
    if pow(a, (p - 1) // 2, p) != 1: return None
    if p % 4 == 3: return pow(a, (p + 1) // 4, p)
    q, s = p - 1, 0
    while (q & 1) == 0: q >>= 1; s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1: z += 1
    m, c, t, r = s, pow(z, q, p), pow(a, q, p), pow(a, (q + 1) // 2, p)
    while t != 1:
        tt, i = t, 0
        while tt != 1: tt = (tt * tt) % p; i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c, t, r = i, (b * b) % p, (t * b * b) % p, (r * b) % p
    return r

def _sieve_primes(lim):
    sv = bytearray(b"\x01") * (lim + 1); sv[0] = sv[1] = 0
    for i in range(2, int(lim**0.5) + 1):
        if sv[i]: sv[i * i : lim + 1 : i] = b"\x00" * ((lim - i * i) // i + 1)
    return [i for i in range(2, lim + 1) if sv[i]]

SMALL_PRIMES = _sieve_primes(16384)

def factor_smooth(v, max_p_lim, lib=None, rho_steps=None):
    facs = {}
    for p0 in SMALL_PRIMES:
        if p0 > max_p_lim: break
        if v % p0 == 0:
            e = 0
            while v % p0 == 0: v //= p0; e += 1
            facs[p0] = e
            if v == 1: return facs
    if v == 1: return facs
    stack = [v]
    max_steps = 8000 if max_p_lim <= (1 << 28) else 25000
    c_steps = rho_steps if rho_steps is not None else (30000 if max_p_lim <= (1 << 28) else 150000)
    f_lo = ctypes.c_uint64()
    f_hi = ctypes.c_uint64()
    n_arr = (ctypes.c_uint64 * 4)()
    f_arr = (ctypes.c_uint64 * 4)()
    while stack:
        n = stack.pop()
        if n == 1: continue
        if is_prime(n):
            if n > max_p_lim: return None
            facs[n] = facs.get(n, 0) + 1
            continue
        if n.bit_length() > 170 and max_p_lim <= (1 << 28):
            return None
        f_found = None
        if lib is not None and n.bit_length() <= 63:
            ok = lib.mnt4_pollard_rho128(
                ctypes.c_uint64(n),
                ctypes.c_uint64(0),
                ctypes.c_uint32(c_steps),
                ctypes.byref(f_lo),
                ctypes.byref(f_hi),
            )
            if ok:
                f_found = int(f_lo.value)
        elif lib is not None and n.bit_length() <= 253:
            n_arr[0] = n & 0xFFFFFFFFFFFFFFFF
            n_arr[1] = (n >> 64) & 0xFFFFFFFFFFFFFFFF
            n_arr[2] = (n >> 128) & 0xFFFFFFFFFFFFFFFF
            n_arr[3] = (n >> 192) & 0xFFFFFFFFFFFFFFFF
            ok = lib.mnt4_pollard_rho256(n_arr, ctypes.c_uint32(c_steps), f_arr)
            if ok:
                f_found = int(f_arr[0]) | (int(f_arr[1]) << 64) | (int(f_arr[2]) << 128) | (int(f_arr[3]) << 192)
        else:
            for seed_c, lim_st in ((1, max_steps), (3, max_steps // 2)):
                x = y = 2; d = q_acc = 1; r = 1; steps = 0
                while d == 1 and steps < lim_st:
                    x = y
                    for _ in range(r): y = (y * y + seed_c) % n
                    k = 0
                    while k < r and d == 1 and steps < lim_st:
                        ys = y; lm = min(64, r - k)
                        for _ in range(lm):
                            y = (y * y + seed_c) % n
                            q_acc = (q_acc * abs(x - y)) % n
                        d = math.gcd(q_acc, n); k += lm; steps += lm
                    r <<= 1
                if d == n:
                    while True:
                        ys = (ys * ys + seed_c) % n
                        d = math.gcd(abs(x - ys), n)
                        if d > 1: break
                if 1 < d < n:
                    f_found = d; break
        if f_found is None:
            return None
        stack.append(f_found); stack.append(n // f_found)
    return facs

def nf_deg3(v):
    def k2m(a, b): return (a[0]*b[0] + 7*a[1]*b[1], a[0]*b[1] + a[1]*b[0] + a[1]*b[1])
    def k2a(a, b): return (a[0] + b[0], a[1] + b[1])
    def k2s(a, b): return (a[0] - b[0], a[1] - b[1])
    a0, a1, a2, a3 = (v[0], v[1]), (v[2], v[3]), (v[4], v[5]), (v[6], v[7])
    c0 = k2m(a0, a0)
    t = k2m(a0, a2)
    c1 = k2s((2*t[0], 2*t[1]), k2m(a1, a1))
    t = k2m(a1, a3)
    c2 = k2s(k2m(a2, a2), (2*t[0], 2*t[1]))
    t = k2m(a3, a3)
    c3 = (-t[0], -t[1])
    tau = (17, -5)
    tau2 = (464, -145)
    tau3 = (12963, -4060)
    p0 = k2a(k2s(c0, k2m(c2, tau2)), k2m(c3, tau3))
    p1 = k2s(c1, k2m(c2, tau))
    n = k2a(k2s(k2m(p0, p0), k2m(k2m(p0, p1), tau)), k2m(k2m(p1, p1), tau2))
    return abs(n[0]*n[0] + n[0]*n[1] - 7*n[1]*n[1])

def factor_ideals_deg3_f(v, nf, max_p_lim, lib=None):
    for fp in FREE_F:
        while nf % fp == 0: nf //= fp
    if nf == 1: return []
    fs = factor_smooth(nf, max_p_lim, lib=lib, rho_steps=2500000)
    if fs is None: return None
    out = []
    for ell, exp in fs.items():
        if ell in FREE_F: continue
        if pow(29 % ell, (ell - 1) // 2, ell) != 1:
            if exp % 2 != 0: return None
            continue
        s29 = sqrt_mod(29, ell)
        s_m3 = sqrt_mod(-3, ell)
        if s_m3 is None:
            return None
        inv2 = (ell + 1) // 2
        w0 = ((1 + s29) * inv2) % ell; w1 = (1 - w0) % ell
        hits = []
        for wl in (w0, w1):
            a0 = (v[0] + v[1] * wl) % ell
            a1 = (v[2] + v[3] * wl) % ell
            a2 = (v[4] + v[5] * wl) % ell
            a3 = (v[6] + v[7] * wl) % ell
            if a0 == 0 and a1 == 0 and a2 == 0 and a3 == 0:
                return None
            tl = (17 - 5 * wl) % ell
            y1 = ((-tl + tl * s_m3) * inv2) % ell
            y2 = ((-tl - tl * s_m3) * inv2) % ell
            for yv in (y1, y2):
                rx = sqrt_mod(yv, ell)
                if rx is None: continue
                for rcand in (rx, (ell - rx) % ell):
                    if (a0 + rcand * (a1 + rcand * (a2 + rcand * a3))) % ell == 0:
                        hits.append((wl, rcand))
        if len(hits) == exp:
            for hw, hr in hits:
                rk, jp = canon_orbit_c4(1, ell, hw, hr)
                out.append((rk, jp, 1))
        elif len(hits) == 1 and exp == 2:
            # Verify true valuation >= 2 at (wl, rx) via 1 Hensel step mod ell^2
            # (prevents misattributing a degree-2 ideal factor as extra multiplicity).
            hw, hr = hits[0]
            ell2 = ell * ell
            fw = (hw * hw - hw - 7) % ell2
            hw2 = (hw - fw * pow(2 * hw - 1, -1, ell)) % ell2
            tl2 = (17 - 5 * hw2) % ell2
            fx = (pow(hr, 4, ell2) + tl2 * hr * hr + tl2 * tl2) % ell2
            dfx = (4 * pow(hr, 3, ell) + 2 * (tl2 % ell) * hr) % ell
            if dfx == 0:
                return None
            hr2 = (hr - fx * pow(dfx, -1, ell)) % ell2
            a0 = (v[0] + v[1] * hw2) % ell2
            a1 = (v[2] + v[3] * hw2) % ell2
            a2 = (v[4] + v[5] * hw2) % ell2
            a3 = (v[6] + v[7] * hw2) % ell2
            if (a0 + hr2 * (a1 + hr2 * (a2 + hr2 * a3))) % ell2 != 0:
                return None
            rk, jp = canon_orbit_c4(1, ell, hw, hr)
            out.append((rk, jp, 2))
        else:
            return None
    return out

def eval_norms(c0, c1, d0, d1):
    a02_0 = c0 * c0 + 7 * c1 * c1; a02_1 = 2 * c0 * c1 + c1 * c1
    a12_0 = d0 * d0 + 7 * d1 * d1; a12_1 = 2 * d0 * d1 + d1 * d1
    t0 = 17 * a12_0 - 35 * a12_1; t1 = 17 * a12_1 - 5 * a12_0 - 5 * a12_1
    g0 = a02_0 - X_PARAM * t0; g1 = a02_1 - X_PARAM * t1
    ng = abs(g0 * g0 + g0 * g1 - 7 * g1 * g1)
    a4_0 = a02_0 * a02_0 + 7 * a02_1 * a02_1; a4_1 = 2 * a02_0 * a02_1 + a02_1 * a02_1
    m0 = a02_0 * t0 + 7 * a02_1 * t1; m1 = a02_0 * t1 + a02_1 * t0 + a02_1 * t1
    t2_0 = t0 * t0 + 7 * t1 * t1; t2_1 = 2 * t0 * t1 + t1 * t1
    f0 = a4_0 + m0 + t2_0; f1 = a4_1 + m1 + t2_1
    nf = abs(f0 * f0 + f0 * f1 - 7 * f1 * f1)
    return ng, nf

def canon_orbit_c4(side, ell, wl, rx):
    pts = []; cw, cr = wl, rx
    for _ in range(4):
        pts.append((cw, cr))
        cw, cr = (1 - cw) % ell, ((2 + cw) * cr) % ell
    rep = min(pts)
    return (side, ell, rep[0], rep[1]), (4 - pts.index(rep)) % 4

def factor_ideals(c0, c1, d0, d1, side, nv, max_p_lim, lib=None, rho_steps=None):
    free_s = FREE_G if side == 0 else FREE_F
    for fp in free_s:
        while nv % fp == 0: nv //= fp
    if nv == 1: return []
    fs = factor_smooth(nv, max_p_lim, lib=lib, rho_steps=rho_steps)
    if fs is None: return None
    out = []
    for ell, exp in fs.items():
        if ell in free_s: continue
        if pow(29 % ell, (ell - 1) // 2, ell) != 1:
            if exp % 2 != 0: return None
            continue
        s29 = sqrt_mod(29, ell)
        inv2 = (ell + 1) // 2
        w0 = ((1 + s29) * inv2) % ell; w1 = (1 - w0) % ell
        hits = []
        for wl in (w0, w1):
            v0, v1 = (c0 + c1 * wl) % ell, (d0 + d1 * wl) % ell
            if v0 == 0 and v1 == 0: return None
            if v1 == 0: continue
            rx = ((-v0) * pow(v1, -1, ell)) % ell
            tl = (17 - 5 * wl) % ell
            ok = ((rx * rx - X_PARAM * tl) % ell == 0) if side == 0 else ((pow(rx, 4, ell) + tl * rx * rx + tl * tl) % ell == 0)
            if ok: hits.append((wl, rx))
        if len(hits) == exp:
            for hw, hr in hits:
                rk, jp = canon_orbit_c4(side, ell, hw, hr)
                out.append((rk, jp, 1))
        elif len(hits) == 1 and exp == 2:
            # Verify true valuation >= 2 via 1 Hensel step mod ell^2
            hw, hr = hits[0]
            ell2 = ell * ell
            fw = (hw * hw - hw - 7) % ell2
            hw2 = (hw - fw * pow(2 * hw - 1, -1, ell)) % ell2
            tl2 = (17 - 5 * hw2) % ell2
            if side == 0:
                gx = (hr * hr - X_PARAM * tl2) % ell2
                dgx = (2 * hr) % ell
                if dgx == 0:
                    return None
                hr2 = (hr - gx * pow(dgx, -1, ell)) % ell2
            else:
                fx = (pow(hr, 4, ell2) + tl2 * hr * hr + tl2 * tl2) % ell2
                dfx = (4 * pow(hr, 3, ell) + 2 * (tl2 % ell) * hr) % ell
                if dfx == 0:
                    return None
                hr2 = (hr - fx * pow(dfx, -1, ell)) % ell2
            v0 = (c0 + c1 * hw2) % ell2
            v1 = (d0 + d1 * hw2) % ell2
            if (v0 + hr2 * v1) % ell2 != 0:
                return None
            rk, jp = canon_orbit_c4(side, ell, hw, hr)
            out.append((rk, jp, 2))
        else:
            return None
    return out

def sm_lf_26_u(u_coeffs):
    def f2m(a, b, m): return ((a[0]*b[0]+7*a[1]*b[1])%m, (a[0]*b[1]+a[1]*b[0]+a[1]*b[1])%m)
    def f2a(a, b, m): return ((a[0]+b[0])%m, (a[1]+b[1])%m)
    def f2s(a, b, m): return ((a[0]-b[0])%m, (a[1]-b[1])%m)
    def f2c(a, m): return ((a[0]+a[1])%m, (-a[1])%m)
    def lfm(u, v, m):
        tau = (17 % m, (-5) % m); tau2 = f2m(tau, tau, m)
        c = [(0, 0)] * 7
        for i in range(4):
            for j in range(4): c[i + j] = f2a(c[i + j], f2m(u[i], v[j], m), m)
        for deg in (6, 5, 4):
            c[deg - 2] = f2s(c[deg - 2], f2m(c[deg], tau, m), m)
            c[deg - 4] = f2s(c[deg - 4], f2m(c[deg], tau2, m), m)
        return c[:4]
    def lfp(u, e, m):
        res = [(1, 0), (0, 0), (0, 0), (0, 0)]; base = list(u)
        while e:
            if e & 1: res = lfm(res, base, m)
            base = lfm(base, base, m); e >>= 1
        return res
    def lfg(u, m):
        se = ((-2) % m, (-1) % m); out = []; pw = (1, 0)
        for k in range(4): out.append(f2m(f2c(u[k], m), pw, m)); pw = f2m(pw, se, m)
        return out
    u = [(a % R2, b % R2) for a, b in u_coeffs]
    pw = lfp(u, E_SM, R2)
    pw[0] = ((pw[0][0] - 1) % R2, pw[0][1] % R2)
    lam = [(x // R, y // R) for x, y in pw]
    acc = [(0, 0)] * 4; cur = lam; iw = pow(OMEGA4, -1, R); pwi = 1
    for _ in range(4):
        for k in range(4): acc[k] = ((acc[k][0] + pwi * cur[k][0]) % R, (acc[k][1] + pwi * cur[k][1]) % R)
        cur = lfg(cur, R); pwi = (pwi * iw) % R
    return acc[1][0], acc[3][0]

def sm_lf_26(c0, c1, d0, d1):
    return sm_lf_26_u([(c0, c1), (d0, d1), (0, 0), (0, 0)])

def sm_lf_26_deg3(v):
    return sm_lf_26_u([(v[0], v[1]), (v[2], v[3]), (v[4], v[5]), (v[6], v[7])])


# ---------------- Exact 4D LLL ----------------
def lll_4d(B, weights=(1, 1, 1, 1)):
    """Exact rational 4D LLL reduction with optional diagonal column weights."""
    B = [list(row) for row in B]
    def gs():
        Bo = []; mu = [[Fraction(0)] * 4 for _ in range(4)]; Bn = [Fraction(0)] * 4
        for i in range(4):
            vi = [Fraction(B[i][t] * weights[t]) for t in range(4)]
            for j in range(i):
                dp = sum(vi[t] * Bo[j][t] for t in range(4))
                mu[i][j] = dp / Bn[j]
                vi = [vi[t] - mu[i][j] * Bo[j][t] for t in range(4)]
            Bo.append(vi); Bn[i] = sum(x * x for x in vi)
        return Bo, mu, Bn
    Bo, mu, Bn = gs(); k = 1
    while k < 4:
        for j in range(k - 1, -1, -1):
            if abs(mu[k][j]) > Fraction(1, 2):
                qr = round(mu[k][j])
                B[k] = [B[k][t] - qr * B[j][t] for t in range(4)]
                Bo, mu, Bn = gs()
        if Bn[k] >= (Fraction(99, 100) - mu[k][k - 1] ** 2) * Bn[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]; Bo, mu, Bn = gs(); k = max(k - 1, 1)
    return B

def lll_4d_q(q, wq, rq, mult=16.0):
    """Weighted 4D LLL for special-q ideal (q, w - wq, x - rq)."""
    w1 = (1.0 + math.sqrt(29.0)) * 0.5; w2 = (1.0 - math.sqrt(29.0)) * 0.5
    st1 = mult * math.sqrt(17.0 - 5.0 * w1); st2 = mult * math.sqrt(17.0 - 5.0 * w2)
    SH = 1 << 24
    W1, W2 = int(round(w1 * SH)), int(round(w2 * SH))
    S1, S2 = int(round(st1 * SH)), int(round(st2 * SH))
    B = [[q, 0, 0, 0], [-wq, 1, 0, 0], [-rq, 0, 1, 0], [-(wq * rq) % q, 0, 0, 1]]
    def emb(v):
        return [
            Fraction((v[0] * SH + v[1] * W1) * SH),
            Fraction((v[0] * SH + v[1] * W2) * SH),
            Fraction((v[2] * SH + v[3] * W1) * S1),
            Fraction((v[2] * SH + v[3] * W2) * S2),
        ]
    def gs():
        Bo = []; mu = [[Fraction(0)] * 4 for _ in range(4)]; Bn = [Fraction(0)] * 4
        for i in range(4):
            vi = emb(B[i])
            for j in range(i):
                dp = sum(vi[t] * Bo[j][t] for t in range(4))
                mu[i][j] = dp / Bn[j]
                vi = [vi[t] - mu[i][j] * Bo[j][t] for t in range(4)]
            Bo.append(vi); Bn[i] = sum(x * x for x in vi)
        return Bo, mu, Bn
    Bo, mu, Bn = gs(); k = 1
    while k < 4:
        for j in range(k - 1, -1, -1):
            if abs(mu[k][j]) > Fraction(1, 2):
                qr = round(mu[k][j])
                B[k] = [B[k][t] - qr * B[j][t] for t in range(4)]
                Bo, mu, Bn = gs()
        if Bn[k] >= (Fraction(99, 100) - mu[k][k - 1] ** 2) * Bn[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]; Bo, mu, Bn = gs(); k = max(k - 1, 1)
    return B


# ---------------- Stage 5A: 8D LLL Degree-3 f-side Initial Split ----------------
def _pack_fp4(u):
    return [
        u[0][0] & 0xFFFFFFFFFFFFFFFF, u[0][0] >> 64,
        u[0][1] & 0xFFFFFFFFFFFFFFFF, u[0][1] >> 64,
        u[1][0] & 0xFFFFFFFFFFFFFFFF, u[1][0] >> 64,
        u[1][1] & 0xFFFFFFFFFFFFFFFF, u[1][1] >> 64,
    ]


def _prod_tree(xs):
    tree = [xs]
    while len(tree[-1]) > 1:
        cur = tree[-1]
        nxt = [cur[i] * cur[i + 1] for i in range(0, len(cur) - 1, 2)]
        if len(cur) & 1:
            nxt.append(cur[-1])
        tree.append(nxt)
    return tree


_BERNSTEIN_PB = None


def _get_bernstein_pb(bound=131072):
    global _BERNSTEIN_PB
    if _BERNSTEIN_PB is None:
        ps = _sieve_primes(bound)
        _BERNSTEIN_PB = _prod_tree(ps)[-1][0]
    return _BERNSTEIN_PB


def bernstein_batch_cofactors(norms, pb):
    """Strip all prime factors dividing pb (up to p^8) from every norm in one product/remainder tree pass."""
    if not norms:
        return []
    tree = _prod_tree(norms)
    rems = [pb % tree[-1][0]]
    for lvl in range(len(tree) - 2, -1, -1):
        cur = tree[lvl]
        rems = [rems[i >> 1] % n for i, n in enumerate(cur)]
    out = []
    for n, r in zip(norms, rems):
        x = n
        for _ in range(3):
            g = math.gcd(x, r)
            if g == 1:
                break
            while g > 1:
                x //= g
                g = math.gcd(x, g)
        out.append(x)
    return out


def _effective_cpus():
    """Return usable CPU count respecting affinity/cpusets and Linux cgroup v2/v1 quotas."""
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
    try:
        env_t = os.environ.get("MNT4_THREADS", "").strip()
        if env_t:
            v = int(env_t)
            if v > 0:
                return v
    except Exception:
        pass
    return n


def find_initial_split(h, gamma, lib, max_p_bits=45, nprocs=None, use_metal=True, cancel_ev=None):
    if nprocs is None:
        nprocs = _effective_cpus()
    t0 = time.time()
    max_p = 1 << max_p_bits
    gamma_arr = (ctypes.c_uint64 * 8)(*_pack_fp4(gamma))
    use_cuda_5a = (
        use_metal
        and hasattr(lib, "mnt4_cuda_5a_available")
        and lib.mnt4_cuda_5a_available() == 1
        and hasattr(lib, "mnt4_gen_bases")
        and hasattr(lib, "mnt4_cuda_enum_score")
        and hasattr(lib, "mnt4_bernstein_check")
    )
    use_metal_5a = (
        not use_cuda_5a
        and use_metal
        and hasattr(lib, "mnt4_metal_available")
        and lib.mnt4_metal_available() == 1
        and hasattr(lib, "mnt4_gen_bases")
        and hasattr(lib, "mnt4_metal_enum_score")
        and hasattr(lib, "mnt4_bernstein_check")
    )
    if use_cuda_5a or use_metal_5a:
        tag = "5A-CUDA" if use_cuda_5a else "5A-Metal"
        enum_fn = lib.mnt4_cuda_enum_score if use_cuda_5a else lib.mnt4_metal_enum_score
        steps = 512 if cancel_ev is not None else 2048
        max_bases = nprocs * steps
        max_gpu = 65536
        bases_buf = (ctypes.c_int64 * (49 * max_bases))()
        gpu_buf = (ctypes.c_int64 * (9 * max_gpu))()
        total_evals = 0
        total_gpu = 0
        seeds = [secrets.randbelow(R - 1) + 1 for _ in range(nprocs)]
        starts_fp4 = [fp4_mul(h, fp4_pow(gamma, se)) for se in seeds]
        gamma_step = fp4_pow(gamma, steps)
        first_iter = True
        while True:
            if cancel_ev is not None and cancel_ev.is_set():
                return None
            if first_iter:
                first_iter = False
            else:
                seeds = [(se + steps) % R for se in seeds]
                starts_fp4 = [fp4_mul(st, gamma_step) for st in starts_fp4]
            starts = []
            for st in starts_fp4:
                starts.extend(_pack_fp4(st))
            starts_arr = (ctypes.c_uint64 * (8 * nprocs))(*starts)
            n_bases = lib.mnt4_gen_bases(starts_arr, gamma_arr, nprocs, steps, max_bases, bases_buf)
            if cancel_ev is not None and cancel_ev.is_set():
                return None
            max_nb_f = 278.0
            max_rem_f = 236.0 if use_cuda_5a else 242.0
            n_gpu = enum_fn(
                bases_buf, n_bases, ctypes.c_float(max_nb_f), ctypes.c_float(max_rem_f), max_gpu, gpu_buf,
            )
            if n_gpu < 0:
                break
            total_evals += n_bases * (116 if use_cuda_5a else 36)
            total_gpu += n_gpu
            hit = lib.mnt4_bernstein_check(gpu_buf, n_gpu, ctypes.c_uint64(max_p), nprocs)
            if hit >= 0:
                gid = int(gpu_buf[hit * 9])
                v = [int(gpu_buf[hit * 9 + 1 + k]) for k in range(8)]
                tid, step = divmod(gid, steps)
                nf = nf_deg3(v)
                ideals = factor_ideals_deg3_f(v, nf, max_p, lib=lib)
                if ideals is not None:
                    e = (seeds[tid] + step) % R
                    if phi_gt_deg3(v) == fp4_pow(fp4_mul(h, fp4_pow(gamma, e)), E_MOD):
                        max_q = max((rk[1] for rk, _, _ in ideals), default=0)
                        print(
                            f"[{tag}] split found in {time.time() - t0:.2f}s ({total_evals:,} GPU combos -> {total_gpu:,} survivors, "
                            f"nf=2^{nf.bit_length()}, {len(ideals)} ideals, max_q=2^{math.log2(max_q):.1f})",
                            file=sys.stderr, flush=True,
                        )
                        return (e, v, ideals)
            el = time.time() - t0
            print(
                f"[{tag}] {total_evals:,} GPU combos ({total_evals / el:,.0f}/s, {total_gpu:,} survivors)...",
                file=sys.stderr, flush=True,
            )
    if hasattr(lib, "mnt4_stage5a_gmp"):
        out_buf = (ctypes.c_int64 * 10)()
        vecs_out = ctypes.c_uint64(0)
        total_vecs = 0
        trials_per_thr = 16384
        has_cancel_c = hasattr(lib, "mnt4_stage5a_gmp_cancelable")
        while True:
            if cancel_ev is not None and cancel_ev.is_set():
                return None
            seeds = [secrets.randbelow(R - 1) + 1 for _ in range(nprocs)]
            starts = []
            for se in seeds:
                starts.extend(_pack_fp4(fp4_mul(h, fp4_pow(gamma, se))))
            starts_arr = (ctypes.c_uint64 * (8 * nprocs))(*starts)
            if has_cancel_c and cancel_ev is not None:
                c_cancel = ctypes.c_int(0)
                call_done = threading.Event()

                def _watch_cancel():
                    while not call_done.is_set():
                        if cancel_ev.wait(timeout=0.01):
                            c_cancel.value = 1
                            return

                wthr = threading.Thread(target=_watch_cancel, daemon=True)
                wthr.start()
                try:
                    ok = lib.mnt4_stage5a_gmp_cancelable(
                        starts_arr, gamma_arr, nprocs, trials_per_thr,
                        ctypes.c_uint64(max_p), out_buf, ctypes.byref(vecs_out),
                        ctypes.byref(c_cancel),
                    )
                finally:
                    call_done.set()
                    wthr.join(timeout=0.1)
                if cancel_ev.is_set() and not ok:
                    return None
            else:
                ok = lib.mnt4_stage5a_gmp(
                    starts_arr, gamma_arr, nprocs, trials_per_thr,
                    ctypes.c_uint64(max_p), out_buf, ctypes.byref(vecs_out),
                )
            total_vecs += vecs_out.value
            if ok:
                step, tid = int(out_buf[0]), int(out_buf[1])
                v = [int(out_buf[2 + k]) for k in range(8)]
                nf = nf_deg3(v)
                ideals = factor_ideals_deg3_f(v, nf, max_p, lib=lib)
                if ideals is not None:
                    e = (seeds[tid] + step) % R
                    if phi_gt_deg3(v) == fp4_pow(fp4_mul(h, fp4_pow(gamma, e)), E_MOD):
                        max_q = max((rk[1] for rk, _, _ in ideals), default=0)
                        print(
                            f"[5A] split found in {time.time() - t0:.2f}s ({total_vecs:,} GMP-Bernstein norms, "
                            f"nf=2^{nf.bit_length()}, {len(ideals)} ideals, max_q=2^{math.log2(max_q):.1f})",
                            file=sys.stderr, flush=True,
                        )
                        return (e, v, ideals)
            el = time.time() - t0
            print(f"[5A] {total_vecs:,} GMP-Bernstein norms ({total_vecs / el:,.0f}/s)...", file=sys.stderr, flush=True)
    pb = _get_bernstein_pb(262144)
    max_out = 2048
    out_buf = (ctypes.c_int64 * (10 * max_out))()
    cofs_buf = (ctypes.c_uint64 * (4 * max_out))()
    idx_buf = (ctypes.c_int * max_out)()
    trials_per_thr = 2048
    total_trials = 0
    while True:
        seeds = [secrets.randbelow(R - 1) + 1 for _ in range(nprocs)]
        starts = []
        for se in seeds:
            starts.extend(_pack_fp4(fp4_mul(h, fp4_pow(gamma, se))))
        starts_arr = (ctypes.c_uint64 * (8 * nprocs))(*starts)
        nc = lib.mnt4_stage5a_batch(starts_arr, gamma_arr, nprocs, trials_per_thr, ctypes.c_float(256.0), max_out, out_buf)
        total_trials += nprocs * trials_per_thr
        raw_meta = []
        raw_norms = []
        seen_nf = set()
        for i in range(nc):
            o = out_buf[i * 10 : (i + 1) * 10]
            v = [int(o[2 + k]) for k in range(8)]
            nf = nf_deg3(v)
            if nf > 1 and nf not in seen_nf:
                seen_nf.add(nf)
                raw_meta.append((int(o[0]), int(o[1]), v, nf))
                raw_norms.append(nf)
        cofs = bernstein_batch_cofactors(raw_norms, pb)
        scored = [(rem.bit_length(), meta, rem) for meta, rem in zip(raw_meta, cofs) if rem.bit_length() <= 236]
        scored.sort(key=lambda x: x[0])
        cand_meta = []
        for _, meta, rem in scored[:192]:
            j = len(cand_meta)
            cand_meta.append(meta)
            cofs_buf[j*4 + 0] = rem & 0xFFFFFFFFFFFFFFFF
            cofs_buf[j*4 + 1] = (rem >> 64) & 0xFFFFFFFFFFFFFFFF
            cofs_buf[j*4 + 2] = (rem >> 128) & 0xFFFFFFFFFFFFFFFF
            cofs_buf[j*4 + 3] = (rem >> 192) & 0xFFFFFFFFFFFFFFFF
        n_ok = lib.mnt4_filter_5a(cofs_buf, len(cand_meta), ctypes.c_uint64(max_p), 250000, nprocs, idx_buf) if cand_meta else 0
        for k in range(n_ok):
            step, tid, v, nf = cand_meta[idx_buf[k]]
            ideals = factor_ideals_deg3_f(v, nf, max_p, lib=lib)
            if ideals is not None:
                e = (seeds[tid] + step) % R
                if phi_gt_deg3(v) == fp4_pow(fp4_mul(h, fp4_pow(gamma, e)), E_MOD):
                    max_q = max((rk[1] for rk, _, _ in ideals), default=0)
                    print(
                        f"[5A] split found in {time.time() - t0:.2f}s ({total_trials:,} 8D LLLs, "
                        f"nf=2^{nf.bit_length()}, {len(ideals)} ideals, max_q=2^{math.log2(max_q):.1f})",
                        file=sys.stderr, flush=True,
                    )
                    return (e, v, ideals)
        if total_trials % (nprocs * trials_per_thr * 4) == 0:
            el = time.time() - t0
            print(f"[5A] {total_trials:,} 8D LLLs ({total_trials / el:,.0f}/s), last batch {len(cand_meta)}/{len(raw_norms)} uniq...", file=sys.stderr, flush=True)


# ---------------- Stage 5B: Recursive 4D Special-q Descent ----------------
def load_sieve_lib(use_metal=True):
    ext = "dylib" if sys.platform == "darwin" else "so"
    lib_path = HERE / f"libsieve_mnt4.{ext}"
    if not lib_path.exists():
        subprocess.run(["make", "-C", str(HERE), "all"], check=True)
    lib = ctypes.CDLL(str(lib_path))
    lib.mnt4_sieve_init.argtypes = [ctypes.c_uint32]
    lib.mnt4_sieve_4d.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.mnt4_sieve_4d.restype = ctypes.c_int
    lib.mnt4_stage5a_batch.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.mnt4_stage5a_batch.restype = ctypes.c_int
    lib.mnt4_pollard_rho128.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.mnt4_pollard_rho128.restype = ctypes.c_int
    lib.mnt4_pollard_rho256.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.mnt4_pollard_rho256.restype = ctypes.c_int
    lib.mnt4_filter_5b.argtypes = [
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.mnt4_filter_5b.restype = ctypes.c_int
    if hasattr(lib, "mnt4_lll_4d_q"):
        lib.mnt4_lll_4d_q.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_double, ctypes.POINTER(ctypes.c_int64),
        ]
        lib.mnt4_lll_4d_q.restype = ctypes.c_int
    if hasattr(lib, "mnt4_filter_5b_batch"):
        lib.mnt4_filter_5b_batch.argtypes = [
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.c_int,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.mnt4_filter_5b_batch.restype = ctypes.c_int
    if hasattr(lib, "mnt4_set_known_primes"):
        lib.mnt4_set_known_primes.argtypes = [
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32), ctypes.c_int,
        ]
        lib.mnt4_set_known_primes.restype = None
    if hasattr(lib, "mnt4_add_known_prime"):
        lib.mnt4_add_known_prime.argtypes = [ctypes.c_int, ctypes.c_uint32]
        lib.mnt4_add_known_prime.restype = None
    lib.mnt4_filter_5a.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ]
    lib.mnt4_filter_5a.restype = ctypes.c_int
    if hasattr(lib, "mnt4_stage5a_gmp"):
        lib.mnt4_stage5a_gmp.argtypes = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.mnt4_stage5a_gmp.restype = ctypes.c_int
    if hasattr(lib, "mnt4_stage5a_gmp_cancelable"):
        lib.mnt4_stage5a_gmp_cancelable.argtypes = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.mnt4_stage5a_gmp_cancelable.restype = ctypes.c_int
    if hasattr(lib, "mnt4_gen_vecs"):
        lib.mnt4_gen_vecs.argtypes = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.POINTER(ctypes.c_int64),
        ]
        lib.mnt4_gen_vecs.restype = ctypes.c_int
    if hasattr(lib, "mnt4_gen_bases"):
        lib.mnt4_gen_bases.argtypes = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int64),
        ]
        lib.mnt4_gen_bases.restype = ctypes.c_int
    if hasattr(lib, "mnt4_bernstein_check"):
        lib.mnt4_bernstein_check.argtypes = [
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ]
        lib.mnt4_bernstein_check.restype = ctypes.c_int
    if hasattr(lib, "mnt4_metal_init"):
        lib.mnt4_metal_init.argtypes = [ctypes.c_char_p]
        lib.mnt4_metal_init.restype = ctypes.c_int
        lib.mnt4_metal_available.argtypes = []
        lib.mnt4_metal_available.restype = ctypes.c_int
        lib.mnt4_metal_score.argtypes = [
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.c_float,
            ctypes.c_int, ctypes.POINTER(ctypes.c_int64),
        ]
        lib.mnt4_metal_score.restype = ctypes.c_int
        lib.mnt4_metal_enum_score.argtypes = [
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.c_float, ctypes.c_float,
            ctypes.c_int, ctypes.POINTER(ctypes.c_int64),
        ]
        lib.mnt4_metal_enum_score.restype = ctypes.c_int
        if use_metal:
            shader = HERE / "stage5a.metal"
            if shader.exists():
                lib.mnt4_metal_init(str(shader).encode())
    if hasattr(lib, "mnt4_cuda_sieve4d_available"):
        lib.mnt4_cuda_sieve4d_available.argtypes = []
        lib.mnt4_cuda_sieve4d_available.restype = ctypes.c_int
        if lib.mnt4_cuda_sieve4d_available() == 1:
            print("[mnt4-126] CUDA 4D sieve active", file=sys.stderr, flush=True)
    if hasattr(lib, "mnt4_cuda_rho128_available") and hasattr(lib, "mnt4_cuda_rho128_batch"):
        lib.mnt4_cuda_rho128_available.argtypes = []
        lib.mnt4_cuda_rho128_available.restype = ctypes.c_int
        lib.mnt4_cuda_rho128_batch.argtypes = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.mnt4_cuda_rho128_batch.restype = ctypes.c_int
        try:
            if lib.mnt4_cuda_rho128_available() == 1:
                # Best-effort warmup of all 4 RhoSlot streams & kernel cubin before serve prints ready
                _nlo = (ctypes.c_uint64 * 1)(15)
                _nhi = (ctypes.c_uint64 * 1)(0)
                _flo = (ctypes.c_uint64 * 1)(0)
                _fhi = (ctypes.c_uint64 * 1)(0)
                _ok = (ctypes.c_uint8 * 1)(0)
                for _ in range(4):
                    lib.mnt4_cuda_rho128_batch(_nlo, _nhi, 1, 64, _flo, _fhi, _ok)
        except Exception as ex:
            print(f"[mnt4-126] warning: CUDA rho128 warmup failed ({ex}); continuing", file=sys.stderr, flush=True)
    if hasattr(lib, "mnt4_cuda_5a_available"):
        lib.mnt4_cuda_5a_available.argtypes = []
        lib.mnt4_cuda_5a_available.restype = ctypes.c_int
        lib.mnt4_cuda_enum_score.argtypes = [
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.c_float, ctypes.c_float,
            ctypes.c_int, ctypes.POINTER(ctypes.c_int64),
        ]
        lib.mnt4_cuda_enum_score.restype = ctypes.c_int
        if lib.mnt4_cuda_5a_available() == 1:
            print("[mnt4-126] CUDA Stage-5A & batch-rho active", file=sys.stderr, flush=True)
    lib.mnt4_sieve_init(16384)
    if hasattr(lib, "mnt4_warmup_5a"):
        lib.mnt4_warmup_5a.argtypes = []
        lib.mnt4_warmup_5a.restype = None
        lib.mnt4_warmup_5a()
    return lib


def load_table(table_path: Path):
    if not table_path.exists():
        sys.path.insert(0, str(HERE))
        import fetch_table
        fetch_table.fetch_table(table_path)
    t0 = time.time()
    with open(table_path, "rb") as f:
        n_sol, s2l, s2h, s6l, s6h = struct.unpack("<I4Q", f.read(36))
        sm_w2 = s2l | (s2h << 64)
        sm_w6 = s6l | (s6h << 64)
        raw = f.read(n_sol * 32)
    logs = {}
    for i in range(n_sol):
        sd, _, _, _, ell, rw, rr, ll, lh = struct.unpack_from("<4B3I2Q", raw, i * 32)
        logs[(sd, ell, rw, rr)] = ll | (lh << 64)
    extra_path = table_path.with_suffix(".extra.bin")
    n_extra = 0
    if extra_path.exists():
        eraw = extra_path.read_bytes()
        n_extra = len(eraw) // 32
        for i in range(n_extra):
            sd, _, _, _, ell, rw, rr, ll, lh = struct.unpack_from("<4B3I2Q", eraw, i * 32)
            logs[(sd, ell, rw, rr)] = ll | (lh << 64)
    extra_msg = f" (+{n_extra:,} extra)" if n_extra else ""
    print(f"[mnt4-126] loaded {len(logs):,} ideals{extra_msg} in {time.time() - t0:.2f}s", file=sys.stderr, flush=True)
    return logs, sm_w2, sm_w6


def _sync_known_primes_c(lib, logs):
    if not hasattr(lib, "mnt4_set_known_primes"):
        return
    seen = set()
    sides = []
    ells = []
    for sd, ell, _, _ in logs.keys():
        if ell >= 1000000 and ell <= 0xFFFFFFFF:
            key = (sd, ell)
            if key not in seen:
                seen.add(key)
                sides.append(sd)
                ells.append(ell)
    n = len(ells)
    if n > 0:
        s_arr = (ctypes.c_uint8 * n)(*sides)
        e_arr = (ctypes.c_uint32 * n)(*ells)
        lib.mnt4_set_known_primes(s_arr, e_arr, n)


def descend_ideal(rk, logs, sm_w2, sm_w6, lib, depth=0, visiting=None, failed=None, deadline=None, nthreads=None, cancel_ev=None, learned_out=None, big_box=False, state_lock=None):
    if state_lock is not None:
        with state_lock:
            cached = logs.get(rk)
    else:
        cached = logs.get(rk)
    if cached is not None:
        return cached
    if cancel_ev is not None and cancel_ev.is_set():
        raise RuntimeError(f"cancelled at {rk}")
    if deadline is not None and time.time() > deadline:
        raise TimeoutError(f"timeout descending {rk}")
    if depth > 5:
        raise RuntimeError(f"max depth at {rk}")
    if visiting is None:
        visiting = set()
    if failed is None:
        failed = set()
    if state_lock is not None:
        with state_lock:
            is_bad = (rk in visiting) or (rk in failed)
    else:
        is_bad = (rk in visiting) or (rk in failed)
    if is_bad:
        raise RuntimeError(f"skip/cycle at {rk}")
    visiting.add(rk)
    side, q, wq, rq = rk
    if nthreads is None:
        nthreads = _effective_cpus()
    # Progressively widen sieve box with side-aware thresholds: (H0, H1, H2, H3, tg, tf, max_out, mult)
    if side == 1:
        if q < (1 << 30):
            box_configs = [(64, 32, 32, 24, 38, 6, 4096, 256.0), (96, 48, 48, 32, 44, 8, 8192, 16.0)]
            if depth <= 2:
                box_configs.append((160, 80, 80, 40, 50, 10, 16384, 64.0))
            if depth == 0:
                box_configs.append((256, 96, 96, 48, 54, 12, 16384, 4.0))
        elif q < (1 << 32):
            box_configs = [(96, 48, 48, 32, 44, 8, 4096, 256.0), (128, 64, 64, 32, 48, 10, 8192, 16.0)]
            if depth <= 2:
                box_configs.append((160, 80, 80, 40, 52, 12, 16384, 256.0))
            if depth == 0:
                box_configs.append((256, 96, 96, 48, 56, 12, 16384, 16.0))
        elif q < (1 << 35):
            box_configs = [(128, 64, 64, 32, 50, 10, 8192, 16.0), (160, 80, 80, 40, 54, 12, 16384, 256.0)]
            if depth <= 1:
                box_configs.append((256, 96, 96, 48, 56, 12, 16384, 16.0))
            if depth == 0:
                box_configs.append((256, 96, 96, 48, 56, 12, 16384, 4.0))
        else:
            box_configs = [(128, 64, 64, 32, 50, 10, 8192, 16.0), (160, 80, 80, 40, 54, 12, 16384, 4.0)]
            if depth <= 1:
                box_configs.append((256, 96, 96, 48, 56, 12, 16384, 16.0))
            if depth == 0:
                box_configs.append((256, 96, 96, 48, 56, 12, 16384, 1.0))
    else:
        if q < (1 << 32):
            box_configs = [(64, 32, 32, 24, 38, 8, 2048, 16.0), (96, 48, 48, 32, 44, 10, 4096, 16.0)]
            if depth <= 2:
                box_configs.append((128, 64, 64, 32, 48, 12, 4096, 16.0))
                box_configs.append((160, 80, 80, 40, 52, 12, 8192, 16.0))
            if depth == 0:
                box_configs.append((256, 96, 96, 48, 56, 14, 8192, 16.0))
        else:
            box_configs = [(128, 64, 64, 32, 50, 12, 4096, 16.0), (160, 80, 80, 40, 54, 14, 8192, 16.0)]
            if depth <= 1:
                box_configs.append((256, 96, 96, 48, 58, 14, 8192, 16.0))
    if big_box and depth == 0 and len(box_configs) >= 2:
        # Hedged worker: rotate to box #1, diversify lattice multipliers, and slightly loosen tg (-3)
        alt_mult = {256.0: 64.0, 16.0: 4.0, 4.0: 64.0, 1.0: 32.0}
        rotated = box_configs[1:] + box_configs[:1]
        box_configs = [(h0, h1, h2, h3, max(30, tg - 3), tf, mo, alt_mult.get(m, m * 0.5)) for (h0, h1, h2, h3, tg, tf, mo, m) in rotated]
    if side == 1:
        f_lim = max(1 << 27, q // 2) if q > (1 << 30) else max(1 << 27, int(q * 0.85))
        g_lim = max(1 << 33, q // 2) if depth <= 1 else max(1 << 30, q // 2)
    else:
        c_lim = max(1 << 27, q // 2) if q > (1 << 30) else max(1 << 27, int(q * 0.85))
        f_lim = g_lim = c_lim
    if depth == 5:
        # Leaf level: only 0-child table hits can succeed, so keep bounds tight around table/extra range
        f_lim = min(f_lim, 1 << 29)
        g_lim = min(g_lim, 1 << 29)
    max_miss = (4, 3, 2, 1, 1, 0)[depth]
    max_try = (10, 4, 2, 2, 1, 1)[depth]
    seen_sets = set()
    basis_cache = {}
    tried_keys = set()

    def _finish(c0, c1, d0, d1, g_id, f_id, missing):
        if state_lock is not None:
            with state_lock:
                gl = sum(exp * W4_POW[jp] * logs[k] for k, jp, exp in g_id) % R
                fl = sum(exp * W4_POW[jp] * logs[k] for k, jp, exp in f_id) % R
        else:
            gl = sum(exp * W4_POW[jp] * logs[k] for k, jp, exp in g_id) % R
            fl = sum(exp * W4_POW[jp] * logs[k] for k, jp, exp in f_id) % R
        s2, s6 = sm_lf_26(c0, c1, d0, d1)
        sm = (s2 * sm_w2 + s6 * sm_w6) % R
        val = ((fl + sm - gl) % R) if side == 0 else ((gl - fl - sm) % R)
        if state_lock is not None:
            with state_lock:
                logs[rk] = val
                if hasattr(lib, "mnt4_add_known_prime") and rk[1] <= 0xFFFFFFFF:
                    lib.mnt4_add_known_prime(rk[0], rk[1])
                if learned_out is not None:
                    learned_out.append((rk, val))
        else:
            logs[rk] = val
            if hasattr(lib, "mnt4_add_known_prime") and rk[1] <= 0xFFFFFFFF:
                lib.mnt4_add_known_prime(rk[0], rk[1])
            if learned_out is not None:
                learned_out.append((rk, val))
        visiting.remove(rk)
        print(f"{'  ' * depth}[5B] solved side={side} q={q} (2^{math.log2(q):.1f}) via {len(missing)} child(ren)", file=sys.stderr, flush=True)
        return val

    # Per-box escalation: try each box's 0-child hits immediately, then its best candidates before widening
    for bi, (H0, H1, H2, H3, tg, tf, max_out, mult) in enumerate(box_configs):
        if (deadline is not None and time.time() > deadline) or (cancel_ev is not None and cancel_ev.is_set()):
            break
        cur_f_lim = max(f_lim, q // 2) if (side == 1 and depth <= 1 and bi >= len(box_configs) - 2) else f_lim
        cur_g_lim = max(g_lim, 1 << 33, q // 2) if (side == 1 and depth <= 1 and bi >= len(box_configs) - 2) else g_lim
        if mult not in basis_cache:
            bf = (ctypes.c_int64 * 16)()
            if hasattr(lib, "mnt4_lll_4d_q") and lib.mnt4_lll_4d_q(
                ctypes.c_uint64(q), ctypes.c_uint64(wq), ctypes.c_uint64(rq), ctypes.c_double(mult), bf
            ) == 1:
                basis_cache[mult] = bf
            else:
                Bm = lll_4d_q(q, wq, rq, mult=mult)
                basis_cache[mult] = (ctypes.c_int64 * 16)(*[Bm[i][j] for i in range(4) for j in range(4)])
        B_flat = basis_cache[mult]
        out_buf = (ctypes.c_int64 * (4 * max_out))()
        nc = lib.mnt4_sieve_4d(B_flat, H0, H1, H2, H3, tg, tf, max_out, nthreads, out_buf)
        if nc == 0 or (cancel_ev is not None and cancel_ev.is_set()):
            continue
        filt_buf = (ctypes.c_int64 * (4 * nc))()
        if bi == 0:
            rho_st = 16000 if depth <= 1 else 12000
            mh = 20 if depth == 0 else 16
        else:
            rho_st = 24000 if depth <= 1 else 16000
            mh = 24 if depth <= 1 else 20
        if hasattr(lib, "mnt4_filter_5b_batch"):
            nf_ok = lib.mnt4_filter_5b_batch(
                out_buf, nc, side, ctypes.c_uint64(q), ctypes.c_uint64(cur_f_lim), ctypes.c_uint64(cur_g_lim),
                rho_st, mh, nthreads, filt_buf,
            )
        else:
            nf_ok = lib.mnt4_filter_5b(
                out_buf, nc, side, ctypes.c_uint64(q), ctypes.c_uint64(cur_f_lim), ctypes.c_uint64(cur_g_lim),
                rho_st, nthreads, filt_buf,
            )
        box_cands = []
        n_one_miss = 0
        has_ranked_c = hasattr(lib, "mnt4_set_known_primes")
        for idx in range(nf_ok):
            c0, c1, d0, d1 = filt_buf[idx*4], filt_buf[idx*4+1], filt_buf[idx*4+2], filt_buf[idx*4+3]
            if (c0 + c1 * wq) % q == 0 and (d0 + d1 * wq) % q == 0:
                continue
            ng, nf = eval_norms(c0, c1, d0, d1)
            if (ng if side == 0 else nf) % q != 0:
                continue
            f_id = factor_ideals(c0, c1, d0, d1, 1, nf // q if side == 1 else nf, cur_f_lim, lib=lib, rho_steps=rho_st)
            if f_id is None:
                continue
            if side == 1 and any(k == rk for k, _, _ in f_id):
                continue
            g_id = factor_ideals(c0, c1, d0, d1, 0, ng // q if side == 0 else ng, cur_g_lim, lib=lib, rho_steps=rho_st)
            if g_id is None:
                continue
            if side == 0 and any(k == rk for k, _, _ in g_id):
                continue
            if state_lock is not None:
                with state_lock:
                    missing = [k for k, _, _ in g_id + f_id if k not in logs]
                    has_bad = any(m in failed or m in visiting for m in missing)
            else:
                missing = [k for k, _, _ in g_id + f_id if k not in logs]
                has_bad = any(m in failed or m in visiting for m in missing)
            if len(missing) == 0:
                return _finish(c0, c1, d0, d1, g_id, f_id, missing)
            if len(missing) <= max_miss and not has_bad:
                mkey = tuple(sorted(missing))
                if mkey in seen_sets:
                    continue
                seen_sets.add(mkey)
                max_m = max(k[1] for k in missing)
                box_cands.append((len(missing), max_m.bit_length(), max_m, mkey, c0, c1, d0, d1, g_id, f_id, missing))
                if len(missing) == 1:
                    n_one_miss += 1
                    # C++ filter returns ranked hits (0-miss first, then 1-miss smallest q); stop once we have enough 1-miss hits
                    if has_ranked_c and idx >= 3 and n_one_miss >= max_try:
                        break
        box_cands.sort(key=lambda x: (x[0], x[1], x[2]))
        tried_now = 0
        # On the smallest starter box (bi=0) at depth=0, try only the top 2 1-child hits before
        # immediately widening to bi=1 (which costs ~35ms on GPU and often yields a 0-child hit).
        bi_max_try = 2 if (depth == 0 and bi == 0 and len(box_configs) > 1) else max_try
        bi_max_miss = 1 if (depth == 0 and bi == 0 and len(box_configs) > 1) else max_miss
        for n_miss, _, _, mkey, c0, c1, d0, d1, g_id, f_id, missing in box_cands:
            if (deadline is not None and time.time() > deadline) or (cancel_ev is not None and cancel_ev.is_set()):
                break
            if tried_now >= bi_max_try or n_miss > bi_max_miss:
                break
            if mkey in tried_keys:
                continue
            if state_lock is not None:
                with state_lock:
                    has_bad = any(m in failed or m in visiting for m in missing)
            else:
                has_bad = any(m in failed or m in visiting for m in missing)
            if has_bad:
                continue
            tried_keys.add(mkey)
            tried_now += 1
            try:
                for mk in sorted(missing, key=lambda m: m[1], reverse=True):
                    descend_ideal(mk, logs, sm_w2, sm_w6, lib, depth + 1, visiting, failed, deadline, nthreads, cancel_ev, learned_out=learned_out, state_lock=state_lock)
            except RuntimeError:
                continue
            return _finish(c0, c1, d0, d1, g_id, f_id, missing)
    visiting.remove(rk)
    if depth <= 2 and (deadline is None or time.time() <= deadline):
        if state_lock is not None:
            with state_lock:
                failed.add(rk)
        else:
            failed.add(rk)
    raise RuntimeError(f"failed to descend {rk}")


def _extract_missing_roots(f_ideals, logs):
    missing_roots = []
    seen_roots = set()
    for rk, _, _ in sorted(f_ideals, key=lambda x: x[0][1], reverse=True):
        if rk not in logs and rk not in seen_roots:
            seen_roots.add(rk)
            missing_roots.append(rk)
    return missing_roots


def _split_descent_cost(missing_roots):
    if not missing_roots:
        return 0
    cost = 3 * len(missing_roots)
    for rk in missing_roots:
        bits = rk[1].bit_length()
        cost += max(1, bits - 26)
        if bits > 36:
            cost += 1 << (bits - 36)
    return cost


def log_in_gt(h, gamma, logs, sm_w2, sm_w6, lib, max_p_bits=45, use_metal=True, split_candidates=None, cancel_ev=None, root_budget_sec=14.0):
    """Compute virtual log of h in G_T relative to the table basis, and return (e, log_prod)."""
    if split_candidates is None:
        split_candidates = 1
    attempt = 0
    prefetched_split = None
    while True:
        if cancel_ev is not None and cancel_ev.is_set():
            raise RuntimeError("cancelled")
        attempt += 1
        t_5a = time.time()
        best = None
        if prefetched_split is not None:
            e, v, f_ideals = prefetched_split
            prefetched_split = None
            missing_roots = _extract_missing_roots(f_ideals, logs)
            best = (_split_descent_cost(missing_roots), e, v, f_ideals, missing_roots)
        else:
            for ci in range(max(1, split_candidates)):
                res = find_initial_split(h, gamma, lib, max_p_bits=max_p_bits, use_metal=use_metal, cancel_ev=cancel_ev)
                if res is None:
                    raise RuntimeError("cancelled")
                e, v, f_ideals = res
                missing_roots = _extract_missing_roots(f_ideals, logs)
                cost = _split_descent_cost(missing_roots)
                if best is None or cost < best[0]:
                    best = (cost, e, v, f_ideals, missing_roots)
                max_q = max((rk[1] for rk in missing_roots), default=0)
                # Accept immediately if already cheap or if extra 5A probing exceeded 3s
                if (len(missing_roots) <= 3 and max_q <= (1 << 37)) or (time.time() - t_5a >= 3.0):
                    break
        _, e, v, f_ideals, missing_roots = best
        if split_candidates > 1:
            print(
                f"[5A] selected best split: {len(missing_roots)} missing roots (cost={best[0]})",
                file=sys.stderr, flush=True,
            )
        split_budget = max(25.0, root_budget_sec * 2.5) if attempt <= 3 else 120.0
        root_budget = root_budget_sec if attempt <= 3 else 60.0
        dl_split = time.time() + split_budget

        # Speculative background Stage-5A pre-fetcher: overlap Split #(attempt+1) with Stage-5B
        eff_cpus = _effective_cpus()
        spec_stop = threading.Event()
        spec_box = [None]
        spec_thr = None
        spec_cpus = max(4, eff_cpus // 4) if eff_cpus >= 16 else 0
        if spec_cpus > 0 and len(missing_roots) > 0:
            def _spec_5a():
                res = find_initial_split(
                    h, gamma, lib, max_p_bits=max_p_bits,
                    nprocs=spec_cpus, use_metal=use_metal, cancel_ev=spec_stop,
                )
                if res is not None:
                    spec_box[0] = res
            spec_thr = threading.Thread(target=_spec_5a, daemon=True)
            spec_thr.start()

        try:
            avail_5b = max(4, eff_cpus - spec_cpus)
            root_cancel = threading.Event()
            fwd_done = threading.Event()
            fwd_thr = None
            if cancel_ev is not None:
                def _fwd_cancel():
                    while not fwd_done.is_set():
                        if cancel_ev.wait(timeout=0.01):
                            root_cancel.set()
                            spec_stop.set()
                            return
                fwd_thr = threading.Thread(target=_fwd_cancel, daemon=True)
                fwd_thr.start()
            try:
                if len(missing_roots) > 1 and avail_5b >= 8:
                    n_workers = min(len(missing_roots), 4 if avail_5b >= 24 else 2)
                    thr_per_worker = max(4, avail_5b // n_workers)
                    shared_failed = set()
                    shared_lock = threading.Lock()
                    first_err = None

                    def _run_root(rk_target):
                        dl = min(dl_split, time.time() + root_budget)
                        return descend_ideal(
                            rk_target, logs, sm_w2, sm_w6, lib,
                            failed=shared_failed,
                            deadline=dl, nthreads=thr_per_worker, cancel_ev=root_cancel,
                            state_lock=shared_lock,
                        )

                    with ThreadPoolExecutor(max_workers=n_workers) as pool:
                        futs = [pool.submit(_run_root, rk) for rk in missing_roots]
                        for fut in as_completed(futs):
                            try:
                                fut.result()
                            except (RuntimeError, TimeoutError) as ex:
                                if first_err is None or (str(first_err).startswith("cancelled at ") and not str(ex).startswith("cancelled at ")):
                                    first_err = ex
                                root_cancel.set()
                    if first_err is not None:
                        raise first_err
                else:
                    for rk in missing_roots:
                        descend_ideal(
                            rk, logs, sm_w2, sm_w6, lib,
                            deadline=min(dl_split, time.time() + root_budget),
                            nthreads=avail_5b, cancel_ev=root_cancel,
                        )
            finally:
                fwd_done.set()
                if fwd_thr is not None:
                    fwd_thr.join(timeout=0.1)
            spec_stop.set()
            break
        except (RuntimeError, TimeoutError) as ex:
            if cancel_ev is not None and cancel_ev.is_set():
                spec_stop.set()
                raise RuntimeError("cancelled")
            print(f"[5B] {ex}; retrying with a fresh 5A split...", file=sys.stderr, flush=True)
            if spec_thr is not None:
                if spec_box[0] is not None:
                    prefetched_split = spec_box[0]
                    print("[5A] using speculatively pre-fetched split (0.00s wait)", file=sys.stderr, flush=True)
                else:
                    spec_stop.set()
    fl = sum(exp * W4_POW[jp] * logs[rk] for rk, jp, exp in f_ideals) % R
    s2, s6 = sm_lf_26_deg3(v)
    lg_prod = (fl + s2 * sm_w2 + s6 * sm_w6) % R
    return e, lg_prod


# Verified log_tbl(gamma) for the standard 2,631,061-ideal C4-folded STNFS table
# (keyed by (n_ideals, sm_w2, sm_w6) header fingerprint; verified end-to-end d*G == Q).
KNOWN_GAMMA_BY_SM = {
    (0x5975b370d350fb90681b7b6d55434a6, 0x26ac0294e7c2d803b84014f79c0d8fa6):
        0x2ed7b41e61c7fb295f81bc3b3a2dead0,
}


def _get_log_gamma(gamma, logs, sm_w2, sm_w6, lib, table_path: Path, max_p_bits=45):
    if (sm_w2, sm_w6) in KNOWN_GAMMA_BY_SM:
        return KNOWN_GAMMA_BY_SM[(sm_w2, sm_w6)]
    gamma_cache = table_path.with_suffix(".gamma.json")
    if gamma_cache.exists():
        return int(json.loads(gamma_cache.read_text())["log_gamma"], 16)
    print("[mnt4-126] one-time calibration: descending generator gamma = e(G, T)...", file=sys.stderr, flush=True)
    e0, lp0 = log_in_gt(gamma, gamma, logs, sm_w2, sm_w6, lib, max_p_bits=max_p_bits)
    lg_gamma = (lp0 * pow((1 + e0) % R, -1, R)) % R
    gamma_cache.write_text(json.dumps({"log_gamma": hex(lg_gamma)}))
    return lg_gamma


def solve_target(qx, qy, table_path: Path, max_p_bits=45, use_metal=True, use_metal_5a=False, split_candidates=None):
    Q = (qx, qy)
    assert (qy * qy - (qx**3 + A * qx + B)) % P == 0, "Q not on MNT4-126"
    logs, sm_w2, sm_w6 = load_table(table_path)
    lib = load_sieve_lib(use_metal=use_metal)
    _sync_known_primes_c(lib, logs)
    T_pair = find_twist_point()
    gamma = tate_pairing((GX, GY), T_pair)
    tau = tate_pairing(Q, T_pair)
    assert gamma != ((1, 0), (0, 0)), "degenerate pairing"
    lg_gamma = _get_log_gamma(gamma, logs, sm_w2, sm_w6, lib, table_path, max_p_bits=max_p_bits)
    e1, lp1 = log_in_gt(
        tau, gamma, logs, sm_w2, sm_w6, lib,
        max_p_bits=max_p_bits, use_metal=use_metal_5a, split_candidates=split_candidates,
    )
    d = ((lp1 * pow(lg_gamma, -1, R)) - e1) % R
    assert ec_mul(d, (GX, GY)) == Q, "recovered d failed d*G == Q!"
    return d


def _parse_gpus(gpus_arg):
    if gpus_arg:
        return [g.strip() for g in gpus_arg.split(",") if g.strip()]
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        return [g.strip() for g in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if g.strip()]
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, text=True, timeout=3,
        )
        ids = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if ids:
            return ids
    except Exception:
        pass
    return []


def _parse_cpulist(spec):
    cpus = []
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(part))
    return cpus


def _group_physical_cores(cpus):
    """Group logical CPUs into physical cores as [(primary, [all_siblings]), ...] in core order."""
    cpu_set = set(cpus)
    seen = set()
    cores = []
    for c in sorted(cpus):
        if c in seen:
            continue
        sibs = [c]
        p = Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")
        if p.exists():
            try:
                raw = [s for s in _parse_cpulist(p.read_text()) if s in cpu_set]
                if raw:
                    sibs = sorted(raw)
            except Exception:
                pass
        for s in sibs:
            seen.add(s)
        cores.append((sibs[0], sibs))
    return cores


def _query_gpu_cpulists():
    """Query nvidia-smi once and return {gpu_id_or_uuid: [cpu_ids]} from sysfs local_cpulist."""
    res = {}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, text=True, timeout=3,
        )
        for line in out.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) != 3:
                continue
            idx_s, uuid_s, bus = parts[0], parts[1], parts[2].lower()
            if len(bus) > 12 and bus.startswith("0000"):
                bus = bus[4:]
            p = Path(f"/sys/bus/pci/devices/{bus}/local_cpulist")
            if p.exists():
                cpus = _parse_cpulist(p.read_text())
                if cpus:
                    res[idx_s] = cpus
                    res[uuid_s] = cpus
    except Exception:
        pass
    return res


def _plan_worker_affinities(n_workers, gpus, no_smt=False, _gpu_map=None, _allowed=None, _cores_fn=None):
    """Return list of CPU lists (one per worker) pinned to each GPU's local NUMA node in disjoint core slices."""
    if _allowed is None:
        if not hasattr(os, "sched_setaffinity"):
            return [None] * n_workers
        try:
            allowed = sorted(os.sched_getaffinity(0))
        except Exception as ex:
            print(f"[mnt4-126] warning: sched_getaffinity failed ({ex}); skipping NUMA pinning", file=sys.stderr, flush=True)
            return [None] * n_workers
    else:
        allowed = sorted(_allowed)
    allowed_set = set(allowed)

    gpu_map = _gpu_map if _gpu_map is not None else (_query_gpu_cpulists() if gpus else {})
    if gpus and os.environ.get("CUDA_VISIBLE_DEVICES"):
        print(
            "[mnt4-126] warning: parent CUDA_VISIBLE_DEVICES is set; nvidia-smi indices are physical GPU IDs",
            file=sys.stderr, flush=True,
        )

    # Map each worker to its NUMA domain's available CPUs
    dom_by_w = []
    warned_fb = False
    for wi in range(n_workers):
        gid = str(gpus[wi % len(gpus)]) if gpus else None
        loc = gpu_map.get(gid) if gid is not None else None
        if loc:
            loc = [c for c in loc if c in allowed_set]
        elif gid is not None and not warned_fb:
            print(
                f"[mnt4-126] warning: could not resolve NUMA cpulist for GPU {gid}; falling back to all allowed CPUs",
                file=sys.stderr, flush=True,
            )
            warned_fb = True
        dom_by_w.append(tuple(sorted(loc)) if loc else tuple(allowed))

    # Group workers sharing the same NUMA domain and split physical cores disjointly
    dom_workers = {}
    for wi, dom in enumerate(dom_by_w):
        dom_workers.setdefault(dom, []).append(wi)

    cores_fn = _cores_fn if _cores_fn is not None else _group_physical_cores
    aff = [None] * n_workers
    for dom, widxs in dom_workers.items():
        cores = cores_fn(list(dom))
        if not cores:
            continue
        k = len(widxs)
        for slot, wi in enumerate(widxs):
            lo = (slot * len(cores)) // k
            hi = ((slot + 1) * len(cores)) // k
            # If n_workers > physical cores in this NUMA domain, intentionally share 1 core per excess worker
            if hi <= lo:
                hi = min(len(cores), lo + 1)
            chosen = []
            for prim, sibs in cores[lo:hi]:
                if no_smt:
                    chosen.append(prim)
                else:
                    chosen.extend(sibs)
            if chosen:
                aff[wi] = sorted(chosen)
    return aff


def _apply_cpu_affinity():
    spec = os.environ.get("MNT4_CPU_AFFINITY", "").strip()
    if not spec or not hasattr(os, "sched_setaffinity"):
        return
    try:
        cpus = sorted(_parse_cpulist(spec))
        if cpus:
            os.sched_setaffinity(0, set(cpus))
            print(
                f"[mnt4-126] pinned to {len(cpus)} cpus ({cpus[0]}..{cpus[-1]})",
                file=sys.stderr, flush=True,
            )
    except Exception as ex:
        print(f"[mnt4-126] warning: failed to apply CPU affinity ({ex}); running unpinned", file=sys.stderr, flush=True)


def _worker_threads(a, per_thr, w_aff):
    if not w_aff:
        return per_thr
    if a.threads:
        return min(per_thr, len(w_aff))
    return len(w_aff)


def _parse_max_p_bits(val):
    if isinstance(val, int):
        return [val]
    parts = [int(x.strip()) for x in str(val).split(",") if x.strip()]
    if not parts:
        raise ValueError("empty --max-p-bits")
    return parts


def _worker_base_cmd(a, cmd_name, per_thr, max_p_bits):
    cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()), cmd_name,
        "--table", str(a.table),
        "--max-p-bits", str(max_p_bits),
        "--threads", str(per_thr),
        "--root-budget", str(a.root_budget),
    ]
    if a.metal:
        cmd.append("--metal")
    if a.metal_5a:
        cmd.append("--metal-5a")
    if a.split_candidates is not None:
        cmd.extend(["--split-candidates", str(a.split_candidates)])
    return cmd


def _coop_worker_protocol(a):
    """Persistent warm worker for cooperative multi-GPU Stage-5A + Stage-5B."""
    logs, sm_w2, sm_w6 = load_table(a.table)
    lib = load_sieve_lib(use_metal=a.metal)
    _sync_known_primes_c(lib, logs)
    T_pair = find_twist_point()
    gamma = tate_pairing((GX, GY), T_pair)
    if hasattr(lib, "mnt4_warmup"):
        lib.mnt4_warmup()

    req_q = queue.Queue()
    cancel_lock = threading.Lock()
    cancel_events = {}
    last_tau = [None]  # (qx, qy, tau)

    def _stdin_reader():
        for line in sys.stdin:
            parts = line.strip().split()
            if not parts:
                continue
            cmd = parts[0]
            if cmd == "LEARN" and len(parts) >= 6:
                rk = (int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]))
                logs[rk] = int(parts[5], 16)
                if hasattr(lib, "mnt4_add_known_prime") and rk[1] <= 0xFFFFFFFF:
                    lib.mnt4_add_known_prime(rk[0], rk[1])
            elif cmd == "CANCEL" and len(parts) >= 2:
                tok = parts[1]
                with cancel_lock:
                    ev = cancel_events.get(tok)
                    if ev is not None:
                        ev.set()
            elif cmd == "CANCEL_PREFIX" and len(parts) >= 2:
                pref = parts[1]
                with cancel_lock:
                    for k, ev in cancel_events.items():
                        if k.startswith(pref):
                            ev.set()
            elif cmd == "SPLIT" and len(parts) >= 5:
                tok, qx_s, qy_s, mpb_s = parts[1], parts[2], parts[3], parts[4]
                ev = threading.Event()
                with cancel_lock:
                    cancel_events[tok] = ev
                req_q.put(("SPLIT", tok, int(qx_s, 16), int(qy_s, 16), int(mpb_s), ev))
            elif cmd == "DESCEND" and len(parts) >= 8:
                tok = parts[1]
                rk = (int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5]))
                budget = float(parts[6])
                big_box = bool(int(parts[7]))
                ev = threading.Event()
                with cancel_lock:
                    cancel_events[tok] = ev
                req_q.put(("DESCEND", tok, rk, budget, big_box, ev))
        with cancel_lock:
            for ev in cancel_events.values():
                ev.set()
        req_q.put(None)

    threading.Thread(target=_stdin_reader, daemon=True).start()
    print("ready", flush=True)

    while True:
        item = req_q.get()
        if item is None:
            break
        kind = item[0]
        tok = item[1]
        ev = item[-1]
        try:
            if kind == "SPLIT":
                _, _, qx, qy, mpb, _ = item
                if ev.is_set():
                    print(f"SPLIT_CANCELLED {tok}", flush=True)
                    continue
                if last_tau[0] is not None and last_tau[0][0] == qx and last_tau[0][1] == qy:
                    tau = last_tau[0][2]
                else:
                    tau = tate_pairing((qx, qy), T_pair)
                    last_tau[0] = (qx, qy, tau)
                res = find_initial_split(tau, gamma, lib, max_p_bits=mpb, use_metal=a.metal_5a, cancel_ev=ev)
                if res is None or ev.is_set():
                    print(f"SPLIT_CANCELLED {tok}", flush=True)
                else:
                    e, v, f_ideals = res
                    payload = json.dumps(
                        {
                            "e": f"{e:x}",
                            "v": v,
                            "f_ideals": [[list(rk), jp, exp] for rk, jp, exp in f_ideals],
                        },
                        separators=(",", ":"),
                    )
                    print(f"SPLIT_OK {tok} {payload}", flush=True)
            elif kind == "DESCEND":
                _, _, rk, budget, big_box, _ = item
                if ev.is_set():
                    print(f"DESC_CANCELLED {tok}", flush=True)
                    continue
                if rk in logs:
                    payload = json.dumps([[rk[0], rk[1], rk[2], rk[3], f"{logs[rk]:x}"]], separators=(",", ":"))
                    print(f"DESC_OK {tok} {payload}", flush=True)
                    continue
                learned = []
                try:
                    val = descend_ideal(
                        rk, logs, sm_w2, sm_w6, lib,
                        deadline=time.time() + budget,
                        cancel_ev=ev,
                        learned_out=learned,
                        big_box=big_box,
                    )
                    if not any(lrk == rk for lrk, _ in learned):
                        learned.append((rk, val))
                    payload = json.dumps(
                        [[lrk[0], lrk[1], lrk[2], lrk[3], f"{lv:x}"] for lrk, lv in learned],
                        separators=(",", ":"),
                    )
                    print(f"DESC_OK {tok} {payload}", flush=True)
                except (RuntimeError, TimeoutError) as ex:
                    if ev.is_set() or str(ex).startswith("cancelled"):
                        print(f"DESC_CANCELLED {tok}", flush=True)
                    else:
                        msg = str(ex).replace("\n", " ")
                        print(f"DESC_ERR {tok} {msg}", flush=True)
        finally:
            with cancel_lock:
                cancel_events.pop(tok, None)


class _CoopCoordinator:
    """Manages N persistent warm GPU/CPU workers for cooperative Stage-5A race + Stage-5B fan-out."""

    def __init__(self, a):
        self.a = a
        self.n_workers = max(1, int(a.portfolio))
        total_cpus = a.threads if a.threads else _effective_cpus()
        self.per_thr = max(1, total_cpus // self.n_workers)
        self.gpus = _parse_gpus(a.gpus)
        self.pbits_list = _parse_max_p_bits(a.max_p_bits)
        self.affinities = _plan_worker_affinities(self.n_workers, self.gpus, no_smt=a.no_smt)
        self.procs = []
        self.ready_q = queue.Queue()
        self.msg_q = queue.Queue()
        self.alive = set()
        self.req_seq = 0
        self.job_seq = 0

        # Master table + pairing constants (used for root extraction, LEARN broadcast, final d)
        self.logs, self.sm_w2, self.sm_w6 = load_table(a.table)
        self.T_pair = find_twist_point()
        self.gamma = tate_pairing((GX, GY), self.T_pair)
        self.lg_gamma = KNOWN_GAMMA_BY_SM.get((self.sm_w2, self.sm_w6))
        if self.lg_gamma is None:
            gamma_cache = a.table.with_suffix(".gamma.json")
            if gamma_cache.exists():
                self.lg_gamma = int(json.loads(gamma_cache.read_text())["log_gamma"], 16)
            else:
                lib = load_sieve_lib(use_metal=a.metal)
                self.lg_gamma = _get_log_gamma(
                    self.gamma, self.logs, self.sm_w2, self.sm_w6, lib, a.table, max_p_bits=self.pbits_list[0],
                )
        self.inv_lg_gamma = pow(self.lg_gamma, -1, R)

    def start(self):
        for wi in range(self.n_workers):
            env = os.environ.copy()
            w_aff = self.affinities[wi]
            w_thr = _worker_threads(self.a, self.per_thr, w_aff)
            env["MNT4_THREADS"] = str(w_thr)
            if w_aff:
                env["MNT4_CPU_AFFINITY"] = ",".join(str(c) for c in w_aff)
            if self.gpus and (self.a.gpus or "CUDA_VISIBLE_DEVICES" not in os.environ):
                env["CUDA_VISIBLE_DEVICES"] = self.gpus[wi % len(self.gpus)]
            wb = self.pbits_list[wi % len(self.pbits_list)]
            cmd = _worker_base_cmd(self.a, "serve", w_thr, wb) + ["--coop-worker"]
            p = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr,
                text=True, env=env, bufsize=1,
            )
            self.procs.append(p)
            self.alive.add(wi)

            def _reader(proc, idx):
                saw_ready = False
                try:
                    for line in proc.stdout:
                        s = line.strip()
                        if not s:
                            continue
                        if s == "ready" and not saw_ready:
                            saw_ready = True
                            self.ready_q.put((idx, True))
                        else:
                            self.msg_q.put((idx, s))
                finally:
                    if not saw_ready:
                        self.ready_q.put((idx, False))
                    self.msg_q.put((idx, "EOF"))

            threading.Thread(target=_reader, args=(p, wi), daemon=True).start()

        failed_start = []
        for _ in range(self.n_workers):
            try:
                idx_r, ok_r = self.ready_q.get(timeout=120.0)
            except queue.Empty:
                self.close()
                raise RuntimeError("COOP worker startup timed out waiting for ready")
            if not ok_r:
                failed_start.append(idx_r)
        if failed_start:
            self.close()
            raise RuntimeError(f"COOP worker(s) {failed_start} exited before ready")
        print(
            f"[mnt4-126] COOP({self.n_workers}) ready "
            f"(gpus={self.gpus or ['cpu']}, threads/worker={self.per_thr}, "
            f"max_p_bits={[self.pbits_list[i % len(self.pbits_list)] for i in range(self.n_workers)]})",
            file=sys.stderr, flush=True,
        )

    def _send(self, wi, msg):
        p = self.procs[wi]
        if wi in self.alive and p.poll() is None:
            try:
                p.stdin.write(msg + "\n")
                p.stdin.flush()
            except OSError:
                self.alive.discard(wi)

    def _broadcast_learn(self, rk, val, exclude_wi=None):
        msg = f"LEARN {rk[0]} {rk[1]} {rk[2]} {rk[3]} {val:x}"
        for wi in list(self.alive):
            if wi != exclude_wi:
                self._send(wi, msg)

    def _ingest_learned(self, entries, src_wi):
        newly_solved = []
        for sd, q, wq, rq, vhex in entries:
            rk = (int(sd), int(q), int(wq), int(rq))
            val = int(vhex, 16)
            if rk not in self.logs:
                self.logs[rk] = val
                newly_solved.append(rk)
                self._broadcast_learn(rk, val, exclude_wi=src_wi)
        return newly_solved

    def solve(self, qx_s, qy_s):
        qx, qy = int(qx_s, 16), int(qy_s, 16)
        Q = (qx, qy)
        assert (qy * qy - (qx**3 + A * qx + B)) % P == 0, "Q not on MNT4-126"
        self.req_seq += 1
        rid = self.req_seq
        t0 = time.time()
        attempt = 0
        backup_splits = []  # [(e, v, f_ideals)] harvested from late/speculative SPLIT_OKs

        while self.alive:
            attempt += 1
            att_pref = f"r{rid}a{attempt}_"
            split_tok = f"{att_pref}split"
            spec_tok = f"{att_pref}spec"
            t_5a = time.time()

            busy_tok = {}  # wi -> current expected token
            win_split = None  # (wi, e, v, f_ideals, missing_roots)
            pending_roots = []
            inflight = {}  # rk -> list of (wi, tok, big_box)
            tok_to_root = {}  # tok -> (rk, big_box)
            root_failed_modes = {}  # rk -> set of bool (was_big values that failed)
            idle_workers = set()
            spec_wi = None
            attempt_failed = False
            grace_deadline = None  # 0.6s grace window to hunt a <=43b split if first hit has max_q > 2^43

            def _try_dispatch():
                nonlocal idle_workers, spec_wi
                if win_split is None or attempt_failed:
                    return
                # Drop any pending roots already solved via shared logs
                while pending_roots and pending_roots[0] in self.logs:
                    pending_roots.pop(0)
                while idle_workers:
                    # 1. Assign next unassigned root (largest-first)
                    if pending_roots:
                        rk = pending_roots.pop(0)
                        while rk in self.logs and pending_roots:
                            rk = pending_roots.pop(0)
                        if rk in self.logs:
                            continue
                        failed_m = root_failed_modes.get(rk, set())
                        if False not in failed_m:
                            use_big = False
                        elif True not in failed_m:
                            use_big = True
                        else:
                            continue
                        wi = min(idle_workers)
                        idle_workers.remove(wi)
                        self.job_seq += 1
                        jtok = f"{att_pref}j{self.job_seq}"
                        budget = self.a.root_budget if attempt <= 3 else 60.0
                        self._send(wi, f"DESCEND {jtok} {rk[0]} {rk[1]} {rk[2]} {rk[3]} {budget:.2f} {1 if use_big else 0}")
                        busy_tok[wi] = jtok
                        inflight.setdefault(rk, []).append((wi, jtok, use_big))
                        tok_to_root[jtok] = (rk, use_big)
                        continue
                    # 2. Straggler hedging: duplicate the largest in-flight root onto idle GPU(s)
                    #    using an untried mode (big_box) that hasn't already failed
                    if inflight:
                        candidates = sorted(
                            inflight.items(),
                            key=lambda kv: (len(kv[1]), -kv[0][1]),
                        )
                        dispatched = False
                        for rk, assigned in candidates:
                            assigned_wis = {w for w, _, _ in assigned}
                            avail_wis = sorted(idle_workers - assigned_wis)
                            if not avail_wis:
                                continue
                            failed_m = root_failed_modes.get(rk, set())
                            assigned_modes = {bb for _, _, bb in assigned}
                            untried = [m for m in (True, False) if m not in failed_m and m not in assigned_modes]
                            if not untried:
                                continue
                            use_big = untried[0]
                            wi = avail_wis[0]
                            idle_workers.remove(wi)
                            self.job_seq += 1
                            jtok = f"{att_pref}j{self.job_seq}"
                            budget = self.a.root_budget if attempt <= 3 else 60.0
                            self._send(wi, f"DESCEND {jtok} {rk[0]} {rk[1]} {rk[2]} {rk[3]} {budget:.2f} {1 if use_big else 0}")
                            busy_tok[wi] = jtok
                            inflight[rk].append((wi, jtok, use_big))
                            tok_to_root[jtok] = (rk, use_big)
                            dispatched = True
                            break
                        if dispatched:
                            continue
                    # 3. Speculative backup Stage-5A split on a spare idle GPU so any retry has 0s 5A wait
                    if idle_workers and spec_wi is None and len(backup_splits) < 2:
                        wi = min(idle_workers)
                        idle_workers.remove(wi)
                        spec_wi = wi
                        wb = self.pbits_list[wi % len(self.pbits_list)]
                        self._send(wi, f"SPLIT {spec_tok} {qx_s} {qy_s} {wb}")
                        busy_tok[wi] = spec_tok
                    break

            def _complete_root(rk):
                # Cancel any remaining hedged duplicates for this root
                assigned = inflight.pop(rk, [])
                for wi_dup, tok_dup, _ in assigned:
                    if busy_tok.get(wi_dup) == tok_dup:
                        self._send(wi_dup, f"CANCEL {tok_dup}")

            # Start from a prefetched backup split if available (0.00s Stage-5A wait!)
            if backup_splits:
                scored = []
                for bi, (be, bv, bfi) in enumerate(backup_splits):
                    bmr = _extract_missing_roots(bfi, self.logs)
                    scored.append((_split_descent_cost(bmr), bi, be, bv, bfi, bmr))
                scored.sort(key=lambda x: x[0])
                _, bi_pick, e, v, f_ideals, missing_roots = scored[0]
                backup_splits.pop(bi_pick)
                win_split = (-1, e, v, f_ideals, missing_roots)
                print(
                    f"[mnt4-126] COOP({self.n_workers}) using prefetched backup 5A split (0.00s wait, "
                    f"{len(missing_roots)} missing roots, max_q=2^{math.log2(max((r[1] for r in missing_roots), default=1)):.1f})",
                    file=sys.stderr, flush=True,
                )
                if not missing_roots:
                    pass
                else:
                    pending_roots = list(missing_roots)
                    idle_workers = set(self.alive)
                    _try_dispatch()
            else:
                # Phase 5A: all alive workers race Stage 5A with their configured max_p_bits
                for wi in sorted(self.alive):
                    wb = self.pbits_list[wi % len(self.pbits_list)]
                    self._send(wi, f"SPLIT {split_tok} {qx_s} {qy_s} {wb}")
                    busy_tok[wi] = split_tok

            def _commit_split(src_idx, e_val, v_val, fi_val, mroots, label):
                nonlocal win_split, pending_roots, grace_deadline
                win_split = (src_idx, e_val, v_val, fi_val, mroots)
                grace_deadline = None
                dt_5a = time.time() - t_5a
                print(
                    f"[mnt4-126] COOP({self.n_workers}) {label} in {dt_5a:.2f}s "
                    f"({len(mroots)} missing roots, max_q=2^{math.log2(max((r[1] for r in mroots), default=1)):.1f})",
                    file=sys.stderr, flush=True,
                )
                for wi in list(self.alive):
                    if busy_tok.get(wi) == split_tok:
                        self._send(wi, f"CANCEL {split_tok}")
                if mroots:
                    pending_roots = list(mroots)  # already sorted largest-first
                    _try_dispatch()

            while self.alive:
                if win_split is not None and not attempt_failed and all(r in self.logs for r in win_split[4]):
                    for wi in list(self.alive):
                        self._send(wi, f"CANCEL_PREFIX {att_pref}")
                    break
                if grace_deadline is not None and win_split is None:
                    rem_g = grace_deadline - time.time()
                    if rem_g <= 0.0:
                        scored = []
                        for bi, (be, bv, bfi) in enumerate(backup_splits):
                            bmr = _extract_missing_roots(bfi, self.logs)
                            scored.append((_split_descent_cost(bmr), bi, be, bv, bfi, bmr))
                        scored.sort(key=lambda x: x[0])
                        _, bi_pick, ge, gv, gfi, gmr = scored[0]
                        backup_splits.pop(bi_pick)
                        _commit_split(-1, ge, gv, gfi, gmr, "5A grace fallback")
                        continue
                    try:
                        idx, msg = self.msg_q.get(timeout=rem_g)
                    except queue.Empty:
                        continue
                else:
                    idx, msg = self.msg_q.get()
                if msg == "EOF":
                    self.alive.discard(idx)
                    old_tok = busy_tok.pop(idx, None)
                    idle_workers.discard(idx)
                    if spec_wi == idx:
                        spec_wi = None
                    if old_tok in tok_to_root:
                        rk_lost, _ = tok_to_root.pop(old_tok)
                        if rk_lost in inflight:
                            inflight[rk_lost] = [(w, t, bb) for w, t, bb in inflight[rk_lost] if t != old_tok]
                            if not inflight[rk_lost]:
                                inflight.pop(rk_lost, None)
                                if rk_lost not in self.logs:
                                    pending_roots.append(rk_lost)
                                    pending_roots.sort(key=lambda r: r[1], reverse=True)
                    _try_dispatch()
                    continue

                parts = msg.split(" ", 2)
                tag = parts[0]
                tok = parts[1] if len(parts) >= 2 else ""
                rest = parts[2] if len(parts) >= 3 else ""

                # Always ingest learned logs even if from a cancelled/late job
                if tag == "DESC_OK" and rest:
                    try:
                        entries = json.loads(rest)
                        newly = self._ingest_learned(entries, src_wi=idx)
                        for lrk in newly:
                            if lrk in inflight:
                                _complete_root(lrk)
                    except Exception:
                        pass

                # Check if this reply finishes the worker's currently tracked job
                if busy_tok.get(idx) == tok:
                    busy_tok.pop(idx, None)
                    idle_workers.add(idx)
                    if spec_wi == idx and tok == spec_tok:
                        spec_wi = None

                if not tok.startswith(att_pref):
                    continue

                if tag == "SPLIT_OK" and win_split is None and tok == split_tok:
                    data = json.loads(rest)
                    e = int(data["e"], 16)
                    v = data["v"]
                    f_ideals = [(tuple(rk), jp, exp) for rk, jp, exp in data["f_ideals"]]
                    missing_roots = _extract_missing_roots(f_ideals, self.logs)
                    max_q_hit = max((r[1] for r in missing_roots), default=0)
                    dt_5a = time.time() - t_5a
                    still_racing = any(busy_tok.get(w) == split_tok for w in self.alive)
                    if max_q_hit > (1 << 43) and dt_5a < 1.0 and still_racing:
                        # Park >43b split and give remaining GPUs up to 0.6s to find a cleaner <=43b split
                        if len(backup_splits) < 3:
                            backup_splits.append((e, v, f_ideals))
                        if grace_deadline is None:
                            grace_deadline = time.time() + 0.6
                            print(
                                f"[mnt4-126] COOP({self.n_workers}) parked 2^{math.log2(max_q_hit):.1f} split at {dt_5a:.2f}s (0.6s grace for <=43b)",
                                file=sys.stderr, flush=True,
                            )
                        continue
                    _commit_split(idx, e, v, f_ideals, missing_roots, f"5A hit by worker {idx}")
                    if not missing_roots:
                        break

                elif tag == "SPLIT_OK" and (win_split is not None or tok == spec_tok):
                    # Save late/speculative split for zero-wait retry if current attempt fails
                    try:
                        data = json.loads(rest)
                        be = int(data["e"], 16)
                        bv = data["v"]
                        bfi = [(tuple(rk), jp, exp) for rk, jp, exp in data["f_ideals"]]
                        if len(backup_splits) < 3:
                            backup_splits.append((be, bv, bfi))
                    except Exception:
                        pass
                    _try_dispatch()

                elif tag == "SPLIT_CANCELLED":
                    _try_dispatch()

                elif tag in ("DESC_OK", "DESC_CANCELLED", "DESC_ERR"):
                    info = tok_to_root.pop(tok, None)
                    if info is not None:
                        rk_done, was_big = info
                        if rk_done in inflight:
                            inflight[rk_done] = [(w, t, bb) for w, t, bb in inflight[rk_done] if t != tok]
                            if not inflight[rk_done]:
                                inflight.pop(rk_done, None)
                        if rk_done in self.logs:
                            _complete_root(rk_done)
                        elif tag == "DESC_ERR":
                            fm = root_failed_modes.setdefault(rk_done, set())
                            fm.add(was_big)
                            print(
                                f"[mnt4-126] COOP worker {idx} root err (q=2^{math.log2(rk_done[1]):.1f}, big={int(was_big)}): {rest}",
                                file=sys.stderr, flush=True,
                            )
                            if rk_done not in inflight:
                                if len(fm) < 2:
                                    pending_roots.append(rk_done)
                                    pending_roots.sort(key=lambda r: r[1], reverse=True)
                                else:
                                    attempt_failed = True
                    if attempt_failed:
                        print(
                            f"[mnt4-126] COOP({self.n_workers}) root failed on attempt #{attempt}; retrying fresh 5A split...",
                            file=sys.stderr, flush=True,
                        )
                        for wi in list(self.alive):
                            self._send(wi, f"CANCEL_PREFIX {att_pref}")
                        break
                    if win_split is not None and all(r in self.logs for r in win_split[4]):
                        for wi in list(self.alive):
                            self._send(wi, f"CANCEL_PREFIX {att_pref}")
                        break
                    _try_dispatch()

                # Check completion after ingesting any learned logs
                if win_split is not None and not attempt_failed and all(r in self.logs for r in win_split[4]):
                    for wi in list(self.alive):
                        self._send(wi, f"CANCEL_PREFIX {att_pref}")
                    break

            if win_split is not None and not attempt_failed and all(r in self.logs for r in win_split[4]):
                _, e, v, f_ideals, _ = win_split
                fl = sum(exp * W4_POW[jp] * self.logs[rk] for rk, jp, exp in f_ideals) % R
                s2, s6 = sm_lf_26_deg3(v)
                lp1 = (fl + s2 * self.sm_w2 + s6 * self.sm_w6) % R
                d = ((lp1 * self.inv_lg_gamma) - e) % R
                assert ec_mul(d, (GX, GY)) == Q, "recovered d failed d*G == Q!"
                print(
                    f"[mnt4-126] COOP({self.n_workers}) target #{rid} solved in {time.time() - t0:.2f}s (attempt #{attempt})",
                    file=sys.stderr, flush=True,
                )
                return d

        raise RuntimeError(f"all COOP workers exited without solving target #{rid}")

    def close(self):
        for p in self.procs:
            try:
                if p.stdin:
                    p.stdin.close()
            except Exception:
                pass
            if p.poll() is None:
                p.terminate()
        for p in self.procs:
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()


def _run_coop_serve(a):
    coord = _CoopCoordinator(a)
    try:
        coord.start()
        print("ready", flush=True)
        for line in sys.stdin:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            try:
                qx, qy = int(parts[0], 16), int(parts[1], 16)
                if (qy * qy - (qx**3 + A * qx + B)) % P != 0:
                    print("ERR Q not on MNT4-126", flush=True)
                    continue
                d = coord.solve(parts[0], parts[1])
                print(f"{d:032x}", flush=True)
            except Exception as ex:
                print(f"ERR {ex}", flush=True)
    finally:
        coord.close()


def _run_coop_solve(a):
    coord = _CoopCoordinator(a)
    try:
        coord.start()
        d = coord.solve(a.qx, a.qy)
        print(f"{d:032x}", flush=True)
    finally:
        coord.close()


def _run_portfolio_solve(a):
    t0 = time.time()
    qx, qy = int(a.qx, 16), int(a.qy, 16)
    Q = (qx, qy)
    assert (qy * qy - (qx**3 + A * qx + B)) % P == 0, "Q not on MNT4-126"
    n_workers = max(1, int(a.portfolio))
    total_cpus = a.threads if a.threads else _effective_cpus()
    per_thr = max(1, total_cpus // n_workers)
    gpus = _parse_gpus(a.gpus)
    pbits_list = _parse_max_p_bits(a.max_p_bits)
    affinities = _plan_worker_affinities(n_workers, gpus, no_smt=a.no_smt)
    procs = []
    res_q = queue.Queue()

    for wi in range(n_workers):
        env = os.environ.copy()
        w_aff = affinities[wi]
        w_thr = _worker_threads(a, per_thr, w_aff)
        env["MNT4_THREADS"] = str(w_thr)
        if w_aff:
            env["MNT4_CPU_AFFINITY"] = ",".join(str(c) for c in w_aff)
        if gpus and (a.gpus or "CUDA_VISIBLE_DEVICES" not in os.environ):
            env["CUDA_VISIBLE_DEVICES"] = gpus[wi % len(gpus)]
        wb = pbits_list[wi % len(pbits_list)]
        cmd = _worker_base_cmd(a, "solve", w_thr, wb) + [a.qx, a.qy]
        p = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=sys.stderr, text=True, env=env, bufsize=1,
        )
        procs.append(p)

        def _reader(proc, idx):
            try:
                for line in proc.stdout:
                    s = line.strip()
                    if len(s) == 32:
                        try:
                            d = int(s, 16)
                            res_q.put((idx, d))
                            return
                        except ValueError:
                            pass
            finally:
                res_q.put((idx, None))

        threading.Thread(target=_reader, args=(p, wi), daemon=True).start()

    winner_d = None
    winner_i = -1
    finished = 0
    try:
        while finished < n_workers:
            idx, d = res_q.get()
            if d is None:
                finished += 1
                continue
            if ec_mul(d, (GX, GY)) == Q:
                winner_d = d
                winner_i = idx
                break
            finished += 1
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()

    if winner_d is None:
        raise RuntimeError("all portfolio workers exited without a valid solution")
    print(
        f"[mnt4-126] PORTFOLIO({n_workers}) SOLVED by worker {winner_i} in {time.time() - t0:.2f}s: d={winner_d:032x}",
        file=sys.stderr, flush=True,
    )
    print(f"{winner_d:032x}", flush=True)


def _serve_worker_protocol(a):
    logs, sm_w2, sm_w6 = load_table(a.table)
    lib = load_sieve_lib(use_metal=a.metal)
    _sync_known_primes_c(lib, logs)
    T_pair = find_twist_point()
    gamma = tate_pairing((GX, GY), T_pair)
    lg_gamma = _get_log_gamma(gamma, logs, sm_w2, sm_w6, lib, a.table, max_p_bits=a.max_p_bits)
    if hasattr(lib, "mnt4_warmup"):
        lib.mnt4_warmup()

    req_q = queue.Queue()
    cancel_lock = threading.Lock()
    cancel_events = {}

    def _stdin_reader():
        for line in sys.stdin:
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == "CANCEL" and len(parts) >= 2:
                rid = parts[1]
                with cancel_lock:
                    ev = cancel_events.get(rid)
                    if ev is not None:
                        ev.set()
            elif parts[0] == "REQ" and len(parts) >= 4:
                rid, qx_s, qy_s = parts[1], parts[2], parts[3]
                ev = threading.Event()
                with cancel_lock:
                    cancel_events[rid] = ev
                req_q.put((rid, qx_s, qy_s, ev))
        with cancel_lock:
            for ev in cancel_events.values():
                ev.set()
        req_q.put(None)

    threading.Thread(target=_stdin_reader, daemon=True).start()
    print("ready", flush=True)

    while True:
        item = req_q.get()
        if item is None:
            break
        rid, qx_s, qy_s, ev = item
        if ev.is_set():
            print(f"CANCELLED {rid}", flush=True)
            with cancel_lock:
                cancel_events.pop(rid, None)
            continue
        try:
            qx, qy = int(qx_s, 16), int(qy_s, 16)
            Q = (qx, qy)
            if (qy * qy - (qx**3 + A * qx + B)) % P != 0:
                print(f"ERR {rid} Q not on MNT4-126", flush=True)
                with cancel_lock:
                    cancel_events.pop(rid, None)
                continue
        except ValueError:
            print(f"ERR {rid} invalid hex target", flush=True)
            with cancel_lock:
                cancel_events.pop(rid, None)
            continue
        tau = tate_pairing(Q, T_pair)
        try:
            e1, lp1 = log_in_gt(
                tau, gamma, logs, sm_w2, sm_w6, lib,
                max_p_bits=a.max_p_bits, use_metal=a.metal_5a,
                split_candidates=a.split_candidates, cancel_ev=ev,
                root_budget_sec=a.root_budget,
            )
            d = ((lp1 * pow(lg_gamma, -1, R)) - e1) % R
            if ec_mul(d, (GX, GY)) != Q:
                raise RuntimeError("recovered d failed d*G == Q!")
            print(f"OK {rid} {d:032x}", flush=True)
        except Exception as ex:
            if str(ex) == "cancelled" or ev.is_set():
                print(f"CANCELLED {rid}", flush=True)
            else:
                print(f"ERR {rid} {ex}", flush=True)
        finally:
            with cancel_lock:
                cancel_events.pop(rid, None)


def _run_portfolio_serve(a):
    n_workers = max(1, int(a.portfolio))
    total_cpus = a.threads if a.threads else _effective_cpus()
    per_thr = max(1, total_cpus // n_workers)
    gpus = _parse_gpus(a.gpus)
    pbits_list = _parse_max_p_bits(a.max_p_bits)
    affinities = _plan_worker_affinities(n_workers, gpus, no_smt=a.no_smt)
    procs = []
    ready_q = queue.Queue()
    msg_q = queue.Queue()

    for wi in range(n_workers):
        env = os.environ.copy()
        w_aff = affinities[wi]
        w_thr = _worker_threads(a, per_thr, w_aff)
        env["MNT4_THREADS"] = str(w_thr)
        if w_aff:
            env["MNT4_CPU_AFFINITY"] = ",".join(str(c) for c in w_aff)
        if gpus and (a.gpus or "CUDA_VISIBLE_DEVICES" not in os.environ):
            env["CUDA_VISIBLE_DEVICES"] = gpus[wi % len(gpus)]
        wb = pbits_list[wi % len(pbits_list)]
        cmd = _worker_base_cmd(a, "serve", w_thr, wb) + ["--worker-protocol"]
        p = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr,
            text=True, env=env, bufsize=1,
        )
        procs.append(p)

        def _reader(proc, idx):
            try:
                for line in proc.stdout:
                    s = line.strip()
                    if not s:
                        continue
                    if s == "ready":
                        ready_q.put(idx)
                    else:
                        msg_q.put((idx, s))
            finally:
                msg_q.put((idx, "EOF"))

        threading.Thread(target=_reader, args=(p, wi), daemon=True).start()

    try:
        for _ in range(n_workers):
            ready_q.get()
        print(
            f"[mnt4-126] PORTFOLIO({n_workers}) serve ready (gpus={gpus or ['cpu']}, threads/worker={per_thr}, max_p_bits={[pbits_list[i % len(pbits_list)] for i in range(n_workers)]})",
            file=sys.stderr, flush=True,
        )
        print("ready", flush=True)

        req_seq = 0
        for line in sys.stdin:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            qx_s, qy_s = parts[0], parts[1]
            try:
                qx, qy = int(qx_s, 16), int(qy_s, 16)
                Q = (qx, qy)
                if (qy * qy - (qx**3 + A * qx + B)) % P != 0:
                    print("ERR Q not on MNT4-126", flush=True)
                    continue
            except ValueError:
                print("ERR invalid hex target", flush=True)
                continue
            req_seq += 1
            rid = str(req_seq)
            t0 = time.time()
            for p in procs:
                if p.poll() is None:
                    p.stdin.write(f"REQ {rid} {qx_s} {qy_s}\n")
                    p.stdin.flush()

            winner_d = None
            winner_i = -1
            done_workers = set()
            while len(done_workers) < n_workers:
                idx, msg = msg_q.get()
                toks = msg.split()
                if not toks:
                    continue
                if toks[0] == "EOF":
                    done_workers.add(idx)
                    continue
                if len(toks) >= 2 and toks[1] != rid:
                    continue
                if toks[0] == "OK" and len(toks) >= 3:
                    d = int(toks[2], 16)
                    if winner_d is None and ec_mul(d, (GX, GY)) == Q:
                        winner_d = d
                        winner_i = idx
                        print(
                            f"[mnt4-126] PORTFOLIO({n_workers}) target #{rid} solved by worker {winner_i} in {time.time() - t0:.2f}s",
                            file=sys.stderr, flush=True,
                        )
                        print(f"{winner_d:032x}", flush=True)
                        for j, p in enumerate(procs):
                            if j != winner_i and p.poll() is None:
                                p.stdin.write(f"CANCEL {rid}\n")
                                p.stdin.flush()
                        break
                    done_workers.add(idx)
                elif toks[0] in ("CANCELLED", "ERR"):
                    done_workers.add(idx)
            if winner_d is None:
                raise RuntimeError(f"all portfolio workers failed on target #{rid}")
    finally:
        for p in procs:
            try:
                if p.stdin:
                    p.stdin.close()
            except Exception:
                pass
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()


def _add_solver_args(p, include_worker_proto=False):
    p.add_argument("--table", type=Path, default=ROOT / "runner" / "tables" / "mnt4_126_fb_logs.bin")
    p.add_argument("--max-p-bits", type=str, default="41", help="Stage-5A max ideal bits (int or comma-separated per-worker list)")
    p.add_argument("--threads", type=int, default=None, help="Cap CPU threads for this solver")
    p.add_argument("--portfolio", type=int, default=1, help="Run N parallel independent-seed workers and take first solution")
    p.add_argument("--coop", action="store_true", help="Cooperative multi-GPU mode: all N workers race Stage 5A, then fan out Stage 5B roots + straggler hedging across all N GPUs")
    p.add_argument("--gpus", type=str, default=None, help="Comma-separated CUDA GPU IDs for portfolio workers (e.g. 0,1,2,3)")
    p.add_argument("--no-smt", action="store_true", help="Portfolio mode only: pin workers to physical cores (disable SMT siblings)")
    p.add_argument("--root-budget", type=float, default=14.0, help="Per-root Stage-5B timeout in seconds (default 14.0)")
    if include_worker_proto:
        p.add_argument("--worker-protocol", action="store_true", help=argparse.SUPPRESS)
        p.add_argument("--coop-worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--metal", action="store_true", help="Enable Apple Metal GPU Stage 5B 4D sieve")
    p.add_argument("--metal-5a", action="store_true", help="Also enable Metal/CUDA GPU Stage 5A pre-filter")
    p.add_argument("--split-candidates", type=int, default=None, help="Best-of-K Stage 5A splits to evaluate")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p0 = sub.add_parser("selftest")
    p0.add_argument("--table", type=Path, default=ROOT / "runner" / "tables" / "mnt4_126_fb_logs.bin")
    p1 = sub.add_parser("solve")
    p1.add_argument("qx")
    p1.add_argument("qy")
    _add_solver_args(p1)
    p2 = sub.add_parser("serve")
    _add_solver_args(p2, include_worker_proto=True)
    a = ap.parse_args()

    if a.cmd == "selftest":
        T_pair = find_twist_point()
        g1 = tate_pairing((GX, GY), T_pair)
        k = 0x123456789ABCDEF123456789ABCDE
        gk = tate_pairing(ec_mul(k, (GX, GY)), T_pair)
        assert fp4_pow(g1, k) == gk, "Tate pairing bilinearity failed!"
        print("[PASS] Tate pairing bilinearity in G_T <= F_{p^4}^* verified")
        return

    _apply_cpu_affinity()
    if a.threads:
        os.environ["MNT4_THREADS"] = str(a.threads)

    if a.cmd == "serve":
        if a.portfolio > 1:
            if a.coop:
                _run_coop_serve(a)
            else:
                _run_portfolio_serve(a)
            return
        a.max_p_bits = _parse_max_p_bits(a.max_p_bits)[0]
        if a.coop_worker:
            _coop_worker_protocol(a)
            return
        if a.worker_protocol:
            _serve_worker_protocol(a)
            return
        logs, sm_w2, sm_w6 = load_table(a.table)
        lib = load_sieve_lib(use_metal=a.metal)
        _sync_known_primes_c(lib, logs)
        T_pair = find_twist_point()
        gamma = tate_pairing((GX, GY), T_pair)
        lg_gamma = _get_log_gamma(gamma, logs, sm_w2, sm_w6, lib, a.table, max_p_bits=a.max_p_bits)
        if hasattr(lib, "mnt4_warmup"):
            lib.mnt4_warmup()
        print("ready", flush=True)
        for line in sys.stdin:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            try:
                qx, qy = int(parts[0], 16), int(parts[1], 16)
                Q = (qx, qy)
                if (qy * qy - (qx**3 + A * qx + B)) % P != 0:
                    print("ERR Q not on MNT4-126", flush=True)
                    continue
                tau = tate_pairing(Q, T_pair)
                e1, lp1 = log_in_gt(
                    tau, gamma, logs, sm_w2, sm_w6, lib,
                    max_p_bits=a.max_p_bits, use_metal=a.metal_5a, split_candidates=a.split_candidates,
                    root_budget_sec=a.root_budget,
                )
                d = ((lp1 * pow(lg_gamma, -1, R)) - e1) % R
                if ec_mul(d, (GX, GY)) != Q:
                    print("ERR recovered d failed d*G == Q!", flush=True)
                    continue
                print(f"{d:032x}", flush=True)
            except Exception as ex:
                print(f"ERR {ex}", flush=True)
        return

    if a.portfolio > 1:
        if a.coop:
            _run_coop_solve(a)
        else:
            _run_portfolio_solve(a)
        return

    a.max_p_bits = _parse_max_p_bits(a.max_p_bits)[0]
    t0 = time.time()
    d = solve_target(
        int(a.qx, 16), int(a.qy, 16), a.table,
        max_p_bits=a.max_p_bits, use_metal=a.metal, use_metal_5a=a.metal_5a,
        split_candidates=a.split_candidates,
    )
    print(f"[mnt4-126] SOLVED in {time.time() - t0:.2f}s: d={d:032x}", file=sys.stderr)
    print(f"{d:032x}")


if __name__ == "__main__":
    main()
