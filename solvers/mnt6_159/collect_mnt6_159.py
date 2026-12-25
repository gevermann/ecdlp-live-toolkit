#!/usr/bin/env python3
"""Clean-room MIT 6D special-Q lattice reduction, relation collector, C_6 orbit folder,
and Phi_6 matrix exporter for MNT6-159 SexTNFS (K_{3,7} + PURE Phi_8 Z^4 + 1).

Connects:
  mnt6_159_algebra.py  ->  6x6 LLL special-Q lattice  ->  pure-Python 6D line sieve
                       ->  side-specific (N_g, N_f) factorization + C_6 folding (j in 0..2)
                       ->  .phi6 text matrix for solvers/bwc_gfr (Phi6CsrMatrix::load_phi6_text)
                       ->  3 separate dense Pi_6 SM projections mod R (checked, not int32 .phi6)

Zero external dependencies (pure Python 3.9+ stdlib).
Note: For high-throughput GPU sieving, use solvers/mnt6_159/sieve6d_sq_159.cu directly.
"""
import argparse
from fractions import Fraction
import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import mnt6_159_algebra as alg


# ---------------- Exact integer 6x6 LLL (zero external deps) ----------------
def _dot_frac(u, v):
    return sum(a * b for a, b in zip(u, v))


def lll_reduce(basis, delta=Fraction(3, 4)):
    """Exact-arithmetic LLL lattice basis reduction (returns list of integer row vectors)."""
    if not isinstance(delta, Fraction):
        raise TypeError("delta must be a Fraction to preserve exact arithmetic")
    if not (Fraction(1, 4) < delta < Fraction(1, 1)):
        raise ValueError("delta must satisfy 1/4 < delta < 1")
    n = len(basis)
    b = [list(map(int, row)) for row in basis]
    if n <= 1:
        return b

    def gram_schmidt():
        bstar = []
        mu = [[Fraction(0)] * n for _ in range(n)]
        B = []
        for i in range(n):
            v = [Fraction(x) for x in b[i]]
            for j in range(i):
                if B[j] == 0:
                    mu[i][j] = Fraction(0)
                else:
                    mu[i][j] = _dot_frac(v, bstar[j]) / B[j]
                    v = [v[k] - mu[i][j] * bstar[j][k] for k in range(len(v))]
            bstar.append(v)
            B.append(_dot_frac(v, v))
        return mu, B

    mu, B = gram_schmidt()
    k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            if abs(mu[k][j]) > Fraction(1, 2):
                q = round(mu[k][j])
                b[k] = [b[k][m] - q * b[j][m] for m in range(len(b[k]))]
                mu, B = gram_schmidt()
        if B[k] >= (delta - mu[k][k - 1] ** 2) * B[k - 1]:
            k += 1
        else:
            b[k], b[k - 1] = b[k - 1], b[k]
            mu, B = gram_schmidt()
            k = max(k - 1, 1)
    return b


def build_special_q_lattice_6d(q, wq, rq):
    """Build exact LLL-reduced 6x6 basis V for ideal Q = (q, w - wq, Z - rq) in Z^6.

    Each row v = (a0, a1, a2, b0, b1, b2) satisfies:
      (a0 + a1*wq + a2*wq^2) + (b0 + b1*wq + b2*wq^2)*rq == 0 (mod q),
    and |det(V)| == q.
    """
    if q < 2 or not _is_prime(q):
        raise ValueError("q must be a prime >= 2")
    wq %= q
    rq %= q
    w2 = (wq * wq) % q
    coeffs = [1, wq, w2, rq, (rq * wq) % q, (rq * w2) % q]
    rows = [[q, 0, 0, 0, 0, 0]]
    for i in range(1, 6):
        row = [0] * 6
        row[0] = (-coeffs[i]) % q
        row[i] = 1
        rows.append(row)
    return lll_reduce(rows)


def det_int(mat):
    """Exact integer determinant via Fraction Gaussian elimination."""
    n = len(mat)
    if any(len(row) != n for row in mat):
        raise ValueError("det_int requires a square matrix")
    A = [[Fraction(x) for x in row] for row in mat]
    sign = 1
    det = Fraction(1)
    for i in range(n):
        piv = None
        for r in range(i, n):
            if A[r][i] != 0:
                piv = r
                break
        if piv is None:
            return 0
        if piv != i:
            A[i], A[piv] = A[piv], A[i]
            sign = -sign
        det *= A[i][i]
        pv = A[i][i]
        for r in range(i + 1, n):
            if A[r][i] != 0:
                fac = A[r][i] / pv
                for c in range(i + 1, n):
                    A[r][c] -= fac * A[i][c]
    out = sign * det
    if out.denominator != 1:
        raise RuntimeError("det_int produced non-integer determinant")
    return int(out.numerator)


def _is_prime(n):
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _primes_upto(lim):
    if lim < 2:
        return []
    return [p for p in range(2, lim + 1) if _is_prime(p)]


def _eval_vec_mod(vec, wl, rl, ell):
    w = wl % ell
    w2 = (w * w) % ell
    r = rl % ell
    av = (vec[0] + vec[1] * w + vec[2] * w2) % ell
    bv = (vec[3] + vec[4] * w + vec[5] * w2) % ell
    return (av + bv * r) % ell


def ideal_to_proj6d(V, ell, wl, rl):
    """Convert ideal (ell, w=wl, Z=rl) to projective descriptor under reduced lattice V.

    Returns (ell, s0..s4, lg) where c0 == sum_{i=0..4} s[i] * c_{i+1} (mod ell),
    or None if A[0] % ell == 0 (projective in c0 direction).
    """
    A = [_eval_vec_mod(V[i], wl, rl, ell) for i in range(6)]
    if A[0] == 0:
        return None
    inv0 = pow(A[0], -1, ell)
    s = [((-A[i] * inv0) % ell) for i in range(1, 6)]
    lg = max(1, int(round(math.log2(ell))))
    return (ell, s, lg)


def build_split_ideals(lim_g, lim_f, poly="phi8"):
    """Build degree-1 split prime ideal lists (ell, wl, rl) for K_g and K_f (`phi8` or `mp2d14`)."""
    if poly not in ("phi8", "mp2d14"):
        raise ValueError(f"unsupported poly: {poly}")
    k_g = alg.M_PARAM if poly == "phi8" else alg.K_D14
    ig, inf = [], []
    for ell in _primes_upto(max(lim_g, lim_f)):
        ws = [w for w in range(ell) if (w * w * w + w * w - 2 * w - 1) % ell == 0]
        if not ws:
            continue
        if ell <= lim_g:
            rs_g = [r for r in range(ell) if (r * r - k_g) % ell == 0]
            for wl in ws:
                for rl in rs_g:
                    ig.append((ell, wl, rl))
        if ell <= lim_f:
            if poly == "phi8":
                rs_f = [r for r in range(ell) if (r ** 4 + 1) % ell == 0]
            else:
                rs_f = [r for r in range(ell) if (alg.D14_F_A * r ** 4 + alg.D14_F_B * r ** 2 + alg.D14_F_E) % ell == 0]
            for wl in ws:
                for rl in rs_f:
                    inf.append((ell, wl, rl))
    return ig, inf


# ---------------- Exact norm factorization into canonical C_6 orbits ----------------
def _trial_factor(n, fb_primes, fb_set=None):
    """Factor |n| using sorted ascending fb_primes; returns (factors_dict, leftover)."""
    n = abs(int(n))
    if n == 0:
        return {}, 0
    if fb_set is None:
        fb_set = set(fb_primes)
    facs = {}
    for p in fb_primes:
        if p * p > n:
            break
        if n % p == 0:
            e = 0
            while n % p == 0:
                n //= p
                e += 1
            facs[p] = e
    if n == 1:
        return facs, 1
    if n in fb_set:
        facs[n] = facs.get(n, 0) + 1
        return facs, 1
    return facs, n


def _fp_poly_trim(p, mod):
    p = [c % mod for c in p]
    while len(p) > 0 and p[-1] == 0:
        p.pop()
    return p


def _fp_poly_mul(a, b, mod):
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca == 0:
            continue
        for j, cb in enumerate(b):
            out[i + j] = (out[i + j] + ca * cb) % mod
    return _fp_poly_trim(out, mod)


def _fp_poly_mod(a, b, mod):
    a = _fp_poly_trim(a, mod)
    b = _fp_poly_trim(b, mod)
    if not b:
        raise ZeroDivisionError("poly mod by zero")
    inv_lc = pow(b[-1], -1, mod)
    while len(a) >= len(b):
        fac = (a[-1] * inv_lc) % mod
        shift = len(a) - len(b)
        for i, cb in enumerate(b):
            a[shift + i] = (a[shift + i] - fac * cb) % mod
        a = _fp_poly_trim(a, mod)
    return a


def _fp_poly_gcd(a, b, mod):
    a = _fp_poly_trim(a, mod)
    b = _fp_poly_trim(b, mod)
    while b:
        a, b = b, _fp_poly_mod(a, b, mod)
    if a:
        inv_lc = pow(a[-1], -1, mod)
        a = [(c * inv_lc) % mod for c in a]
    return a


def _fp_poly_powmod(base, exp, mod_poly, mod):
    res = [1]
    b = _fp_poly_mod(base, mod_poly, mod)
    while exp > 0:
        if exp & 1:
            res = _fp_poly_mod(_fp_poly_mul(res, b, mod), mod_poly, mod)
        b = _fp_poly_mod(_fp_poly_mul(b, b, mod), mod_poly, mod)
        exp >>= 1
    return res


def _fp_roots(coeffs, ell):
    """Find all distinct roots in F_ell of polynomial (ascending coeffs) in O(deg^2 log ell)."""
    f = _fp_poly_trim(coeffs, ell)
    if not f:
        return []
    if len(f) == 1:
        return []
    if ell == 2:
        return [x for x in (0, 1) if sum(c * pow(x, i, 2) for i, c in enumerate(f)) % 2 == 0]
    # Monic
    inv_lc = pow(f[-1], -1, ell)
    f = [(c * inv_lc) % ell for c in f]
    # g = gcd(f(x), x^ell - x)
    x_ell = _fp_poly_powmod([0, 1], ell, f, ell)
    while len(x_ell) < 2:
        x_ell.append(0)
    x_ell[1] = (x_ell[1] - 1) % ell
    g = _fp_poly_gcd(f, x_ell, ell)
    roots = []
    if g and g[0] == 0:
        roots.append(0)
        g = g[1:]
    stack = [g] if g and len(g) > 1 else []
    a = 1
    while stack:
        h = stack.pop()
        if len(h) <= 1:
            continue
        if len(h) == 2:
            roots.append((-h[0]) % ell)
            continue
        # Deterministic Cantor-Zassenhaus split: gcd(h, (x + a)^((ell-1)/2) - 1)
        for _ in range(128):
            t = _fp_poly_powmod([a % ell, 1], (ell - 1) // 2, h, ell)
            if not t:
                t = [ell - 1]
            else:
                t[0] = (t[0] - 1) % ell
            d = _fp_poly_gcd(h, t, ell)
            a += 1
            if 1 < len(d) < len(h):
                # Compute h / d exactly
                rem = list(h)
                quot = [0] * (len(h) - len(d) + 1)
                for shift in range(len(h) - len(d), -1, -1):
                    fac = rem[shift + len(d) - 1] % ell
                    quot[shift] = fac
                    for i, cd in enumerate(d):
                        rem[shift + i] = (rem[shift + i] - fac * cd) % ell
                stack.append(d)
                stack.append(_fp_poly_trim(quot, ell))
                break
        else:
            raise RuntimeError(f"Cantor-Zassenhaus failed to split poly mod {ell}")
    return sorted(set(roots))


def _hensel_lift_root(coeffs, r0, ell, target_exp):
    """Hensel-lift a simple root r0 mod ell of poly coeffs (ascending) to mod ell^target_exp."""
    if target_exp <= 1:
        return r0 % ell
    dcoeffs = [i * coeffs[i] for i in range(1, len(coeffs))]
    df0 = sum(c * pow(r0, i, ell) for i, c in enumerate(dcoeffs)) % ell
    if df0 == 0:
        return None
    x = r0 % ell
    cur_exp = 1
    while cur_exp < target_exp:
        nxt_exp = min(target_exp, cur_exp * 2)
        nxt_mod = ell ** nxt_exp
        fx = 0
        px = 1
        for c in coeffs:
            fx = (fx + c * px) % nxt_mod
            px = (px * x) % nxt_mod
        dfx = 0
        px = 1
        for c in dcoeffs:
            dfx = (dfx + c * px) % nxt_mod
            px = (px * x) % nxt_mod
        inv_dfx = pow(dfx, -1, nxt_mod)
        x = (x - fx * inv_dfx) % nxt_mod
        cur_exp = nxt_exp
    return x


def _padic_val(val, ell, cap):
    if val == 0:
        return cap
    v = 0
    while v < cap and val % ell == 0:
        val //= ell
        v += 1
    return v


def _match_dividing_ideal(side, ell, a, b, val_exp, poly="phi8", root_cache=None):
    """Find degree-1 prime ideal(s) (ell, wl, rl, mult) dividing a + bZ mod ell.

    Uses F_ell root finding for simple cases and exact p-adic Hensel lifting when
    val_exp >= 2 with multiple distinct degree-1 ideals (e.g., P_1^2 * P_2) or K_3
    ideal factors dividing (a, b) on f-side (e.g., Mp2d14 split2_quad2_fixed).
    """
    if poly not in ("phi8", "mp2d14"):
        raise ValueError(f"unsupported poly: {poly}")
    if val_exp <= 0:
        return []
    k_g = alg.M_PARAM if poly == "phi8" else alg.K_D14
    cache_key = (poly, side, ell)
    cached = root_cache.get(cache_key) if root_cache is not None else None
    if cached is not None:
        ws, rs = cached
    else:
        ws = _fp_roots([-1, -2, 1, 1], ell)
        if side == 0:
            rs = _fp_roots([-k_g, 0, 1], ell)
        elif poly == "phi8":
            rs = _fp_roots([1, 0, 0, 0, 1], ell)
        else:
            rs = _fp_roots([alg.D14_F_E, 0, alg.D14_F_B, 0, alg.D14_F_A], ell)
        if root_cache is not None:
            root_cache[cache_key] = (ws, rs)
    if not ws or not rs:
        return None
    ab = (a[0], a[1], a[2], b[0], b[1], b[2])
    hits = []
    for wl in ws:
        for rl in rs:
            if _eval_vec_mod(ab, wl, rl, ell) == 0:
                hits.append((wl, rl))
    if not hits:
        return None
    if len(hits) == 1:
        return [(hits[0][0], hits[0][1], val_exp)]
    if len(hits) == val_exp and val_exp <= 2:
        return [(wl, rl, 1) for wl, rl in hits]

    # Ramified primes are always free; do not attempt simple-root Hensel lifting on them.
    if ell == 2 or ell == 7 or (side == 0 and (k_g % ell) == 0) or (poly == "mp2d14" and side == 1 and ell == 5):
        return None

    w_poly = [-1, -2, 1, 1]
    if side == 0:
        z_poly = [-k_g, 0, 1]
    elif poly == "phi8":
        z_poly = [1, 0, 0, 0, 1]
    else:
        z_poly = [alg.D14_F_E, 0, alg.D14_F_B, 0, alg.D14_F_A]

    target_exp = val_exp + 1
    mod_e = ell ** target_exp
    by_w = {}
    for wl, rl in hits:
        by_w.setdefault(wl, []).append(rl)

    out = []
    total_accounted = 0
    for wl, rls in by_w.items():
        W = _hensel_lift_root(w_poly, wl, ell, target_exp)
        if W is None:
            return None
        aW = (a[0] + a[1] * W + a[2] * W * W) % mod_e
        bW = (b[0] + b[1] * W + b[2] * W * W) % mod_e
        # On Mp2d14 split2_quad2_fixed (len(rs)==2), a K_3 ideal (ell, w-wl)^t dividing (a,b)
        # contributes 2*t to v_ell(N_f) from its free degree-2 quadratic factor.
        if side == 1 and poly == "mp2d14" and len(rs) == 2:
            tw = min(_padic_val(aW, ell, target_exp), _padic_val(bW, ell, target_exp))
            total_accounted += 2 * tw
        for rl in rls:
            Rl = _hensel_lift_root(z_poly, rl, ell, target_exp)
            if Rl is None:
                return None
            vp = _padic_val((aW + bW * Rl) % mod_e, ell, target_exp)
            if vp > 0:
                out.append((wl, rl, vp))
                total_accounted += vp
    if total_accounted != val_exp:
        return None
    return out


def _canon_ab(ab):
    """Canonicalize projective sign so the first nonzero coordinate of ab is positive."""
    for x in ab:
        if x != 0:
            return ab if x > 0 else tuple(-y for y in ab)
    return ab


def _is_canonical_slice(slc):
    """Return True iff slc is (0,0,0,0) or its first nonzero coordinate is positive."""
    for x in slc:
        if x != 0:
            return x > 0
    return True


def _norm_score_penalty(ab, poly="phi8"):
    """Integer floor(log2(|N_g| * |N_f|)) penalty matching mnt6_159_sieve6d.h ranking.

    Note: for `mp2d14`, `eval_norms_d14` includes the constant factor `196^3` (+22.8b),
    so scores are comparable within a polynomial choice rather than across `phi8` vs `mp2d14`.
    """
    eval_fn = alg.eval_norms if poly == "phi8" else alg.eval_norms_d14
    ng, nf = eval_fn(ab[0:3], ab[3:6])
    prod = abs(ng) * abs(nf)
    return prod.bit_length() - 1 if prod > 1 else 0


def sieve_sq_candidates(V, pg_proj, pf_proj, slices, H0, H1, thresh_g, thresh_f, max_out, poly="phi8"):
    """Pure-Python 6D special-Q line sieve matching mnt6_159_sieve6d.h."""
    if H0 <= 0 or H1 <= 0 or max_out <= 0:
        return []
    for label, plist in (("pg_proj", pg_proj), ("pf_proj", pf_proj)):
        for ell, s, _ in plist:
            if ell < 1 or ell > 0x7fffffff:
                raise ValueError(f"{label} prime out of range: {ell}")
            if len(s) != 5:
                raise ValueError(f"{label} descriptor must have 5 strides")
    if thresh_f > 0 and not pf_proj:
        return []

    L0 = 2 * H0
    out = []
    seen = set()
    for c2, c3, c4, c5 in slices:
        all0 = (c2 == 0 and c3 == 0 and c4 == 0 and c5 == 0)
        c1_start = 0 if all0 else -H1
        base_s = [
            c2 * V[2][j] + c3 * V[3][j] + c4 * V[4][j] + c5 * V[5][j]
            for j in range(6)
        ]
        g2345 = math.gcd(abs(c2), abs(c3), abs(c4), abs(c5))
        s1_g = [s[0] % ell for ell, s, _ in pg_proj]
        s1_f = [s[0] % ell for ell, s, _ in pf_proj]
        idx_g = [
            (H0 + s[0] * c1_start + s[1] * c2 + s[2] * c3 + s[3] * c4 + s[4] * c5) % ell
            for ell, s, _ in pg_proj
        ]
        idx_f = [
            (H0 + s[0] * c1_start + s[1] * c2 + s[2] * c3 + s[3] * c4 + s[4] * c5) % ell
            for ell, s, _ in pf_proj
        ] if thresh_f > 0 else []

        for c1 in range(c1_start, H1):
            sg = [0] * L0
            for k, (ell, _s, lg) in enumerate(pg_proj):
                pos = idx_g[k]
                while pos < L0:
                    sg[pos] += lg
                    pos += ell
                nr = idx_g[k] + s1_g[k]
                if nr >= ell:
                    nr -= ell
                idx_g[k] = nr
            hit = any(v >= thresh_g for v in sg)
            sf = None
            if thresh_f > 0:
                if hit:
                    sf = [0] * L0
                    for k, (ell, _s, lg) in enumerate(pf_proj):
                        pos = idx_f[k]
                        while pos < L0:
                            sf[pos] += lg
                            pos += ell
                        nr = idx_f[k] + s1_f[k]
                        if nr >= ell:
                            nr -= ell
                        idx_f[k] = nr
                else:
                    for k, (ell, _s, _lg) in enumerate(pf_proj):
                        nr = idx_f[k] + s1_f[k]
                        if nr >= ell:
                            nr -= ell
                        idx_f[k] = nr
            if not hit:
                continue
            base1 = [base_s[j] + c1 * V[1][j] for j in range(6)]
            g12345 = math.gcd(abs(c1), g2345)
            for pos in range(L0):
                gv = sg[pos]
                if gv < thresh_g:
                    continue
                fv = sf[pos] if sf is not None else 0
                if thresh_f > 0 and fv < thresh_f:
                    continue
                c0 = pos - H0
                if all0 and c1 == 0 and c0 <= 0:
                    continue
                if math.gcd(abs(c0), g12345) != 1:
                    continue
                ab = tuple(base1[j] + c0 * V[0][j] for j in range(6))
                if ab[0] == 0 and ab[1] == 0 and ab[2] == 0:
                    continue
                if ab[3] == 0 and ab[4] == 0 and ab[5] == 0:
                    continue
                cab = _canon_ab(ab)
                if cab in seen:
                    continue
                seen.add(cab)
                score = gv + (fv if thresh_f > 0 else 0) - _norm_score_penalty(cab, poly=poly)
                out.append((score, cab))
    out.sort(key=lambda t: t[0], reverse=True)
    return [ab for _, ab in out[:max_out]]


def export_phi6_text(rows, ncols, out_path, comment="MNT6-159 Phi_6 folded matrix"):
    """Atomically export folded C_6 relations to .phi6 text format loaded by solvers/bwc_gfr Phi6CsrMatrix."""
    safe_comment = str(comment).replace("\r", " ").replace("\n", " ")
    nnz = sum(len(r) for r in rows)
    out_dir = os.path.dirname(os.path.abspath(out_path)) or "."
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".phi6_", dir=out_dir)
    try:
        with os.fdopen(fd, "w") as fp:
            fp.write(f"# {safe_comment}\n")
            fp.write(f"{len(rows)} {ncols} {nnz}\n")
            for r in rows:
                parts = [str(len(r))] + [f"{col}:{j}:{val}" for col, j, val in r]
                fp.write(" ".join(parts) + "\n")
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    return len(rows), ncols, nnz


def _validate_sm_rows(sm_rows, mod):
    if not isinstance(mod, int) or isinstance(mod, bool) or mod < 3 or (mod & 1) == 0:
        raise ValueError("mod must be an odd int >= 3")
    if not sm_rows:
        raise ValueError("sm_rows must be non-empty")
    nsm = len(sm_rows[0])
    if nsm < 1 or nsm > 64:
        raise ValueError(f"nsm must be in 1..64, got {nsm}")
    for row in sm_rows:
        if len(row) != nsm:
            raise ValueError("all SM rows must have equal length")
        for v in row:
            if not isinstance(v, int) or isinstance(v, bool):
                raise ValueError(f"SM value must be int, got {type(v).__name__}")
            if v < 0 or v >= mod:
                raise ValueError(f"SM value out of range [0, mod): {v}")
    return nsm


def export_sm_text(sm_rows, out_path, mod=alg.R, comment="MNT6-159 dense Pi_6 SM columns mod R"):
    """Export aligned dense SM rows to .sm text sidecar loaded by solvers/bwc_gfr DenseSmMatrix."""
    nsm = _validate_sm_rows(sm_rows, mod)
    safe_comment = str(comment).replace("\r", " ").replace("\n", " ")
    out_dir = os.path.dirname(os.path.abspath(out_path)) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".sm_tmp_", dir=out_dir)
    try:
        with os.fdopen(fd, "w") as fp:
            fp.write(f"# {safe_comment}\n")
            fp.write(f"{len(sm_rows)} {nsm} {hex(mod)}\n")
            for row in sm_rows:
                fp.write(" ".join(hex(v) for v in row) + "\n")
        os.replace(tmp_path, out_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise
    return len(sm_rows), nsm


def collect_relations_demo(q_ell=337, Bg=500, Bf=500, H0=64, H1=6, strict_smooth=False, require_sm=True, poly="phi8"):
    """6D special-Q lattice construction, ideal mapping, sieve, & .phi6 folding smoke test.

    Supports both `phi8` (Z^2 - M, Z^4 + 1) and `mp2d14` (Z^2 - K_D14, 196 Z^4 - 56 Z^2 + 5).
    Sign convention in exported rows: +mult for side 0 (g), -mult for side 1 (f),
    with omega_6^{j+3} == -omega_6^j reduced into canonical exponents j in {0, 1, 2}.
    When strict_smooth=False (default for tiny pure-Python FB smoke tests), only the
    matching FB-bound prime ideals are projected (labeled explicitly in header comment).
    """
    if poly not in ("phi8", "mp2d14"):
        raise ValueError(f"unsupported poly: {poly}")
    if q_ell < 2 or not _is_prime(q_ell):
        raise ValueError(f"q must be a prime >= 2, got {q_ell}")
    if Bg < q_ell or Bf < 2:
        raise ValueError(f"require Bg >= q ({q_ell}) and Bf >= 2, got Bg={Bg}, Bf={Bf}")
    if H0 <= 0 or H1 <= 0:
        raise ValueError("H0 and H1 must be positive")

    eval_norms_fn = alg.eval_norms if poly == "phi8" else alg.eval_norms_d14
    is_free_lin_fn = alg.is_free_linear_phi8 if poly == "phi8" else alg.is_free_linear_d14
    ideal_map_fn = alg.ideal_map_phi8 if poly == "phi8" else alg.ideal_map_d14
    sm_g_proj6_fn = alg.sm_g_proj6 if poly == "phi8" else alg.sm_g_proj6_d14
    sm_f_proj6_fn = alg.sm_f_proj6 if poly == "phi8" else alg.sm_f_proj6_d14

    ig, inf = build_split_ideals(Bg, Bf, poly=poly)
    q_ideals = [it for it in ig if it[0] == q_ell]
    if not q_ideals:
        raise ValueError(f"no degree-1 split g-ideal above q={q_ell} for poly={poly}")
    _, wq, rq = q_ideals[0]
    V = build_special_q_lattice_6d(q_ell, wq, rq)
    if abs(det_int(V)) != q_ell:
        raise RuntimeError(f"|det(V)| != {q_ell}")
    for row in V:
        if _eval_vec_mod(row, wq, rq, q_ell) != 0:
            raise RuntimeError("basis vector not in special-Q lattice")

    pg_proj = [p for ell, wl, rl in ig if (p := ideal_to_proj6d(V, ell, wl, rl)) is not None]
    pf_proj = [p for ell, wl, rl in inf if (p := ideal_to_proj6d(V, ell, wl, rl)) is not None]
    if not pg_proj or not pf_proj:
        raise RuntimeError("empty projected factor base")

    # Verify ideal_to_proj6d agrees identically with direct divisibility mod ell on a fixed lattice point
    test_c = [3, -2, 1, 2, -1, 1]
    test_ab = tuple(sum(test_c[i] * V[i][j] for i in range(6)) for j in range(6))
    for (ell, wl, rl) in ig[:20]:
        pd = ideal_to_proj6d(V, ell, wl, rl)
        if pd is None:
            continue
        _, s, _ = pd
        lhs_proj = (test_c[0] - sum(s[i] * test_c[i + 1] for i in range(5))) % ell
        lhs_dir = _eval_vec_mod(test_ab, wl, rl, ell)
        if (lhs_proj == 0) != (lhs_dir == 0):
            raise RuntimeError(f"ProjIdeal mismatch on {(ell, wl, rl)}")

    # Canonical half-space slices eliminate +-v duplicates across slices
    slices = [s for s in ((0, 0, 0, 0), (1, 0, 0, 0)) if _is_canonical_slice(s)]
    cands = sieve_sq_candidates(V, pg_proj, pf_proj, slices, H0, H1, thresh_g=16, thresh_f=8, max_out=32, poly=poly)
    if not cands:
        raise RuntimeError("no candidates found in demo 6D special-Q sieve")

    # Hoist per-side prime lists and lookup sets outside the candidate loop
    primes_g = _primes_upto(Bg)
    primes_f = _primes_upto(Bf)
    set_g = set(primes_g)
    set_f = set(primes_f)

    col_map = {}
    phi6_rows = []
    sm_rows = []
    sm_checked = 0
    sm_skipped = 0
    for ab in cands:
        a, b = ab[0:3], ab[3:6]
        ng, nf = eval_norms_fn(a, b)
        if ng % q_ell != 0:
            raise RuntimeError(f"candidate failed q | N_g for q={q_ell}")

        row_acc = {}
        complete = True
        for side, nval, plist, pset, sgn in (
            (0, ng, primes_g, set_g, 1),
            (1, nf, primes_f, set_f, -1),
        ):
            facs, leftover = _trial_factor(nval, plist, pset)
            if strict_smooth and leftover != 1:
                complete = False
                break
            for ell, exp_e in facs.items():
                matched = _match_dividing_ideal(side, ell, a, b, exp_e, poly=poly)
                if matched is None:
                    # Provably free primes on Z-linear (a + bZ) relations (where v_{P_1} == v_{P_2}
                    # cancels under Z -> -Z) contribute zero.
                    if is_free_lin_fn(side, ell):
                        continue
                    if strict_smooth:
                        complete = False
                        break
                    continue
                for wl, rl, mult in matched:
                    ck, oj, _c0c1, is_free, _meta = ideal_map_fn(side, ell, wl, rl)
                    if is_free:
                        continue
                    if ck not in col_map:
                        col_map[ck] = len(col_map)
                    col = col_map[ck]
                    # Canonicalize omega_6^{j+3} == -omega_6^j into j in {0, 1, 2}
                    eff_j = oj % 3
                    eff_val = sgn * (mult if oj < 3 else -mult)
                    key = (col, eff_j)
                    row_acc[key] = row_acc.get(key, 0) + eff_val
            if not complete:
                break
        if not complete:
            continue

        # Compute 3 dense omega_6^1-eigenspace SM projections (side 0 = +1, side 1 = -1 matching sparse signs).
        # Any Q-linearly-dependent (a, b) pair (a + bZ = u*(q0 + q1*Z)) vanishes identically in the omega_6^1 eigenspace.
        is_q_dep = (
            a[0] * b[1] == a[1] * b[0]
            and a[0] * b[2] == a[2] * b[0]
            and a[1] * b[2] == a[2] * b[1]
        )
        sm_triple = None
        sm_missing = False
        if is_q_dep:
            if math.gcd(abs(ng), alg.R) != 1 or math.gcd(abs(nf), alg.R) != 1:
                if require_sm:
                    continue
                sm_missing = True
            else:
                sm_triple = (0, 0, 0)
        else:
            try:
                sg_p = sm_g_proj6_fn(a, b) % alg.R
                sf_p = sm_f_proj6_fn(a, b)
                if sg_p == 0 and sf_p == (0, 0):
                    raise RuntimeError("unexpected zero Pi_6 SM projection on Q-independent candidate")
                sm_triple = (sg_p, (-sf_p[0]) % alg.R, (-sf_p[1]) % alg.R)
                sm_checked += 1
            except ValueError:
                if require_sm:
                    continue  # skip candidate whose norm shares a factor with R
                sm_missing = True

        row = [(col, oj, val) for (col, oj), val in sorted(row_acc.items()) if val != 0]
        if row:
            phi6_rows.append(row)
            if sm_missing:
                sm_skipped += 1
            else:
                sm_rows.append(sm_triple)
        if not strict_smooth and len(phi6_rows) >= 8:
            break

    return {
        "poly": poly,
        "q": q_ell,
        "ig": len(ig),
        "inf": len(inf),
        "cands": len(cands),
        "rows": phi6_rows,
        "sm_rows": sm_rows,
        "ncols": len(col_map),
        "sm_checked": sm_checked,
        "sm_skipped": sm_skipped,
        "strict_smooth": strict_smooth,
    }


def selftest():
    # Regression checks for Hensel p-adic _match_dividing_ideal:
    # 1) P_1^2 * P_2 (val_exp=3 with 2 distinct deg-1 ideals)
    ab_p1p2 = (-20, -3, 0, 6, 1, 0)
    ng_t, _ = alg.eval_norms_d14(ab_p1p2[:3], ab_p1p2[3:])
    v13 = _padic_val(ng_t, 13, 20)
    assert v13 == 3
    m1 = _match_dividing_ideal(0, 13, ab_p1p2[:3], ab_p1p2[3:], 3, poly="mp2d14")
    assert m1 is not None and sum(m[2] for m in m1) == 3 and sorted(m[2] for m in m1) == [1, 2], f"unexpected P1^2*P2 match: {m1}"
    # 2) K_3 ideal dividing (a, b) on Mp2d14 f-side (split2_quad2_fixed ell=13: deg-2 free + 2 linear roots)
    ab_k3f = (-7, 1, 0, -49, 0, 1)
    _, nf_t = alg.eval_norms_d14(ab_k3f[:3], ab_k3f[3:])
    v13_f = _padic_val(nf_t, 13, 20)
    assert v13_f == 5
    m2 = _match_dividing_ideal(1, 13, ab_k3f[:3], ab_k3f[3:], 5, poly="mp2d14")
    assert m2 is not None and len(m2) == 3 and m2 == [(7, 6, 1), (7, 7, 1), (8, 6, 1)], f"unexpected K3 f-side match: {m2}"

    ig_d14, _ = build_split_ideals(500, 500, poly="mp2d14")
    q_d14 = next(ell for ell, _, _ in reversed(ig_d14) if ell >= 200)
    for poly, q_ell in (("phi8", 337), ("mp2d14", q_d14)):
        res = collect_relations_demo(q_ell=q_ell, poly=poly)
        with tempfile.TemporaryDirectory() as td:
            tmp_path = os.path.join(td, f"mnt6_159_{poly}_selftest.phi6")
            sm_path = os.path.join(td, f"mnt6_159_{poly}_selftest.sm")
            comment = f"MNT6-159 {poly} Phi_6 FB-projection smoke matrix (side0=+1, side1=-1)"
            nrows, ncols, nnz = export_phi6_text(res["rows"], res["ncols"], tmp_path, comment=comment)
            sm_rows, nsm = export_sm_text(res["sm_rows"], sm_path)
            if nrows < 1 or ncols < 1 or nnz < 1 or sm_rows != nrows or nsm != 3:
                raise RuntimeError(f"selftest({poly}) exported empty/misaligned .phi6/.sm matrix")
        print(f"[PASS] MNT6-159 6D collector ({poly}): Q={res['q']} (|det(V)|==q), FB=({res['ig']}g, {res['inf']}f), "
              f"{res['cands']} unique cands, exported {nrows}x({ncols}+{nsm}SM) ({nnz} nnz) .phi6+.sm "
              f"(verified {res['sm_checked']} Pi_6 SM triples)!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="selftest", choices=("selftest", "export"))
    ap.add_argument("--poly", default="phi8", choices=("phi8", "mp2d14"))
    ap.add_argument("--q", type=int, default=337)
    ap.add_argument("--bg", type=int, default=500)
    ap.add_argument("--bf", type=int, default=500)
    ap.add_argument("--strict-smooth", action="store_true")
    ap.add_argument("--out", default="./mnt6_159.phi6")
    ap.add_argument("--sm-out", default=None)
    args = ap.parse_args()
    if args.cmd == "selftest":
        selftest()
    else:
        res = collect_relations_demo(
            q_ell=args.q, Bg=args.bg, Bf=args.bf,
            strict_smooth=args.strict_smooth, require_sm=bool(args.sm_out),
            poly=args.poly,
        )
        if not res["rows"]:
            raise SystemExit("ERROR: zero relations/rows collected; refusing to write empty .phi6")
        if args.sm_out:
            if len(res["sm_rows"]) != len(res["rows"]):
                raise SystemExit("ERROR: internal SM row count mismatch")
            _validate_sm_rows(res["sm_rows"], alg.R)
        tag = "smooth relations" if res["strict_smooth"] else "FB-projection smoke matrix"
        nrows, ncols, nnz = export_phi6_text(
            res["rows"], res["ncols"], args.out,
            comment=f"MNT6-159 {args.poly} Phi_6 {tag} (side0=+1, side1=-1)",
        )
        msg = f"Exported {nrows}x{ncols} ({nnz} nnz) -> {args.out}"
        if args.sm_out:
            try:
                sm_n, nsm = export_sm_text(res["sm_rows"], args.sm_out)
            except BaseException:
                if os.path.exists(args.out):
                    os.unlink(args.out)
                raise
            msg += f" + {sm_n}x{nsm} SM -> {args.sm_out}"
        print(msg)


if __name__ == "__main__":
    main()
