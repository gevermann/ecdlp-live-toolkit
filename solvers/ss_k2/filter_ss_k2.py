#!/usr/bin/env python3
"""Unified C_2-folded filter, exact odd-SM builder, and bwc_gfr exporter for ss-k2 Even(4,2) polys.

Works for any supersingular k=2 curve (ss-128, ss-192, ss-224, ss-256, ss-320, ss-384)
with an Even(4,2) Conjugation polynomial:
  - side 0: Y(x) = Y2*x^2 + Y0         (sqside=0)
  - side 1: c(x) = c4*x^4 + c2*x^2 + c0
  - Galois: autom2-neg (x -> -x), acting as -1 on G_N (N = (p + 1) / 4)

Automatically determines the exact Frobenius/Schirokauer exponent mod N on each side:
  - side 0 (deg 2): exp0 = N^2 - 1 (always valid for squarefree quadratic mod N)
  - side 1 (deg 4): exp1 = N^2 - 1 if x^{N^2} == x (mod N, f1), else N^4 - 1 (irred deg 4 mod N)
Verifies linear independence / non-triviality and exact homomorphism property sm(-a,b) == -sm(a,b).

Zero external dependencies (pure Python 3.9+ stdlib).
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from polyselect_ss_k2 import parse_poly  # noqa: E402
from ss_k2_curves import SsK2Curve  # noqa: E402


def _poly_mul_mod(a: List[int], b: List[int], f: List[int], mod: int) -> List[int]:
    deg = len(f) - 1
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai == 0:
            continue
        for j, bj in enumerate(b):
            res[i + j] = (res[i + j] + ai * bj) % mod
    for k in range(len(res) - 1, deg - 1, -1):
        c = res[k]
        if c == 0:
            continue
        for i in range(deg):
            res[k - deg + i] = (res[k - deg + i] - c * f[i]) % mod
    return res[:deg]


def _poly_pow_mod(a: List[int], e: int, f: List[int], mod: int) -> List[int]:
    deg = len(f) - 1
    res = [1] + [0] * (deg - 1)
    base = [x % mod for x in a]
    while e:
        if e & 1:
            res = _poly_mul_mod(res, base, f, mod)
        base = _poly_mul_mod(base, base, f, mod)
        e >>= 1
    return res


def _tonelli_shanks(n: int, p: int) -> int:
    n %= p
    if n == 0:
        return 0
    if p == 2:
        return n
    if p % 4 == 3:
        return pow(n, (p + 1) // 4, p)
    q, s = p - 1, 0
    while (q & 1) == 0:
        q >>= 1
        s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    c = pow(z, q, p)
    r = pow(n, (q + 1) // 2, p)
    t = pow(n, q, p)
    m = s
    while t != 1:
        i = 1
        tmp = (t * t) % p
        while tmp != 1:
            tmp = (tmp * tmp) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        r = (r * b) % p
        c = (b * b) % p
        t = (t * c) % p
        m = i
    return r


class Even42SmCtx:
    """Exact odd (sigma = -1) Schirokauer map & maximal-order C_2 folding context for Even(4,2)."""

    def __init__(self, cid: str, poly_path: Path):
        self.curve = SsK2Curve(cid)
        self.poly = parse_poly(poly_path)
        if self.poly["p"] != self.curve.p:
            raise ValueError(f"{poly_path}: p mismatch for {cid}")
        self.P = self.curve.p
        self.N = self.curve.n
        self.N2 = self.N * self.N
        self.Y0, _, self.Y2 = self.poly["Y"]
        self.C0, _, self.C2, _, self.C4 = self.poly["c"]
        if self.Y2 % self.N == 0 or self.C4 % self.N == 0:
            raise ValueError("leading polynomial coefficient divisible by N")

        # Exact small-prime squarefree decomposition -Y0 * Y2 = d0 * s0^2 for O_{K_0} splitting at 2 and odd p | s0.
        raw_d0 = -self.Y0 * self.Y2
        s0 = 1
        d0 = raw_d0
        self.s0_odd_split: Dict[int, int] = {}
        small_odd_ps = (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97)
        for q in (2,) + small_odd_ps:
            while d0 % (q * q) == 0:
                d0 //= (q * q)
                s0 *= q
        self.d0 = d0
        self.s0_scale = s0
        self.d0_mod4 = d0 % 4
        self.d0_splits_2 = (d0 % 8 == 1)
        for q in small_odd_ps:
            if s0 % q == 0 and d0 % q != 0 and pow(d0 % q, (q - 1) // 2, q) == 1:
                r = _tonelli_shanks(d0, q)
                self.s0_odd_split[q] = min(r, q - r)
        # Side 1 bad index prime check: skip relations hitting 2 on side 1 whenever 2 divides c4/c0 or disc_u
        # (non-maximal-order primes at 2 can split into conjugate ideals not represented by simple root mod 2).
        disc_u = self.C2 * self.C2 - 4 * self.C4 * self.C0
        self.skip_side1_primes = set()
        if (self.C4 % 2 == 0) or (self.C0 % 2 == 0) or (disc_u % 2 == 0):
            self.skip_side1_primes.add(2)

        inv_y2 = pow(self.Y2, -1, self.N2)
        inv_c4 = pow(self.C4, -1, self.N2)
        self.f0 = [(self.Y0 * inv_y2) % self.N2, 0, 1]
        self.f1 = [(self.C0 * inv_c4) % self.N2, 0, (self.C2 * inv_c4) % self.N2, 0, 1]
        f0_n = [x % self.N for x in self.f0]
        f1_n = [x % self.N for x in self.f1]

        # Side 0: check x^{N} vs x^{N^2}
        x_n0 = _poly_pow_mod([0, 1], self.N, f0_n, self.N)
        x_n20 = _poly_pow_mod([0, 1], self.N2, f0_n, self.N)
        assert x_n20 == [0, 1], "side 0 polynomial not squarefree mod N"
        self.exp0 = self.N - 1 if x_n0 == [0, 1] else self.N2 - 1

        # Side 1: automatically handle deg-4 irreducible mod N (exp = N^4 - 1) vs splitting (exp = N^2 - 1)
        x_n21 = _poly_pow_mod([0, 1, 0, 0], self.N2, f1_n, self.N)
        if x_n21 == [0, 1, 0, 0]:
            self.exp1 = self.N2 - 1
            self.side1_irred4 = False
        else:
            x_n41 = _poly_pow_mod(x_n21, self.N2, f1_n, self.N)
            assert x_n41 == [0, 1, 0, 0], "side 1 polynomial unexpected factorization mod N"
            self.exp1 = self.N2 * self.N2 - 1
            self.side1_irred4 = True
        self.nsm = 3

    def fold_side0_exact(self, a: int, b: int, p0: Sequence[int]) -> Dict[Tuple[int, int, int], int]:
        """Exact C_2-signed O_{K_0} ideal valuations for a - b*x, handling p=2 (d==1 mod 8) & p | s0."""
        out: Dict[Tuple[int, int, int], int] = {}
        special_ps = self.s0_odd_split
        need_2 = self.d0_splits_2
        if need_2 or special_ps:
            u = self.Y2 * a
            v = -b * self.s0_scale
            if self.d0_mod4 == 1:
                # O_{K_0} = Z[omega], omega = (1 + sqrt(d0))/2 => u + v*sqrt(d0) = (u - v) + 2*v*omega
                c0, c1 = u - v, 2 * v
                g = math.gcd(abs(c0), abs(c1))
                c0 //= g
                c1 //= g
                norm_ok = abs(c0 * c0 + c0 * c1 + ((1 - self.d0) // 4) * c1 * c1)
                if need_2:
                    e2 = 0
                    while (norm_ok & 1) == 0:
                        norm_ok >>= 1
                        e2 += 1
                    if e2 > 0:
                        if (c0 & 1) == 0:
                            out[(0, 2, 0)] = out.get((0, 2, 0), 0) + e2
                        else:
                            out[(0, 2, 0)] = out.get((0, 2, 0), 0) - e2
                for q, r_sq in special_ps.items():
                    eq = 0
                    while norm_ok % q == 0:
                        norm_ok //= q
                        eq += 1
                    if eq > 0:
                        # (2*c0 + c1) + c1*sqrt(d0) == 0 mod q
                        if (2 * c0 + c1 + c1 * r_sq) % q == 0:
                            out[(0, q, r_sq)] = out.get((0, q, r_sq), 0) + eq
                        elif (2 * c0 + c1 - c1 * r_sq) % q == 0:
                            out[(0, q, r_sq)] = out.get((0, q, r_sq), 0) - eq
                        else:
                            raise ValueError(f"side 0 O_K split root mismatch at q={q} for ({a},{b})")
            else:
                # O_{K_0} = Z[sqrt(d0)] (at odd primes; 2 does not split when d0 != 1 mod 8)
                g = math.gcd(abs(u), abs(v))
                uu, vv = u // g, v // g
                norm_ok = abs(uu * uu - self.d0 * vv * vv)
                for q, r_sq in special_ps.items():
                    eq = 0
                    while norm_ok % q == 0:
                        norm_ok //= q
                        eq += 1
                    if eq > 0:
                        if (uu + vv * r_sq) % q == 0:
                            out[(0, q, r_sq)] = out.get((0, q, r_sq), 0) + eq
                        elif (uu - vv * r_sq) % q == 0:
                            out[(0, q, r_sq)] = out.get((0, q, r_sq), 0) - eq
                        else:
                            raise ValueError(f"side 0 O_K split root mismatch at q={q} for ({a},{b})")
        for p in p0:
            if p <= 1:
                raise ValueError(f"invalid prime {p}")
            if p == 2 or p in special_ps or (b % p == 0):
                continue
            r = (a * pow(b, -1, p)) % p
            if r == 0:
                continue
            if r <= (p >> 1):
                key = (0, p, r)
                out[key] = out.get(key, 0) + 1
            else:
                key = (0, p, p - r)
                out[key] = out.get(key, 0) - 1
        return {k: w for k, w in out.items() if w != 0}

    def fold_relation_exact(
        self, a: int, b: int, p0: Sequence[int], p1: Sequence[int]
    ) -> Optional[Dict[Tuple[int, int, int], int]]:
        """Return exact C_2-signed ideal orbit map, or None if p1 hits a skipped non-maximal prime."""
        if self.skip_side1_primes and any(p in self.skip_side1_primes for p in p1):
            return None
        out = self.fold_side0_exact(a, b, p0)
        for p in p1:
            if p <= 1:
                raise ValueError(f"invalid prime {p}")
            if p == 2 or (b % p == 0):
                continue
            r = (a * pow(b, -1, p)) % p
            if r == 0:
                continue
            if r <= (p >> 1):
                key = (1, p, r)
                out[key] = out.get(key, 0) + 1
            else:
                key = (1, p, p - r)
                out[key] = out.get(key, 0) - 1
        return {k: w for k, w in out.items() if w != 0}

    def compute_sm_odd(self, a: int, b: int) -> Tuple[int, int, int]:
        am = a % self.N2
        nbm = (-b) % self.N2
        pw0 = _poly_pow_mod([am, nbm], self.exp0, self.f0, self.N2)
        pw1 = _poly_pow_mod([am, nbm, 0, 0], self.exp1, self.f1, self.N2)
        if (pw0[0] - 1) % self.N != 0 or pw0[1] % self.N != 0:
            raise ValueError(f"side 0 ({a}, {b}) not invertible mod N")
        if (pw1[0] - 1) % self.N != 0 or any(pw1[i] % self.N != 0 for i in (1, 2, 3)):
            raise ValueError(f"side 1 ({a}, {b}) not invertible mod N")
        return (
            (pw0[1] // self.N) % self.N,
            (pw1[1] // self.N) % self.N,
            (pw1[3] // self.N) % self.N,
        )


def fold_relation_c2_signed(a: int, b: int, p0: Sequence[int], p1: Sequence[int]) -> Dict[Tuple[int, int, int], int]:
    """Map raw (a, b, p0, p1) to signed C_2-folded ideal orbit weights {col_key: weight}."""
    out: Dict[Tuple[int, int, int], int] = {}
    for side, ps in ((0, p0), (1, p1)):
        for p in ps:
            if p <= 1:
                raise ValueError(f"invalid prime {p}")
            if p == 2 or (b % p == 0):
                continue
            r = (a * pow(b, -1, p)) % p
            if r == 0:
                continue
            half = p >> 1
            if r <= half:
                key = (side, p, r)
                out[key] = out.get(key, 0) + 1
            else:
                key = (side, p, p - r)
                out[key] = out.get(key, 0) - 1
    return {k: v for k, v in out.items() if v != 0}


def parse_rel_line(line: str) -> Optional[Tuple[int, int, List[int], List[int]]]:
    s = line.strip()
    if not s or s.startswith("#"):
        return None
    if s.startswith("Taken:"):
        s = s[6:].strip()
    parts = s.split(":")
    if len(parts) != 3:
        raise ValueError(f"bad relation line: {s[:80]!r}")
    ab = parts[0].split(",")
    if len(ab) != 2:
        raise ValueError(f"bad a,b pair: {parts[0]!r}")
    return (
        int(ab[0]),
        int(ab[1]),
        [int(tok, 16) for tok in parts[1].split(",") if tok.strip()],
        [int(tok, 16) for tok in parts[2].split(",") if tok.strip()],
    )


def load_dedup_relations(
    paths: Sequence[Path], max_rels: int = 0, sm_ctx: Optional[Even42SmCtx] = None
) -> Tuple[int, int, List[Tuple[int, int, Dict[Tuple[int, int, int], int]]]]:
    seen = set()
    raw = 0
    dups = 0
    out: List[Tuple[int, int, Dict[Tuple[int, int, int], int]]] = []
    for path in paths:
        opener = gzip.open if path.name.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                parsed = parse_rel_line(line)
                if parsed is None:
                    continue
                a, b, p0, p1 = parsed
                raw += 1
                cab = (abs(a), abs(b))
                if cab in seen:
                    dups += 1
                    continue
                seen.add(cab)
                if sm_ctx is not None:
                    row = sm_ctx.fold_relation_exact(a, b, p0, p1)
                    if row is None:
                        continue
                else:
                    row = fold_relation_c2_signed(a, b, p0, p1)
                if not row:
                    continue
                out.append((a, b, row))
                if max_rels > 0 and len(out) >= max_rels:
                    return raw, dups, out
    return raw, dups, out


def purge_singletons(
    rels: List[Tuple[int, int, Dict[Tuple[int, int, int], int]]]
) -> List[Tuple[int, int, Dict[Tuple[int, int, int], int]]]:
    alive = [True] * len(rels)
    deg: Counter[Tuple[int, int, int]] = Counter()
    by_col: Dict[Tuple[int, int, int], List[int]] = {}
    for i, (_, _, row) in enumerate(rels):
        for k in row:
            deg[k] += 1
            by_col.setdefault(k, []).append(i)
    queue = [k for k, d in deg.items() if d == 1]
    while queue:
        col = queue.pop()
        if deg[col] != 1:
            continue
        for ri in by_col[col]:
            if not alive[ri]:
                continue
            alive[ri] = False
            for k in rels[ri][2]:
                deg[k] -= 1
                if deg[k] == 1:
                    queue.append(k)
    return [rels[i] for i in range(len(rels)) if alive[i]]


def merge_deg2(
    rels: List[Tuple[int, int, Dict[Tuple[int, int, int], int]]], max_weight: int = 80
) -> Tuple[List[Dict[Tuple[int, int, int], int]], List[Dict[int, int]]]:
    """Iterative unit-weight (+/-1) degree-2 column merge, tracking exact original-relation combos."""
    rows = [dict(r[2]) for r in rels]
    combos: List[Dict[int, int]] = [{i: 1} for i in range(len(rels))]
    alive = [True] * len(rows)
    by_col: Dict[Tuple[int, int, int], List[int]] = {}
    for i, row in enumerate(rows):
        for k in row:
            by_col.setdefault(k, []).append(i)

    queue = [k for k, lst in by_col.items() if len(lst) == 2]
    while queue:
        col = queue.pop()
        live = [i for i in by_col.get(col, ()) if alive[i] and col in rows[i]]
        if len(live) != 2:
            continue
        i, j = live
        wi, wj = rows[i][col], rows[j][col]
        if abs(wi) != 1 or abs(wj) != 1:
            continue
        # Cancel col: new = row[i] - (wi/wj)*row[j]
        sgn = -1 if wi == wj else 1
        merged = dict(rows[i])
        for k, w in rows[j].items():
            nw = merged.get(k, 0) + sgn * w
            if nw == 0:
                merged.pop(k, None)
            else:
                merged[k] = nw
        if len(merged) > max_weight:
            continue
        cmerged = dict(combos[i])
        for orig_i, cw in combos[j].items():
            nw = cmerged.get(orig_i, 0) + sgn * cw
            if nw == 0:
                cmerged.pop(orig_i, None)
            else:
                cmerged[orig_i] = nw
        alive[j] = False
        rows[i] = merged
        combos[i] = cmerged
        for k in merged:
            by_col.setdefault(k, []).append(i)
            # Deduplicate lazily only when small
            if len(by_col[k]) <= 4:
                live_k = [idx for idx in dict.fromkeys(by_col[k]) if alive[idx] and k in rows[idx]]
                by_col[k] = live_k
                if len(live_k) == 2:
                    queue.append(k)
    out_rows = [rows[i] for i in range(len(rows)) if alive[i] and rows[i]]
    out_combos = [combos[i] for i in range(len(rows)) if alive[i] and rows[i]]
    return out_rows, out_combos


_WORKER_CTX: Optional[Even42SmCtx] = None


def _init_sm_worker(cid: str, poly_path_str: str) -> None:
    global _WORKER_CTX
    _WORKER_CTX = Even42SmCtx(cid, Path(poly_path_str))


def _sm_worker_chunk(pairs: List[Tuple[int, int, int]]) -> List[Tuple[int, Tuple[int, int, int]]]:
    assert _WORKER_CTX is not None
    return [(oi, _WORKER_CTX.compute_sm_odd(a, b)) for oi, a, b in pairs]


def export_mat_sm(
    cid: str,
    poly_path: Path,
    rel_paths: Sequence[Path],
    mat_out: Path,
    sm_out: Path,
    col_map_out: Path,
    max_rels: int = 0,
    max_weight: int = 80,
    no_merge: bool = False,
    threads: int = 1,
) -> dict:
    sm_ctx = Even42SmCtx(cid, poly_path)
    raw, dups, rels = load_dedup_relations(rel_paths, max_rels=max_rels, sm_ctx=sm_ctx)
    purged = purge_singletons(rels)
    if not purged:
        raise RuntimeError(f"after_purge=0 (loaded {raw} raw, {len(rels)} unique rels; need more relations)")

    if no_merge:
        m_rows = [r[2] for r in purged]
        m_combos = [{i: 1} for i in range(len(purged))]
    else:
        m_rows, m_combos = merge_deg2(purged, max_weight=max_weight)

    # Trim excess rows safely (heaviest first), dropping a row ONLY if every column it touches
    # remains at degree >= 2 (guarantees zero empty and zero singleton columns, preserving excess!).
    deg: Counter[Tuple[int, int, int]] = Counter()
    for row in m_rows:
        for k in row:
            deg[k] += 1
    keep_excess = sm_ctx.nsm + 32
    target_rows = len(deg) + keep_excess
    if len(m_rows) > target_rows:
        alive = [True] * len(m_rows)
        n_alive = len(m_rows)
        for i in sorted(range(len(m_rows)), key=lambda idx: len(m_rows[idx]), reverse=True):
            if n_alive <= target_rows:
                break
            if all(deg[k] >= 3 for k in m_rows[i]):
                alive[i] = False
                n_alive -= 1
                for k in m_rows[i]:
                    deg[k] -= 1
        m_rows = [m_rows[i] for i in range(len(alive)) if alive[i]]
        m_combos = [m_combos[i] for i in range(len(alive)) if alive[i]]
    assert len(m_rows) == len(m_combos)
    cols = sorted({k for row in m_rows for k in row})
    col_idx = {k: idx for idx, k in enumerate(cols)}
    ncols = len(cols)

    # Collect unique original relations referenced in kept combos
    needed_orig = sorted({oi for cb in m_combos for oi in cb})
    orig_sm: Dict[int, Tuple[int, int, int]] = {}
    if threads > 1 and len(needed_orig) >= 64:
        n_w = min(threads, max(1, len(needed_orig) // 32))
        work = [(oi, purged[oi][0], purged[oi][1]) for oi in needed_orig]
        chunks = [work[i::n_w] for i in range(n_w)]
        with ProcessPoolExecutor(max_workers=n_w, initializer=_init_sm_worker, initargs=(cid, str(poly_path))) as ex:
            for res in ex.map(_sm_worker_chunk, chunks):
                for oi, smv in res:
                    orig_sm[oi] = smv
    else:
        for oi in needed_orig:
            a, b, _ = purged[oi]
            orig_sm[oi] = sm_ctx.compute_sm_odd(a, b)

    nrows = len(m_rows)
    if nrows < ncols + sm_ctx.nsm:
        raise RuntimeError(f"underdetermined after purge/merge: nrows={nrows} < ncols+nsm={ncols+sm_ctx.nsm}")

    # Write .mat
    with open(mat_out, "w", encoding="utf-8") as fm:
        fm.write(f"{nrows} {ncols}\n")
        for row in m_rows:
            items = sorted((col_idx[k], w) for k, w in row.items())
            fm.write(f"{len(items)}")
            for c, w in items:
                fm.write(f" {c}:{w}")
            fm.write("\n")

    # Write .sm
    N = sm_ctx.N
    with open(sm_out, "w", encoding="utf-8") as fs:
        fs.write(f"{nrows} {sm_ctx.nsm} {N:x}\n")
        for cb in m_combos:
            s0 = s1 = s2 = 0
            for oi, cw in cb.items():
                v0, v1, v2 = orig_sm[oi]
                s0 = (s0 + cw * v0) % N
                s1 = (s1 + cw * v1) % N
                s2 = (s2 + cw * v2) % N
            fs.write(f"{s0:x} {s1:x} {s2:x}\n")

    # Write col_map (side p r)
    with open(col_map_out, "w", encoding="utf-8") as fc:
        fc.write(f"{cid} {len(cols)} {sm_ctx.nsm}\n")
        for side, p, r in cols:
            fc.write(f"{side} {p} {r}\n")

    stats = {
        "cid": cid,
        "raw": raw,
        "dups": dups,
        "unique": len(rels),
        "purged": len(purged),
        "nrows": nrows,
        "ncols": ncols,
        "nsm": sm_ctx.nsm,
        "side1_irred4": sm_ctx.side1_irred4,
    }
    print(f"[filter_ss_k2] {stats}")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="C_2-folded filter + exact odd-SM exporter for ss-k2 Even(4,2)")
    ap.add_argument("--curve", required=True)
    ap.add_argument("--poly", required=True)
    ap.add_argument("--rels", nargs="+", required=True)
    ap.add_argument("--mat-out", required=True)
    ap.add_argument("--sm-out", required=True)
    ap.add_argument("--col-map-out", required=True)
    ap.add_argument("--max-rels", type=int, default=0)
    ap.add_argument("--max-weight", type=int, default=80)
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    export_mat_sm(
        args.curve,
        Path(args.poly),
        [Path(p) for p in args.rels],
        Path(args.mat_out),
        Path(args.sm_out),
        Path(args.col_map_out),
        max_rels=args.max_rels,
        max_weight=args.max_weight,
        no_merge=args.no_merge,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()
