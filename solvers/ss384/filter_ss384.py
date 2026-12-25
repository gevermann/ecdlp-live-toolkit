#!/usr/bin/env python3
"""Clean-room MIT C_2-folded filter, odd-SM builder, and bwc_u384 exporter for ss-384.

Targets ss384_conj42_even.poly (Even(4,2): side 0 = Y2*x^2 + Y0, side 1 = 3*x^4 + 3*x^2 + 16,
autom2-neg: x -> -x, subgroup order N = (P + 1) // 4, 382-bit prime).

Exact Galois signs (verified against ss-384 parameters):
  - Common root m = s*t in F_{p^2} satisfies m^p = -m, and z^p = z^{-1} in G_N, so
    sigma(x) = -x acts on log() as -1.
  - Projective (p | b) and r == 0 ideals are fixed by sigma -> FREE (dropped).
  - Non-fixed pairs {r, p - r} fold into (side, p, min(r, p - r)) with sign +1 (r < p/2)
    and -1 (r > p/2).
  - Odd (sigma = -1) Schirokauer maps (nsm = 3 total):
      sm_0: side 0 monic x^2 + Y0/Y2 mod N^2, coeff of x of ((a - b*x)^{N^2 - 1} / N)
      sm_1, sm_2: side 1 monic x^4 + x^2 + 16/3 mod N^2, coeffs of x and x^3 of
                  ((a - b*x)^{N^2 - 1} / N)
    (Both side 0 and side 1 satisfy x^{N^2} == x mod N, and c1, c3 on side 1 are
    linearly independent mod N; both SMs are exact homomorphisms with sm(-a,b) == -sm(a,b).)

Outputs exact bwc_gfr / bwc_u384 formats:
  --mat-out: load_sparse_text (`nrows ncols`, then `<k> <col>:<val> ...`)
  --sm-out:  DenseSmMatrix<6>::save_sm_text (`nrows nsm mod_hex`, then hex SM values per row)

Zero external dependencies (pure Python 3.9+ stdlib).
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Exact ss-384 parameters from ss384_conj42_even.poly & polyselect_ss384.py
SS384_P = 28769954706603509085651070498885722268871955913442408497083511209975090097495595931674001838083344157701058321261451
SS384_N = (SS384_P + 1) // 4
SS384_N2 = SS384_N * SS384_N
SS384_Y0 = -654186965204556628964285059254531840974561214475253470011
SS384_Y2 = 1250783127088666825473880430451367428548030294473957568704
SS384_C0 = 16
SS384_C2 = 3
SS384_C4 = 3
SS384_NSM = 3

# Monic polynomials mod N^2
_F0 = [(SS384_Y0 * pow(SS384_Y2, -1, SS384_N2)) % SS384_N2, 0, 1]
_INV3 = pow(SS384_C4, -1, SS384_N2)
_F1 = [(SS384_C0 * _INV3) % SS384_N2, 0, (SS384_C2 * _INV3) % SS384_N2, 0, 1]
_EXP_N2M1 = SS384_N2 - 1

# Exact O_{K_0} squarefree decomposition -Y0 * Y2 = d0 * s0^2 for p=2 splitting (d0 == 1 mod 8)
def _init_side0_ok_params(y0: int, y2: int) -> Tuple[int, int, int, bool]:
    d0 = -y0 * y2
    s0 = 1
    for q in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97):
        while d0 % (q * q) == 0:
            d0 //= q * q
            s0 *= q
    return d0, s0, (1 - d0) // 4, (d0 % 8 == 1)

_D0, _S0_SCALE, _D0_C, _D0_SPLITS_2 = _init_side0_ok_params(SS384_Y0, SS384_Y2)
_V2_Y2 = (abs(SS384_Y2) & -abs(SS384_Y2)).bit_length() - 1 if SS384_Y2 != 0 else 0
_V2_S0 = (_S0_SCALE & -_S0_SCALE).bit_length() - 1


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


def compute_sm_odd(a: int, b: int) -> Tuple[int, int, int]:
    """Compute the 3 exact odd (sigma = -1) Schirokauer maps (sm0, sm1, sm2) mod SS384_N.

    Raises ValueError if (a, b) is not coprime to N on either side (so pw^{N^2-1} != 1 mod N).
    """
    am = a % SS384_N2
    nbm = (-b) % SS384_N2
    pw0 = _poly_pow_mod([am, nbm], _EXP_N2M1, _F0, SS384_N2)
    pw1 = _poly_pow_mod([am, nbm, 0, 0], _EXP_N2M1, _F1, SS384_N2)
    if (pw0[0] - 1) % SS384_N != 0 or pw0[1] % SS384_N != 0:
        raise ValueError(f"compute_sm_odd: side 0 element ({a}, {b}) is not invertible mod N")
    if (pw1[0] - 1) % SS384_N != 0 or any(pw1[i] % SS384_N != 0 for i in (1, 2, 3)):
        raise ValueError(f"compute_sm_odd: side 1 element ({a}, {b}) is not invertible mod N")
    return (pw0[1] // SS384_N) % SS384_N, (pw1[1] // SS384_N) % SS384_N, (pw1[3] // SS384_N) % SS384_N


def fold_relation_c2_signed(a: int, b: int, p0: Sequence[int], p1: Sequence[int]) -> Dict[Tuple[int, int, int], int]:
    """Map raw (a, b, p0, p1) to signed C_2-folded ideal orbit weights {col_key: weight}.

    Raises ValueError on p <= 1. Handles O_{K_0} p == 2 splitting when d0 == 1 (mod 8)
    (emitting odd-eigenspace column (0, 2, 0) with signed multiplicity matching Even42SmCtx),
    drops sigma-fixed ideals (inert/ramified p == 2, r == 0, projective p | b), and cancels
    opposite conjugates (+1 and -1 sum to 0).
    """
    out: Dict[Tuple[int, int, int], int] = {}
    if _D0_SPLITS_2 and a != 0 and b != 0:
        v2_a = (abs(a) & -abs(a)).bit_length() - 1
        v2_b = (abs(b) & -abs(b)).bit_length() - 1
        if _V2_Y2 + v2_a == _V2_S0 + v2_b:
            u = SS384_Y2 * a
            v = -b * _S0_SCALE
            c0, c1 = u - v, 2 * v
            g = math.gcd(abs(c0), abs(c1))
            c0 //= g
            c1 //= g
            if (c1 & 1) == 1:
                norm_ok = abs(c0 * c0 + c0 * c1 + _D0_C * c1 * c1)
                e2 = (norm_ok & -norm_ok).bit_length() - 1 if norm_ok > 0 else 0
                if e2 > 0:
                    out[(0, 2, 0)] = e2 if (c0 & 1) == 0 else -e2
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
    a, b = int(ab[0]), int(ab[1])
    p0 = [int(tok, 16) for tok in parts[1].split(",") if tok.strip()]
    p1 = [int(tok, 16) for tok in parts[2].split(",") if tok.strip()]
    return a, b, p0, p1


def load_dedup_relations(paths: Sequence[Path], max_rels: int = 0) -> Tuple[int, int, List[Tuple[int, int, Dict[Tuple[int, int, int], int]]]]:
    """Load and deduplicate relations under (a, b) ~ (-a, b) ~ (a, -b) ~ (-a, -b)."""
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
    """Iterative 2-core removal of degree-1 ideal columns."""
    alive = [True] * len(rels)
    deg: Counter[Tuple[int, int, int]] = Counter()
    by_col: Dict[Tuple[int, int, int], List[int]] = {}
    for i, (_, _, row) in enumerate(rels):
        for k in row:
            deg[k] += 1
            by_col.setdefault(k, []).append(i)
    stack = [k for k, d in deg.items() if d == 1]
    in_stack = set(stack)
    while stack:
        k = stack.pop()
        if deg[k] != 1:
            continue
        for i in by_col.get(k, ()):
            if not alive[i]:
                continue
            alive[i] = False
            for k2 in rels[i][2]:
                deg[k2] -= 1
                if deg[k2] == 1 and k2 not in in_stack:
                    in_stack.add(k2)
                    stack.append(k2)
    return [r for r, ok in zip(rels, alive) if ok]


def merge_degree2(
    rows: List[Tuple[Dict[Tuple[int, int, int], int], List[int]]],
    max_row_weight: int = 80,
) -> List[Tuple[Dict[Tuple[int, int, int], int], List[int]]]:
    """Exact unit-weight (+-1) degree-2 column elimination preserving sparse + dense SM entries.

    Only eliminates columns whose incident weights are +-1 in both rows and where the merged
    row weight stays <= max_row_weight (prevents fill-in blowup).
    """
    if max_row_weight <= 0:
        return rows
    alive = [True] * len(rows)
    by_col: Dict[Tuple[int, int, int], set] = {}
    for i, (sparse, _) in enumerate(rows):
        for k in sparse:
            by_col.setdefault(k, set()).add(i)
    # Single pass over columns currently at live degree 2
    for k, idxs in list(by_col.items()):
        live = [i for i in idxs if alive[i] and k in rows[i][0]]
        if len(live) != 2:
            continue
        i0, i1 = live
        w0 = rows[i0][0][k]
        w1 = rows[i1][0][k]
        if abs(w0) != 1 or abs(w1) != 1:
            continue
        # Combine row_i1 := w0 * row_i1 - w1 * row_i0 (eliminates k exactly!)
        sp0, sm0 = rows[i0]
        sp1, sm1 = rows[i1]
        merged: Dict[Tuple[int, int, int], int] = {}
        for c, v in sp1.items():
            nv = w0 * v
            if nv != 0:
                merged[c] = nv
        for c, v in sp0.items():
            nv = merged.get(c, 0) - w1 * v
            if nv == 0:
                merged.pop(c, None)
            else:
                merged[c] = nv
        if not merged or len(merged) > max_row_weight:
            continue
        # Keep weights bounded to avoid int32 overflow during chained merges
        if any(abs(v) > 1000 for v in merged.values()):
            continue
        new_sm = [(w0 * sm1[s] - w1 * sm0[s]) % SS384_N for s in range(SS384_NSM)]
        rows[i1] = (merged, new_sm)
        alive[i0] = False
        for c in sp1:
            if c not in merged and c in by_col:
                by_col[c].discard(i1)
        for c in merged:
            by_col.setdefault(c, set()).add(i1)
    return [r for r, ok in zip(rows, alive) if ok]


def export_bwc_u384(
    rows: List[Tuple[Dict[Tuple[int, int, int], int], List[int]]],
    mat_out: Path,
    sm_out: Path,
    square_excess: bool = True,
) -> Tuple[int, int, int]:
    """Export exact load_sparse_text + DenseSmMatrix<6>::save_sm_text files for bwc_u384 solve.

    When square_excess=True, trims excess rows down to ncols + SS384_NSM so bwc_u384 receives
    a square augmented matrix [M | SM] of dimension (ncols + 3).
    """
    # Drop empty rows if any
    rows = [(sp, sm) for sp, sm in rows if sp]
    deg: Counter[Tuple[int, int, int]] = Counter()
    for sp, _ in rows:
        for k in sp:
            deg[k] += 1
    init_deg = deg.copy()
    ncols = len(deg)
    target_rows = ncols + SS384_NSM
    if square_excess:
        if len(rows) < target_rows:
            raise ValueError(f"insufficient rows ({len(rows)}) for square augmented matrix (need {target_rows} = {ncols} + {SS384_NSM})")
        if len(rows) > target_rows:
            # Phase 1: Drop heaviest rows only when every incident column keeps degree >= 2 (zero empty cols / singletons).
            order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]), reverse=True)
            keep = [True] * len(rows)
            alive_n = len(rows)
            for i in order:
                if alive_n <= target_rows:
                    break
                sp = rows[i][0]
                if all(deg[k] >= 3 for k in sp):
                    keep[i] = False
                    alive_n -= 1
                    for k in sp:
                        deg[k] -= 1
            # Phase 2: 2-core-preserving cascade trim when every remaining row touches >= 1 deg-2 column.
            alive_cols = sum(1 for d in deg.values() if d > 0)
            if alive_n > alive_cols + SS384_NSM:
                by_col: Dict[Tuple[int, int, int], List[int]] = {}
                for i, ok in enumerate(keep):
                    if ok:
                        for k in rows[i][0]:
                            by_col.setdefault(k, []).append(i)
                cands = [i for i, ok in enumerate(keep) if ok]
                cands.sort(key=lambda i: (sum(1 for k in rows[i][0] if deg[k] == 2), -len(rows[i][0])))
                for seed_i in cands:
                    if alive_n <= alive_cols + SS384_NSM:
                        break
                    if not keep[seed_i]:
                        continue
                    # Simulate dropping seed_i + cascading 2-core singleton purge
                    sim_dead = [seed_i]
                    keep[seed_i] = False
                    deg_delta: Dict[Tuple[int, int, int], int] = {}
                    stk: List[Tuple[int, int, int]] = []
                    for k in rows[seed_i][0]:
                        deg_delta[k] = deg_delta.get(k, 0) - 1
                        if deg[k] + deg_delta[k] == 1:
                            stk.append(k)
                    while stk:
                        ck = stk.pop()
                        if deg[ck] + deg_delta.get(ck, 0) != 1:
                            continue
                        for ri in by_col.get(ck, ()):
                            if not keep[ri]:
                                continue
                            keep[ri] = False
                            sim_dead.append(ri)
                            for k2 in rows[ri][0]:
                                deg_delta[k2] = deg_delta.get(k2, 0) - 1
                                if deg[k2] + deg_delta[k2] == 1:
                                    stk.append(k2)
                            break
                    new_alive_n = alive_n - len(sim_dead)
                    cols_lost = sum(1 for k, delta in deg_delta.items() if deg[k] > 0 and deg[k] + delta == 0)
                    new_alive_cols = alive_cols - cols_lost
                    if new_alive_cols > 0 and new_alive_n >= new_alive_cols + SS384_NSM:
                        for k, delta in deg_delta.items():
                            deg[k] += delta
                        alive_n = new_alive_n
                        alive_cols = new_alive_cols
                    else:
                        for ri in sim_dead:
                            keep[ri] = True
            rows = [r for r, ok in zip(rows, keep) if ok]
    # Always compact column map to actually-present columns so zero all-zero cols are exported.
    all_cols = sorted({k for sp, _ in rows for k in sp})
    col_map = {k: idx for idx, k in enumerate(all_cols)}
    ncols = len(all_cols)
    nrows = len(rows)
    if square_excess:
        final_deg: Counter[Tuple[int, int, int]] = Counter()
        for sp, _ in rows:
            for k in sp:
                final_deg[k] += 1
        if any(d < 2 and init_deg[k] >= 2 for k, d in final_deg.items()):
            raise ValueError("after trimming/compacting, square trim created an unpurged singleton column")
        if nrows != ncols + SS384_NSM:
            raise ValueError(f"after trimming/compacting, matrix is non-square (nrows={nrows} != ncols={ncols} + {SS384_NSM}); pass --no-trim or collect more excess")
    nnz = sum(len(sp) for sp, _ in rows)

    mat_out.parent.mkdir(parents=True, exist_ok=True)
    sm_out.parent.mkdir(parents=True, exist_ok=True)
    with mat_out.open("w", encoding="utf-8") as fm:
        fm.write(f"# ss-384 Even(4,2) C_2-signed folded matrix (nsm={SS384_NSM})\n")
        fm.write(f"{nrows} {ncols}\n")
        for sp, _ in rows:
            items = sorted((col_map[k], v) for k, v in sp.items() if v != 0)
            toks = [str(len(items))]
            for c, v in items:
                toks.append(f"{c}" if v == 1 else f"{c}:{v}")
            fm.write(" ".join(toks) + "\n")

    with sm_out.open("w", encoding="utf-8") as fs:
        fs.write(f"# ss-384 odd Schirokauer maps (side0: x; side1: x, x^3)\n")
        fs.write(f"{nrows} {SS384_NSM} 0x{SS384_N:x}\n")
        for _, sm in rows:
            fs.write(" ".join(f"0x{v % SS384_N:x}" for v in sm) + "\n")
    return nrows, ncols, nnz


def cmd_selftest() -> int:
    # 1. Exact C_2 signed folding check
    row = fold_relation_c2_signed(3, 1, [2, 5, 7], [11])
    # p=2 dropped; p=5: r=3 > 2 -> (0,5,2):-1; p=7: r=3 <= 3 -> (0,7,3):+1; p=11: r=3 <= 5 -> (1,11,3):+1
    assert row == {(0, 5, 2): -1, (0, 7, 3): 1, (1, 11, 3): 1}, row
    # Multiplicity accumulation: (3, 1) with p=5 twice -> (0,5,2) gets -2
    row_mult = fold_relation_c2_signed(3, 1, [5, 5], [])
    assert row_mult == {(0, 5, 2): -2}, row_mult
    # Opposite-sign cancellation: (3, 1) and (-3, 1) share orbit (0,5,2) with opposite signs (+1, -1)
    r_pos = fold_relation_c2_signed(-3, 1, [5], [])
    r_neg = fold_relation_c2_signed(3, 1, [5], [])
    assert r_pos == {(0, 5, 2): 1} and r_neg == {(0, 5, 2): -1}
    assert r_pos[(0, 5, 2)] + r_neg[(0, 5, 2)] == 0
    # Projective p | b and r == 0 dropped as sigma-fixed
    assert fold_relation_c2_signed(5, 5, [5], [5]) == {}
    assert fold_relation_c2_signed(6, 1, [3], [2]) == {}
    # Regression test: p == 2 O_{K_0} splitting (d0 == 1 mod 8, s0 = 8) produces odd column (0, 2, 0)
    r_2p = fold_relation_c2_signed(1, 8, [2], [])
    r_2n = fold_relation_c2_signed(3, 8, [2], [])
    r_2e = fold_relation_c2_signed(5, 8, [2], [])
    assert r_2p == {(0, 2, 0): 1}, r_2p
    assert r_2n == {(0, 2, 0): -3}, r_2n
    assert r_2e == {(0, 2, 0): 2}, r_2e
    assert fold_relation_c2_signed(-1, 8, [2], []) == {(0, 2, 0): -1}

    # 2. Exact SM homomorphism + antisymmetry + non-invertible guard check
    for bad_ab in ((0, 0), (SS384_N, SS384_N)):
        try:
            compute_sm_odd(*bad_ab)
            raise AssertionError(f"expected ValueError for non-invertible {bad_ab}")
        except ValueError:
            pass
    sm_a = compute_sm_odd(17, 5)
    sm_b = compute_sm_odd(23, 11)
    sm_neg = compute_sm_odd(-17, 5)
    for s in range(SS384_NSM):
        assert sm_neg[s] == (-sm_a[s]) % SS384_N, (s, sm_neg[s], sm_a[s])
    # Verify exact multiplication homomorphism in both rings mod N^2
    prod0 = _poly_mul_mod([17, -5], [23, -11], _F0, SS384_N2)
    pw0 = _poly_pow_mod(prod0, _EXP_N2M1, _F0, SS384_N2)
    assert ((pw0[1] // SS384_N) % SS384_N) == (sm_a[0] + sm_b[0]) % SS384_N
    prod1 = _poly_mul_mod([17, -5, 0, 0], [23, -11, 0, 0], _F1, SS384_N2)
    pw1 = _poly_pow_mod(prod1, _EXP_N2M1, _F1, SS384_N2)
    assert ((pw1[1] // SS384_N) % SS384_N) == (sm_a[1] + sm_b[1]) % SS384_N
    assert ((pw1[3] // SS384_N) % SS384_N) == (sm_a[2] + sm_b[2]) % SS384_N
    # Confirm linear independence of side-1 (c1, c3) mod N
    assert (sm_a[1] * sm_b[2] - sm_a[2] * sm_b[1]) % SS384_N != 0

    # 3. Synthetic degree-2 merge preserves exact linear relation over sparse + SM cols
    c0, c1, c2 = (0, 11, 2), (0, 13, 3), (1, 17, 4)
    rows = [
        ({c0: 1, c1: 1}, list(sm_a)),
        ({c1: -1, c2: 1}, list(sm_b)),
        ({c0: 1, c2: 1}, [(sm_a[s] + sm_b[s]) % SS384_N for s in range(SS384_NSM)]),
    ]
    merged = merge_degree2(rows, max_row_weight=10)
    # After eliminating c1, row 1 becomes {c0: 1, c2: 1} with SM = sm_a + sm_b (identical to row 2!)
    assert len(merged) == 2, merged
    assert merged[0][0] == merged[1][0] and merged[0][1] == merged[1][1], merged
    # 4. Re-introduced column dedup check in merge_degree2 (no duplicate row index in by_col)
    cc, k1, k2, xx, yy, zz, ww = [(0, p, 1) for p in (11, 13, 17, 19, 23, 29, 31)]
    r_dup = [
        ({k1: -1, k2: 1, xx: 1, cc: -1}, [0, 0, 0]),
        ({k1: 1, yy: 1, cc: 1}, [0, 0, 0]),
        ({k2: -1, zz: 1, cc: 1}, [0, 0, 0]),
        ({cc: 1, ww: 1}, [0, 0, 0]),
    ]
    m_dup = merge_degree2(r_dup, max_row_weight=20)
    assert len(m_dup) == 1 and all(cc not in sp for sp, _ in m_dup), m_dup
    # 5. export_bwc_u384 safe trim never emits empty columns (and rejects under-determined)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        mp, sp_ = Path(td) / "t.mat", Path(td) / "t.sm"
        cA, cB = (0, 11, 2), (0, 13, 3)
        trim_rows = [({cA: 1}, [1, 0, 0])] * 5 + [({cA: 1, cB: 1}, [0, 1, 0])] * 2
        # 7 rows & 2 cols (all deg >= 2): safe trim drops 2 cA-only rows -> 5 rows, 2 cols (NO empty col or singleton!)
        nr, nc, _ = export_bwc_u384(trim_rows, mp, sp_, square_excess=True)
        assert nr == nc + SS384_NSM, (nr, nc)
        used = {int(tok.split(":")[0]) for ln in mp.read_text().splitlines()[2:] for tok in ln.split()[1:]}
        assert used == set(range(nc)), (used, nc)
        # Regression test: matrix where every row touches a deg-2 column (cascade-aware square trim avoids singletons & non-square failure)
        c0, c1, c2, c3, c4, c5, c6, c7 = [(0, p, 1) for p in (11, 13, 17, 19, 23, 29, 31, 37)]
        deg2_locked = [
            ({c0: 1, c4: 1}, [1, 0, 0]), ({c0: 1, c5: 1}, [0, 1, 0]),
            ({c1: 1, c4: 1}, [0, 0, 1]), ({c1: 1, c5: 1}, [1, 1, 0]),
            ({c2: 1, c4: 1}, [1, 0, 1]), ({c2: 1, c5: 1}, [0, 1, 1]),
            ({c3: 1, c4: 1}, [1, 1, 1]), ({c3: 1, c5: 1}, [2, 0, 1]),
            ({c6: 1, c4: 1}, [1, 2, 0]), ({c6: 1, c5: 1}, [0, 1, 2]),
            ({c7: 1, c4: 1}, [2, 1, 0]), ({c7: 1, c5: 1}, [1, 0, 2]),
        ]
        nr2, nc2, _ = export_bwc_u384(deg2_locked, mp, sp_, square_excess=True)
        assert nr2 == nc2 + SS384_NSM, (nr2, nc2)
        col_cnt: Counter[int] = Counter()
        for ln in mp.read_text().splitlines()[2:]:
            for tok in ln.split()[1:]:
                col_cnt[int(tok.split(":")[0])] += 1
        assert set(col_cnt.keys()) == set(range(nc2)) and all(d >= 2 for d in col_cnt.values()), col_cnt
    print("[PASS] filter_ss384 selftest: C_2 signed folding, 3 odd SMs (hom+antisym+rank+guard), merge & trim verified!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    p_run = sub.add_parser("build")
    p_run.add_argument("rels", nargs="+", type=Path, help="Input .rels / .rels.gz files")
    p_run.add_argument("--mat-out", required=True, type=Path)
    p_run.add_argument("--sm-out", required=True, type=Path)
    p_run.add_argument("--max-rels", type=int, default=0)
    p_run.add_argument("--max-weight", type=int, default=80)
    p_run.add_argument("--no-merge", action="store_true")
    p_run.add_argument("--no-trim", action="store_true")
    args = ap.parse_args()

    if args.cmd == "selftest":
        return cmd_selftest()
    if args.max_rels < 0:
        ap.error("--max-rels must be >= 0")

    raw, dups, rels = load_dedup_relations(args.rels, max_rels=args.max_rels)
    purged = purge_singletons(rels)
    print(f"[filter_ss384] raw={raw} dups={dups} uniq={len(rels)} after_purge={len(purged)}")
    if not purged:
        raise RuntimeError("no relations survived singleton purge")

    rows = [(sp, list(compute_sm_odd(a, b))) for a, b, sp in purged]
    if not args.no_merge:
        rows = merge_degree2(rows, max_row_weight=args.max_weight)
        print(f"[filter_ss384] after_merge={len(rows)} (max_weight={args.max_weight})")
    nrows, ncols, nnz = export_bwc_u384(rows, args.mat_out, args.sm_out, square_excess=not args.no_trim)
    print(f"[filter_ss384] exported nrows={nrows} ncols={ncols} nsm={SS384_NSM} nnz={nnz} -> {args.mat_out}, {args.sm_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
