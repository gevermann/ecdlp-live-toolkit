#!/usr/bin/env python3
"""Clean-room MIT C_6/Phi_6 relation merger, singleton purge, deg-2 Z[omega_6] merge,
and .phi6/.sm exporter for MNT6-159 SexTNFS (Mp2d14 and Phi_8).

Reads raw 6D relation lines (produced by sieve + cofac128):
  a0,a1,a2,b0,b1,b2 : ell_g1,ell_g2,... : ell_f1,ell_f2,...
(hex or decimal primes via --base {10,16}; default 16), deduplicates by canonical +-(a,b),
applies exact C_6 Galois orbit folding (Z[omega_6], omega_6 = -M mod R, omega_6^2 = omega_6 - 1),
drops provably free ideals, computes the 3 dense omega_6^1-eigenspace Pi_6 SM columns mod R,
runs iterative singleton purge + exact unit-weight degree-2 merge over Z[omega_6] (rotating by
omega_6^{d_j} with zero fill-in blowup), trims safely to a square augmented matrix
nrows == ncols + 3, and exports .phi6 + .sm + optional .colmap for solvers/bwc_gfr.

Zero external dependencies (pure Python 3.9+ stdlib).
"""
import argparse
from collections import deque
import gzip
import math
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import mnt6_159_algebra as alg
import collect_mnt6_159 as col_mod

# In Z[omega_6], omega_6 = p mod R = -M mod R satisfies omega_6^2 = omega_6 - 1, omega_6^3 = -1.
OMEGA6 = (-alg.M_PARAM) % alg.R
assert pow(OMEGA6, 2, alg.R) == (OMEGA6 - 1) % alg.R
assert pow(OMEGA6, 3, alg.R) == (alg.R - 1) % alg.R
OMEGA6_POWS = [pow(OMEGA6, j, alg.R) for j in range(6)]


def zphi6_add(x, y):
    return (x[0] + y[0], x[1] + y[1])


def zphi6_sub(x, y):
    return (x[0] - y[0], x[1] - y[1])


def zphi6_mul_unit(x, sgn, j):
    """Multiply (a0, a1) in Z[omega_6] by sgn * omega_6^j (sgn in {-1, +1}, j in 0..5)."""
    a0, a1 = x
    j %= 6
    if j >= 3:
        sgn = -sgn
        j -= 3
    if j == 0:
        r0, r1 = a0, a1
    elif j == 1:
        # (a0 + a1*w)*w = -a1 + (a0 + a1)*w
        r0, r1 = -a1, a0 + a1
    else:
        # (a0 + a1*w)*(w - 1) = (-a0 - a1) + a0*w
        r0, r1 = -a0 - a1, a0
    return (r0, r1) if sgn > 0 else (-r0, -r1)


def zphi6_as_unit(x):
    """If x in Z[omega_6] is one of the 6 units {+-1, +-w, +-w^2}, return (sgn, j); else None."""
    units = {
        (1, 0): (1, 0),
        (0, 1): (1, 1),
        (-1, 1): (1, 2),
        (-1, 0): (-1, 0),
        (0, -1): (-1, 1),
        (1, -1): (-1, 2),
    }
    return units.get(x)


def zphi6_to_mod_r(x):
    return (x[0] + x[1] * OMEGA6) % alg.R


def zphi6_to_triples(col, x):
    """Convert (a0, a1) = a0 + a1*omega_6 into 0..2 .phi6 (col, j, val) triples (j in {0, 1})."""
    out = []
    if x[0] != 0:
        out.append((col, 0, x[0]))
    if x[1] != 0:
        out.append((col, 1, x[1]))
    return out


def j_exp_to_zphi6(j, mult):
    """Convert mult * omega_6^j (j in 0..5) to exact (a0, a1) in Z[omega_6]."""
    return zphi6_mul_unit((mult, 0), 1, j)


def _open_maybe_gz(path):
    if path.endswith(".gz"):
        return gzip.open(path, "rt")
    return open(path, "r")


def parse_rel6d_line(line, base=16):
    s = line.strip()
    if not s or s.startswith("#"):
        return None
    parts = s.split(":")
    if len(parts) != 3:
        raise ValueError(f"expected 3 colon-separated fields, got {len(parts)}: {s[:80]}")
    coords = tuple(int(tok.strip(), 10) for tok in parts[0].split(","))
    if len(coords) != 6:
        raise ValueError(f"expected 6 coordinates a0,a1,a2,b0,b1,b2, got {len(coords)}")

    def parse_plist(chunk):
        out = []
        for tok in chunk.split(","):
            t = tok.strip()
            if t:
                p = int(t, base)
                if p < 2:
                    raise ValueError(f"invalid prime {p}")
                out.append(p)
        return out

    return coords, parse_plist(parts[1]), parse_plist(parts[2])


def canon_ab6(ab):
    for x in ab:
        if x != 0:
            return tuple(-v for v in ab) if x < 0 else ab
    return ab


def fold_relation_phi6(ab, pg_list, pf_list, poly="mp2d14", strict=True, root_cache=None, ideal_cache=None, free_cache=None):
    """Fold a single 6D relation into a sparse Z[omega_6] dict {col_key: (a0, a1)}."""
    if poly not in ("phi8", "mp2d14"):
        raise ValueError(f"unsupported poly: {poly}")
    a, b = ab[0:3], ab[3:6]
    is_free_lin = alg.is_free_linear_phi8 if poly == "phi8" else alg.is_free_linear_d14
    ideal_map = alg.ideal_map_phi8 if poly == "phi8" else alg.ideal_map_d14

    acc = {}
    for side, plist, sgn in ((0, pg_list, 1), (1, pf_list, -1)):
        counts = {}
        for p in plist:
            counts[p] = counts.get(p, 0) + 1
        for ell, exp_e in counts.items():
            # Check provably free primes BEFORE Cantor-Zassenhaus root finding.
            if free_cache is not None:
                fk = (poly, side, ell)
                fl = free_cache.get(fk)
                if fl is None:
                    fl = is_free_lin(side, ell)
                    free_cache[fk] = fl
            else:
                fl = is_free_lin(side, ell)
            if fl:
                continue
            matched = col_mod._match_dividing_ideal(side, ell, a, b, exp_e, poly=poly, root_cache=root_cache)
            if matched is None:
                if strict:
                    raise ValueError(f"unmatched non-free prime {ell} on side {side} for ab={ab}")
                continue
            for wl, rl, mult in matched:
                if ideal_cache is not None:
                    ik = (poly, side, ell, wl, rl)
                    im = ideal_cache.get(ik)
                    if im is None:
                        ck, oj, _c0c1, is_free, _meta = ideal_map(side, ell, wl, rl)
                        im = (ck, oj, is_free)
                        ideal_cache[ik] = im
                    else:
                        ck, oj, is_free = im
                else:
                    ck, oj, _c0c1, is_free, _meta = ideal_map(side, ell, wl, rl)
                if is_free:
                    continue
                term = zphi6_mul_unit((sgn * mult, 0), 1, oj)
                prev = acc.get(ck, (0, 0))
                nxt = zphi6_add(prev, term)
                if nxt == (0, 0):
                    acc.pop(ck, None)
                else:
                    acc[ck] = nxt
    return acc


def compute_sm_triple(ab, poly="mp2d14"):
    """Compute exact 3-element omega_6^1-eigenspace Pi_6 SM projection mod R (side0=+1, side1=-1)."""
    a, b = ab[0:3], ab[3:6]
    is_q_dep = (
        a[0] * b[1] == a[1] * b[0]
        and a[0] * b[2] == a[2] * b[0]
        and a[1] * b[2] == a[2] * b[1]
    )
    if is_q_dep:
        eval_fn = alg.eval_norms if poly == "phi8" else alg.eval_norms_d14
        ng, nf = eval_fn(a, b)
        if math.gcd(abs(ng), alg.R) != 1 or math.gcd(abs(nf), alg.R) != 1:
            raise ValueError("relation norm shares factor with R")
        return (0, 0, 0)
    sm_g_fn = alg.sm_g_proj6 if poly == "phi8" else alg.sm_g_proj6_d14
    sm_f_fn = alg.sm_f_proj6 if poly == "phi8" else alg.sm_f_proj6_d14
    sg = sm_g_fn(a, b) % alg.R
    sf = sm_f_fn(a, b)
    return (sg, (-sf[0]) % alg.R, (-sf[1]) % alg.R)


def purge_singletons(rows):
    """Iterative 2-core singleton purge on list of sparse dicts (returns surviving indices)."""
    alive = [bool(r) for r in rows]
    col_rows = {}
    for i, r in enumerate(rows):
        if not alive[i]:
            continue
        for c in r:
            col_rows.setdefault(c, set()).add(i)
    stack = [c for c, s in col_rows.items() if len(s) == 1]
    while stack:
        c = stack.pop()
        s = col_rows.get(c)
        if not s or len(s) != 1:
            continue
        ri = next(iter(s))
        if not alive[ri]:
            continue
        alive[ri] = False
        for ec in list(rows[ri].keys()):
            es = col_rows.get(ec)
            if es is not None:
                es.discard(ri)
                if len(es) == 1:
                    stack.append(ec)
    return [i for i, a in enumerate(alive) if a]


def merge_deg2_phi6(rows, sms, max_weight=120, max_coeff=1000, max_passes=64):
    """Iterative multi-pass unit-weight degree-2 merge over Z[omega_6], preserving both sparse and dense SM invariants.

    For column k appearing in exactly 2 live rows (i0, i1) with unit Z[omega_6] coefficients
    (s0 * w^{j0}) and (s1 * w^{j1}):
      row_i1' = row_i1 - (s1 * s0) * w^{(j1 - j0) mod 6} * row_i0
      sm_i1'  = (sm_i1 - (s1 * s0) * OMEGA6_POWS[(j1 - j0) mod 6] * sm_i0) mod R
    """
    alive = [bool(r) for r in rows]
    col_rows = {}
    for i, r in enumerate(rows):
        if alive[i]:
            for c in r:
                col_rows.setdefault(c, set()).add(i)
    merges = 0
    q = deque(sorted(k for k, s in col_rows.items() if len(s) == 2))
    for _ in range(max_passes):
        if not q:
            break
        pass_merges = 0
        next_q = deque()
        next_in_q = set()
        while q:
            k = q.popleft()
            s_set = col_rows.get(k)
            if not s_set or len(s_set) != 2:
                continue
            live = sorted(s_set)
            i0, i1 = live[0], live[1]
            if not (alive[i0] and alive[i1]):
                continue
            u0 = zphi6_as_unit(rows[i0][k])
            u1 = zphi6_as_unit(rows[i1][k])
            if u0 is None or u1 is None:
                continue
            s0, j0 = u0
            s1, j1 = u1
            s = s1 * s0
            dj = (j1 - j0) % 6
            # Compute candidate row_i1' = row_i1 - s * w^{dj} * row_i0
            cand = dict(rows[i1])
            ok = True
            for c, v0 in rows[i0].items():
                sub_v = zphi6_mul_unit(v0, s, dj)
                nv = zphi6_sub(cand.get(c, (0, 0)), sub_v)
                if abs(nv[0]) > max_coeff or abs(nv[1]) > max_coeff:
                    ok = False
                    break
                if nv == (0, 0):
                    cand.pop(c, None)
                else:
                    cand[c] = nv
            if not ok or len(cand) > max_weight:
                continue
            old_i0 = rows[i0]
            old_i1 = rows[i1]
            # Empty cancellation (cand == {}) retires both linearly dependent rows cleanly.
            if not cand:
                for c in old_i1:
                    col_rows[c].discard(i1)
                for c in old_i0:
                    col_rows[c].discard(i0)
                rows[i1] = {}
                rows[i0] = {}
                alive[i1] = False
                alive[i0] = False
                for c in old_i0:
                    if len(col_rows[c]) == 2 and c not in next_in_q:
                        next_q.append(c)
                        next_in_q.add(c)
                for c in old_i1:
                    if len(col_rows[c]) == 2 and c not in next_in_q:
                        next_q.append(c)
                        next_in_q.add(c)
                merges += 1
                pass_merges += 1
                continue
            # Update SM vector identically mod R
            fac = (s * OMEGA6_POWS[dj]) % alg.R
            sms[i1] = tuple((sms[i1][t] - fac * sms[i0][t]) % alg.R for t in range(3))
            # Update incidence lists in-place and retire i0
            for c in old_i1:
                if c not in cand:
                    s_c = col_rows[c]
                    s_c.discard(i1)
                    if len(s_c) == 2 and c not in next_in_q:
                        next_q.append(c)
                        next_in_q.add(c)
            for c in old_i0:
                s_c = col_rows[c]
                s_c.discard(i0)
                if len(s_c) == 2 and c not in next_in_q:
                    next_q.append(c)
                    next_in_q.add(c)
            for c in cand:
                if c not in old_i1:
                    col_rows.setdefault(c, set()).add(i1)
                if len(col_rows[c]) == 2 and c not in next_in_q:
                    next_q.append(c)
                    next_in_q.add(c)
            rows[i1] = cand
            rows[i0] = {}
            alive[i0] = False
            merges += 1
            pass_merges += 1
        if pass_merges == 0:
            break
        q = next_q
    return [i for i, a in enumerate(alive) if a], merges


def trim_square(rows, keep, nsm=3):
    """Strict degree-preserving excess trim targeting len(keep) == ncols + nsm.

    Never blindly slices rows (which could introduce singletons or empty columns).
    """
    cdeg = {}
    for i in keep:
        for c in rows[i]:
            cdeg[c] = cdeg.get(c, 0) + 1
    target = len(cdeg) + nsm
    if len(keep) < target:
        raise RuntimeError(f"insufficient rows for square augmented matrix: {len(keep)} < {target}")
    if len(keep) == target:
        return keep
    dropped = set()
    alive_n = len(keep)
    while alive_n > target:
        progress = False
        for i in sorted(keep, key=lambda idx: len(rows[idx]), reverse=True):
            if alive_n <= target:
                break
            if i in dropped:
                continue
            if all(cdeg[c] >= 3 for c in rows[i]):
                dropped.add(i)
                alive_n -= 1
                for c in rows[i]:
                    cdeg[c] -= 1
                progress = True
        if not progress:
            raise RuntimeError(
                f"cannot trim excess without creating degree < 2 columns "
                f"(alive={alive_n}, target={target})"
            )
    return [i for i in keep if i not in dropped]


def build_and_export(inputs, phi6_out, sm_out, col_map_out=None, poly="mp2d14",
                     base=16, max_weight=120, do_purge=True, do_merge=True, do_trim=True, strict=True):
    seen_ab = set()
    col_id = {}
    col_keys = []
    rows = []
    row_abs = []
    raw_cnt = 0
    dup_cnt = 0
    root_cache = {}
    ideal_cache = {}
    free_cache = {}

    for path in inputs:
        with _open_maybe_gz(path) as fp:
            for line in fp:
                parsed = parse_rel6d_line(line, base=base)
                if parsed is None:
                    continue
                raw_cnt += 1
                ab, pg, pf = parsed
                if math.gcd(*ab) != 1:
                    if strict:
                        raise ValueError(f"non-primitive ab vector in relation: {ab}")
                    continue
                cab = canon_ab6(ab)
                if cab in seen_ab:
                    dup_cnt += 1
                    continue
                seen_ab.add(cab)
                folded = fold_relation_phi6(
                    ab, pg, pf, poly=poly, strict=strict,
                    root_cache=root_cache, ideal_cache=ideal_cache, free_cache=free_cache,
                )
                if not folded:
                    continue
                row_int = {}
                for ck, val in folded.items():
                    if ck not in col_id:
                        col_id[ck] = len(col_id)
                        col_keys.append(ck)
                    row_int[col_id[ck]] = val
                rows.append(row_int)
                row_abs.append(ab)

    if do_purge:
        keep = purge_singletons(rows)
        rows = [rows[i] for i in keep]
        row_abs = [row_abs[i] for i in keep]
    after_purge = len(rows)
    if not rows:
        raise RuntimeError(f"after_purge=0 (raw={raw_cnt}, dups={dup_cnt})")

    # Compute expensive Pi_6 SM projections ONLY for rows surviving initial singleton purge.
    sms = [compute_sm_triple(ab, poly=poly) for ab in row_abs]

    merges = 0
    if do_merge:
        while rows:
            keep, pass_m = merge_deg2_phi6(rows, sms, max_weight=max_weight)
            merges += pass_m
            rows = [rows[i] for i in keep]
            sms = [sms[i] for i in keep]
            if do_purge and rows:
                keep_p = purge_singletons(rows)
                if len(keep_p) < len(rows):
                    rows = [rows[i] for i in keep_p]
                    sms = [sms[i] for i in keep_p]
                    continue
            break
    if not rows:
        raise RuntimeError(f"after_merge=0 (raw={raw_cnt}, dups={dup_cnt}, merges={merges})")

    keep = list(range(len(rows)))
    if do_trim:
        keep = trim_square(rows, keep, nsm=3)
    rows = [rows[i] for i in keep]
    sms = [sms[i] for i in keep]

    active = sorted({c for r in rows for c in r})
    cmap = {old: new for new, old in enumerate(active)}
    ncols = len(active)
    if do_trim and len(rows) != ncols + 3:
        raise RuntimeError(f"non-square after trim: nrows={len(rows)} ncols={ncols} (need ncols+3)")

    phi6_rows = []
    for r in rows:
        triples = []
        for old_c in sorted(r.keys(), key=lambda c: cmap[c]):
            triples.extend(zphi6_to_triples(cmap[old_c], r[old_c]))
        phi6_rows.append(triples)

    os.makedirs(os.path.dirname(os.path.abspath(phi6_out)) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(sm_out)) or ".", exist_ok=True)
    try:
        nrows, exp_ncols, nnz = col_mod.export_phi6_text(
            phi6_rows, ncols, phi6_out,
            comment=f"MNT6-159 {poly} C_6/Phi_6 merged matrix (omega_6=-M mod R, side0=+1, side1=-1)",
        )
        sm_n, nsm = col_mod.export_sm_text(
            sms, sm_out, mod=alg.R,
            comment=f"MNT6-159 {poly} dense omega_6^1-eigenspace Pi_6 SM columns mod R",
        )
    except Exception:
        for p in (phi6_out, sm_out):
            if os.path.exists(p):
                try:
                    os.unlink(p)
                except OSError:
                    pass
        raise
    if col_map_out:
        cm_dir = os.path.dirname(os.path.abspath(col_map_out)) or "."
        os.makedirs(cm_dir, exist_ok=True)
        import tempfile as _tf
        fd, tmp_cm = _tf.mkstemp(prefix=".colmap_", dir=cm_dir)
        try:
            with os.fdopen(fd, "w") as fc:
                fc.write("# col_idx side ell wl rl\n")
                for new_c, old_c in enumerate(active):
                    side, ell, wl, rl = col_keys[old_c]
                    fc.write(f"{new_c} {side} {ell} {wl} {rl}\n")
            os.replace(tmp_cm, col_map_out)
        except Exception:
            try:
                os.unlink(tmp_cm)
            except OSError:
                pass
            raise

    return {
        "raw": raw_cnt,
        "dups": dup_cnt,
        "after_purge": after_purge,
        "merges": merges,
        "nrows": nrows,
        "ncols": exp_ncols,
        "nsm": nsm,
        "nnz": nnz,
        "sm_rows": sm_n,
    }


def selftest():
    # 1. Verify Z[omega_6] unit multiplication and round-trip against mod R
    rng = random.Random(159)
    for _ in range(100):
        x = (rng.randint(-50, 50), rng.randint(-50, 50))
        y = (rng.randint(-50, 50), rng.randint(-50, 50))
        sgn = rng.choice((-1, 1))
        j = rng.randrange(6)
        prod = zphi6_mul_unit(x, sgn, j)
        assert zphi6_to_mod_r(prod) == (zphi6_to_mod_r(x) * sgn * OMEGA6_POWS[j]) % alg.R
        assert zphi6_to_mod_r(zphi6_sub(x, y)) == (zphi6_to_mod_r(x) - zphi6_to_mod_r(y)) % alg.R
    for sgn in (-1, 1):
        for j in range(6):
            u = zphi6_mul_unit((1, 0), sgn, j)
            exp = (sgn, j) if j < 3 else (-sgn, j - 3)
            assert zphi6_as_unit(u) == exp, f"{(sgn, j)} -> {u} -> {zphi6_as_unit(u)} != {exp}"

    # 2. Verify algebraic conservation across purge + unit-weight deg-2 Z[omega_6] merge
    # Construct synthetic rows sharing degree-2 columns with non-trivial omega_6^j weights,
    # assign random true virtual logs v[col] mod R, compute exact RHS = sum_c x[c]*v[c] mod R,
    # merge, and verify EVERY surviving row satisfies sum_c x'[c]*v[c] == sms'[row] mod R!
    ncols = 12
    vlogs = [rng.randrange(alg.R) for _ in range(ncols)]
    rows = [
        {0: j_exp_to_zphi6(0, 1), 1: j_exp_to_zphi6(2, -1), 4: j_exp_to_zphi6(1, 1)},
        {1: j_exp_to_zphi6(5, 1), 2: j_exp_to_zphi6(1, 1), 5: j_exp_to_zphi6(3, 1)},
        {2: j_exp_to_zphi6(4, 1), 3: j_exp_to_zphi6(0, 1), 6: j_exp_to_zphi6(2, 1)},
        {0: j_exp_to_zphi6(1, 1), 3: j_exp_to_zphi6(2, 1), 4: j_exp_to_zphi6(0, 1), 5: j_exp_to_zphi6(4, 1), 6: j_exp_to_zphi6(1, -1)},
        {9: j_exp_to_zphi6(0, 1), 4: j_exp_to_zphi6(0, 1)},  # singleton col 9 -> must purge!
    ]
    sms = []
    for r in rows:
        rhs = sum(zphi6_to_mod_r(val) * vlogs[c] for c, val in r.items()) % alg.R
        sms.append((rhs, (2 * rhs) % alg.R, (3 * rhs) % alg.R))
    keep = purge_singletons(rows)
    assert len(keep) == 4 and 4 not in keep, f"purge failed: {keep}"
    rows = [rows[i] for i in keep]
    sms = [sms[i] for i in keep]
    keep2, merges = merge_deg2_phi6(rows, sms, max_weight=120)
    assert merges >= 1, f"expected >= 1 Z[omega_6] deg-2 merge, got {merges}"
    for i in keep2:
        lhs = sum(zphi6_to_mod_r(val) * vlogs[c] for c, val in rows[i].items()) % alg.R
        assert sms[i] == (lhs, (2 * lhs) % alg.R, (3 * lhs) % alg.R), "SM conservation violated!"

    # 3. Regression checks for strict=True folding on P1^2*P2 and K_3 f-side ideals,
    #    plus multi-pass merge_deg2_phi6 conservation.
    ab_p1p2 = (-20, -3, 0, 6, 1, 0)
    rc_fold = {}
    f1 = fold_relation_phi6(ab_p1p2, [13, 13, 13], [], poly="mp2d14", strict=True, root_cache=rc_fold)
    assert len(f1) >= 1, f"expected non-empty fold for P1^2*P2: {f1}"
    ab_k3f = (-7, 1, 0, -49, 0, 1)
    f2 = fold_relation_phi6(ab_k3f, [], [13] * 5, poly="mp2d14", strict=True, root_cache=rc_fold)
    # Note: (13, w-7, 6) + (13, w-7, 7) with mults (2, 1) or (1, 2) differ by Z -> -Z (omega_6^3 = -1), leaving net coeff +-1
    assert len(f2) == 1, f"expected 1 net C_6 column for K_3 f-side ideal: {f2}"

    # Multi-pass cascade test: col 1 starts at deg 4 (skipped before col 5 in pass 1);
    # merging col 5 (deg 2, rows 0 & 1) cancels col 1 in row 1 and retires row 0 -> col 1 drops to deg 2 (rows 2 & 3) and merges in pass 2!
    mp_rows = [
        {5: j_exp_to_zphi6(0, 1), 1: j_exp_to_zphi6(0, 1), 2: j_exp_to_zphi6(0, 1)},
        {5: j_exp_to_zphi6(0, 1), 1: j_exp_to_zphi6(0, 1), 3: j_exp_to_zphi6(0, 1)},
        {1: j_exp_to_zphi6(1, 1), 2: j_exp_to_zphi6(0, 1), 4: j_exp_to_zphi6(0, 1)},
        {1: j_exp_to_zphi6(2, 1), 3: j_exp_to_zphi6(1, 1), 4: j_exp_to_zphi6(2, 1)},
        {2: j_exp_to_zphi6(1, 1), 3: j_exp_to_zphi6(2, 1), 4: j_exp_to_zphi6(1, 1)},
    ]
    mp_vlogs = [rng.randrange(alg.R) for _ in range(6)]
    mp_sms = []
    for r in mp_rows:
        s = sum(zphi6_to_mod_r(v) * mp_vlogs[c] for c, v in r.items()) % alg.R
        mp_sms.append((s, (2 * s) % alg.R, (3 * s) % alg.R))
    mp_keep, mp_merges = merge_deg2_phi6(mp_rows, mp_sms, max_weight=120)
    assert mp_merges >= 2, f"expected >= 2 multi-pass merges (col 5 in pass 1, col 1 in pass 2), got {mp_merges}"
    for i in mp_keep:
        lhs = sum(zphi6_to_mod_r(v) * mp_vlogs[c] for c, v in mp_rows[i].items()) % alg.R
        assert mp_sms[i] == (lhs, (2 * lhs) % alg.R, (3 * lhs) % alg.R), "multi-pass SM conservation violated!"

    # Regression checks for dirty-queue re-enqueueing when weight shrinks (Case C),
    # membership transitions 2->1->2 (Case A), or coeff cancels (Case E2).
    cc_rows = [{0: (1, 0), 3: (1, 0)}, {2: (1, 0), 6: (1, 0), 7: (1, 0)}, {0: (1, 0), 2: (1, 0), 6: (1, 0), 7: (1, 0)}]
    cc_sms = [(0, 0, 0)] * 3
    cc_keep, cc_merges = merge_deg2_phi6(cc_rows, cc_sms, max_weight=3)
    assert cc_merges == 2 and len(cc_keep) == 1, f"Case C dirty-queue miss: merges={cc_merges} keep={cc_keep}"

    ce_rows = [{0: (1, 0), 3: (-2, 0)}, {2: (1, 0), 3: (1, 0)}, {0: (1, 0), 2: (1, 0), 3: (1, 0), 4: (1, 0)}]
    ce_sms = [(0, 0, 0)] * 3
    ce_keep, ce_merges = merge_deg2_phi6(ce_rows, ce_sms, max_weight=10, max_coeff=2)
    assert ce_merges == 2 and len(ce_keep) == 1, f"Case E2 dirty-queue miss: merges={ce_merges} keep={ce_keep}"

    # 4. Real mp2d14 ideal folding + export round-trip smoke test
    with tempfile.TemporaryDirectory() as td:
        ig, inf = col_mod.build_split_ideals(200, 200, poly="mp2d14")
        q_ell = ig[-1][0]
        # Build synthetic 6D relation line using a real divisible factor list from eval_norms_d14
        ab = (1, 1, 0, 2, -1, 1)
        ng, nf = alg.eval_norms_d14(ab[0:3], ab[3:6])
        pg_small = [p for p in col_mod._primes_upto(200) if ng % p == 0]
        pf_small = [p for p in col_mod._primes_upto(200) if nf % p == 0]
        # Verify exact SM triple + folding consistency (strict=False projects small primes only)
        rel_path = os.path.join(td, "r.rels.gz")
        with gzip.open(rel_path, "wt") as fp:
            fp.write(f"{','.join(map(str, ab))}:{','.join(hex(p)[2:] for p in pg_small)}:{','.join(hex(p)[2:] for p in pf_small)}\n")
        stats = build_and_export(
            [rel_path],
            os.path.join(td, "m.phi6"),
            os.path.join(td, "s.sm"),
            col_map_out=os.path.join(td, "c.map"),
            poly="mp2d14",
            do_purge=False,
            do_merge=False,
            do_trim=False,
            strict=False,
        )
        assert stats["nrows"] == 1 and stats["ncols"] >= 1 and stats["nnz"] >= 1 and stats["nsm"] == 3

    print(f"[PASS] merge_mnt6_159 selftest: Z[omega_6] unit algebra (100 trials), "
          f"purge+deg-2 merge conservation (merges={merges}), and gzip mp2d14 export OK!")


def main():
    ap = argparse.ArgumentParser(description="MNT6-159 C_6/Phi_6 relation merger & .phi6/.sm exporter")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("selftest")
    bp = sub.add_parser("build")
    bp.add_argument("inputs", nargs="+")
    bp.add_argument("--phi6-out", required=True)
    bp.add_argument("--sm-out", required=True)
    bp.add_argument("--col-map-out", default=None)
    bp.add_argument("--poly", choices=("phi8", "mp2d14"), default="mp2d14")
    bp.add_argument("--base", type=int, choices=(10, 16), default=16)
    bp.add_argument("--max-weight", type=int, default=120)
    bp.add_argument("--no-merge", action="store_true")
    bp.add_argument("--no-trim", action="store_true")
    bp.add_argument("--allow-unmatched", action="store_true")
    args = ap.parse_args()
    if args.cmd in (None, "selftest"):
        selftest()
        return
    stats = build_and_export(
        args.inputs,
        args.phi6_out,
        args.sm_out,
        col_map_out=args.col_map_out,
        poly=args.poly,
        base=args.base,
        max_weight=args.max_weight,
        do_merge=not args.no_merge,
        do_trim=not args.no_trim,
        strict=not args.allow_unmatched,
    )
    print(f"[merge_mnt6_159] {stats}")


if __name__ == "__main__":
    main()
