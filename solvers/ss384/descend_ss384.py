#!/usr/bin/env python3
"""Clean-room MIT F_{p^2} virtual-log evaluator & descent bridge for ss-384.

Maps any linear relation (a, b) with smooth prime factorizations (p0, p1) directly to its
exact C_2-signed ideal orbit weights + 3 odd Schirokauer maps mod SS384_N, evaluates the
virtual logarithm against a bwc_u384 solution vector, and provides rational-basis
embedding of F_{p^2} = F_p[m]/(Y(m) == 0) elements z = u + v*m (for initial descent split).

Zero external dependencies (pure Python 3.9+ stdlib).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
from typing import Dict, Sequence, Tuple

try:
    from .filter_ss384 import SS384_N, SS384_NSM, SS384_P, compute_sm_odd, fold_relation_c2_signed
    from .verify_ss384_dlog import compute_dlog_from_virtual, find_common_root_m, fp2_pow, load_solution_hex
except ImportError:
    from filter_ss384 import SS384_N, SS384_NSM, SS384_P, compute_sm_odd, fold_relation_c2_signed
    from verify_ss384_dlog import compute_dlog_from_virtual, find_common_root_m, fp2_pow, load_solution_hex


def fp2_to_m_basis(z: Tuple[int, int], m: Tuple[int, int] | None = None) -> Tuple[int, int]:
    """Express z = z0 + z1*t in F_{p^2} in the polynomial basis z = u + v*m (where m = (0, s))."""
    if m is None:
        m = find_common_root_m()
    m0, m1 = m[0] % SS384_P, m[1] % SS384_P
    if m0 != 0 or m1 == 0:
        raise ValueError("expected purely imaginary root m = (0, s) mod p with s != 0")
    return z[0] % SS384_P, (z[1] * pow(m1, -1, SS384_P)) % SS384_P


def eval_virtual_log_rel(
    a: int, b: int,
    p0: Sequence[int], p1: Sequence[int],
    col_logs: Dict[Tuple[int, int, int], int],
    sm_logs: Sequence[int],
) -> int:
    """Evaluate virtual log of (a - b*m) mod SS384_N from recovered ideal & SM logs."""
    if len(sm_logs) != SS384_NSM:
        raise ValueError(f"expected {SS384_NSM} SM logs, got {len(sm_logs)}")
    folded = fold_relation_c2_signed(a, b, p0, p1)
    acc = 0
    for key, w in folded.items():
        if key not in col_logs:
            raise KeyError(f"ideal orbit {key} missing from factor-base log map (needs descent)")
        acc = (acc + w * col_logs[key]) % SS384_N
    sms = compute_sm_odd(a, b)
    for s_idx in range(SS384_NSM):
        acc = (acc + sms[s_idx] * sm_logs[s_idx]) % SS384_N
    return acc


def load_col_map(col_map_path: Path, sol_path: Path) -> Tuple[Dict[Tuple[int, int, int], int], Tuple[int, int, int]]:
    """Load `col_idx side p r` map paired with bwc_u384 solution vector."""
    sol = load_solution_hex(sol_path)
    if len(sol) < SS384_NSM:
        raise ValueError(f"solution len {len(sol)} < SS384_NSM ({SS384_NSM})")
    if not any(sol):
        raise ValueError("solution vector is identically zero")
    n_ideal_cols = len(sol) - SS384_NSM
    col_logs: Dict[Tuple[int, int, int], int] = {}
    seen_idx: set[int] = set()
    for line in col_map_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) != 4:
            raise ValueError(f"bad col_map entry (expected 4 fields): {s}")
        idx_s, side_s, p_s, r_s = parts
        idx, side, p, r = int(idx_s), int(side_s), int(p_s), int(r_s)
        if idx < 0 or side not in (0, 1) or p <= 2 or (p % 2 == 0) or not (1 <= r <= p // 2):
            raise ValueError(f"bad or unfolded C_2 col_map entry: {s}")
        if idx >= n_ideal_cols:
            raise ValueError(f"col_map idx {idx} out of range for sol len {len(sol)}")
        if idx in seen_idx:
            raise ValueError(f"duplicate col_map idx: {idx}")
        key = (side, p, r)
        if key in col_logs:
            raise ValueError(f"duplicate col_map ideal orbit: {key}")
        seen_idx.add(idx)
        col_logs[key] = sol[idx]
    if not seen_idx:
        raise ValueError("col_map contains no ideal entries")
    if len(seen_idx) != n_ideal_cols:
        raise ValueError(f"col_map has {len(seen_idx)} ideal cols, expected {n_ideal_cols}")
    sm_logs = (sol[-3], sol[-2], sol[-1])
    return col_logs, sm_logs


def cmd_selftest() -> int:
    # 1. Exact F_{p^2} -> m-basis round-trip
    m = find_common_root_m()
    z = (123456789, 987654321)
    u, v = fp2_to_m_basis(z, m)
    rebuilt = ((u + v * m[0]) % SS384_P, (v * m[1]) % SS384_P)
    assert rebuilt == z, (rebuilt, z)

    # 2. Check exact virtual-log additivity on (17, 5) and (-17, 5) (antisymmetry under sigma!)
    # Note: 5 | b=5 is projective and dropped by fold_relation_c2_signed;
    #   side 0: 17 * 5^{-1} mod 7 = 5 -> orbit (0, 7, min(5, 2)) = (0, 7, 2)
    #   side 1: 17 * 5^{-1} mod 11 = 10 -> orbit (1, 11, min(10, 1)) = (1, 11, 1)
    sm_logs = (101, 202, 303)
    col_logs = {(0, 7, 2): 888, (1, 11, 1): 999}
    v_pos = eval_virtual_log_rel(17, 5, [5, 7], [11], col_logs, sm_logs)
    v_neg = eval_virtual_log_rel(-17, 5, [5, 7], [11], col_logs, sm_logs)
    assert (v_pos + v_neg) % SS384_N == 0, (v_pos, v_neg)
    assert v_pos != 0

    # 3. Round-trip with compute_dlog_from_virtual on real subgroup element G_N
    g = fp2_pow((2, 1), 4 * (SS384_P - 1))
    sec = 0xfeedfacecafebabe % SS384_N
    h = fp2_pow(g, sec)
    k = compute_dlog_from_virtual(v_pos, (sec * v_pos) % SS384_N, g, h)
    assert k == sec

    # 4. Validation checks for fp2_to_m_basis & load_col_map
    assert fp2_to_m_basis(z, (SS384_P, 1)) == fp2_to_m_basis(z, (0, 1))
    for bad_m in ((1, 1), (0, SS384_P)):
        try:
            fp2_to_m_basis(z, bad_m)
            raise AssertionError(f"expected ValueError for m={bad_m}")
        except ValueError:
            pass
    with tempfile.TemporaryDirectory() as td:
        sol_p = Path(td) / "sol.txt"
        cmap_p = Path(td) / "col.map"
        sol_p.write_text("0x378\n0x3e7\n0x65\n0xca\n0x12f\n", encoding="utf-8")
        cmap_p.write_text("0 0 7 2\n1 1 11 1\n", encoding="utf-8")
        cl, sml = load_col_map(cmap_p, sol_p)
        assert cl == {(0, 7, 2): 888, (1, 11, 1): 999} and sml == (101, 202, 303)
        for bad_txt in (
            "# only comment\n",
            "0 0 7 2\n",           # missing col 1
            "0 0 7 5\n1 1 11 1\n", # unfolded r > p//2
            "0 0 2 1\n1 1 11 1\n", # even p == 2
        ):
            cmap_p.write_text(bad_txt, encoding="utf-8")
            try:
                load_col_map(cmap_p, sol_p)
                raise AssertionError(f"expected ValueError for {bad_txt!r}")
            except ValueError:
                pass
        sol_p.write_text("0x0\n0x0\n0x0\n0x0\n0x0\n", encoding="utf-8")
        cmap_p.write_text("0 0 7 2\n1 1 11 1\n", encoding="utf-8")
        try:
            load_col_map(cmap_p, sol_p)
            raise AssertionError("expected ValueError for zero solution")
        except ValueError:
            pass
    print("[PASS] descend_ss384 selftest: F_{p^2} m-basis, sigma=-1 virtual-log antisym, & dlog round-trip OK!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    args = ap.parse_args()
    if args.cmd == "selftest":
        return cmd_selftest()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
