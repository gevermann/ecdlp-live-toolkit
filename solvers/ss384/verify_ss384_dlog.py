#!/usr/bin/env python3
"""Clean-room MIT nullspace verifier & F_{p^2} log-extraction helper for ss-384.

Verifies a bwc_u384 nullspace vector (--sol) against the exported (.mat, .sm) system
mod SS384_N = (P + 1) // 4, checks exact F_{p^2} = F_p[t]/(t^2 + 1) curve/pairing root
embedding (Y(m) == c(m) == 0, m^p == -m), and provides a verified log_g(h) mod N helper.

Zero external dependencies (pure Python 3.9+ stdlib).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

try:
    from .filter_ss384 import SS384_C0, SS384_C2, SS384_C4, SS384_N, SS384_NSM, SS384_P, SS384_Y0, SS384_Y2
except ImportError:
    from filter_ss384 import SS384_C0, SS384_C2, SS384_C4, SS384_N, SS384_NSM, SS384_P, SS384_Y0, SS384_Y2


def fp2_mul(a: Tuple[int, int], b: Tuple[int, int], p: int = SS384_P) -> Tuple[int, int]:
    """Multiply in F_{p^2} = F_p[t]/(t^2 + 1)."""
    return (a[0] * b[0] - a[1] * b[1]) % p, (a[0] * b[1] + a[1] * b[0]) % p


def fp2_pow(a: Tuple[int, int], e: int, p: int = SS384_P) -> Tuple[int, int]:
    if e < 0:
        raise ValueError(f"fp2_pow: negative exponent {e}")
    res = (1, 0)
    base = (a[0] % p, a[1] % p)
    while e > 0:
        if e & 1:
            res = fp2_mul(res, base, p)
        base = fp2_mul(base, base, p)
        e >>= 1
    return res


def fp2_frob(a: Tuple[int, int], p: int = SS384_P) -> Tuple[int, int]:
    """Frobenius in F_{p^2} = F_p[t]/(t^2 + 1) for p == 3 (mod 4): t^p = -t."""
    return a[0] % p, (-a[1]) % p


def find_common_root_m() -> Tuple[int, int]:
    """Return m = s * t in F_{p^2} satisfying Y(m) == 0, c(m) == 0, and m^p == -m."""
    rhs = (-SS384_Y0 * pow(SS384_Y2, -1, SS384_P)) % SS384_P
    s_sq = (-rhs) % SS384_P
    if pow(s_sq, (SS384_P - 1) // 2, SS384_P) != 1:
        raise RuntimeError("(-rhs) is not a quadratic residue mod P")
    s = pow(s_sq, (SS384_P + 1) // 4, SS384_P)
    m = (0, s)
    m2 = fp2_mul(m, m)
    m4 = fp2_mul(m2, m2)
    y_val = (SS384_Y2 * m2[0] + SS384_Y0) % SS384_P, (SS384_Y2 * m2[1]) % SS384_P
    c_val = (SS384_C4 * m4[0] + SS384_C2 * m2[0] + SS384_C0) % SS384_P, (SS384_C4 * m4[1] + SS384_C2 * m2[1]) % SS384_P
    if y_val != (0, 0) or c_val != (0, 0):
        raise RuntimeError("common root m check failed")
    if fp2_frob(m) != ((-m[0]) % SS384_P, (-m[1]) % SS384_P):
        raise RuntimeError("Frobenius(m) != -m")
    return m


def load_solution_hex(path: Path) -> List[int]:
    vals: List[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        v = int(s, 16)
        if not (0 <= v < SS384_N):
            raise ValueError(f"solution entry out of range [0, N): {s[:32]}")
        vals.append(v)
    return vals


def verify_nullspace_files(mat_path: Path, sm_path: Path, sol_path: Path) -> Tuple[int, int]:
    """Verify M_aug * v == 0 (mod SS384_N) and v != 0 exactly on host."""
    sol = load_solution_hex(sol_path)
    if not any(v != 0 for v in sol):
        raise ValueError("solution vector is identically zero")

    mat_lines = [ln.strip() for ln in mat_path.read_text(encoding="utf-8").splitlines()
                 if ln.strip() and not ln.strip().startswith("#")]
    sm_lines = [ln.strip() for ln in sm_path.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.strip().startswith("#")]
    if not mat_lines or not sm_lines:
        raise ValueError("empty .mat or .sm file")
    nr, nc = map(int, mat_lines[0].split())
    if nr <= 0 or nc < 0:
        raise ValueError(f"invalid matrix dimensions: nrows={nr}, ncols={nc}")
    snr, nsm_s, mod_tok = sm_lines[0].split()
    nsm = int(nsm_s)
    if int(snr) != nr or nsm != SS384_NSM or int(mod_tok, 16) != SS384_N:
        raise ValueError("SM header mismatch")
    if len(sol) != nc + nsm:
        raise ValueError(f"solution len {len(sol)} != ncols+nsm ({nc + nsm})")
    if len(mat_lines) - 1 != nr or len(sm_lines) - 1 != nr:
        raise ValueError("row count mismatch")

    for r in range(nr):
        toks = mat_lines[r + 1].split()
        k = int(toks[0])
        if k < 0 or len(toks) - 1 != k:
            raise ValueError(f"truncated mat row {r}")
        acc = 0
        for tok in toks[1:]:
            if ":" in tok:
                cs, vs = tok.split(":", 1)
                c, w = int(cs), int(vs)
            else:
                c, w = int(tok), 1
            if not (0 <= c < nc):
                raise ValueError(f"row {r}: column index {c} out of range [0, {nc})")
            acc = (acc + w * sol[c]) % SS384_N
        sm_toks = sm_lines[r + 1].split()
        if len(sm_toks) != nsm:
            raise ValueError(f"truncated sm row {r}")
        for s_idx, st in enumerate(sm_toks):
            sv = int(st, 16)
            if not (0 <= sv < SS384_N):
                raise ValueError(f"row {r} sm[{s_idx}]: entry out of range [0, N)")
            acc = (acc + sv * sol[nc + s_idx]) % SS384_N
        if acc != 0:
            raise ValueError(f"residual nonzero at row {r}: {acc}")
    return nr, nc


def compute_dlog_from_virtual(log_g_virt: int, log_h_virt: int,
                              g_elem: Tuple[int, int], h_elem: Tuple[int, int]) -> int:
    """Recover k = log_g(h) mod N from virtual logs and verify g^k == h in G_N."""
    gn = (g_elem[0] % SS384_P, g_elem[1] % SS384_P)
    if gn == (1, 0) or fp2_pow(gn, SS384_N) != (1, 0):
        raise ValueError("g_elem is not a nontrivial element of prime-order subgroup G_N")
    if log_g_virt % SS384_N == 0:
        raise ValueError("generator virtual log is 0 mod N")
    k = (log_h_virt * pow(log_g_virt, -1, SS384_N)) % SS384_N
    if fp2_pow(gn, k) != (h_elem[0] % SS384_P, h_elem[1] % SS384_P):
        raise ValueError("verified exponent check g^k == h FAILED in F_{p^2}")
    return k


def cmd_selftest() -> int:
    import tempfile
    # 1. Exact F_{p^2} common root m and Frobenius(m) == -m check
    m = find_common_root_m()
    # Project element into prime-order-N subgroup G_N (cofactor = (P^2 - 1) / N = 4 * (P - 1))
    g = fp2_pow((2, 1), 4 * (SS384_P - 1))
    assert fp2_pow(g, SS384_N) == (1, 0) and g != (1, 0)
    secret = 0x123456789abcdef0123456789abcdef % SS384_N
    h = fp2_pow(g, secret)
    scale = 9876543210123456789 % SS384_N
    k = compute_dlog_from_virtual(scale, (secret * scale) % SS384_N, g, h)
    assert k == secret

    # 2. Exact .mat + .sm + .sol nullspace verifier check
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        mat_p, sm_p, sol_p = td_p / "t.mat", td_p / "t.sm", td_p / "t.sol"
        # Build 4 x (1 + 3SM) consistent system for planted secret v
        v = [11, 22, 33, 44]
        sm_rows = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [2, 1, 5]]
        ws = [1, -1, 2, 3]
        mat_lines = ["# test", "4 1"]
        sm_lines = ["# test", f"4 {SS384_NSM} 0x{SS384_N:x}"]
        for w, smr in zip(ws, sm_rows):
            # Adjust smr[0] so w*v[0] + sum smr*v[1:] == 0 mod N
            rem = (w * v[0] + smr[1] * v[2] + smr[2] * v[3]) % SS384_N
            s0 = ((-rem) * pow(v[1], -1, SS384_N)) % SS384_N
            mat_lines.append(f"1 0:{w}")
            sm_lines.append(f"0x{s0:x} 0x{smr[1]:x} 0x{smr[2]:x}")
        mat_p.write_text("\n".join(mat_lines) + "\n")
        sm_p.write_text("\n".join(sm_lines) + "\n")
        sol_p.write_text("\n".join(f"0x{x:x}" for x in v) + "\n")
        nr, nc = verify_nullspace_files(mat_p, sm_p, sol_p)
        assert (nr, nc) == (4, 1)

    print(f"[PASS] verify_ss384_dlog selftest: m^p=-m, g^N=1, log_g(h) check, and nullspace verifier OK (m[1] bitlen={m[1].bit_length()})!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    pv = sub.add_parser("verify")
    pv.add_argument("--mat", required=True, type=Path)
    pv.add_argument("--sm", required=True, type=Path)
    pv.add_argument("--sol", required=True, type=Path)
    args = ap.parse_args()
    if args.cmd == "selftest":
        return cmd_selftest()
    nr, nc = verify_nullspace_files(args.mat, args.sm, args.sol)
    print(f"[PASS] verified M_aug * v == 0 (mod SS384_N) for {nr} rows, {nc} ideal cols + {SS384_NSM} SMs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
