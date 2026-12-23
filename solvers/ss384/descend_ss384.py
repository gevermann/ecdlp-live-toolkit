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
import math
from pathlib import Path
import random
import tempfile
from typing import Dict, List, Sequence, Tuple

try:
    from .filter_ss384 import (
        SS384_C0,
        SS384_C2,
        SS384_C4,
        SS384_N,
        SS384_NSM,
        SS384_P,
        SS384_Y0,
        SS384_Y2,
        compute_sm_odd,
        fold_relation_c2_signed,
    )
    from .verify_ss384_dlog import (
        compute_dlog_from_virtual,
        find_common_root_m,
        fp2_mul,
        fp2_pow,
        load_solution_hex,
    )
except ImportError:
    from filter_ss384 import (
        SS384_C0,
        SS384_C2,
        SS384_C4,
        SS384_N,
        SS384_NSM,
        SS384_P,
        SS384_Y0,
        SS384_Y2,
        compute_sm_odd,
        fold_relation_c2_signed,
    )
    from verify_ss384_dlog import (
        compute_dlog_from_virtual,
        find_common_root_m,
        fp2_pow,
        fp2_mul,
        load_solution_hex,
    )


def fp2_to_m_basis(z: Tuple[int, int], m: Tuple[int, int] | None = None) -> Tuple[int, int]:
    """Express z = z0 + z1*t in F_{p^2} in the polynomial basis z = u + v*m (where m = (0, s))."""
    if m is None:
        m = find_common_root_m()
    m0, m1 = m[0] % SS384_P, m[1] % SS384_P
    if m0 != 0 or m1 == 0:
        raise ValueError("expected purely imaginary root m = (0, s) mod p with s != 0")
    return z[0] % SS384_P, (z[1] * pow(m1, -1, SS384_P)) % SS384_P


def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin for n < 2^64 (strong probabilistic test for larger n)."""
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
            continue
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


def verify_rel_factors(a: int, b: int, p0: Sequence[int], p1: Sequence[int]) -> None:
    """Verify p0, p1 are positive prime factorizations matching |F0(a, b)| and |F1(a, b)|."""
    f0 = abs(SS384_Y2 * a * a + SS384_Y0 * b * b)
    f1 = abs(SS384_C4 * a**4 + SS384_C2 * a * a * b * b + SS384_C0 * b**4)
    if f0 == 0 or f1 == 0:
        raise ValueError(f"degenerate relation ({a}, {b}) has zero norm")
    for side, ps in ((0, p0), (1, p1)):
        for q in ps:
            if q < 2 or not _is_prime(q):
                raise ValueError(f"side-{side} factor {q} is not a positive prime")
    prod0 = math.prod(p0)
    prod1 = math.prod(p1)
    if prod0 != f0:
        raise ValueError(f"side-0 factor product mismatch for ({a}, {b}): {prod0} != {f0}")
    if prod1 != f1:
        raise ValueError(f"side-1 factor product mismatch for ({a}, {b}): {prod1} != {f1}")


def rational_reconstruct_half(w: int, p: int = SS384_P) -> Tuple[int, int]:
    """Find (u, v) with v > 0, gcd(|u|, v) == 1, u == v * w (mod p), and |u|, v <= ~sqrt(p).

    Since N = (p+1)/4 is coprime to p-1, any z = z0 + z1*m in F_{p^2}* has the exact same
    virtual log (mod N) as w + m (w = z0*z1^-1 mod p), and hence as u + v*m (v*w == u mod p).
    """
    if p < 3:
        raise ValueError("rational_reconstruct_half requires modulus p >= 3")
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
    if v == 0 or math.gcd(abs(u), v) != 1 or (u - v * w) % p != 0:
        raise ValueError("rational_reconstruct_half failed coprime reconstruction (non-prime p?)")
    return u, v


def _smooth_score(n: int, primes: Sequence[int]) -> Tuple[int, int]:
    """Trial-divide |n| by small primes; return (cofactor_bits, cofactor)."""
    c = abs(n)
    if c == 0:
        return 0, 0
    for q in primes:
        while c % q == 0:
            c //= q
    return c.bit_length(), c


def _small_primes(bound: int = 10000) -> List[int]:
    sieve = bytearray(b"\x01") * (bound + 1)
    sieve[0:2] = b"\x00\x00"
    for i in range(2, math.isqrt(bound) + 1):
        if sieve[i]:
            sieve[i * i : bound + 1 : i] = b"\x00" * ((bound - i * i) // i + 1)
    return [i for i, ok in enumerate(sieve) if ok]


def find_rational_split(
    z: Tuple[int, int],
    g: Tuple[int, int],
    max_tries: int = 256,
    seed: int = 0,
    m: Tuple[int, int] | None = None,
) -> Dict[str, int]:
    """Search randomized z * g^k -> u + v*m (|u|, v ~ sqrt(p)) minimizing cofactor bits."""
    if max_tries <= 0:
        raise ValueError("max_tries must be > 0")
    if m is None:
        m = find_common_root_m()
    m_sq = (m[1] * m[1]) % SS384_P
    # Check small prime divisors of the F_{p^2} norm u^2 - v^2*m^2? No: integer lift norm
    # u^2 + v^2 * (-m^2) isn't small unless we use u, v directly; score |u| and v smoothness.
    primes = _small_primes(10000)
    rng = random.Random(seed)
    best: Dict[str, int] | None = None
    for idx in range(max_tries):
        k = 0 if idx == 0 else rng.randrange(1, SS384_N)
        gk = (1, 0) if k == 0 else fp2_pow(g, k)
        zk = fp2_mul(z, gk)
        u0, v0 = fp2_to_m_basis(zk, m)
        if v0 == 0:
            continue
        w = (u0 * pow(v0, -1, SS384_P)) % SS384_P
        u, v = rational_reconstruct_half(w, SS384_P)
        if math.gcd(abs(u), v) != 1:
            continue
        bu, _ = _smooth_score(u, primes)
        bv, _ = _smooth_score(v, primes)
        score = bu + bv
        if best is None or score < best["score_bits"]:
            best = {
                "k": k,
                "u": u,
                "v": v,
                "u_bits": abs(u).bit_length(),
                "v_bits": v.bit_length(),
                "score_bits": score,
                "m_sq_mod_p": m_sq,
            }
    if best is None:
        raise RuntimeError("find_rational_split: no valid coprime (u, v) found")
    return best


def _parse_int_list(raw: str) -> List[int]:
    out: List[int] = []
    for raw_tok in raw.split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        if tok.startswith(("0x", "0X")):
            val = int(tok, 16)
        else:
            val = int(tok, 10)
        if val < 2:
            raise ValueError(f"factor must be >= 2, got {tok!r}")
        out.append(val)
    return out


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
    # 5. Rational-reconstruction initial split check: (u + v*m)^{4*(p-1)} == z^{4*(p-1)}!
    u0, v0 = fp2_to_m_basis(h, m)
    w = (u0 * pow(v0, -1, SS384_P)) % SS384_P
    u, v = rational_reconstruct_half(w, SS384_P)
    assert abs(u).bit_length() <= 192 and v.bit_length() <= 192, (abs(u).bit_length(), v.bit_length())
    assert (u - v * w) % SS384_P == 0
    cand = (u % SS384_P, (v * m[1]) % SS384_P)
    assert fp2_pow(cand, 4 * (SS384_P - 1)) == fp2_pow(h, 4 * (SS384_P - 1))
    split = find_rational_split(h, g, max_tries=16, seed=7, m=m)
    assert split["u_bits"] <= 192 and split["v_bits"] <= 192
    assert math.gcd(abs(split["u"]), split["v"]) == 1
    hk = fp2_mul(h, fp2_pow(g, split["k"]))
    cand_k = (split["u"] % SS384_P, (split["v"] * m[1]) % SS384_P)
    assert fp2_pow(cand_k, 4 * (SS384_P - 1)) == fp2_pow(hk, 4 * (SS384_P - 1))

    # 6. verify_rel_factors & _parse_int_list strict checks (reject composites, negatives, zero, bad product)
    assert _is_prime(2) and _is_prime(11) and _is_prime(SS384_N) and not _is_prime(22)
    f0_11 = abs(SS384_Y2 + SS384_Y0)
    f1_11 = abs(SS384_C4 + SS384_C2 + SS384_C0)
    for bad_p0, bad_p1 in (
        ([f0_11], [2, 11]),            # composite f0
        ([-f0_11, -1], [-22, -1]),     # negative factors
        ([f0_11 + 1], [f1_11]),        # wrong product
    ):
        try:
            verify_rel_factors(1, 1, bad_p0, bad_p1)
            raise AssertionError(f"expected ValueError for {(bad_p0, bad_p1)}")
        except ValueError:
            pass
    assert _parse_int_list("0x7, 08, 11,") == [7, 8, 11]
    try:
        _parse_int_list("-7, 11")
        raise AssertionError("expected ValueError for negative factor")
    except ValueError:
        pass
    try:
        rational_reconstruct_half(5, 15)
        raise AssertionError("expected ValueError for composite modulus")
    except ValueError:
        pass
    print("[PASS] descend_ss384 selftest: F_{p^2} m-basis, half-GCD split, sigma=-1 virtual-log antisym & dlog OK!")
    return 0


def cmd_eval_rel(args: argparse.Namespace) -> int:
    col_logs, sm_logs = load_col_map(Path(args.col_map), Path(args.sol))
    p0 = _parse_int_list(args.p0)
    p1 = _parse_int_list(args.p1)
    if args.verify_factors:
        verify_rel_factors(args.a, args.b, p0, p1)
    vlog = eval_virtual_log_rel(args.a, args.b, p0, p1, col_logs, sm_logs)
    print(f"0x{vlog:x}")
    return 0


def cmd_eval_dlog(args: argparse.Namespace) -> int:
    col_logs, sm_logs = load_col_map(Path(args.col_map), Path(args.sol))
    gp0, gp1 = _parse_int_list(args.g_p0), _parse_int_list(args.g_p1)
    hp0, hp1 = _parse_int_list(args.h_p0), _parse_int_list(args.h_p1)
    if args.verify_factors:
        verify_rel_factors(args.g_a, args.g_b, gp0, gp1)
        verify_rel_factors(args.h_a, args.h_b, hp0, hp1)
    lg = eval_virtual_log_rel(args.g_a, args.g_b, gp0, gp1, col_logs, sm_logs)
    lh = eval_virtual_log_rel(args.h_a, args.h_b, hp0, hp1, col_logs, sm_logs)
    m = find_common_root_m()
    g_elem = fp2_pow(((args.g_a) % SS384_P, (-args.g_b * m[1]) % SS384_P), 4 * (SS384_P - 1))
    h_elem = fp2_pow(((args.h_a) % SS384_P, (-args.h_b * m[1]) % SS384_P), 4 * (SS384_P - 1))
    k = compute_dlog_from_virtual(lg, lh, g_elem, h_elem)
    print(f"0x{k:x}")
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    z = (int(args.re, 0) % SS384_P, int(args.im, 0) % SS384_P)
    g = fp2_pow((int(args.g_re, 0) % SS384_P, int(args.g_im, 0) % SS384_P), 4 * (SS384_P - 1))
    if g in ((0, 0), (1, 0)) or fp2_pow(g, SS384_N) != (1, 0):
        raise ValueError("generator must project to a nontrivial element of G_N")
    res = find_rational_split(z, g, max_tries=args.tries, seed=args.seed)
    print(
        f"k=0x{res['k']:x} u={res['u']} v={res['v']} "
        f"u_bits={res['u_bits']} v_bits={res['v_bits']} score_bits={res['score_bits']}"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")

    p_er = sub.add_parser("eval-rel")
    p_er.add_argument("--col-map", required=True)
    p_er.add_argument("--sol", required=True)
    p_er.add_argument("--a", type=int, required=True)
    p_er.add_argument("--b", type=int, required=True)
    p_er.add_argument("--p0", required=True, help="Comma-separated side-0 prime factors")
    p_er.add_argument("--p1", required=True, help="Comma-separated side-1 prime factors")
    p_er.add_argument("--verify-factors", action="store_true")

    p_ed = sub.add_parser("eval-dlog")
    p_ed.add_argument("--col-map", required=True)
    p_ed.add_argument("--sol", required=True)
    p_ed.add_argument("--g-a", type=int, required=True)
    p_ed.add_argument("--g-b", type=int, required=True)
    p_ed.add_argument("--g-p0", required=True)
    p_ed.add_argument("--g-p1", required=True)
    p_ed.add_argument("--h-a", type=int, required=True)
    p_ed.add_argument("--h-b", type=int, required=True)
    p_ed.add_argument("--h-p0", required=True)
    p_ed.add_argument("--h-p1", required=True)
    p_ed.add_argument("--verify-factors", action="store_true")

    p_sp = sub.add_parser("split")
    p_sp.add_argument("--re", required=True)
    p_sp.add_argument("--im", required=True)
    p_sp.add_argument("--g-re", default="2")
    p_sp.add_argument("--g-im", default="1")
    p_sp.add_argument("--tries", type=int, default=256)
    p_sp.add_argument("--seed", type=int, default=0)

    args = ap.parse_args()
    if args.cmd == "selftest":
        return cmd_selftest()
    if args.cmd == "eval-rel":
        return cmd_eval_rel(args)
    if args.cmd == "eval-dlog":
        return cmd_eval_dlog(args)
    if args.cmd == "split":
        return cmd_split(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
