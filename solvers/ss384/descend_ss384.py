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
        is_valid_p2 = (side == 0 and p == 2 and r == 0)
        if idx < 0 or side not in (0, 1) or (not is_valid_p2 and (p <= 2 or (p % 2 == 0) or not (1 <= r <= p // 2))):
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


def int_lll_nd(basis: Sequence[Sequence[int]]) -> List[List[int]]:
    """Exact integer-scaled Bareiss LLL reduction for arbitrary modest dimension (delta = 0.99)."""
    B = [list(map(int, r)) for r in basis]
    n = len(B)
    if n <= 1:
        return B
    dim = len(B[0])

    def gs(rows: List[List[int]]) -> Tuple[List[List[int]], List[int]]:
        mu = [[0] * n for _ in range(n)]
        d = [1] * (n + 1)
        for i in range(n):
            ri = rows[i]
            for j in range(i + 1):
                rj = rows[j]
                u = sum(ri[t] * rj[t] for t in range(dim))
                for k in range(j):
                    u = (d[k + 1] * u - mu[i][k] * mu[j][k]) // d[k]
                if j < i:
                    mu[i][j] = u
                else:
                    d[i + 1] = u
        return mu, d

    mu, d = gs(B)
    k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            if 2 * abs(mu[k][j]) > d[j + 1]:
                if mu[k][j] >= 0:
                    q = (2 * mu[k][j] + d[j + 1]) // (2 * d[j + 1])
                else:
                    q = -((2 * (-mu[k][j]) + d[j + 1]) // (2 * d[j + 1]))
                if q:
                    for t in range(dim):
                        B[k][t] -= q * B[j][t]
                    mu, d = gs(B)
        if 100 * (d[k + 1] * d[k - 1] + mu[k][k - 1] * mu[k][k - 1]) >= 99 * d[k] * d[k]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            mu, d = gs(B)
            k = max(k - 1, 1)
    B.sort(key=lambda r: sum(x * x for x in r))
    return B


def fast_res_even4_deg3(c0: int, c2: int, c4: int, h0: int, h1: int, h2: int, h3: int) -> int:
    """Exact Res(c4*x^4 + c2*x^2 + c0, h3*x^3 + h2*x^2 + h1*x + h0) via y = x^2 substitution."""
    q0 = h0 * h0
    q1 = 2 * h0 * h2 - h1 * h1
    q2 = h2 * h2 - 2 * h1 * h3
    q3 = -h3 * h3
    t2 = c4 * q2 - c2 * q3
    t1 = c4 * q1 - c0 * q3
    t0 = c4 * q0
    u1 = c4 * t1 - c2 * t2
    u0 = c4 * t0 - c0 * t2
    return (c4 * u0 * u0 - c2 * u0 * u1 + c0 * u1 * u1) // (c4 * c4)


def sylvester_resultant(f_asc: Sequence[int], g_asc: Sequence[int]) -> int:
    """Exact Bareiss resultant Res(f, g) for arbitrary-degree ascending polynomials."""
    df = len(f_asc) - 1
    dg = len(g_asc) - 1
    while df > 0 and f_asc[df] == 0:
        df -= 1
    while dg > 0 and g_asc[dg] == 0:
        dg -= 1
    if df == 0:
        return f_asc[0] ** dg
    if dg == 0:
        return g_asc[0] ** df
    n = df + dg
    f_desc = [f_asc[i] for i in range(df, -1, -1)]
    g_desc = [g_asc[i] for i in range(dg, -1, -1)]
    M: List[List[int]] = []
    for r in range(dg):
        M.append([0] * r + f_desc + [0] * (dg - 1 - r))
    for r in range(df):
        M.append([0] * r + g_desc + [0] * (df - 1 - r))
    sign = 1
    prev = 1
    for k in range(n):
        if M[k][k] == 0:
            sw = next((i for i in range(k + 1, n) if M[i][k] != 0), None)
            if sw is None:
                return 0
            M[k], M[sw] = M[sw], M[k]
            sign = -sign
        piv = M[k][k]
        for i in range(k + 1, n):
            mik = M[i][k]
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * piv - mik * M[k][j]) // prev
        prev = piv
    return sign * M[n - 1][n - 1]


def _build_even42_lll_basis(
    w: int,
    dh: int,
    s2_pows: Sequence[int],
) -> List[List[int]]:
    """Build and LLL-reduce the (dh + 1)-dim Even(4,2) lattice for h(m) == V * (w + m) mod P."""
    dim = dh + 1
    lat = [[SS384_P] + [0] * (dim - 1)]
    for j in range(1, dim):
        row = [0] * dim
        pw = s2_pows[j >> 1]
        row[0] = ((-pw) % SS384_P) if (j & 1) == 0 else ((w * pw) % SS384_P)
        row[j] = 1
        lat.append(row)
    return int_lll_nd(lat)


def find_side1_lll_split(
    z: Tuple[int, int],
    g: Tuple[int, int],
    dh: int = 3,
    max_tries: int = 32,
    seed: int = 0,
    m: Tuple[int, int] | None = None,
) -> Dict[str, object]:
    """Find short degree-dh polynomial h(x) with h(m) == V * (w + m) mod P (V != 0 mod P)
    for randomized z * g^k via (dh + 1)-dim exact integer LLL, minimizing |Res(c, h)|.
    """
    if dh < 3 or (dh % 2) == 0:
        raise ValueError("dh must be an odd integer >= 3")
    if max_tries <= 0:
        raise ValueError("max_tries must be > 0")
    if m is None:
        m = find_common_root_m()
    s2 = (-m[1] * m[1]) % SS384_P
    c_poly = [SS384_C0, 0, SS384_C2, 0, SS384_C4]
    rng = random.Random(seed)
    dim = dh + 1
    half_d = (dh + 1) // 2
    s2_pows = [pow(s2, k, SS384_P) for k in range(half_d)]
    best: Dict[str, object] | None = None
    for idx in range(max_tries):
        k_exp = 0 if idx == 0 else rng.randrange(1, SS384_N)
        zk = z if k_exp == 0 else fp2_mul(z, fp2_pow(g, k_exp))
        u0, v0 = fp2_to_m_basis(zk, m)
        if v0 == 0:
            continue
        w = (u0 * pow(v0, -1, SS384_P)) % SS384_P
        B = _build_even42_lll_basis(w, dh, s2_pows)
        for hv in B:
            val_o = sum(hv[2 * j + 1] * s2_pows[j] for j in range(half_d)) % SS384_P
            if val_o == 0:
                continue  # multiple of c(x) or Y(x)
            val_e = sum(hv[2 * j] * s2_pows[j] for j in range(half_d)) % SS384_P
            if (val_e - w * val_o) % SS384_P != 0:
                raise RuntimeError("LLL vector failed h(m) == V*(w+m) mod P congruence")
            if dh == 3 and hv[3] != 0:
                rn = abs(fast_res_even4_deg3(SS384_C0, SS384_C2, SS384_C4, hv[0], hv[1], hv[2], hv[3]))
            else:
                rn = abs(sylvester_resultant(c_poly, hv))
            if rn == 0:
                continue
            r_bits = rn.bit_length()
            if best is None or r_bits < int(best["res_bits"]):  # type: ignore[arg-type]
                best = {
                    "k": k_exp,
                    "w": w,
                    "V": val_o,
                    "hv": hv,
                    "res_abs": rn,
                    "res_bits": r_bits,
                    "max_coeff_bits": max(abs(x).bit_length() for x in hv),
                }
    if best is None:
        raise RuntimeError("find_side1_lll_split: no nontrivial vector found")
    return best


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
        # Regression test: canonical p == 2 column (0, 2, 0) accepted in col_map and antisymmetric in eval_virtual_log_rel
        cmap_p.write_text("0 0 2 0\n1 1 11 1\n", encoding="utf-8")
        cl2, _ = load_col_map(cmap_p, sol_p)
        assert cl2 == {(0, 2, 0): 888, (1, 11, 1): 999}
        v2_pos = eval_virtual_log_rel(1, 8, [2], [], {(0, 2, 0): 888, (1, 11, 1): 999}, sm_logs)
        v2_neg = eval_virtual_log_rel(-1, 8, [2], [], {(0, 2, 0): 888, (1, 11, 1): 999}, sm_logs)
        assert (v2_pos + v2_neg) % SS384_N == 0 and v2_pos != 0
        for bad_txt in (
            "# only comment\n",
            "0 0 7 2\n",           # missing col 1
            "0 0 7 5\n1 1 11 1\n", # unfolded r > p//2
            "0 0 2 1\n1 1 11 1\n", # invalid p == 2 with r != 0
            "0 1 2 0\n1 1 11 1\n", # invalid p == 2 on side 1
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
    # 7. Side-1 4D integer LLL split check: exact h(m) == V*(w + m) mod P & Res(c, h) ~ 390b < side-0 ~576b
    s1 = find_side1_lll_split(h, g, dh=3, max_tries=4, seed=7, m=m)
    hv = s1["hv"]
    assert isinstance(hv, list) and len(hv) == 4
    assert abs(fast_res_even4_deg3(SS384_C0, SS384_C2, SS384_C4, hv[0], hv[1], hv[2], hv[3])) == s1["res_abs"]
    assert abs(sylvester_resultant([SS384_C0, 0, SS384_C2, 0, SS384_C4], hv)) == s1["res_abs"]
    # Evaluate h(m) in F_{p^2} directly and verify h(m)^{4*(P-1)} == (w + m)^{4*(P-1)}
    hm = (0, 0)
    mpw = (1, 0)
    for coeff in hv:
        cm = coeff % SS384_P
        hm = ((hm[0] + cm * mpw[0]) % SS384_P, (hm[1] + cm * mpw[1]) % SS384_P)
        mpw = fp2_mul(mpw, m)
    wm = (int(s1["w"]), m[1])
    assert fp2_pow(hm, 4 * (SS384_P - 1)) == fp2_pow(wm, 4 * (SS384_P - 1))
    assert int(s1["res_bits"]) <= 400
    print("[PASS] descend_ss384 selftest: F_{p^2} m-basis, half-GCD split, side-1 LLL, (0,2,0) p=2, antisym & dlog OK!")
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


def cmd_bench_lll(args: argparse.Namespace) -> int:
    import time
    m = find_common_root_m()
    g = fp2_pow((2, 1), 4 * (SS384_P - 1))
    rng = random.Random(args.seed)
    dhs = [int(x) for x in args.dhs.split(",") if x.strip()]
    for idx in range(args.targets):
        sec = rng.randrange(2, SS384_N)
        z = fp2_pow(g, sec)
        s0 = find_rational_split(z, g, max_tries=1, seed=idx, m=m)
        f0_norm = abs(SS384_Y2 * s0["u"] * s0["u"] + SS384_Y0 * s0["v"] * s0["v"])
        row_parts = [f"target#{idx} side0_norm={f0_norm.bit_length()}b"]
        for dh in dhs:
            t0 = time.perf_counter()
            s1 = find_side1_lll_split(z, g, dh=dh, max_tries=1, seed=idx, m=m)
            dt_ms = (time.perf_counter() - t0) * 1e3
            row_parts.append(f"dh={dh}(res={s1['res_bits']}b,c={s1['max_coeff_bits']}b,{dt_ms:.1f}ms)")
        print(" | ".join(row_parts))
    return 0


def find_random_vector_descent(
    z: Tuple[int, int],
    g: Tuple[int, int],
    dh: int = 3,
    max_tries: int = 16,
    rand_vecs: int = 24,
    seed: int = 0,
    m: Tuple[int, int] | None = None,
) -> Dict[str, object]:
    """Robinson (2024, arXiv:2306.10593) "descent using random vectors" fallback for ss-384.

    Instead of only taking the single shortest LLL basis vector b_0, samples short random
    integer combinations sum_i c_i * b_i (c_i in {-2,-1,0,1,2}) from the LLL-reduced
    (dh+1)-dim lattice and picks the candidate minimizing |Res(c, h)| (verified exact mod p).
    """
    if dh < 3 or (dh % 2) == 0:
        raise ValueError("dh must be an odd integer >= 3")
    if max_tries <= 0:
        raise ValueError("max_tries must be > 0")
    if m is None:
        m = find_common_root_m()
    s2 = (-m[1] * m[1]) % SS384_P
    c_poly = [SS384_C0, 0, SS384_C2, 0, SS384_C4]
    rng = random.Random(seed)
    rng_comb = random.Random(seed ^ 0x517cc1b727220a95)
    dim = dh + 1
    half_d = (dh + 1) // 2
    s2_pows = [pow(s2, k, SS384_P) for k in range(half_d)]
    best: Dict[str, object] | None = None
    for idx in range(max_tries):
        k_exp = 0 if idx == 0 else rng.randrange(1, SS384_N)
        zk = z if k_exp == 0 else fp2_mul(z, fp2_pow(g, k_exp))
        u0, v0 = fp2_to_m_basis(zk, m)
        if v0 == 0:
            continue
        w = (u0 * pow(v0, -1, SS384_P)) % SS384_P
        red = _build_even42_lll_basis(w, dh, s2_pows)
        cands = list(red)
        for _ in range(rand_vecs):
            comb = [0] * dim
            for r_i, basis_v in enumerate(red):
                coeff = rng_comb.randint(-2, 2) if r_i < 2 else rng_comb.randint(-1, 1)
                if coeff:
                    for t_i in range(dim):
                        comb[t_i] += coeff * basis_v[t_i]
            if any(comb):
                cands.append(comb)
        for h_vec in cands:
            val_o = sum(h_vec[2 * j + 1] * s2_pows[j] for j in range(half_d)) % SS384_P
            if val_o == 0:
                continue  # multiple of c(x) or Y(x), unrelated to target z
            val_e = sum(h_vec[2 * j] * s2_pows[j] for j in range(half_d)) % SS384_P
            if (val_e - w * val_o) % SS384_P != 0:
                raise RuntimeError("random vector failed h(m) == V*(w+m) mod P congruence")
            if dh == 3 and h_vec[3] != 0:
                res = fast_res_even4_deg3(SS384_C0, SS384_C2, SS384_C4, h_vec[0], h_vec[1], h_vec[2], h_vec[3])
            else:
                res = sylvester_resultant(c_poly, h_vec)
            res_abs = abs(res)
            if res_abs == 0:
                continue
            rb = res_abs.bit_length()
            if best is None or rb < int(best["res_bits"]):
                best = {
                    "k": k_exp,
                    "h": list(h_vec),
                    "res_bits": rb,
                    "max_coeff_bits": max(abs(x).bit_length() for x in h_vec),
                    "is_basis_0": (h_vec == red[0]),
                }
    if best is None:
        raise RuntimeError("find_random_vector_descent failed to find non-zero resultant")
    return best


def cmd_rand_desc(args: argparse.Namespace) -> int:
    m = find_common_root_m()
    g = fp2_pow((2, 1), 4 * (SS384_P - 1))
    rng = random.Random(args.seed)
    for idx in range(args.targets):
        z = fp2_pow(g, rng.randrange(2, SS384_N))
        base = find_side1_lll_split(z, g, dh=3, max_tries=args.tries, seed=idx, m=m)
        rv = find_random_vector_descent(z, g, dh=3, max_tries=args.tries, rand_vecs=args.rand_vecs, seed=idx, m=m)
        print(
            f"target#{idx}: LLL-b0 res={base['res_bits']}b | "
            f"rand-vec res={rv['res_bits']}b (basis0={rv['is_basis_0']}, delta={rv['res_bits']-base['res_bits']:+d}b)"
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

    p_bl = sub.add_parser("bench-lll")
    p_bl.add_argument("--targets", type=int, default=3)
    p_bl.add_argument("--dhs", default="3,5,7,9")
    p_bl.add_argument("--seed", type=int, default=42)

    p_rv = sub.add_parser("rand-desc")
    p_rv.add_argument("--targets", type=int, default=4)
    p_rv.add_argument("--tries", type=int, default=8)
    p_rv.add_argument("--rand-vecs", type=int, default=24)
    p_rv.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    if args.cmd == "selftest":
        return cmd_selftest()
    if args.cmd == "eval-rel":
        return cmd_eval_rel(args)
    if args.cmd == "eval-dlog":
        return cmd_eval_dlog(args)
    if args.cmd == "split":
        return cmd_split(args)
    if args.cmd == "bench-lll":
        return cmd_bench_lll(args)
    if args.cmd == "rand-desc":
        return cmd_rand_desc(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
