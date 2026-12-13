#!/usr/bin/env python3
"""Clean-room MIT online descent solver for MNT6-124 (SexTNFS, K_{3,7} + Phi_8).

Implements:
  - C6-folded factor-base & Schirokauer-map log table loader
  - Tate pairing reduction E(F_p) -> G_T <= F_{p^6}^*
  - Stage-5A 6D Torus-Compressed weighted LLL lift in K_g = K_{3,7}[X]/(X^2 - 2x)
  - Stage-5B 6D special-q ideal lattice LLL reduction and degree-1 ideal mapper
"""
import argparse
from fractions import Fraction
import math
import struct
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mnt6_algebra as m6

P = m6.P
R = m6.R
U = m6.U_PARAM
TABLE_MAGIC = b"MNT6FB01"


def load_table(path):
    """Load C6-folded MNT6-124 log table (magic MNT6FB01).

    Format:
      8B magic ("MNT6FB01")
      16B R (uint128 LE)
      4B n_sm_g, 4B n_sm_f, 8B n_ideals
      n_sm_g * 16B: sm_g weights mod R
      n_sm_f * 16B: sm_f weights mod R
      n_ideals * 32B: (side:u8, pad:3B, ell:u32, wl:u32, rl:u32, log_lo:u64, log_hi:u64)
    """
    data = Path(path).read_bytes()
    if len(data) < 40 or data[:8] != TABLE_MAGIC:
        raise ValueError(f"invalid MNT6 table magic in {path}")
    r_lo, r_hi = struct.unpack_from("<QQ", data, 8)
    r_file = r_lo | (r_hi << 64)
    if r_file != R:
        raise ValueError(f"table R mismatch: {hex(r_file)} != {hex(R)}")
    n_sm_g, n_sm_f, n_ideals = struct.unpack_from("<IIQ", data, 24)
    expected_len = 40 + 16 * (n_sm_g + n_sm_f) + 32 * n_ideals
    if len(data) != expected_len:
        raise ValueError(f"MNT6 table size mismatch in {path}: got {len(data)} bytes, expected {expected_len}")
    off = 40
    sm_g_w = []
    for _ in range(n_sm_g):
        lo, hi = struct.unpack_from("<QQ", data, off)
        sm_g_w.append((lo | (hi << 64)) % R)
        off += 16
    sm_f_w = []
    for _ in range(n_sm_f):
        lo, hi = struct.unpack_from("<QQ", data, off)
        sm_f_w.append((lo | (hi << 64)) % R)
        off += 16
    fb = {}
    for _ in range(n_ideals):
        side, ell, wl, rl, lo, hi = struct.unpack_from("<B3xIIIQQ", data, off)
        off += 32
        key, j_pos = m6.canon_orbit_c6(side, ell, wl, rl)
        log_val = (lo | (hi << 64)) % R
        # I = Phi^{j_pos}(rep) => log(rep) = omega_6^{-j_pos} * log(I) (mod R)
        inv_w = m6.W6_POW[(6 - j_pos) % 6]
        rep_log = (log_val * inv_w) % R
        if key in fb and fb[key] != rep_log:
            raise ValueError(f"conflicting duplicate canonical ideal {key} in {path}")
        fb[key] = rep_log
    return {"sm_g": sm_g_w, "sm_f": sm_f_w, "fb": fb}


def _lll_reduce(basis, delta=Fraction(99, 100)):
    """Pure-Python exact rational (Fraction) Gram-Schmidt LLL (used for 6D Stage-5A/5B)."""
    n = len(basis)
    m = len(basis[0])
    B = [list(v) for v in basis]

    def gs():
        Bo = [[Fraction(0)] * m for _ in range(n)]
        mu = [[Fraction(0)] * n for _ in range(n)]
        Bnorm = [Fraction(0)] * n
        for i in range(n):
            v = [Fraction(x) for x in B[i]]
            for j in range(i):
                if Bnorm[j] > 0:
                    mu[i][j] = sum(v[t] * Bo[j][t] for t in range(m)) / Bnorm[j]
                    for t in range(m):
                        v[t] -= mu[i][j] * Bo[j][t]
            Bo[i] = v
            Bnorm[i] = sum(x * x for x in v)
        return mu, Bnorm

    mu, Bnorm = gs()
    k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            if abs(mu[k][j]) > Fraction(1, 2):
                q = round(mu[k][j])
                if q != 0:
                    for t in range(m):
                        B[k][t] -= q * B[j][t]
                    mu, Bnorm = gs()
        if Bnorm[k] >= (delta - mu[k][k - 1] ** 2) * Bnorm[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            mu, Bnorm = gs()
            k = max(k - 1, 1)
    return B


def _fp3_mul_matrix_mod_p(c):
    """3x3 row-multiplication matrix M_c mod P for basis (1, w, w^2)."""
    basis_elems = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    return [list(m6.fp3_mul(e, c)) for e in basis_elems]


def stage5a_torus_lll(z):
    """Torus-compressed 6D weighted LLL lift for z in G_T <= T_2(F_{p^3}).

    Since z = z0 + z1*X satisfies z0^2 - u*z1^2 == 1 in F_{p^3}, setting
    c = (z0 + 1) / z1 in F_{p^3} gives z == (c + X) / (c - X) in F_{p^6}^*.
    Finding short (a, b) in O_{K_3}^2 with a == c * b (mod p) yields
      z == (a + bX) / (a - bX)  =>  log(z) == 2 * log(a + bX) (mod R)
    because X -> -X is Frobenius p^3 == -1 (mod R)!
    Returns list of (a, b, n_g) verified mod P (single ~465-bit norm instead of two ~550-bit norms).
    """
    z0, z1 = z
    if z1 == (0, 0, 0):
        raise ValueError("z lies in F_{p^3} (trivial in G_T)")
    c = m6.fp3_mul(m6.fp3_add(z0, (1, 0, 0)), m6.fp3_inv(z1))
    Mc = _fp3_mul_matrix_mod_p(c)
    # Weight b by W = isqrt(U) ~ 2^31 so a^2 and u*b^2 are balanced (~2^155 each)
    W = math.isqrt(U)
    # 6D lattice of (a0, a1, a2, W*b0, W*b1, W*b2) with a == b * c (mod p)
    basis = []
    for i in range(3):
        row = [0] * 6
        row[i] = P
        basis.append(row)
    for i in range(3):
        row = [Mc[i][0], Mc[i][1], Mc[i][2], 0, 0, 0]
        row[3 + i] = W
        basis.append(row)

    red = _lll_reduce(basis)
    out = []
    for v in red:
        if any(v[j] % W != 0 for j in (3, 4, 5)):
            continue
        a = (v[0], v[1], v[2])
        b = (v[3] // W, v[4] // W, v[5] // W)
        if b == (0, 0, 0):
            continue
        num_fp6 = (tuple(x % P for x in a), tuple(x % P for x in b))
        den_fp6 = (tuple(x % P for x in a), tuple((-x) % P for x in b))
        if m6.fp6_mul(den_fp6, z) != num_fp6:
            continue
        n_g, _ = m6.eval_norms(a, b)
        out.append((a, b, n_g))
    out.sort(key=lambda t: abs(t[2]))
    return out


def factor_elem_ideals(side, a, b, prime_factors):
    """Map rational prime factors of N_g(a+bX) (side=0) or N_f(a+bX) (side=1) to C6-canonical degree-1 ideals.

    Returns list of (canon_key, j_pos, exp) if every prime factor >= 7 splits into degree-1 ideals
    dividing (a + bX), or None if an inert/unsplit prime factor is encountered.
    """
    out = []
    for ell, exp in prime_factors:
        # Find root w_l of w^3 + w^2 - 2w - 1 == 0 mod ell and r_l of g(X) or f(X) == 0 mod ell
        w_roots = [w for w in range(ell) if (w * w * w + w * w - 2 * w - 1) % ell == 0]
        if not w_roots:
            return None
        if side == 0:
            r_roots = [r for r in range(ell) if (r * r - U) % ell == 0]
        else:
            r_roots = [r for r in range(ell) if (pow(r, 4, ell) + 1) % ell == 0]
        if not r_roots:
            return None
        hits = []
        for wl in w_roots:
            av = (a[0] + a[1] * wl + a[2] * wl * wl) % ell
            bv = (b[0] + b[1] * wl + b[2] * wl * wl) % ell
            for rl in r_roots:
                if (av + bv * rl) % ell == 0:
                    hits.append((wl, rl))
        if not hits:
            return None
        # For prime norm ell^1 (squarefree), there is a unique dividing degree-1 ideal
        if exp == 1 and len(hits) == 1:
            key, j_pos = m6.canon_orbit_c6(side, ell, hits[0][0], hits[0][1])
            out.append((key, j_pos, 1))
        else:
            # Higher valuation: require all hits to account for valuation (defer exact p-adic lift)
            for wl, rl in hits:
                key, j_pos = m6.canon_orbit_c6(side, ell, wl, rl)
                out.append((key, j_pos, 1))
    return out


def stage5b_special_q_lattice(ell, wl, rl):
    """Build an LLL-reduced 6D basis for the special-q ideal lattice L_q = {(a,b) : q | (a + bX)}.

    Every vector v = (a0, a1, a2, b0, b1, b2) in L_q satisfies
      (a0 + a1*wl + a2*wl^2) + (b0 + b1*wl + b2*wl^2)*rl == 0 (mod ell),
    with det(L_q) = ell and reduced vector lengths ~ ell^(1/6).
    """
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


def selftest():
    T = m6.find_twist_point()
    g1 = m6.tate_pairing((m6.GX, m6.GY), T)
    lifts = stage5a_torus_lll(g1)
    assert lifts, "Stage-5A 6D torus LLL produced no valid lift!"
    a, b, n_g = lifts[0]
    print(f"[PASS] MNT6-124 Stage-5A 6D Torus-Compressed LLL lift verified!")
    print(f"       z == (a + bX)/(a - bX) => log(z) == 2*log(a + bX) (mod R)")
    print(f"       single norm log2(N_g(a + bX)) = {n_g.bit_length()} bits")
    print(f"       a = {a}, b = {b}")

    # Verify Stage-5B 6D special-q lattice reduction on a deterministic 20-bit split prime
    q_ell = 1000003
    wl = rl = None
    while wl is None:
        if q_ell % 7 in (1, 6) and q_ell % 4 == 3 and pow(2, q_ell - 1, q_ell) == 1 and pow(3, q_ell - 1, q_ell) == 1:
            if pow(U % q_ell, (q_ell - 1) // 2, q_ell) == 1:
                cand_r = pow(U % q_ell, (q_ell + 1) // 4, q_ell)
                if (cand_r * cand_r - U) % q_ell == 0:
                    for w in range(q_ell):
                        if (w * w * w + w * w - 2 * w - 1) % q_ell == 0:
                            wl, rl = w, cand_r
                            break
        if wl is None:
            q_ell += 2
    red_q = stage5b_special_q_lattice(q_ell, wl, rl)
    for v in red_q:
        va = (v[0], v[1], v[2])
        vb = (v[3], v[4], v[5])
        ng_q, _ = m6.eval_norms(va, vb)
        assert ng_q % q_ell == 0, f"special-q vector norm not divisible by q={q_ell}"
    max_coord = max(abs(x) for x in red_q[0])
    print(f"[PASS] MNT6-124 Stage-5B 6D special-q LLL verified (q={q_ell}, shortest max|coord|={max_coord}, q^(1/6)={q_ell**(1/6):.1f})")

    # Synthetic MNT6FB01 table round-trip test exercising W6_POW direction, dedup, and truncation checks
    test_log = 0x123456789ABCDEF0123456789ABCDE % R
    wl_inv = ((wl * wl - 2) ** 2 - 2) % q_ell
    rl_inv = (-rl) % q_ell
    phi_log = (test_log * m6.OMEGA6) % R
    key_expected, j_expected = m6.canon_orbit_c6(0, q_ell, wl, rl)
    rep_expected = (test_log * m6.W6_POW[(6 - j_expected) % 6]) % R
    with tempfile.NamedTemporaryFile(suffix=".bin") as tf:
        hdr = TABLE_MAGIC + struct.pack("<QQIIQ", R & ((1 << 64) - 1), R >> 64, 0, 0, 2)
        rec1 = struct.pack("<B3xIIIQQ", 0, q_ell, wl, rl, test_log & ((1 << 64) - 1), test_log >> 64)
        rec2 = struct.pack("<B3xIIIQQ", 0, q_ell, wl_inv, rl_inv, phi_log & ((1 << 64) - 1), phi_log >> 64)
        Path(tf.name).write_bytes(hdr + rec1 + rec2)
        tbl = load_table(tf.name)
        assert len(tbl["fb"]) == 1 and tbl["fb"][key_expected] == rep_expected, "MNT6FB01 W6_POW round-trip failed"
        # Truncated file must raise ValueError
        Path(tf.name).write_bytes(hdr + rec1)
        try:
            load_table(tf.name)
            raise AssertionError("truncated table did not raise ValueError")
        except ValueError:
            pass
    print("[PASS] MNT6-124 MNT6FB01 table round-trip (W6_POW folding + truncation check) verified!")


def main():
    ap = argparse.ArgumentParser(description="MNT6-124 SexTNFS online solver")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--table", type=str, default="")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if args.table:
        tbl = load_table(args.table)
        print(f"Loaded MNT6-124 table: {len(tbl['fb'])} C6-folded ideals, {len(tbl['sm_g'])}+{len(tbl['sm_f'])} SMs")
    else:
        selftest()


if __name__ == "__main__":
    main()
