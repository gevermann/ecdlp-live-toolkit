#!/usr/bin/env python3
"""Clean-room MIT online descent solver for MNT6-124 (SexTNFS, K_{3,7} + Phi_8).

Implements:
  - C6-folded factor-base & Schirokauer-map log table loader
  - Tate pairing reduction E(F_p) -> G_T <= F_{p^6}^*
  - Stage-5A 6D Torus-Compressed weighted LLL lift in K_g = K_{3,7}[Z]/(Z^2 - M) (Raullen)
  - Stage-5B 6D special-q ideal lattice LLL reduction and degree-1 ideal mapper
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import math
import os
import mmap
import struct
import sys
import tempfile
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mnt6_algebra as m6

P = m6.P
R = m6.R
U = m6.M_PARAM  # Raullen M (= U_PARAM alias)
TABLE_MAGIC = b"MNT6FB01"
HT_MAGIC = b"MNT6HT01"
_MASK64 = (1 << 64) - 1
_SLOT_STRUCT = struct.Struct("<IIIIQQ")


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


def _hash_key(side: int, ell: int, r_a: int, r_z: int) -> int:
    k0 = ((ell & 0xFFFFFFFF) << 32) | (r_a & 0xFFFFFFFF)
    k1 = ((r_z & 0xFFFFFFFF) << 1) | (side & 1)
    return _splitmix64(k0 ^ _splitmix64(k1))


class MmapFBTable:
    """Zero-copy mmap open-addressed hash table (magic MNT6HT01) for Raullen's MNT6-124 vlogs."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._fp = open(self.path, "rb")
        self._mm = None
        try:
            self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        except Exception:
            self.close()
            raise
        if len(self._mm) < 4096 or self._mm[:8] != HT_MAGIC:
            self.close()
            raise ValueError(f"invalid MNT6HT01 magic in {self.path}")
        (
            self.version,
            self.n_sm,
            self.n_known,
            self.n_slots,
            self.n_g_known,
            self.n_f_known,
            self.max_ell_g,
            self.max_ell_f,
            r_lo,
            r_hi,
        ) = struct.unpack_from("<IIQQIIIIQQ", self._mm, 8)
        r_file = r_lo | (r_hi << 64)
        if self.version != 1 or self.n_sm != 3 or r_file != R:
            self.close()
            raise ValueError(f"MNT6HT01 version/n_sm/R mismatch in {self.path}: v={self.version} n_sm={self.n_sm} R={hex(r_file)}")
        mm_len = len(self._mm)
        expected = 4096 + self.n_slots * 32
        if (
            self.n_slots == 0
            or (self.n_slots & (self.n_slots - 1)) != 0
            or self.n_known >= self.n_slots
            or mm_len != expected
        ):
            self.close()
            raise ValueError(f"MNT6HT01 size/slots mismatch in {self.path}: len={mm_len} expected={expected} n_slots={self.n_slots} n_known={self.n_known}")
        sm_raw = struct.unpack_from("<6Q", self._mm, 64)
        self.sm_vlogs = (
            (sm_raw[0] | (sm_raw[1] << 64)) % R,
            (sm_raw[2] | (sm_raw[3] << 64)) % R,
            (sm_raw[4] | (sm_raw[5] << 64)) % R,
        )
        self._mask = self.n_slots - 1

    def close(self):
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fp", None) is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __len__(self) -> int:
        return self.n_known

    def lookup_canonical(self, side: int, ell: int, r_a: int, r_z: int) -> int | None:
        """O(1) lookup for an already C6-canonical key (side, ell, r_a, r_z)."""
        mm = self._mm
        mask = self._mask
        unpack = _SLOT_STRUCT.unpack_from
        idx = _hash_key(side, ell, r_a, r_z) & mask
        for _ in range(self._mask + 1):
            s_ell, s_ra, s_rz, s_side, vlo, vhi = unpack(mm, 4096 + (idx << 5))
            if s_ell == 0:
                return None
            if s_ell == ell and s_ra == r_a and s_rz == r_z and s_side == side:
                return vlo | (vhi << 64)
            idx = (idx + 1) & mask
        return None

    def lookup(self, side: int, ell: int, wl: int, rl: int) -> int | None:
        """Lookup any ideal (side, ell, wl, rl), automatically applying C6-canonicalization and W6 phase."""
        (c_side, c_ell, c_wl, c_rl), j_pos = m6.canon_orbit_c6(side, ell, wl, rl)
        rep = self.lookup_canonical(c_side, c_ell, c_wl, c_rl)
        if rep is None:
            return None
        if j_pos == 0:
            return rep
        return (rep * m6.W6_POW[j_pos]) % R


def load_table(path):
    """Load C6-folded MNT6-124 log table (auto-detects MNT6HT01 mmap hash table or legacy MNT6FB01).

    Format:
      8B magic ("MNT6FB01")
      16B R (uint128 LE)
      4B n_sm_g, 4B n_sm_f, 8B n_ideals
      n_sm_g * 16B: sm_g weights mod R
      n_sm_f * 16B: sm_f weights mod R
      n_ideals * 32B: (side:u8, pad:3B, ell:u32, wl:u32, rl:u32, log_lo:u64, log_hi:u64)
    """
    with open(path, "rb") as fh:
        magic = fh.read(8)
    if magic == HT_MAGIC:
        return MmapFBTable(path)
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
            r_roots = [r for r in range(ell) if (pow(r, 4, ell) - 8 * pow(r, 2, ell) + 17) % ell == 0]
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


def cmd_serve(table_path: str, threads: int = 28, cluster_5a: Optional[bool] = None, cluster_5b: Optional[bool] = None, verbose: bool = False):
    """Persistent stdin/stdout server compatible with ecdlp-live-toolkit PreServer.

    Protocol:
      Startup: opens mmap MNT6HT01 table + initializes Tate twist point + DescentSolver, prints 'ready' (flushed).
      Commands (one per line):
        PING                          -> PONG
        INFO                          -> MNT6HT01 header stats
        LOOKUP <side> <ell> <wl> <rl> -> <vlog_hex> | MISS
        SM <a0> <a1> <a2> <b0> <b1> <b2> -> <sm0_hex> <sm1_hex> <sm2_hex> <dot_hex>
        STAGE5A <Qx_hex> <Qy_hex>     -> OK bits_g=<n> a=<a0>,<a1>,<a2> b=<b0>,<b1>,<b2> n_g=<ng>
        <Qx_hex> <Qy_hex>             -> <k_hex> (verified k*G == Q via Phase 3 SexTNFS descent)
        QUIT | EXIT | EOF             -> clean exit 0
    """
    proto_out = sys.stdout
    sys.stdout = sys.stderr
    tbl = None
    dlib = None
    solver = None
    try:
        from descent_engine import DescentLib, DescentSolver
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        tbl = MmapFBTable(table_path)
        so_path = os.environ.get("MNT6_DESCENT_LIB") or str(Path(__file__).resolve().parent / f"libdescent_mnt6{ext}")
        dlib = DescentLib(table_path, so_path)
        solver = DescentSolver(tbl, dlib, n_threads=threads, verbose=verbose, cluster_stage5a=cluster_5a, cluster_stage5b=cluster_5b)
        solver.ensure_log_tg()
        p_twist = solver.p_twist
        proto_out.write("ready\n")
        proto_out.flush()
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            cmd = parts[0].upper()
            if cmd in ("QUIT", "EXIT"):
                break
            elif cmd == "PING":
                out = "PONG"
            elif cmd == "INFO":
                out = (
                    f"MNT6HT01 n_known={tbl.n_known} n_slots={tbl.n_slots} "
                    f"n_g={tbl.n_g_known} n_f={tbl.n_f_known} "
                    f"max_ell_g={tbl.max_ell_g} max_ell_f={tbl.max_ell_f}"
                )
            elif cmd == "LOOKUP" and len(parts) == 5:
                try:
                    side, ell, wl, rl = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
                    if side not in (0, 1) or ell <= 0:
                        raise ValueError("invalid side or ell")
                    canon_key, j_pos = m6.canon_orbit_c6(side, ell, wl, rl)
                    rep = solver.get_vlog(canon_key)
                    out = "MISS" if rep is None else f"{(m6.W6_POW[j_pos] * rep) % R:x}"
                except (ValueError, ZeroDivisionError) as exc:
                    out = f"ERR {exc}"
            elif cmd == "SM" and len(parts) == 7:
                try:
                    a = (int(parts[1]), int(parts[2]), int(parts[3]))
                    b = (int(parts[4]), int(parts[5]), int(parts[6]))
                    s0, s1, s2 = m6.sm_folded_3(a, b)
                    dot = (s0 * tbl.sm_vlogs[0] + s1 * tbl.sm_vlogs[1] + s2 * tbl.sm_vlogs[2]) % R
                    out = f"{s0:x} {s1:x} {s2:x} {dot:x}"
                except (ValueError, ZeroDivisionError) as exc:
                    out = f"ERR {exc}"
            elif cmd == "STAGE5A" and len(parts) == 3:
                try:
                    qx, qy = int(parts[1], 16), int(parts[2], 16)
                    if (qy * qy - (qx * qx * qx + m6.A * qx + m6.B)) % P != 0:
                        out = "ERR point_not_on_curve"
                    else:
                        t_q = m6.tate_pairing((qx, qy), p_twist)
                        lifts = stage5a_torus_lll(t_q)
                        if not lifts:
                            out = "ERR stage5a_no_lift"
                        else:
                            a, b, ng = lifts[0]
                            out = (
                                f"OK bits_g={abs(ng).bit_length()} "
                                f"a={a[0]},{a[1]},{a[2]} b={b[0]},{b[1]},{b[2]} n_g={ng}"
                            )
                except (ValueError, ZeroDivisionError) as exc:
                    out = f"ERR {exc}"
            elif len(parts) == 2:
                # Standard PreServer 'Qx Qy' hex challenge format
                try:
                    qx, qy = int(parts[0], 16), int(parts[1], 16)
                except ValueError:
                    out = "ERR bad_command"
                else:
                    if (qy * qy - (qx * qx * qx + m6.A * qx + m6.B)) % P != 0:
                        out = "ERR point_not_on_curve"
                    else:
                        try:
                            k = solver.solve_point(qx, qy)
                            out = f"{k:x}"
                        except Exception as exc:
                            out = f"ERR {exc}"
            else:
                out = "ERR bad_command"
            out = " ".join(str(out).splitlines())
            proto_out.write(out + "\n")
            proto_out.flush()
    finally:
        sys.stdout = proto_out
        if solver is not None:
            solver.close()
        if dlib is not None:
            dlib.close()
        if tbl is not None:
            tbl.close()


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "serve":
        ap = argparse.ArgumentParser(prog="solve_mnt6.py serve")
        ap.add_argument("--table", type=str, required=True)
        ap.add_argument("--threads", type=int, default=28)
        ap.add_argument("--cluster-5a", action="store_true")
        ap.add_argument("--cluster-5b", action="store_true")
        ap.add_argument("--verbose", action="store_true")
        args = ap.parse_args(sys.argv[2:])
        cmd_serve(
            args.table,
            threads=args.threads,
            cluster_5a=True if args.cluster_5a else None,
            cluster_5b=True if args.cluster_5b else None,
            verbose=args.verbose,
        )
        return
    if len(sys.argv) >= 2 and sys.argv[1] == "solve":
        from descent_engine import DescentLib, DescentSolver
        ap = argparse.ArgumentParser(prog="solve_mnt6.py solve")
        ap.add_argument("--table", type=str, required=True)
        ap.add_argument("--qx", type=str, required=True)
        ap.add_argument("--qy", type=str, required=True)
        ap.add_argument("--threads", type=int, default=28)
        ap.add_argument("--cluster-5a", action="store_true")
        ap.add_argument("--cluster-5b", action="store_true")
        ap.add_argument("--quiet", action="store_true")
        args = ap.parse_args(sys.argv[2:])
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        tbl = MmapFBTable(args.table)
        dlib = None
        solver = None
        try:
            so_path = os.environ.get("MNT6_DESCENT_LIB") or str(Path(__file__).resolve().parent / f"libdescent_mnt6{ext}")
            dlib = DescentLib(args.table, so_path)
            solver = DescentSolver(
                tbl,
                dlib,
                n_threads=args.threads,
                verbose=not args.quiet,
                cluster_stage5a=True if args.cluster_5a else None,
                cluster_stage5b=True if args.cluster_5b else None,
            )
            k = solver.solve_point(int(args.qx, 16), int(args.qy, 16))
            print(f"{k:x}")
        finally:
            if solver is not None:
                solver.close()
            if dlib is not None:
                dlib.close()
            tbl.close()
        return
    ap = argparse.ArgumentParser(description="MNT6-124 SexTNFS online solver")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--table", type=str, default="")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if args.table:
        tbl = load_table(args.table)
        if isinstance(tbl, MmapFBTable):
            print(
                f"Loaded MNT6HT01 mmap table: {tbl.n_known} C6-folded ideals "
                f"(g={tbl.n_g_known}, f={tbl.n_f_known}, slots={tbl.n_slots}), {tbl.n_sm} SMs"
            )
            tbl.close()
        else:
            print(f"Loaded MNT6-124 table: {len(tbl['fb'])} C6-folded ideals, {len(tbl['sm_g'])}+{len(tbl['sm_f'])} SMs")
    else:
        selftest()


if __name__ == "__main__":
    main()
