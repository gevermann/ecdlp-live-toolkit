#!/usr/bin/env python3
"""Clean-room MIT online solver for CP3-240 (Cocks-Pinch k=3, Conjugation NFS).

Bridges:
  - Tate pairing e_r(P, T) in F_p[w]/(w^3 + 3w + 1) (cp3_algebra.py)
  - Exact field isomorphism psi: F_p[w]/(w^3 + 3w + 1) -> F_p[x]/(poly1(x) mod P)
  - Stage-5A 6D exact-Fraction LLL rational reconstruction in F_p[x]/(poly1(x) mod P)
  - CADO-NFS reconstructlog-dl log table loader + individual-log verification harness
"""
import argparse
from collections import Counter
from fractions import Fraction
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cp3_algebra as c3

P = c3.P
R = c3.R
CP3_TABLE_MAGIC = b"CP3FB02\x00"
_ISO_CACHE = {}


def load_poly(path):
    """Parse a CADO-NFS .poly file and return (n, f_coeffs, g_coeffs)."""
    lines = [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    kv = dict(ln.split(": ", 1) for ln in lines)
    n = int(kv["n"])
    f = [int(x) for x in kv["poly0"].split(",")]
    g = [int(x) for x in kv["poly1"].split(",")]
    return n, f, g


def monic_mod_p(poly):
    """Return monic reduction of poly mod P."""
    inv_lc = pow(poly[-1] % P, -1, P)
    return [(c * inv_lc) % P for c in poly]


# ---------------- Arithmetic in K = F_p[x] / (g_monic(x)), deg(g_monic) = 3 ----------------
def gfp3_add(a, b):
    return ((a[0] + b[0]) % P, (a[1] + b[1]) % P, (a[2] + b[2]) % P)


def gfp3_sub(a, b):
    return ((a[0] - b[0]) % P, (a[1] - b[1]) % P, (a[2] - b[2]) % P)


def gfp3_mul(a, b, g_m):
    """Multiply two elements in F_p[x] / (x^3 + g2*x^2 + g1*x + g0)."""
    g0, g1, g2 = g_m[0], g_m[1], g_m[2]
    c0 = a[0] * b[0]
    c1 = a[0] * b[1] + a[1] * b[0]
    c2 = a[0] * b[2] + a[1] * b[1] + a[2] * b[0]
    c3 = a[1] * b[2] + a[2] * b[1]
    c4 = a[2] * b[2]
    # Reduce x^4 = -g2*x^3 - g1*x^2 - g0*x
    c3 -= c4 * g2
    c2 -= c4 * g1
    c1 -= c4 * g0
    # Reduce x^3 = -g2*x^2 - g1*x - g0
    c2 -= c3 * g2
    c1 -= c3 * g1
    c0 -= c3 * g0
    return (c0 % P, c1 % P, c2 % P)


def gfp3_inv(a, g_m):
    """Invert a in F_p[x]/(g_m(x)) via extended Euclidean algorithm over F_p[x]."""
    u = list(a)
    while len(u) > 1 and u[-1] == 0:
        u.pop()
    v = list(g_m)
    s0, s1 = [1], [0]
    while any(v):
        # polynomial division u = q*v + r
        r = list(u)
        q = [0] * max(1, len(u) - len(v) + 1)
        inv_lv = pow(v[-1], -1, P)
        while len(r) >= len(v) and any(r):
            c = (r[-1] * inv_lv) % P
            off = len(r) - len(v)
            q[off] = c
            for i in range(len(v)):
                r[off + i] = (r[off + i] - c * v[i]) % P
            while len(r) > 1 and r[-1] == 0:
                r.pop()
        # s_next = s0 - q*s1
        qs1 = c3._poly_mul(q, s1, P)
        n = max(len(s0), len(qs1))
        s2 = [((s0[i] if i < len(s0) else 0) - (qs1[i] if i < len(qs1) else 0)) % P for i in range(n)]
        while len(s2) > 1 and s2[-1] == 0:
            s2.pop()
        u, v = v, r
        s0, s1 = s1, s2
    assert len(u) == 1 and u[0] != 0, "element not invertible in F_{p^3}"
    inv_u = pow(u[0], -1, P)
    res = [(c * inv_u) % P for c in s0]
    res = c3._poly_mod(res, g_m, P)
    while len(res) < 3:
        res.append(0)
    return (res[0], res[1], res[2])


def gfp3_pow(a, e, g_m):
    res = (1, 0, 0)
    b = a
    while e:
        if e & 1:
            res = gfp3_mul(res, b, g_m)
        b = gfp3_mul(b, b, g_m)
        e >>= 1
    return res


# ---------------- Polynomial arithmetic over K = F_p[x]/(g_m(x)) for Cantor-Zassenhaus ----------------
def _kpoly_trim(p):
    p = list(p)
    while len(p) > 1 and p[-1] == (0, 0, 0):
        p.pop()
    return p


def _kpoly_mod(a, m, g_m):
    a = _kpoly_trim(a)
    m = _kpoly_trim(m)
    inv_lm = gfp3_inv(m[-1], g_m)
    while len(a) >= len(m) and a[-1] != (0, 0, 0):
        c = gfp3_mul(a[-1], inv_lm, g_m)
        off = len(a) - len(m)
        for i in range(len(m)):
            a[off + i] = gfp3_sub(a[off + i], gfp3_mul(c, m[i], g_m))
        a = _kpoly_trim(a)
    return a


def _kpoly_mul_mod(a, b, m, g_m):
    r = [(0, 0, 0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x == (0, 0, 0):
            continue
        for j, y in enumerate(b):
            if y == (0, 0, 0):
                continue
            r[i + j] = gfp3_add(r[i + j], gfp3_mul(x, y, g_m))
    return _kpoly_mod(r, m, g_m)


def _kpoly_powmod(base, e, m, g_m):
    res = [(1, 0, 0)]
    b = _kpoly_mod(base, m, g_m)
    while e:
        if e & 1:
            res = _kpoly_mul_mod(res, b, m, g_m)
        b = _kpoly_mul_mod(b, b, m, g_m)
        e >>= 1
    return res


def _kpoly_gcd(a, b, g_m):
    a, b = _kpoly_trim(a), _kpoly_trim(b)
    while not (len(b) == 1 and b[0] == (0, 0, 0)):
        a, b = b, _kpoly_mod(a, b, g_m)
    inv_la = gfp3_inv(a[-1], g_m)
    return [gfp3_mul(c, inv_la, g_m) for c in a]


def find_field_isomorphism(g_m):
    """Find a root w0 in F_p[x]/(g_m(x)) of T^3 + C1*T + C0 == 0 via Cantor-Zassenhaus (cached).

    Defines the exact field isomorphism psi: F_p[w]/(w^3 + C1*w + C0) -> F_p[x]/(g_m(x))
    via psi(a0 + a1*w + a2*w^2) = a0 + a1*w0 + a2*w0^2.
    """
    cache_key = tuple(g_m)
    if cache_key in _ISO_CACHE:
        return _ISO_CACHE[cache_key]
    H = [(c3.C0 % P, 0, 0), (c3.C1 % P, 0, 0), (0, 0, 0), (1, 0, 0)]
    exp_half = (P**3 - 1) // 2
    cur = H
    for seed in range(1, 50):
        s = (seed % P, 1, (seed * 7) % P)
        pw = _kpoly_powmod([s, (1, 0, 0)], exp_half, cur, g_m)
        pw[0] = gfp3_sub(pw[0], (1, 0, 0))
        g = _kpoly_gcd(cur, pw, g_m)
        if 1 < len(g) < len(cur):
            cur = g if len(g) == 2 else _kpoly_gcd(cur, g, g_m)
            if len(g) == 2:
                w0 = gfp3_sub((0, 0, 0), g[0])
                w0_3 = gfp3_mul(gfp3_mul(w0, w0, g_m), w0, g_m)
                val = gfp3_add(gfp3_add(w0_3, gfp3_mul((c3.C1, 0, 0), w0, g_m)), (c3.C0, 0, 0))
                assert val == (0, 0, 0), "Cantor-Zassenhaus root check failed"
                _ISO_CACHE[cache_key] = w0
                return w0
    raise RuntimeError("Cantor-Zassenhaus failed to split cubic")


def apply_iso(elem_w, w0, g_m):
    """Map elem_w = (a0, a1, a2) in F_p[w]/(w^3+3w+1) to F_p[x]/(g_m(x))."""
    a0, a1, a2 = elem_w
    w0_2 = gfp3_mul(w0, w0, g_m)
    t0 = (a0 % P, 0, 0)
    t1 = tuple((a1 * c) % P for c in w0)
    t2 = tuple((a2 * c) % P for c in w0_2)
    return gfp3_add(gfp3_add(t0, t1), t2)


# ---------------- Stage-5A 6D incremental exact-Fraction LLL rational reconstruction ----------------
def _lll_reduce(basis, delta=Fraction(99, 100)):
    """Exact rational (Fraction) LLL with incremental row Gram-Schmidt updates."""
    n = len(basis)
    m = len(basis[0])
    B = [list(v) for v in basis]
    Bo = [[Fraction(0)] * m for _ in range(n)]
    mu = [[Fraction(0)] * n for _ in range(n)]
    Bnorm = [Fraction(0)] * n

    def update_gs_from(start):
        for i in range(start, n):
            v = [Fraction(x) for x in B[i]]
            for j in range(i):
                if Bnorm[j] > 0:
                    mu[i][j] = sum(v[t] * Bo[j][t] for t in range(m)) / Bnorm[j]
                    for t in range(m):
                        v[t] -= mu[i][j] * Bo[j][t]
                else:
                    mu[i][j] = Fraction(0)
            Bo[i] = v
            Bnorm[i] = sum(x * x for x in v)

    update_gs_from(0)
    k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            if abs(mu[k][j]) > Fraction(1, 2):
                q = round(mu[k][j])
                if q != 0:
                    for t in range(m):
                        B[k][t] -= q * B[j][t]
                    # Only mu[k][0..j] changes; Bo[k] and Bnorm[k] are invariant under row-j subtraction!
                    for l in range(j):
                        mu[k][l] -= q * mu[j][l]
                    mu[k][j] -= q
        if Bnorm[k] >= (delta - mu[k][k - 1] ** 2) * Bnorm[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            update_gs_from(k - 1)
            k = max(k - 1, 1)
    return B


def stage5a_lll_lift(z, g_m):
    """Lift z in F_p[x]/(g_m(x)) to short degree-<=2 polynomials A(x), B(x) in Z[x] with A == z*B mod (g_m, P)."""
    basis_e = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    Mz = [list(gfp3_mul(e, z, g_m)) for e in basis_e]
    basis = [
        [P, 0, 0, 0, 0, 0],
        [0, P, 0, 0, 0, 0],
        [0, 0, P, 0, 0, 0],
        [Mz[0][0], Mz[0][1], Mz[0][2], 1, 0, 0],
        [Mz[1][0], Mz[1][1], Mz[1][2], 0, 1, 0],
        [Mz[2][0], Mz[2][1], Mz[2][2], 0, 0, 1],
    ]
    red = _lll_reduce(basis)
    out = []
    for v in red:
        A_p = (v[0], v[1], v[2])
        B_p = (v[3], v[4], v[5])
        if B_p == (0, 0, 0):
            continue
        A_mod = tuple(c % P for c in A_p)
        B_mod = tuple(c % P for c in B_p)
        if gfp3_mul(B_mod, z, g_m) != A_mod:
            continue
        max_bits = max(abs(x).bit_length() for x in v)
        out.append((A_p, B_p, max_bits))
    out.sort(key=lambda t: t[2])
    return out


def parse_cado_relation_line(line):
    """Parse a CADO-NFS relation line '[Taken: ]a,b:p0_hex,...:p1_hex,...' -> (a, b, list[int], list[int])."""
    line = line.strip()
    if line.startswith("Taken:"):
        line = line[6:].strip()
    if not line or line.startswith("#") or ":" not in line:
        return None
    parts = line.split(":")
    if len(parts) != 3 or "," not in parts[0]:
        return None
    a_str, b_str = parts[0].split(",", 1)
    try:
        a, b = int(a_str), int(b_str)
        p0 = [int(x, 16) for x in parts[1].split(",") if x]
        p1 = [int(x, 16) for x in parts[2].split(",") if x]
    except ValueError:
        return None
    return a, b, p0, p1


def run_las_descent_one(
    side, q, r_root, poly_path, fb0_path, fb1_path, las_descent_bin,
    lim0=20_000_000, lim1=20_000_000, lpb0=31, lpb1=32, mfb0=93, mfb1=96,
    log_i=13, threads=16, timeout_s=120,
):
    """Run CADO-NFS las_descent on a single special-q ideal (side, q, r_root) and return parsed relations.

    Note: descent intentionally uses larger (I=13, lim=20M) than bulk sieving (I=12, lim=4M/8M)
    because it targets a single large special-q with -exit-early 2 and writes Taken: relations to stdout
    when -out is omitted.
    """
    cmd = [
        str(las_descent_bin),
        "-poly", str(poly_path),
        "-lim0", str(lim0), "-lim1", str(lim1),
        "-lpb0", str(lpb0), "-lpb1", str(lpb1),
        "-mfb0", str(mfb0), "-mfb1", str(mfb1),
        "-I", str(log_i),
        "-t", str(threads),
        "-sqside", str(side),
        "-q0", str(q),
        "-rho", str(r_root),
        "-bkmult", "1,1s:1.4",
        "-allow-largesq",
        "-exit-early", "2",
    ]
    if fb0_path is not None:
        cmd.extend(["-fb0", str(fb0_path)])
    if fb1_path is not None:
        cmd.extend(["-fb1", str(fb1_path)])
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if res.returncode != 0:
        err_tail = (res.stderr or "").strip().splitlines()[-5:]
        raise RuntimeError(f"las_descent failed (rc={res.returncode}): {' | '.join(err_tail)}")
    rels = []
    seen = set()
    for ln in res.stdout.splitlines():
        parsed = parse_cado_relation_line(ln)
        if parsed is not None:
            key = (parsed[0], parsed[1])
            if key not in seen:
                seen.add(key)
                rels.append(parsed)
    return rels


def save_binary_logs(tbl, path):
    """Write CP3FB02 compact binary log table (28 bytes/ideal + added_column + bad_ideals + sm)."""
    sm = tbl["sm"]
    logs = tbl["logs"]
    bad_ideals = tbl.get("bad_ideals", [])
    added_col = tbl.get("added_column", 0) % R
    out = bytearray()
    out += CP3_TABLE_MAGIC
    out += struct.pack(
        "<QQIIQQQ",
        R & ((1 << 64) - 1), R >> 64,
        len(sm), len(bad_ideals), len(logs),
        added_col & ((1 << 64) - 1), added_col >> 64,
    )
    for w in sm:
        w %= R
        out += struct.pack("<QQ", w & ((1 << 64) - 1), w >> 64)
    for w in bad_ideals:
        w %= R
        out += struct.pack("<QQ", w & ((1 << 64) - 1), w >> 64)
    for (side, p_val, r_val), lv in logs.items():
        if not (0 <= side <= 255):
            raise ValueError(f"invalid side {side}")
        if not (0 <= p_val < (1 << 32)):
            raise ValueError(f"p_val out of u32 range: {p_val}")
        if r_val == -1:
            r_enc = 0xFFFFFFFF
        elif 0 <= r_val <= p_val and r_val < 0xFFFFFFFF:
            r_enc = r_val
        else:
            raise ValueError(f"r_val out of range for p={p_val}: {r_val}")
        lv %= R
        out += struct.pack("<B3xIIQQ", side, p_val, r_enc, lv & ((1 << 64) - 1), lv >> 64)
    Path(path).write_bytes(bytes(out))


def load_binary_logs(path):
    """Load CP3FB02 compact binary log table."""
    data = Path(path).read_bytes()
    if len(data) < 56 or data[:8] != CP3_TABLE_MAGIC:
        raise ValueError(f"invalid CP3FB02 magic in {path}")
    r_lo, r_hi, n_sm, n_bad, n_logs, ac_lo, ac_hi = struct.unpack_from("<QQIIQQQ", data, 8)
    if (r_lo | (r_hi << 64)) != R:
        raise ValueError("CP3FB02 R mismatch")
    expected = 56 + 16 * (n_sm + n_bad) + 28 * n_logs
    if len(data) != expected:
        raise ValueError(f"CP3FB02 size mismatch: got {len(data)}, expected {expected}")
    added_col = (ac_lo | (ac_hi << 64)) % R
    off = 56
    sm = []
    for _ in range(n_sm):
        lo, hi = struct.unpack_from("<QQ", data, off)
        sm.append((lo | (hi << 64)) % R)
        off += 16
    bad_ideals = []
    for _ in range(n_bad):
        lo, hi = struct.unpack_from("<QQ", data, off)
        bad_ideals.append((lo | (hi << 64)) % R)
        off += 16
    logs = {}
    for side, p_val, r_enc, lo, hi in struct.iter_unpack("<B3xIIQQ", memoryview(data)[off:]):
        r_val = -1 if r_enc == 0xFFFFFFFF else r_enc
        logs[(side, p_val, r_val)] = (lo | (hi << 64)) % R
    return {"logs": logs, "sm": sm, "added_column": added_col, "bad_ideals": bad_ideals}


def load_cado_logs(path):
    """Load either CP3FB02 compact binary or CADO-NFS reconstructlog-dl text output."""
    with open(path, "rb") as fh:
        raw_head = fh.read(8)
    if raw_head == CP3_TABLE_MAGIC:
        return load_binary_logs(path)
    logs = {}
    sm_logs = []
    bad_ideals = []
    added_col = 0
    with open(path, "r", encoding="ascii") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            parts = ln.split()
            if parts[0] == "SM" or (len(parts) > 1 and parts[1] == "SM"):
                sm_logs.append(int(parts[-1]) % R)
            elif len(parts) >= 4 and parts[1].lower() == "added" and parts[2].lower() == "column":
                added_col = int(parts[-1]) % R
            elif len(parts) >= 4 and parts[1].lower() == "bad" and parts[2].lower() == "ideals":
                bad_ideals.append(int(parts[-1]) % R)
            elif len(parts) >= 5:
                # CADO-NFS reconstructlog-dl format: "{idx:x} {p:x} {side:d} {r:x|rat} {log:d}"
                p_val = int(parts[1], 16)
                side = int(parts[2], 10)
                r_val = int(parts[3], 16) if parts[3].lower() != "rat" else -1
                logs[(side, p_val, r_val)] = int(parts[4], 10) % R
    return {"logs": logs, "sm": sm_logs, "added_column": added_col, "bad_ideals": bad_ideals}


def lookup_ideal_log(tbl, side, ell, a, b):
    """Look up the discrete log of the degree-1 ideal (side, ell, a/b mod ell) in tbl."""
    if b % ell == 0:
        r_val = ell  # projective root at infinity
    else:
        r_val = (a * pow(b, -1, ell)) % ell
    return tbl["logs"].get((side, ell, r_val)), r_val


def _bareiss_det(mat):
    """Exact integer determinant via fraction-free Bareiss elimination."""
    n = len(mat)
    M = [list(row) for row in mat]
    sign = 1
    prev = 1
    for k in range(n - 1):
        if M[k][k] == 0:
            for r in range(k + 1, n):
                if M[r][k] != 0:
                    M[k], M[r] = M[r], M[k]
                    sign = -sign
                    break
            else:
                return 0
        piv = M[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * piv - M[i][k] * M[k][j]) // prev
        prev = piv
    return sign * M[n - 1][n - 1]


def poly_resultant(a_poly, b_poly):
    """Exact integer resultant Res(a_poly, b_poly) via Sylvester matrix (coeffs low-to-high)."""
    a = list(a_poly)
    b = list(b_poly)
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    while len(b) > 1 and b[-1] == 0:
        b.pop()
    da, db = len(a) - 1, len(b) - 1
    if da == 0:
        return a[0] ** db
    if db == 0:
        return b[0] ** da
    n = da + db
    mat = [[0] * n for _ in range(n)]
    # Top db rows: shifts of a (high-to-low)
    a_hi = list(reversed(a))
    b_hi = list(reversed(b))
    for i in range(db):
        for j, c in enumerate(a_hi):
            mat[i][i + j] = c
    for i in range(da):
        for j, c in enumerate(b_hi):
            mat[db + i][i + j] = c
    return _bareiss_det(mat)


def eval_poly_homog(poly, a, b):
    """Evaluate homogeneous polynomial F(a, b) = sum_i poly[i] * a^i * b^(d - i)."""
    d = len(poly) - 1
    acc = 0
    a_pow = 1
    b_pows = [1] * (d + 1)
    for i in range(1, d + 1):
        b_pows[i] = b_pows[i - 1] * b
    for i, c in enumerate(poly):
        acc += c * a_pow * b_pows[d - i]
        a_pow *= a
    return acc


def descend_ideal_log(
    side, ell, r_root, tbl, descent_fn, sm_eval_fn=None,
    max_depth=4, memo=None, visiting=None, failed=None,
    bad_ideal_fn=None, min_descent_q=1000,
):
    """Recursively compute log(side, ell, r_root) mod R using tbl + descent_fn.

    descent_fn(side, ell, r_root) must return a list of parsed relations (a, b, p0_list, p1_list)
    where (a - b*x) is divisible by the target ideal (side, ell, r_root).
    Follows CADO-NFS additive-zero DLP convention (side-1 virtual logs already negated):
      added_column + sum_{I on side 0} log(I) + sum_{J on side 1} log(J) + SM(a,b) == 0 (mod R).
    Raises ValueError if tbl["sm"] is non-empty and sm_eval_fn is None.
    """
    if tbl.get("sm") and sm_eval_fn is None:
        raise ValueError("tbl['sm'] is non-empty; pass sm_eval_fn to descend_ideal_log")
    if memo is None:
        memo = {}
    if visiting is None:
        visiting = set()
    if failed is None:
        failed = {}
    key = (side, ell, r_root)
    if key in tbl["logs"]:
        return tbl["logs"][key]
    if key in memo:
        return memo[key]
    if failed.get(key, -1) >= max_depth:
        return None
    if max_depth <= 0 or key in visiting:
        return None
    visiting.add(key)
    try:
        added_col = tbl.get("added_column", 0) % R
        rels = descent_fn(side, ell, r_root)
        saw_cycle = False
        for a, b, p0, p1 in rels:
            # Verify target ideal occurs with multiplicity 1 and matching root r_root on target side
            target_primes = p0 if side == 0 else p1
            if target_primes.count(ell) != 1:
                continue
            r_got = ell if b % ell == 0 else (a * pow(b, -1, ell)) % ell
            if r_got != r_root:
                continue
            # Resolve every other prime ideal on both sides (grouped by multiplicity for bad_ideal_fn)
            total_other = added_col
            ok = True
            for s_idx, plist in ((0, p0), (1, p1)):
                for p_fac, mult in Counter(plist).items():
                    if s_idx == side and p_fac == ell:
                        continue
                    val, r_sub = lookup_ideal_log(tbl, s_idx, p_fac, a, b)
                    if val is not None:
                        total_other = (total_other + mult * val) % R
                        continue
                    if bad_ideal_fn is not None:
                        bad_val = bad_ideal_fn(s_idx, p_fac, mult, a, b)
                        if bad_val is not None:
                            total_other = (total_other + bad_val) % R
                            continue
                    if p_fac >= min_descent_q:
                        if (s_idx, p_fac, r_sub) in visiting:
                            saw_cycle = True
                            ok = False
                            break
                        val = descend_ideal_log(
                            s_idx, p_fac, r_sub, tbl, descent_fn, sm_eval_fn,
                            max_depth=max_depth - 1, memo=memo, visiting=visiting,
                            failed=failed, bad_ideal_fn=bad_ideal_fn, min_descent_q=min_descent_q,
                        )
                        if val is not None:
                            total_other = (total_other + mult * val) % R
                            continue
                    ok = False
                    break
                if not ok:
                    break
            if not ok:
                continue
            sm_delta = sm_eval_fn(a, b) % R if sm_eval_fn is not None else 0
            # CADO-NFS convention: added_column + sum(side 0) + sum(side 1) + sm_delta == 0 (mod R)
            log_q = (-(total_other + sm_delta)) % R
            memo[key] = log_q
            return log_q
        # Only cache failure when not blocked by a cycle in `visiting` (which is path-dependent)
        if not saw_cycle and max_depth > failed.get(key, -1):
            failed[key] = max_depth
        return None
    finally:
        visiting.remove(key)


def verify_ecdlp_solution(d, q_pt):
    """Verify d * G == Q on CP3-240."""
    return c3.ec_mul(d % R, (c3.GX, c3.GY)) == q_pt


def selftest(poly_path=None):
    poly_path = poly_path or (HERE / "cp3_240.poly")
    n, f, g = load_poly(poly_path)
    assert n == P, "poly n != CP3-240 P"
    g_m = monic_mod_p(g)
    w0 = find_field_isomorphism(g_m)
    # Verify multiplicativity of psi: F_p[w]/(w^3+3w+1) -> F_p[x]/(g_m(x))
    u = (1234567, 8901234, 5678901)
    v = (9876543, 2109876, 4321098)
    assert apply_iso(c3.fp3_mul(u, v), w0, g_m) == gfp3_mul(apply_iso(u, w0, g_m), apply_iso(v, w0, g_m), g_m)
    # Map Tate pairing e_r(G, T) into F_p[x]/(g_m(x)) and verify order R + Stage-5A 6D LLL lift
    T = c3.find_fp3_point()
    g1_w = c3.tate_pairing((c3.GX, c3.GY), T)
    g1_x = apply_iso(g1_w, w0, g_m)
    assert gfp3_pow(g1_x, R, g_m) == (1, 0, 0), "mapped pairing does not have order R"
    lifts = stage5a_lll_lift(g1_x, g_m)
    assert lifts, "Stage-5A 6D LLL produced no valid lift"
    A_p, B_p, max_bits = lifts[0]
    # Verify poly_resultant against eval_poly_homog for linear (a - b*x) and Stage-5A degree-2 norm
    assert abs(poly_resultant([17, -3], f)) == abs(eval_poly_homog(f, 17, 3)), "poly_resultant linear check failed"
    res_A_g = abs(poly_resultant(A_p, g))
    res_B_g = abs(poly_resultant(B_p, g))
    assert res_A_g > 0 and res_B_g > 0
    # Verify relation parser, recursive descent tree (2-level synthetic test), and ECDLP verification
    parsed = parse_cado_relation_line("Taken: -12345,67:2,3,b:5,d,13")
    assert parsed == (-12345, 67, [2, 3, 11], [5, 13, 19])
    # Synthetic 2-level descent: q_top (side 1, ell=101) -> q_mid (side 0, ell=97) -> FB {5, 7, 11, 13}
    a1, b1 = 17, 3
    # Choose (a2, b2) with a2/b2 == a1/b1 (mod 97) so both relations share the exact ideal (0, 97, r)
    a2, b2 = (17 * pow(3, -1, 97) * 5) % 97, 5
    def _r(a, b, p): return (a * pow(b, -1, p)) % p
    synth_logs = {
        (0, 5, _r(a1, b1, 5)): 111,
        (1, 7, _r(a1, b1, 7)): 222,
        (0, 11, _r(a2, b2, 11)): 333,
        (1, 13, _r(a2, b2, 13)): 444,
    }
    # CADO-NFS additive-zero convention: added_column + sum(side 0) + sum(side 1) + sm_delta == 0 (mod R)
    # Relation 2 (q_mid=97 on side 0): added_col + log(97) + log(11) + log(13) + sm(a2,b2) == 0
    # Relation 1 (q_top=101 on side 1): added_col + log(97) + log(5) + log(101) + log(7) + sm(a1,b1) == 0
    added_col_test = 55
    sm_fn = lambda a, b: (7 * a + 13 * b) % R
    expected_mid = (-(added_col_test + 333 + 444 + sm_fn(a2, b2))) % R
    expected_top = (-(added_col_test + expected_mid + 111 + 222 + sm_fn(a1, b1))) % R
    def _mock_descent(s, q, r_root):
        if (s, q) == (1, 101):
            return [(a1, b1, [97, 5], [101, 7])]
        if (s, q) == (0, 97):
            return [(a2, b2, [97, 11], [13])]
        return []
    synth_tbl = {"logs": synth_logs, "sm": [999, 888], "added_column": added_col_test, "bad_ideals": [777]}
    got_top = descend_ideal_log(1, 101, _r(a1, b1, 101), synth_tbl, _mock_descent, sm_eval_fn=sm_fn, min_descent_q=2)
    assert got_top == expected_top, f"2-level descent mismatch: {got_top} != {expected_top}"
    # Verify CP3FB02 compact binary log table round-trip + truncation rejection (Windows-safe temp dir)
    with tempfile.TemporaryDirectory() as td:
        bin_f = Path(td) / "cp3_test.bin"
        save_binary_logs(synth_tbl, bin_f)
        loaded = load_cado_logs(bin_f)
        assert loaded == synth_tbl, "CP3FB02 round-trip failed"
        bin_f.write_bytes(bin_f.read_bytes()[:-4])
        try:
            load_binary_logs(bin_f)
            raise AssertionError("truncated CP3FB02 did not raise ValueError")
        except ValueError:
            pass
    k_test = 0xCAFEBABE123456789ABCDEF % R
    assert verify_ecdlp_solution(k_test, c3.ec_mul(k_test, (c3.GX, c3.GY)))
    print(f"[PASS] CP3-240 psi cache, incremental 6D LLL, 2-level descent, CP3FB02 binary & verify verified!")
    print(f"       w0 in F_p[x]/(poly1) verified multiplicative; mapped e_r(G, T)^R == 1")
    print(f"       Stage-5A 6D LLL max|coeff| = {max_bits} bits (~p^(1/2) = 120 bits)")


def main():
    ap = argparse.ArgumentParser(description="CP3-240 Conjugation NFS online solver")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--poly", type=str, default=str(HERE / "cp3_240.poly"))
    ap.add_argument("--logs", type=str, default="")
    args = ap.parse_args()
    if args.selftest or not args.logs:
        selftest(args.poly)
        return
    tbl = load_cado_logs(args.logs)
    print(f"Loaded CP3-240 CADO logs: {len(tbl['logs'])} ideals, {len(tbl['sm'])} SMs")


if __name__ == "__main__":
    main()
