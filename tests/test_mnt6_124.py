#!/usr/bin/env python3
"""Acceptance, CPU/CUDA parity, and protocol tests for MNT6-124 SexTNFS solver.

Runs cleanly on:
  - CPU-only hosts (macOS / Linux CI without CUDA or without the 1.02 GB table)
  - CUDA hosts (e.g., RTX 5090 sm_120) with or without the precomputed table

Run from the repository root:
  python3 tests/test_mnt6_124.py
"""
import ctypes
import math
import os
import secrets
import struct
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MNT6_DIR = ROOT / "solvers" / "mnt6_124"
RUNNER_DIR = ROOT / "runner"
sys.path.insert(0, str(MNT6_DIR))
sys.path.insert(0, str(RUNNER_DIR))

import mnt6_algebra as m6  # noqa: E402
import solve_mnt6 as s6  # noqa: E402


# Archived drand quicknet beacon (round 34685812) used in tests/test_e2e_offline.py
ARCHIVE_ROUND = 34685812
ARCHIVE_SIG = (
    "9578fad75fbdda4a24278a995939f237fb3bdd0698554f55"
    "685b930c7623fff17ef7c2831351d0dc13a5e592f7f5ff8b"
)


class ProjIdeal6D_CUDA(ctypes.Structure):
    _fields_ = [
        ("ell", ctypes.c_uint32),
        ("s", ctypes.c_uint32 * 5),
        ("lg", ctypes.c_uint32),
    ]


class Slice4_CUDA(ctypes.Structure):
    _fields_ = [
        ("c2", ctypes.c_int16),
        ("c3", ctypes.c_int16),
        ("c4", ctypes.c_int16),
        ("c5", ctypes.c_int16),
    ]


assert ctypes.sizeof(ProjIdeal6D_CUDA) == 28
assert ctypes.sizeof(Slice4_CUDA) == 8


def _find_table_dir():
    env_dir = os.environ.get("MNT6_TABLE_DIR", "").strip()
    if env_dir:
        d = Path(env_dir)
        return d if (d / "vlogs.bin").exists() and (d / "col_map.bin").exists() else None
    d = ROOT / "data" / "tables" / "mnt6_124"
    return d if (d / "vlogs.bin").exists() and (d / "col_map.bin").exists() else None


def _has_cuda_5a(lib) -> bool:
    if not hasattr(lib, "mnt6_cuda_5a_available_host"):
        return False
    lib.mnt6_cuda_5a_available_host.argtypes = []
    lib.mnt6_cuda_5a_available_host.restype = ctypes.c_int
    return lib.mnt6_cuda_5a_available_host() == 1


def _has_serve_subcommand() -> bool:
    r = subprocess.run(
        [sys.executable, str(MNT6_DIR / "solve_mnt6.py"), "serve", "--help"],
        capture_output=True,
        text=True,
    )
    return r.returncode == 0


def _solve_linear_fraction(mat, vec):
    """Exact rational solve for c * mat = vec (rows of mat) -> returns c."""
    n = len(mat)
    # Augmented matrix of mat^T | vec^T
    aug = [[Fraction(mat[j][i]) for j in range(n)] + [Fraction(vec[i])] for i in range(n)]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if aug[r][col] != 0:
                piv = r
                break
        if piv is None:
            return None
        aug[col], aug[piv] = aug[piv], aug[col]
        inv_p = Fraction(1) / aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] *= inv_p
        for r in range(n):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                for j in range(col, n + 1):
                    aug[r][j] -= fac * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _modinv32(a: int, m: int) -> int:
    return pow(a, -1, m)


def _gen_small_sieve_ideals(limit: int = 1024):
    """Generate small split g-side and f-side (ell, wl, rl, lg) tuples."""
    g_ideals = []
    f_ideals = []
    for ell in range(13, limit + 1):
        if ell % 7 not in (1, 6) or not s6.is_prime(ell):
            continue
        w_roots = s6.cubic_roots_k3(ell)
        if len(w_roots) != 3:
            continue
        lg = max(1, round(math.log2(ell)))
        for rl in s6.poly_roots_z(0, ell):
            for wl in w_roots:
                g_ideals.append((ell, wl, rl, lg))
        for rl in s6.poly_roots_z(1, ell):
            for wl in w_roots:
                f_ideals.append((ell, wl, rl, lg))
    return g_ideals, f_ideals


def _project_ideals_cuda(ideals, V):
    out = []
    for ell, wl, rl, lg in ideals:
        w1 = wl % ell
        w2 = (w1 * w1) % ell
        rz = rl % ell
        A_vals = []
        for k in range(6):
            av = (V[k][0] + V[k][1] * w1 + V[k][2] * w2) % ell
            bv = (V[k][3] + V[k][4] * w1 + V[k][5] * w2) % ell
            A_vals.append((av + bv * rz) % ell)
        if A_vals[0] == 0:
            continue
        inv0 = _modinv32(A_vals[0], ell)
        s_arr = (ctypes.c_uint32 * 5)(*[((ell - A_vals[k + 1]) * inv0) % ell for k in range(5)])
        out.append(ProjIdeal6D_CUDA(ell=ell, s=s_arr, lg=lg))
    return out


# ---------------- 1. Algebra & Tower Checks ----------------
def test_algebra_and_tower():
    t0 = time.time()
    assert m6.P == 0x0E9A93C834234C2431400A30C6EB34C5
    assert m6.A == 0x073D4D36B842B49DD347B163BA234C45
    assert m6.B == 0x04D388CF2581CDBE8CDA76427C17882E
    assert m6.R == 0x0E9A93C834234C246E64E13B4E5969B7
    assert (m6.GX, m6.GY) == (0x05, 0x0648A382F6F3D6663018F19F0A027C24)
    assert m6.X_PARAM == -2202941387848489593
    assert m6.M_PARAM == 4 - 2 * m6.X_PARAM == 4405882775696979190
    assert m6.P.bit_length() == 124 and m6.R.bit_length() == 124
    assert 4 * (m6.X_PARAM ** 2) + 1 == m6.P
    assert (m6.M_PARAM - 4) ** 2 + 1 == m6.P

    # Run mnt6_algebra.selftest() (curve, R*G==O, Tate bilinearity, C6 orbit direction)
    m6.selftest()

    # Verify g-side and f-side Schirokauer map homomorphism + degree-3 f-side norm & SM
    a1, b1 = (2, 1, -1), (1, 0, 1)
    a2, b2 = (1, -1, 2), (0, 1, 1)
    a3, b3 = (3, 1, 0), (1, -1, 0)

    def k3_add(x, y):
        return (x[0] + y[0], x[1] + y[1], x[2] + y[2])

    def k3_sc(x, s):
        return (x[0] * s, x[1] * s, x[2] * s)

    # K_g product: (a1 + b1 Z)(a2 + b2 Z) = (a1 a2 + M b1 b2) + (a1 b2 + b1 a2) Z
    prod_ga = k3_add(m6.k3_mul(a1, a2), k3_sc(m6.k3_mul(b1, b2), m6.M_PARAM))
    prod_gb = k3_add(m6.k3_mul(a1, b2), m6.k3_mul(b1, a2))
    ng1, nf1 = m6.eval_norms(a1, b1)
    ng2, nf2 = m6.eval_norms(a2, b2)
    ng3, nf3 = m6.eval_norms(a3, b3)
    ng_p, _ = m6.eval_norms(prod_ga, prod_gb)
    assert ng_p == ng1 * ng2, "g-side norm not multiplicative"
    assert m6.sm_projected_g(prod_ga, prod_gb) == (m6.sm_projected_g(a1, b1) + m6.sm_projected_g(a2, b2)) % m6.R

    # K_f degree-3 product: (a1+b1Z)(a2+b2Z)(a3+b3Z) = c0 + c1 Z + c2 Z^2 + c3 Z^3
    ac = m6.k3_mul(a1, a2)
    ad_bc = k3_add(m6.k3_mul(a1, b2), m6.k3_mul(b1, a2))
    bd = m6.k3_mul(b1, b2)
    c0 = m6.k3_mul(ac, a3)
    c1 = k3_add(m6.k3_mul(ac, b3), m6.k3_mul(ad_bc, a3))
    c2 = k3_add(m6.k3_mul(ad_bc, b3), m6.k3_mul(bd, a3))
    c3 = m6.k3_mul(bd, b3)
    assert m6.eval_norm_f_deg3(c0, c1, c2, c3) == nf1 * nf2 * nf3, "deg3 f-norm mismatch"
    sf1 = m6.sm_projected_f(a1, b1)
    sf2 = m6.sm_projected_f(a2, b2)
    sf3 = m6.sm_projected_f(a3, b3)
    sf_deg3 = m6.sm_projected_f_deg3(c0, c1, c2, c3)
    assert sf_deg3 == ((sf1[0] + sf2[0] + sf3[0]) % m6.R, (sf1[1] + sf2[1] + sf3[1]) % m6.R)

    # C_6 equivariance of all 3 Schirokauer maps under Phi(a + bZ) = sigma(a) - sigma(b)Z
    sm_orig = m6.sm_projected(a1, b1)
    sm_phi = m6.sm_projected(m6.sigma_k3(a1), tuple(-x for x in m6.sigma_k3(b1)))
    assert sm_phi == tuple((v * m6.W6_POW[1]) % m6.R for v in sm_orig), "SM C6 equivariance mismatch"

    print(f"[PASS] Algebra & tower checks (constants, Tate, C6, 3 SMs, deg-3 norm) ({time.time() - t0:.2f}s)")


# ---------------- 2. C ABI & CPU Unit Checks ----------------
def test_c_abi_and_cpu_units():
    t0 = time.time()
    lib = s6.get_descent_lib()
    for sym in (
        "mnt6_table_load", "mnt6_table_lookup", "mnt6_table_get_sm",
        "mnt6_factor_str", "mnt6_stage5a_search",
        "mnt6_stage5b_search_u128", "mnt6_stage5b_search",
    ):
        assert hasattr(lib, sym), f"Missing required C ABI symbol: {sym}"

    # Host CUDA diagnostic hooks
    host_hooks = (
        "mnt6_cuda_5a_available_host",
        "mnt6_cuda_cofac_available_host",
        "mnt6_cuda_sieve6d_sq_available_host",
    )
    hook_vals = {}
    for hook in host_hooks:
        if hasattr(lib, hook):
            fn = getattr(lib, hook)
            fn.argtypes = []
            fn.restype = ctypes.c_int
            val = fn()
            assert val in (0, 1), f"{hook}() returned {val}, expected 0 or 1"
            hook_vals[hook] = val
    if len(hook_vals) < len(host_hooks):
        missing = [h for h in host_hooks if h not in hook_vals]
        print(f"[NOTE] CUDA host availability hooks not yet exported in libdescent_mnt6: {missing}")

    # Test mnt6_factor_str on synthetic smooth composites & failure on >max_bits prime
    factors_in = [1000003, 1000033, 1073741827, 1099511627791, 1099511627807]
    comp = 1
    for p in factors_in:
        comp *= p
    lo = (ctypes.c_uint64 * 128)()
    hi = (ctypes.c_uint64 * 128)()
    cnt = lib.mnt6_factor_str(str(comp).encode(), 45, lo, hi, 128)
    assert cnt >= len(factors_in), f"mnt6_factor_str returned cnt={cnt} for {comp}"
    rem = comp
    for i in range(cnt):
        pf = (int(hi[i]) << 64) | int(lo[i])
        assert pf > 1 and rem % pf == 0, f"mnt6_factor_str returned non-factor {pf}"
        while rem % pf == 0:
            rem //= pf
    assert rem == 1, f"mnt6_factor_str left unfactored remainder {rem}"

    # Reject composite containing a prime > max_bits
    big_p = 18446744073709551557  # 64-bit prime
    rc_fail = lib.mnt6_factor_str(str(big_p * 1000003).encode(), 50, lo, hi, 128)
    assert rc_fail == -2, f"expected -2 when prime exceeds max_bits=50, got {rc_fail}"

    # Verify gmp_ecm_split does not skip primes 2,3,5,7,13 when B1_limit=1500 < 10000
    assert hasattr(lib, "mnt6_ecm_split_str"), "missing mnt6_ecm_split_str C ABI"
    p_ecm1 = 1125899911766017  # 2^13 || (p_ecm1 - 1), smooth Suyama order at B1=1500
    p_ecm2 = 1125899906842679
    ecm_buf = ctypes.create_string_buffer(256)
    rc_ecm = lib.mnt6_ecm_split_str(str(p_ecm1 * p_ecm2).encode(), 4, 1500, ecm_buf, 256)
    assert rc_ecm == 1, f"mnt6_ecm_split_str failed at B1_limit=1500 (rc={rc_ecm})"
    fac_ecm = int(ecm_buf.value.decode())
    assert fac_ecm in (p_ecm1, p_ecm2), f"unexpected ECM factor {fac_ecm}"

    # Synthetic tiny Mnt6Table binary load & C6 orbit lookup round-trip in isolated subprocess
    # (isolates the C++ g_tbl global singleton from any real table loaded later)
    with tempfile.TemporaryDirectory(prefix="mnt6_syn_tbl_") as td:
        tmp = Path(td)
        sms = [
            0x0123456789ABCDEF0123456789ABCDE % m6.R,
            0x0A1B2C3D4E5F60718293A4B5C6D7E8F % m6.R,
            0x0777777777777777777777777777777 % m6.R,
        ]
        # Build 3 known canonical C6 ideals (side 0 and side 1) + 1 unknown ideal
        raw_ideals = [
            (0, 29, 24, 15, 0x0555555555555555555555555555555 % m6.R, 1),
            (1, 41, 12, 11, 0x0666666666666666666666666666666 % m6.R, 1),
            (1, 113, 30, 17, 0x0888888888888888888888888888888 % m6.R, 1),
            (0, 43, 19, 7, 0x0999999999999999999999999999999 % m6.R, 0),
        ]
        entries = []
        for side, ell, wl, rl, vlog, known_flag in raw_ideals:
            key, _ = m6.canon_orbit_c6(side, ell, wl, rl)
            entries.append((key[0], key[1], key[2], key[3], vlog, known_flag))

        tot_cols = len(entries)
        n_known = sum(e[5] for e in entries)
        mask64 = (1 << 64) - 1

        with open(tmp / "vlogs.bin", "wb") as fv, open(tmp / "col_map.bin", "wb") as fc:
            fv.write(struct.pack("<4I", 0x564C4F47, tot_cols, 3, n_known))
            fc.write(struct.pack("<4I", 0x434D4150, tot_cols, 3, n_known))
            for sv in sms:
                fv.write(struct.pack("<2Q", sv & mask64, sv >> 64))
            fv.write(bytes(e[5] for e in entries))
            for _, _, _, _, vlog, _ in entries:
                fv.write(struct.pack("<2Q", vlog & mask64, vlog >> 64))
            for side, ell, rw, rr, _, _ in entries:
                fc.write(struct.pack("<3I4B", ell, rw, rr, side, 0x3F, 1, 0))

        child_code = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import mnt6_algebra as m6
import solve_mnt6 as s6

tbl = s6.Mnt6Table(Path(sys.argv[2]))
assert tbl.n_known == 3, f"expected n_known=3, got {tbl.n_known}"
expected_sms = [int(x, 16) for x in sys.argv[3:6]]
assert tbl.sm_vlogs == expected_sms, f"SM mismatch: {tbl.sm_vlogs} != {expected_sms}"

checks = [
    (0, 29, 24, 15, int(sys.argv[6], 16)),
    (1, 41, 12, 11, int(sys.argv[7], 16)),
    (1, 113, 30, 17, int(sys.argv[8], 16)),
]
for side, ell, wl, rl, rep_vlog in checks:
    cw, cr = wl % ell, rl % ell
    for step in range(6):
        got = tbl.lookup(side, ell, cw, cr)
        key, k_idx = m6.canon_orbit_c6(side, ell, cw, cr)
        expected = (rep_vlog * m6.W6_POW[k_idx]) % m6.R
        assert got == expected, f"orbit lookup mismatch at step={step} side={side} ell={ell}"
        cw = (cw * cw - 2) % ell
        cr = (-cr) % ell

assert tbl.lookup(0, 43, 19, 7) is None, "known=0 ideal should return None"
assert tbl.lookup(0, 71, 1, 1) is None, "missing ideal should return None"
"""
        args = [
            sys.executable, "-c", child_code,
            str(MNT6_DIR), str(tmp),
            *(hex(x) for x in sms),
            *(hex(e[4]) for e in entries[:3]),
        ]
        res = subprocess.run(args, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"Synthetic Mnt6Table round-trip failed:\n{res.stdout}\n{res.stderr}"

    print(f"[PASS] C ABI & CPU unit checks (mnt6_factor_str + synthetic Mnt6Table round-trip) ({time.time() - t0:.2f}s)")


# ---------------- 3. CUDA Unit & Differential Parity ----------------
def test_cuda_unit_and_parity():
    lib = s6.get_descent_lib()
    if not _has_cuda_5a(lib):
        print("[SKIP] CUDA unit & parity checks (mnt6_cuda_5a_available_host() != 1)")
        return

    t0 = time.time()
    for fn_name in (
        "mnt6_cuda_5a_available",
        "mnt6_cuda_cofac_available",
        "mnt6_cuda_sieve6d_sq_available",
        "mnt4_cuda_rho128_available",
    ):
        assert hasattr(lib, fn_name), f"Missing CUDA availability function: {fn_name}"
        fn = getattr(lib, fn_name)
        fn.argtypes = []
        fn.restype = ctypes.c_int
        assert fn() == 1, f"{fn_name}() returned != 1 on CUDA host"

    # --- 3a. Stage-5A CUDA enumeration & scoring parity ---
    lib.mnt6_cuda_5a_enum_score.argtypes = [
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int,
        ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64),
    ]
    lib.mnt6_cuda_5a_enum_score.restype = ctypes.c_int

    # Construct 2 valid rank-12 integer bases:
    # Basis 0 includes a smooth deg-3 product (a1+b1Z)(a2+b2Z)(a3+b3Z) whose prime factors
    # are all tiny split primes (< 1000) so Barrett scoring gives nb - score near 0.
    def _k3_add(x, y):
        return (x[0] + y[0], x[1] + y[1], x[2] + y[2])

    a1, b1 = (2, 1, 0), (1, 0, 0)
    a2, b2 = (1, 1, 0), (0, 1, 0)
    a3, b3 = (1, 0, 1), (1, 0, 0)
    ac = m6.k3_mul(a1, a2)
    ad_bc = _k3_add(m6.k3_mul(a1, b2), m6.k3_mul(b1, a2))
    bd = m6.k3_mul(b1, b2)
    s0 = m6.k3_mul(ac, a3)
    s1 = _k3_add(m6.k3_mul(ac, b3), m6.k3_mul(ad_bc, a3))
    s2 = _k3_add(m6.k3_mul(ad_bc, b3), m6.k3_mul(bd, a3))
    s3 = m6.k3_mul(bd, b3)
    smooth_row = list(s0) + list(s1) + list(s2) + list(s3)

    B0 = [[2 if i == j else 0 for j in range(12)] for i in range(12)]
    B0[3] = smooth_row  # smooth_row[3] == 2 or non-zero; ensure invertible if needed:
    if B0[3][3] == 0:
        B0[3] = [smooth_row[j] + (1 if j == 3 else 0) for j in range(12)]
    B1 = [[3 if i == j else (1 if j == (i + 1) % 12 else 0) for j in range(12)] for i in range(12)]
    bases = [B0, B1]

    bases_in = (ctypes.c_int64 * (2 * 145))()
    for tid, B in enumerate(bases):
        off = tid * 145
        bases_in[off] = tid
        for r in range(12):
            for c in range(12):
                bases_in[off + 1 + r * 12 + c] = B[r][c]

    max_out = 512
    out_vecs = (ctypes.c_int64 * (max_out * 13))()
    n_out = lib.mnt6_cuda_5a_enum_score(bases_in, 2, ctypes.c_float(400.0), ctypes.c_float(380.0), max_out, out_vecs)
    assert n_out > 0, "mnt6_cuda_5a_enum_score returned 0 vectors on small bases"

    for i in range(min(n_out, 64)):
        tid = int(out_vecs[i * 13])
        vec = [int(out_vecs[i * 13 + 1 + j]) for j in range(12)]
        assert tid in (0, 1), f"unexpected trial_id {tid}"
        assert any(vec[j] != 0 for j in (3, 4, 5, 9, 10, 11)), "zero odd-Z vector returned"
        coeffs = _solve_linear_fraction(bases[tid], vec)
        assert coeffs is not None and all(c.denominator == 1 for c in coeffs), (
            f"returned vector not in input lattice {tid}"
        )
        nf = m6.eval_norm_f_deg3(tuple(vec[0:3]), tuple(vec[3:6]), tuple(vec[6:9]), tuple(vec[9:12]))
        assert nf > 0 and nf.bit_length() <= 401, f"norm bitlength {nf.bit_length()} out of max_nb=400 range"

    # Differential check: tight max_rem=16.0 on B0 catches smooth_row (nb - score ~ 11.1)
    n_tight = lib.mnt6_cuda_5a_enum_score(bases_in, 1, ctypes.c_float(400.0), ctypes.c_float(16.0), max_out, out_vecs)
    assert 1 <= n_tight <= n_out, f"unexpected tight count n_tight={n_tight}, n_out={n_out}"

    # --- 3b. Multi-limb CUDA cofactorization (4-limb 160-bit & 6-limb 300-bit) ---
    lib.mnt6_cuda_cofac_batch.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.mnt6_cuda_cofac_batch.restype = ctypes.c_int

    def _next_prime_bits(bits: int) -> int:
        while True:
            cand = secrets.randbits(bits) | (1 << (bits - 1)) | 1
            if s6.is_prime(cand):
                return cand

    for max_limbs, p_bits_list, label in (
        (4, (28, 40, 92), "160-bit 4-limb"),
        (6, (30, 42, 228), "300-bit 6-limb"),
    ):
        cnt = 12
        composites = []
        for _ in range(cnt):
            n_val = 1
            for pb in p_bits_list:
                n_val *= _next_prime_bits(pb)
            composites.append(n_val)
        limbs_in = (ctypes.c_uint64 * (cnt * max_limbs))()
        for idx, n_val in enumerate(composites):
            for l_i in range(max_limbs):
                limbs_in[idx * max_limbs + l_i] = (n_val >> (64 * l_i)) & ((1 << 64) - 1)
        fac_out = (ctypes.c_uint64 * (cnt * max_limbs))()
        ok_out = (ctypes.c_uint8 * cnt)()
        rc = lib.mnt6_cuda_cofac_batch(limbs_in, cnt, max_limbs, 2048, 2000, 16, fac_out, ok_out)
        assert rc == cnt, f"mnt6_cuda_cofac_batch({label}) returned {rc}, expected {cnt}"
        n_split = 0
        for idx, n_val in enumerate(composites):
            if ok_out[idx]:
                f_val = 0
                for l_i in range(max_limbs):
                    f_val |= int(fac_out[idx * max_limbs + l_i]) << (64 * l_i)
                assert 1 < f_val < n_val and n_val % f_val == 0, (
                    f"invalid CUDA cofac factor {f_val} for {n_val} ({label})"
                )
                n_split += 1
        assert n_split >= cnt - 2, f"too few {label} composites split: {n_split}/{cnt}"

    # --- 3c. Shared 128-bit CUDA rho (80-124 bit composites) ---
    lib.mnt4_cuda_rho128_batch.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.mnt4_cuda_rho128_batch.restype = ctypes.c_int

    rho_comps = []
    for b1, b2 in ((25, 56), (26, 62), (28, 64), (29, 66), (30, 70), (31, 74), (32, 80), (34, 86)):
        rho_comps.append(_next_prime_bits(b1) * _next_prime_bits(b2))
    rcnt = len(rho_comps)
    n_lo = (ctypes.c_uint64 * rcnt)(*[n & ((1 << 64) - 1) for n in rho_comps])
    n_hi = (ctypes.c_uint64 * rcnt)(*[n >> 64 for n in rho_comps])
    f_lo = (ctypes.c_uint64 * rcnt)()
    f_hi = (ctypes.c_uint64 * rcnt)()
    ok_r = (ctypes.c_uint8 * rcnt)()
    rc_r = lib.mnt4_cuda_rho128_batch(n_lo, n_hi, rcnt, 500000, f_lo, f_hi, ok_r)
    assert rc_r == rcnt, f"mnt4_cuda_rho128_batch returned {rc_r}, expected {rcnt}"
    n_rho = 0
    for i, n_val in enumerate(rho_comps):
        if ok_r[i]:
            f_val = int(f_lo[i]) | (int(f_hi[i]) << 64)
            assert 1 < f_val < n_val and n_val % f_val == 0, f"invalid rho128 factor {f_val} for {n_val}"
            n_rho += 1
    assert n_rho >= rcnt - 1, f"too few 80-124b composites factored: {n_rho}/{rcnt}"

    # --- 3d. Stage-5B 6D special-q CUDA sieve (35-bit g-side & f-side special-q) ---
    lib.mnt6_cuda_sieve6d_sq.argtypes = [
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ProjIdeal6D_CUDA), ctypes.c_int,
        ctypes.POINTER(ProjIdeal6D_CUDA), ctypes.c_int,
        ctypes.POINTER(Slice4_CUDA), ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.POINTER(ctypes.c_int64),
    ]
    lib.mnt6_cuda_sieve6d_sq.restype = ctypes.c_int

    small_g, small_f = _gen_small_sieve_ideals(1024)
    slices_py = []
    for c5 in range(0, 3):
        for c4 in range(-2, 3):
            for c3 in range(-2, 3):
                for c2 in range(-2, 3):
                    if c2 * c2 + c3 * c3 + c4 * c4 + c5 * c5 > 4:
                        continue
                    if (
                        (c5 > 0)
                        or (c5 == 0 and c4 > 0)
                        or (c5 == 0 and c4 == 0 and c3 > 0)
                        or (c5 == 0 and c4 == 0 and c3 == 0 and c2 >= 0)
                    ):
                        slices_py.append((c2 * c2 + c3 * c3 + c4 * c4 + c5 * c5, c2, c3, c4, c5))
    slices_py.sort()
    slices_arr = (Slice4_CUDA * len(slices_py))(*[Slice4_CUDA(c2=s[1], c3=s[2], c4=s[3], c5=s[4]) for s in slices_py])

    for q_side in (0, 1):
        q = (1 << 34) + 1
        wl = rl = None
        while True:
            if q % 7 in (1, 6) and (q_side == 0 or q % 4 == 1) and s6.is_prime(q):
                r_roots = s6.poly_roots_z(q_side, q)
                if r_roots:
                    wl = s6.cubic_roots_k3(q)[0]
                    rl = r_roots[0]
                    break
            q += 2
        V = s6.stage5b_special_q_lattice(q, wl, rl)
        V_flat = (ctypes.c_int64 * 36)(*[V[r][c] for r in range(6) for c in range(6)])
        pg_list = _project_ideals_cuda(small_g, V)
        pf_list = _project_ideals_cuda(small_f, V)
        pg_arr = (ProjIdeal6D_CUDA * len(pg_list))(*pg_list)
        pf_arr = (ProjIdeal6D_CUDA * len(pf_list))(*pf_list)
        out_ab = (ctypes.c_int64 * (256 * 6))()
        nc = lib.mnt6_cuda_sieve6d_sq(
            V_flat, pg_arr, len(pg_list), pf_arr, len(pf_list),
            slices_arr, len(slices_py), 64, 16, 1, 0, 256, out_ab,
        )
        assert nc > 0, f"mnt6_cuda_sieve6d_sq returned {nc} on 35-bit side={q_side} q={q}"
        for idx in range(min(nc, 64)):
            a = tuple(int(out_ab[idx * 6 + j]) for j in range(3))
            b = tuple(int(out_ab[idx * 6 + 3 + j]) for j in range(3))
            assert a != (0, 0, 0) and b != (0, 0, 0)
            ng, nf = m6.eval_norms(a, b)
            target_norm = ng if q_side == 0 else nf
            assert target_norm % q == 0, f"side={q_side} candidate {idx} norm not divisible by q={q}"

    print(f"[PASS] CUDA unit & differential parity (5A, cofac 4/6-limb, rho128, sieve6d_sq) ({time.time() - t0:.2f}s)")


# ---------------- 4. Table-dependent & `serve` Framing Checks ----------------
def test_cli_serve_framing_and_table_e2e():
    t0 = time.time()
    solver_py = str(MNT6_DIR / "solve_mnt6.py")

    # Always check --help works
    r_help = subprocess.run([sys.executable, solver_py, "--help"], capture_output=True, text=True)
    assert r_help.returncode == 0, f"solve_mnt6.py --help failed: {r_help.stderr}"

    # Always check selftest works (even when table is absent)
    with tempfile.TemporaryDirectory(prefix="mnt6_empty_tbl_") as empty_td:
        r_st = subprocess.run(
            [sys.executable, solver_py, "selftest", "--table-dir", empty_td],
            capture_output=True, text=True,
        )
        assert r_st.returncode == 0, f"solve_mnt6.py selftest failed:\n{r_st.stdout}\n{r_st.stderr}"

    # Check mocked `serve` framing if `serve` subcommand is implemented
    if _has_serve_subcommand():
        d_mock = 0x05A5A5A5A5A5A5A5A5A5A5A5A5A5A5A5 % m6.R
        Q_mock = m6.ec_mul(d_mock, (m6.GX, m6.GY))
        mock_harness = """
import sys
sys.path.insert(0, sys.argv[1])
d_val = int(sys.argv[2], 16)
import solve_mnt6 as s6

class MockSolver:
    def __init__(self, table_dir=None, threads=0):
        print("[mock-init] loaded table and warmed up CUDA", file=sys.stderr, flush=True)
        self.lib = None
        self.base_vlog = 1
    def get_base_vlog(self, max_bits=74, root_budget=30.0):
        return 1
    def solve(self, Qx, Qy, max_bits=74, root_budget=30.0):
        print("[5A] mock smooth lift", file=sys.stderr, flush=True)
        print("[5B] mock descent", file=sys.stderr, flush=True)
        return d_val

s6.Mnt6Solver = MockSolver
sys.argv = ["solve_mnt6.py", "serve"]
s6.main()
"""
        r_mock = subprocess.run(
            [sys.executable, "-c", mock_harness, str(MNT6_DIR), f"{d_mock:x}"],
            input=f"{Q_mock[0]:x} {Q_mock[1]:x}\n",
            capture_output=True, text=True, timeout=15,
        )
        assert r_mock.returncode == 0, f"mocked serve failed:\n{r_mock.stderr}"
        lines = r_mock.stdout.splitlines()
        assert lines == ["ready", f"{d_mock:032x}"], (
            f"serve stdout framing polluted or wrong: {lines!r}\nstderr={r_mock.stderr!r}"
        )
        assert "[5A]" in r_mock.stderr, "diagnostic logs were not routed to stderr"
    else:
        print("[NOTE] solve_mnt6.py serve subcommand not yet landed; skipping serve framing check")

    # Table-dependent checks
    tbl_dir = _find_table_dir()
    if tbl_dir is None:
        print(f"[SKIP] Table-dependent verify-rels / solve / serve E2E (no vlogs.bin found) ({time.time() - t0:.2f}s)")
        return

    # Always run verify-rels when table is present
    r_vr = subprocess.run(
        [sys.executable, solver_py, "verify-rels", "--table-dir", str(tbl_dir), "--limit", "50"],
        capture_output=True, text=True, timeout=120,
    )
    assert r_vr.returncode == 0, f"verify-rels failed:\n{r_vr.stdout}\n{r_vr.stderr}"
    assert "50/50" in r_vr.stdout, f"unexpected verify-rels output: {r_vr.stdout!r}"

    # Full E2E solve + serve on live keypairs when CUDA is available (or MNT6_CPU_E2E=1)
    lib = s6.get_descent_lib()
    run_full_e2e = _has_cuda_5a(lib) or os.environ.get("MNT6_CPU_E2E") == "1"
    if not run_full_e2e:
        print(f"[PASS] Table verify-rels 50/50; skipping slow full E2E solve/serve on CPU-only host ({time.time() - t0:.2f}s)")
        return

    d1 = secrets.randbelow(m6.R - 2) + 1
    Q1 = m6.ec_mul(d1, (m6.GX, m6.GY))
    r_sv = subprocess.run(
        [sys.executable, solver_py, "solve", f"{Q1[0]:x}", f"{Q1[1]:x}", "--table-dir", str(tbl_dir)],
        capture_output=True, text=True, timeout=300,
    )
    assert r_sv.returncode == 0, f"solve_mnt6.py solve failed:\n{r_sv.stdout}\n{r_sv.stderr}"
    # Extract recovered scalar from stdout
    out_lines = [ln.strip() for ln in r_sv.stdout.splitlines() if ln.strip()]
    assert len(out_lines) >= 1, f"solve produced no stdout: {r_sv.stdout!r}"
    if _has_serve_subcommand():
        assert len(out_lines) == 1 and len(out_lines[0]) == 32, (
            f"solve stdout should be a single 32-char hex scalar, got {out_lines!r}"
        )
    d_got = int(out_lines[-1], 16)
    assert d_got == d1 and m6.ec_mul(d_got, (m6.GX, m6.GY)) == Q1, (
        f"solve returned wrong d={hex(d_got)}, expected {hex(d1)}"
    )

    if _has_serve_subcommand():
        d2 = secrets.randbelow(m6.R - 2) + 1
        Q2 = m6.ec_mul(d2, (m6.GX, m6.GY))
        p = subprocess.Popen(
            [sys.executable, solver_py, "serve", "--table-dir", str(tbl_dir)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            ready_line = p.stdout.readline().strip()
            assert ready_line == "ready", f"serve first stdout line was {ready_line!r}, expected 'ready'"
            for d_exp, Q_cur in ((d1, Q1), (d2, Q2)):
                p.stdin.write(f"{Q_cur[0]:x} {Q_cur[1]:x}\n")
                p.stdin.flush()
                ans_line = p.stdout.readline().rstrip("\r\n")
                assert len(ans_line) == 32, f"expected 32-char hex line, got {ans_line!r}"
                d_ans = int(ans_line, 16)
                assert d_ans == d_exp and m6.ec_mul(d_ans, (m6.GX, m6.GY)) == Q_cur
            p.stdin.close()
            rc = p.wait(timeout=15)
            assert rc == 0, f"serve exited with {rc}"
            rem_out = p.stdout.read()
            assert rem_out == "", f"unexpected extra stdout after serve queries: {rem_out!r}"
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()

    print(f"[PASS] Table verify-rels + real E2E solve & serve checks ({time.time() - t0:.2f}s)")


# ---------------- 5. Runner Wiring Checks ----------------
def test_runner_wiring():
    t0 = time.time()
    import derive_q
    import ecdlp

    if "mnt6-124" not in ecdlp.CURVES:
        print("[SKIP] runner/ecdlp.py does not yet include 'mnt6-124' (M4 pending)")
    else:
        C = ecdlp.Curve("mnt6-124")
        assert C.p == m6.P, "runner/ecdlp.py mnt6-124 p mismatch"
        assert C.a == m6.A, "runner/ecdlp.py mnt6-124 a mismatch (must not default to p-3!)"
        assert C.b == m6.B, "runner/ecdlp.py mnt6-124 b mismatch"
        assert C.n == m6.R, "runner/ecdlp.py mnt6-124 n mismatch"
        assert C.G == (m6.GX, m6.GY), "runner/ecdlp.py mnt6-124 G mismatch"
        assert C.nb == 16, f"runner/ecdlp.py mnt6-124 nb={C.nb}, expected 16"
        assert C.on_curve(C.G) and C.mul(C.n, C.G) is None
        d_sig = 0x0123456789ABCDEF0123456789ABCDE % C.n
        sig = C.sign(d_sig, b"ecdlp.live|v1|mnt6-124|test")
        assert len(sig) == 64
        print(f"[PASS] runner/ecdlp.py 'mnt6-124' parameters & signing verified ({time.time() - t0:.2f}s)")

    if "mnt6-124" not in derive_q.CURVES:
        print("[SKIP] runner/derive_q.py does not yet include 'mnt6-124' (M4 pending)")
    else:
        qx, qy = derive_q.derive_q("mnt6-124", ARCHIVE_ROUND, ARCHIVE_SIG, check=True)
        C = ecdlp.Curve("mnt6-124")
        assert C.on_curve((qx, qy)) and C.mul(C.n, (qx, qy)) is None
        print(f"[PASS] runner/derive_q.py 'mnt6-124' RFC 9380 derivation verified ({time.time() - t0:.2f}s)")


def main():
    t_all = time.time()
    test_algebra_and_tower()
    test_c_abi_and_cpu_units()
    test_cuda_unit_and_parity()
    test_cli_serve_framing_and_table_e2e()
    test_runner_wiring()
    print(f"\nALL MNT6-124 TESTS PASSED in {time.time() - t_all:.2f}s")


if __name__ == "__main__":
    main()
