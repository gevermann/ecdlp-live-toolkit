#!/usr/bin/env python3
"""Clean-room MIT cyclic-correlation Gaussian-period DLP parameter verifier & planner
for BLS12-256 (ecdlp.live: p = 256b, r = 172b, k = 12, log2(p)/log2(r) = 1.4908 > 4/3).

Key SOTA finding:
  ecdlp.live lists BLS12-256 as "~2^85 ops" (G_1 rho), because G_T exTNFS on 3,070-bit GF(p^12)
  is heavier than G_1. However, r - 1 is remarkably smooth:
    r - 1 = 2^4 * 3^3 * 9001 * 208111 * 4937791 * 16913489 * 8220868982407^2
  which gives an exact L=1 cyclic-correlation subgroup order
    d = 221,988,125,131,963,224 = 2^3 * 3 * 9001 * 208111 * 4937791 = 2^57.623 (1.34 * r^(1/3))
  with primitive d-th root omega satisfying omega^(d/12) == p (mod r).

  Operation-count complexity drops from ~2^84.84 (G_1 GLV-6 rho, ex-walk overhead) to ~2^57.62
  (cyclic correlation), though a single 11x50b Hoeffding-bounded tile requires ~1.39 EB/prime
  (~15.26 EB/tile; 12x50b deterministic ~16.65 EB/tile), making it practically memory-bound
  absent a new memory-reduced variant.

Credits:
  - Hoeffding-bounded CRT prime relaxation, DP-free Freeze-and-Stream law (Thm. 4.2:
    T * d * S_disk = O~(r)), and write-once index sidecar (GR + index) credited to
    Juho Hanhimaki (MIT License):
      https://github.com/juho-hanhimaki/cyclic-correlation-gaussian-period-dlp
      https://github.com/juho-hanhimaki/bls12-184-campaign

Zero external dependencies (pure Python 3.9+ stdlib).
"""
import argparse
import math
import time

U = 0x77a11f9b687
P = 0xe37b46f4f7d348d1dd4c71fc5b0f54ed7e62ce5f08bf6aa9341bb2dbc44ee2d3
R = 0xc3527c06dcef95cfe3619d6fd4794b9933905316431
H = 0x12a2659915788374ef9a0c
GX = 0x64d3dc3ead5f79cc6e02e79c06fe658eb4b85e0c0f5c2f1f30fbd76d542e14ce
GY = 0x9fd73484e8bbd18651dd896f06524e38b2a47de4d204f59a6788592cc394eb0c

D = 221_988_125_131_963_224  # 2^3 * 3 * 9001 * 208111 * 4937791 = 2^57.623
D_FACTORS = [(2, 3), (3, 1), (9001, 1), (208111, 1), (4937791, 1)]
OMEGA = 0x1232aab755d440d103c062c50ede077c1ccf81e93a9


def _lcm(a, b):
    return (a // math.gcd(a, b)) * b


def _ec_add(P1, P2):
    if P1 is None:
        return P2
    if P2 is None:
        return P1
    x1, y1 = P1
    x2, y2 = P2
    if x1 == x2:
        if (y1 + y2) % P == 0:
            return None
        lam = (3 * x1 * x1) * pow(2 * y1, -1, P) % P
    else:
        lam = (y2 - y1) * pow(x2 - x1, -1, P) % P
    x3 = (lam * lam - x1 - x2) % P
    return (x3, (lam * (x1 - x3) - y1) % P)


def _ec_mul(k, Pt):
    acc = None
    b = Pt
    while k:
        if k & 1:
            acc = _ec_add(acc, b)
        b = _ec_add(b, b)
        k >>= 1
    return acc


def _is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def find_crt_primes(bits, count, step=1 << 24, required_div=1):
    """Find up to `count` distinct primes q < 2^bits with lcm(step, required_div) | (q - 1)."""
    eff_step = _lcm(step, required_div)
    limit = 1 << bits
    if eff_step <= 0 or eff_step >= limit:
        return []
    out = []
    k = (limit - 1) // eff_step
    while len(out) < count and k >= 1:
        q = k * eff_step + 1
        if q < limit and _is_prime(q):
            out.append(q)
        k -= 1
    return out


def enumerate_single_p_splits():
    """Enumerate all 3-level splits D = 12 * n1 * n2 and compute exact lcm(12*n1, P) for pow2 P."""
    m = D // 12  # 2 * 9001 * 208111 * 4937791
    divs = [1]
    for q, e in D_FACTORS:
        rem_e = e - 2 if q == 2 else (e - 1 if q == 3 else e)
        if rem_e <= 0:
            continue
        nxt = []
        for dv in divs:
            for j in range(rem_e + 1):
                nxt.append(dv * (q ** j))
        divs = nxt
    splits = []
    for n2 in sorted(divs):
        n1 = m // n2
        p_pow2 = 1
        need = max(1, 2 * n2 - 1)
        while p_pow2 < need:
            p_pow2 <<= 1
        req_lcm = _lcm(12 * n1, p_pow2)
        splits.append((req_lcm, n1, n2, p_pow2))
    splits.sort()
    return splits


def find_mixed_radix_crt_primes(bits, count, a=11, b=4, c=3, extra_odd=1):
    """Find primes q = k * (2^a * 3^b * 5^c * extra_odd) + 1 < 2^bits for Bluestein/mixed-radix NTT."""
    smooth = (1 << a) * (3 ** b) * (5 ** c) * extra_odd
    return find_crt_primes(bits, count, step=smooth), smooth


def centered_rms_bits():
    """Return log2(sqrt(d) * (p^2 - 1) / 12), the centered cyclic-correlation RMS bound."""
    return 0.5 * math.log2(D) + 2.0 * math.log2(P) - math.log2(12.0)


def hoeffding_crt_summary(primes):
    """Evaluate Hoeffding wrap-around margin (Q/2)/RMS for a CRT prime list."""
    log2_q = sum(math.log2(q) for q in primes)
    rms_bits = centered_rms_bits()
    sigma_bits = (log2_q - 1.0) - rms_bits
    sigma_ratio = 2.0 ** sigma_bits
    # Heuristic independent-centered-coordinate exponent & conservative per-orbit (/12) exponent:
    exp_indep = -0.5 * (sigma_ratio ** 2)
    exp_orbit = exp_indep / 12.0
    return {
        "count": len(primes),
        "log2_q": log2_q,
        "rms_bits": rms_bits,
        "sigma_bits": sigma_bits,
        "sigma_ratio": sigma_ratio,
        "exp_indep": exp_indep,
        "exp_orbit": exp_orbit,
    }


def freeze_and_stream_model(disk_tb_tiers=(120.0, 138.2, 1000.0, 1_000_000.0)):
    """DP-free Freeze-and-Stream law (Thm. 4.2, Hanhimaki): T * d * S_disk = O~(r).

    Also estimates GR + write-once 58-bit index sidecar tile footprint (zero replay on Scan):
      - hash_bits = 115 (birthday-safe over 2*R/D), delta-coded GR ~ (115 - log2(D) + 1.55) b/e
      - write-once index sidecar = ceil(log2(D)) = 58 b/e (never read during Scan!)
    """
    d_bits = math.log2(D)
    n_c = float(R - 1) / float(D)
    hash_bits = int(math.ceil(math.log2(2.0 * R / float(D))))
    gr_bpe = (hash_bits - d_bits + 1.44 + 0.11) / 8.0
    idx_bpe = math.ceil(d_bits) / 8.0
    tile_gr_eb = (float(D) * gr_bpe) / 1e18
    tile_idx_eb = (float(D) * idx_bpe) / 1e18
    tile_total_eb = tile_gr_eb + tile_idx_eb
    rows = []
    for s_tb in disk_tb_tiers:
        s_eb = s_tb / 1e6
        s_recs = (s_eb * 1e18) / (gr_bpe + idx_bpe)
        t_tiles = n_c / (float(D) * s_recs)
        rows.append({
            "disk_tb": s_tb,
            "s_recs_log2": math.log2(s_recs),
            "e_stream_tiles_log2": math.log2(max(1.0, t_tiles)),
            "work_elems_log2": math.log2(max(1.0, t_tiles * float(D))),
            "tile_gr_eb": tile_gr_eb,
            "tile_idx_eb": tile_idx_eb,
            "tile_total_eb": tile_total_eb,
            "fits_one_tile": s_eb >= 2.0 * tile_total_eb,
        })
    return rows


def dp_folded_cost_model(dp_bits_list=(0, 8, 12, 16, 20, 24), hash_bits=None, d_mult=1):
    """Compute DP-folded Zig-Zag storage, bandwidth, and compute trade-off for BLS12-256.

    `d_mult=1` uses D = 2^57.623 (12 primes, 16.65 EB/tile); `d_mult=18` uses the full
    18*D = 2^61.793 smooth divisor of R-1 (11 primes + tighter 5-smooth Bluestein factors,
    cutting DP=20 peak GCS 4.93x and combined ops 9.59x [4.24x from sqrt(18) * 2.26x from
    12p->11p + tighter Bluestein], while scaling per-tile working scratch 16.5x from
    16.65 EB -> 274.7 EB, i.e., 18x at 11 primes!). Note: as in the baseline model,
    fft_crt_factor omits the 9001-point Bluestein overhead (~2.05-2.13x).

    Note: hash_bits must cover the birthday collision bound log2(2*R/D_eff) (115b for D,
    111b for 18*D), NOT bn-128's 87b (which causes ~2^27 false positives at DP=20!).
    """
    d_eff = D * d_mult
    d_bits = math.log2(d_eff)
    if hash_bits is None:
        hash_bits = int(math.ceil(math.log2(2.0 * R / float(d_eff))))
    pairs_need_base = R / (float(d_eff) ** 3)
    # Per stored entry in GCS under DP rate theta = 2^-k:
    # remaining (hash_bits - k) bits over d_eff*theta entries => entropy (hash_bits - log2(d_eff) + 1.55) b/e.
    gcs_bits_per_stored = (hash_bits - d_bits) + 1.44 + 0.11
    # Tighter 5-smooth Bluestein factors: 432000/208111 (2.076x) and 9953280/4937791 (2.016x),
    # with 11 Hoeffding-bounded <2^50 primes (M = 2^13 * 3^5 * 5^3 = 248,832,000).
    if d_mult > 1:
        fft_crt_factor = 11.0 * (432000.0 / 208111.0) * (9953280.0 / 4937791.0) * d_bits
    else:
        fft_crt_factor = 12.0 * (460800.0 / 208111.0) * (20736000.0 / 4937791.0) * d_bits
    n_primes = 11.0 if d_mult > 1 else 12.0
    rows = []
    for k in dp_bits_list:
        theta = 2.0 ** (-k)
        stored_elems_per_tile = float(d_eff) * theta
        tile_raw_eb = (stored_elems_per_tile * n_primes * 6.25) / 1e18
        tile_gcs_bytes = stored_elems_per_tile * (gcs_bits_per_stored / 8.0)
        # Expected tiles E[M] under online Zig-Zag / Freeze-and-Stream with DP survival theta:
        # Need M*(M-1)/2 * theta >= pairs_need_base (approx M ~ sqrt(2 * pairs_need_base / theta)).
        e_tiles = max(2.0, math.sqrt(max(1.0, 2.0 * pairs_need_base / theta)))
        tile_elems_log2 = math.log2(e_tiles * float(d_eff))
        fft_ops_log2 = math.log2(e_tiles * float(d_eff) * fft_crt_factor)
        # Expected false positives among N = E[M] * d_eff * theta stored entries across (hash_bits - k) bits:
        n_stored = e_tiles * stored_elems_per_tile
        fp_exp = 0.5 * n_stored * (n_stored - 1.0) * (2.0 ** (-(hash_bits - k)))
        rows.append({
            "dp_bits": k,
            "hash_bits": hash_bits,
            "theta": theta,
            "tile_raw_tb": tile_raw_eb * 1e6,
            "tile_gcs_tb": tile_gcs_bytes / 1e12,
            "e_tiles": e_tiles,
            "elems_log2": tile_elems_log2,
            "ops_log2": fft_ops_log2,
            "fp_exp": fp_exp,
            "peak_gcs_tb": e_tiles * (tile_gcs_bytes / 1e12),
            "work_scratch_eb": (float(d_eff) * n_primes * 6.25) / 1e18,
        })
    return rows


def selftest():
    # 1. Exact BLS12 curve equations & subgroup order
    assert R == U**4 - U**2 + 1
    assert P == ((U - 1)**2 * R) // 3 + U
    assert H == ((U - 1)**2) // 3
    assert (GY * GY - (GX**3 + 4)) % P == 0
    assert _ec_mul(R, (GX, GY)) is None
    assert _ec_mul(1, (GX, GY)) is not None

    # 2. Exact cyclic-correlation subgroup & Frobenius eigenvalue
    assert D % 12 == 0 and (R - 1) % D == 0
    prod_d = 1
    for q, e in D_FACTORS:
        prod_d *= q**e
    assert prod_d == D
    assert pow(OMEGA, D, R) == 1
    for q, _e in D_FACTORS:
        assert pow(OMEGA, D // q, R) != 1, f"OMEGA not primitive mod q={q}"
    assert pow(OMEGA, D // 12, R) == P % R

    # 3. Verify v_2(D) = 3 => lcm(12*n1, P) >= D/4 ~ 2^55.623 obstruction for ALL single-P pow2 splits:
    #    - 0 primes < 2^50 exist for any split
    #    - at most 5 primes < 2^62 exist for any split (< 10 required to exceed det_bits = 569.28b!)
    splits = enumerate_single_p_splits()
    min_lcm, min_n1, min_n2, min_p = splits[0]
    assert min_lcm >= D // 4, f"Unexpectedly small lcm {min_lcm} < D/4"
    assert find_crt_primes(50, 1, step=min_lcm) == [], "Expected 0 single-P pow2 primes < 2^50"
    det_bits = math.log2(D) + 2.0 * math.log2(P - 1)
    max_p62_single = max(len(find_crt_primes(62, 10, step=s[0])) for s in splits)
    assert max_p62_single < 10, f"Expected < 10 single-P pow2 primes < 2^62, got {max_p62_single}"
    p62_best_single = find_crt_primes(62, 10, step=min_lcm)
    log62_single = sum(math.log2(q) for q in p62_best_single)
    assert log62_single < det_bits, "Single-P pow2 <2^62 primes insufficient for full CRT"

    # 4. Mixed-radix / Bluestein 5-smooth CRT prime finder breaks the 2^50 barrier!
    #    M = 2^11 * 3^4 * 5^3 = 20,736,000 satisfies 12|M, M >= 2*4937791-1, and 2^11*3^2*5^2 >= 2*208111-1.
    p50_mr, smooth_m = find_mixed_radix_crt_primes(50, 12, a=11, b=4, c=3, extra_odd=1)
    p62_mr, _ = find_mixed_radix_crt_primes(62, 10, a=11, b=4, c=3, extra_odd=1)
    p50_hyb, hyb_step = find_mixed_radix_crt_primes(50, 12, a=11, b=4, c=3, extra_odd=9001)
    assert len(p50_mr) == 12 and all(q < (1 << 50) and (q - 1) % smooth_m == 0 for q in p50_mr)
    assert len(p62_mr) == 10 and all(q < (1 << 62) and (q - 1) % smooth_m == 0 for q in p62_mr)
    assert len(p50_hyb) == 12 and all(q < (1 << 50) and (q - 1) % hyb_step == 0 for q in p50_hyb)
    log50_mr = sum(math.log2(q) for q in p50_mr)
    log62_mr = sum(math.log2(q) for q in p62_mr)
    assert log50_mr > det_bits + 2.0
    assert log62_mr > det_bits + 2.0

    # 4b. Hoeffding-bounded CRT relaxation (Hanhimaki): drops 1 full prime on BOTH CPU (11x50b) and GPU (9x62b)!
    #     Las Vegas g^a == z verification prevents any false positive; wrap-around can only cause a false negative.
    hf_cpu = hoeffding_crt_summary(p50_mr[:11])
    hf_gpu = hoeffding_crt_summary(p62_mr[:9])
    assert hf_cpu["count"] == 11 and hf_cpu["sigma_ratio"] > 4000.0, f"CPU Hoeffding margin low: {hf_cpu}"
    assert hf_gpu["count"] == 9 and hf_gpu["sigma_ratio"] > 1_000_000.0, f"GPU Hoeffding margin low: {hf_gpu}"
    fs_rows = freeze_and_stream_model()
    assert len(fs_rows) == 4 and fs_rows[0]["tile_total_eb"] > 1.0 and not fs_rows[0]["fits_one_tile"]

    # 5. DP-folded storage/bandwidth cost model sanity (birthday-safe hash_bits >= 115)
    dp_rows = dp_folded_cost_model()
    assert dp_rows[0]["hash_bits"] >= 115
    assert dp_rows[0]["tile_gcs_tb"] > 1e5
    dp20 = [r for r in dp_rows if r["dp_bits"] == 20][0]
    assert dp20["fp_exp"] < 1.0, f"Too many FPs at DP20: {dp20['fp_exp']}"
    assert 1.0 < dp20["tile_gcs_tb"] < 2.0  # ~1.56 TB/tile @ GCS-115b (decimal TB)
    assert dp20["elems_log2"] < 70.0
    assert dp20["ops_log2"] < 84.84
    # Regression guard: bn-128's hash_bits=87 yields >1e8 false positives on BLS12-256 DP20
    dp20_87 = [r for r in dp_folded_cost_model(hash_bits=87) if r["dp_bits"] == 20][0]
    assert dp20_87["fp_exp"] > 1e8

    # 5b. Full 18*D = 2^61.793 smooth divisor + tighter 5-smooth Bluestein factors (M = 2^13 * 3^5 * 5^3).
    #     Caveat: 18*D reduces DP20 peak GCS 4.93x & combined ops 9.59x, while scaling per-tile scratch 16.5x (18x at 11p)!
    d18 = 18 * D
    assert d18 % 12 == 0 and (R - 1) % d18 == 0
    assert pow(P, (R - 1) // (d18 // 12), R) == 1
    p50_18, m18 = find_mixed_radix_crt_primes(50, 12, a=13, b=5, c=3, extra_odd=1)
    assert len(p50_18) == 12 and m18 == 248_832_000
    rms18_bits = 0.5 * math.log2(d18) + 2.0 * math.log2(P) - math.log2(12.0)
    sigma11_18 = 2.0 ** ((sum(math.log2(q) for q in p50_18[:11]) - 1.0) - rms18_bits)
    assert sigma11_18 > 1000.0, f"18*D 11-prime Hoeffding margin low: {sigma11_18}"
    dp18_20 = [r for r in dp_folded_cost_model(d_mult=18) if r["dp_bits"] == 20][0]
    dp18_24 = [r for r in dp_folded_cost_model(d_mult=18) if r["dp_bits"] == 24][0]
    assert dp18_20["peak_gcs_tb"] < 300.0 and dp18_20["ops_log2"] < 77.0 and dp18_20["fp_exp"] < 1.0
    assert dp18_24["peak_gcs_tb"] < 75.0 and dp18_24["fp_exp"] < 1.0

    # 6. Also verify GLV-6 parameters for G_1 fallback
    beta = pow(2, (P - 1) // 3, P)
    g = 3
    while beta == 1:
        beta = pow(g, (P - 1) // 3, P)
        g += 1
    lam = (U**2 - 1) % R
    assert (beta * beta + beta + 1) % P == 0
    assert (lam * lam + lam + 1) % R == 0
    # Verify phi(x, y) = (beta*x, y) matches lam*G or lam^2*G
    G = (GX, GY)
    phiG = ((beta * GX) % P, GY)
    assert phiG == _ec_mul(lam, G) or phiG == _ec_mul((lam * lam) % R, G)

    print(
        f"[PASS] bls12_256_cc_plan selftest: d=2^{math.log2(D):.3f} ({D / (R**(1/3)):.2f}x r^(1/3)), "
        f"omega^(d/12)==p mod r, det<{det_bits:.2f}b, "
        f"single-P pow2 min_lcm=2^{math.log2(min_lcm):.2f} (0 primes<2^50; max {max_p62_single}/10 primes<2^62={log62_single:.2f}b < det), "
        f"Bluestein 5-smooth 12x50b={log50_mr:.2f}b / 10x62b={log62_mr:.2f}b, "
        f"Hoeffding 11x50b={hf_cpu['log2_q']:.2f}b ({hf_cpu['sigma_ratio']:.0f}s) / 9x62b={hf_gpu['log2_q']:.2f}b ({hf_gpu['sigma_ratio']:.0f}s), "
        f"DP20 GCS-{dp20['hash_bits']}b tile={dp20['tile_gcs_tb']:.2f}TB (E[FP]={dp20['fp_exp']:.2f}) "
        f"@ 2^{dp20['elems_log2']:.2f} tile-elems (2^{dp20['ops_log2']:.2f} FFT/CRT ops), "
        f"18*D=2^{math.log2(d18):.3f} (11x50b {sigma11_18:.0f}s, DP20 peak={dp18_20['peak_gcs_tb']:.1f}TB @ 2^{dp18_20['ops_log2']:.2f} ops, "
        f"DP24 peak={dp18_24['peak_gcs_tb']:.1f}TB, scratch={dp18_20['work_scratch_eb']:.1f}EB/tile), G1 GLV-6 verified!"
    )


def print_plan():
    det_bits = math.log2(D) + 2.0 * math.log2(P - 1)
    splits = enumerate_single_p_splits()
    min_lcm, min_n1, min_n2, min_p = splits[0]
    p62_single = find_crt_primes(62, 10, step=min_lcm)

    t0 = time.perf_counter()
    p50_mr, smooth_m = find_mixed_radix_crt_primes(50, 12, a=11, b=4, c=3, extra_odd=1)
    p62_mr, _ = find_mixed_radix_crt_primes(62, 10, a=11, b=4, c=3, extra_odd=1)
    p50_hyb, hyb_step = find_mixed_radix_crt_primes(50, 12, a=11, b=4, c=3, extra_odd=9001)
    dt_search = time.perf_counter() - t0
    hf_cpu = hoeffding_crt_summary(p50_mr[:11])
    hf_gpu = hoeffding_crt_summary(p62_mr[:9])

    tile_1p_eb = (D * 6.25) / 1e18
    tile_12p_eb = tile_1p_eb * 12
    tile_11p_eb = tile_1p_eb * 11
    print("=== BLS12-256 SOTA Analysis & Mixed-Radix/DP-Folded Prototype ===")
    print(f"  p = {P.bit_length()}b, r = {R.bit_length()}b, log2(p)/log2(r) = {math.log2(P)/math.log2(R):.4f} (> 4/3: L=1 CC regime)")
    print(f"  d = {D:,} (2^{math.log2(D):.3f}, {D / (R**(1/3)):.2f}x r^(1/3))")
    print(f"  omega = {hex(OMEGA)}  (omega^(d/12) == p mod r)")
    print(f"  det bound: d*(p-1)^2 < 2^{det_bits:.2f} | centered RMS sigma = 2^{hf_cpu['rms_bits']:.2f}")
    print(f"  Single-P pow2 obstruction (v_2(D)=3): min lcm(12*n1, P) = {min_lcm:,} (2^{math.log2(min_lcm):.2f} >= D/4)")
    print(f"    => 0 primes < 2^50 AND only {len(p62_single)} primes < 2^62 (prod 2^{sum(math.log2(q) for q in p62_single):.2f} < {det_bits:.2f}b)!")
    print(f"  Mixed-radix/Bluestein CRT (5-smooth M={smooth_m:,}=2^11*3^4*5^3, found in {dt_search*1e3:.2f}ms):")
    print(f"    CPU IFMA52 (det 12p):  12 x <2^50b (prod 2^{sum(math.log2(q) for q in p50_mr):.2f}), 4q < 2^52")
    print(f"    CPU IFMA52 (HF  11p):  11 x <2^50b (prod 2^{hf_cpu['log2_q']:.2f}, (Q/2)/sigma = 2^{hf_cpu['sigma_bits']:.2f} = {hf_cpu['sigma_ratio']:.0f}x)")
    print(f"    CPU IFMA52 (9001*M):   12 x <2^50b (step=2^{math.log2(hyb_step):.2f}, prod 2^{sum(math.log2(q) for q in p50_hyb):.2f})")
    print(f"    GPU REG    (det 10p):  10 x <2^62b (prod 2^{sum(math.log2(q) for q in p62_mr):.2f})")
    print(f"    GPU REG    (HF   9p):   9 x <2^62b (prod 2^{hf_gpu['log2_q']:.2f}, (Q/2)/sigma = 2^{hf_gpu['sigma_bits']:.2f} = {hf_gpu['sigma_ratio']:.0f}x)")
    print(f"  Unfiltered tile = {tile_12p_eb:.2f} EB (12p det) / {tile_11p_eb:.2f} EB (11p HF) ({tile_1p_eb:.2f} EB/prime)")
    print(f"  (Credits: Hoeffding CRT & Freeze-and-Stream law by Juho Hanhimaki, MIT License.)")
    print(f"  G_1 GLV-6 rho: ~sqrt(pi*r/12) = 2^{0.5 * math.log2(math.pi * R / 12):.2f} EC ops (constant RAM)")
    dp_rows = dp_folded_cost_model()
    hbits = dp_rows[0]["hash_bits"]
    print(f"  DP-Folded Storage vs Compute Trade-Off (birthday-safe GCS-{hbits}b, decimal TB):")
    print(f"    DP k | Rate theta | GCS-{hbits}b / tile |   E[M] | Peak GCS-{hbits}b | Tile Elems | FFT/CRT Ops vs G1 rho | E[FP]")
    rho_bits = 0.5 * math.log2(math.pi * R / 12)
    for row in dp_rows:
        print(
            f"    {row['dp_bits']:4d} |   2^-{row['dp_bits']:<2d}    | {row['tile_gcs_tb']:12.3f} TB | "
            f"{row['e_tiles']:6.1f} | {row['peak_gcs_tb']:10.3f} TB | 2^{row['elems_log2']:5.2f}    | "
            f"2^{row['ops_log2']:5.2f} ({row['ops_log2'] - rho_bits:+.2f}b)        | {row['fp_exp']:.2f}"
        )
    dp18_rows = dp_folded_cost_model(dp_bits_list=(20, 24), d_mult=18)
    print(
        f"  18*D = 2^{math.log2(18 * D):.3f} Tighter 5-Smooth (M=2^13*3^5*5^3, 11x<2^50 HF, "
        f"scratch={dp18_rows[0]['work_scratch_eb']:.1f} EB/tile [18x!]):"
    )
    for row in dp18_rows:
        print(
            f"    DP={row['dp_bits']:2d} | GCS-{row['hash_bits']}b tile={row['tile_gcs_tb']:6.2f} TB | "
            f"E[M]={row['e_tiles']:5.2f} | Peak={row['peak_gcs_tb']:6.2f} TB | "
            f"2^{row['ops_log2']:5.2f} ({row['ops_log2'] - rho_bits:+.2f}b) | E[FP]={row['fp_exp']:.2f}"
        )


def print_mem_sweep():
    """Compare DP=16..26 GCS tile footprint & bandwidth against real memory/storage tiers."""
    rows = dp_folded_cost_model(dp_bits_list=(16, 18, 20, 22, 24, 26))
    hbits = rows[0]["hash_bits"]
    rho_bits = 0.5 * math.log2(math.pi * R / 12)
    # Tier capacities (decimal TB) and sustained read/write bandwidths (decimal GB/s)
    tiers = [
        ("HBM3e (8x B200)", 1.5, 64_000.0),
        ("NVMe RAID (1x node)", 30.0, 100.0),
        ("400GbE cluster (1-link)", 2_000.0, 50.0),
    ]
    print(f"=== BLS12-256 DP-Folded Memory-Tier & Bandwidth Sweep (GCS-{hbits}b) ===")
    print(f"  G_1 GLV-6 rho baseline: 2^{rho_bits:.2f} EC ops (constant RAM)")
    print("  DP |  Tile GCS | Peak GCS | FFT/CRT vs G1 |  E[FP] | Best fitting tier (tile scan time)")
    for row in rows:
        t_gb = row["tile_gcs_tb"] * 1000.0
        p_tb = row["peak_gcs_tb"]
        tier_desc = "exceeds 2 PB cluster"
        for name, cap_tb, bw_gbs in tiers:
            if p_tb <= cap_tb:
                scan_s = t_gb / bw_gbs
                tier_desc = f"{name} ({scan_s:.1f}s/tile)"
                break
        tile_str = f"{t_gb:6.1f} GB" if row["tile_gcs_tb"] < 0.1 else f"{row['tile_gcs_tb']:6.2f} TB"
        print(
            f"  {row['dp_bits']:2d} | {tile_str} | {p_tb:6.1f}TB | "
            f"2^{row['ops_log2']:5.2f} ({row['ops_log2']-rho_bits:+.2f}b) | {row['fp_exp']:6.2f} | {tier_desc}"
        )


def print_freeze_stream():
    """Print DP-free Freeze-and-Stream (Thm. 4.2) storage-wall comparison for BLS12-256."""
    rows = freeze_and_stream_model()
    print("=== BLS12-256 DP-Free Freeze-and-Stream Law (T * d * S_disk = O~(r), Hanhimaki Thm. 4.2) ===")
    print(f"  1 tile (GR-115b): {rows[0]['tile_gr_eb']:.2f} EB | write-once 58b index sidecar: {rows[0]['tile_idx_eb']:.2f} EB | total: {rows[0]['tile_total_eb']:.2f} EB")
    print("  Note: index sidecar is write-once (never read during Scan, zero replay of non-colliding records).")
    print("  Disk S_disk | log2(S_recs) | log2(E[M_stream]) | log2(Work elems) | Fits 2 tiles?")
    for row in rows:
        label = f"{row['disk_tb']:9.1f} TB" if row["disk_tb"] < 1e5 else f"{row['disk_tb']/1e6:8.1f} EB"
        print(
            f"  {label} | {row['s_recs_log2']:12.2f} | {row['e_stream_tiles_log2']:17.2f} | "
            f"{row['work_elems_log2']:16.2f} | {'YES' if row['fits_one_tile'] else 'NO (needs DP/mem-cut)'}"
        )


def main():
    ap = argparse.ArgumentParser(description="BLS12-256 cyclic-correlation & GLV-6 parameter verifier/planner")
    ap.add_argument("cmd", nargs="?", default="selftest", choices=("selftest", "plan", "mem-sweep", "freeze-stream"))
    args = ap.parse_args()
    if args.cmd == "plan":
        print_plan()
    elif args.cmd == "mem-sweep":
        print_mem_sweep()
    elif args.cmd == "freeze-stream":
        print_freeze_stream()
    else:
        selftest()


if __name__ == "__main__":
    main()
