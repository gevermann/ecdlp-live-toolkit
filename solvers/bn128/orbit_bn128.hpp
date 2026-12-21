// Clean-room MIT end-to-end bn-128 G_T Orbit-Batch Solver (host reference +
// pluggable polynomial multiply hook so GPU 5-prime CRT-NTT plugs in directly!).
//
// Pipeline:
//   1. Build Frobenius-orbit tree (torus12_orbit_leaf -> binary subproduct tree)
//      yielding N(X) (deg < D) and D_tilde(X) where D(X) = 1 + X * D_tilde(X).
//   2. Compute I(X) = D(X)^{-1} mod X^D via Newton doubling.
//   3. Stream A_i = T(x + alpha + i*beta) and B_j = T(gamma + j*delta) via
//      rational power series expansion (two-sided palindromic optional; clean
//      direct block streaming for clarity).
//   4. Pass 1 -> StreamingGcsDupSet (Golomb-Rice shard compression + k-way merge
//      into CompactDupSet, zero raw scratch files!).
//   5. Pass 2 -> Re-stream, filter against CompactDupSet, check exact F_p match,
//      recover h in H via FrobBSGSTable, return verified x with g^x == z!
#pragma once

#include "bn128_field.hpp"
#include "frob_bsgs128.hpp"
#include "gcs_external.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace bn128 {

using Poly = std::vector<Fp>; // canonical [0, p) F_p coefficients

// Pluggable polynomial multiply (defaults to host schoolbook/Karatsuba; GPU plugs in 5-prime CRT-NTT!).
using PolyMulFn = std::function<Poly(const Curve128&, const Poly&, const Poly&)>;

inline Poly poly_mul_schoolbook(const Curve128& c, const Poly& a, const Poly& b) {
    if (a.empty() || b.empty()) return {};
    Poly out(a.size() + b.size() - 1, fp_zero());
    for (size_t i = 0; i < a.size(); ++i) {
        Fp am = fp_to_mont(c, a[i]);
        if (fp_is_zero(am)) continue;
        for (size_t j = 0; j < b.size(); ++j) {
            if (fp_is_zero(b[j])) continue;
            Fp prod = fp_from_mont(c, fp_mul(c, am, fp_to_mont(c, b[j])));
            out[i + j] = fp_add(c, out[i + j], prod);
        }
    }
    return out;
}

inline Poly poly_add_canon(const Curve128& c, const Poly& a, const Poly& b) {
    const size_t n = std::max(a.size(), b.size());
    Poly out(n, fp_zero());
    for (size_t i = 0; i < n; ++i) {
        Fp x = (i < a.size()) ? a[i] : fp_zero();
        Fp y = (i < b.size()) ? b[i] : fp_zero();
        out[i] = fp_add(c, x, y);
    }
    return out;
}

// Compute D(X) = 1 + X * D_tilde(X) from D_tilde.
inline Poly poly_full_denom(const Poly& d_tilde) {
    Poly D(d_tilde.size() + 1, fp_zero());
    D[0] = fp_one_canon();
    for (size_t i = 0; i < d_tilde.size(); ++i) D[i + 1] = d_tilde[i];
    return D;
}

// Multiply D_a = 1 + X*Ta and D_b = 1 + X*Tb => T_out = Ta + Tb + X*Ta*Tb.
inline Poly poly_mul_denom(const Curve128& c, const Poly& ta, const Poly& tb, const PolyMulFn& pmul) {
    Poly prod = pmul(c, ta, tb);
    const size_t sz = std::max({ta.size(), tb.size(), prod.size() + 1});
    Poly out(sz, fp_zero());
    for (size_t i = 0; i < ta.size(); ++i) out[i] = fp_add(c, out[i], ta[i]);
    for (size_t i = 0; i < tb.size(); ++i) out[i] = fp_add(c, out[i], tb[i]);
    for (size_t i = 0; i < prod.size(); ++i) out[i + 1] = fp_add(c, out[i + 1], prod[i]);
    return out;
}

struct OrbitNode {
    Poly N;
    Poly D_tilde;
};

template <typename LeafGenFn>
inline OrbitNode build_orbit_tree(const Curve128& c, size_t lo, size_t hi,
                                  const LeafGenFn& leaf_gen, const PolyMulFn& pmul) {
    if (hi <= lo) throw std::invalid_argument("build_orbit_tree: empty leaf range");
    if (hi - lo == 1) {
        Fp n_leaf[12], dt_leaf[12];
        leaf_gen(lo, n_leaf, dt_leaf);
        return OrbitNode{Poly(n_leaf, n_leaf + 12), Poly(dt_leaf, dt_leaf + 12)};
    }
    const size_t mid = lo + (hi - lo) / 2;
    OrbitNode L = build_orbit_tree(c, lo, mid, leaf_gen, pmul);
    OrbitNode R = build_orbit_tree(c, mid, hi, leaf_gen, pmul);
    Poly Nl_Dr = pmul(c, L.N, poly_full_denom(R.D_tilde));
    Poly Nr_Dl = pmul(c, R.N, poly_full_denom(L.D_tilde));
    Poly N = poly_add_canon(c, Nl_Dr, Nr_Dl);
    Poly Dt = poly_mul_denom(c, L.D_tilde, R.D_tilde, pmul);
    return OrbitNode{std::move(N), std::move(Dt)};
}

// Compute D(X)^{-1} mod X^k where D(0) == 1 via Newton doubling: I' = I * (2 - D * I) mod X^{2m}.
inline Poly poly_inv_mod_xk(const Curve128& c, const Poly& D, size_t k, const PolyMulFn& pmul) {
    if (k == 0) return {};
    Poly I = {fp_one_canon()};
    const Fp two = fp_add(c, fp_one_canon(), fp_one_canon());
    size_t m = 1;
    while (m < k) {
        size_t m2 = std::min(2 * m, k);
        Poly D_trunc(D.begin(), D.begin() + static_cast<std::ptrdiff_t>(std::min(D.size(), m2)));
        Poly DI = pmul(c, D_trunc, I);
        if (DI.size() > m2) DI.resize(m2);
        Poly rhs(m2, fp_zero());
        for (size_t i = 0; i < DI.size(); ++i) rhs[i] = fp_neg(c, DI[i]);
        rhs[0] = fp_add(c, two, rhs[0]);
        I = pmul(c, I, rhs);
        if (I.size() > m2) I.resize(m2);
        m = m2;
    }
    return I;
}

// Expand exact rational series N(X) / D(X) for M terms (0..M-1) via power-series inverse.
inline Poly expand_rational_series(const Curve128& c, const OrbitNode& tree, size_t M, const PolyMulFn& pmul) {
    if (M == 0) return {};
    Poly D = poly_full_denom(tree.D_tilde);
    Poly I = poly_inv_mod_xk(c, D, M, pmul);
    Poly N_trunc(tree.N.begin(), tree.N.begin() + static_cast<std::ptrdiff_t>(std::min(tree.N.size(), M)));
    Poly series = pmul(c, N_trunc, I);
    series.resize(M, fp_zero());
    return series;
}

// Evaluate T(a + i*beta) = sum_{h in H} g^{(a + i*beta)*h} for i = 0..M-1 using torus12 leaves + CRT/NTT.
inline Poly eval_orbit_progression(const Curve128& c, const Fp12& g, uint64_t d, const Fr& omega_H,
                                   const Fr& a_start, const Fr& beta, size_t M,
                                   const PolyMulFn& pmul) {
    if (d < 12ULL || (d % 12ULL) != 0ULL) throw std::invalid_argument("eval_orbit_progression: 12 | d");
    const size_t n_leaves = static_cast<size_t>(d / 12ULL);
    Fp12 g_beta = fp12_pow_fr(c, g, beta);
    Fp12 g_a = fp12_pow_fr(c, g, a_start);
    auto leaf_gen = [&](size_t idx, Fp n_out[12], Fp dt_out[12]) {
        Fr h = fr_pow_u64_canon(c, omega_H, static_cast<uint64_t>(idx));
        Fp12 omega = fp12_pow_fr(c, g_beta, h);
        Fp12 nu = fp12_pow_fr(c, g_a, h);
        torus12_orbit_leaf(c, omega, nu, n_out, dt_out);
    };
    OrbitNode tree = build_orbit_tree(c, 0, n_leaves, leaf_gen, pmul);
    return expand_rational_series(c, tree, M, pmul);
}

struct OrbitSolveConfig128 {
    uint64_t d = 12;
    Fr omega_H{};
    size_t M_A = 64;
    size_t M_B = 64;
    Fr alpha{};
    Fr beta{};
    Fr gamma{};
    Fr delta{};
    uint32_t dp_bits = 0;
    std::filesystem::path work_dir = "/tmp/bn128_gcs_test";
    PolyMulFn pmul = poly_mul_schoolbook;
};

struct OrbitSolveResult128 {
    bool found = false;
    Fr x{};
    uint64_t candidates_checked = 0;
    uint64_t false_positives = 0;
    StreamingGcsStats gcs_stats{};
};

// Full 2-pass GCS-DupSet orbit-batch G_T DLP solver for bn-128.
// Recovers x in [0, r) such that z == g^x.
inline OrbitSolveResult128 solve_gt_dlp_bn128(const Curve128& c, const Fp12& g, const Fp12& z,
                                              const OrbitSolveConfig128& cfg) {
    OrbitSolveResult128 res{};
    if (cfg.d < 12ULL || (cfg.d % 12ULL) != 0ULL) {
        throw std::invalid_argument("solve_gt_dlp_bn128: requires 12 | d and d >= 12");
    }
    if (fp12_is_one(c, z)) {
        res.found = true;
        res.x = fr_zero();
        return res;
    }

    // Build A_i = T(x + alpha + i*beta) via base = z * g^alpha, and B_j = T(gamma + j*delta).
    auto eval_list_a = [&]() -> Poly {
        const size_t n_leaves = static_cast<size_t>(cfg.d / 12ULL);
        Fp12 g_beta = fp12_pow_fr(c, g, cfg.beta);
        Fp12 g_xa = fp12_mul(c, z, fp12_pow_fr(c, g, cfg.alpha));
        auto leaf_gen = [&](size_t idx, Fp n_out[12], Fp dt_out[12]) {
            Fr h = fr_pow_u64_canon(c, cfg.omega_H, static_cast<uint64_t>(idx));
            torus12_orbit_leaf(c, fp12_pow_fr(c, g_beta, h), fp12_pow_fr(c, g_xa, h), n_out, dt_out);
        };
        OrbitNode tree = build_orbit_tree(c, 0, n_leaves, leaf_gen, cfg.pmul);
        return expand_rational_series(c, tree, cfg.M_A, cfg.pmul);
    };
    auto eval_list_b = [&]() -> Poly {
        return eval_orbit_progression(c, g, cfg.d, cfg.omega_H, cfg.gamma, cfg.delta, cfg.M_B, cfg.pmul);
    };

    // Pass 1: stream A and B through StreamingGcsDupSet (compressing straight to disk shards!)
    const uint64_t total_M = static_cast<uint64_t>(cfg.M_A + cfg.M_B);
    const uint64_t est_kept = std::max<uint64_t>(2ULL, total_M >> std::min<uint32_t>(cfg.dp_bits, 32u));
    const uint32_t eff_bits = choose_eff_bits(est_kept, std::max<uint64_t>(16ULL, est_kept / 4ULL));
    StreamingGcsDupSet gcs(cfg.work_dir, eff_bits, cfg.dp_bits, /*shard_limit=*/std::max<size_t>(64, cfg.M_A / 2));

    {
        Poly A = eval_list_a();
        for (const Fp& v : A) gcs.pass1_insert(StreamingGcsDupSet::hash_pair(v.v[0], v.v[1]));
    }
    {
        Poly B = eval_list_b();
        for (const Fp& v : B) gcs.pass1_insert(StreamingGcsDupSet::hash_pair(v.v[0], v.v[1]));
    }
    res.gcs_stats = gcs.finalize_pass1();

    // Pass 2: re-stream A and B, collect only DupSet hits, verify exact F_p equality, run FrobBSGS!
    struct Entry { Fp val; size_t idx; };
    std::unordered_map<uint64_t, std::vector<Entry>> hits_a;
    {
        Poly A = eval_list_a();
        for (size_t i = 0; i < A.size(); ++i) {
            uint64_t hh = StreamingGcsDupSet::hash_pair(A[i].v[0], A[i].v[1]);
            if (gcs.is_candidate(hh)) hits_a[hh].push_back(Entry{A[i], i});
        }
    }

    FrobBSGSTable bsgs;
    bsgs.build(c, g, cfg.d, cfg.omega_H);

    Poly B = eval_list_b();
    for (size_t j = 0; j < B.size(); ++j) {
        uint64_t hh = StreamingGcsDupSet::hash_pair(B[j].v[0], B[j].v[1]);
        if (!gcs.is_candidate(hh)) continue;
        auto it = hits_a.find(hh);
        if (it == hits_a.end()) continue;
        for (const Entry& ea : it->second) {
            if (!fp_eq(ea.val, B[j])) continue;
            ++res.candidates_checked;
            // Solve: x + alpha + i*beta == h * (gamma + j*delta) (mod r)
            Fr lhs_shift = fr_add_canon(c, cfg.alpha,
                fr_mul_canon(c, Fr{{static_cast<uint64_t>(ea.idx), 0ULL}}, cfg.beta));
            Fr rhs_arg = fr_add_canon(c, cfg.gamma,
                fr_mul_canon(c, Fr{{static_cast<uint64_t>(j), 0ULL}}, cfg.delta));
            if (fr_is_zero(rhs_arg)) continue;
            // Y = (z * g^{lhs_shift})^{(rhs_arg)^{-1}}  => if match, Y == g^h!
            Fp12 base_lhs = fp12_mul(c, z, fp12_pow_fr(c, g, lhs_shift));
            Fp12 Y = fp12_pow_fr(c, base_lhs, fr_inv_canon(c, rhs_arg));
            std::optional<Fr> h = bsgs.recover_h(Y);
            if (!h.has_value()) {
                ++res.false_positives;
                continue;
            }
            Fr x_cand = fr_sub_canon(c, fr_mul_canon(c, *h, rhs_arg), lhs_shift);
            if (fp12_eq(fp12_pow_fr(c, g, x_cand), z)) {
                res.found = true;
                res.x = x_cand;
                return res;
            }
            ++res.false_positives;
        }
    }
    return res;
}

} // namespace bn128
