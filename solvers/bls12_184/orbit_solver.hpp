#pragma once

#include "fp184.hpp"
#include "pairing184.hpp"
#include "ntt62.hpp"
#include "poly_crt.hpp"
#include "frob_bsgs.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bls12_184 {

// -----------------------------------------------------------------------------
// Configuration & Result Types
// -----------------------------------------------------------------------------

struct OrbitSolverConfig {
    uint64_t d = 0;
    Fr omega_H{};
    size_t M_A = 0;
    size_t M_B = 0;  // 0 => defaults to M_A
    size_t L = 1;    // Default L = 1 (log p / log r > 4/3 regime)
    uint64_t C_lim = 1000;
    unsigned threads = 0;
    uint64_t seed = 0x517cc1b727220a95ULL;
    bool verbose = false;

    // Optional deterministic/planted progression overrides (for testing)
    bool has_fixed_params = false;
    Fr fixed_alpha{};
    Fr fixed_beta{};
    Fr fixed_gamma{};
    Fr fixed_delta{};
    std::vector<Fr> fixed_u;
    std::vector<Fp> fixed_w_mont;
};

struct OrbitSolverStats {
    double tree_a_sec = 0.0;
    double inv_a_sec = 0.0;
    double stream_a_sec = 0.0;
    double tree_b_sec = 0.0;
    double inv_b_sec = 0.0;
    double stream_b_sec = 0.0;
    double match_sec = 0.0;
    double bsgs_sec = 0.0;
    double total_sec = 0.0;
    uint64_t collisions_found = 0;
    uint64_t candidates_checked = 0;
    uint64_t false_positives = 0;
    size_t list_a_len = 0;
    size_t list_b_len = 0;
};

struct OrbitSolveResult {
    bool found = false;
    Fr x{};  // Canonical [0, r)
    OrbitSolverStats stats{};
    std::string failure_reason{};
};

// -----------------------------------------------------------------------------
// Internal Helpers: PRNG, Fixed-Base Fp12 Exponentiation, & Leaf Generation
// -----------------------------------------------------------------------------

namespace detail {

struct OrbitRng {
    uint64_t state;
    explicit OrbitRng(uint64_t seed)
        : state(seed != 0ULL ? seed : 0x9e3779b97f4a7c15ULL) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    Fp next_fp_canon(const Fp& p) {
        while (true) {
            Fp x{{next_u64(), next_u64(), next_u64()}};
            // Mask top limb slightly above p to reduce rejections while staying uniform
            uint64_t top = p.v[2];
            if (top == 0ULL) {
                x.v[2] = 0ULL;
                if (p.v[1] == 0ULL) {
                    x.v[1] = 0ULL;
                } else {
                    int b = 63 - __builtin_clzll(p.v[1]);
                    uint64_t mask = (b == 63) ? ~0ULL : ((1ULL << (b + 1)) - 1ULL);
                    x.v[1] &= mask;
                }
            } else {
                int b = 63 - __builtin_clzll(top);
                uint64_t mask = (b == 63) ? ~0ULL : ((1ULL << (b + 1)) - 1ULL);
                x.v[2] &= mask;
            }
            if (fp_lt(x, p)) return x;
        }
    }

    Fp next_fp_nonzero_canon(const Fp& p) {
        while (true) {
            Fp x = next_fp_canon(p);
            if (!fp_is_zero(x)) return x;
        }
    }

    Fr next_fr_canon(const Fr& r) {
        while (true) {
            Fr x{{next_u64(), next_u64()}};
            if (r.v[1] == 0ULL) {
                x.v[1] = 0ULL;
                int b = 63 - __builtin_clzll(r.v[0]);
                uint64_t mask = (b == 63) ? ~0ULL : ((1ULL << (b + 1)) - 1ULL);
                x.v[0] &= mask;
            } else {
                int b = 63 - __builtin_clzll(r.v[1]);
                uint64_t mask = (b == 63) ? ~0ULL : ((1ULL << (b + 1)) - 1ULL);
                x.v[1] &= mask;
            }
            if (fr_lt(x, r)) return x;
        }
    }

    Fr next_fr_nonzero(const Fr& r) {
        while (true) {
            Fr x = next_fr_canon(r);
            if (!fr_is_zero(x)) return x;
        }
    }
};

inline size_t fr_bit_length(const Fr& r) {
    if (r.v[1] != 0ULL) {
        return 128u - static_cast<size_t>(__builtin_clzll(r.v[1]));
    }
    if (r.v[0] != 0ULL) {
        return 64u - static_cast<size_t>(__builtin_clzll(r.v[0]));
    }
    return 0;
}

// Fixed-base windowed Fp12 exponentiation table for X^e (e in canonical [0, r)).
// Eliminates all squarings during leaf generation with zero extra squarings at setup:
// table[win * (radix - 1) + (digit - 1)] = X^{digit * 2^{w * win}}.
struct FixedBaseFp12 {
    size_t win_bits = 0;
    size_t num_win = 0;
    size_t radix_m1 = 0;  // (1 << win_bits) - 1
    Fp12 base_fallback{};
    std::vector<Fp12> table;

    void init(const CurveParams& ctx, const Fp12& base, size_t w_bits) {
        win_bits = w_bits;
        base_fallback = base;
        if (win_bits == 0) {
            num_win = 0;
            radix_m1 = 0;
            table.clear();
            return;
        }
        const size_t bits = std::max<size_t>(1, fr_bit_length(ctx.r));
        num_win = (bits + win_bits - 1) / win_bits;
        const size_t radix = size_t(1) << win_bits;
        radix_m1 = radix - 1;
        table.resize(num_win * radix_m1);

        Fp12 cur_pow = base;
        for (size_t w = 0; w < num_win; ++w) {
            Fp12* row = table.data() + w * radix_m1;
            row[0] = cur_pow;
            for (size_t d = 1; d < radix_m1; ++d) {
                row[d] = fp12_mul(ctx, row[d - 1], cur_pow);
            }
            if (w + 1 < num_win) {
                cur_pow = fp12_mul(ctx, row[radix_m1 - 1], cur_pow);
            }
        }
    }

    Fp12 pow_fr(const CurveParams& ctx, const Fr& e) const {
        if (win_bits == 0) {
            return fp12_pow_fr(ctx, base_fallback, e);
        }
        const size_t mask = radix_m1;
        bool has_acc = false;
        Fp12 acc = fp12_one(ctx);
        for (size_t w = 0; w < num_win; ++w) {
            const size_t bit_off = w * win_bits;
            const size_t limb = bit_off >> 6;
            const size_t shift = bit_off & 63;
            uint64_t raw = e.v[limb] >> shift;
            if (shift + win_bits > 64 && limb + 1 < 2) {
                raw |= e.v[limb + 1] << (64 - shift);
            }
            const size_t digit = static_cast<size_t>(raw) & mask;
            if (digit != 0) {
                const Fp12& entry = table[w * radix_m1 + (digit - 1)];
                if (!has_acc) {
                    acc = entry;
                    has_acc = true;
                } else {
                    acc = fp12_mul(ctx, acc, entry);
                }
            }
        }
        return acc;
    }
};

inline std::atomic<uint64_t>& next_tree_tag_counter() {
    static std::atomic<uint64_t> ctr{1ULL};
    return ctr;
}

// Evaluates F(a_start + i * beta) for 0 <= i < M_total using:
//   1. On-the-fly DFS leaf generation (zero pre-materialized leaf array)
//   2. One-prime-at-a-time CRT-NTT + peak-RAM merge ordering (poly_crt.hpp)
//   3. Truncated Newton inversion B_need = min(B, next_pow2(max(M_fwd, M_bwd)))
//   4. Palindromic two-sided cyclic streaming (prop:palindrome + prop:cyclic)
// Frees OrbitTreeNode and Newton inverse I completely before returning.
inline std::vector<Fp> eval_progression_torus12(
    const CRTContext& crt,
    const Fp12& g,
    uint64_t d,
    const Fr& omega_H,
    const std::vector<Fr>& u_vec,
    const std::vector<Fp>& w_mont,
    const std::vector<Fp12>& g_amid_u,  // g^{u_l * a_mid}
    const Fr& beta,
    size_t M_total,
    unsigned threads,
    double& out_tree_sec,
    double& out_inv_sec,
    double& out_stream_sec) {
    if (M_total == 0) return {};

    using Clock = std::chrono::steady_clock;
    const CurveParams& ctx = crt.curve;
    const size_t L = u_vec.size();
    const size_t leaves_per_copy = static_cast<size_t>(d / 12ULL);
    const size_t total_leaves = L * leaves_per_copy;
    const size_t D_total = L * static_cast<size_t>(d);
    const size_t B_block = next_pow2(D_total);

    const size_t M_bwd = M_total >> 1;
    const size_t M_fwd = M_total - M_bwd;
    const size_t max_dir = std::max<size_t>(1, std::max(M_fwd, M_bwd));
    const size_t B_need = std::min(B_block, next_pow2(max_dir));

    // Choose fixed-base window width based on leaves_per_copy to balance setup vs leaf cost
    const size_t win_bits = (leaves_per_copy >= 8192) ? 8 : ((leaves_per_copy >= 64) ? 4 : 0);

    std::vector<FixedBaseFp12> tbl_beta(L);
    std::vector<FixedBaseFp12> tbl_amid(L);
    for (size_t l = 0; l < L; ++l) {
        const Fp12 g_beta_l = fp12_pow_fr(ctx, g, fr_mul_canon(ctx, u_vec[l], beta));
        tbl_beta[l].init(ctx, g_beta_l, win_bits);
        tbl_amid[l].init(ctx, g_amid_u[l], win_bits);
    }

    const uint64_t tree_tag = next_tree_tag_counter().fetch_add(1ULL, std::memory_order_relaxed);
    std::vector<bool> w_is_one(L);
    for (size_t l = 0; l < L; ++l) {
        w_is_one[l] = fp_eq(w_mont[l], ctx.one_mont);
    }

    auto leaf_gen = [&](size_t leaf_idx, Fp N_out[12], Fp D_tilde_out[12]) {
        struct ThreadLeafState {
            uint64_t tag = 0;
            size_t expected_idx = 0;
            size_t cur_l = 0;
            Fr cur_h = fr_one_canon();
        };
        thread_local ThreadLeafState tls;

        const size_t l = leaf_idx / leaves_per_copy;
        const size_t c = leaf_idx - l * leaves_per_copy;

        Fr h_c;
        if (tls.tag == tree_tag && tls.expected_idx == leaf_idx && tls.cur_l == l) {
            h_c = tls.cur_h;
        } else {
            h_c = fr_pow_u64_canon(ctx, omega_H, static_cast<uint64_t>(c));
            tls.tag = tree_tag;
            tls.cur_l = l;
        }
        tls.cur_h = fr_mul_canon(ctx, h_c, omega_H);
        tls.expected_idx = leaf_idx + 1;

        const Fp12 omega = tbl_beta[l].pow_fr(ctx, h_c);
        Fp12 nu = tbl_amid[l].pow_fr(ctx, h_c);
        if (!w_is_one[l]) {
            nu = fp12_scale_fp(ctx, nu, w_mont[l]);
        }
        torus12_orbit_leaf(ctx, omega, nu, N_out, D_tilde_out);
    };

    const auto t0 = Clock::now();
    OrbitTreeNode tree = build_orbit_tree(crt, total_leaves, leaf_gen, threads);
    const auto t1 = Clock::now();
    out_tree_sec = std::chrono::duration<double>(t1 - t0).count();

    // Release fixed-base tables before Newton/streaming
    std::vector<FixedBaseFp12>().swap(tbl_beta);
    std::vector<FixedBaseFp12>().swap(tbl_amid);

    std::vector<Fp> I = poly_inv_1plusx_mod_xk(crt, tree.D_tilde, B_need, threads);
    const auto t2 = Clock::now();
    out_inv_sec = std::chrono::duration<double>(t2 - t1).count();

    std::vector<Fp> series = stream_series_two_sided(
        crt, tree.N, tree.D_tilde, I, D_total, M_total, threads);
    const auto t3 = Clock::now();
    out_stream_sec = std::chrono::duration<double>(t3 - t2).count();

    // Explicitly release tree and inverse memory immediately
    std::vector<Fp>().swap(I);
    std::vector<Fp>().swap(tree.N);
    std::vector<Fp>().swap(tree.D_tilde);

    return series;
}

struct IndexedFp {
    Fp val;
    uint64_t idx;
};

}  // namespace detail

// -----------------------------------------------------------------------------
// Orbit-Batch G_T DLP Solver: Given (g, z = g^x), recover x in [0, r)
// -----------------------------------------------------------------------------

inline OrbitSolveResult solve_gt_dlp(
    const CurveParams& ctx,
    const Fp12& g,
    const Fp12& z,
    const OrbitSolverConfig& cfg) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();

    OrbitSolveResult res{};

    if (fp12_is_zero(g) || fp12_is_zero(z)) {
        res.failure_reason = "g and z must be nonzero";
        return res;
    }
    if (fp12_is_one(ctx, z)) {
        res.found = true;
        res.x = fr_zero();
        res.stats.total_sec = std::chrono::duration<double>(Clock::now() - t_start).count();
        return res;
    }
    if (fp12_is_one(ctx, g)) {
        res.failure_reason = "generator g cannot be 1 when z != 1";
        return res;
    }

    if (cfg.d < 12ULL || (cfg.d % 12ULL) != 0ULL) {
        throw std::invalid_argument("solve_gt_dlp requires 12 | d and d >= 12");
    }
    if (cfg.M_A == 0) {
        throw std::invalid_argument("solve_gt_dlp requires M_A >= 1");
    }
    const size_t M_A = cfg.M_A;
    const size_t M_B = (cfg.M_B != 0) ? cfg.M_B : M_A;
    if (cfg.L == 0) {
        throw std::invalid_argument("solve_gt_dlp requires L >= 1");
    }
    if (cfg.C_lim == 0) {
        throw std::invalid_argument("solve_gt_dlp requires C_lim >= 1");
    }

    const Fr omega_H = fr_lt(cfg.omega_H, ctx.r) ? cfg.omega_H : fr_mod_r(ctx.r, cfg.omega_H);
    if (fr_is_zero(omega_H) || !fr_eq(fr_pow_u64_canon(ctx, omega_H, cfg.d), fr_one_canon())) {
        throw std::invalid_argument("solve_gt_dlp: omega_H^d != 1 mod r");
    }

    const unsigned nthreads = detail::resolve_threads(cfg.threads);
    const size_t L = cfg.L;

    // Sample or load progression parameters
    std::vector<Fr> u_vec(L);
    std::vector<Fp> w_mont(L);
    Fr alpha, beta, gamma, delta;

    if (cfg.has_fixed_params) {
        if (cfg.fixed_u.size() != L || cfg.fixed_w_mont.size() != L) {
            throw std::invalid_argument("fixed_u / fixed_w_mont size mismatch with L");
        }
        u_vec = cfg.fixed_u;
        w_mont = cfg.fixed_w_mont;
        alpha = fr_lt(cfg.fixed_alpha, ctx.r) ? cfg.fixed_alpha : fr_mod_r(ctx.r, cfg.fixed_alpha);
        beta = fr_lt(cfg.fixed_beta, ctx.r) ? cfg.fixed_beta : fr_mod_r(ctx.r, cfg.fixed_beta);
        gamma = fr_lt(cfg.fixed_gamma, ctx.r) ? cfg.fixed_gamma : fr_mod_r(ctx.r, cfg.fixed_gamma);
        delta = fr_lt(cfg.fixed_delta, ctx.r) ? cfg.fixed_delta : fr_mod_r(ctx.r, cfg.fixed_delta);
        if (fr_is_zero(beta) || fr_is_zero(delta)) {
            res.failure_reason = "beta*delta == 0";
            return res;
        }
    } else {
        detail::OrbitRng rng(cfg.seed);
        for (size_t l = 0; l < L; ++l) {
            u_vec[l] = rng.next_fr_nonzero(ctx.r);
            w_mont[l] = fp_to_mont(ctx, rng.next_fp_nonzero_canon(ctx.p));
        }
        alpha = rng.next_fr_canon(ctx.r);
        beta = rng.next_fr_nonzero(ctx.r);
        gamma = rng.next_fr_canon(ctx.r);
        delta = rng.next_fr_nonzero(ctx.r);
    }

    CRTContext crt(ctx);

    // -------------------------------------------------------------------------
    // Phase A: Build & Stream List A (and free Tree A + I_A completely before B)
    // -------------------------------------------------------------------------
    const size_t M_bwd_A = M_A >> 1;
    const Fr a_mid_offset = fr_add(
        ctx, alpha, fr_mul_canon(ctx, fr_from_u64(ctx, static_cast<uint64_t>(M_bwd_A)), beta));
    const Fp12 z_shifted = fp12_mul(ctx, z, fp12_pow_fr(ctx, g, a_mid_offset));

    std::vector<Fp12> g_amid_A(L);
    for (size_t l = 0; l < L; ++l) {
        g_amid_A[l] = fp12_pow_fr(ctx, z_shifted, u_vec[l]);
    }

    if (cfg.verbose) {
        std::printf("  [orbit] Building & streaming List A (D=%zu, M_A=%zu, L=%zu, threads=%u)...\n",
                    L * static_cast<size_t>(cfg.d), M_A, L, nthreads);
        std::fflush(stdout);
    }

    std::vector<Fp> list_A = detail::eval_progression_torus12(
        crt, g, cfg.d, omega_H, u_vec, w_mont, g_amid_A, beta, M_A, nthreads,
        res.stats.tree_a_sec, res.stats.inv_a_sec, res.stats.stream_a_sec);
    std::vector<Fp12>().swap(g_amid_A);
    res.stats.list_a_len = list_A.size();

    if (cfg.verbose) {
        std::printf("  [orbit] List A done: tree=%.3fs inv=%.3fs stream=%.3fs\n",
                    res.stats.tree_a_sec, res.stats.inv_a_sec, res.stats.stream_a_sec);
        std::fflush(stdout);
    }

    // -------------------------------------------------------------------------
    // Phase B: Build & Stream List B (Tree A is already freed!)
    // -------------------------------------------------------------------------
    const size_t M_bwd_B = M_B >> 1;
    const Fr b_mid = fr_add(
        ctx, gamma, fr_mul_canon(ctx, fr_from_u64(ctx, static_cast<uint64_t>(M_bwd_B)), delta));

    std::vector<Fp12> g_amid_B(L);
    for (size_t l = 0; l < L; ++l) {
        g_amid_B[l] = fp12_pow_fr(ctx, g, fr_mul_canon(ctx, u_vec[l], b_mid));
    }

    if (cfg.verbose) {
        std::printf("  [orbit] Building & streaming List B (D=%zu, M_B=%zu, L=%zu, threads=%u)...\n",
                    L * static_cast<size_t>(cfg.d), M_B, L, nthreads);
        std::fflush(stdout);
    }

    std::vector<Fp> list_B = detail::eval_progression_torus12(
        crt, g, cfg.d, omega_H, u_vec, w_mont, g_amid_B, delta, M_B, nthreads,
        res.stats.tree_b_sec, res.stats.inv_b_sec, res.stats.stream_b_sec);
    std::vector<Fp12>().swap(g_amid_B);
    res.stats.list_b_len = list_B.size();

    if (cfg.verbose) {
        std::printf("  [orbit] List B done: tree=%.3fs inv=%.3fs stream=%.3fs\n",
                    res.stats.tree_b_sec, res.stats.inv_b_sec, res.stats.stream_b_sec);
        std::fflush(stdout);
    }

    // -------------------------------------------------------------------------
    // Phase C: Sort-Merge & Lazy Candidate Verification up to C_lim
    // -------------------------------------------------------------------------
    const auto t_match0 = Clock::now();

    std::vector<detail::IndexedFp> pairs_A(M_A);
    for (size_t i = 0; i < M_A; ++i) {
        pairs_A[i] = detail::IndexedFp{list_A[i], static_cast<uint64_t>(i)};
    }
    std::vector<Fp>().swap(list_A);

    std::vector<detail::IndexedFp> pairs_B(M_B);
    for (size_t j = 0; j < M_B; ++j) {
        pairs_B[j] = detail::IndexedFp{list_B[j], static_cast<uint64_t>(j)};
    }
    std::vector<Fp>().swap(list_B);

    auto idx_cmp = [](const detail::IndexedFp& a, const detail::IndexedFp& b) {
        int c = fp_cmp(a.val, b.val);
        if (c != 0) return c < 0;
        return a.idx < b.idx;
    };
    std::sort(pairs_A.begin(), pairs_A.end(), idx_cmp);
    std::sort(pairs_B.begin(), pairs_B.end(), idx_cmp);

    std::optional<FrobBSGSTable> bsgs_table;

    size_t ia = 0;
    size_t ib = 0;
    bool stopped = false;

    while (ia < M_A && ib < M_B && !stopped) {
        const int c = fp_cmp(pairs_A[ia].val, pairs_B[ib].val);
        if (c < 0) {
            ++ia;
        } else if (c > 0) {
            ++ib;
        } else {
            const Fp& key = pairs_A[ia].val;
            size_t ia_end = ia + 1;
            while (ia_end < M_A && fp_eq(pairs_A[ia_end].val, key)) ++ia_end;
            size_t ib_end = ib + 1;
            while (ib_end < M_B && fp_eq(pairs_B[ib_end].val, key)) ++ib_end;

            for (size_t pa = ia; pa < ia_end && !stopped; ++pa) {
                const uint64_t i = pairs_A[pa].idx;
                const Fr i_fr = fr_from_u64(ctx, i);
                const Fr alpha_i_beta = fr_add(ctx, alpha, fr_mul_canon(ctx, i_fr, beta));

                for (size_t pb = ib; pb < ib_end && !stopped; ++pb) {
                    const uint64_t j = pairs_B[pb].idx;
                    const Fr j_fr = fr_from_u64(ctx, j);
                    const Fr b_j = fr_add(ctx, gamma, fr_mul_canon(ctx, j_fr, delta));

                    if (fr_is_zero(b_j)) {
                        continue;
                    }

                    ++res.stats.collisions_found;
                    ++res.stats.candidates_checked;

                    if (!bsgs_table.has_value()) {
                        const auto tb0 = Clock::now();
                        bsgs_table.emplace(ctx, g, cfg.d, omega_H);
                        res.stats.bsgs_sec +=
                            std::chrono::duration<double>(Clock::now() - tb0).count();
                    }

                    const Fr b_j_inv = fr_inv_canon(ctx, b_j);
                    const Fp12 z_ga = fp12_mul(ctx, z, fp12_pow_fr(ctx, g, alpha_i_beta));
                    const Fp12 Y = fp12_pow_fr(ctx, z_ga, b_j_inv);

                    const auto tb1 = Clock::now();
                    std::optional<Fr> h_opt = bsgs_table->recover_h(Y);
                    res.stats.bsgs_sec +=
                        std::chrono::duration<double>(Clock::now() - tb1).count();

                    if (h_opt.has_value()) {
                        const Fr x_cand = fr_sub(
                            ctx, fr_mul_canon(ctx, *h_opt, b_j), alpha_i_beta);
                        if (fp12_eq(fp12_pow_fr(ctx, g, x_cand), z)) {
                            res.found = true;
                            res.x = x_cand;
                            stopped = true;
                            break;
                        }
                    }

                    ++res.stats.false_positives;
                    if (res.stats.candidates_checked >= cfg.C_lim) {
                        stopped = true;
                        break;
                    }
                }
            }

            ia = ia_end;
            ib = ib_end;
        }
    }

    res.stats.match_sec = std::chrono::duration<double>(Clock::now() - t_match0).count();
    res.stats.total_sec = std::chrono::duration<double>(Clock::now() - t_start).count();

    if (!res.found) {
        if (res.stats.candidates_checked >= cfg.C_lim) {
            res.failure_reason = "C_lim reached without valid DLP witness";
        } else {
            res.failure_reason = "no colliding orbit witness in progression lists";
        }
    }
    return res;
}

// -----------------------------------------------------------------------------
// Orbit-Batch EC DLP Wrapper: Maps (G, Q) -> (e(G, ctx.Q), e(Q, ctx.Q))
// -----------------------------------------------------------------------------

inline OrbitSolveResult solve_ec_dlp(
    const CurveParams& ctx,
    const G1Point& G,
    const G1Point& Q,
    const OrbitSolverConfig& cfg) {
    OrbitSolveResult res{};
    if (Q.inf) {
        res.found = true;
        res.x = fr_zero();
        return res;
    }
    if (G.inf) {
        res.failure_reason = "EC generator G cannot be point at infinity";
        return res;
    }
    const Fp12 g = optimal_ate_pairing(ctx, G, ctx.Q);
    const Fp12 z = optimal_ate_pairing(ctx, Q, ctx.Q);
    res = solve_gt_dlp(ctx, g, z, cfg);
    if (res.found) {
        const G1Point Q_check = g1_mul(ctx, G, res.x);
        if (!g1_eq(ctx, Q_check, Q)) {
            res.found = false;
            res.failure_reason = "pairing DLP witness failed EC scalar-mul verification";
        }
    }
    return res;
}

}  // namespace bls12_184
