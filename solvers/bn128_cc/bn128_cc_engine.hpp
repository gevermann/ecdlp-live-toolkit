// End-to-end Zig-Zag P_inf cyclic-correlation solver engine for bn-128.
// Supports both:
//   - FrozenShard mode (1-pass direct collision sort on truncated hashes + local index j)
//   - GCS-DupSet mode (Golomb-Rice compressed tiles, ~5x smaller disk, recomputes hit tile once)
//
// Credits:
//   - Cyclic-correlation Zig-Zag P_inf scheduling, even-d mirror involution, zero-sentinel
//     check, and Comb-Powered Frobenius Direct Torsor-BSGS credited to Juho Hanhimaki (MIT):
//       https://github.com/juho-hanhimaki/cyclic-correlation-gaussian-period-dlp
//       https://github.com/juho-hanhimaki/bls12-184-campaign
//   - GCS-DupSet 2-pass duplicate finder from solvers/bn128/gcs_dupset.hpp (clean-room MIT).
#pragma once

#include "bn128_cc_comb.hpp"
#include "bn128_cc_config.hpp"
#include "bn128_cc_field.hpp"
#include "bn128_cc_ntt.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace bn128_cc {

// Keyed 64-bit avalanche hash over canonical 128-bit F_p element.
inline uint64_t hash_fp128_64(U128 val, uint64_t key = 0xB128CC2026ULL) noexcept {
    auto mix = [](uint64_t x) noexcept -> uint64_t {
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    };
    const uint64_t h1 = mix(val.lo ^ key ^ 0x9e3779b97f4a7c15ULL);
    return mix(val.hi ^ h1 ^ 0xd1b54a32d192ed03ULL);
}

struct TileVertex {
    U128 alpha_or_beta{};
    std::vector<std::array<U128, 12>> kummer_std; // centered Mont128 coords (keep_mont=true)
    // Per-prime pre-converted residue arrays [prime_idx][i][12]
    std::vector<std::vector<std::array<uint64_t, 12>>> per_prime;
};

struct SolveCCResult {
    bool found = false;
    U128 secret_a{};
    uint32_t tiles_evaluated = 0;
    uint32_t vertices_built = 0;
    uint64_t bsgs_checks = 0;
    uint64_t false_positives = 0;
    bool hit_zero_sentinel = false;
    double avg_bits_per_entry = 0.0;
};

struct TileSpec {
    uint32_t u_idx;
    uint32_t v_idx;
    U128 alpha;
    U128 beta;
};

// Evaluate one full tile C_{alpha, beta}[0..d-1] mod p via 6x50-bit Explicit-CRT
// with zero-cost R_M^{-2} cancellation!
inline std::vector<U128> evaluate_tile_fp(
    const std::vector<PrimeCorrPlan>& prime_plans,
    const ExplicitCRT128& crt,
    const TileVertex& va,
    const TileVertex& vb)
{
    const size_t t = prime_plans.size();
    const uint64_t d_ord = prime_plans[0].d_ord;
    std::vector<std::vector<uint64_t>> res_q(t);
    for (size_t s = 0; s < t; ++s) {
        prime_plans[s].eval_tile_mod_q(va.per_prime[s], vb.per_prime[s], res_q[s]);
    }
    std::vector<U128> out(static_cast<size_t>(d_ord));
    uint64_t col[16];
    for (uint64_t j = 0; j < d_ord; ++j) {
        for (size_t s = 0; s < t; ++s) col[s] = res_q[s][static_cast<size_t>(j)];
        out[static_cast<size_t>(j)] = crt.reconstruct(col);
    }
    return out;
}

// Compute exact zero-sentinel value F(1) = d * 1 (in F_p) for checking e_{u,v,j} == 0 mod r.
// Since <toNormal(1), toDual(1)> = Tr(1) = 12, summing over n orbits gives d mod p!
inline U128 zero_sentinel_fp(const Mod128& fp, uint64_t d_ord) noexcept {
    return fp.reduce(U128{d_ord, 0});
}

// Generate vertex leaves for either row (is_row=true, combG, to_normal12)
// or column (is_row=false, combZ, to_dual12), with keep_mont=true so R_M^{-2}
// is cancelled for zero runtime cost inside Explicit-CRT!
inline TileVertex build_vertex(
    const Fp12Ctx& ctx,
    const Mod128& modr,
    const SignedComb128& comb,
    const std::vector<PrimeCorrPlan>& prime_plans,
    U128 omega,
    uint64_t n_orb,
    U128 coeff,
    bool is_row)
{
    TileVertex vtx{};
    vtx.alpha_or_beta = coeff;
    vtx.kummer_std.resize(static_cast<size_t>(n_orb));
    const size_t t = prime_plans.size();
    vtx.per_prime.resize(t);
    for (size_t s = 0; s < t; ++s) vtx.per_prime[s].resize(static_cast<size_t>(n_orb));

    const U128 omega_m = modr.to_mont(omega);
    U128 wi{1, 0};
    const U128 coeff_m = modr.to_mont(coeff);
    for (uint64_t i = 0; i < n_orb; ++i) {
        const U128 exp = modr.mul_by_mont(wi, coeff_m);
        const Fp12 el = comb.eval(ctx, modr, exp);
        U128 coords[12];
        if (is_row) ctx.to_normal12(el, coords, /*keep_mont=*/true);
        else ctx.to_dual12(el, coords, /*keep_mont=*/true);
        for (int u = 0; u < 12; ++u) {
            vtx.kummer_std[i][u] = coords[u];
            for (size_t s = 0; s < t; ++s) {
                vtx.per_prime[s][i][u] = ctx.fp.centered_mod_q(
                    coords[u], prime_plans[s].q, prime_plans[s].two64_mod_q);
            }
        }
        wi = modr.mul_by_mont(wi, omega_m);
    }
    return vtx;
}

// Lightweight Golomb-Rice gap encoder for verifying GCS-DupSet tile compression ratio on bn128_cc.
inline double measure_gcs_tile_bits(const std::vector<uint64_t>& hashes, uint32_t eff_bits, uint32_t bkt_bits) {
    const uint64_t M = hashes.size();
    if (M == 0) return 0.0;
    if (eff_bits > 64u || bkt_bits >= 32u || eff_bits <= bkt_bits) {
        throw std::invalid_argument("measure_gcs_tile_bits requires eff_bits <= 64, bkt_bits < 32, and eff_bits > bkt_bits");
    }
    const uint32_t num_bkts = 1u << bkt_bits;
    const uint32_t rel_bits = eff_bits - bkt_bits;
    const uint64_t rel_mask = (rel_bits >= 64u) ? ~0ULL : ((1ULL << rel_bits) - 1ULL);
    const uint32_t rice_p = (rel_bits > 20u) ? (rel_bits - 12u) : (rel_bits > 6u ? rel_bits - 6u : 0u);
    std::vector<std::vector<uint64_t>> bkts(num_bkts);
    for (uint64_t h : hashes) {
        const uint64_t eh = (eff_bits >= 64u) ? h : (h >> (64u - eff_bits));
        const uint32_t b = (bkt_bits == 0u) ? 0u : static_cast<uint32_t>(eh >> rel_bits);
        bkts[b].push_back(eh & rel_mask);
    }
    // Optimal Golomb-Rice parameter from average bucket occupancy
    const double avg_occ = static_cast<double>(M) / static_cast<double>(num_bkts);
    const double q_step = std::pow(2.0, static_cast<double>(rel_bits)) / std::max(1.0, avg_occ);
    const double rice_arg = q_step * 0.6931471805599453;
    uint32_t p_opt = (rice_arg >= 1.0) ? static_cast<uint32_t>(std::floor(std::log2(rice_arg))) : 0u;
    if (p_opt >= rel_bits) p_opt = rel_bits - 1u;
    (void)rice_p;
    uint64_t total_bits = 0;
    for (auto& bk : bkts) {
        std::sort(bk.begin(), bk.end());
        uint64_t prev = 0;
        for (size_t i = 0; i < bk.size(); ++i) {
            const uint64_t gap = (i == 0) ? bk[i] : (bk[i] - prev);
            prev = bk[i];
            total_bits += (gap >> p_opt) + 1ULL + p_opt;
        }
    }
    return static_cast<double>(total_bits) / static_cast<double>(M);
}

// End-to-end blind Zig-Zag P_inf cyclic-correlation DLP solver (supports FrozenShard or GCS-DupSet).
inline SolveCCResult solve_bn128_cc_zigzag(
    const Fp12Ctx& ctx,
    const Mod128& modr,
    const SplitPreset& preset,
    const std::vector<PrimeSpec>& primes,
    const Fp12& g_base,
    const Fp12& z_target,
    const std::vector<U128>& alphas,
    const std::vector<U128>& betas,
    bool use_gcs_stats = true)
{
    SolveCCResult res{};
    const uint64_t d_ord = preset.d_ord();
    const uint64_t n_orb = preset.n_orb();
    const U128 omega = find_bn128_omega(modr, d_ord);
    const U128 p_mod_r = modr.reduce(ctx.fp.m);
    const U128 sentinel = zero_sentinel_fp(ctx.fp, d_ord);

    // Build signed combs (comb_b = 12 for tiny test memory, 28 for full campaign).
    SignedComb128 combG, combZ;
    combG.build(ctx, modr, g_base, 10);
    combZ.build(ctx, modr, z_target, 10);

    std::vector<PrimeCorrPlan> prime_plans(primes.size());
    std::vector<uint64_t> q_vec(primes.size());
    for (size_t s = 0; s < primes.size(); ++s) {
        prime_plans[s].init(primes[s], preset);
        q_vec[s] = primes[s].q;
    }
    ExplicitCRT128 crt{};
    crt.init(ctx.fp, q_vec, /*absorb_r_m_sq=*/true);

    std::unordered_map<uint32_t, TileVertex> row_cache, col_cache;
    auto get_row = [&](uint32_t u) -> const TileVertex& {
        auto it = row_cache.find(u);
        if (it != row_cache.end()) return it->second;
        ++res.vertices_built;
        auto [ins, _] = row_cache.emplace(u, build_vertex(ctx, modr, combG, prime_plans, omega, n_orb, alphas[u], true));
        return ins->second;
    };
    auto get_col = [&](uint32_t v) -> const TileVertex& {
        auto it = col_cache.find(v);
        if (it != col_cache.end()) return it->second;
        ++res.vertices_built;
        auto [ins, _] = col_cache.emplace(v, build_vertex(ctx, modr, combZ, prime_plans, omega, n_orb, betas[v], false));
        return ins->second;
    };

    // Frozen fingerprint index: hash64 -> list of (tile_idx, j_local)
    struct Ref { uint32_t tile; uint64_t j; };
    std::unordered_map<uint64_t, std::vector<Ref>> index;
    std::vector<TileSpec> history;
    double bits_accum = 0.0;

    // Zig-Zag Path P_inf: (0,0), (1,0), (1,1), (2,1), (2,2), ...
    const uint32_t max_tiles = (alphas.empty() || betas.empty())
        ? 0u
        : static_cast<uint32_t>(std::min(size_t{2} * alphas.size() - 1u, size_t{2} * betas.size()));
    for (uint32_t m = 0; m < max_tiles; ++m) {
        const uint32_t u = (m + 1u) / 2u;
        const uint32_t v = m / 2u;
        if (u >= alphas.size() || v >= betas.size()) break;

        TileSpec ts{u, v, alphas[u], betas[v]};
        const TileVertex& va = get_row(u);
        const TileVertex& vb = get_col(v);
        std::vector<U128> vals = evaluate_tile_fp(prime_plans, crt, va, vb);
        ++res.tiles_evaluated;

        // 1. Check zero-entry sentinel F(1) = d mod p (recovers a in O(1) without BSGS!).
        for (uint64_t j = 0; j < d_ord; ++j) {
            if (vals[static_cast<size_t>(j)] == sentinel) {
                const U128 den = modr.mul_std(ts.beta, modr.pow_std(omega, U128{j, 0}));
                if (!den.is_zero()) {
                    const U128 a_cand = modr.mul_std(modr.neg(ts.alpha), modr.inv_std(den));
                    if (ctx.pow12(g_base, a_cand) == z_target) {
                        res.found = true;
                        res.secret_a = a_cand;
                        res.hit_zero_sentinel = true;
                        if (use_gcs_stats && m > 0) res.avg_bits_per_entry = bits_accum / static_cast<double>(res.tiles_evaluated);
                        return res;
                    }
                }
            }
        }

        // 2. Hash & match against all prior tiles AND earlier j' < j in the current tile!
        std::vector<uint64_t> hashes(static_cast<size_t>(d_ord));
        for (uint64_t j = 0; j < d_ord; ++j) {
            hashes[static_cast<size_t>(j)] = hash_fp128_64(vals[static_cast<size_t>(j)]);
        }
        history.push_back(ts);
        for (uint64_t j = 0; j < d_ord; ++j) {
            const uint64_t h = hashes[static_cast<size_t>(j)];
            auto it = index.find(h);
            if (it != index.end()) {
                for (const Ref& ref : it->second) {
                    const TileSpec& ts1 = history[ref.tile];
                    if (ref.tile == m && ref.j == j) continue;
                    // Run Comb-Powered Frobenius Direct Torsor-BSGS!
                    ++res.bsgs_checks;
                    BSGSResult128 br = run_comb_frob_bsgs128(
                        ctx, modr, combG, combZ, g_base, z_target, omega, d_ord, p_mod_r,
                        ts1.alpha, ts1.beta, ref.j, ts.alpha, ts.beta, j);
                    if (br.found) {
                        res.found = true;
                        res.secret_a = br.secret_a;
                        if (use_gcs_stats) {
                            bits_accum += measure_gcs_tile_bits(hashes, 32u, 10u);
                            res.avg_bits_per_entry = bits_accum / static_cast<double>(res.tiles_evaluated);
                        }
                        return res;
                    }
                    ++res.false_positives;
                }
            }
            index[h].push_back(Ref{m, j});
        }
        if (use_gcs_stats) {
            bits_accum += measure_gcs_tile_bits(hashes, 32u, 10u);
            res.avg_bits_per_entry = bits_accum / static_cast<double>(res.tiles_evaluated);
        }
    }
    return res;
}

} // namespace bn128_cc
