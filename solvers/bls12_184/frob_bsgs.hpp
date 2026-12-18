#pragma once

#include "fp184.hpp"
#include "pairing184.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace bls12_184 {

// -----------------------------------------------------------------------------
// Frobenius Canonicalization & 64-bit Key for G_T Elements
// -----------------------------------------------------------------------------

// Returns canon(X) = min_{0 <= s < 12} X^{p^s} lexicographically on canonical [0, p) Fp12 limbs.
inline Fp12 fp12_frob_canon(const CurveParams& ctx, const Fp12& x_mont) {
    Fp12 cur_mont = x_mont;
    Fp12 best_canon = fp12_from_mont(ctx, cur_mont);
    for (int s = 1; s < 12; ++s) {
        cur_mont = fp12_frobenius_1(ctx, cur_mont);
        Fp12 cur_canon = fp12_from_mont(ctx, cur_mont);
        if (fp12_lex_lt(cur_canon, best_canon)) {
            best_canon = cur_canon;
        }
    }
    return best_canon;
}

inline uint64_t fp12_key64(const Fp12& c_canon) {
    const std::array<Fp, 12> arr = fp12_to_array(c_canon);
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < 12; ++i) {
        for (int l = 0; l < 3; ++l) {
            h ^= arr[i].v[l] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
        }
    }
    return h ^ (h >> 31);
}

inline uint64_t isqrt_ceil_u64(uint64_t n) {
    if (n <= 1ULL) return n;
    uint64_t s = static_cast<uint64_t>(std::sqrt(static_cast<double>(n)));
    while (static_cast<__uint128_t>(s) * s < n) {
        ++s;
    }
    while (s > 0ULL && static_cast<__uint128_t>(s - 1ULL) * (s - 1ULL) >= n) {
        --s;
    }
    return s;
}

// -----------------------------------------------------------------------------
// O(sqrt(d/12)) Frobenius-Quotiented Multiplicative BSGS
// -----------------------------------------------------------------------------

struct FrobBSGSTable {
    struct BabyEntry {
        uint64_t key;
        uint64_t b;
    };

    CurveParams curve{};
    Fp12 g{};
    uint64_t d = 0;
    Fr omega_H{};
    uint64_t d12 = 0;
    uint64_t m0 = 0;
    uint64_t a_max = 0;
    Fr step_pos{};  // omega_H^{m0} mod r
    Fr step_inv{};  // omega_H^{-m0} mod r
    std::vector<BabyEntry> entries;

    FrobBSGSTable() = default;

    FrobBSGSTable(const CurveParams& ctx, const Fp12& g_mont, uint64_t d_in, const Fr& omega_H_in) {
        build(ctx, g_mont, d_in, omega_H_in);
    }

    void build(const CurveParams& ctx, const Fp12& g_mont, uint64_t d_in, const Fr& omega_H_in) {
        if (d_in < 12ULL || (d_in % 12ULL) != 0ULL) {
            throw std::invalid_argument("FrobBSGSTable requires 12 | d and d >= 12");
        }
        if (fp12_is_zero(g_mont)) {
            throw std::invalid_argument("FrobBSGSTable requires nonzero generator g");
        }
        curve = ctx;
        g = g_mont;
        d = d_in;
        omega_H = fr_lt(omega_H_in, ctx.r) ? omega_H_in : fr_mod_r(ctx.r, omega_H_in);
        d12 = d / 12ULL;
        m0 = isqrt_ceil_u64(d12);
        a_max = (d12 + m0 - 1ULL) / m0;
        step_pos = fr_pow_u64_canon(curve, omega_H, m0);
        step_inv = fr_inv_canon(curve, step_pos);

        entries.resize(static_cast<size_t>(m0));
        Fr exp_b = fr_one_canon();
        for (uint64_t b = 0; b < m0; ++b) {
            const Fp12 g_b = fp12_pow_fr(curve, g, exp_b);
            const uint64_t key = fp12_key64(fp12_frob_canon(curve, g_b));
            entries[static_cast<size_t>(b)] = BabyEntry{key, b};
            exp_b = fr_mul_canon(curve, exp_b, omega_H);
        }

        std::sort(entries.begin(), entries.end(),
                  [](const BabyEntry& lhs, const BabyEntry& rhs) {
                      if (lhs.key != rhs.key) return lhs.key < rhs.key;
                      return lhs.b < rhs.b;
                  });
    }

    // Recovers h in H = <omega_H> such that Y == g^h, or std::nullopt if Y not in g^H.
    std::optional<Fr> recover_h(const Fp12& Y) const {
        if (d == 0 || fp12_is_zero(Y) || fp12_is_one(curve, Y)) {
            return std::nullopt;
        }

        auto key_cmp = [](const BabyEntry& lhs, const BabyEntry& rhs) {
            return lhs.key < rhs.key;
        };

        Fp12 Y_cur = Y;
        Fr exp_am = fr_one_canon();

        for (uint64_t a = 0; a < a_max; ++a) {
            const uint64_t key = fp12_key64(fp12_frob_canon(curve, Y_cur));
            const auto range = std::equal_range(
                entries.begin(), entries.end(), BabyEntry{key, 0ULL}, key_cmp);

            for (auto it = range.first; it != range.second; ++it) {
                const Fr exp_b = fr_pow_u64_canon(curve, omega_H, it->b);
                const Fr cand_base = fr_mul_canon(curve, exp_am, exp_b);
                Fp12 cand = fp12_pow_fr(curve, g, cand_base);
                Fr frob_pow = fr_one_canon();
                for (int t = 0; t < 12; ++t) {
                    if (fp12_eq(cand, Y)) {
                        return fr_mul_canon(curve, frob_pow, cand_base);
                    }
                    cand = fp12_frobenius_1(curve, cand);
                    frob_pow = fr_mul_canon(curve, frob_pow, curve.frob_p_mod_r);
                }
            }

            if (a + 1ULL < a_max) {
                Y_cur = fp12_pow_fr(curve, Y_cur, step_inv);
                exp_am = fr_mul_canon(curve, exp_am, step_pos);
            }
        }

        return std::nullopt;
    }
};

// Single-shot Frobenius-quotiented BSGS recovery of h in H = <omega_H> for Y = g^h.
inline std::optional<Fr> frob_bsgs_recover_h(
    const CurveParams& ctx,
    const Fp12& g,
    uint64_t d,
    const Fr& omega_H,
    const Fp12& Y) {
    FrobBSGSTable table(ctx, g, d, omega_H);
    return table.recover_h(Y);
}

// Helper: deterministically find a generator omega_H of the unique order-d subgroup
// H <= F_r^*, given d | (r - 1) and the distinct prime factors of d.
inline Fr find_subgroup_generator(
    const CurveParams& ctx,
    uint64_t d,
    const std::vector<uint64_t>& prime_factors_of_d) {
    if (d == 0ULL) {
        throw std::invalid_argument("d must be nonzero");
    }
    // Compute cofactor = (r - 1) / d via 2-limb division
    Fr r_m1 = fr_sub_mod(ctx.r, ctx.r, fr_one_canon());
    Fr cof = fr_zero();
    __uint128_t rem = 0;
    for (int i = 1; i >= 0; --i) {
        __uint128_t cur = (rem << 64) | r_m1.v[i];
        cof.v[i] = static_cast<uint64_t>(cur / d);
        rem = cur % d;
    }
    if (rem != 0) {
        throw std::invalid_argument("d does not divide r - 1");
    }

    for (uint64_t base = 2ULL; base < 100000ULL; ++base) {
        Fr a = fr_from_u64(ctx, base);
        if (fr_is_zero(a)) continue;
        Fr w = fr_pow_canon(ctx, a, cof.v, 2);
        if (d == 1ULL) {
            if (fr_eq(w, fr_one_canon())) return w;
            continue;
        }
        if (fr_eq(w, fr_one_canon())) continue;
        bool ok = true;
        for (uint64_t q : prime_factors_of_d) {
            if (q == 0ULL || (d % q) != 0ULL) {
                throw std::invalid_argument("invalid prime factor of d");
            }
            Fr check = fr_pow_u64_canon(ctx, w, d / q);
            if (fr_eq(check, fr_one_canon())) {
                ok = false;
                break;
            }
        }
        if (ok) return w;
    }
    throw std::runtime_error("failed to find subgroup generator of order d");
}

}  // namespace bls12_184
