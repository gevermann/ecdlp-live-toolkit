// Clean-room MIT O(sqrt(d/12)) Frobenius-quotiented BSGS for bn-128 G_T recovery.
#pragma once

#include "bn128_field.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace bn128 {

inline Fp12 fp12_frob_canon(const Curve128& ctx, const Fp12& x_mont) {
    Fp12 cur = x_mont;
    Fp12 best = fp12_from_mont(ctx, cur);
    for (int s = 1; s < 12; ++s) {
        cur = fp12_frobenius_1(ctx, cur);
        Fp12 cc = fp12_from_mont(ctx, cur);
        if (fp12_lex_lt(cc, best)) best = cc;
    }
    return best;
}

inline uint64_t fp12_key64(const Fp12& c_canon) {
    auto arr = fp12_to_array(c_canon);
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < 12; ++i) {
        for (int l = 0; l < 2; ++l) {
            h ^= arr[i].v[l] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
        }
    }
    return h ^ (h >> 31);
}

inline uint64_t isqrt_ceil_u64(uint64_t n) {
    if (n <= 1ULL) return n;
    uint64_t s = static_cast<uint64_t>(std::sqrt(static_cast<double>(n)));
    while (static_cast<unsigned __int128>(s) * s < n) ++s;
    while (s > 0ULL && static_cast<unsigned __int128>(s - 1ULL) * (s - 1ULL) >= n) --s;
    return s;
}

struct FrobBSGSTable {
    struct BabyEntry {
        uint64_t key;
        uint64_t b;
    };

    Curve128 curve{};
    Fp12 g{};
    uint64_t d = 0;
    Fr omega_H{};
    uint64_t d12 = 0;
    uint64_t m0 = 0;
    uint64_t a_max = 0;
    Fr step_pos{};
    std::vector<BabyEntry> entries;

    void build(const Curve128& ctx, const Fp12& g_mont, uint64_t d_in, const Fr& omega_H_in) {
        if (d_in < 12ULL || (d_in % 12ULL) != 0ULL) {
            throw std::invalid_argument("FrobBSGSTable requires 12 | d and d >= 12");
        }
        if (fp12_is_zero(g_mont)) {
            throw std::invalid_argument("FrobBSGSTable requires nonzero generator g");
        }
        curve = ctx;
        g = g_mont;
        d = d_in;
        omega_H = fr_mod_r(ctx, omega_H_in);
        if (fr_is_zero(omega_H)) {
            throw std::invalid_argument("FrobBSGSTable requires nonzero omega_H");
        }
        d12 = d / 12ULL;
        m0 = isqrt_ceil_u64(d12);
        a_max = (d12 + m0 - 1ULL) / m0;
        step_pos = fr_pow_u64_canon(curve, omega_H, m0);

        entries.resize(static_cast<size_t>(m0));
        Fr exp_b = fr_one_canon();
        for (uint64_t b = 0; b < m0; ++b) {
            Fp12 g_b = fp12_pow_fr(curve, g, exp_b);
            entries[static_cast<size_t>(b)] = BabyEntry{fp12_key64(fp12_frob_canon(curve, g_b)), b};
            exp_b = fr_mul_canon(curve, exp_b, omega_H);
        }
        std::sort(entries.begin(), entries.end(), [](const BabyEntry& l, const BabyEntry& r) {
            return (l.key != r.key) ? (l.key < r.key) : (l.b < r.b);
        });
    }

    // Recovers h in H = <omega_H> such that Y == g^h, or std::nullopt if not in g^H.
    std::optional<Fr> recover_h(const Fp12& Y) const {
        if (d == 0 || fp12_is_zero(Y)) return std::nullopt;
        if (fp12_eq(Y, g)) return fr_one_canon();
        auto key_cmp = [](const BabyEntry& l, const BabyEntry& r) { return l.key < r.key; };

        Fr exp_am = fr_one_canon();
        for (uint64_t a = 0; a < a_max; ++a) {
            // Raise Y to omega_H^{-a*m0} mod r (since Y = g^h => Y^{step} = g^{h * step})
            Fr inv_am = fr_inv_canon(curve, exp_am);
            Fp12 Y_cur = fp12_pow_fr(curve, Y, inv_am);
            uint64_t key = fp12_key64(fp12_frob_canon(curve, Y_cur));
            auto range = std::equal_range(entries.begin(), entries.end(), BabyEntry{key, 0ULL}, key_cmp);
            for (auto it = range.first; it != range.second; ++it) {
                Fr exp_b = fr_pow_u64_canon(curve, omega_H, it->b);
                Fr cand_base = fr_mul_canon(curve, exp_am, exp_b);
                Fp12 cand = fp12_pow_fr(curve, g, cand_base);
                Fr frob_pow = fr_one_canon();
                for (int t = 0; t < 12; ++t) {
                    if (fp12_eq(cand, Y)) return fr_mul_canon(curve, frob_pow, cand_base);
                    cand = fp12_frobenius_1(curve, cand);
                    frob_pow = fr_mul_canon(curve, frob_pow, curve.frob_p_mod_r);
                }
            }
            exp_am = fr_mul_canon(curve, exp_am, step_pos);
        }
        return std::nullopt;
    }
};

} // namespace bn128
