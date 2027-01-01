// Centered Signed-Digit Fixed-Base Multi-Window Comb
// and Comb-Powered Frobenius Direct Torsor-BSGS Recovery for bls12-184.
//
// Credits:
//   - Signed-digit free-inversion comb & Frobenius-invariant c_{0,0} BSGS
//     credited to Juho Hanhimaki (MIT License):
//       https://github.com/juho-hanhimaki/cyclic-correlation-gaussian-period-dlp
//       https://github.com/juho-hanhimaki/bls12-184-campaign
#pragma once

#include "fp184.hpp"
#include "pairing184.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace bls12_184_cc {

// Fixed-base multi-window signed-digit comb for mu_r subset F_{p^12}*.
// Uses free cyclotomic inversion x^{-1} = sigma^6(x) = fp12_conj(x) to halve table size:
//   e in [0, r) -> center to [-r/2, r/2], apply free fp12_conj if negative,
//   then accumulate W windows of b bits each (W - 1 F_{p^12}-muls per leaf!).
struct SignedComb184 {
    int win_bits = 12;
    int num_wins = 0;
    size_t win_size = 0; // 2^win_bits
    bls12_184::Fr half_r{};
    std::vector<bls12_184::Fp12> table; // [num_wins * win_size], Montgomery Fp12

    void build(const bls12_184::CurveParams& ctx, const bls12_184::Fp12& base, int b_bits = 12) {
        if (b_bits < 1 || b_bits > 28) {
            throw std::invalid_argument("SignedComb184::build requires 1 <= b_bits <= 28");
        }
        win_bits = b_bits;
        win_size = 1ULL << b_bits;
        half_r = bls12_184::Fr{{
            (ctx.r.v[0] >> 1) | (ctx.r.v[1] << 63),
            ctx.r.v[1] >> 1,
        }};
        // Determine bit_len of r (124 for bls12-184); centered magnitude fits in bit_len - 1 bits.
        int r_bits = 0;
        if (ctx.r.v[1] != 0ULL) r_bits = 128 - __builtin_clzll(ctx.r.v[1]);
        else if (ctx.r.v[0] != 0ULL) r_bits = 64 - __builtin_clzll(ctx.r.v[0]);
        const int mag_bits = std::max(1, r_bits - 1);
        num_wins = (mag_bits + b_bits - 1) / b_bits;
        table.assign(static_cast<size_t>(num_wins) * win_size, bls12_184::fp12_one(ctx));

        bls12_184::Fp12 step = base;
        for (int w = 0; w < num_wins; ++w) {
            bls12_184::Fp12* tw = table.data() + static_cast<size_t>(w) * win_size;
            tw[0] = bls12_184::fp12_one(ctx);
            tw[1] = step;
            for (size_t v = 2; v < win_size; ++v) {
                tw[v] = bls12_184::fp12_mul(ctx, tw[v - 1], step);
            }
            if (w + 1 < num_wins) {
                for (int s = 0; s < b_bits; ++s) step = bls12_184::fp12_sqr(ctx, step);
            }
        }
    }

    inline bls12_184::Fp12 eval(const bls12_184::CurveParams& ctx, bls12_184::Fr exp_std) const noexcept {
        if (!bls12_184::fr_lt(exp_std, ctx.r)) {
            exp_std = bls12_184::fr_mod_r(ctx.r, exp_std);
        }
        bool neg = false;
        if (bls12_184::fr_lt(half_r, exp_std)) {
            bls12_184::detail::sub2(ctx.r, exp_std, exp_std);
            neg = true;
        }
        if (bls12_184::fr_is_zero(exp_std)) return bls12_184::fp12_one(ctx);
        const uint64_t mask = (1ULL << win_bits) - 1ULL;
        bls12_184::Fp12 acc{};
        bool have = false;
        for (int w = 0; w < num_wins; ++w) {
            const int bit_off = w * win_bits;
            uint64_t lo_shifted = 0ULL;
            if (bit_off < 64) {
                lo_shifted = (bit_off == 0)
                    ? exp_std.v[0]
                    : ((exp_std.v[0] >> bit_off) | (exp_std.v[1] << (64 - bit_off)));
            } else if (bit_off < 128) {
                lo_shifted = exp_std.v[1] >> (bit_off - 64);
            }
            const uint64_t d = lo_shifted & mask;
            if (d != 0ULL) {
                const bls12_184::Fp12& t = table[static_cast<size_t>(w) * win_size + static_cast<size_t>(d)];
                acc = have ? bls12_184::fp12_mul(ctx, acc, t) : t;
                have = true;
            }
        }
        if (!have) return bls12_184::fp12_one(ctx);
        return neg ? bls12_184::fp12_conj(ctx, acc) : acc;
    }

    size_t bytes() const noexcept { return table.size() * sizeof(bls12_184::Fp12); }
};

struct BSGSResult184 {
    bool found = false;
    bls12_184::Fr secret_a{};
    bls12_184::Fr recovered_h{};
};

// Exact 0-mul Frobenius-invariant trace/12 key = c0.c0.c0 (in Montgomery Fp).
inline const bls12_184::Fp& trace_norm_key_184(const bls12_184::Fp12& u) noexcept {
    return u.c0.c0.c0;
}

// Comb-Powered Frobenius Direct Torsor-BSGS:
// Given candidate collision T_H(g^{al1} * z^{be1 * w^{j1}}) == T_H(g^{al2} * z^{be2 * w^{j2}}),
// recovers exact a in F_r* with zero variable-base exponentiations using the already-built combs!
inline BSGSResult184 run_comb_frob_bsgs184(
    const bls12_184::CurveParams& ctx,
    const SignedComb184& combG,
    const SignedComb184& combZ,
    const bls12_184::Fp12& g_base,
    const bls12_184::Fp12& z_target,
    const bls12_184::Fr& omega,
    uint64_t d_ord,
    const bls12_184::Fr& p_mod_r,
    const bls12_184::Fr& al1, const bls12_184::Fr& be1, uint64_t j1,
    const bls12_184::Fr& al2, const bls12_184::Fr& be2, uint64_t j2)
{
    const uint64_t n_orb = d_ord / 12ULL;
    const uint32_t m = std::max<uint32_t>(
        1u, static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(n_orb)))));

    const bls12_184::Fr wj1 = bls12_184::fr_pow_u64_canon(ctx, omega, j1);
    const bls12_184::Fr wj2 = bls12_184::fr_pow_u64_canon(ctx, omega, j2);
    const bls12_184::Fr be1_wj1 = bls12_184::fr_mul_canon(ctx, be1, wj1);
    const bls12_184::Fr be2_wj2 = bls12_184::fr_mul_canon(ctx, be2, wj2);

    auto hash_fp = [](const bls12_184::Fp& x) noexcept -> uint64_t {
        uint64_t h = x.v[0] ^ (x.v[1] * 0x9e3779b97f4a7c15ULL) ^ (x.v[2] * 0xbf58476d1ce4e5b9ULL);
        h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27; h *= 0x94d049bb133111ebULL;
        h ^= h >> 31;
        return h ? h : 1ULL;
    };

    struct Entry { uint64_t key; uint32_t s; };
    size_t cap = 16;
    while (cap < static_cast<size_t>(m) * 2ULL) cap <<= 1;
    const size_t mask = cap - 1;
    std::vector<Entry> ht(cap, Entry{0ULL, 0u});

    // Baby steps: s = 0..m-1, store 0-mul Frobenius-invariant c0.c0.c0 of U2^{w^s}.
    bls12_184::Fr ws = bls12_184::fr_one_canon();
    for (uint32_t s = 0; s < m; ++s) {
        const bls12_184::Fr eG = bls12_184::fr_mul_canon(ctx, ws, al2);
        const bls12_184::Fr eZ = bls12_184::fr_mul_canon(ctx, ws, be2_wj2);
        const bls12_184::Fp12 u2s = bls12_184::fp12_mul(ctx, combG.eval(ctx, eG), combZ.eval(ctx, eZ));
        const uint64_t k = hash_fp(trace_norm_key_184(u2s));
        size_t idx = static_cast<size_t>(k) & mask;
        while (ht[idx].key != 0ULL) idx = (idx + 1) & mask;
        ht[idx] = Entry{k, s};
        ws = bls12_184::fr_mul_canon(ctx, ws, omega);
    }

    // Giant steps: t = 0..m, compute U1^{w^{-tm}} and check all 12 Frobenius conjugates on hit.
    const bls12_184::Fr w_m = bls12_184::fr_pow_u64_canon(ctx, omega, m);
    const bls12_184::Fr w_inv_m = bls12_184::fr_inv_canon(ctx, w_m);
    bls12_184::Fr w_neg_tm = bls12_184::fr_one_canon();
    bls12_184::Fr w_pos_tm = bls12_184::fr_one_canon();
    for (uint32_t t = 0; t <= m; ++t) {
        const bls12_184::Fr eG1 = bls12_184::fr_mul_canon(ctx, w_neg_tm, al1);
        const bls12_184::Fr eZ1 = bls12_184::fr_mul_canon(ctx, w_neg_tm, be1_wj1);
        const bls12_184::Fp12 u1t = bls12_184::fp12_mul(ctx, combG.eval(ctx, eG1), combZ.eval(ctx, eZ1));
        const uint64_t k = hash_fp(trace_norm_key_184(u1t));
        size_t idx = static_cast<size_t>(k) & mask;
        while (ht[idx].key != 0ULL) {
            if (ht[idx].key == k) {
                const uint32_t s = ht[idx].s;
                const bls12_184::Fr wS = bls12_184::fr_pow_u64_canon(ctx, omega, s);
                bls12_184::Fp12 cur = bls12_184::fp12_mul(
                    ctx,
                    combG.eval(ctx, bls12_184::fr_mul_canon(ctx, wS, al2)),
                    combZ.eval(ctx, bls12_184::fr_mul_canon(ctx, wS, be2_wj2)));
                bls12_184::Fr p_pow = bls12_184::fr_one_canon();
                for (int t0 = 0; t0 < 12; ++t0) {
                    if (bls12_184::fp12_eq(cur, u1t)) {
                        const bls12_184::Fr h = bls12_184::fr_mul_canon(
                            ctx, bls12_184::fr_mul_canon(ctx, wS, w_pos_tm), p_pow);
                        const bls12_184::Fr num = bls12_184::fr_sub(
                            ctx, bls12_184::fr_mul_canon(ctx, h, al2), al1);
                        const bls12_184::Fr den = bls12_184::fr_sub(
                            ctx, be1_wj1, bls12_184::fr_mul_canon(ctx, h, be2_wj2));
                        if (!bls12_184::fr_is_zero(den)) {
                            const bls12_184::Fr a_cand = bls12_184::fr_mul_canon(
                                ctx, num, bls12_184::fr_inv_canon(ctx, den));
                            if (bls12_184::fp12_eq(bls12_184::fp12_pow_fr(ctx, g_base, a_cand), z_target)) {
                                return BSGSResult184{true, a_cand, h};
                            }
                        }
                    }
                    cur = bls12_184::fp12_frobenius_1(ctx, cur);
                    p_pow = bls12_184::fr_mul_canon(ctx, p_pow, p_mod_r);
                }
            }
            idx = (idx + 1) & mask;
        }
        w_neg_tm = bls12_184::fr_mul_canon(ctx, w_neg_tm, w_inv_m);
        w_pos_tm = bls12_184::fr_mul_canon(ctx, w_pos_tm, w_m);
    }
    return BSGSResult184{};
}

} // namespace bls12_184_cc
