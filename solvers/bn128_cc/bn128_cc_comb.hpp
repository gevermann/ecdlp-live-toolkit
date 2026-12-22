// Centered Signed-Digit Fixed-Base Multi-Window Comb (Lemma 3.8)
// and Comb-Powered Frobenius Direct Torsor-BSGS Recovery (Lemma 3.9) for bn-128.
//
// Credits:
//   - Signed-digit free-inversion comb & Frobenius-invariant c_{0,0} BSGS
//     credited to Juho Hanhimaki (MIT License):
//       https://github.com/juho-hanhimaki/cyclic-correlation-gaussian-period-dlp
//       https://github.com/juho-hanhimaki/bls12-184-campaign
#pragma once

#include "bn128_cc_field.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace bn128_cc {

// Fixed-base multi-window signed-digit comb for mu_r subset F_{p^12}*.
// Uses free cyclotomic inversion x^{-1} = sigma^6(x) to halve table size:
//   e in [0, r) -> center to [-r/2, r/2], apply free inv_cyc12 if negative,
//   then accumulate W windows of b bits each (W - 1 F_{p^12}-muls per leaf!).
struct SignedComb128 {
    int win_bits = 12;
    int num_wins = 0;
    size_t win_size = 0; // 2^win_bits
    std::vector<Fp12> table; // [num_wins * win_size], all in Mont128 form

    void build(const Fp12Ctx& ctx, const Mod128& modr, const Fp12& base, int b_bits = 12) {
        if (b_bits < 1 || b_bits > 28) {
            throw std::invalid_argument("SignedComb128::build requires 1 <= b_bits <= 28");
        }
        win_bits = b_bits;
        win_size = 1ULL << b_bits;
        // Centered signed exponent fits in bit_len - 1 bits (since |e| <= (r-1)/2 < 2^127).
        const int mag_bits = std::max(1, modr.bit_len - 1);
        num_wins = (mag_bits + b_bits - 1) / b_bits;
        table.assign(static_cast<size_t>(num_wins) * win_size, ctx.one12());

        Fp12 step = base;
        for (int w = 0; w < num_wins; ++w) {
            Fp12* tw = table.data() + static_cast<size_t>(w) * win_size;
            tw[0] = ctx.one12();
            tw[1] = step;
            for (size_t v = 2; v < win_size; ++v) {
                tw[v] = ctx.mul12(tw[v - 1], step);
            }
            if (w + 1 < num_wins) {
                for (int s = 0; s < b_bits; ++s) step = ctx.sqr12(step);
            }
        }
    }

    inline Fp12 eval(const Fp12Ctx& ctx, const Mod128& modr, U128 exp_std) const noexcept {
        exp_std = modr.reduce(exp_std);
        bool neg = false;
        if (exp_std > modr.half_m) {
            exp_std = modr.m - exp_std;
            neg = true;
        }
        if (exp_std.is_zero()) return ctx.one12();
        const uint64_t mask = (1ULL << win_bits) - 1ULL;
        Fp12 acc{};
        bool have = false;
        for (int w = 0; w < num_wins; ++w) {
            const uint64_t d = static_cast<uint64_t>((exp_std >> (w * win_bits)).lo) & mask;
            if (d != 0ULL) {
                const Fp12& t = table[static_cast<size_t>(w) * win_size + static_cast<size_t>(d)];
                acc = have ? ctx.mul12(acc, t) : t;
                have = true;
            }
        }
        if (!have) return ctx.one12();
        return neg ? ctx.inv_cyc12(acc) : acc;
    }

    size_t bytes() const noexcept { return table.size() * sizeof(Fp12); }
};

struct BSGSResult128 {
    bool found = false;
    U128 secret_a{};
    U128 recovered_h{};
};

// Comb-Powered Frobenius Direct Torsor-BSGS (Lemma 3.9):
// Given candidate collision T_H(g^{al1} * z^{be1 * w^{j1}}) == T_H(g^{al2} * z^{be2 * w^{j2}}),
// recovers exact a in F_r* with zero variable-base exponentiations using the already-built combs!
inline BSGSResult128 run_comb_frob_bsgs128(
    const Fp12Ctx& ctx,
    const Mod128& modr,
    const SignedComb128& combG,
    const SignedComb128& combZ,
    const Fp12& g_base,
    const Fp12& z_target,
    U128 omega,
    uint64_t d_ord,
    U128 p_mod_r,
    U128 al1, U128 be1, uint64_t j1,
    U128 al2, U128 be2, uint64_t j2)
{
    const uint64_t n_orb = d_ord / 12ULL;
    const uint32_t m = std::max<uint32_t>(1u, static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(n_orb)))));

    const U128 wj1 = modr.pow_std(omega, U128{j1, 0});
    const U128 wj2 = modr.pow_std(omega, U128{j2, 0});
    const U128 be1_wj1 = modr.mul_std(be1, wj1);
    const U128 be2_wj2 = modr.mul_std(be2, wj2);

    const U128 omega_m = modr.to_mont(omega);
    const U128 al1_m = modr.to_mont(al1);
    const U128 al2_m = modr.to_mont(al2);
    const U128 be1_wj1_m = modr.to_mont(be1_wj1);
    const U128 be2_wj2_m = modr.to_mont(be2_wj2);

    auto hash_fp = [](U128 x) noexcept -> uint64_t {
        uint64_t h = x.lo ^ (x.hi * 0x9e3779b97f4a7c15ULL);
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

    // Baby steps: s = 0..m-1, store 0-mul Frobenius-invariant c_{0,0} of U2^{w^s}.
    U128 ws{1, 0};
    for (uint32_t s = 0; s < m; ++s) {
        const U128 eG = modr.mul_by_mont(ws, al2_m);
        const U128 eZ = modr.mul_by_mont(ws, be2_wj2_m);
        const Fp12 u2s = ctx.mul12(combG.eval(ctx, modr, eG), combZ.eval(ctx, modr, eZ));
        const uint64_t k = hash_fp(Fp12Ctx::trace_norm_key(u2s));
        size_t idx = static_cast<size_t>(k) & mask;
        while (ht[idx].key != 0ULL) idx = (idx + 1) & mask;
        ht[idx] = Entry{k, s};
        ws = modr.mul_by_mont(ws, omega_m);
    }

    // Giant steps: t = 0..m, compute U1^{w^{-tm}} and check all 12 Frobenius conjugates on hit.
    // Note: U1^{w^{-tm}} == frob^{t0}(U2^{w^s}) <=> U1 == frob^{t0}(U2^{w^{s + tm}}).
    const U128 w_inv_m = modr.inv_std(modr.pow_std(omega, U128{m, 0}));
    const U128 w_inv_m_mont = modr.to_mont(w_inv_m);
    const U128 w_m_mont = modr.to_mont(modr.pow_std(omega, U128{m, 0}));
    U128 w_neg_tm{1, 0};
    U128 w_pos_tm{1, 0};
    for (uint32_t t = 0; t <= m; ++t) {
        const U128 eG1 = modr.mul_by_mont(w_neg_tm, al1_m);
        const U128 eZ1 = modr.mul_by_mont(w_neg_tm, be1_wj1_m);
        const Fp12 u1t = ctx.mul12(combG.eval(ctx, modr, eG1), combZ.eval(ctx, modr, eZ1));
        const uint64_t k = hash_fp(Fp12Ctx::trace_norm_key(u1t));
        size_t idx = static_cast<size_t>(k) & mask;
        while (ht[idx].key != 0ULL) {
            if (ht[idx].key == k) {
                const uint32_t s = ht[idx].s;
                const U128 wS = modr.pow_std(omega, U128{s, 0});
                Fp12 cur = ctx.mul12(combG.eval(ctx, modr, modr.mul_by_mont(wS, al2_m)),
                                     combZ.eval(ctx, modr, modr.mul_by_mont(wS, be2_wj2_m)));
                U128 p_pow{1, 0};
                for (int t0 = 0; t0 < 12; ++t0) {
                    if (cur == u1t) {
                        const U128 h = modr.mul_std(modr.mul_std(wS, w_pos_tm), p_pow);
                        const U128 num = modr.sub(modr.mul_std(h, al2), al1);
                        const U128 den = modr.sub(be1_wj1, modr.mul_std(h, be2_wj2));
                        if (!den.is_zero()) {
                            const U128 a_cand = modr.mul_std(num, modr.inv_std(den));
                            if (ctx.pow12(g_base, a_cand) == z_target) {
                                return BSGSResult128{true, a_cand, h};
                            }
                        }
                    }
                    cur = ctx.frob12(cur);
                    p_pow = modr.mul_std(p_pow, p_mod_r);
                }
            }
            idx = (idx + 1) & mask;
        }
        w_neg_tm = modr.mul_by_mont(w_neg_tm, w_inv_m_mont);
        w_pos_tm = modr.mul_by_mont(w_pos_tm, w_m_mont);
    }
    return BSGSResult128{};
}

} // namespace bn128_cc
