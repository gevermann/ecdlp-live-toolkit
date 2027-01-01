// Clean-room MIT end-to-end cyclic-correlation Gaussian-period DLP engine for bls12-184.
// Reuses:
//   - bls12_184::CurveParams, Fp, Fr, Fp12, optimal_ate_pairing (fp184.hpp, pairing184.hpp)
//   - bn128_cc::PrimeCorrPlan (AVX-512 IFMA52 + ARM64/scalar 50-bit Harvey-lazy NTTs)
//   - Verified 9x<2^50 CPU (449.95b) & 7x<2^62 GPU (434.00b) primes (bls12_184_cc_primes.hpp)
//
// Adds:
//   - Exact 184-bit 3-limb Explicit-CRT (ExplicitCRT184) with zero-cost R_M^{-2} cancellation
//   - Exact Kummer sigma^2-eigenbasis conversion (KummerEigen184) for xi = 2 + i
//   - 3-level Frobenius-folded cyclic cross-correlation tile evaluation
//   - Blind Zig-Zag P_inf DLP solver + zero-sentinel + Frobenius-invariant trace-key BSGS
//   - Full-scale bls12-184 Option-A / GCS-87b campaign planner
#pragma once

#include "bls12_184_cc_comb.hpp"
#include "bls12_184_cc_primes.hpp"
#include "fp184.hpp"
#include "pairing184.hpp"
#include "../bn128_cc/bn128_cc_io.hpp"
#include "../bn128_cc/bn128_cc_ntt.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bls12_184_cc {

using bls12_184::CurveParams;
using bls12_184::Fp;
using bls12_184::Fp2;
using bls12_184::Fp12;
using bls12_184::Fr;

static constexpr bn128_cc::SplitPreset PRESET_BLS12_184_FULL = {
    "BLS12_184_756G_P24", 148ULL, 67ULL, 6355609ULL, (1ULL << 24), 1ULL, 1ULL
};

// Zen 5 L3-resident optimal preset (Juho Hanhimaki, MIT License; bls12-184-campaign):
//   d = 730,869,612,564 = 12 * 481 * 259 * 488,893, P = 2^20 (16 MiB A+B pair fits in 32 MiB L3!)
static constexpr bn128_cc::SplitPreset PRESET_BLS12_184_CAND730B = {
    "CAND_730B_P20", 481ULL, 259ULL, 488893ULL, (1ULL << 20), 1ULL, 1ULL
};

// Real bls12-184 self-test preset: d = 12 * 4 * 37 * 67 = 118,992 (kappa = 1, P = 256).
// Uses the exact same 9x<2^50 primes and real order-118,992 subgroup of bls12-184 F_r*!
static constexpr bn128_cc::SplitPreset PRESET_BLS12_184_TEST = {
    "BLS12_184_119K_P8", 4ULL, 37ULL, 67ULL, 256ULL, 1ULL, 1ULL
};

inline std::vector<bn128_cc::PrimeSpec> make_cpu_prime_specs() {
    std::vector<bn128_cc::PrimeSpec> out;
    out.reserve(BLS12_184_PRIMES50.size());
    for (const auto& ps : BLS12_184_PRIMES50) {
        out.push_back(bn128_cc::PrimeSpec{ps.q, ps.prim_root});
    }
    return out;
}

inline std::vector<bn128_cc::PrimeSpec> make_cand730_prime_specs() {
    std::vector<bn128_cc::PrimeSpec> out;
    out.reserve(BLS12_184_CAND730_PRIMES50.size());
    for (const auto& ps : BLS12_184_CAND730_PRIMES50) {
        out.push_back(bn128_cc::PrimeSpec{ps.q, ps.prim_root});
    }
    return out;
}

// ---------------- 184-bit Fp <-> centered residue mod q (< 2^50) ----------------
inline uint64_t fp_pos_mod_q(const Fp& x, uint64_t q, uint64_t two64_mod_q) noexcept {
    const unsigned __int128 hi = static_cast<unsigned __int128>(x.v[2] % q) * two64_mod_q + (x.v[1] % q);
    const uint64_t h1 = static_cast<uint64_t>(hi % q);
    const unsigned __int128 full = static_cast<unsigned __int128>(h1) * two64_mod_q + (x.v[0] % q);
    return static_cast<uint64_t>(full % q);
}

inline Fp fp_half_p(const CurveParams& ctx) noexcept {
    // (p - 1) / 2 for odd 3-limb p
    return Fp{{
        (ctx.p.v[0] >> 1) | (ctx.p.v[1] << 63),
        (ctx.p.v[1] >> 1) | (ctx.p.v[2] << 63),
        ctx.p.v[2] >> 1,
    }};
}

inline uint64_t fp_centered_mod_q(const CurveParams& ctx, const Fp& x, const Fp& half_p,
                                  uint64_t q, uint64_t two64_mod_q) noexcept {
    if (!bls12_184::fp_lt(half_p, x)) {
        return fp_pos_mod_q(x, q, two64_mod_q);
    }
    Fp mag{};
    bls12_184::detail::sub3(ctx.p, x, mag);
    const uint64_t m = fp_pos_mod_q(mag, q, two64_mod_q);
    return m == 0ULL ? 0ULL : (q - m);
}

inline uint64_t hash_fp184_64(const Fp& val, uint64_t key = 0xB184CC2026ULL) noexcept {
    auto mix = [](uint64_t x) noexcept -> uint64_t {
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    };
    const uint64_t h1 = mix(val.v[0] ^ key ^ 0x9e3779b97f4a7c15ULL);
    const uint64_t h2 = mix(val.v[1] ^ h1 ^ 0xd1b54a32d192ed03ULL);
    return mix(val.v[2] ^ h2 ^ 0x94d049bb133111ebULL);
}

inline bn128_cc::Hash87 hash_fp184_87(const Fp& val, uint64_t key = 0xB184CC87B2026ULL) noexcept {
    auto mix = [](uint64_t x) noexcept -> uint64_t {
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    };
    const uint64_t h1 = mix(val.v[0] ^ key ^ 0x9e3779b97f4a7c15ULL);
    const uint64_t lo = mix(val.v[1] ^ h1 ^ 0xd1b54a32d192ed03ULL);
    const uint64_t hi_full = mix(val.v[2] ^ lo ^ 0x94d049bb133111ebULL);
    return bn128_cc::Hash87{lo, static_cast<uint32_t>(hi_full & ((1ULL << 23) - 1ULL))};
}

// ---------------- 184-bit 9x<2^50 Explicit-CRT with R_M^{-2} cancel ----------------
// Uses unreduced (N+1)=4-limb integer MAC + integer Barrett q28 quotient
// (matching poly_crt.hpp; zero std::llround, 1 fp_mont_mul_raw instead of t!).
struct ExplicitCRT184 {
    const CurveParams* ctx = nullptr;
    Fp half_p{};
    std::vector<uint64_t> q;
    std::vector<uint64_t> inv_Ms;
    std::vector<uint64_t> inv_Ms_ws;
    std::vector<uint64_t> two64_mod_q;
    std::vector<uint64_t> q28_barrett_M;
    std::vector<Fp> Ms_mod_p_m; // in Mont192 (with R_M^{-2} absorbed!)
    std::vector<Fp> k_Q_mod_p;  // (k * Q * scale) mod p for k = 0..t (canonical form!)

    void init(const CurveParams& c, const std::vector<uint64_t>& primes, bool absorb_r_m_sq = true) {
        ctx = &c;
        half_p = fp_half_p(c);
        const size_t t = primes.size();
        q = primes;
        inv_Ms.resize(t);
        inv_Ms_ws.resize(t);
        two64_mod_q.resize(t);
        q28_barrett_M.resize(t);
        Ms_mod_p_m.resize(t);
        k_Q_mod_p.resize(t + 1u);

        // When keep_mont=true, each inner product contributes R_M^2 (R_M = 2^192 mod p).
        // Multiply CRT basis weights by R_M^{-2} in Mont192 = inv(to_mont(R_M))^2!
        Fp scale_m = c.one_mont;
        if (absorb_r_m_sq) {
            const Fp R_m = bls12_184::fp_to_mont(c, c.one_mont);
            scale_m = bls12_184::fp_inv(c, bls12_184::fp_sqr(c, R_m));
        }

        Fp q_prod_m = c.one_mont;
        for (size_t s = 0; s < t; ++s) {
            const uint64_t qs = q[s];
            if (qs <= (1ULL << 28) || qs >= (1ULL << 51)) {
                throw std::invalid_argument("ExplicitCRT184 4-limb MAC requires 2^28 < q_s < 2^51");
            }
            two64_mod_q[s] = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) % qs);
            q28_barrett_M[s] = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 92) / qs);

            uint64_t Ms_mod_qs = 1ULL;
            Fp Ms_p_m = c.one_mont;
            for (size_t j = 0; j < t; ++j) {
                if (j == s) continue;
                Ms_mod_qs = bn128_cc::mulmod64(Ms_mod_qs, q[j] % qs, qs);
                Ms_p_m = bls12_184::fp_mul(c, Ms_p_m, bls12_184::fp_from_u64(c, q[j]));
            }
            inv_Ms[s] = bn128_cc::invmod64(Ms_mod_qs, qs);
            inv_Ms_ws[s] = bn128_cc::shoup_precomp_fast64(inv_Ms[s], qs);
            Ms_mod_p_m[s] = bls12_184::fp_mul(c, Ms_p_m, scale_m);
            q_prod_m = bls12_184::fp_mul(c, q_prod_m, bls12_184::fp_from_u64(c, qs));
        }
        const Fp Q_std = bls12_184::fp_from_mont(c, bls12_184::fp_mul(c, q_prod_m, scale_m));
        k_Q_mod_p[0] = bls12_184::fp_zero();
        for (size_t k = 1; k <= t; ++k) {
            k_Q_mod_p[k] = bls12_184::fp_add_mod(c.p, k_Q_mod_p[k - 1], Q_std);
        }
    }

    inline uint32_t q28_quot(size_t s, uint64_t y_s) const noexcept {
        uint64_t t = static_cast<uint64_t>(
            (static_cast<unsigned __int128>(y_s) * q28_barrett_M[s]) >> 64);
        if (static_cast<unsigned __int128>(t + 1ULL) * q[s] <=
            (static_cast<unsigned __int128>(y_s) << 28)) {
            ++t;
        }
        return static_cast<uint32_t>(t);
    }

    // Reconstruct canonical F_p value from t residues in [0, q_s) via unreduced 4-limb integer MAC.
    inline Fp reconstruct(const uint64_t* res) const noexcept {
        uint64_t acc[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        uint64_t acc_k = 0ULL;
        const size_t t = q.size();
        for (size_t s = 0; s < t; ++s) {
            const uint64_t qs = q[s];
            uint64_t r = res[s];
            if (r >= qs) r %= qs;
            uint64_t y = bn128_cc::shoup_mul_lazy_fast64(r, inv_Ms[s], inv_Ms_ws[s], qs);
            if (y >= qs) y -= qs;
            acc_k += static_cast<uint64_t>(q28_quot(s, y));
            if (y != 0ULL) {
                const Fp& w = Ms_mod_p_m[s];
                unsigned __int128 c = static_cast<unsigned __int128>(y) * w.v[0] + acc[0];
                acc[0] = static_cast<uint64_t>(c);
                c = static_cast<unsigned __int128>(y) * w.v[1] + acc[1] + (c >> 64);
                acc[1] = static_cast<uint64_t>(c);
                c = static_cast<unsigned __int128>(y) * w.v[2] + acc[2] + (c >> 64);
                acc[2] = static_cast<uint64_t>(c);
                acc[3] += static_cast<uint64_t>(c >> 64);
            }
        }
        Fp acc_fp = bls12_184::fp_mont_mul_raw(
            ctx->p, ctx->p_inv64, Fp{{acc[0], acc[1], acc[2]}}, bls12_184::fp_one_canon());
        if (acc[3] != 0ULL) {
            acc_fp = bls12_184::fp_add_mod(ctx->p, acc_fp, Fp{{acc[3], 0ULL, 0ULL}});
        }
        uint64_t K = (acc_k + (1ULL << 27)) >> 28;
        if (K > t) K = t;
        return bls12_184::fp_sub_mod(ctx->p, acc_fp, k_Q_mod_p[static_cast<size_t>(K)]);
    }
};

// ---------------- Kummer sigma^2-eigenbasis for bls12-184 (xi = 2 + i) ----------------
// Matches Fp12 = Fp6[w]/(w^2-v), Fp6 = Fp2[v]/(v^3-xi) => w^6 = xi:
//   c[0]=c0.c0, c[1]=c1.c0, c[2]=c0.c1, c[3]=c1.c1, c[4]=c0.c2, c[5]=c1.c2.
struct KummerEigen184 {
    const CurveParams* ctx = nullptr;
    Fp2 delta_pows[6]{};
    Fp gamma{};
    Fp cW3Fwd{};
    Fp cW3Inv{};
    Fp invD1[6]{};
    bool delta_im_zero[6]{};

    static KummerEigen184 make(const CurveParams& c) {
        KummerEigen184 k{};
        k.ctx = &c;
        // delta = xi^{(p-1)/6} == xi_p1_6[0] in bls12_184::CurveParams!
        const Fp2 delta = c.xi_p1_6[0];
        k.delta_pows[0] = bls12_184::fp2_one(c);
        for (int j = 1; j < 6; ++j) {
            k.delta_pows[j] = bls12_184::fp2_mul(c, k.delta_pows[j - 1], delta);
        }
        const Fp2 g2 = bls12_184::fp2_mul(c, delta, bls12_184::fp2_conj(c, delta));
        k.gamma = g2.c0;
        const Fp omega3 = bls12_184::fp_sqr(c, k.gamma);
        const Fp omega3_sq = bls12_184::fp_sqr(c, omega3);
        const Fp two_inv = bls12_184::fp_inv(c, bls12_184::fp_from_u64(c, 2ULL));
        k.cW3Fwd = bls12_184::fp_mul(c, bls12_184::fp_sub(c, omega3, omega3_sq), two_inv);
        k.cW3Inv = bls12_184::fp_neg(c, k.cW3Fwd);
        for (int j = 0; j < 6; ++j) {
            k.delta_im_zero[j] = bls12_184::fp_is_zero(k.delta_pows[j].c1);
            if (!k.delta_im_zero[j]) {
                k.invD1[j] = bls12_184::fp_inv(c, k.delta_pows[j].c1);
            } else {
                const Fp two_d0 = bls12_184::fp_dbl(c, k.delta_pows[j].c0);
                k.invD1[j] = bls12_184::fp_inv(c, two_d0);
            }
        }
        return k;
    }

    inline Fp fp_half(const Fp& a) const noexcept {
        Fp out = a;
        if (out.v[0] & 1ULL) {
            const uint64_t carry = bls12_184::detail::add3(out, ctx->p, out);
            out.v[0] = (out.v[0] >> 1) | (out.v[1] << 63);
            out.v[1] = (out.v[1] >> 1) | (out.v[2] << 63);
            out.v[2] = (out.v[2] >> 1) | (carry << 63);
        } else {
            out.v[0] = (out.v[0] >> 1) | (out.v[1] << 63);
            out.v[1] = (out.v[1] >> 1) | (out.v[2] << 63);
            out.v[2] = out.v[2] >> 1;
        }
        return out;
    }

    static inline void unpack_w6(const Fp12& X, Fp2 c[6]) noexcept {
        c[0] = X.c0.c0; c[1] = X.c1.c0;
        c[2] = X.c0.c1; c[3] = X.c1.c1;
        c[4] = X.c0.c2; c[5] = X.c1.c2;
    }

    inline void dft3W(const Fp& x0, const Fp& x1, const Fp& x2, bool use_fwd,
                      Fp& y0, Fp& y1, Fp& y2) const noexcept {
        const Fp s = bls12_184::fp_add(*ctx, x1, x2);
        const Fp d = bls12_184::fp_sub(*ctx, x1, x2);
        y0 = bls12_184::fp_add(*ctx, x0, s);
        const Fp re = bls12_184::fp_sub(*ctx, x0, fp_half(s));
        const Fp im = bls12_184::fp_mul(*ctx, d, use_fwd ? cW3Fwd : cW3Inv);
        y1 = bls12_184::fp_add(*ctx, re, im);
        y2 = bls12_184::fp_sub(*ctx, re, im);
    }

    inline void dft6W(const Fp v[6], bool is_inv, Fp out[6]) const noexcept {
        Fp F0[3], F1[3];
        dft3W(bls12_184::fp_add(*ctx, v[0], v[3]),
              bls12_184::fp_add(*ctx, v[4], v[1]),
              bls12_184::fp_add(*ctx, v[2], v[5]), !is_inv, F0[0], F0[1], F0[2]);
        dft3W(bls12_184::fp_sub(*ctx, v[0], v[3]),
              bls12_184::fp_sub(*ctx, v[4], v[1]),
              bls12_184::fp_sub(*ctx, v[2], v[5]), !is_inv, F1[0], F1[1], F1[2]);
        out[0] = F0[0]; out[1] = F1[1]; out[2] = F0[2];
        out[3] = F1[0]; out[4] = F0[1]; out[5] = F1[2];
    }

    static constexpr int FROB_ORD[12] = {0, 1, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3};

    inline void to_normal12(const Fp12& X, Fp out[12], bool keep_mont = false) const noexcept {
        Fp2 c[6];
        unpack_w6(X, c);
        Fp ce[6], co[6];
        for (int j = 0; j < 6; ++j) {
            if (!delta_im_zero[j]) {
                const Fp od = bls12_184::fp_mul(*ctx, c[j].c1, invD1[j]);
                ce[j] = bls12_184::fp_sub(*ctx, c[j].c0, bls12_184::fp_mul(*ctx, delta_pows[j].c0, od));
                co[j] = od;
            } else {
                ce[j] = fp_half(bls12_184::fp_add(*ctx, c[j].c0, c[j].c1));
                const Fp df = bls12_184::fp_sub(*ctx, c[j].c0, c[j].c1);
                co[j] = (j == 0) ? fp_half(df) : bls12_184::fp_mul(*ctx, df, invD1[j]);
            }
        }
        Fp E[6], O[6], raw[12];
        dft6W(ce, true, E);
        dft6W(co, true, O);
        for (int m = 0; m < 6; ++m) {
            raw[2 * m]     = keep_mont ? E[m] : bls12_184::fp_from_mont(*ctx, E[m]);
            raw[2 * m + 1] = keep_mont ? O[m] : bls12_184::fp_from_mont(*ctx, O[m]);
        }
        for (int s = 0; s < 12; ++s) out[s] = raw[FROB_ORD[s]];
    }

    inline void to_dual12(const Fp12& Z, Fp out[12], bool keep_mont = false) const noexcept {
        Fp2 c[6];
        unpack_w6(Z, c);
        Fp ve[6], vo[6];
        for (int j = 0; j < 6; ++j) {
            const Fp2 zM = (j == 0) ? c[0] : bls12_184::fp2_mul_xi(*ctx, c[6 - j]);
            if (!delta_im_zero[j]) {
                ve[j] = bls12_184::fp_dbl(*ctx, zM.c0);
                const Fp t = bls12_184::fp_sub(
                    *ctx,
                    bls12_184::fp_mul(*ctx, delta_pows[j].c0, zM.c0),
                    bls12_184::fp_mul(*ctx, delta_pows[j].c1, zM.c1));
                vo[j] = bls12_184::fp_dbl(*ctx, t);
            } else {
                const Fp df = bls12_184::fp_sub(*ctx, zM.c0, zM.c1);
                ve[j] = bls12_184::fp_dbl(*ctx, df);
                const Fp ro = bls12_184::fp_add(*ctx, zM.c0, zM.c1);
                const Fp rv = (j == 0) ? ro : bls12_184::fp_mul(*ctx, delta_pows[j].c0, ro);
                vo[j] = bls12_184::fp_dbl(*ctx, rv);
            }
        }
        Fp E[6], O[6], raw[12];
        dft6W(ve, false, E);
        dft6W(vo, false, O);
        for (int m = 0; m < 6; ++m) {
            raw[2 * m]     = keep_mont ? E[m] : bls12_184::fp_from_mont(*ctx, E[m]);
            raw[2 * m + 1] = keep_mont ? O[m] : bls12_184::fp_from_mont(*ctx, O[m]);
        }
        for (int s = 0; s < 12; ++s) out[s] = raw[FROB_ORD[s]];
    }

    Fp frob_trace_std(const Fp12& u) const noexcept {
        Fp acc = bls12_184::fp_zero();
        Fp12 cur = u;
        for (int i = 0; i < 12; ++i) {
            acc = bls12_184::fp_add(*ctx, acc, cur.c0.c0.c0);
            cur = bls12_184::fp12_frobenius_1(*ctx, cur);
        }
        return bls12_184::fp_from_mont(*ctx, acc);
    }
};

// ---------------- Tile Vertex, Evaluation & Blind Zig-Zag P_inf Solver ----------------
struct TileVertex184 {
    Fr coeff{};
    std::vector<std::vector<std::array<uint64_t, 12>>> per_prime;
};

struct SolveResult184 {
    bool found = false;
    Fr secret_a{};
    uint32_t tiles_evaluated = 0;
    uint32_t vertices_built = 0;
    uint64_t bsgs_checks = 0;
    uint64_t false_positives = 0;
    bool hit_zero_sentinel = false;
};

inline Fr fr_mul_std(const CurveParams& c, const Fr& a, const Fr& b) {
    return bls12_184::fr_mul_canon(c, a, b);
}

inline Fr fr_pow_u64(const CurveParams& c, const Fr& base_std, uint64_t e) {
    return bls12_184::fr_pow_u64_canon(c, base_std, e);
}

inline Fr fr_inv_std(const CurveParams& c, const Fr& a) {
    return bls12_184::fr_inv_canon(c, a);
}

inline Fr fr_sub_std(const CurveParams& c, const Fr& a, const Fr& b) {
    return bls12_184::fr_sub(c, a, b);
}

inline Fr fr_add_std(const CurveParams& c, const Fr& a, const Fr& b) {
    return bls12_184::fr_add(c, a, b);
}

inline Fr fr_neg_std(const CurveParams& c, const Fr& a) {
    return bls12_184::fr_neg(c, a);
}

inline Fr fr_from_fp_mod_r(const CurveParams& c, const Fp& x) {
    // x = x0 + x1*2^64 + x2*2^128 mod r
    const Fr t64 = bls12_184::fr_pow_u64_canon(c, Fr{{2ULL, 0ULL}}, 64ULL);
    const Fr t128 = fr_mul_std(c, t64, t64);
    const Fr r0 = bls12_184::fr_mod_r(c.r, Fr{{x.v[0], 0ULL}});
    const Fr r1 = fr_mul_std(c, bls12_184::fr_mod_r(c.r, Fr{{x.v[1], 0ULL}}), t64);
    const Fr r2 = fr_mul_std(c, bls12_184::fr_mod_r(c.r, Fr{{x.v[2], 0ULL}}), t128);
    return fr_add_std(c, fr_add_std(c, r0, r1), r2);
}

inline Fr fr_omega_for_d(const CurveParams& c, uint64_t d_ord) {
    // BLS12_184_OMEGA has exact order BLS12_184_D with omega^(D/12) == p mod r.
    if (d_ord == BLS12_184_CAND730_D) {
        return Fr{{BLS12_184_CAND730_OMEGA_LO, BLS12_184_CAND730_OMEGA_HI}};
    }
    if (BLS12_184_D % d_ord != 0ULL) {
        throw std::invalid_argument("d_ord does not divide BLS12_184_D");
    }
    const Fr omega_full{{BLS12_184_OMEGA_LO, BLS12_184_OMEGA_HI}};
    return fr_pow_u64(c, omega_full, BLS12_184_D / d_ord);
}

inline TileVertex184 build_vertex_184_comb(
    const CurveParams& c,
    const KummerEigen184& ke,
    const Fp& half_p,
    const std::vector<bn128_cc::PrimeCorrPlan>& prime_plans,
    const SignedComb184& comb,
    const Fr& omega,
    uint64_t n_orb,
    const Fr& coeff,
    bool is_row)
{
    TileVertex184 vtx{};
    vtx.coeff = coeff;
    const size_t t = prime_plans.size();
    vtx.per_prime.resize(t);
    for (size_t s = 0; s < t; ++s) vtx.per_prime[s].resize(static_cast<size_t>(n_orb));

    Fr wi = bls12_184::fr_one_canon();
    Fp coords[12];
    for (uint64_t i = 0; i < n_orb; ++i) {
        const Fr exp = fr_mul_std(c, wi, coeff);
        const Fp12 el = comb.eval(c, exp);
        if (is_row) ke.to_normal12(el, coords, /*keep_mont=*/true);
        else ke.to_dual12(el, coords, /*keep_mont=*/true);
        for (int u = 0; u < 12; ++u) {
            for (size_t s = 0; s < t; ++s) {
                vtx.per_prime[s][static_cast<size_t>(i)][u] =
                    fp_centered_mod_q(c, coords[u], half_p, prime_plans[s].q, prime_plans[s].two64_mod_q);
            }
        }
        wi = fr_mul_std(c, wi, omega);
    }
    return vtx;
}

inline TileVertex184 build_vertex_184(
    const CurveParams& c,
    const KummerEigen184& ke,
    const Fp& half_p,
    const std::vector<bn128_cc::PrimeCorrPlan>& prime_plans,
    const Fp12& base_el,
    const Fr& omega,
    uint64_t n_orb,
    const Fr& coeff,
    bool is_row)
{
    TileVertex184 vtx{};
    vtx.coeff = coeff;
    const size_t t = prime_plans.size();
    vtx.per_prime.resize(t);
    for (size_t s = 0; s < t; ++s) vtx.per_prime[s].resize(static_cast<size_t>(n_orb));

    Fr wi = bls12_184::fr_one_canon();
    Fp coords[12];
    for (uint64_t i = 0; i < n_orb; ++i) {
        const Fr exp = fr_mul_std(c, wi, coeff);
        const Fp12 el = bls12_184::fp12_pow_fr(c, base_el, exp);
        if (is_row) ke.to_normal12(el, coords, /*keep_mont=*/true);
        else ke.to_dual12(el, coords, /*keep_mont=*/true);
        for (int u = 0; u < 12; ++u) {
            for (size_t s = 0; s < t; ++s) {
                vtx.per_prime[s][static_cast<size_t>(i)][u] =
                    fp_centered_mod_q(c, coords[u], half_p, prime_plans[s].q, prime_plans[s].two64_mod_q);
            }
        }
        wi = fr_mul_std(c, wi, omega);
    }
    return vtx;
}

inline std::vector<Fp> evaluate_tile_fp184(
    const std::vector<bn128_cc::PrimeCorrPlan>& prime_plans,
    const ExplicitCRT184& crt,
    const TileVertex184& va,
    const TileVertex184& vb)
{
    const size_t t = prime_plans.size();
    const uint64_t d_ord = prime_plans[0].d_ord;
    std::vector<std::vector<uint64_t>> res_q(t);
    for (size_t s = 0; s < t; ++s) {
        prime_plans[s].eval_tile_mod_q(va.per_prime[s], vb.per_prime[s], res_q[s]);
    }
    std::vector<Fp> out(static_cast<size_t>(d_ord));
    uint64_t col[16];
    for (uint64_t j = 0; j < d_ord; ++j) {
        for (size_t s = 0; s < t; ++s) col[s] = res_q[s][static_cast<size_t>(j)];
        out[static_cast<size_t>(j)] = crt.reconstruct(col);
    }
    return out;
}

inline bool frob_check_candidate(const CurveParams& c, const Fp12& g, const Fp12& z, const Fr& cand_a) {
    return bls12_184::fp12_eq(bls12_184::fp12_pow_fr(c, g, cand_a), z);
}

inline SolveResult184 solve_bls12_184_cc_zigzag(
    const CurveParams& c,
    const KummerEigen184& ke,
    const bn128_cc::SplitPreset& preset,
    const std::vector<bn128_cc::PrimeSpec>& primes,
    const Fp12& g_base,
    const Fp12& z_target,
    const Fr& omega,
    const std::vector<Fr>& alphas,
    const std::vector<Fr>& betas,
    bool check_zero_sentinel = true)
{
    SolveResult184 res{};
    if (alphas.empty() || betas.empty()) return res;
    const uint64_t d_ord = preset.d_ord();
    const uint64_t n_orb = preset.n_orb();
    const Fp half_p = fp_half_p(c);

    std::vector<uint64_t> qs;
    std::vector<bn128_cc::PrimeCorrPlan> plans(primes.size());
    for (size_t s = 0; s < primes.size(); ++s) {
        qs.push_back(primes[s].q);
        plans[s].init(primes[s], preset);
    }
    ExplicitCRT184 crt;
    crt.init(c, qs, /*absorb_r_m_sq=*/true);

    SignedComb184 combG, combZ;
    combG.build(c, g_base, 10);
    combZ.build(c, z_target, 10);

    // Zero sentinel: F(1) = d mod p in canonical F_p
    const Fp zero_fp = bls12_184::fp_from_mont(c, bls12_184::fp_from_u64(c, d_ord));

    std::vector<TileVertex184> row_vtx, col_vtx;
    auto get_row = [&](size_t u) -> const TileVertex184& {
        while (row_vtx.size() <= u) {
            row_vtx.push_back(build_vertex_184_comb(c, ke, half_p, plans, combG, omega, n_orb, alphas[row_vtx.size()], true));
            res.vertices_built++;
        }
        return row_vtx[u];
    };
    auto get_col = [&](size_t v) -> const TileVertex184& {
        while (col_vtx.size() <= v) {
            col_vtx.push_back(build_vertex_184_comb(c, ke, half_p, plans, combZ, omega, n_orb, betas[col_vtx.size()], false));
            res.vertices_built++;
        }
        return col_vtx[v];
    };

    // Map hash -> (u, v, j) for collision lookup
    struct EntryRef { uint32_t u, v; uint64_t j; };
    std::unordered_map<uint64_t, std::vector<EntryRef>> table;
    table.reserve(static_cast<size_t>(d_ord) * 4);

    // Precompute only the 12 Frobenius orbit powers p^s = omega^{s*n_orb} AND cached omega^j table
    // so zero-sentinel and hash-collision checks do O(1) lookups without repeated fr_pow_u64 calls.
    std::array<Fr, 12> frob_pows{};
    frob_pows[0] = bls12_184::fr_one_canon();
    const Fr p_step = fr_pow_u64(c, omega, n_orb);
    for (size_t s = 1; s < 12; ++s) frob_pows[s] = fr_mul_std(c, frob_pows[s - 1], p_step);

    std::vector<Fr> omega_pows(static_cast<size_t>(d_ord));
    omega_pows[0] = bls12_184::fr_one_canon();
    for (uint64_t j = 1; j < d_ord; ++j) {
        omega_pows[static_cast<size_t>(j)] = fr_mul_std(c, omega_pows[static_cast<size_t>(j - 1)], omega);
    }

    const size_t n_tiles_max = std::min(alphas.size(), betas.size());
    for (size_t diag = 0; diag < alphas.size() + betas.size() - 1 && diag < 2 * n_tiles_max; ++diag) {
        const size_t u_lo = diag >= betas.size() ? diag - betas.size() + 1 : 0;
        const size_t u_hi = std::min(diag + 1, alphas.size());
        for (size_t u = u_lo; u < u_hi; ++u) {
            const size_t v = diag - u;
            const auto& va = get_row(u);
            const auto& vb = get_col(v);
            const auto vals = evaluate_tile_fp184(plans, crt, va, vb);
            res.tiles_evaluated++;
            for (uint64_t j = 0; j < d_ord; ++j) {
                const Fr& omega_j = omega_pows[static_cast<size_t>(j)];
                const Fp val = vals[static_cast<size_t>(j)];
                if (check_zero_sentinel && bls12_184::fp_eq(val, zero_fp)) {
                    // alpha[u] + beta[v] * omega^j * a == 0 mod r  =>  a = -alpha / (beta * omega^j)
                    const Fr denom = fr_mul_std(c, vb.coeff, omega_j);
                    if (!bls12_184::fr_is_zero(denom)) {
                        const Fr neg_a = fr_neg_std(c, va.coeff);
                        const Fr cand = fr_mul_std(c, neg_a, fr_inv_std(c, denom));
                        res.bsgs_checks++;
                        if (frob_check_candidate(c, g_base, z_target, cand)) {
                            res.found = true;
                            res.secret_a = cand;
                            res.hit_zero_sentinel = true;
                            return res;
                        }
                        res.false_positives++;
                    }
                }
                const uint64_t h = hash_fp184_64(val);
                auto it = table.find(h);
                if (it != table.end()) {
                    const Fr t1 = fr_mul_std(c, vb.coeff, omega_j);
                    for (const auto& ref : it->second) {
                        // Candidate collision: alpha[u] + beta[v]*omega^j*a vs alpha[ref.u] + beta[ref.v]*omega^{ref.j}*a
                        // Check all Frobenius orbit shifts s = 0..11:
                        //   alphas[ref.u] + t2*a == omega^{s*n_orb} * (va.coeff + t1*a) (mod r).
                        const Fr t2 = fr_mul_std(c, betas[ref.v], omega_pows[static_cast<size_t>(ref.j)]);
                        for (uint64_t s = 0; s < 12ULL; ++s) {
                            const Fr ps = frob_pows[static_cast<size_t>(s)];
                            const Fr d_alpha = fr_sub_std(c, alphas[ref.u], fr_mul_std(c, ps, va.coeff));
                            const Fr denom = fr_sub_std(c, fr_mul_std(c, ps, t1), t2);
                            if (bls12_184::fr_is_zero(denom)) continue;
                            const Fr cand = fr_mul_std(c, d_alpha, fr_inv_std(c, denom));
                            res.bsgs_checks++;
                            if (frob_check_candidate(c, g_base, z_target, cand)) {
                                res.found = true;
                                res.secret_a = cand;
                                return res;
                            }
                            res.false_positives++;
                        }
                    }
                }
                table[h].push_back(EntryRef{static_cast<uint32_t>(u), static_cast<uint32_t>(v), j});
            }
        }
    }
    return res;
}

inline bn128_cc::ZigZagExpectation compute_zigzag_expectation_184(
    uint64_t d_ord, const Fr& r_val, uint32_t M0)
{
    return bn128_cc::compute_zigzag_expectation(
        d_ord, bn128_cc::U128{r_val.v[0], r_val.v[1]}, M0);
}

inline void print_bls12_184_plan() {
    const double d = static_cast<double>(BLS12_184_D);
    const double prime50_tb = d * 6.25 / 1e12;
    const double gcs87_tb = d * (87.0 / 8.0) / 1e12;
    const double froz10_tb = d * 10.0 / 1e12;
    const double d730 = static_cast<double>(BLS12_184_CAND730_D);
    const double p50_730_tb = d730 * 6.25 / 1e12;
    const double froz10_730_tb = d730 * 10.08 / 1e12; // conservative estimate (actual FZ13: 10 B/rec + 64 KiB/shard)
    printf("=== bls12-184 Cyclic-Correlation Blueprint ===\n");
    printf("p = 184b, r = 124b (log2(p)/log2(r) = 1.4872 > 4/3 => L = 1)\n");
    printf("\n[1] Deterministic Preset: BLS12_184_756G_P24 (9x50b CPU / 7x62b GPU)\n");
    printf("  d = %llu (2^%.3f) = 12 * %llu * %llu * %llu (kappa = 1, P = 2^%d)\n",
           (unsigned long long)BLS12_184_D, std::log2(d),
           (unsigned long long)BLS12_184_N1, (unsigned long long)BLS12_184_N2,
           (unsigned long long)BLS12_184_N3, BLS12_184_LOG2_P);
    printf("  omega (w^(d/12) == p mod r): 0x%016llx%016llx\n",
           (unsigned long long)BLS12_184_OMEGA_HI, (unsigned long long)BLS12_184_OMEGA_LO);
    printf("  Determinant bound: d * (p - 1)^2 < 2^406.46\n");
    printf("  CPU CRT: 9 x <2^50 Harvey-lazy (log2 prod = 449.95 > 406.46, 4q < 2^52)\n");
    printf("  GPU CRT: 7 x <2^62 REG-256      (log2 prod = 434.00 > 406.46, 896 MiB VRAM @ P=2^24)\n");
    printf("  1 prime (50b packed): %.2f TB | 1 vertex (9p): %.2f TB | FrozenShard10: %.2f TB | GCS-87b: %.2f TB\n",
           prime50_tb, 9.0 * prime50_tb, froz10_tb, gcs87_tb);
    printf("\n[2] L3-Resident Hoeffding Preset: CAND_730B_P20 (8x50b CPU, 16 MiB A+B L3 pair!)\n");
    printf("  d = %llu (2^%.3f) = 12 * %llu (13*37) * %llu (7*37) * %llu (P = 2^%d)\n",
           (unsigned long long)BLS12_184_CAND730_D, std::log2(d730),
           (unsigned long long)BLS12_184_CAND730_N1A, (unsigned long long)BLS12_184_CAND730_N1B,
           (unsigned long long)BLS12_184_CAND730_N2, BLS12_184_CAND730_LOG2_P);
    printf("  omega: 0x%016llx%016llx\n",
           (unsigned long long)BLS12_184_CAND730_OMEGA_HI, (unsigned long long)BLS12_184_CAND730_OMEGA_LO);
    printf("  CPU CRT: 8 x <2^50 Hoeffding (log2 prod = 399.53 vs RMS 383.13 => 2^15.40 = 43,336 sigma)\n");
    printf("  1 prime (50b packed): %.2f TB | 1 vertex (8p): %.2f TB | 2-vtx Zig-Zag: %.2f TB\n",
           p50_730_tb, 8.0 * p50_730_tb, 16.0 * p50_730_tb);
    printf("  FZ13 FrozenShard10 (64 KiB coarse_sum[8192]): %.2f TB/tile (conservative)\n", froz10_730_tb);
    printf("  - Azure L160iaos_v5 (138.2 TB NVMe, b=28 384 GiB comb, M0=8, 134.0 TB peak): @hellkama_eu #3637 6.46h/$34.63 (3 tiles)\n");
    printf("  - AWS i7ie.48xlarge (120.0 TB NVMe, b=27 comb): @odin_free #4267 16h25m (Day3)\n");
    printf("  - §7 headroom vs frozen v1 (~114 -> ~54-61 min/tile, 1.9-2.1x):\n");
    printf("      * Separate conv_p{s}.bin + immediate unlink (avoids ~29%% same-inode O_DIRECT stall at M0=7)\n");
    printf("      * L2-tile 259-way DRAM transpose & 46,176-way Phase 1/3+4 pack/unpack\n");
    printf("      * Replicate signed comb per vNUMA node & keep 60/20 Scan+P1 overlap on m >= 7\n");
    printf("Note: on RTX 5090, bls12_184_cc_gpu P=2^24 = 2.63 ms/conv (19.2 G elem/s, ~140x faster/elem than legacy CPU NTT).\n");
}

} // namespace bls12_184_cc
