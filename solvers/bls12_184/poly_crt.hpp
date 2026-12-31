#pragma once

#include "fp184.hpp"
#include "ntt62.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace bls12_184 {

// -----------------------------------------------------------------------------
// Runtime CRTContext (Initialized from Any CurveParams satisfying d*(p-1)^2 < (15/16)*Q ~= 2^405.9;
// for d <= 2^35, p < 2^185.4. fp_mont_mul_raw supports p < 2^191.)
// -----------------------------------------------------------------------------

struct CRTContext {
    CurveParams curve{};
    Fp p{};
    uint64_t p_inv64 = 0;

    std::array<PrimeContext, NUM_NTT_PRIMES> prime_ctxs{};
    std::array<uint64_t, NUM_NTT_PRIMES> prime_r3{};  // 2^192 mod q_i

    // Explicit CRT constants
    std::array<uint64_t, NUM_NTT_PRIMES> inv_Qi_mod_qi{};
    std::array<uint64_t, NUM_NTT_PRIMES> inv_Qi_mod_qi_mont{};
    std::array<uint64_t, NUM_NTT_PRIMES> q28_barrett_M{};  // floor(2^92 / q_i)
    std::array<Fp, NUM_NTT_PRIMES> Qi_mod_p{};             // canonical [0, p)
    std::array<Fp, NUM_NTT_PRIMES> Qi_mod_p_mont{};        // Montgomery [0, p)
    Fp Q_mod_p{};                                          // canonical [0, p)
    std::array<Fp, NUM_NTT_PRIMES> k_Q_mod_p{};            // (k * Q) mod p for k = 0..6

    // Garner constants
    std::array<uint64_t, NUM_NTT_PRIMES> garner_inv_Pi{};  // (prod_{j < i} q_j)^{-1} mod q_i

    CRTContext() = default;

    explicit CRTContext(const CurveParams& cp) {
        init(cp);
    }

    void init(const CurveParams& cp) {
        curve = cp;
        p = cp.p;
        p_inv64 = cp.p_inv64;

        for (size_t i = 0; i < NUM_NTT_PRIMES; ++i) {
            prime_ctxs[i] = PrimeContext(i);
            const NTTPrime& qi = prime_ctxs[i].prime;
            prime_r3[i] = mont_mul(qi.r2, qi.r2, qi);
            q28_barrett_M[i] = static_cast<uint64_t>((static_cast<__uint128_t>(1) << 92) / qi.q);
        }

        // Compute Q_i^{-1} mod q_i and Q_i mod p
        for (size_t i = 0; i < NUM_NTT_PRIMES; ++i) {
            const NTTPrime& qi = prime_ctxs[i].prime;
            uint64_t qi_prod = 1ULL;
            Fp qi_fp = fp_one_canon();
            for (size_t j = 0; j < NUM_NTT_PRIMES; ++j) {
                if (j == i) continue;
                const uint64_t qj = NTT_PRIMES[j].q;
                qi_prod = static_cast<uint64_t>(
                    (static_cast<__uint128_t>(qi_prod) * (qj % qi.q)) % qi.q);
                Fp qj_fp = fp_mod_p(p, Fp{{qj, 0ULL, 0ULL}});
                qi_fp = fp_mul_canon(curve, qi_fp, qj_fp);
            }
            inv_Qi_mod_qi[i] = inv_mod(qi_prod, qi);
            inv_Qi_mod_qi_mont[i] = to_mont(inv_Qi_mod_qi[i], qi);
            Qi_mod_p[i] = qi_fp;
            Qi_mod_p_mont[i] = fp_to_mont(curve, qi_fp);
        }

        // Q mod p = (Q_0 * q_0) mod p
        Q_mod_p = fp_mul_canon(curve, Qi_mod_p[0], fp_mod_p(p, Fp{{NTT_PRIMES[0].q, 0ULL, 0ULL}}));
        k_Q_mod_p[0] = fp_zero();
        for (size_t k = 1; k < NUM_NTT_PRIMES; ++k) {
            k_Q_mod_p[k] = fp_add_mod(p, k_Q_mod_p[k - 1], Q_mod_p);
        }

        // Garner constants: P_i^{-1} mod q_i where P_i = prod_{j < i} q_j
        for (size_t i = 0; i < NUM_NTT_PRIMES; ++i) {
            const NTTPrime& qi = prime_ctxs[i].prime;
            uint64_t pi_mod_qi = 1ULL;
            for (size_t j = 0; j < i; ++j) {
                pi_mod_qi = static_cast<uint64_t>(
                    (static_cast<__uint128_t>(pi_mod_qi) * (NTT_PRIMES[j].q % qi.q)) % qi.q);
            }
            garner_inv_Pi[i] = inv_mod(pi_mod_qi, qi);
        }
    }

    // Exact floor((y_i * 2^28) / q_i) for 0 <= y_i < q_i without 128-bit division.
    inline uint32_t q28_quot(size_t prime_idx, uint64_t y_i) const {
        uint64_t t = static_cast<uint64_t>(
            (static_cast<__uint128_t>(y_i) * q28_barrett_M[prime_idx]) >> 64);
        if (static_cast<__uint128_t>(t + 1ULL) * NTT_PRIMES[prime_idx].q <=
            (static_cast<__uint128_t>(y_i) << 28)) {
            ++t;
        }
        return static_cast<uint32_t>(t);
    }

    inline Fp u64_to_fp(uint64_t x) const {
        Fp f{{x, 0ULL, 0ULL}};
        return fp_lt(f, p) ? f : fp_mod_p(p, f);
    }
};

// -----------------------------------------------------------------------------
// Fast Branchless Reduction a mod q_i for Canonical Fp < 2^{192}
// -----------------------------------------------------------------------------

// Requires each q_i close to 2^58 so that ((2^58 - q_i) * 63) < q_i, giving a_i < 2*q_i
// (enforced by verify_prime_constants in ntt62.hpp).
inline uint64_t fp_mod_qi(const Fp& a, const NTTPrime& q, uint64_t r3) {
    const uint64_t a0 = a.v[0] - (a.v[0] >> 58) * q.q;
    const uint64_t a1 = a.v[1] - (a.v[1] >> 58) * q.q;
    const uint64_t a2 = a.v[2] - (a.v[2] >> 58) * q.q;
    const uint64_t t1 = mont_mul_lazy(a1, q.r2, q);
    const uint64_t t2 = mont_mul_lazy(a2, r3, q);
    const uint64_t s = mont_add_lazy(a0, mont_add_lazy(t1, t2, q), q);
    return reduce1q(s, q);
}

// -----------------------------------------------------------------------------
// Explicit CRT & 7-Limb Exact Garner Reconstruction mod p
// -----------------------------------------------------------------------------

inline Fp explicit_crt_to_fp(const CRTContext& crt, const uint64_t r[NUM_NTT_PRIMES]) {
    // Unreduced (N+1)=4-limb integer MAC: sum_{i=0}^6 y_i * (Q_i * 2^192 mod p) < 7 * 2^249 < 2^252 < 2^256.
    // Reduces to canonical F_p with a single fp_mont_mul_raw instead of 7.
    uint64_t acc[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    uint32_t acc_k = 0;
    for (size_t i = 0; i < NUM_NTT_PRIMES; ++i) {
        const NTTPrime& qi = crt.prime_ctxs[i].prime;
        const uint64_t y_i = mont_mul(r[i], crt.inv_Qi_mod_qi_mont[i], qi);
        acc_k += crt.q28_quot(i, y_i);
        if (y_i != 0ULL) {
            const Fp& qm = crt.Qi_mod_p_mont[i];
            __uint128_t c = static_cast<__uint128_t>(y_i) * qm.v[0] + acc[0];
            acc[0] = static_cast<uint64_t>(c);
            c = static_cast<__uint128_t>(y_i) * qm.v[1] + acc[1] + (c >> 64);
            acc[1] = static_cast<uint64_t>(c);
            c = static_cast<__uint128_t>(y_i) * qm.v[2] + acc[2] + (c >> 64);
            acc[2] = static_cast<uint64_t>(c);
            acc[3] += static_cast<uint64_t>(c >> 64);
        }
    }
    Fp acc_fp = fp_mont_mul_raw(crt.p, crt.p_inv64, Fp{{acc[0], acc[1], acc[2]}}, fp_one_canon());
    if (acc[3] != 0ULL) {
        acc_fp = fp_add_mod(crt.p, acc_fp, crt.u64_to_fp(acc[3]));
    }
    uint32_t K = (acc_k + (1u << 24)) >> 28;
    if (K >= NUM_NTT_PRIMES) K = static_cast<uint32_t>(NUM_NTT_PRIMES - 1);
    return fp_sub_mod(crt.p, acc_fp, crt.k_Q_mod_p[K]);
}

inline void garner_to_u448(const CRTContext& crt, const uint64_t r[NUM_NTT_PRIMES], uint64_t out[7]) {
    uint64_t v[NUM_NTT_PRIMES]{};
    for (size_t i = 0; i < NUM_NTT_PRIMES; ++i) {
        const uint64_t qi = NTT_PRIMES[i].q;
        uint64_t acc = 0ULL;
        for (size_t j = i; j > 0; --j) {
            const uint64_t qjm1_mod_qi = NTT_PRIMES[j - 1].q % qi;
            __uint128_t prod = static_cast<__uint128_t>(acc) * qjm1_mod_qi + v[j - 1];
            acc = static_cast<uint64_t>(prod % qi);
        }
        const uint64_t ri = r[i] % qi;
        const uint64_t diff = (ri >= acc) ? (ri - acc) : (ri + qi - acc);
        v[i] = static_cast<uint64_t>(
            (static_cast<__uint128_t>(diff) * crt.garner_inv_Pi[i]) % qi);
    }

    std::fill(out, out + 7, 0ULL);
    out[0] = v[NUM_NTT_PRIMES - 1];
    for (size_t i = NUM_NTT_PRIMES - 1; i > 0; --i) {
        const uint64_t qm = NTT_PRIMES[i - 1].q;
        __uint128_t carry = v[i - 1];
        for (size_t l = 0; l < 7; ++l) {
            __uint128_t cur = static_cast<__uint128_t>(out[l]) * qm + carry;
            out[l] = static_cast<uint64_t>(cur);
            carry = cur >> 64;
        }
    }
}

inline Fp garner_to_fp(const CRTContext& crt, const uint64_t r[NUM_NTT_PRIMES]) {
    uint64_t x[7];
    garner_to_u448(crt, r, x);

    // Exact bit-by-bit modular reduction of 448-bit integer x mod p
    Fp rem = fp_zero();
    for (int bit = 447; bit >= 0; --bit) {
        uint64_t carry = detail::shl1_3(rem);
        rem.v[0] |= (x[bit >> 6] >> (bit & 63)) & 1ULL;
        if (carry != 0ULL || !fp_lt(rem, crt.p)) {
            detail::sub3(rem, crt.p, rem);
        }
    }
    return rem;
}

// -----------------------------------------------------------------------------
// Polynomial Utilities & Schoolbook Multiplication in Fp[X] (Canonical [0, p))
// -----------------------------------------------------------------------------

inline size_t next_pow2(size_t n) {
    if (n <= 1) return 1;
    size_t p2 = 1;
    while (p2 < n) {
        p2 <<= 1;
    }
    return p2;
}

inline void poly_trim(std::vector<Fp>& a) {
    while (!a.empty() && fp_is_zero(a.back())) {
        a.pop_back();
    }
}

inline std::vector<Fp> poly_add(const CurveParams& ctx, const std::vector<Fp>& a, const std::vector<Fp>& b) {
    const size_t n = std::max(a.size(), b.size());
    std::vector<Fp> out(n);
    for (size_t i = 0; i < n; ++i) {
        const Fp ai = (i < a.size()) ? a[i] : fp_zero();
        const Fp bi = (i < b.size()) ? b[i] : fp_zero();
        out[i] = fp_add_mod(ctx.p, ai, bi);
    }
    return out;
}

inline std::vector<Fp> poly_sub(const CurveParams& ctx, const std::vector<Fp>& a, const std::vector<Fp>& b) {
    const size_t n = std::max(a.size(), b.size());
    std::vector<Fp> out(n);
    for (size_t i = 0; i < n; ++i) {
        const Fp ai = (i < a.size()) ? a[i] : fp_zero();
        const Fp bi = (i < b.size()) ? b[i] : fp_zero();
        out[i] = fp_sub_mod(ctx.p, ai, bi);
    }
    return out;
}

// Adds (a * b)[0 .. out_len - 1] into canonical out[0 .. out_len - 1].
inline void poly_mul_schoolbook_add(
    const CurveParams& ctx,
    const Fp* a, size_t na,
    const Fp* b, size_t nb,
    Fp* out, size_t out_len) {
    if (na == 0 || nb == 0 || out_len == 0) return;

    const size_t na_eff = std::min(na, out_len);
    const size_t nb_eff = std::min(nb, out_len);
    const size_t copy_len = std::min(na_eff + nb_eff - 1, out_len);

    // Ensure `shorter` is at most nb_eff
    if (na_eff > nb_eff) {
        std::swap(a, b);
        std::swap(na, nb);
    }
    const size_t ns = std::min(na, out_len);
    const size_t nl = std::min(nb, out_len);

    std::vector<Fp> am(ns);
    for (size_t i = 0; i < ns; ++i) {
        am[i] = fp_to_mont(ctx, a[i]);
    }
    std::vector<Fp> bm(nl);
    for (size_t j = 0; j < nl; ++j) {
        bm[j] = fp_to_mont(ctx, b[j]);
    }

    for (size_t k = 0; k < copy_len; ++k) {
        const size_t i_min = (k >= nl) ? (k - nl + 1) : 0;
        const size_t i_max = std::min(k, ns - 1);
        Fp acc_m = fp_zero();
        for (size_t i = i_min; i <= i_max; ++i) {
            acc_m = fp_add(ctx, acc_m, fp_mul(ctx, am[i], bm[k - i]));
        }
        out[k] = fp_add_mod(ctx.p, out[k], fp_from_mont(ctx, acc_m));
    }
}

// Adds cyclic product ((a * b) mod (X^K - 1))[0 .. K - 1] into canonical out[0 .. K - 1].
inline void poly_mul_schoolbook_cyclic_add(
    const CurveParams& ctx,
    const Fp* a, size_t na,
    const Fp* b, size_t nb,
    size_t K,
    Fp* out) {
    if (na == 0 || nb == 0 || K == 0) return;
    std::vector<Fp> am(na);
    for (size_t i = 0; i < na; ++i) am[i] = fp_to_mont(ctx, a[i]);
    std::vector<Fp> bm(nb);
    for (size_t j = 0; j < nb; ++j) bm[j] = fp_to_mont(ctx, b[j]);
    std::vector<Fp> acc(K, fp_zero());
    for (size_t i = 0; i < na; ++i) {
        for (size_t j = 0; j < nb; ++j) {
            const size_t idx = (i + j) % K;
            acc[idx] = fp_add(ctx, acc[idx], fp_mul(ctx, am[i], bm[j]));
        }
    }
    for (size_t k = 0; k < K; ++k) {
        out[k] = fp_add_mod(ctx.p, out[k], fp_from_mont(ctx, acc[k]));
    }
}

// -----------------------------------------------------------------------------
// One-Prime-at-a-Time CRT-NTT Polynomial Multiplication
// -----------------------------------------------------------------------------

struct PolyMulScratch {
    std::vector<uint64_t> buf0;
    std::vector<uint64_t> buf1;
    std::vector<uint64_t> buf2;
    std::vector<uint64_t> buf3;
    std::vector<uint32_t> acc_k;
    std::vector<uint64_t> acc4;
    std::vector<uint32_t> acc_k2;
    std::vector<uint64_t> acc4_2;

    void ensure(size_t ntt_len, size_t acc_len) {
        if (buf0.size() < ntt_len) buf0.resize(ntt_len);
        if (buf1.size() < ntt_len) buf1.resize(ntt_len);
        if (acc_k.size() < acc_len) acc_k.resize(acc_len);
        if (acc4.size() < acc_len * 4u) acc4.resize(acc_len * 4u);
    }

    void ensure_merge(size_t ntt_len, size_t acc_len) {
        ensure(ntt_len, acc_len);
        if (buf2.size() < ntt_len) buf2.resize(ntt_len);
        if (buf3.size() < ntt_len) buf3.resize(ntt_len);
        if (acc_k2.size() < acc_len) acc_k2.resize(acc_len);
        if (acc4_2.size() < acc_len * 4u) acc4_2.resize(acc_len * 4u);
    }

    void release() {
        std::vector<uint64_t>().swap(buf0);
        std::vector<uint64_t>().swap(buf1);
        std::vector<uint64_t>().swap(buf2);
        std::vector<uint64_t>().swap(buf3);
        std::vector<uint32_t>().swap(acc_k);
        std::vector<uint64_t>().swap(acc4);
        std::vector<uint32_t>().swap(acc_k2);
        std::vector<uint64_t>().swap(acc4_2);
    }
};

// Core one-prime-at-a-time CRT-NTT accumulation:
// If cyclic == false: adds (a * b)[0 .. min(na_eff+nb_eff-1, out_len) - 1] to out[0 .. out_len - 1].
// If cyclic == true:  K must be a power of 2 >= max(na, nb) (or handles arbitrary na, nb mod X^K - 1),
//                     adds ((a * b) mod (X^K - 1))[0 .. out_len - 1] to out[0 .. out_len - 1].
namespace detail {

inline void explicit_crt_accum_step(
    const CRTContext& crt,
    uint64_t y_i,
    const Fp& qi_p_mont,
    uint64_t acc[4],
    uint32_t& acc_k,
    uint32_t q28,
    bool is_first,
    bool is_last,
    Fp& out_fp,
    bool add_to_out) {
    uint64_t a0 = is_first ? 0ULL : acc[0];
    uint64_t a1 = is_first ? 0ULL : acc[1];
    uint64_t a2 = is_first ? 0ULL : acc[2];
    uint64_t a3 = is_first ? 0ULL : acc[3];
    if (y_i != 0ULL) {
        __uint128_t c = static_cast<__uint128_t>(y_i) * qi_p_mont.v[0] + a0;
        a0 = static_cast<uint64_t>(c);
        c = static_cast<__uint128_t>(y_i) * qi_p_mont.v[1] + a1 + (c >> 64);
        a1 = static_cast<uint64_t>(c);
        c = static_cast<__uint128_t>(y_i) * qi_p_mont.v[2] + a2 + (c >> 64);
        a2 = static_cast<uint64_t>(c);
        a3 += static_cast<uint64_t>(c >> 64);
    }
    const uint32_t ak_val = (is_first ? 0u : acc_k) + q28;
    if (!is_last) {
        acc[0] = a0;
        acc[1] = a1;
        acc[2] = a2;
        acc[3] = a3;
        acc_k = ak_val;
    } else {
        Fp acc_fp = fp_mont_mul_raw(crt.p, crt.p_inv64, Fp{{a0, a1, a2}}, fp_one_canon());
        if (a3 != 0ULL) {
            acc_fp = fp_add_mod(crt.p, acc_fp, crt.u64_to_fp(a3));
        }
        uint32_t K_crt = (ak_val + (1u << 24)) >> 28;
        if (K_crt >= NUM_NTT_PRIMES) {
            K_crt = static_cast<uint32_t>(NUM_NTT_PRIMES - 1);
        }
        acc_fp = fp_sub_mod(crt.p, acc_fp, crt.k_Q_mod_p[K_crt]);
        out_fp = add_to_out ? fp_add_mod(crt.p, out_fp, acc_fp) : acc_fp;
    }
}

inline void poly_mul_crt_core(
    const CRTContext& crt,
    const Fp* a, size_t na,
    const Fp* b, size_t nb,
    Fp* out, size_t out_len,
    bool cyclic,
    size_t cyclic_K,
    PolyMulScratch& scratch,
    unsigned threads) {
    if (na == 0 || nb == 0 || out_len == 0) return;

    if (!cyclic) {
        const size_t na_eff = std::min(na, out_len);
        const size_t nb_eff = std::min(nb, out_len);
        if (std::min(na_eff, nb_eff) <= 48) {
            poly_mul_schoolbook_add(crt.curve, a, na_eff, b, nb_eff, out, out_len);
            return;
        }
        const size_t prod_len = na_eff + nb_eff - 1;
        const size_t copy_len = std::min(prod_len, out_len);
        const size_t K = next_pow2(prod_len);

        scratch.ensure(K, copy_len);

        uint64_t* b0 = scratch.buf0.data();
        uint64_t* b1 = scratch.buf1.data();
        uint32_t* ak = scratch.acc_k.data();
        uint64_t* acc4 = scratch.acc4.data();

        for (size_t pi = 0; pi < NUM_NTT_PRIMES; ++pi) {
            const PrimeContext& pctx = crt.prime_ctxs[pi];
            const NTTPrime& q = pctx.prime;
            const uint64_t r3 = crt.prime_r3[pi];
            const uint64_t inv_qi_mont = crt.inv_Qi_mod_qi_mont[pi];
            const Fp qi_p_mont = crt.Qi_mod_p_mont[pi];
            const bool is_first = (pi == 0);
            const bool is_last = (pi + 1 == NUM_NTT_PRIMES);

            parallel_for(K, threads, [&](size_t begin, size_t end, size_t) {
                for (size_t j = begin; j < end; ++j) {
                    b0[j] = (j < na_eff) ? fp_mod_qi(a[j], q, r3) : 0ULL;
                    b1[j] = (j < nb_eff) ? fp_mod_qi(b[j], q, r3) : 0ULL;
                }
            });

            ntt_convolve_inplace(b0, b1, K, pctx, threads, /*mont_io=*/false);

            parallel_for(copy_len, threads, [&](size_t begin, size_t end, size_t) {
                for (size_t idx = begin; idx < end; ++idx) {
                    const uint64_t y_i = mont_mul(b0[idx], inv_qi_mont, q);
                    explicit_crt_accum_step(
                        crt, y_i, qi_p_mont, acc4 + idx * 4u, ak[idx],
                        crt.q28_quot(pi, y_i), is_first, is_last, out[idx], /*add_to_out=*/true);
                }
            });
        }
    } else {
        // Cyclic convolution mod (X^K - 1), K is a power of 2
        const size_t K = cyclic_K;
        if (K == 0 || (K & (K - 1)) != 0) {
            throw std::invalid_argument("cyclic_K must be a power of 2");
        }
        const size_t copy_len = std::min(K, out_len);
        if (std::min(na, nb) <= 48 && copy_len == K) {
            poly_mul_schoolbook_cyclic_add(crt.curve, a, na, b, nb, K, out);
            return;
        }

        scratch.ensure(K, copy_len);

        uint64_t* b0 = scratch.buf0.data();
        uint64_t* b1 = scratch.buf1.data();
        uint32_t* ak = scratch.acc_k.data();
        uint64_t* acc4 = scratch.acc4.data();

        for (size_t pi = 0; pi < NUM_NTT_PRIMES; ++pi) {
            const PrimeContext& pctx = crt.prime_ctxs[pi];
            const NTTPrime& q = pctx.prime;
            const uint64_t r3 = crt.prime_r3[pi];
            const uint64_t inv_qi_mont = crt.inv_Qi_mod_qi_mont[pi];
            const Fp qi_p_mont = crt.Qi_mod_p_mont[pi];
            const bool is_first = (pi == 0);
            const bool is_last = (pi + 1 == NUM_NTT_PRIMES);

            parallel_for(K, threads, [&](size_t begin, size_t end, size_t) {
                for (size_t j = begin; j < end; ++j) {
                    b0[j] = (j < na) ? fp_mod_qi(a[j], q, r3) : 0ULL;
                    b1[j] = (j < nb) ? fp_mod_qi(b[j], q, r3) : 0ULL;
                }
            });
            // Fold any tail >= K if na > K or nb > K
            for (size_t j = K; j < na; ++j) {
                b0[j & (K - 1)] = mont_add(b0[j & (K - 1)], fp_mod_qi(a[j], q, r3), q);
            }
            for (size_t j = K; j < nb; ++j) {
                b1[j & (K - 1)] = mont_add(b1[j & (K - 1)], fp_mod_qi(b[j], q, r3), q);
            }

            ntt_convolve_inplace(b0, b1, K, pctx, threads, /*mont_io=*/false);

            parallel_for(copy_len, threads, [&](size_t begin, size_t end, size_t) {
                for (size_t idx = begin; idx < end; ++idx) {
                    const uint64_t y_i = mont_mul(b0[idx], inv_qi_mont, q);
                    explicit_crt_accum_step(
                        crt, y_i, qi_p_mont, acc4 + idx * 4u, ak[idx],
                        crt.q28_quot(pi, y_i), is_first, is_last, out[idx], /*add_to_out=*/true);
                }
            });
        }
    }
}

}  // namespace detail

inline void poly_mul_crt_accum(
    const CRTContext& crt,
    const Fp* a, size_t na,
    const Fp* b, size_t nb,
    Fp* out, size_t out_len,
    PolyMulScratch& scratch,
    unsigned threads = 0) {
    detail::poly_mul_crt_core(crt, a, na, b, nb, out, out_len, false, 0, scratch, threads);
}

inline void poly_mul_cyclic_accum(
    const CRTContext& crt,
    const Fp* a, size_t na,
    const Fp* b, size_t nb,
    size_t K,
    Fp* out, size_t out_len,
    PolyMulScratch& scratch,
    unsigned threads = 0) {
    detail::poly_mul_crt_core(crt, a, na, b, nb, out, out_len, true, K, scratch, threads);
}

inline std::vector<Fp> poly_mul_mod_p(
    const CRTContext& crt,
    const std::vector<Fp>& a,
    const std::vector<Fp>& b,
    unsigned threads = 0) {
    if (a.empty() || b.empty()) return {};
    const size_t prod_len = a.size() + b.size() - 1;
    std::vector<Fp> out(prod_len, fp_zero());
    PolyMulScratch scratch;
    poly_mul_crt_accum(crt, a.data(), a.size(), b.data(), b.size(), out.data(), prod_len, scratch, threads);
    return out;
}

inline std::vector<Fp> poly_mul_crt(
    const CRTContext& crt,
    const std::vector<Fp>& a,
    const std::vector<Fp>& b,
    unsigned threads = 0) {
    return poly_mul_mod_p(crt, a, b, threads);
}

inline std::vector<Fp> poly_mul_mod_xk(
    const CRTContext& crt,
    const std::vector<Fp>& a,
    const std::vector<Fp>& b,
    size_t k_trunc,
    unsigned threads = 0) {
    if (a.empty() || b.empty() || k_trunc == 0) return std::vector<Fp>(k_trunc, fp_zero());
    std::vector<Fp> out(k_trunc, fp_zero());
    PolyMulScratch scratch;
    poly_mul_crt_accum(crt, a.data(), a.size(), b.data(), b.size(), out.data(), k_trunc, scratch, threads);
    return out;
}

// -----------------------------------------------------------------------------
// Constant-1 Split Subproduct Tree (On-the-Fly Leaves & Hybrid Parallel DFS)
// -----------------------------------------------------------------------------

struct OrbitTreeNode {
    std::vector<Fp> N;
    std::vector<Fp> D_tilde;
};

namespace detail {

inline OrbitTreeNode merge_orbit_nodes(
    const CRTContext& crt,
    OrbitTreeNode&& left,
    OrbitTreeNode&& right,
    PolyMulScratch& scratch,
    unsigned threads) {
    const size_t m1 = left.N.size();
    const size_t m2 = right.N.size();
    const size_t m = m1 + m2;
    const size_t prod_len = m - 1;

    // 1. Compute N_out = (N_1 + N_2) + X * (N_1 * D_tilde_2 + N_2 * D_tilde_1)
    std::vector<Fp> N_out(m, fp_zero());
    const size_t max_m12 = std::max(m1, m2);
    parallel_for(max_m12, threads, [&](size_t begin, size_t end, size_t) {
        for (size_t i = begin; i < end; ++i) {
            const Fp n1 = (i < m1) ? left.N[i] : fp_zero();
            const Fp n2 = (i < m2) ? right.N[i] : fp_zero();
            N_out[i] = fp_add_mod(crt.p, n1, n2);
        }
    });

    if (std::min(m1, m2) <= 48) {
        poly_mul_crt_accum(
            crt, left.N.data(), m1, right.D_tilde.data(), m2,
            N_out.data() + 1, prod_len, scratch, threads);
        std::vector<Fp>().swap(left.N);

        poly_mul_crt_accum(
            crt, right.N.data(), m2, left.D_tilde.data(), m1,
            N_out.data() + 1, prod_len, scratch, threads);
        std::vector<Fp>().swap(right.N);
    } else {
        // Reuse forward NTTs of N1, N2, D_tilde1, D_tilde2 across all 3 products:
        // 9 NTTs/prime -> 6 NTTs/prime (4 fwd + 2 inv = 1.5x faster per merge level!).
        const size_t K = next_pow2(prod_len);
        scratch.ensure_merge(K, prod_len);
        uint64_t* n1h = scratch.buf0.data();
        uint64_t* n2h = scratch.buf1.data();
        uint64_t* d1h = scratch.buf2.data();
        uint64_t* d2h = scratch.buf3.data();
        uint32_t* ak_n = scratch.acc_k.data();
        uint64_t* a4_n = scratch.acc4.data();
        uint32_t* ak_d = scratch.acc_k2.data();
        uint64_t* a4_d = scratch.acc4_2.data();

        std::vector<Fp> D_tilde_out(m, fp_zero());
        parallel_for(max_m12, threads, [&](size_t begin, size_t end, size_t) {
            for (size_t i = begin; i < end; ++i) {
                const Fp d1 = (i < m1) ? left.D_tilde[i] : fp_zero();
                const Fp d2 = (i < m2) ? right.D_tilde[i] : fp_zero();
                D_tilde_out[i] = fp_add_mod(crt.p, d1, d2);
            }
        });

        for (size_t pi = 0; pi < NUM_NTT_PRIMES; ++pi) {
            const PrimeContext& pctx = crt.prime_ctxs[pi];
            const NTTPrime& q = pctx.prime;
            const uint64_t r3 = crt.prime_r3[pi];
            const uint64_t inv_qi_mont = crt.inv_Qi_mod_qi_mont[pi];
            const Fp qi_p_mont = crt.Qi_mod_p_mont[pi];
            const bool is_first = (pi == 0);
            const bool is_last = (pi + 1 == NUM_NTT_PRIMES);

            parallel_for(K, threads, [&](size_t begin, size_t end, size_t) {
                for (size_t j = begin; j < end; ++j) {
                    n1h[j] = (j < m1) ? fp_mod_qi(left.N[j], q, r3) : 0ULL;
                    d1h[j] = (j < m1) ? fp_mod_qi(left.D_tilde[j], q, r3) : 0ULL;
                    n2h[j] = (j < m2) ? fp_mod_qi(right.N[j], q, r3) : 0ULL;
                    d2h[j] = (j < m2) ? fp_mod_qi(right.D_tilde[j], q, r3) : 0ULL;
                }
            });

            ntt_fwd(n1h, K, pctx, threads, /*mont_io=*/false);
            ntt_fwd(d2h, K, pctx, threads, /*mont_io=*/false);
            ntt_fwd(n2h, K, pctx, threads, /*mont_io=*/false);
            ntt_fwd(d1h, K, pctx, threads, /*mont_io=*/false);

            parallel_for(K, threads, [&](size_t begin, size_t end, size_t) {
                for (size_t j = begin; j < end; ++j) {
                    const uint64_t p_n1d2 = mont_mul(n1h[j], d2h[j], q);
                    const uint64_t p_n2d1 = mont_mul(n2h[j], d1h[j], q);
                    n1h[j] = mont_add(p_n1d2, p_n2d1, q);
                    n2h[j] = mont_mul(d1h[j], d2h[j], q);
                }
            });

            ntt_inv_scaled(n1h, K, pctx, q.r2, threads);
            ntt_inv_scaled(n2h, K, pctx, q.r2, threads);

            parallel_for(prod_len, threads, [&](size_t begin, size_t end, size_t) {
                for (size_t idx = begin; idx < end; ++idx) {
                    const uint64_t yn = mont_mul(n1h[idx], inv_qi_mont, q);
                    explicit_crt_accum_step(
                        crt, yn, qi_p_mont, a4_n + idx * 4u, ak_n[idx],
                        crt.q28_quot(pi, yn), is_first, is_last, N_out[idx + 1], /*add_to_out=*/true);
                    const uint64_t yd = mont_mul(n2h[idx], inv_qi_mont, q);
                    explicit_crt_accum_step(
                        crt, yd, qi_p_mont, a4_d + idx * 4u, ak_d[idx],
                        crt.q28_quot(pi, yd), is_first, is_last, D_tilde_out[idx + 1], /*add_to_out=*/true);
                }
            });
        }
        std::vector<Fp>().swap(left.N);
        std::vector<Fp>().swap(right.N);
        std::vector<Fp>().swap(left.D_tilde);
        std::vector<Fp>().swap(right.D_tilde);
        return OrbitTreeNode{std::move(N_out), std::move(D_tilde_out)};
    }

    // 2. Compute D_tilde_out = (D_tilde_1 + D_tilde_2) + X * (D_tilde_1 * D_tilde_2)
    std::vector<Fp> D_tilde_out(m, fp_zero());
    parallel_for(max_m12, threads, [&](size_t begin, size_t end, size_t) {
        for (size_t i = begin; i < end; ++i) {
            const Fp d1 = (i < m1) ? left.D_tilde[i] : fp_zero();
            const Fp d2 = (i < m2) ? right.D_tilde[i] : fp_zero();
            D_tilde_out[i] = fp_add_mod(crt.p, d1, d2);
        }
    });

    poly_mul_crt_accum(
        crt, left.D_tilde.data(), m1, right.D_tilde.data(), m2,
        D_tilde_out.data() + 1, prod_len, scratch, threads);
    std::vector<Fp>().swap(left.D_tilde);
    std::vector<Fp>().swap(right.D_tilde);

    return OrbitTreeNode{std::move(N_out), std::move(D_tilde_out)};
}

template <typename LeafGen>
inline OrbitTreeNode build_orbit_dfs_seq(
    const CRTContext& crt,
    size_t begin,
    size_t end,
    LeafGen& leaf_gen,
    PolyMulScratch& scratch) {
    if (end - begin == 1) {
        OrbitTreeNode node;
        node.N.resize(12);
        node.D_tilde.resize(12);
        leaf_gen(begin, node.N.data(), node.D_tilde.data());
        return node;
    }
    const size_t mid = begin + ((end - begin) >> 1);
    OrbitTreeNode left = build_orbit_dfs_seq(crt, begin, mid, leaf_gen, scratch);
    OrbitTreeNode right = build_orbit_dfs_seq(crt, mid, end, leaf_gen, scratch);
    return merge_orbit_nodes(crt, std::move(left), std::move(right), scratch, /*threads=*/1);
}

struct FrontierRange {
    size_t begin;
    size_t end;
};

inline void collect_frontier(
    size_t begin, size_t end, size_t threshold,
    std::vector<FrontierRange>& out) {
    if (end - begin <= threshold) {
        out.push_back(FrontierRange{begin, end});
        return;
    }
    const size_t mid = begin + ((end - begin) >> 1);
    collect_frontier(begin, mid, threshold, out);
    collect_frontier(mid, end, threshold, out);
}

inline OrbitTreeNode merge_from_frontier(
    const CRTContext& crt,
    size_t begin,
    size_t end,
    size_t threshold,
    std::vector<OrbitTreeNode>& frontier_nodes,
    size_t& cursor,
    PolyMulScratch& scratch,
    unsigned threads) {
    if (end - begin <= threshold) {
        return std::move(frontier_nodes[cursor++]);
    }
    const size_t mid = begin + ((end - begin) >> 1);
    OrbitTreeNode left = merge_from_frontier(
        crt, begin, mid, threshold, frontier_nodes, cursor, scratch, threads);
    OrbitTreeNode right = merge_from_frontier(
        crt, mid, end, threshold, frontier_nodes, cursor, scratch, threads);
    return merge_orbit_nodes(crt, std::move(left), std::move(right), scratch, threads);
}

}  // namespace detail

// Builds the constant-1 subproduct tree over `total_leaves` Frobenius-12 leaves.
// `leaf_gen(size_t leaf_idx, Fp N_out[12], Fp D_tilde_out[12])` must be thread-safe
// when `threads != 1`.
template <typename LeafGen>
inline OrbitTreeNode build_orbit_tree(
    const CRTContext& crt,
    size_t total_leaves,
    LeafGen&& leaf_gen,
    unsigned threads = 0) {
    if (total_leaves == 0) {
        return OrbitTreeNode{};
    }
    const unsigned nthreads = detail::resolve_threads(threads);
    const size_t seq_threshold = std::max<size_t>(16, total_leaves / (4 * size_t(nthreads)));

    if (nthreads <= 1 || total_leaves <= seq_threshold) {
        PolyMulScratch scratch;
        return detail::build_orbit_dfs_seq(crt, 0, total_leaves, leaf_gen, scratch);
    }

    std::vector<detail::FrontierRange> ranges;
    detail::collect_frontier(0, total_leaves, seq_threshold, ranges);
    std::vector<OrbitTreeNode> frontier_nodes(ranges.size());

    const size_t workers = std::min<size_t>(nthreads, ranges.size());
    {
        std::vector<PolyMulScratch> worker_scratches(workers);
        detail::parallel_for(ranges.size(), static_cast<unsigned>(workers),
                             [&](size_t idx_begin, size_t idx_end, size_t tid) {
                                 PolyMulScratch& sc = worker_scratches[tid];
                                 for (size_t idx = idx_begin; idx < idx_end; ++idx) {
                                     frontier_nodes[idx] = detail::build_orbit_dfs_seq(
                                         crt, ranges[idx].begin, ranges[idx].end, leaf_gen, sc);
                                 }
                                 sc.release();
                             });
    }

    PolyMulScratch top_scratch;
    size_t cursor = 0;
    OrbitTreeNode root = detail::merge_from_frontier(
        crt, 0, total_leaves, seq_threshold, frontier_nodes, cursor, top_scratch, nthreads);
    top_scratch.release();
    return root;
}

// -----------------------------------------------------------------------------
// Half-Size Newton Inversion: I(X) = D(X)^{-1} mod X^{B_need}
// -----------------------------------------------------------------------------

namespace detail {

// Computes D^{-1} mod X^{B_need} where D(0) != 0.
// If is_one_plus_x_tilde is true: D(X) = 1 + X * d_arr[0..d_len-1] (d_arr is D_tilde).
// If is_one_plus_x_tilde is false: D(X) = d_arr[0..d_len-1] (full D).
inline std::vector<Fp> poly_inv_impl(
    const CRTContext& crt,
    const Fp* d_arr,
    size_t d_len,
    bool is_one_plus_x_tilde,
    size_t B_need,
    unsigned threads) {
    if (B_need == 0) return {};

    const CurveParams& ctx = crt.curve;
    auto get_D = [&](size_t idx) -> Fp {
        if (is_one_plus_x_tilde) {
            if (idx == 0) return fp_one_canon();
            return (idx - 1 < d_len) ? d_arr[idx - 1] : fp_zero();
        }
        return (idx < d_len) ? d_arr[idx] : fp_zero();
    };

    const Fp d0 = get_D(0);
    if (fp_is_zero(d0)) {
        throw std::invalid_argument("poly_inv_mod_xk requires D(0) != 0");
    }
    const Fp inv_d0 = fp_eq(d0, fp_one_canon())
        ? fp_one_canon()
        : fp_from_mont(ctx, fp_inv(ctx, fp_to_mont(ctx, d0)));

    const size_t B_pow2 = next_pow2(B_need);
    std::vector<Fp> I(B_pow2, fp_zero());
    I[0] = inv_d0;

    if (B_need == 1) {
        I.resize(1);
        return I;
    }

    // Small-m Montgomery schoolbook steps up to m = 32 (2m <= 64)
    size_t m = 1;
    std::vector<Fp> D_mont_cache;
    std::vector<Fp> I_mont(std::min<size_t>(64, B_pow2), fp_zero());
    I_mont[0] = fp_to_mont(ctx, I[0]);

    const size_t small_limit = std::min<size_t>(64, B_pow2);
    D_mont_cache.resize(small_limit);
    for (size_t k = 0; k < small_limit; ++k) {
        D_mont_cache[k] = fp_to_mont(ctx, get_D(k));
    }

    while (2 * m <= small_limit) {
        std::vector<Fp> E_hi(m, fp_zero());
        for (size_t j = 0; j < m; ++j) {
            const size_t deg = m + j;
            Fp acc = fp_zero();
            for (size_t t = 0; t < m; ++t) {
                acc = fp_add(ctx, acc, fp_mul(ctx, D_mont_cache[deg - t], I_mont[t]));
            }
            E_hi[j] = acc;
        }
        for (size_t j = 0; j < m; ++j) {
            Fp acc = fp_zero();
            for (size_t t = 0; t <= j; ++t) {
                acc = fp_add(ctx, acc, fp_mul(ctx, E_hi[j - t], I_mont[t]));
            }
            const Fp neg_acc = fp_neg(ctx, acc);
            I_mont[m + j] = neg_acc;
            I[m + j] = fp_from_mont(ctx, neg_acc);
        }
        m *= 2;
    }

    // Half-size 2m-NTT middle-product steps for m >= 64 (2m <= B_pow2)
    PolyMulScratch scratch;
    std::vector<Fp> E_hi;
    std::vector<Fp> neg_E_hi_I;

    while (2 * m <= B_pow2) {
        const size_t two_m = 2 * m;

        // 1. E = (D_{2m} * I_m) mod (X^{2m} - 1) via size-2m NTTs (one prime at a time).
        //    Cache I_hat across step 1 & step 2 when two_m <= 2^22 (saves 1 fwd NTT/prime!).
        E_hi.resize(m);
        scratch.ensure(two_m, m);

        uint64_t* b0 = scratch.buf0.data();
        uint64_t* b1 = scratch.buf1.data();
        uint32_t* ak = scratch.acc_k.data();
        uint64_t* acc4 = scratch.acc4.data();
        const size_t d_avail = std::min<size_t>(two_m, is_one_plus_x_tilde ? (d_len + 1) : d_len);
        const bool cache_i_hat = (two_m <= (size_t(1) << 22));
        std::array<std::vector<uint64_t>, NUM_NTT_PRIMES> i_hat_cache;

        for (size_t pi = 0; pi < NUM_NTT_PRIMES; ++pi) {
            const PrimeContext& pctx = crt.prime_ctxs[pi];
            const NTTPrime& q = pctx.prime;
            const uint64_t r3 = crt.prime_r3[pi];
            const uint64_t inv_qi_mont = crt.inv_Qi_mod_qi_mont[pi];
            const Fp qi_p_mont = crt.Qi_mod_p_mont[pi];
            const bool is_first = (pi == 0);
            const bool is_last = (pi + 1 == NUM_NTT_PRIMES);

            parallel_for(two_m, threads, [&](size_t begin, size_t end, size_t) {
                for (size_t j = begin; j < end; ++j) {
                    b0[j] = (j < d_avail) ? fp_mod_qi(get_D(j), q, r3) : 0ULL;
                    b1[j] = (j < m) ? fp_mod_qi(I[j], q, r3) : 0ULL;
                }
            });

            ntt_fwd(b0, two_m, pctx, threads, /*mont_io=*/false);
            ntt_fwd(b1, two_m, pctx, threads, /*mont_io=*/false);
            if (cache_i_hat) {
                i_hat_cache[pi].assign(b1, b1 + two_m);
            }
            ntt_pointwise_mul_mont(b0, b0, b1, two_m, q, threads);
            ntt_inv_scaled(b0, two_m, pctx, q.r2, threads);

            // Only need indices [m .. two_m - 1]
            parallel_for(m, threads, [&](size_t begin, size_t end, size_t) {
                for (size_t j = begin; j < end; ++j) {
                    const uint64_t y_i = mont_mul(b0[m + j], inv_qi_mont, q);
                    explicit_crt_accum_step(
                        crt, y_i, qi_p_mont, acc4 + j * 4u, ak[j],
                        crt.q28_quot(pi, y_i), is_first, is_last, E_hi[j], /*add_to_out=*/false);
                }
            });
        }

        // 2. I_{2m}[m .. 2m - 1] = -(E_hi * I_m) mod X^m via size-2m NTT (reusing cached I_hat!)
        const size_t hi_need = (two_m <= B_need) ? m : (B_need - m);
        neg_E_hi_I.assign(hi_need, fp_zero());
        if (cache_i_hat) {
            for (size_t pi = 0; pi < NUM_NTT_PRIMES; ++pi) {
                const PrimeContext& pctx = crt.prime_ctxs[pi];
                const NTTPrime& q = pctx.prime;
                const uint64_t r3 = crt.prime_r3[pi];
                const uint64_t inv_qi_mont = crt.inv_Qi_mod_qi_mont[pi];
                const Fp qi_p_mont = crt.Qi_mod_p_mont[pi];
                const bool is_first = (pi == 0);
                const bool is_last = (pi + 1 == NUM_NTT_PRIMES);

                parallel_for(two_m, threads, [&](size_t begin, size_t end, size_t) {
                    for (size_t j = begin; j < end; ++j) {
                        b0[j] = (j < m) ? fp_mod_qi(E_hi[j], q, r3) : 0ULL;
                    }
                });
                ntt_fwd(b0, two_m, pctx, threads, /*mont_io=*/false);
                ntt_pointwise_mul_mont(b0, b0, i_hat_cache[pi].data(), two_m, q, threads);
                ntt_inv_scaled(b0, two_m, pctx, q.r2, threads);

                parallel_for(hi_need, threads, [&](size_t begin, size_t end, size_t) {
                    for (size_t j = begin; j < end; ++j) {
                        const uint64_t y_i = mont_mul(b0[j], inv_qi_mont, q);
                        explicit_crt_accum_step(
                            crt, y_i, qi_p_mont, acc4 + j * 4u, ak[j],
                            crt.q28_quot(pi, y_i), is_first, is_last, neg_E_hi_I[j], /*add_to_out=*/true);
                    }
                });
            }
        } else {
            poly_mul_crt_accum(
                crt, E_hi.data(), m, I.data(), m,
                neg_E_hi_I.data(), hi_need, scratch, threads);
        }

        parallel_for(hi_need, threads, [&](size_t begin, size_t end, size_t) {
            for (size_t j = begin; j < end; ++j) {
                I[m + j] = fp_neg_mod(crt.p, neg_E_hi_I[j]);
            }
        });

        m = two_m;
    }

    I.resize(B_need);
    return I;
}

}  // namespace detail

// Newton inversion of D(X) = 1 + X * D_tilde(X) mod X^{B_need}.
inline std::vector<Fp> poly_inv_1plusx_mod_xk(
    const CRTContext& crt,
    const std::vector<Fp>& D_tilde,
    size_t B_need,
    unsigned threads = 0) {
    return detail::poly_inv_impl(crt, D_tilde.data(), D_tilde.size(), true, B_need, threads);
}

// General Newton inversion of D(X) mod X^{B_need} (requires D[0] != 0).
inline std::vector<Fp> poly_inv_mod_xk(
    const CRTContext& crt,
    const std::vector<Fp>& D,
    size_t B_need,
    unsigned threads = 0) {
    return detail::poly_inv_impl(crt, D.data(), D.size(), false, B_need, threads);
}

// -----------------------------------------------------------------------------
// Cyclic Block Streaming (prop:cyclic) & Palindromic Reversal (prop:palindrome)
// -----------------------------------------------------------------------------

// Streams M_out terms of N(X) / (1 + X * D_tilde(X)) mod X^{M_out}.
// - D_total is the exact degree of D_beta(X) = 1 + X * D_tilde(X) (>= 1).
// - B = next_pow2(D_total).
// - If M_out <= B: truncates BOTH R_0 = N and I to M_out and skips the R_1 update.
//   (Requires I.size() >= M_out.)
// - If M_out > B: streams blocks of size B using prop:cyclic half-size cyclic update.
//   (Requires I.size() >= B.)
inline std::vector<Fp> stream_series_forward(
    const CRTContext& crt,
    const std::vector<Fp>& N,
    const std::vector<Fp>& D_tilde,
    const std::vector<Fp>& I,
    size_t D_total,
    size_t M_out,
    unsigned threads = 0) {
    if (M_out == 0) return {};
    if (D_total == 0 || D_tilde.size() < D_total) {
        throw std::invalid_argument("stream_series_forward: D_tilde shorter than D_total");
    }
    const size_t B = next_pow2(D_total);
    const size_t I_req = std::min(B, M_out);
    if (I.size() < I_req) {
        throw std::invalid_argument("stream_series_forward: I too short for requested M_out");
    }

    std::vector<Fp> out(M_out, fp_zero());
    PolyMulScratch scratch;

    // Single-block fast path (M_out <= B): truncate BOTH N and I to M_out, skip R_1 update.
    if (M_out <= B) {
        const size_t n_len = std::min(N.size(), M_out);
        poly_mul_crt_accum(
            crt, N.data(), n_len, I.data(), M_out,
            out.data(), M_out, scratch, threads);
        return out;
    }

    // Multi-block path (M_out > B): prop:cyclic
    // Build D_mod = D_beta(X) mod (X^B - 1) of length B.
    std::vector<Fp> D_mod(B, fp_zero());
    D_mod[0] = (D_total == B) ? fp_add_mod(crt.p, fp_one_canon(), D_tilde[B - 1]) : fp_one_canon();
    const size_t copy_d = std::min(D_total, B - 1);
    if (copy_d > 0) {
        std::memcpy(D_mod.data() + 1, D_tilde.data(), copy_d * sizeof(Fp));
    }

    std::vector<Fp> R(D_total, fp_zero());
    const size_t n_copy = std::min(N.size(), D_total);
    if (n_copy > 0) {
        std::memcpy(R.data(), N.data(), n_copy * sizeof(Fp));
    }

    std::vector<Fp> F_t(B);
    std::vector<Fp> P(B);

    // Pre-transform I (size 2B) and D_mod (size B) once across >=2 full blocks when B <= 2^21 (6 -> 4 NTTs/blk!).
    const bool cache_stream_dft = (B > 48 && B <= (size_t(1) << 21) && M_out > 2 * B);
    std::array<std::vector<uint64_t>, NUM_NTT_PRIMES> i_hat_2b, dmod_hat_b;
    if (cache_stream_dft) {
        const size_t two_b = 2 * B;
        for (size_t pi = 0; pi < NUM_NTT_PRIMES; ++pi) {
            const PrimeContext& pctx = crt.prime_ctxs[pi];
            const NTTPrime& q = pctx.prime;
            const uint64_t r3 = crt.prime_r3[pi];
            i_hat_2b[pi].resize(two_b);
            dmod_hat_b[pi].resize(B);
            detail::parallel_for(two_b, threads, [&](size_t begin, size_t end, size_t) {
                for (size_t j = begin; j < end; ++j) {
                    i_hat_2b[pi][j] = (j < B) ? fp_mod_qi(I[j], q, r3) : 0ULL;
                }
            });
            detail::parallel_for(B, threads, [&](size_t begin, size_t end, size_t) {
                for (size_t j = begin; j < end; ++j) {
                    dmod_hat_b[pi][j] = fp_mod_qi(D_mod[j], q, r3);
                }
            });
            ntt_fwd(i_hat_2b[pi].data(), two_b, pctx, threads, /*mont_io=*/false);
            ntt_fwd(dmod_hat_b[pi].data(), B, pctx, threads, /*mont_io=*/false);
        }
        scratch.ensure(two_b, B);
    }

    size_t emitted = 0;
    while (emitted < M_out) {
        const size_t rem = M_out - emitted;
        if (rem <= B) {
            // Final partial/exact block: only `rem` coefficients needed, skip R_{t+1} update.
            const size_t r_len = std::min(R.size(), rem);
            poly_mul_crt_accum(
                crt, R.data(), r_len, I.data(), rem,
                out.data() + emitted, rem, scratch, threads);
            emitted += rem;
            break;
        }

        // Full block F_t = (R_t * I) mod X^B via size-2B NTT
        std::fill(F_t.begin(), F_t.end(), fp_zero());
        if (cache_stream_dft) {
            const size_t two_b = 2 * B;
            uint64_t* b0 = scratch.buf0.data();
            uint32_t* ak = scratch.acc_k.data();
            uint64_t* acc4 = scratch.acc4.data();
            for (size_t pi = 0; pi < NUM_NTT_PRIMES; ++pi) {
                const PrimeContext& pctx = crt.prime_ctxs[pi];
                const NTTPrime& q = pctx.prime;
                const uint64_t r3 = crt.prime_r3[pi];
                const uint64_t inv_qi_mont = crt.inv_Qi_mod_qi_mont[pi];
                const Fp qi_p_mont = crt.Qi_mod_p_mont[pi];
                const bool is_first = (pi == 0);
                const bool is_last = (pi + 1 == NUM_NTT_PRIMES);
                detail::parallel_for(two_b, threads, [&](size_t begin, size_t end, size_t) {
                    for (size_t j = begin; j < end; ++j) {
                        b0[j] = (j < D_total) ? fp_mod_qi(R[j], q, r3) : 0ULL;
                    }
                });
                ntt_fwd(b0, two_b, pctx, threads, /*mont_io=*/false);
                ntt_pointwise_mul_mont(b0, b0, i_hat_2b[pi].data(), two_b, q, threads);
                ntt_inv_scaled(b0, two_b, pctx, q.r2, threads);
                detail::parallel_for(B, threads, [&](size_t begin, size_t end, size_t) {
                    for (size_t j = begin; j < end; ++j) {
                        const uint64_t y_i = mont_mul(b0[j], inv_qi_mont, q);
                        detail::explicit_crt_accum_step(
                            crt, y_i, qi_p_mont, acc4 + j * 4u, ak[j],
                            crt.q28_quot(pi, y_i), is_first, is_last, F_t[j], /*add_to_out=*/true);
                    }
                });
            }
        } else {
            poly_mul_crt_accum(
                crt, R.data(), D_total, I.data(), B,
                F_t.data(), B, scratch, threads);
        }

        std::memcpy(out.data() + emitted, F_t.data(), B * sizeof(Fp));
        emitted += B;

        // Cyclic update: P = (F_t * D_mod) mod (X^B - 1) via size-B NTT
        std::fill(P.begin(), P.end(), fp_zero());
        if (cache_stream_dft) {
            uint64_t* b0 = scratch.buf0.data();
            uint32_t* ak = scratch.acc_k.data();
            uint64_t* acc4 = scratch.acc4.data();
            for (size_t pi = 0; pi < NUM_NTT_PRIMES; ++pi) {
                const PrimeContext& pctx = crt.prime_ctxs[pi];
                const NTTPrime& q = pctx.prime;
                const uint64_t r3 = crt.prime_r3[pi];
                const uint64_t inv_qi_mont = crt.inv_Qi_mod_qi_mont[pi];
                const Fp qi_p_mont = crt.Qi_mod_p_mont[pi];
                const bool is_first = (pi == 0);
                const bool is_last = (pi + 1 == NUM_NTT_PRIMES);
                detail::parallel_for(B, threads, [&](size_t begin, size_t end, size_t) {
                    for (size_t j = begin; j < end; ++j) {
                        b0[j] = fp_mod_qi(F_t[j], q, r3);
                    }
                });
                ntt_fwd(b0, B, pctx, threads, /*mont_io=*/false);
                ntt_pointwise_mul_mont(b0, b0, dmod_hat_b[pi].data(), B, q, threads);
                ntt_inv_scaled(b0, B, pctx, q.r2, threads);
                detail::parallel_for(B, threads, [&](size_t begin, size_t end, size_t) {
                    for (size_t j = begin; j < end; ++j) {
                        const uint64_t y_i = mont_mul(b0[j], inv_qi_mont, q);
                        detail::explicit_crt_accum_step(
                            crt, y_i, qi_p_mont, acc4 + j * 4u, ak[j],
                            crt.q28_quot(pi, y_i), is_first, is_last, P[j], /*add_to_out=*/true);
                    }
                });
            }
        } else {
            poly_mul_cyclic_accum(
                crt, F_t.data(), B, D_mod.data(), B,
                B, P.data(), B, scratch, threads);
        }

        // R_{t+1} = R_t - P (nonzero only in [0 .. D_total - 1])
        detail::parallel_for(D_total, threads, [&](size_t begin, size_t end, size_t) {
            for (size_t j = begin; j < end; ++j) {
                R[j] = fp_sub_mod(crt.p, R[j], P[j]);
            }
        });
    }

    return out;
}

// Palindromic numerator reversal (prop:palindrome):
// Zero-pads N to exact unreduced degree D_total and computes
//   N_rev[k] = (-N[D_total - 1 - k]) mod p   for 0 <= k < D_total.
inline std::vector<Fp> palindromic_reverse_numerator(
    const CurveParams& ctx,
    const std::vector<Fp>& N,
    size_t D_total) {
    std::vector<Fp> N_rev(D_total, fp_zero());
    for (size_t k = 0; k < D_total; ++k) {
        const size_t src_idx = D_total - 1 - k;
        if (src_idx < N.size()) {
            N_rev[k] = fp_neg_mod(ctx.p, N[src_idx]);
        }
    }
    return N_rev;
}

// Two-sided progression evaluator using prop:palindrome:
// Given N_mid = N_{a_mid, beta} where a_mid = a_start + M_bwd * beta (M_bwd = M_total / 2,
// M_fwd = M_total - M_bwd), evaluates F(a_start + i * beta) for all 0 <= i < M_total
// without rebuilding D_tilde or I.
inline std::vector<Fp> stream_series_two_sided(
    const CRTContext& crt,
    const std::vector<Fp>& N_mid,
    const std::vector<Fp>& D_tilde,
    const std::vector<Fp>& I,
    size_t D_total,
    size_t M_total,
    unsigned threads = 0) {
    if (M_total == 0) return {};
    const size_t M_bwd = M_total >> 1;
    const size_t M_fwd = M_total - M_bwd;
    const size_t B = next_pow2(D_total);

    std::vector<Fp> out(M_total);

    // Forward half: out[M_bwd + i] = F(a_mid + i * beta) for 0 <= i < M_fwd
    if (M_fwd > 0) {
        std::vector<Fp> fwd = stream_series_forward(crt, N_mid, D_tilde, I, D_total, M_fwd, threads);
        std::memcpy(out.data() + M_bwd, fwd.data(), M_fwd * sizeof(Fp));
    }

    // Backward half: out[M_bwd - 1 - j] = F(a_mid - (j + 1) * beta) for 0 <= j < M_bwd
    if (M_bwd > 0) {
        std::vector<Fp> N_rev;
        if (M_bwd <= B && M_bwd <= D_total) {
            // Only the first M_bwd coefficients of N_rev are read in single-block mode!
            N_rev.resize(M_bwd);
            for (size_t k = 0; k < M_bwd; ++k) {
                const size_t src_idx = D_total - 1 - k;
                N_rev[k] = (src_idx < N_mid.size()) ? fp_neg_mod(crt.p, N_mid[src_idx]) : fp_zero();
            }
        } else {
            N_rev = palindromic_reverse_numerator(crt.curve, N_mid, D_total);
        }
        std::vector<Fp> bwd = stream_series_forward(crt, N_rev, D_tilde, I, D_total, M_bwd, threads);
        for (size_t j = 0; j < M_bwd; ++j) {
            out[M_bwd - 1 - j] = bwd[j];
        }
    }

    return out;
}

}  // namespace bls12_184
