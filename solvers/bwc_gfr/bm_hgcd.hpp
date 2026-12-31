// Clean-room MIT opt-in Half-GCD Berlekamp-Massey over GF(r) (any odd prime r < 2^(64*N)).
// Pure C++20/C++17 header using bwc_gfr::MontCtxN<N> (zero external dependencies).
//
// Polynomial multiplication uses:
//   - Schoolbook basecase (min(na, nb) <= 32)
//   - Karatsuba (min(na, nb) < 128, or N > 6 / length > 2^26)
//   - Exact multi-prime 60-bit NTT + Garner CRT (O(n log n), 14 primes = 840 bits
//     for U384 up to 2^26 terms, 2^26-smooth roots, zero external libs!)
//   - Harvey/Shoup lazy [0, 2p) NTT butterflies (D. Harvey, 2014) + parallel prime passes
//   - Domain-resident RNS/NTT Mat2x2 multiplication & application + precomputed
//     twiddle cache + half-size middle-product Newton polynomial inversion.
//
// Matches berlekamp_massey_gfr_n's exact normalized convention:
//   C[0] == 1, length L + 1 (preserving trailing zeros when C[L] == 0, critical for
//   singular-matrix Wiedemann Jordan blocks M^d * w == 0!), such that
//   sum_{i=0}^L C[i] * s[k - i] == 0 for all L <= k < s.size().
#pragma once

#include "gfr_field_n.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace bwc_gfr {

namespace detail_ntt {

struct NttPrime {
    uint64_t p;
    uint64_t g;
};

// 14 distinct 60-bit primes p = k * 2^26 + 1 (total product = 840.00 bits > 2*384 + 26 + 3 = 797 bits).
// Sorted descending with p_0 < 2 * p_13 for branchless Garner reduction.
static constexpr size_t MAX_NTT_PRIMES = 14u;
static constexpr NttPrime NTT_PRIMES[MAX_NTT_PRIMES] = {
    {1152921504204193793ULL, 3ULL},
    {1152921499909226497ULL, 5ULL},
    {1152921493869428737ULL, 15ULL},
    {1152921492728578049ULL, 3ULL},
    {1152921490111332353ULL, 3ULL},
    {1152921488702046209ULL, 3ULL},
    {1152921488098066433ULL, 3ULL},
    {1152921487225651201ULL, 19ULL},
    {1152921486822998017ULL, 5ULL},
    {1152921485682147329ULL, 3ULL},
    {1152921484205752321ULL, 19ULL},
    {1152921482393812993ULL, 5ULL},
    {1152921478165954561ULL, 19ULL},
    {1152921477763301377ULL, 5ULL},
};

static_assert(NTT_PRIMES[0].p < (1ULL << 60), "NTT primes must be < 2^60");
static_assert(NTT_PRIMES[0].p < 2ULL * NTT_PRIMES[MAX_NTT_PRIMES - 1].p,
              "NTT primes must satisfy p_0 < 2 * p_last");

inline uint64_t mulmod64(uint64_t a, uint64_t b, uint64_t p) {
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) % p);
}

inline uint64_t powmod64(uint64_t a, uint64_t e, uint64_t p) {
    uint64_t r = 1ULL;
    a %= p;
    while (e) {
        if (e & 1ULL) r = mulmod64(r, a, p);
        a = mulmod64(a, a, p);
        e >>= 1;
    }
    return r;
}

// Division-free 64-bit Montgomery context for p < 2^60 (R = 2^64).
// All hot-loop arithmetic uses only 128-bit multiplies & shifts (zero hardware division).
struct NttMont64 {
    uint64_t p;
    uint64_t inv; // -p^(-1) mod 2^64
    uint64_t r1;  // 2^64 mod p
    uint64_t r2;  // 2^128 mod p

    static NttMont64 make(uint64_t p) {
        uint64_t x = 1ULL;
        for (int i = 0; i < 6; ++i) x *= (2ULL - p * x);
        const uint64_t inv = 0ULL - x;
        const uint64_t r1 = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) % p);
        const uint64_t r2 = mulmod64(r1, r1, p);
        return {p, inv, r1, r2};
    }

    // Valid for any a < 2^64, b < p < 2^60: t + m*p < 2^125 < 2^128, output in [0, p).
    inline uint64_t mont_mul(uint64_t a, uint64_t b) const {
        const unsigned __int128 t = static_cast<unsigned __int128>(a) * b;
        const uint64_t m = static_cast<uint64_t>(t) * inv;
        const unsigned __int128 u = t + static_cast<unsigned __int128>(m) * p;
        const uint64_t r = static_cast<uint64_t>(u >> 64);
        return (r >= p) ? (r - p) : r;
    }

    inline uint64_t to_mont(uint64_t a) const { return mont_mul(a, r2); }
};

// Compute Shoup reciprocal floor(w * 2^64 / p) for w < p < 2^60.
inline uint64_t shoup_prep(uint64_t w, uint64_t p) {
    return static_cast<uint64_t>((static_cast<unsigned __int128>(w) << 64) / p);
}

// David Harvey / Victor Shoup lazy modular multiply: for ANY x in [0, 2^64) and w < p < 2^60,
// returns exact x * w (mod p) in [0, 2p) with zero division and zero carry-chain stall.
inline uint64_t shoup_mul_lazy(uint64_t x, uint64_t w, uint64_t ws, uint64_t p) {
    const uint64_t q = static_cast<uint64_t>((static_cast<unsigned __int128>(x) * ws) >> 64);
    return x * w - q * p;
}

struct TwiddleView {
    const uint64_t* fwd[26]{};
    const uint64_t* fwd_s[26]{};
    const uint64_t* inv[26]{};
    const uint64_t* inv_s[26]{};
    uint64_t inv_n_r1 = 1ULL;       // (n^{-1} * 2^64) mod p (cancels Mont R^{-1} from pointwise mul!)
    uint64_t inv_n_r1_shoup = 0ULL;
};

struct NttGlobalCache {
    static constexpr size_t MAX_LOG_N = 26u;
    NttMont64 mctx[MAX_NTT_PRIMES]{};
    uint64_t inv_p_mont[MAX_NTT_PRIMES][MAX_NTT_PRIMES]{};
    uint64_t inv_n_r1[MAX_NTT_PRIMES][MAX_LOG_N + 1]{};
    uint64_t inv_n_r1_shoup[MAX_NTT_PRIMES][MAX_LOG_N + 1]{};
    uint64_t pow64_std[MAX_NTT_PRIMES][8]{};
    uint64_t pow64_shoup[MAX_NTT_PRIMES][8]{};
    std::mutex mu;
    std::array<std::vector<uint64_t>, MAX_LOG_N> stage_fwd[MAX_NTT_PRIMES];
    std::array<std::vector<uint64_t>, MAX_LOG_N> stage_fwd_s[MAX_NTT_PRIMES];
    std::array<std::vector<uint64_t>, MAX_LOG_N> stage_inv[MAX_NTT_PRIMES];
    std::array<std::vector<uint64_t>, MAX_LOG_N> stage_inv_s[MAX_NTT_PRIMES];

    NttGlobalCache() {
        for (size_t k = 0; k < MAX_NTT_PRIMES; ++k) {
            const uint64_t pk = NTT_PRIMES[k].p;
            mctx[k] = NttMont64::make(pk);
            for (size_t j = 0; j < k; ++j) {
                inv_p_mont[k][j] = mctx[k].to_mont(powmod64(NTT_PRIMES[j].p % pk, pk - 2ULL, pk));
            }
            for (size_t lg = 0; lg <= MAX_LOG_N; ++lg) {
                const uint64_t in_std = powmod64(size_t{1} << lg, pk - 2ULL, pk);
                const uint64_t in_r1 = mulmod64(in_std, mctx[k].r1, pk);
                inv_n_r1[k][lg] = in_r1;
                inv_n_r1_shoup[k][lg] = shoup_prep(in_r1, pk);
            }
            uint64_t cp = 1ULL;
            for (size_t l = 0; l < 8u; ++l) {
                pow64_std[k][l] = cp;
                pow64_shoup[k][l] = shoup_prep(cp, pk);
                cp = mulmod64(cp, mctx[k].r1, pk);
            }
        }
    }

    TwiddleView get_twiddles(size_t k, size_t log_n) {
        std::lock_guard<std::mutex> lk(mu);
        const uint64_t p = NTT_PRIMES[k].p;
        const uint64_t g = NTT_PRIMES[k].g;
        TwiddleView tv{};
        tv.inv_n_r1 = inv_n_r1[k][log_n];
        tv.inv_n_r1_shoup = inv_n_r1_shoup[k][log_n];
        for (size_t s = 0; s < log_n; ++s) {
            if (stage_fwd[k][s].empty()) {
                const size_t mh = size_t{1} << s;
                const uint64_t wf = powmod64(g, (p - 1ULL) / (2ULL * mh), p);
                const uint64_t wi = powmod64(wf, p - 2ULL, p);
                std::vector<uint64_t> tf(mh), tfs(mh), ti(mh), tis(mh);
                uint64_t cf = 1ULL, ci = 1ULL;
                const uint64_t wf_s = shoup_prep(wf, p);
                const uint64_t wi_s = shoup_prep(wi, p);
                for (size_t j = 0; j < mh; ++j) {
                    tf[j] = cf;
                    tfs[j] = shoup_prep(cf, p);
                    ti[j] = ci;
                    tis[j] = shoup_prep(ci, p);
                    uint64_t nf = shoup_mul_lazy(cf, wf, wf_s, p);
                    if (nf >= p) nf -= p;
                    uint64_t ni = shoup_mul_lazy(ci, wi, wi_s, p);
                    if (ni >= p) ni -= p;
                    cf = nf;
                    ci = ni;
                }
                stage_fwd[k][s] = std::move(tf);
                stage_fwd_s[k][s] = std::move(tfs);
                stage_inv[k][s] = std::move(ti);
                stage_inv_s[k][s] = std::move(tis);
            }
            tv.fwd[s] = stage_fwd[k][s].data();
            tv.fwd_s[s] = stage_fwd_s[k][s].data();
            tv.inv[s] = stage_inv[k][s].data();
            tv.inv_s[s] = stage_inv_s[k][s].data();
        }
        return tv;
    }
};

inline NttGlobalCache& global_ntt_cache() {
    static NttGlobalCache cache;
    return cache;
}

inline size_t log2_pow2_ntt(size_t n) {
    size_t lg = 0;
    while ((size_t{1} << lg) < n) ++lg;
    return lg;
}

// Forward DIF NTT using Harvey/Shoup lazy [0, 2p) butterflies (natural -> bit-reversed, std form).
inline void ntt_dif_shoup(uint64_t* a, size_t log_n, const NttMont64& m, const TwiddleView& tv) {
    const size_t n = size_t{1} << log_n;
    const uint64_t p = m.p;
    const uint64_t p2 = p << 1;
    for (int s = static_cast<int>(log_n) - 1; s >= 0; --s) {
        const size_t mh = size_t{1} << s;
        const size_t len = mh << 1;
        const uint64_t* w = tv.fwd[s];
        const uint64_t* ws = tv.fwd_s[s];
        for (size_t i = 0; i < n; i += len) {
            for (size_t j = 0; j < mh; ++j) {
                const uint64_t u = a[i + j];
                const uint64_t v = a[i + j + mh];
                const uint64_t sum = u + v;
                a[i + j] = (sum >= p2) ? (sum - p2) : sum;
                a[i + j + mh] = shoup_mul_lazy(u + p2 - v, w[j], ws[j], p);
            }
        }
    }
}

// Inverse DIT NTT using Harvey/Shoup lazy [0, 2p) butterflies (bit-reversed -> natural).
// Scales by inv_n_r1 = (n^{-1} * 2^64) mod p to cancel Mont R^{-1} from pointwise multiply,
// returning exact standard-form residues strictly in [0, p).
inline void ntt_dit_shoup(uint64_t* a, size_t log_n, const NttMont64& m, const TwiddleView& tv) {
    const size_t n = size_t{1} << log_n;
    const uint64_t p = m.p;
    const uint64_t p2 = p << 1;
    for (size_t s = 0; s < log_n; ++s) {
        const size_t mh = size_t{1} << s;
        const size_t len = mh << 1;
        const uint64_t* w = tv.inv[s];
        const uint64_t* ws = tv.inv_s[s];
        for (size_t i = 0; i < n; i += len) {
            for (size_t j = 0; j < mh; ++j) {
                const uint64_t u = a[i + j];
                const uint64_t v = shoup_mul_lazy(a[i + j + mh], w[j], ws[j], p);
                const uint64_t sum = u + v;
                a[i + j] = (sum >= p2) ? (sum - p2) : sum;
                const uint64_t diff = u + p2 - v;
                a[i + j + mh] = (diff >= p2) ? (diff - p2) : diff;
            }
        }
    }
    const uint64_t in_r1 = tv.inv_n_r1;
    const uint64_t in_r1_s = tv.inv_n_r1_shoup;
    for (size_t i = 0; i < n; ++i) {
        uint64_t r = shoup_mul_lazy(a[i], in_r1, in_r1_s, p);
        if (r >= p) r -= p;
        a[i] = r;
    }
}

template <size_t N>
inline uint64_t uintn_mod_p(const UIntN<N>& x, uint64_t p,
                            const uint64_t* pow64_std, const uint64_t* pow64_shoup) {
    static_assert(N <= 8u, "uintn_mod_p requires N <= 8 (pow64_std/pow64_shoup table size)");
    uint64_t acc = 0ULL;
    const uint64_t p2 = p << 1;
    for (size_t i = 0; i < N; ++i) {
        if (x.w[i] != 0ULL) {
            acc += shoup_mul_lazy(x.w[i], pow64_std[i], pow64_shoup[i], p);
            if (acc >= p2) acc -= p2;
        }
    }
    return (acc >= p) ? (acc - p) : acc;
}

template <size_t N>
inline size_t uintn_bitlen(const UIntN<N>& x) {
    for (size_t i = N; i-- > 0;) {
        if (x.w[i] != 0ULL) {
            return i * 64u + static_cast<size_t>(64 - __builtin_clzll(x.w[i]));
        }
    }
    return 0u;
}

template <size_t N>
inline UIntN<N> uintn_from_u64_mod(const MontCtxN<N>& f, uint64_t v) {
    for (size_t i = 1; i < N; ++i) {
        if (f.mod.w[i] != 0ULL) return UIntN<N>::from_u64(v);
    }
    return UIntN<N>::from_u64(v % f.mod.w[0]);
}

inline size_t select_ntt_primes(size_t mod_bits, size_t max_terms, bool two_prod_sum = false) {
    size_t log_min = 0u;
    for (size_t t = max_terms; t > 0u; t >>= 1) ++log_min;
    const size_t need_bits = 2u * mod_bits + log_min + (two_prod_sum ? 3u : 2u);
    size_t K = (need_bits + 58u) / 59u;
    if (K == 0u) K = 1u;
    if (K > MAX_NTT_PRIMES) {
        throw std::invalid_argument("poly_mul_ntt_crt: modulus/length exceeds 840-bit CRT capacity");
    }
    return K;
}

template <size_t N>
inline void build_pow64_r2(const NttMont64& m, uint64_t pow64_r2[N]) {
    pow64_r2[0] = m.r2;
    for (size_t l = 1; l < N; ++l) {
        pow64_r2[l] = m.mont_mul(pow64_r2[l - 1], m.r2);
    }
}

template <size_t N>
inline void garner_crt_reconstruct(
    const MontCtxN<N>& f,
    size_t K,
    const std::vector<std::vector<uint64_t>>& res_mod,
    size_t out_len,
    std::vector<UIntN<N>>& out)
{
    const NttGlobalCache& cache = global_ntt_cache();
    UIntN<N> prod_mont[MAX_NTT_PRIMES];
    UIntN<N> cur_prod = f.one;
    for (size_t k = 0; k < K; ++k) {
        prod_mont[k] = cur_prod;
        const UIntN<N> pk_mont = f.to_mont(uintn_from_u64_mod(f, NTT_PRIMES[k].p));
        cur_prod = f.mul(cur_prod, pk_mont);
    }

    out.assign(out_len, UIntN<N>::zero());
    uint64_t d[MAX_NTT_PRIMES];
    for (size_t i = 0; i < out_len; ++i) {
        uint64_t acc[N + 1];
        for (size_t l = 0; l <= N; ++l) acc[l] = 0ULL;
        for (size_t k = 0; k < K; ++k) {
            const uint64_t pk = NTT_PRIMES[k].p;
            const NttMont64& mk = cache.mctx[k];
            uint64_t t = res_mod[k][i];
            for (size_t j = 0; j < k; ++j) {
                const uint64_t dj = (d[j] >= pk) ? (d[j] - pk) : d[j];
                t = (t >= dj) ? (t - dj) : (t + pk - dj);
                t = mk.mont_mul(t, cache.inv_p_mont[k][j]);
            }
            d[k] = t;
            if (t != 0ULL) {
                uint64_t carry = 0ULL;
                const UIntN<N>& pm = prod_mont[k];
                for (size_t l = 0; l < N; ++l) {
                    const unsigned __int128 cur =
                        static_cast<unsigned __int128>(t) * pm.w[l] + acc[l] + carry;
                    acc[l] = static_cast<uint64_t>(cur);
                    carry = static_cast<uint64_t>(cur >> 64);
                }
                acc[N] += carry;
            }
        }
        UIntN<N> acc_lo{};
        for (size_t l = 0; l < N; ++l) acc_lo.w[l] = acc[l];
        UIntN<N> r_lo = f.mul(acc_lo, f.one);
        if (acc[N] != 0ULL) {
            const UIntN<N> r_hi = f.mul(uintn_from_u64_mod(f, acc[N]), f.r2);
            r_lo = f.add(r_lo, r_hi);
        }
        out[i] = r_lo;
    }
}

// Parallelize independent prime NTT passes (K <= 14) across hardware threads when large enough.
template <typename Fn>
inline void parallel_for_ntt_primes(size_t K, size_t ntt_n, Fn&& fn) {
    unsigned hw = std::thread::hardware_concurrency();
    const size_t nthr = (ntt_n >= 4096u && K >= 2u && hw > 1u)
        ? std::min<size_t>(K, static_cast<size_t>(hw))
        : 1u;
    if (nthr <= 1u) {
        for (size_t k = 0; k < K; ++k) fn(k);
        return;
    }
    std::exception_ptr first_exc;
    std::mutex exc_mu;
    std::vector<std::thread> workers;
    workers.reserve(nthr);
    struct JoinGuard {
        std::vector<std::thread>& ws;
        ~JoinGuard() { for (auto& th : ws) if (th.joinable()) th.join(); }
    } guard{workers};
    for (size_t t = 0; t < nthr; ++t) {
        workers.emplace_back([&, t]() {
            try {
                for (size_t k = t; k < K; k += nthr) fn(k);
            } catch (...) {
                std::lock_guard<std::mutex> lk(exc_mu);
                if (!first_exc) first_exc = std::current_exception();
            }
        });
    }
    for (auto& th : workers) if (th.joinable()) th.join();
    if (first_exc) std::rethrow_exception(first_exc);
}

template <size_t N>
inline std::vector<UIntN<N>> poly_mul_ntt_crt(
    const MontCtxN<N>& f,
    const UIntN<N>* a, size_t na,
    const UIntN<N>* b, size_t nb)
{
    if (na == 0 || nb == 0) return {};
    constexpr size_t MAX_NTT_LEN = size_t{1} << 26;
    if (na > MAX_NTT_LEN || nb > MAX_NTT_LEN || na - 1u > MAX_NTT_LEN - nb) {
        throw std::invalid_argument("poly_mul_ntt_crt: output length exceeds 2^26 NTT limit");
    }
    const size_t out_len = na + nb - 1u;
    size_t ntt_n = 1;
    while (ntt_n < out_len) ntt_n <<= 1;
    const size_t log_n = log2_pow2_ntt(ntt_n);

    const size_t mod_bits = uintn_bitlen(f.mod);
    const size_t K = select_ntt_primes(mod_bits, std::min(na, nb));

    std::vector<UIntN<N>> a_std(na), b_std(nb);
    for (size_t i = 0; i < na; ++i) a_std[i] = f.from_mont(a[i]);
    for (size_t i = 0; i < nb; ++i) b_std[i] = f.from_mont(b[i]);

    NttGlobalCache& cache = global_ntt_cache();
    std::vector<std::vector<uint64_t>> res_mod(K);
    parallel_for_ntt_primes(K, ntt_n, [&](size_t k) {
        std::vector<uint64_t> fa(ntt_n), fb(ntt_n);
        const NttMont64& mk = cache.mctx[k];
        const uint64_t pk = mk.p;
        const TwiddleView tv = cache.get_twiddles(k, log_n);
        const uint64_t* p64 = cache.pow64_std[k];
        const uint64_t* p64s = cache.pow64_shoup[k];
        for (size_t i = 0; i < na; ++i) fa[i] = uintn_mod_p(a_std[i], pk, p64, p64s);
        for (size_t i = 0; i < nb; ++i) fb[i] = uintn_mod_p(b_std[i], pk, p64, p64s);
        ntt_dif_shoup(fa.data(), log_n, mk, tv);
        ntt_dif_shoup(fb.data(), log_n, mk, tv);
        for (size_t i = 0; i < ntt_n; ++i) {
            const uint64_t bv = (fb[i] >= pk) ? (fb[i] - pk) : fb[i];
            fa[i] = mk.mont_mul(fa[i], bv);
        }
        ntt_dit_shoup(fa.data(), log_n, mk, tv);
        res_mod[k].assign(fa.begin(), fa.begin() + static_cast<std::ptrdiff_t>(out_len));
    });

    std::vector<UIntN<N>> out;
    garner_crt_reconstruct(f, K, res_mod, out_len, out);
    return out;
}

// Computes ((a * b) mod (X^{ntt_n} - 1))[slice_off .. slice_off + slice_len - 1]
// where ntt_n is a power of 2 <= 2^26 (used by half-size middle-product Newton inversion).
template <size_t N>
inline std::vector<UIntN<N>> poly_mul_ntt_crt_cyclic_slice(
    const MontCtxN<N>& f,
    const UIntN<N>* a, size_t na,
    const UIntN<N>* b, size_t nb,
    size_t ntt_n, size_t slice_off, size_t slice_len)
{
    if (na == 0 || nb == 0 || slice_len == 0) return std::vector<UIntN<N>>(slice_len, UIntN<N>::zero());
    const size_t log_n = log2_pow2_ntt(ntt_n);
    const size_t mod_bits = uintn_bitlen(f.mod);
    const size_t K = select_ntt_primes(mod_bits, std::min(na, nb));

    const size_t na_eff = std::min(na, ntt_n);
    const size_t nb_eff = std::min(nb, ntt_n);
    std::vector<UIntN<N>> a_std(na_eff), b_std(nb_eff);
    for (size_t i = 0; i < na_eff; ++i) a_std[i] = f.from_mont(a[i]);
    for (size_t i = 0; i < nb_eff; ++i) b_std[i] = f.from_mont(b[i]);

    NttGlobalCache& cache = global_ntt_cache();
    std::vector<std::vector<uint64_t>> res_mod(K);
    parallel_for_ntt_primes(K, ntt_n, [&](size_t k) {
        std::vector<uint64_t> fa(ntt_n), fb(ntt_n);
        const NttMont64& mk = cache.mctx[k];
        const uint64_t pk = mk.p;
        const TwiddleView tv = cache.get_twiddles(k, log_n);
        const uint64_t* p64 = cache.pow64_std[k];
        const uint64_t* p64s = cache.pow64_shoup[k];
        for (size_t i = 0; i < na_eff; ++i) fa[i] = uintn_mod_p(a_std[i], pk, p64, p64s);
        for (size_t i = 0; i < nb_eff; ++i) fb[i] = uintn_mod_p(b_std[i], pk, p64, p64s);
        ntt_dif_shoup(fa.data(), log_n, mk, tv);
        ntt_dif_shoup(fb.data(), log_n, mk, tv);
        for (size_t i = 0; i < ntt_n; ++i) {
            const uint64_t bv = (fb[i] >= pk) ? (fb[i] - pk) : fb[i];
            fa[i] = mk.mont_mul(fa[i], bv);
        }
        ntt_dit_shoup(fa.data(), log_n, mk, tv);
        res_mod[k].assign(fa.begin() + static_cast<std::ptrdiff_t>(slice_off),
                          fa.begin() + static_cast<std::ptrdiff_t>(slice_off + slice_len));
    });

    std::vector<UIntN<N>> out;
    garner_crt_reconstruct(f, K, res_mod, slice_len, out);
    return out;
}

} // namespace detail_ntt

template <size_t N>
struct PolyN {
    using Uint = UIntN<N>;
    std::vector<Uint> c; // little-endian: c[i] is coeff of x^i

    void trim() {
        while (!c.empty() && c.back().is_zero()) c.pop_back();
    }
    int deg() const { return static_cast<int>(c.size()) - 1; }
    bool is_zero() const { return c.empty(); }
};

template <size_t N>
inline PolyN<N> poly_add(const MontCtxN<N>& f, const PolyN<N>& a, const PolyN<N>& b) {
    PolyN<N> r;
    const size_t n = std::max(a.c.size(), b.c.size());
    r.c.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const auto av = (i < a.c.size()) ? a.c[i] : UIntN<N>::zero();
        const auto bv = (i < b.c.size()) ? b.c[i] : UIntN<N>::zero();
        r.c[i] = f.add(av, bv);
    }
    r.trim();
    return r;
}

template <size_t N>
inline PolyN<N> poly_sub(const MontCtxN<N>& f, const PolyN<N>& a, const PolyN<N>& b) {
    PolyN<N> r;
    const size_t n = std::max(a.c.size(), b.c.size());
    r.c.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const auto av = (i < a.c.size()) ? a.c[i] : UIntN<N>::zero();
        const auto bv = (i < b.c.size()) ? b.c[i] : UIntN<N>::zero();
        r.c[i] = f.sub(av, bv);
    }
    r.trim();
    return r;
}

template <size_t N>
inline PolyN<N> poly_shift_down(const PolyN<N>& a, size_t k) {
    if (k >= a.c.size()) return {};
    PolyN<N> r;
    r.c.assign(a.c.begin() + static_cast<std::ptrdiff_t>(k), a.c.end());
    r.trim();
    return r;
}

template <size_t N>
inline PolyN<N> poly_mul_raw(const MontCtxN<N>& f, const UIntN<N>* a, size_t na,
                             const UIntN<N>* b, size_t nb) {
    PolyN<N> r;
    if (na == 0 || nb == 0) return r;
    const size_t min_n = std::min(na, nb);
    if (min_n <= 32) {
        r.c.assign(na + nb - 1, UIntN<N>::zero());
        for (size_t i = 0; i < na; ++i) {
            if (a[i].is_zero()) continue;
            for (size_t j = 0; j < nb; ++j) {
                if (b[j].is_zero()) continue;
                r.c[i + j] = f.add(r.c[i + j], f.mul(a[i], b[j]));
            }
        }
        r.trim();
        return r;
    }
    // Use exact O(n log n) multi-prime NTT + Garner CRT when large enough and within 2^26 limit.
    if (N <= 6u && min_n >= 128u && (na + nb - 1u) <= (size_t{1} << 26)) {
        r.c = detail_ntt::poly_mul_ntt_crt(f, a, na, b, nb);
        r.trim();
        return r;
    }
    // Balanced Karatsuba fallback
    const size_t m = std::max(na, nb) / 2;
    const size_t na0 = std::min(na, m), nb0 = std::min(nb, m);
    const size_t na1 = na - na0, nb1 = nb - nb0;
    PolyN<N> z0 = poly_mul_raw(f, a, na0, b, nb0);
    PolyN<N> z2 = poly_mul_raw(f, a + na0, na1, b + nb0, nb1);

    std::vector<UIntN<N>> sa(std::max(na0, na1)), sb(std::max(nb0, nb1));
    for (size_t i = 0; i < sa.size(); ++i) {
        const auto x0 = (i < na0) ? a[i] : UIntN<N>::zero();
        const auto x1 = (i < na1) ? a[na0 + i] : UIntN<N>::zero();
        sa[i] = f.add(x0, x1);
    }
    for (size_t i = 0; i < sb.size(); ++i) {
        const auto y0 = (i < nb0) ? b[i] : UIntN<N>::zero();
        const auto y1 = (i < nb1) ? b[nb0 + i] : UIntN<N>::zero();
        sb[i] = f.add(y0, y1);
    }
    PolyN<N> z1 = poly_mul_raw(f, sa.data(), sa.size(), sb.data(), sb.size());
    z1 = poly_sub(f, z1, z0);
    z1 = poly_sub(f, z1, z2);

    r.c.assign(na + nb - 1, UIntN<N>::zero());
    for (size_t i = 0; i < z0.c.size(); ++i) r.c[i] = f.add(r.c[i], z0.c[i]);
    for (size_t i = 0; i < z1.c.size(); ++i) {
        if (i + m < r.c.size()) r.c[i + m] = f.add(r.c[i + m], z1.c[i]);
    }
    for (size_t i = 0; i < z2.c.size(); ++i) {
        if (i + 2 * m < r.c.size()) r.c[i + 2 * m] = f.add(r.c[i + 2 * m], z2.c[i]);
    }
    r.trim();
    return r;
}

template <size_t N>
inline PolyN<N> poly_mul(const MontCtxN<N>& f, const PolyN<N>& a, const PolyN<N>& b) {
    return poly_mul_raw(f, a.c.data(), a.c.size(), b.c.data(), b.c.size());
}

template <size_t N>
inline PolyN<N> poly_mod_xn(PolyN<N> a, size_t n) {
    if (a.c.size() > n) a.c.resize(n);
    a.trim();
    return a;
}

template <size_t N>
inline PolyN<N> poly_rev(const PolyN<N>& a, size_t len) {
    PolyN<N> r;
    r.c.assign(len, UIntN<N>::zero());
    for (size_t i = 0; i < std::min(len, a.c.size()); ++i) r.c[len - 1 - i] = a.c[i];
    r.trim();
    return r;
}

template <size_t N>
inline PolyN<N> poly_inv_mod_xn(const MontCtxN<N>& f, const PolyN<N>& a, size_t n) {
    if (n == 0) return {};
    if (a.c.empty()) throw std::invalid_argument("poly_inv_mod_xn: empty polynomial");
    PolyN<N> g;
    g.c.assign(n, UIntN<N>::zero());
    g.c[0] = f.inv_mod(a.c[0]);
    size_t k = 1;
    while (k < n) {
        const size_t k2 = std::min(2 * k, n);
        const size_t m = k2 - k;
        if (k <= 64u) {
            // Schoolbook half-size middle product: E_hi = (a * g_k)[k .. k2 - 1]
            std::vector<UIntN<N>> e_hi(m, UIntN<N>::zero());
            for (size_t j = 0; j < m; ++j) {
                const size_t deg = k + j;
                UIntN<N> acc = UIntN<N>::zero();
                const size_t t_start = (deg >= a.c.size()) ? (deg - a.c.size() + 1u) : 0u;
                for (size_t t = t_start; t < k; ++t) {
                    if (!g.c[t].is_zero()) {
                        acc = f.add(acc, f.mul(a.c[deg - t], g.c[t]));
                    }
                }
                e_hi[j] = acc;
            }
            // g[k + j] = -(E_hi * g_k)[j]
            for (size_t j = 0; j < m; ++j) {
                UIntN<N> acc = UIntN<N>::zero();
                for (size_t t = 0; t <= j; ++t) {
                    acc = f.add(acc, f.mul(e_hi[j - t], g.c[t]));
                }
                g.c[k + j] = f.neg(acc);
            }
        } else if (N <= 6u && 2u * k <= (size_t{1} << 26)) {
            // Half-size 2k-NTT middle-product Newton step (vs 4k NTT in naive Newton):
            // (a_{k2} * g_k) mod (X^{2k} - 1) has wrap-around only in [0 .. m - 2] (< k),
            // so indices [k .. k2 - 1] are 100% unaliased!
            const size_t a_len = std::min(a.c.size(), k2);
            std::vector<UIntN<N>> e_hi = detail_ntt::poly_mul_ntt_crt_cyclic_slice(
                f, a.c.data(), a_len, g.c.data(), k, 2u * k, k, m);
            size_t e_len = m;
            while (e_len > 0u && e_hi[e_len - 1u].is_zero()) --e_len;
            if (e_len > 0u) {
                size_t g_len = std::min(m, k);
                while (g_len > 0u && g.c[g_len - 1u].is_zero()) --g_len;
                if (g_len > 0u) {
                    PolyN<N> delta = poly_mul_raw(f, e_hi.data(), e_len, g.c.data(), g_len);
                    const size_t copy_m = std::min(m, delta.c.size());
                    for (size_t j = 0; j < copy_m; ++j) {
                        g.c[k + j] = f.neg(delta.c[j]);
                    }
                }
            }
        } else {
            PolyN<N> gk;
            gk.c.assign(g.c.begin(), g.c.begin() + static_cast<std::ptrdiff_t>(k));
            gk.trim();
            PolyN<N> ak = poly_mod_xn(a, k2);
            PolyN<N> prod = poly_mul(f, ak, gk);
            std::vector<UIntN<N>> e_hi(m, UIntN<N>::zero());
            for (size_t j = 0; j < m && (k + j) < prod.c.size(); ++j) e_hi[j] = prod.c[k + j];
            PolyN<N> e_poly{std::move(e_hi)};
            e_poly.trim();
            PolyN<N> delta = poly_mul(f, e_poly, gk);
            const size_t copy_m = std::min(m, delta.c.size());
            for (size_t j = 0; j < copy_m; ++j) g.c[k + j] = f.neg(delta.c[j]);
        }
        k = k2;
    }
    g.trim();
    return g;
}

template <size_t N>
inline void poly_divmod(const MontCtxN<N>& f, const PolyN<N>& a, const PolyN<N>& b,
                        PolyN<N>& q_out, PolyN<N>& r_out) {
    const int da = a.deg(), db = b.deg();
    if (db < 0) throw std::invalid_argument("poly_divmod: division by zero");
    if (da < db) {
        q_out = {};
        r_out = a;
        return;
    }
    const size_t qlen = static_cast<size_t>(da - db + 1);
    if (qlen <= 32 || static_cast<size_t>(db) <= 32) {
        PolyN<N> rem = a;
        q_out.c.assign(qlen, UIntN<N>::zero());
        const auto inv_lc = f.inv_mod(b.c.back());
        for (int i = da - db; i >= 0; --i) {
            const size_t hi = static_cast<size_t>(i + db);
            if (hi >= rem.c.size() || rem.c[hi].is_zero()) continue;
            const auto coef = f.mul(rem.c[hi], inv_lc);
            q_out.c[static_cast<size_t>(i)] = coef;
            for (int j = 0; j <= db; ++j) {
                rem.c[static_cast<size_t>(i + j)] =
                    f.sub(rem.c[static_cast<size_t>(i + j)], f.mul(coef, b.c[static_cast<size_t>(j)]));
            }
        }
        q_out.trim();
        rem.trim();
        r_out = std::move(rem);
        return;
    }
    PolyN<N> ar = poly_rev(a, static_cast<size_t>(da + 1));
    PolyN<N> br = poly_rev(b, static_cast<size_t>(db + 1));
    PolyN<N> inv_br = poly_inv_mod_xn(f, br, qlen);
    PolyN<N> qr = poly_mod_xn(poly_mul(f, poly_mod_xn(ar, qlen), inv_br), qlen);
    q_out = poly_rev(qr, qlen);
    r_out = poly_sub(f, a, poly_mul(f, q_out, b));
}

template <size_t N>
struct Mat2x2 {
    PolyN<N> m00, m01, m10, m11;
    static Mat2x2 identity(const MontCtxN<N>& f) {
        Mat2x2 I;
        I.m00.c = {f.one};
        I.m11.c = {f.one};
        return I;
    }
};

template <size_t N>
inline Mat2x2<N> mat_mul(const MontCtxN<N>& f, const Mat2x2<N>& A, const Mat2x2<N>& B) {
    auto mul_len = [](const PolyN<N>& x, const PolyN<N>& y) -> size_t {
        return (x.c.empty() || y.c.empty()) ? 0u : (x.c.size() + y.c.size() - 1u);
    };
    auto min_len = [](const PolyN<N>& x, const PolyN<N>& y) -> size_t {
        return (x.c.empty() || y.c.empty()) ? 0u : std::min(x.c.size(), y.c.size());
    };
    const size_t len00 = std::max(mul_len(A.m00, B.m00), mul_len(A.m01, B.m10));
    const size_t len01 = std::max(mul_len(A.m00, B.m01), mul_len(A.m01, B.m11));
    const size_t len10 = std::max(mul_len(A.m10, B.m00), mul_len(A.m11, B.m10));
    const size_t len11 = std::max(mul_len(A.m10, B.m01), mul_len(A.m11, B.m11));
    const size_t max_out = std::max(std::max(len00, len01), std::max(len10, len11));
    const size_t max_min_ab = std::max(
        std::max(std::max(min_len(A.m00, B.m00), min_len(A.m01, B.m10)),
                 std::max(min_len(A.m00, B.m01), min_len(A.m01, B.m11))),
        std::max(std::max(min_len(A.m10, B.m00), min_len(A.m11, B.m10)),
                 std::max(min_len(A.m10, B.m01), min_len(A.m11, B.m11))));

    if (N <= 6u && max_min_ab >= 128u && max_out >= 256u && max_out <= (size_t{1} << 26)) {
        // Domain-resident RNS/NTT Mat2x2 multiplication:
        // <= 8 forward NTTs + pointwise 2x2 matmul + <= 4 inverse NTTs + <= 4 Garner CRTs
        // (cuts inverse NTTs and Garner CRTs by 2x vs 8 independent poly_mul calls!).
        size_t ntt_n = 1u;
        while (ntt_n < max_out) ntt_n <<= 1;
        const size_t log_n = detail_ntt::log2_pow2_ntt(ntt_n);
        const size_t mod_bits = detail_ntt::uintn_bitlen(f.mod);
        const size_t K = detail_ntt::select_ntt_primes(mod_bits, max_min_ab, /*two_prod_sum=*/true);

        const PolyN<N>* ap[4] = {&A.m00, &A.m01, &A.m10, &A.m11};
        const PolyN<N>* bp[4] = {&B.m00, &B.m01, &B.m10, &B.m11};
        std::vector<UIntN<N>> a_std[4], b_std[4];
        for (int idx = 0; idx < 4; ++idx) {
            a_std[idx].resize(ap[idx]->c.size());
            for (size_t i = 0; i < ap[idx]->c.size(); ++i) a_std[idx][i] = f.from_mont(ap[idx]->c[i]);
            b_std[idx].resize(bp[idx]->c.size());
            for (size_t i = 0; i < bp[idx]->c.size(); ++i) b_std[idx][i] = f.from_mont(bp[idx]->c[i]);
        }

        const size_t clens[4] = {len00, len01, len10, len11};
        detail_ntt::NttGlobalCache& cache = detail_ntt::global_ntt_cache();
        std::vector<std::vector<uint64_t>> res_mod[4];
        for (int c = 0; c < 4; ++c) res_mod[c].resize(K);

        detail_ntt::parallel_for_ntt_primes(K, ntt_n, [&](size_t k) {
            std::vector<uint64_t> fa[4], fb[4], fc[4];
            for (int idx = 0; idx < 4; ++idx) {
                if (!a_std[idx].empty()) fa[idx].resize(ntt_n);
                if (!b_std[idx].empty()) fb[idx].resize(ntt_n);
                if (clens[idx] > 0u) fc[idx].resize(ntt_n);
            }
            const detail_ntt::NttMont64& mk = cache.mctx[k];
            const detail_ntt::TwiddleView tv = cache.get_twiddles(k, log_n);
            const uint64_t pk = mk.p;
            const uint64_t* p64 = cache.pow64_std[k];
            const uint64_t* p64s = cache.pow64_shoup[k];

            for (int idx = 0; idx < 4; ++idx) {
                if (!a_std[idx].empty()) {
                    for (size_t i = 0; i < a_std[idx].size(); ++i) {
                        fa[idx][i] = detail_ntt::uintn_mod_p(a_std[idx][i], pk, p64, p64s);
                    }
                    detail_ntt::ntt_dif_shoup(fa[idx].data(), log_n, mk, tv);
                }
                if (!b_std[idx].empty()) {
                    for (size_t i = 0; i < b_std[idx].size(); ++i) {
                        fb[idx][i] = detail_ntt::uintn_mod_p(b_std[idx][i], pk, p64, p64s);
                    }
                    detail_ntt::ntt_dif_shoup(fb[idx].data(), log_n, mk, tv);
                    for (size_t i = 0; i < ntt_n; ++i) {
                        if (fb[idx][i] >= pk) fb[idx][i] -= pk;
                    }
                }
            }

            auto pw_mac2 = [&](int a0, int b0, int a1, int b1, int c_idx) {
                if (clens[c_idx] == 0u) return;
                const bool has0 = !fa[a0].empty() && !fb[b0].empty();
                const bool has1 = !fa[a1].empty() && !fb[b1].empty();
                uint64_t* dst = fc[c_idx].data();
                if (has0 && has1) {
                    const uint64_t *p0 = fa[a0].data(), *q0 = fb[b0].data();
                    const uint64_t *p1 = fa[a1].data(), *q1 = fb[b1].data();
                    for (size_t i = 0; i < ntt_n; ++i) {
                        const uint64_t t0 = mk.mont_mul(p0[i], q0[i]);
                        const uint64_t t1 = mk.mont_mul(p1[i], q1[i]);
                        dst[i] = t0 + t1;
                    }
                } else if (has0) {
                    const uint64_t *p0 = fa[a0].data(), *q0 = fb[b0].data();
                    for (size_t i = 0; i < ntt_n; ++i) dst[i] = mk.mont_mul(p0[i], q0[i]);
                } else if (has1) {
                    const uint64_t *p1 = fa[a1].data(), *q1 = fb[b1].data();
                    for (size_t i = 0; i < ntt_n; ++i) dst[i] = mk.mont_mul(p1[i], q1[i]);
                }
                detail_ntt::ntt_dit_shoup(dst, log_n, mk, tv);
                res_mod[c_idx][k].assign(dst, dst + static_cast<std::ptrdiff_t>(clens[c_idx]));
            };
            pw_mac2(0, 0, 1, 2, 0);
            pw_mac2(0, 1, 1, 3, 1);
            pw_mac2(2, 0, 3, 2, 2);
            pw_mac2(2, 1, 3, 3, 3);
        });

        Mat2x2<N> C;
        PolyN<N>* cp[4] = {&C.m00, &C.m01, &C.m10, &C.m11};
        for (int c = 0; c < 4; ++c) {
            if (clens[c] > 0u) {
                detail_ntt::garner_crt_reconstruct(f, K, res_mod[c], clens[c], cp[c]->c);
                cp[c]->trim();
            }
        }
        return C;
    }

    Mat2x2<N> C;
    C.m00 = poly_add(f, poly_mul(f, A.m00, B.m00), poly_mul(f, A.m01, B.m10));
    C.m01 = poly_add(f, poly_mul(f, A.m00, B.m01), poly_mul(f, A.m01, B.m11));
    C.m10 = poly_add(f, poly_mul(f, A.m10, B.m00), poly_mul(f, A.m11, B.m10));
    C.m11 = poly_add(f, poly_mul(f, A.m10, B.m01), poly_mul(f, A.m11, B.m11));
    return C;
}

template <size_t N>
inline void mat_apply(const MontCtxN<N>& f, const Mat2x2<N>& M,
                      PolyN<N>& a, PolyN<N>& b) {
    auto mul_len = [](const PolyN<N>& x, const PolyN<N>& y) -> size_t {
        return (x.c.empty() || y.c.empty()) ? 0u : (x.c.size() + y.c.size() - 1u);
    };
    auto min_len = [](const PolyN<N>& x, const PolyN<N>& y) -> size_t {
        return (x.c.empty() || y.c.empty()) ? 0u : std::min(x.c.size(), y.c.size());
    };
    const size_t len0 = std::max(mul_len(M.m00, a), mul_len(M.m01, b));
    const size_t len1 = std::max(mul_len(M.m10, a), mul_len(M.m11, b));
    const size_t max_out = std::max(len0, len1);
    const size_t max_min_ab = std::max(
        std::max(min_len(M.m00, a), min_len(M.m01, b)),
        std::max(min_len(M.m10, a), min_len(M.m11, b)));

    if (N <= 6u && max_min_ab >= 128u && max_out >= 256u && max_out <= (size_t{1} << 26)) {
        size_t ntt_n = 1u;
        while (ntt_n < max_out) ntt_n <<= 1;
        const size_t log_n = detail_ntt::log2_pow2_ntt(ntt_n);
        const size_t mod_bits = detail_ntt::uintn_bitlen(f.mod);
        const size_t K = detail_ntt::select_ntt_primes(mod_bits, max_min_ab, /*two_prod_sum=*/true);

        const PolyN<N>* mp[4] = {&M.m00, &M.m01, &M.m10, &M.m11};
        std::vector<UIntN<N>> m_std[4], v_std[2];
        for (int idx = 0; idx < 4; ++idx) {
            m_std[idx].resize(mp[idx]->c.size());
            for (size_t i = 0; i < mp[idx]->c.size(); ++i) m_std[idx][i] = f.from_mont(mp[idx]->c[i]);
        }
        v_std[0].resize(a.c.size());
        for (size_t i = 0; i < a.c.size(); ++i) v_std[0][i] = f.from_mont(a.c[i]);
        v_std[1].resize(b.c.size());
        for (size_t i = 0; i < b.c.size(); ++i) v_std[1][i] = f.from_mont(b.c[i]);

        const size_t olens[2] = {len0, len1};
        detail_ntt::NttGlobalCache& cache = detail_ntt::global_ntt_cache();
        std::vector<std::vector<uint64_t>> res_mod[2];
        res_mod[0].resize(K);
        res_mod[1].resize(K);

        detail_ntt::parallel_for_ntt_primes(K, ntt_n, [&](size_t k) {
            std::vector<uint64_t> fm[4], fv[2], fo[2];
            for (int idx = 0; idx < 4; ++idx) if (!m_std[idx].empty()) fm[idx].resize(ntt_n);
            for (int idx = 0; idx < 2; ++idx) {
                if (!v_std[idx].empty()) fv[idx].resize(ntt_n);
                if (olens[idx] > 0u) fo[idx].resize(ntt_n);
            }
            const detail_ntt::NttMont64& mk = cache.mctx[k];
            const detail_ntt::TwiddleView tv = cache.get_twiddles(k, log_n);
            const uint64_t pk = mk.p;
            const uint64_t* p64 = cache.pow64_std[k];
            const uint64_t* p64s = cache.pow64_shoup[k];

            for (int idx = 0; idx < 4; ++idx) {
                if (!m_std[idx].empty()) {
                    for (size_t i = 0; i < m_std[idx].size(); ++i) {
                        fm[idx][i] = detail_ntt::uintn_mod_p(m_std[idx][i], pk, p64, p64s);
                    }
                    detail_ntt::ntt_dif_shoup(fm[idx].data(), log_n, mk, tv);
                }
            }
            for (int idx = 0; idx < 2; ++idx) {
                if (!v_std[idx].empty()) {
                    for (size_t i = 0; i < v_std[idx].size(); ++i) {
                        fv[idx][i] = detail_ntt::uintn_mod_p(v_std[idx][i], pk, p64, p64s);
                    }
                    detail_ntt::ntt_dif_shoup(fv[idx].data(), log_n, mk, tv);
                    for (size_t i = 0; i < ntt_n; ++i) {
                        if (fv[idx][i] >= pk) fv[idx][i] -= pk;
                    }
                }
            }

            auto pw_row = [&](int m0, int m1, int o_idx) {
                if (olens[o_idx] == 0u) return;
                const bool has0 = !fm[m0].empty() && !fv[0].empty();
                const bool has1 = !fm[m1].empty() && !fv[1].empty();
                uint64_t* dst = fo[o_idx].data();
                if (has0 && has1) {
                    const uint64_t *p0 = fm[m0].data(), *q0 = fv[0].data();
                    const uint64_t *p1 = fm[m1].data(), *q1 = fv[1].data();
                    for (size_t i = 0; i < ntt_n; ++i) {
                        const uint64_t t0 = mk.mont_mul(p0[i], q0[i]);
                        const uint64_t t1 = mk.mont_mul(p1[i], q1[i]);
                        dst[i] = t0 + t1;
                    }
                } else if (has0) {
                    const uint64_t *p0 = fm[m0].data(), *q0 = fv[0].data();
                    for (size_t i = 0; i < ntt_n; ++i) dst[i] = mk.mont_mul(p0[i], q0[i]);
                } else if (has1) {
                    const uint64_t *p1 = fm[m1].data(), *q1 = fv[1].data();
                    for (size_t i = 0; i < ntt_n; ++i) dst[i] = mk.mont_mul(p1[i], q1[i]);
                }
                detail_ntt::ntt_dit_shoup(dst, log_n, mk, tv);
                res_mod[o_idx][k].assign(dst, dst + static_cast<std::ptrdiff_t>(olens[o_idx]));
            };
            pw_row(0, 1, 0);
            pw_row(2, 3, 1);
        });

        PolyN<N> na, nb;
        if (olens[0] > 0u) {
            detail_ntt::garner_crt_reconstruct(f, K, res_mod[0], olens[0], na.c);
            na.trim();
        }
        if (olens[1] > 0u) {
            detail_ntt::garner_crt_reconstruct(f, K, res_mod[1], olens[1], nb.c);
            nb.trim();
        }
        a = std::move(na);
        b = std::move(nb);
        return;
    }

    PolyN<N> na = poly_add(f, poly_mul(f, M.m00, a), poly_mul(f, M.m01, b));
    PolyN<N> nb = poly_add(f, poly_mul(f, M.m10, a), poly_mul(f, M.m11, b));
    a = std::move(na);
    b = std::move(nb);
}

template <size_t N>
inline Mat2x2<N> poly_hgcd(const MontCtxN<N>& f, PolyN<N> a, PolyN<N> b) {
    const int da = a.deg();
    if (da < 0 || b.deg() >= da) throw std::invalid_argument("poly_hgcd: requires deg(a) > deg(b)");
    const int m = (da + 1) / 2;
    if (b.deg() < m || da <= 64) {
        Mat2x2<N> M = Mat2x2<N>::identity(f);
        while (b.deg() >= m) {
            PolyN<N> q, r;
            poly_divmod(f, a, b, q, r);
            Mat2x2<N> nm;
            nm.m00 = M.m10;
            nm.m01 = M.m11;
            nm.m10 = poly_sub(f, M.m00, poly_mul(f, q, M.m10));
            nm.m11 = poly_sub(f, M.m01, poly_mul(f, q, M.m11));
            M = std::move(nm);
            a = std::move(b);
            b = std::move(r);
        }
        return M;
    }
    const size_t cut = static_cast<size_t>(m);
    PolyN<N> a0 = poly_shift_down(a, cut);
    PolyN<N> b0 = poly_shift_down(b, cut);
    Mat2x2<N> M1 = poly_hgcd(f, a0, b0);
    mat_apply(f, M1, a, b);
    if (b.deg() < m) return M1;

    PolyN<N> q, r;
    poly_divmod(f, a, b, q, r);
    Mat2x2<N> Q;
    Q.m01.c = {f.one};
    Q.m10.c = {f.one};
    Q.m11 = poly_sub(f, {}, q);
    Mat2x2<N> M12 = mat_mul(f, Q, M1);
    a = std::move(b);
    b = std::move(r);
    if (b.deg() < m) return M12;

    const int k = 2 * m - a.deg();
    if (k <= 0) return M12;
    PolyN<N> a2 = poly_shift_down(a, static_cast<size_t>(k));
    PolyN<N> b2 = poly_shift_down(b, static_cast<size_t>(k));
    Mat2x2<N> M2 = poly_hgcd(f, a2, b2);
    return mat_mul(f, M2, M12);
}

template <size_t N>
inline std::vector<UIntN<N>> bm_hgcd_gfr_n(const MontCtxN<N>& f, const std::vector<UIntN<N>>& s) {
    const size_t n2 = s.size();
    if (n2 == 0) return {f.one};
    if (n2 <= 128) return berlekamp_massey_gfr_n(f, s);

    PolyN<N> r0, r1;
    r0.c.assign(n2 + 1, UIntN<N>::zero());
    r0.c[n2] = f.one;
    r1.c = s;
    r1.trim();
    if (r1.is_zero()) return {f.one};

    const int half = static_cast<int>(n2 / 2);
    Mat2x2<N> T = Mat2x2<N>::identity(f);
    while (r1.deg() >= half) {
        if (r1.deg() > half + 16 && r0.deg() >= 2 * half && r0.deg() > 128) {
            Mat2x2<N> M = poly_hgcd(f, r0, r1);
            mat_apply(f, M, r0, r1);
            T = mat_mul(f, M, T);
            if (r1.deg() < half) break;
        }
        PolyN<N> q, r;
        poly_divmod(f, r0, r1, q, r);
        Mat2x2<N> nm;
        nm.m00 = T.m10;
        nm.m01 = T.m11;
        nm.m10 = poly_sub(f, T.m00, poly_mul(f, q, T.m10));
        nm.m11 = poly_sub(f, T.m01, poly_mul(f, q, T.m11));
        T = std::move(nm);
        r0 = std::move(r1);
        r1 = std::move(r);
    }
    PolyN<N> C = T.m11;
    C.trim();
    if (C.is_zero() || C.c[0].is_zero()) {
        return berlekamp_massey_gfr_n(f, s);
    }
    const auto inv0 = f.inv_mod(C.c[0]);
    for (auto& coef : C.c) coef = f.mul(coef, inv0);
    const size_t deg_c = static_cast<size_t>(std::max(0, C.deg()));
    const size_t deg_r_plus1 = r1.is_zero() ? 0u : static_cast<size_t>(r1.deg() + 1);
    const size_t L = std::max(deg_c, deg_r_plus1);
    C.c.resize(L + 1u, UIntN<N>::zero());
    return C.c;
}

} // namespace bwc_gfr
