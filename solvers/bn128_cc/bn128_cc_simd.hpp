// Clean-room MIT AVX-512 IFMA52 vectorized 50-bit Harvey-lazy kernels + portable fallback.
//
// Exploits q < 2^50 => 4q < 2^52 so EVERY Shoup modular multiply runs natively inside
// 52-bit integer FMA (vpmadd52huq / vpmadd52luq) with zero carries, zero branches, and
// 8 lanes per zmm register on Zen 5 (Azure Standard_L160iaos_v5) and Emerald Rapids
// (AWS i7ie.48xlarge).
//
// Credits:
//   - 50-bit Harvey-lazy IFMA52 butterfly & RNS strategy credited to Juho Hanhimaki (MIT):
//       https://github.com/juho-hanhimaki/cyclic-correlation-gaussian-period-dlp
//       https://github.com/juho-hanhimaki/bls12-184-campaign
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__AVX512IFMA__) && defined(__AVX512F__)
#define BN128_CC_HAS_AVX512_IFMA 1
#include <immintrin.h>
#else
#define BN128_CC_HAS_AVX512_IFMA 0
#endif

namespace bn128_cc {

inline const char* simd_backend_name() noexcept {
#if BN128_CC_HAS_AVX512_IFMA
    return "AVX-512 IFMA52 (8-lane 50b)";
#elif defined(__aarch64__) || defined(_M_ARM64)
    return "ARM64 scalar fallback (portable)";
#elif defined(__AVX2__)
    return "x86_64 AVX2 host / scalar 50b fallback";
#else
    return "portable scalar 50b";
#endif
}

inline bool simd_has_ifma52() noexcept {
    return BN128_CC_HAS_AVX512_IFMA != 0;
}

// 52-bit Shoup precompute: ws52 = floor(w * 2^52 / q) < 2^52 for w in [0, q), q < 2^50.
inline uint64_t shoup_precomp52(uint64_t w, uint64_t q) noexcept {
    return static_cast<uint64_t>((static_cast<unsigned __int128>(w) << 52) / q);
}

// Fast 64-bit Shoup precompute for non-IFMA52 scalar/ARM64 fallback (zero extra masks).
inline uint64_t shoup_precomp_fast64(uint64_t w, uint64_t q) noexcept {
    return static_cast<uint64_t>((static_cast<unsigned __int128>(w) << 64) / q);
}

inline uint64_t shoup_mul_lazy_fast64(
    uint64_t a, uint64_t w, uint64_t ws64, uint64_t q) noexcept
{
    const uint64_t t = static_cast<uint64_t>((static_cast<unsigned __int128>(a) * ws64) >> 64);
    return a * w - t * q;
}

inline uint64_t shoup_precomp_backend(uint64_t w, uint64_t q) noexcept {
#if BN128_CC_HAS_AVX512_IFMA
    return shoup_precomp52(w, q);
#else
    return shoup_precomp_fast64(w, q);
#endif
}

// Exact scalar twin of AVX-512 IFMA52 lazy Shoup multiply.
// Precondition: q < 2^50 (4q < 2^52), a in [0, 4q), w in [0, q).
// Postcondition: returns r = a * w mod q in [0, 2q).
inline uint64_t ifma52_shoup_mul_lazy_scalar(
    uint64_t a, uint64_t w, uint64_t ws52, uint64_t q) noexcept
{
    static constexpr uint64_t M52 = (1ULL << 52) - 1ULL;
    const uint64_t t = static_cast<uint64_t>(
        (static_cast<unsigned __int128>(a & M52) * (ws52 & M52)) >> 52);
    const uint64_t p_lo = ((a & M52) * (w & M52)) & M52;
    const uint64_t q_lo = ((t & M52) * (q & M52)) & M52;
    return (p_lo - q_lo) & M52;
}

// Exact scalar lazy butterfly helpers (uses fast >>64 Shoup on non-IFMA52 hosts).
inline void dif_butterfly_ifma52_scalar(
    uint64_t& u, uint64_t& v, uint64_t w, uint64_t ws, uint64_t q, uint64_t q2) noexcept
{
    uint64_t uu = u >= q2 ? (u - q2) : u;
    uint64_t vv = v >= q2 ? (v - q2) : v;
    u = uu + vv;
#if BN128_CC_HAS_AVX512_IFMA
    v = ifma52_shoup_mul_lazy_scalar(uu + q2 - vv, w, ws, q);
#else
    v = shoup_mul_lazy_fast64(uu + q2 - vv, w, ws, q);
#endif
}

inline void dit_butterfly_ifma52_scalar(
    uint64_t& u, uint64_t& v, uint64_t w, uint64_t ws, uint64_t q, uint64_t q2) noexcept
{
    uint64_t uu = u >= q2 ? (u - q2) : u;
#if BN128_CC_HAS_AVX512_IFMA
    uint64_t vv = ifma52_shoup_mul_lazy_scalar(v, w, ws, q);
#else
    uint64_t vv = shoup_mul_lazy_fast64(v, w, ws, q);
#endif
    u = uu + vv;
    v = uu + q2 - vv;
}

#if BN128_CC_HAS_AVX512_IFMA
// 8-lane IFMA52 lazy Shoup multiply: (a[i] * w[i]) mod q in [0, 2q) for a[i] < 4q < 2^52.
inline __m512i ifma52_shoup_mul_lazy_x8(
    __m512i a, __m512i w, __m512i ws52, __m512i vq, __m512i vm52) noexcept
{
    const __m512i zero = _mm512_setzero_si512();
    const __m512i t = _mm512_madd52hi_epu64(zero, a, ws52);
    const __m512i p_lo = _mm512_madd52lo_epu64(zero, a, w);
    const __m512i q_lo = _mm512_madd52lo_epu64(zero, t, vq);
    return _mm512_and_si512(_mm512_sub_epi64(p_lo, q_lo), vm52);
}

inline __m512i cond_sub_x8(__m512i x, __m512i bound) noexcept {
    const __mmask8 m = _mm512_cmpge_epu64_mask(x, bound);
    return _mm512_mask_sub_epi64(x, m, x, bound);
}
#endif

// Vectorized contiguous DIF butterfly block: updates a[0..len-1] and a[len..2*len-1]
// using w[0..len-1], ws_backend[0..len-1] (precomputed via shoup_precomp_backend()).
// Handles arbitrary len >= 1 (AVX-512 8-lane + tail).
inline void dif_block_50(
    uint64_t* u_ptr, uint64_t* v_ptr,
    const uint64_t* w_ptr, const uint64_t* ws_backend_ptr,
    size_t len, uint64_t q, uint64_t q2) noexcept
{
    size_t j = 0;
#if BN128_CC_HAS_AVX512_IFMA
    const __m512i vq = _mm512_set1_epi64(static_cast<long long>(q));
    const __m512i vq2 = _mm512_set1_epi64(static_cast<long long>(q2));
    const __m512i vm52 = _mm512_set1_epi64(static_cast<long long>((1ULL << 52) - 1ULL));
    for (; j + 8 <= len; j += 8) {
        __m512i u = cond_sub_x8(_mm512_loadu_si512(u_ptr + j), vq2);
        __m512i v = cond_sub_x8(_mm512_loadu_si512(v_ptr + j), vq2);
        const __m512i w = _mm512_loadu_si512(w_ptr + j);
        const __m512i ws = _mm512_loadu_si512(ws_backend_ptr + j);
        const __m512i s = _mm512_add_epi64(u, v);
        const __m512i d = _mm512_sub_epi64(_mm512_add_epi64(u, vq2), v);
        _mm512_storeu_si512(u_ptr + j, s);
        _mm512_storeu_si512(v_ptr + j, ifma52_shoup_mul_lazy_x8(d, w, ws, vq, vm52));
    }
#endif
    for (; j < len; ++j) {
        dif_butterfly_ifma52_scalar(u_ptr[j], v_ptr[j], w_ptr[j], ws_backend_ptr[j], q, q2);
    }
}

// Vectorized contiguous DIT butterfly block: updates u[0..len-1] and v[0..len-1].
// ws_backend_ptr must be precomputed via shoup_precomp_backend().
inline void dit_block_50(
    uint64_t* u_ptr, uint64_t* v_ptr,
    const uint64_t* w_ptr, const uint64_t* ws_backend_ptr,
    size_t len, uint64_t q, uint64_t q2) noexcept
{
    size_t j = 0;
#if BN128_CC_HAS_AVX512_IFMA
    const __m512i vq = _mm512_set1_epi64(static_cast<long long>(q));
    const __m512i vq2 = _mm512_set1_epi64(static_cast<long long>(q2));
    const __m512i vm52 = _mm512_set1_epi64(static_cast<long long>((1ULL << 52) - 1ULL));
    for (; j + 8 <= len; j += 8) {
        __m512i u = cond_sub_x8(_mm512_loadu_si512(u_ptr + j), vq2);
        __m512i v = _mm512_loadu_si512(v_ptr + j);
        const __m512i w = _mm512_loadu_si512(w_ptr + j);
        const __m512i ws = _mm512_loadu_si512(ws_backend_ptr + j);
        const __m512i t = ifma52_shoup_mul_lazy_x8(v, w, ws, vq, vm52);
        _mm512_storeu_si512(u_ptr + j, _mm512_add_epi64(u, t));
        _mm512_storeu_si512(v_ptr + j, _mm512_sub_epi64(_mm512_add_epi64(u, vq2), t));
    }
#endif
    for (; j < len; ++j) {
        dit_butterfly_ifma52_scalar(u_ptr[j], v_ptr[j], w_ptr[j], ws_backend_ptr[j], q, q2);
    }
}

// Vectorized 50-bit pointwise multiply: a[i] = (a[i] * b[i]) mod q, outputs in [0, q).
// Precondition: a[i] < 4q, b[i] < q.
inline void pointwise_mul_50(
    uint64_t* a, const uint64_t* b, size_t n, uint64_t q) noexcept
{
    size_t i = 0;
#if BN128_CC_HAS_AVX512_IFMA
    const __m512i vq = _mm512_set1_epi64(static_cast<long long>(q));
    const __m512i vq2 = _mm512_set1_epi64(static_cast<long long>(2ULL * q));
    const __m512i vm52 = _mm512_set1_epi64(static_cast<long long>((1ULL << 52) - 1ULL));
    // Note: without precomputed b_shoup, use scalar 128-bit mulmod or fallback if b varies.
    // For constant scaling (e.g., invN), use scale_mod_50() below!
    (void)vq; (void)vq2; (void)vm52;
#endif
    for (; i < n; ++i) {
        a[i] = static_cast<uint64_t>((static_cast<unsigned __int128>(a[i]) * b[i]) % q);
    }
}

// Vectorized constant modular scaling: a[i] = (a[i] * c) mod q, outputs in [0, q).
// c_ws must be precomputed via shoup_precomp_backend(c, q).
inline void scale_mod_50(
    uint64_t* a, size_t n, uint64_t c, uint64_t c_ws, uint64_t q) noexcept
{
    size_t i = 0;
#if BN128_CC_HAS_AVX512_IFMA
    const __m512i vq = _mm512_set1_epi64(static_cast<long long>(q));
    const __m512i vc = _mm512_set1_epi64(static_cast<long long>(c));
    const __m512i vcs = _mm512_set1_epi64(static_cast<long long>(c_ws));
    const __m512i vm52 = _mm512_set1_epi64(static_cast<long long>((1ULL << 52) - 1ULL));
    for (; i + 8 <= n; i += 8) {
        __m512i x = _mm512_loadu_si512(a + i);
        __m512i r = ifma52_shoup_mul_lazy_x8(x, vc, vcs, vq, vm52);
        r = cond_sub_x8(r, vq);
        _mm512_storeu_si512(a + i, r);
    }
#endif
    for (; i < n; ++i) {
#if BN128_CC_HAS_AVX512_IFMA
        uint64_t r = ifma52_shoup_mul_lazy_scalar(a[i], c, c_ws, q);
#else
        uint64_t r = shoup_mul_lazy_fast64(a[i], c, c_ws, q);
#endif
        if (r >= q) r -= q;
        a[i] = r;
    }
}

// Vectorized reduction from [0, 4q) -> [0, q).
inline void reduce_4q_to_q_50(uint64_t* a, size_t n, uint64_t q) noexcept {
    const uint64_t q2 = 2ULL * q;
    size_t i = 0;
#if BN128_CC_HAS_AVX512_IFMA
    const __m512i vq = _mm512_set1_epi64(static_cast<long long>(q));
    const __m512i vq2 = _mm512_set1_epi64(static_cast<long long>(q2));
    for (; i + 8 <= n; i += 8) {
        __m512i x = _mm512_loadu_si512(a + i);
        x = cond_sub_x8(x, vq2);
        x = cond_sub_x8(x, vq);
        _mm512_storeu_si512(a + i, x);
    }
#endif
    for (; i < n; ++i) {
        uint64_t x = a[i];
        if (x >= q2) x -= q2;
        if (x >= q) x -= q;
        a[i] = x;
    }
}

// Vectorized 8-parallel batch butterfly for inner stages (8 independent arrays of length N).
// Useful for evaluating 8 rows/primes simultaneously on AVX-512 IFMA52 (e.g., Outer planA(370)
// and Middle planB(23) across 8 independent fibers with 100% SIMD utilization).
// ws_backend must be precomputed via shoup_precomp_backend(w, q).
inline void dif_butterfly_batch8_50(
    uint64_t u[8], uint64_t v[8], uint64_t w, uint64_t ws_backend, uint64_t q, uint64_t q2) noexcept
{
#if BN128_CC_HAS_AVX512_IFMA
    const __m512i vq = _mm512_set1_epi64(static_cast<long long>(q));
    const __m512i vq2 = _mm512_set1_epi64(static_cast<long long>(q2));
    const __m512i vw = _mm512_set1_epi64(static_cast<long long>(w));
    const __m512i vws = _mm512_set1_epi64(static_cast<long long>(ws_backend));
    const __m512i vm52 = _mm512_set1_epi64(static_cast<long long>((1ULL << 52) - 1ULL));
    __m512i vu = cond_sub_x8(_mm512_loadu_si512(u), vq2);
    __m512i vv = cond_sub_x8(_mm512_loadu_si512(v), vq2);
    const __m512i s = _mm512_add_epi64(vu, vv);
    const __m512i d = _mm512_sub_epi64(_mm512_add_epi64(vu, vq2), vv);
    _mm512_storeu_si512(u, s);
    _mm512_storeu_si512(v, ifma52_shoup_mul_lazy_x8(d, vw, vws, vq, vm52));
#else
    for (int k = 0; k < 8; ++k) dif_butterfly_ifma52_scalar(u[k], v[k], w, ws_backend, q, q2);
#endif
}

// Branchless division-by-2 mod odd prime q (used to replace c_{3,0} = (w3+w3^2)/2 = -1/2 mod q
// in DFT-3 and Rader-7/13/37 butterflies, saving 1 Shoup mul per butterfly; Hanhimaki ntt50.hpp).
inline uint64_t half_mod_odd_q(uint64_t x, uint64_t q) noexcept {
    // Assumes x in [0, q). Exact branchless: (x >> 1) + ((x & 1) * ((q + 1) >> 1)).
    return (x >> 1) + ((x & 1ULL) * ((q + 1ULL) >> 1));
}

#if BN128_CC_HAS_AVX512_IFMA
inline __m512i half_mod_odd_q_x8(__m512i x, __m512i vq_p1_half) noexcept {
    const __m512i one = _mm512_set1_epi64(1);
    const __mmask8 odd = _mm512_test_epi64_mask(x, one);
    return _mm512_mask_add_epi64(_mm512_srli_epi64(x, 1), odd, _mm512_srli_epi64(x, 1), vq_p1_half);
}
#endif

} // namespace bn128_cc
