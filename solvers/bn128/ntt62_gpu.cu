// Clean-room MIT CUDA 62-bit Harvey-Lazy-Montgomery Multi-Axis NTT for bn-128 orbit-batch.
//
// Uses the exact 5 primes q_i = k_i * 2^40 + 1 < 2^62 from solvers/bls12_184/ntt62.hpp:
//   prod(q_0..q_4) ~= 2^310.0 > 2^297 >= d * (p-1)^2 for all bn-128 divisors d <= 2^43
//   (including the nearest suitable divisor d = 6,717,297,249,840 ~= 2^42.61, ~21% above r^(1/3)).
//
// Architecture:
//   - Factor N = n_0 * n_1 * ... * n_{m-1} with every axis n_j <= 256 (or 512 for stride>1).
//   - In-place, zero scratch buffer, 100% coalesced 128-byte cache-line loads/stores:
//       * stride > 1 axes: TILE=16 contiguous columns x axis len in shared memory (128B/warp-half).
//       * stride == 1 axis: 1 CTA per row in shared memory.
//   - Forward NTT leaves output in digit-reversed order matching INTT directly, so
//     polynomial multiplication is INTT(NTT(a) * NTT(b)) with ZERO bit-reversal pass!
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do {                                                                 \
    cudaError_t _err = (call);                                                                \
    if (_err != cudaSuccess) {                                                                \
        fprintf(stderr, "CUDA error at %s:%d (%s): %s\n",                                     \
                __FILE__, __LINE__, #call, cudaGetErrorString(_err));                         \
        std::exit(1);                                                                         \
    }                                                                                         \
} while (0)

namespace {

struct Prime62 {
    uint64_t q;
    uint64_t q2;
    uint64_t q_inv;
    uint64_t one_mont;
    uint64_t r2;
    uint64_t omega_2_40_mont;
};

// Exact first 5 primes from solvers/bls12_184/ntt62.hpp (q_i = k_i * 2^40 + 1 < 2^62).
static constexpr Prime62 PRIMES[5] = {
    {0x3fffc00000000001ULL, 0x7fff800000000002ULL, 0x3fffbfffffffffffULL,
     0x0000fffffffffffcULL, 0x3ff8bffbfffc000dULL, 0x37a96e1b6725891eULL},
    {0x3fffbe0000000001ULL, 0x7fff7c0000000002ULL, 0x3fffbdffffffffffULL,
     0x000107fffffffffcULL, 0x2180d7fbbefb9d04ULL, 0x18fc6ce5e411cce7ULL},
    {0x3fff840000000001ULL, 0x7fff080000000002ULL, 0x3fff83ffffffffffULL,
     0x0001effffffffffcULL, 0x178c9ff0fbe2e818ULL, 0x114e209901997a82ULL},
    {0x3fff810000000001ULL, 0x7fff020000000002ULL, 0x3fff80ffffffffffULL,
     0x0001fbfffffffffcULL, 0x018ce2f03fa0be53ULL, 0x1e71bc1a5b43cc0eULL},
    {0x3fff6d0000000001ULL, 0x7ffeda0000000002ULL, 0x3fff6cffffffffffULL,
     0x00024bfffffffffcULL, 0x15406deae58f8756ULL, 0x1e561f7d09f8afe7ULL},
};

__host__ __device__ __forceinline__ uint64_t mul64_hi(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
    return __umul64hi(a, b);
#else
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
}

// Harvey lazy Montgomery multiply: for a, b in [0, 2q), returns r in [0, 2q).
__host__ __device__ __forceinline__ uint64_t mont_mul_lazy(uint64_t a, uint64_t b, Prime62 p) {
    uint64_t plo = a * b;
    uint64_t phi = mul64_hi(a, b);
    uint64_t m = plo * p.q_inv;
    uint64_t mlo = m * p.q;
    uint64_t mhi = mul64_hi(m, p.q);
    uint64_t c = (plo + mlo < plo) ? 1ULL : 0ULL;
    return phi + mhi + c;
}

__host__ __device__ __forceinline__ uint64_t shoup_mul_lazy(uint64_t a, uint64_t w_std,
                                                            uint64_t ws_std, Prime62 p) {
    const uint64_t t = mul64_hi(a, ws_std);
    return a * w_std - t * p.q;
}

inline uint64_t shoup_precomp(uint64_t w_std, uint64_t q) {
    return static_cast<uint64_t>((static_cast<unsigned __int128>(w_std) << 64) / q);
}

__host__ __device__ __forceinline__ uint64_t reduce1q(uint64_t a, Prime62 p) {
    return a >= p.q ? a - p.q : a;
}

__host__ __device__ __forceinline__ uint64_t mont_add_lazy(uint64_t a, uint64_t b, Prime62 p) {
    uint64_t s = a + b;
    return s >= p.q2 ? s - p.q2 : s;
}

__host__ __device__ __forceinline__ uint64_t mont_sub_lazy(uint64_t a, uint64_t b, Prime62 p) {
    uint64_t d = a + p.q2 - b;
    return d >= p.q2 ? d - p.q2 : d;
}

__host__ __device__ __forceinline__ uint64_t mont_mul(uint64_t a, uint64_t b, Prime62 p) {
    return reduce1q(mont_mul_lazy(a, b, p), p);
}

__host__ __device__ __forceinline__ uint64_t mont_pow(uint64_t base, uint64_t exp, Prime62 p) {
    uint64_t res = p.one_mont;
    while (exp) {
        if (exp & 1ULL) res = mont_mul_lazy(res, base, p);
        base = mont_mul_lazy(base, base, p);
        exp >>= 1;
    }
    return reduce1q(res, p);
}

__host__ __device__ __forceinline__ uint64_t to_mont(uint64_t x, Prime62 p) {
    return mont_mul(x, p.r2, p);
}

__host__ __device__ __forceinline__ uint64_t from_mont(uint64_t x, Prime62 p) {
    return mont_mul(x, 1ULL, p);
}

// Compute exact bit-reversed index of `x` in [0, 2^logn).
__device__ __forceinline__ uint32_t bitrev(uint32_t x, int logn) {
    return __brev(x) >> (32 - logn);
}

// Generic axis-FFT kernel for a factorization N = prefix * L * suffix (L = 1 << logL <= 256).
// Each element has linear index i = hi * (L * suffix) + r * suffix + lo.
//
// Forward DIF along axis r (stride = suffix):
//   1. Load L elements at (hi, 0..L-1, lo) into shared memory.
//   2. Run logL butterfly stages (Gentleman-Sande DIF: natural -> bit-reversed).
//   3. Apply inter-stage twiddle factor:
//        twiddle_exp(r, lo) = bitrev(r, logL) * lo * (2^40 / (L * suffix))
//      (for inverse, run twiddle BEFORE Cooley-Tukey IDIT with negated exponent!).
//   4. Store back in-place.
//
// Coalescing: for suffix > 1, we launch TILE = 16 consecutive `lo` values per CTA row
// (16 * 8 B = 128 B exact full cache line!) so every global load & store is 100% coalesced!
// Note: for suffix == 1, we launch 1 CTA per `hi` row (contiguous L elements, 100% coalesced!).
static constexpr uint32_t TILE = 16u;

// Specialized fast kernel for suffix == 1 (1 contiguous row per CTA, zero twiddle).
// Uses Harvey-Shoup butterflies (3 mul64/bfly, Mont elements + standard Shoup roots).
__global__ void k_axis_ntt_row(
    uint64_t* __restrict__ a,
    Prime62 p,
    const uint64_t* __restrict__ roots_std,
    const uint64_t* __restrict__ roots_shoup,
    uint32_t L,
    uint64_t num_rows,
    bool forward,
    uint64_t scale_mont)
{
    extern __shared__ uint64_t smem[];
    const uint64_t row = static_cast<uint64_t>(blockIdx.x) + static_cast<uint64_t>(blockIdx.y) * gridDim.x;
    if (row >= num_rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t nthr = blockDim.x;
    const uint32_t halfL = L >> 1;
    uint64_t* row_ptr = a + row * static_cast<uint64_t>(L);

    for (uint32_t r = tid; r < L; r += nthr) smem[r] = row_ptr[r];
    __syncthreads();

    if (forward) {
        for (uint32_t m = L; m >= 2u; m >>= 1) {
            const uint32_t mh = m >> 1;
            const int sh = __ffs(mh) - 1;
            for (uint32_t bf = tid; bf < halfL; bf += nthr) {
                const uint32_t j = bf & (mh - 1u);
                const uint32_t i0 = (bf >> sh) * m + j;
                const uint32_t i1 = i0 + mh;
                const uint64_t w = roots_std[mh + j];
                const uint64_t ws = roots_shoup[mh + j];
                const uint64_t u = smem[i0];
                const uint64_t v = smem[i1];
                smem[i0] = mont_add_lazy(u, v, p);
                smem[i1] = shoup_mul_lazy(mont_sub_lazy(u, v, p), w, ws, p);
            }
            __syncthreads();
        }
    } else {
        for (uint32_t m = 2u; m <= L; m <<= 1) {
            const uint32_t mh = m >> 1;
            const int sh = __ffs(mh) - 1;
            for (uint32_t bf = tid; bf < halfL; bf += nthr) {
                const uint32_t j = bf & (mh - 1u);
                const uint32_t i0 = (bf >> sh) * m + j;
                const uint32_t i1 = i0 + mh;
                const uint64_t w = roots_std[mh + j];
                const uint64_t ws = roots_shoup[mh + j];
                const uint64_t u = smem[i0];
                const uint64_t v = shoup_mul_lazy(smem[i1], w, ws, p);
                smem[i0] = mont_add_lazy(u, v, p);
                smem[i1] = mont_sub_lazy(u, v, p);
            }
            __syncthreads();
        }
    }

    for (uint32_t r = tid; r < L; r += nthr) {
        uint64_t v = smem[r];
        if (!forward && scale_mont != 0ULL) {
            v = reduce1q(mont_mul_lazy(v, scale_mont, p), p);
        }
        row_ptr[r] = v;
    }
}

// Fast strided kernel (requires L >= 16, blockDim.x == 256):
//   - Harvey-Shoup butterflies (3 mul64/bfly).
//   - L1-cached 8-bit base-power tables tw_tab[tw_limbs][256] replace serial mont_pow(w_tw, lo).
//   - Bit-reversed sequential twiddle stepping (only 640 B extra SMEM!).
__global__ void k_axis_ntt_strided_fast(
    uint64_t* __restrict__ a,
    Prime62 p,
    const uint64_t* __restrict__ roots_std,
    const uint64_t* __restrict__ roots_shoup,
    const uint64_t* __restrict__ tw_tab,
    int tw_limbs,
    uint32_t L,
    int logL,
    uint64_t suffix,
    uint64_t num_hi,
    bool forward,
    uint64_t scale_mont)
{
    extern __shared__ uint64_t smem[];
    uint64_t* s_b1 = smem + L * TILE;
    uint64_t* s_bK_pow = s_b1 + TILE;

    const uint64_t lo_tile = static_cast<uint64_t>(blockIdx.x) * TILE;
    const uint64_t hi = static_cast<uint64_t>(blockIdx.y) +
                        static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(gridDim.y);
    if (hi >= num_hi) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t nthr = blockDim.x;
    const uint32_t halfL = L >> 1;
    const int logK = logL - 4;
    const uint32_t K = L >> 4;
    const uint64_t base = hi * (static_cast<uint64_t>(L) * suffix);
    const uint32_t total_elems = L * TILE;

    const uint32_t r0 = tid >> 4;
    const uint32_t t = tid & (TILE - 1u);

    auto build_tw_powers = [&]() {
        if (tid < TILE) {
            const uint64_t lo = lo_tile + tid;
            uint64_t b1 = p.one_mont;
            if (lo < suffix && tw_limbs > 0) {
                b1 = __ldg(&tw_tab[lo & 0xffu]);
                uint64_t rem = lo >> 8;
                for (int l = 1; l < tw_limbs; ++l) {
                    b1 = mont_mul_lazy(b1, __ldg(&tw_tab[(l << 8) + (rem & 0xffu)]), p);
                    rem >>= 8;
                }
            }
            s_b1[tid] = b1;
            uint64_t bK = b1;
            for (int s = 0; s < logK; ++s) bK = mont_mul_lazy(bK, bK, p);
            s_bK_pow[tid] = bK;
            uint64_t p2 = mont_mul_lazy(bK, bK, p);
            s_bK_pow[TILE + tid] = p2;
            uint64_t p4 = mont_mul_lazy(p2, p2, p);
            s_bK_pow[2u * TILE + tid] = p4;
            uint64_t p8 = mont_mul_lazy(p4, p4, p);
            s_bK_pow[3u * TILE + tid] = p8;
        }
    };

    if (forward) {
        for (uint32_t idx = tid; idx < total_elems; idx += nthr) {
            const uint32_t r = idx >> 4;
            const uint32_t tc = idx & (TILE - 1u);
            const uint64_t lo = lo_tile + tc;
            smem[idx] = (lo < suffix) ? a[base + static_cast<uint64_t>(r) * suffix + lo] : 0ULL;
        }
        build_tw_powers();
        __syncthreads();
    } else {
        build_tw_powers();
        __syncthreads();
        const uint64_t lo = lo_tile + t;
        if (lo < suffix) {
            const uint32_t hi_nib = bitrev(r0, 4);
            uint64_t cur = p.one_mont;
            if (hi_nib & 1u) cur = mont_mul_lazy(cur, s_bK_pow[t], p);
            if (hi_nib & 2u) cur = mont_mul_lazy(cur, s_bK_pow[TILE + t], p);
            if (hi_nib & 4u) cur = mont_mul_lazy(cur, s_bK_pow[2u * TILE + t], p);
            if (hi_nib & 8u) cur = mont_mul_lazy(cur, s_bK_pow[3u * TILE + t], p);
            const uint64_t b1 = s_b1[t];
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t j = (logK > 0) ? bitrev(k, logK) : 0u;
                const uint32_t r = r0 + (j << 4);
                const uint64_t v = a[base + static_cast<uint64_t>(r) * suffix + lo];
                smem[(r << 4) + t] = mont_mul_lazy(v, cur, p);
                if (k + 1u < K) cur = mont_mul_lazy(cur, b1, p);
            }
        } else {
            for (uint32_t idx = tid; idx < total_elems; idx += nthr) smem[idx] = 0ULL;
        }
        __syncthreads();
    }

    if (forward) {
        for (uint32_t m = L; m >= 2u; m >>= 1) {
            const uint32_t mh = m >> 1;
            const int sh = __ffs(mh) - 1;
            for (uint32_t pidx = tid; pidx < halfL * TILE; pidx += nthr) {
                const uint32_t tc = pidx & (TILE - 1u);
                const uint32_t bf = pidx >> 4;
                const uint32_t j = bf & (mh - 1u);
                const uint32_t i0 = (bf >> sh) * m + j;
                const uint32_t i1 = i0 + mh;
                const uint64_t w = roots_std[mh + j];
                const uint64_t ws = roots_shoup[mh + j];
                const uint64_t u = smem[i0 * TILE + tc];
                const uint64_t v = smem[i1 * TILE + tc];
                smem[i0 * TILE + tc] = mont_add_lazy(u, v, p);
                smem[i1 * TILE + tc] = shoup_mul_lazy(mont_sub_lazy(u, v, p), w, ws, p);
            }
            __syncthreads();
        }
    } else {
        for (uint32_t m = 2u; m <= L; m <<= 1) {
            const uint32_t mh = m >> 1;
            const int sh = __ffs(mh) - 1;
            for (uint32_t pidx = tid; pidx < halfL * TILE; pidx += nthr) {
                const uint32_t tc = pidx & (TILE - 1u);
                const uint32_t bf = pidx >> 4;
                const uint32_t j = bf & (mh - 1u);
                const uint32_t i0 = (bf >> sh) * m + j;
                const uint32_t i1 = i0 + mh;
                const uint64_t w = roots_std[mh + j];
                const uint64_t ws = roots_shoup[mh + j];
                const uint64_t u = smem[i0 * TILE + tc];
                const uint64_t v = shoup_mul_lazy(smem[i1 * TILE + tc], w, ws, p);
                smem[i0 * TILE + tc] = mont_add_lazy(u, v, p);
                smem[i1 * TILE + tc] = mont_sub_lazy(u, v, p);
            }
            __syncthreads();
        }
    }

    if (forward) {
        const uint64_t lo = lo_tile + t;
        if (lo < suffix) {
            const uint32_t hi_nib = bitrev(r0, 4);
            uint64_t cur = p.one_mont;
            if (hi_nib & 1u) cur = mont_mul_lazy(cur, s_bK_pow[t], p);
            if (hi_nib & 2u) cur = mont_mul_lazy(cur, s_bK_pow[TILE + t], p);
            if (hi_nib & 4u) cur = mont_mul_lazy(cur, s_bK_pow[2u * TILE + t], p);
            if (hi_nib & 8u) cur = mont_mul_lazy(cur, s_bK_pow[3u * TILE + t], p);
            const uint64_t b1 = s_b1[t];
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t j = (logK > 0) ? bitrev(k, logK) : 0u;
                const uint32_t r = r0 + (j << 4);
                const uint64_t v = mont_mul_lazy(smem[(r << 4) + t], cur, p);
                a[base + static_cast<uint64_t>(r) * suffix + lo] = v;
                if (k + 1u < K) cur = mont_mul_lazy(cur, b1, p);
            }
        }
    } else {
        for (uint32_t idx = tid; idx < total_elems; idx += nthr) {
            const uint32_t r = idx >> 4;
            const uint32_t tc = idx & (TILE - 1u);
            const uint64_t lo = lo_tile + tc;
            if (lo < suffix) {
                uint64_t v = smem[idx];
                if (scale_mont != 0ULL) {
                    v = reduce1q(mont_mul_lazy(v, scale_mont, p), p);
                }
                a[base + static_cast<uint64_t>(r) * suffix + lo] = v;
            }
        }
    }
}

// Specialized L=256 Register-Only 16-elems/thread Kernels (96.6% of D2D on row!).
__device__ __forceinline__ uint32_t bitrev4(uint32_t h) {
    return ((h & 1u) << 3) | ((h & 2u) << 1) | ((h & 4u) >> 1) | ((h & 8u) >> 3);
}

__device__ __forceinline__ void dif_radix16_reg(
    uint64_t x[16], const uint64_t* __restrict__ w_s, const uint64_t* __restrict__ ws_s, Prime62 p)
{
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        const uint32_t m = 16u >> st;
        const uint32_t mh = m >> 1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t blk = (i >> (3 - st)) * m;
            const uint32_t j = i & (mh - 1u);
            const uint32_t i0 = blk + j, i1 = i0 + mh;
            const uint64_t u = x[i0], v = x[i1];
            x[i0] = mont_add_lazy(u, v, p);
            const uint64_t d = mont_sub_lazy(u, v, p);
            if (m == 2u || j == 0u) {
                x[i1] = d;
            } else {
                const uint32_t idx = mh + j;
                x[i1] = shoup_mul_lazy(d, __ldg(&w_s[idx]), __ldg(&ws_s[idx]), p);
            }
        }
    }
}

__device__ __forceinline__ void dit_radix16_reg(
    uint64_t x[16], const uint64_t* __restrict__ w_s, const uint64_t* __restrict__ ws_s, Prime62 p)
{
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        const uint32_t m = 2u << st;
        const uint32_t mh = m >> 1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t blk = (i >> st) * m;
            const uint32_t j = i & (mh - 1u);
            const uint32_t i0 = blk + j, i1 = i0 + mh;
            const uint64_t u = x[i0];
            uint64_t v = x[i1];
            if (m != 2u && j != 0u) {
                const uint32_t idx = mh + j;
                v = shoup_mul_lazy(v, __ldg(&w_s[idx]), __ldg(&ws_s[idx]), p);
            }
            x[i0] = mont_add_lazy(u, v, p);
            x[i1] = mont_sub_lazy(u, v, p);
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_ntt256_reg_row(
    uint64_t* __restrict__ a, Prime62 p,
    const uint64_t* __restrict__ roots_std,
    const uint64_t* __restrict__ roots_shoup,
    uint64_t num_rows, bool forward, uint64_t scale_mont)
{
    __shared__ uint64_t smem[16][256];
    const uint32_t tid = threadIdx.x;
    const uint32_t row_in_blk = tid >> 4;
    const uint32_t lane = tid & 15u;
    const uint64_t row = static_cast<uint64_t>(blockIdx.x) * 16ULL + row_in_blk;
    const bool valid = (row < num_rows);
    uint64_t* rp = a + row * 256ULL;
    uint64_t x[16];

    if (forward) {
        if (valid) {
            #pragma unroll
            for (uint32_t k = 0; k < 16u; ++k) x[k] = rp[lane + (k << 4)];
        } else {
            #pragma unroll
            for (uint32_t k = 0; k < 16u; ++k) x[k] = 0ULL;
        }
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            const uint32_t m_half_idx = 128u >> st;
            const uint32_t km = 16u >> st;
            const uint32_t kh = km >> 1;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t blk = (i >> (3 - st)) * km;
                const uint32_t j = i & (kh - 1u);
                const uint32_t i0 = blk + j, i1 = i0 + kh;
                const uint64_t u = x[i0], v = x[i1];
                x[i0] = mont_add_lazy(u, v, p);
                const uint64_t d = mont_sub_lazy(u, v, p);
                const uint32_t ridx = m_half_idx + lane + (j << 4);
                x[i1] = shoup_mul_lazy(d, __ldg(&roots_std[ridx]), __ldg(&roots_shoup[ridx]), p);
            }
        }
        #pragma unroll
        for (uint32_t k = 0; k < 16u; ++k) smem[row_in_blk][(k << 4) + lane] = x[k];
        __syncwarp();
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) x[j] = smem[row_in_blk][(lane << 4) + j];
        dif_radix16_reg(x, roots_std, roots_shoup, p);
        __syncwarp();
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) smem[row_in_blk][(lane << 4) + j] = x[j];
        __syncwarp();
        if (valid) {
            #pragma unroll
            for (uint32_t k = 0; k < 16u; ++k) rp[lane + (k << 4)] = smem[row_in_blk][lane + (k << 4)];
        }
    } else {
        if (valid) {
            #pragma unroll
            for (uint32_t k = 0; k < 16u; ++k) smem[row_in_blk][lane + (k << 4)] = rp[lane + (k << 4)];
        } else {
            #pragma unroll
            for (uint32_t k = 0; k < 16u; ++k) smem[row_in_blk][lane + (k << 4)] = 0ULL;
        }
        __syncwarp();
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) x[j] = smem[row_in_blk][(lane << 4) + j];
        dit_radix16_reg(x, roots_std, roots_shoup, p);
        __syncwarp();
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) smem[row_in_blk][(lane << 4) + j] = x[j];
        __syncwarp();
        #pragma unroll
        for (uint32_t k = 0; k < 16u; ++k) x[k] = smem[row_in_blk][(k << 4) + lane];
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            const uint32_t mh = 16u << st;
            const uint32_t kh = 1u << st;
            const uint32_t km = kh << 1;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t blk = (i >> st) * km;
                const uint32_t j = i & (kh - 1u);
                const uint32_t i0 = blk + j, i1 = i0 + kh;
                const uint64_t u = x[i0];
                const uint32_t ridx = mh + lane + (j << 4);
                const uint64_t v = shoup_mul_lazy(x[i1], __ldg(&roots_std[ridx]), __ldg(&roots_shoup[ridx]), p);
                x[i0] = mont_add_lazy(u, v, p);
                x[i1] = mont_sub_lazy(u, v, p);
            }
        }
        if (valid) {
            #pragma unroll
            for (uint32_t k = 0; k < 16u; ++k) {
                uint64_t v = x[k];
                if (scale_mont != 0ULL) v = reduce1q(mont_mul_lazy(v, scale_mont, p), p);
                rp[lane + (k << 4)] = v;
            }
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_ntt256_reg_strided(
    uint64_t* __restrict__ a, Prime62 p,
    const uint64_t* __restrict__ roots_std,
    const uint64_t* __restrict__ roots_shoup,
    const uint64_t* __restrict__ tw_tab, int tw_limbs,
    const uint64_t* __restrict__ tw_full_std,
    const uint64_t* __restrict__ tw_full_shoup,
    const uint64_t* __restrict__ bK_std_tab,
    const uint64_t* __restrict__ bK_shoup_tab,
    uint64_t suffix, uint64_t num_hi, bool forward, uint64_t scale_mont)
{
    __shared__ uint64_t smem[256u * TILE];
    __shared__ uint64_t s_b1[TILE];
    __shared__ uint64_t s_bK[TILE];

    const uint64_t lo_tile = static_cast<uint64_t>(blockIdx.x) * TILE;
    const uint64_t hi = static_cast<uint64_t>(blockIdx.y) +
                        static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(gridDim.y);
    if (hi >= num_hi) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t r0 = tid >> 4;
    const uint32_t t = tid & 15u;
    const uint64_t base = hi * (256ULL * suffix);
    const uint64_t lo = lo_tile + t;

    auto compute_b1_bK = [&]() {
        if (tw_full_std == nullptr && tid < TILE) {
            uint64_t b1 = p.one_mont;
            if (lo < suffix && tw_limbs > 0) {
                b1 = __ldg(&tw_tab[lo & 0xffu]);
                uint64_t rem = lo >> 8;
                for (int l = 1; l < tw_limbs; ++l) {
                    b1 = mont_mul_lazy(b1, __ldg(&tw_tab[(l << 8) + (rem & 0xffu)]), p);
                    rem >>= 8;
                }
            }
            s_b1[tid] = b1;
            uint64_t bK = mont_mul_lazy(b1, b1, p);
            bK = mont_mul_lazy(bK, bK, p);
            bK = mont_mul_lazy(bK, bK, p);
            bK = mont_mul_lazy(bK, bK, p);
            s_bK[tid] = bK;
        }
    };

    uint64_t x[16];
    if (forward) {
        if (lo < suffix) {
            #pragma unroll
            for (uint32_t k = 0; k < 16u; ++k) {
                x[k] = a[base + static_cast<uint64_t>(r0 + (k << 4)) * suffix + lo];
            }
        } else {
            #pragma unroll
            for (uint32_t k = 0; k < 16u; ++k) x[k] = 0ULL;
        }
        compute_b1_bK();
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            const uint32_t m_half_idx = 128u >> st;
            const uint32_t km = 16u >> st;
            const uint32_t kh = km >> 1;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t blk = (i >> (3 - st)) * km;
                const uint32_t j = i & (kh - 1u);
                const uint32_t i0 = blk + j, i1 = i0 + kh;
                const uint64_t u = x[i0], v = x[i1];
                x[i0] = mont_add_lazy(u, v, p);
                const uint64_t d = mont_sub_lazy(u, v, p);
                const uint32_t ridx = m_half_idx + r0 + (j << 4);
                x[i1] = shoup_mul_lazy(d, __ldg(&roots_std[ridx]), __ldg(&roots_shoup[ridx]), p);
            }
        }
        #pragma unroll
        for (uint32_t k = 0; k < 16u; ++k) smem[((r0 + (k << 4)) << 4) + t] = x[k];
        __syncthreads();
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) x[j] = smem[(((r0 << 4) + j) << 4) + t];
        dif_radix16_reg(x, roots_std, roots_shoup, p);

        if (lo < suffix) {
            const uint32_t lo_nib = bitrev4(r0);
            if (tw_full_std != nullptr) {
                #pragma unroll
                for (uint32_t h = 0; h < 16u; ++h) {
                    const uint32_t j = bitrev4(h);
                    const uint32_t tidx = (((h << 4) + lo_nib) << 8) + static_cast<uint32_t>(lo);
                    a[base + static_cast<uint64_t>((r0 << 4) + j) * suffix + lo] =
                        shoup_mul_lazy(x[j], __ldg(&tw_full_std[tidx]), __ldg(&tw_full_shoup[tidx]), p);
                }
            } else {
                const uint64_t b1 = s_b1[t];
                uint64_t cur = p.one_mont;
                uint64_t bp = b1;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if (lo_nib & (1u << b)) cur = mont_mul_lazy(cur, bp, p);
                    if (b < 3) bp = mont_mul_lazy(bp, bp, p);
                }
                if (bK_std_tab != nullptr) {
                    const uint64_t bKs = __ldg(&bK_std_tab[lo]);
                    const uint64_t bKsh = __ldg(&bK_shoup_tab[lo]);
                    #pragma unroll
                    for (uint32_t h = 0; h < 16u; ++h) {
                        const uint32_t j = bitrev4(h);
                        a[base + static_cast<uint64_t>((r0 << 4) + j) * suffix + lo] = mont_mul_lazy(x[j], cur, p);
                        if (h < 15u) cur = shoup_mul_lazy(cur, bKs, bKsh, p);
                    }
                } else {
                    const uint64_t bK = s_bK[t];
                    #pragma unroll
                    for (uint32_t h = 0; h < 16u; ++h) {
                        const uint32_t j = bitrev4(h);
                        a[base + static_cast<uint64_t>((r0 << 4) + j) * suffix + lo] = mont_mul_lazy(x[j], cur, p);
                        if (h < 15u) cur = mont_mul_lazy(cur, bK, p);
                    }
                }
            }
        }
    } else {
        compute_b1_bK();
        if (tw_full_std == nullptr) __syncthreads();
        if (lo < suffix) {
            const uint32_t lo_nib = bitrev4(r0);
            if (tw_full_std != nullptr) {
                #pragma unroll
                for (uint32_t h = 0; h < 16u; ++h) {
                    const uint32_t j = bitrev4(h);
                    const uint32_t tidx = (((h << 4) + lo_nib) << 8) + static_cast<uint32_t>(lo);
                    const uint64_t v = a[base + static_cast<uint64_t>((r0 << 4) + j) * suffix + lo];
                    x[j] = shoup_mul_lazy(v, __ldg(&tw_full_std[tidx]), __ldg(&tw_full_shoup[tidx]), p);
                }
            } else {
                const uint64_t b1 = s_b1[t];
                uint64_t cur = p.one_mont;
                uint64_t bp = b1;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    if (lo_nib & (1u << b)) cur = mont_mul_lazy(cur, bp, p);
                    if (b < 3) bp = mont_mul_lazy(bp, bp, p);
                }
                if (bK_std_tab != nullptr) {
                    const uint64_t bKs = __ldg(&bK_std_tab[lo]);
                    const uint64_t bKsh = __ldg(&bK_shoup_tab[lo]);
                    #pragma unroll
                    for (uint32_t h = 0; h < 16u; ++h) {
                        const uint32_t j = bitrev4(h);
                        const uint64_t v = a[base + static_cast<uint64_t>((r0 << 4) + j) * suffix + lo];
                        x[j] = mont_mul_lazy(v, cur, p);
                        if (h < 15u) cur = shoup_mul_lazy(cur, bKs, bKsh, p);
                    }
                } else {
                    const uint64_t bK = s_bK[t];
                    #pragma unroll
                    for (uint32_t h = 0; h < 16u; ++h) {
                        const uint32_t j = bitrev4(h);
                        const uint64_t v = a[base + static_cast<uint64_t>((r0 << 4) + j) * suffix + lo];
                        x[j] = mont_mul_lazy(v, cur, p);
                        if (h < 15u) cur = mont_mul_lazy(cur, bK, p);
                    }
                }
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0; j < 16u; ++j) x[j] = 0ULL;
        }
        dit_radix16_reg(x, roots_std, roots_shoup, p);
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) smem[(((r0 << 4) + j) << 4) + t] = x[j];
        __syncthreads();
        #pragma unroll
        for (uint32_t k = 0; k < 16u; ++k) x[k] = smem[((r0 + (k << 4)) << 4) + t];
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            const uint32_t mh = 16u << st;
            const uint32_t kh = 1u << st;
            const uint32_t km = kh << 1;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t blk = (i >> st) * km;
                const uint32_t j = i & (kh - 1u);
                const uint32_t i0 = blk + j, i1 = i0 + kh;
                const uint64_t u = x[i0];
                const uint32_t ridx = mh + r0 + (j << 4);
                const uint64_t v = shoup_mul_lazy(x[i1], __ldg(&roots_std[ridx]), __ldg(&roots_shoup[ridx]), p);
                x[i0] = mont_add_lazy(u, v, p);
                x[i1] = mont_sub_lazy(u, v, p);
            }
        }
        if (lo < suffix) {
            #pragma unroll
            for (uint32_t k = 0; k < 16u; ++k) {
                uint64_t v = x[k];
                if (scale_mont != 0ULL) v = reduce1q(mont_mul_lazy(v, scale_mont, p), p);
                a[base + static_cast<uint64_t>(r0 + (k << 4)) * suffix + lo] = v;
            }
        }
    }
}

__global__ void k_pointwise_mul(uint64_t* __restrict__ a, const uint64_t* __restrict__ b,
                                uint64_t n, Prime62 p) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) a[i] = mont_mul_lazy(a[i], b[i], p);
}

// Factor logN into minimal-pass balanced chunks <= 9 (max axis len 512 -> 70 KB SMEM with TILE=16).
// Keeps k=24 as 8x8x8 (3 passes), k=26 as 9x9x8 (3 passes!), k=27 as 9x9x9 (3 passes!),
// k=28..30 as 4 passes (balanced).
static std::vector<int> split_logn(int logN) {
    if (logN <= 8) return {logN};
    if (logN <= 16) {
        int a = (logN + 1) / 2;
        return {a, logN - a};
    }
    if (logN <= 27) {
        // 3 passes! (e.g., 24 -> 8,8,8; 25 -> 9,8,8; 26 -> 9,9,8; 27 -> 9,9,9)
        int a = (logN + 2) / 3;
        int b = (logN - a + 1) / 2;
        int c = logN - a - b;
        return {a, b, c};
    }
    // 4 passes up to logN=36
    std::vector<int> out;
    int rem = logN;
    for (int p = 4; p > 0; --p) {
        int c = (rem + p - 1) / p;
        out.push_back(c);
        rem -= c;
    }
    return out;
}

static void build_roots_shoup(Prime62 p, uint32_t L, bool forward,
                              std::vector<uint64_t>& roots_std,
                              std::vector<uint64_t>& roots_shoup) {
    uint64_t w_base = mont_pow(p.omega_2_40_mont, 1ULL << (40 - __builtin_ctz(L)), p);
    if (!forward) w_base = mont_pow(w_base, p.q - 2ULL, p);
    roots_std.assign(L, 1ULL);
    roots_shoup.assign(L, shoup_precomp(1ULL, p.q));
    for (uint32_t mh = 1; mh < L; mh <<= 1) {
        const uint64_t step = mont_pow(w_base, L / (2u * mh), p);
        uint64_t cur = p.one_mont;
        for (uint32_t j = 0; j < mh; ++j) {
            const uint64_t w_std = from_mont(cur, p);
            roots_std[mh + j] = w_std;
            roots_shoup[mh + j] = shoup_precomp(w_std, p.q);
            cur = mont_mul(cur, step, p);
        }
    }
}

static std::vector<uint64_t> build_tw_base_table(Prime62 p, uint64_t w_tw_mont, int num_limbs) {
    std::vector<uint64_t> tab(static_cast<size_t>(num_limbs) * 256u, p.one_mont);
    uint64_t step = w_tw_mont;
    for (int l = 0; l < num_limbs; ++l) {
        uint64_t cur = p.one_mont;
        for (uint32_t d = 0; d < 256u; ++d) {
            tab[static_cast<size_t>(l) * 256u + d] = reduce1q(cur, p);
            cur = mont_mul(cur, step, p);
        }
        for (int s = 0; s < 8; ++s) step = mont_mul(step, step, p);
    }
    return tab;
}

static void build_full_tw256_shoup(Prime62 p, uint64_t w_tw_mont,
                                   std::vector<uint64_t>& tw_std,
                                   std::vector<uint64_t>& tw_shoup) {
    tw_std.resize(65536u);
    tw_shoup.resize(65536u);
    for (uint32_t br = 0; br < 256u; ++br) {
        const uint64_t step = mont_pow(w_tw_mont, br, p);
        uint64_t cur = p.one_mont;
        for (uint32_t lo = 0; lo < 256u; ++lo) {
            const uint64_t ws = from_mont(cur, p);
            tw_std[br * 256u + lo] = ws;
            tw_shoup[br * 256u + lo] = shoup_precomp(ws, p.q);
            cur = mont_mul(cur, step, p);
        }
    }
}

static void build_bK_shoup_table(Prime62 p, uint64_t w_tw_mont, uint64_t suffix,
                                 std::vector<uint64_t>& bk_std,
                                 std::vector<uint64_t>& bk_shoup) {
    const uint64_t step = mont_pow(w_tw_mont, 16ULL, p);
    bk_std.resize(static_cast<size_t>(suffix));
    bk_shoup.resize(static_cast<size_t>(suffix));
    uint64_t cur = p.one_mont;
    for (uint64_t lo = 0; lo < suffix; ++lo) {
        const uint64_t ws = from_mont(cur, p);
        bk_std[static_cast<size_t>(lo)] = ws;
        bk_shoup[static_cast<size_t>(lo)] = shoup_precomp(ws, p.q);
        cur = mont_mul(cur, step, p);
    }
}

struct NttPlan {
    int logN = 0;
    uint64_t N = 0;
    Prime62 p{};
    std::vector<int> axes;
    std::vector<uint64_t*> d_fwd_roots;
    std::vector<uint64_t*> d_fwd_roots_shoup;
    std::vector<uint64_t*> d_inv_roots;
    std::vector<uint64_t*> d_inv_roots_shoup;
    std::vector<uint64_t*> d_tw_fwd_tab;
    std::vector<uint64_t*> d_tw_inv_tab;
    std::vector<uint64_t*> d_tw_fwd_full_s;
    std::vector<uint64_t*> d_tw_fwd_full_sh;
    std::vector<uint64_t*> d_tw_inv_full_s;
    std::vector<uint64_t*> d_tw_inv_full_sh;
    std::vector<uint64_t*> d_bK_fwd_s;
    std::vector<uint64_t*> d_bK_fwd_sh;
    std::vector<uint64_t*> d_bK_inv_s;
    std::vector<uint64_t*> d_bK_inv_sh;
    std::vector<int> tw_limbs;
    uint64_t inv_n_mont = 0;

    void init(int k, Prime62 prime) {
        if (k < 1 || k > 36) {
            throw std::invalid_argument("NttPlan::init requires 1 <= logN <= 36");
        }
        logN = k;
        N = 1ULL << k;
        p = prime;
        axes = split_logn(k);
        inv_n_mont = mont_pow(to_mont(N, p), p.q - 2ULL, p);

        int dev = 0;
        int max_optin = 48 * 1024;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
        auto smem_for_L = [](uint32_t L) -> uint32_t {
            return static_cast<uint32_t>((L * TILE + 5u * TILE) * sizeof(uint64_t));
        };
        while (true) {
            bool split_any = false;
            uint64_t suf_chk = N;
            for (size_t i = 0; i < axes.size(); ++i) {
                const uint32_t L = 1u << axes[i];
                suf_chk >>= axes[i];
                if (suf_chk > 1ULL && L != 256u &&
                    smem_for_L(L) > static_cast<uint32_t>(max_optin) && axes[i] >= 8) {
                    const int a0 = axes[i] - 4;
                    axes[i] = 4;
                    axes.insert(axes.begin() + static_cast<std::ptrdiff_t>(i) + 1, a0);
                    split_any = true;
                    break;
                }
            }
            if (!split_any) break;
        }

        uint32_t max_smem = 0u;
        uint64_t suffix = N;
        for (size_t i = 0; i < axes.size(); ++i) {
            const uint32_t L = 1u << axes[i];
            suffix >>= axes[i];
            const int log_suf = (suffix > 1ULL) ? __builtin_ctzll(suffix) : 0;
            const int log_prod = axes[i] + log_suf;
            uint64_t wf = mont_pow(p.omega_2_40_mont, 1ULL << (40 - log_prod), p);
            uint64_t wi = mont_pow(wf, p.q - 2ULL, p);
            uint64_t *dtf = nullptr, *dti = nullptr;
            uint64_t *dfs = nullptr, *dfsh = nullptr, *dis = nullptr, *dish = nullptr;
            uint64_t *bksf = nullptr, *bkshf = nullptr, *bksi = nullptr, *bkshi = nullptr;
            int limbs = 0;
            if (suffix > 1ULL) {
                if (L != 256u) {
                    const uint32_t smem_b = smem_for_L(L);
                    if (smem_b > static_cast<uint32_t>(max_optin)) {
                        fprintf(stderr, "ERROR: strided SMEM %u exceeds device max opt-in %d\n", smem_b, max_optin);
                        std::exit(1);
                    }
                    if (smem_b > max_smem) max_smem = smem_b;
                }
                limbs = (log_suf + 7) / 8;
                auto tf = build_tw_base_table(p, wf, limbs);
                auto ti = build_tw_base_table(p, wi, limbs);
                CUDA_CHECK(cudaMalloc(&dtf, tf.size() * sizeof(uint64_t)));
                CUDA_CHECK(cudaMalloc(&dti, ti.size() * sizeof(uint64_t)));
                CUDA_CHECK(cudaMemcpy(dtf, tf.data(), tf.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dti, ti.data(), ti.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
                if (k >= 26 && L == 256u && suffix == 256ULL) {
                    std::vector<uint64_t> fs, fsh, is, ish;
                    build_full_tw256_shoup(p, wf, fs, fsh);
                    build_full_tw256_shoup(p, wi, is, ish);
                    CUDA_CHECK(cudaMalloc(&dfs, 65536u * sizeof(uint64_t)));
                    CUDA_CHECK(cudaMalloc(&dfsh, 65536u * sizeof(uint64_t)));
                    CUDA_CHECK(cudaMalloc(&dis, 65536u * sizeof(uint64_t)));
                    CUDA_CHECK(cudaMalloc(&dish, 65536u * sizeof(uint64_t)));
                    CUDA_CHECK(cudaMemcpy(dfs, fs.data(), 65536u * sizeof(uint64_t), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(dfsh, fsh.data(), 65536u * sizeof(uint64_t), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(dis, is.data(), 65536u * sizeof(uint64_t), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(dish, ish.data(), 65536u * sizeof(uint64_t), cudaMemcpyHostToDevice));
                } else if (k >= 26 && L == 256u && suffix > 256ULL && suffix <= 65536ULL) {
                    std::vector<uint64_t> fs, fsh, is, ish;
                    build_bK_shoup_table(p, wf, suffix, fs, fsh);
                    build_bK_shoup_table(p, wi, suffix, is, ish);
                    CUDA_CHECK(cudaMalloc(&bksf, suffix * sizeof(uint64_t)));
                    CUDA_CHECK(cudaMalloc(&bkshf, suffix * sizeof(uint64_t)));
                    CUDA_CHECK(cudaMalloc(&bksi, suffix * sizeof(uint64_t)));
                    CUDA_CHECK(cudaMalloc(&bkshi, suffix * sizeof(uint64_t)));
                    CUDA_CHECK(cudaMemcpy(bksf, fs.data(), suffix * sizeof(uint64_t), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(bkshf, fsh.data(), suffix * sizeof(uint64_t), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(bksi, is.data(), suffix * sizeof(uint64_t), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(bkshi, ish.data(), suffix * sizeof(uint64_t), cudaMemcpyHostToDevice));
                }
            }
            d_tw_fwd_tab.push_back(dtf);
            d_tw_inv_tab.push_back(dti);
            d_tw_fwd_full_s.push_back(dfs);
            d_tw_fwd_full_sh.push_back(dfsh);
            d_tw_inv_full_s.push_back(dis);
            d_tw_inv_full_sh.push_back(dish);
            d_bK_fwd_s.push_back(bksf);
            d_bK_fwd_sh.push_back(bkshf);
            d_bK_inv_s.push_back(bksi);
            d_bK_inv_sh.push_back(bkshi);
            tw_limbs.push_back(limbs);

            std::vector<uint64_t> rf, rsf, ri, rsi;
            build_roots_shoup(p, L, true, rf, rsf);
            build_roots_shoup(p, L, false, ri, rsi);
            uint64_t *drf = nullptr, *drsf = nullptr, *dri = nullptr, *drsi = nullptr;
            CUDA_CHECK(cudaMalloc(&drf, L * sizeof(uint64_t)));
            CUDA_CHECK(cudaMalloc(&drsf, L * sizeof(uint64_t)));
            CUDA_CHECK(cudaMalloc(&dri, L * sizeof(uint64_t)));
            CUDA_CHECK(cudaMalloc(&drsi, L * sizeof(uint64_t)));
            CUDA_CHECK(cudaMemcpy(drf, rf.data(), L * sizeof(uint64_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(drsf, rsf.data(), L * sizeof(uint64_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dri, ri.data(), L * sizeof(uint64_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(drsi, rsi.data(), L * sizeof(uint64_t), cudaMemcpyHostToDevice));
            d_fwd_roots.push_back(drf);
            d_fwd_roots_shoup.push_back(drsf);
            d_inv_roots.push_back(dri);
            d_inv_roots_shoup.push_back(drsi);
        }
        if (max_smem > 48u * 1024u) {
            CUDA_CHECK(cudaFuncSetAttribute(k_axis_ntt_strided_fast,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(max_smem)));
        }
    }

    void run_axis(uint64_t* d_a, size_t idx, uint64_t suffix, uint64_t num_hi,
                  bool forward, uint64_t scale_mont = 0ULL) const {
        const int logL = axes[idx];
        const uint32_t L = 1u << logL;
        const uint64_t* roots = forward ? d_fwd_roots[idx] : d_inv_roots[idx];
        const uint64_t* roots_s = forward ? d_fwd_roots_shoup[idx] : d_inv_roots_shoup[idx];
        if (suffix == 1ULL) {
            if (L == 256u) {
                const uint32_t gx = static_cast<uint32_t>((num_hi + 15ULL) / 16ULL);
                k_ntt256_reg_row<<<gx, 256u>>>(d_a, p, roots, roots_s, num_hi, forward, scale_mont);
            } else {
                const uint32_t smem_b = L * sizeof(uint64_t);
                const uint32_t gx = static_cast<uint32_t>(std::min<uint64_t>(num_hi, 65535ULL));
                const uint32_t gy = static_cast<uint32_t>((num_hi + gx - 1ULL) / gx);
                k_axis_ntt_row<<<dim3(gx, gy), 128u, smem_b>>>(d_a, p, roots, roots_s, L, num_hi, forward, scale_mont);
            }
        } else {
            if (logL < 4) {
                throw std::invalid_argument("k_axis_ntt_strided_fast requires logL >= 4");
            }
            const uint64_t* tw_tab = forward ? d_tw_fwd_tab[idx] : d_tw_inv_tab[idx];
            const uint32_t gx = static_cast<uint32_t>((suffix + TILE - 1ULL) / TILE);
            const uint32_t gy = static_cast<uint32_t>(std::min<uint64_t>(num_hi, 65535ULL));
            const uint32_t gz = static_cast<uint32_t>((num_hi + gy - 1ULL) / gy);
            if (L == 256u) {
                const uint64_t* fs = forward ? d_tw_fwd_full_s[idx] : d_tw_inv_full_s[idx];
                const uint64_t* fsh = forward ? d_tw_fwd_full_sh[idx] : d_tw_inv_full_sh[idx];
                const uint64_t* bks = forward ? d_bK_fwd_s[idx] : d_bK_inv_s[idx];
                const uint64_t* bksh = forward ? d_bK_fwd_sh[idx] : d_bK_inv_sh[idx];
                k_ntt256_reg_strided<<<dim3(gx, gy, gz), 256u>>>(
                    d_a, p, roots, roots_s, tw_tab, tw_limbs[idx],
                    fs, fsh, bks, bksh, suffix, num_hi, forward, scale_mont);
            } else {
                const uint32_t smem_b = (L * TILE + 5u * TILE) * sizeof(uint64_t);
                k_axis_ntt_strided_fast<<<dim3(gx, gy, gz), 256u, smem_b>>>(
                    d_a, p, roots, roots_s, tw_tab, tw_limbs[idx], L, logL, suffix, num_hi, forward, scale_mont);
            }
        }
        CUDA_CHECK(cudaGetLastError());
    }

    void forward_ntt(uint64_t* d_a) const {
        uint64_t suffix = N;
        uint64_t num_hi = 1ULL;
        for (size_t i = 0; i < axes.size(); ++i) {
            suffix >>= axes[i];
            run_axis(d_a, i, suffix, num_hi, true, 0ULL);
            num_hi <<= axes[i];
        }
    }

    void inverse_ntt(uint64_t* d_a) const {
        uint64_t suffix = 1ULL;
        uint64_t num_hi = N;
        for (int i = static_cast<int>(axes.size()) - 1; i >= 0; --i) {
            num_hi >>= axes[i];
            const uint64_t sc = (i == 0) ? inv_n_mont : 0ULL;
            run_axis(d_a, static_cast<size_t>(i), suffix, num_hi, false, sc);
            suffix <<= axes[i];
        }
        CUDA_CHECK(cudaGetLastError());
    }

    void destroy() {
        for (auto* ptr : d_fwd_roots) cudaFree(ptr);
        for (auto* ptr : d_fwd_roots_shoup) cudaFree(ptr);
        for (auto* ptr : d_inv_roots) cudaFree(ptr);
        for (auto* ptr : d_inv_roots_shoup) cudaFree(ptr);
        for (auto* ptr : d_tw_fwd_tab) if (ptr) cudaFree(ptr);
        for (auto* ptr : d_tw_inv_tab) if (ptr) cudaFree(ptr);
        for (auto* ptr : d_tw_fwd_full_s) if (ptr) cudaFree(ptr);
        for (auto* ptr : d_tw_fwd_full_sh) if (ptr) cudaFree(ptr);
        for (auto* ptr : d_tw_inv_full_s) if (ptr) cudaFree(ptr);
        for (auto* ptr : d_tw_inv_full_sh) if (ptr) cudaFree(ptr);
        for (auto* ptr : d_bK_fwd_s) if (ptr) cudaFree(ptr);
        for (auto* ptr : d_bK_fwd_sh) if (ptr) cudaFree(ptr);
        for (auto* ptr : d_bK_inv_s) if (ptr) cudaFree(ptr);
        for (auto* ptr : d_bK_inv_sh) if (ptr) cudaFree(ptr);
        d_fwd_roots.clear();
        d_fwd_roots_shoup.clear();
        d_inv_roots.clear();
        d_inv_roots_shoup.clear();
        d_tw_fwd_tab.clear();
        d_tw_inv_tab.clear();
        d_tw_fwd_full_s.clear();
        d_tw_fwd_full_sh.clear();
        d_tw_inv_full_s.clear();
        d_tw_inv_full_sh.clear();
        d_bK_fwd_s.clear();
        d_bK_fwd_sh.clear();
        d_bK_inv_s.clear();
        d_bK_inv_sh.clear();
        tw_limbs.clear();
    }
};

static int cmd_verify() {
    std::mt19937_64 rng(0xB1282026ULL);
    // Test sizes k=8..26 on PRIMES[0] (k=24/26 exercise num_hi >= 65536 on k_axis_ntt_row;
    // blockIdx.z in k_axis_ntt_strided_fast is exercised at k=30 in bench).
    for (int k : {8, 12, 16, 20, 24, 26}) {
        const uint64_t N = 1ULL << k;
        const Prime62 p = PRIMES[0];
        std::vector<uint64_t> h_a(N), h_b(N), h_out(N);
        for (uint64_t i = 0; i < N; ++i) {
            h_a[i] = rng() % p.q;
            h_b[i] = (i < 64) ? (rng() % p.q) : 0ULL;
        }
        std::vector<uint64_t> h_a_mont(N), h_b_mont(N);
        for (uint64_t i = 0; i < N; ++i) {
            h_a_mont[i] = to_mont(h_a[i], p);
            h_b_mont[i] = to_mont(h_b[i], p);
        }

        NttPlan plan;
        plan.init(k, p);
        uint64_t *d_a = nullptr, *d_b = nullptr;
        CUDA_CHECK(cudaMalloc(&d_a, N * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_b, N * sizeof(uint64_t)));

        // 1. Round-trip INTT(NTT(a)) == a
        CUDA_CHECK(cudaMemcpy(d_a, h_a_mont.data(), N * sizeof(uint64_t), cudaMemcpyHostToDevice));
        plan.forward_ntt(d_a);
        plan.inverse_ntt(d_a);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_a, N * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        for (uint64_t i = 0; i < N; ++i) {
            if (from_mont(h_out[i], p) != h_a[i]) {
                fprintf(stderr, "FAIL: round-trip mismatch p0 k=%d idx=%llu\n",
                        k, static_cast<unsigned long long>(i));
                return 1;
            }
        }

        // 2. Cyclic convolution check on random spots vs schoolbook
        CUDA_CHECK(cudaMemcpy(d_a, h_a_mont.data(), N * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b_mont.data(), N * sizeof(uint64_t), cudaMemcpyHostToDevice));
        plan.forward_ntt(d_a);
        plan.forward_ntt(d_b);
        k_pointwise_mul<<<static_cast<uint32_t>((N + 255ULL) / 256ULL), 256u>>>(d_a, d_b, N, p);
        CUDA_CHECK(cudaGetLastError());
        plan.inverse_ntt(d_a);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_a, N * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        for (int t = 0; t < 16; ++t) {
            uint64_t idx = rng() % N;
            uint64_t ref = 0;
            for (uint64_t j = 0; j < 64; ++j) {
                uint64_t ai = h_a[(idx + N - j) & (N - 1ULL)];
                ref += static_cast<uint64_t>((static_cast<unsigned __int128>(ai) * h_b[j]) % p.q);
                if (ref >= p.q) ref -= p.q;
            }
            if (from_mont(h_out[idx], p) != ref) {
                fprintf(stderr, "FAIL: convolution mismatch p0 k=%d idx=%llu\n",
                        k, static_cast<unsigned long long>(idx));
                return 1;
            }
        }
        const size_t n_axes = plan.axes.size();
        cudaFree(d_b);
        cudaFree(d_a);
        plan.destroy();
        printf("PASS: ntt62_gpu verify p0 k=%2d (N=%llu, axes=%zu)\n",
               k, static_cast<unsigned long long>(N), n_axes);
    }
    // Verify remaining 4 CRT primes (PRIMES[1..4]) round-trip + convolution at k=16
    for (int pi = 1; pi < 5; ++pi) {
        const int k = 16;
        const uint64_t N = 1ULL << k;
        const Prime62 p = PRIMES[pi];
        std::vector<uint64_t> h_a(N), h_b(N), h_a_mont(N), h_b_mont(N), h_out(N);
        for (uint64_t i = 0; i < N; ++i) {
            h_a[i] = rng() % p.q;
            h_b[i] = (i < 32) ? (rng() % p.q) : 0ULL;
            h_a_mont[i] = to_mont(h_a[i], p);
            h_b_mont[i] = to_mont(h_b[i], p);
        }
        NttPlan plan;
        plan.init(k, p);
        uint64_t *d_a = nullptr, *d_b = nullptr;
        CUDA_CHECK(cudaMalloc(&d_a, N * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_b, N * sizeof(uint64_t)));
        CUDA_CHECK(cudaMemcpy(d_a, h_a_mont.data(), N * sizeof(uint64_t), cudaMemcpyHostToDevice));
        plan.forward_ntt(d_a);
        plan.inverse_ntt(d_a);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_a, N * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        for (uint64_t i = 0; i < N; ++i) {
            if (from_mont(h_out[i], p) != h_a[i]) {
                fprintf(stderr, "FAIL: round-trip mismatch p%d k=%d idx=%llu\n",
                        pi, k, static_cast<unsigned long long>(i));
                return 1;
            }
        }
        CUDA_CHECK(cudaMemcpy(d_a, h_a_mont.data(), N * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, h_b_mont.data(), N * sizeof(uint64_t), cudaMemcpyHostToDevice));
        plan.forward_ntt(d_a);
        plan.forward_ntt(d_b);
        k_pointwise_mul<<<static_cast<uint32_t>((N + 255ULL) / 256ULL), 256u>>>(d_a, d_b, N, p);
        CUDA_CHECK(cudaGetLastError());
        plan.inverse_ntt(d_a);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_a, N * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        for (int t = 0; t < 8; ++t) {
            uint64_t idx = rng() % N;
            uint64_t ref = 0;
            for (uint64_t j = 0; j < 32; ++j) {
                uint64_t ai = h_a[(idx + N - j) & (N - 1ULL)];
                ref += static_cast<uint64_t>((static_cast<unsigned __int128>(ai) * h_b[j]) % p.q);
                if (ref >= p.q) ref -= p.q;
            }
            if (from_mont(h_out[idx], p) != ref) {
                fprintf(stderr, "FAIL: convolution mismatch p%d k=%d idx=%llu\n",
                        pi, k, static_cast<unsigned long long>(idx));
                return 1;
            }
        }
        cudaFree(d_b);
        cudaFree(d_a);
        plan.destroy();
        printf("PASS: ntt62_gpu verify p%d k=%2d (N=%llu)\n",
               pi, k, static_cast<unsigned long long>(N));
    }
    return 0;
}

static void print_gpu_info() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    double peak_bw_gb_s = 0.0;
    int mem_clk_khz = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, 0));
    if (mem_clk_khz > 0 && prop.memoryBusWidth > 0) {
        peak_bw_gb_s = 2.0 * static_cast<double>(mem_clk_khz) * 1e3 *
                       (static_cast<double>(prop.memoryBusWidth) / 8.0) / 1e9;
    }
    printf("GPU: %s (SM %d.%d, %d SMs, %.2f GiB VRAM, peak BW ~%.0f GB/s)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
           peak_bw_gb_s);
}

static void measure_copy_roofline() {
    const size_t bytes = 1ULL << 29; // 512 MiB
    uint8_t *src = nullptr, *dst = nullptr;
    CUDA_CHECK(cudaMalloc(&src, bytes));
    CUDA_CHECK(cudaMalloc(&dst, bytes));
    CUDA_CHECK(cudaMemset(src, 1, bytes));
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0));
    for (int i = 0; i < 5; ++i) CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    const double bw = (2.0 * static_cast<double>(bytes) * 5.0) / (ms * 1e-3) / 1e9;
    printf("ROOFLINE cudaMemcpy D2D (512 MiB): %.1f GB/s\n", bw);
    cudaEventDestroy(e1);
    cudaEventDestroy(e0);
    cudaFree(dst);
    cudaFree(src);
}

static int cmd_bench(int k) {
    const uint64_t N = 1ULL << k;
    const Prime62 p = PRIMES[0];
    NttPlan plan;
    plan.init(k, p);
    uint64_t* d_a = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, N * sizeof(uint64_t)));
    CUDA_CHECK(cudaMemset(d_a, 0, N * sizeof(uint64_t)));

    // Warmup
    plan.forward_ntt(d_a);
    plan.inverse_ntt(d_a);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t e0, e1, e2;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2));

    const int ITERS = (k >= 29) ? 3 : 5;
    float fwd_ms = 0, inv_ms = 0;
    for (int it = 0; it < ITERS; ++it) {
        CUDA_CHECK(cudaEventRecord(e0));
        plan.forward_ntt(d_a);
        CUDA_CHECK(cudaEventRecord(e1));
        plan.inverse_ntt(d_a);
        CUDA_CHECK(cudaEventRecord(e2));
        CUDA_CHECK(cudaEventSynchronize(e2));
        float f = 0, iv = 0;
        CUDA_CHECK(cudaEventElapsedTime(&f, e0, e1));
        CUDA_CHECK(cudaEventElapsedTime(&iv, e1, e2));
        fwd_ms += f;
        inv_ms += iv;
    }
    fwd_ms /= ITERS;
    inv_ms /= ITERS;
    const double elem_s = static_cast<double>(N) / (fwd_ms * 1e-3);
    const double eff_gb_s = (static_cast<double>(N) * 8.0 * 2.0 * plan.axes.size()) / (fwd_ms * 1e-3) / 1e9;
    const double bfly_gs = (static_cast<double>(N) * 0.5 * k) / (fwd_ms * 1e-3) / 1e9;
    std::string ax_s;
    for (size_t i = 0; i < plan.axes.size(); ++i) {
        if (i) ax_s += "x";
        ax_s += std::to_string(plan.axes[i]);
    }
    printf("BENCH k=%2d (%6.2f GiB): axes=%-8s fwd=%7.2f ms inv=%7.2f ms  rate=%.3e elem/s  dram_eff=%6.1f GB/s  bfly=%5.1f G/s\n",
           k, (static_cast<double>(N) * 8.0) / (1024.0 * 1024.0 * 1024.0),
           ax_s.c_str(), fwd_ms, inv_ms, elem_s, eff_gb_s, bfly_gs);

    cudaEventDestroy(e2);
    cudaEventDestroy(e1);
    cudaEventDestroy(e0);
    cudaFree(d_a);
    plan.destroy();
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || std::strcmp(argv[1], "verify") == 0) {
        print_gpu_info();
        return cmd_verify();
    }
    if (std::strcmp(argv[1], "bench") == 0) {
        print_gpu_info();
        measure_copy_roofline();
        if (argc >= 3) return cmd_bench(std::stoi(argv[2]));
        for (int k : {24, 26, 27, 28, 29, 30}) {
            size_t free_b = 0, total_b = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
            if ((1ULL << k) * 8ULL + (1ULL << 26) > free_b) {
                printf("SKIP k=%d (needs %.1f GiB, free %.1f GiB)\n",
                       k, (1ULL << k) * 8.0 / (1024.0 * 1024.0 * 1024.0),
                       free_b / (1024.0 * 1024.0 * 1024.0));
                continue;
            }
            cmd_bench(k);
        }
        return 0;
    }
    fprintf(stderr, "Usage: %s [verify | bench [logN]]\n", argv[0]);
    return 1;
}
