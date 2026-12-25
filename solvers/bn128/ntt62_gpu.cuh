// Reusable clean-room MIT CUDA 62-bit Harvey-Lazy-Montgomery Multi-Axis NTT &
// 5-prime Garner CRT reconstruction for bn-128 orbit-batching.
#pragma once

#include "bn128_field.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#ifndef CUDA_CHECK
#define CUDA_CHECK(call) do {                                                                 \
    cudaError_t _err = (call);                                                                \
    if (_err != cudaSuccess) {                                                                \
        fprintf(stderr, "CUDA error at %s:%d (%s): %s\n",                                     \
                __FILE__, __LINE__, #call, cudaGetErrorString(_err));                         \
        std::exit(1);                                                                         \
    }                                                                                         \
} while (0)
#endif

namespace bn128_gpu {

struct Prime62 {
    uint64_t q;
    uint64_t q2;
    uint64_t q_inv;
    uint64_t one_mont;
    uint64_t r2;
    uint64_t omega_2_40_mont;
};

// Exact first 5 primes from solvers/bls12_184/ntt62.hpp (prod ~= 2^310.0 > 2^297 >= d*(p-1)^2).
static constexpr int NUM_CRT_PRIMES = 5;
static constexpr Prime62 PRIMES[NUM_CRT_PRIMES] = {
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
    return a * w_std - t * p.q; // in [0, 2q) for a in [0, 2q), w_std in [0, q), q < 2^62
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

__host__ __device__ __forceinline__ uint64_t fp128_mod_q(const bn128::Fp& x, Prime62 p) {
    // x = x.v[0] + x.v[1] * 2^64; compute (x0 + (x1 mod q) * (2^64 mod q)) mod q via Montgomery.
    // a1 * 2^64 mod q = mont_mul(a1, p.r2, p) since R = 2^64 => a1 * R^2 * R^{-1} = a1 * R mod q.
    uint64_t a0 = x.v[0] >= p.q ? (x.v[0] % p.q) : x.v[0];
    uint64_t a1 = x.v[1] >= p.q ? (x.v[1] % p.q) : x.v[1];
    // a1 * 2^64 mod q = mont_mul(a1, p.r2) since R = 2^64 => a1 * R^2 * R^{-1} = a1 * R!
    uint64_t hi_mod = mont_mul(a1, p.r2, p);
    uint64_t s = a0 + hi_mod;
    return s >= p.q ? s - p.q : s;
}

__device__ __forceinline__ uint32_t bitrev(uint32_t x, int logn) {
    return __brev(x) >> (32 - logn);
}

static constexpr uint32_t TILE = 16u;

__device__ __forceinline__ uint64_t bsgs_ext_twiddle(uint64_t global_i, int logM,
                                                     const uint64_t* __restrict__ tab_lo,
                                                     const uint64_t* __restrict__ tab_hi,
                                                     Prime62 p) {
    const uint32_t k1_hi = __brev(static_cast<uint32_t>(global_i >> 32));
    const uint32_t k1_lo = __brev(static_cast<uint32_t>(global_i & 0xffffffffULL));
    const uint64_t rev64 = (static_cast<uint64_t>(k1_lo) << 32) | k1_hi;
    const uint64_t br = rev64 >> (64 - logM);
    return mont_mul_lazy(tab_lo[br & 0xffffu], tab_hi[br >> 16], p);
}

__global__ void k_axis_ntt_row(
    uint64_t* __restrict__ a,
    Prime62 p,
    const uint64_t* __restrict__ roots_std,
    const uint64_t* __restrict__ roots_shoup,
    uint32_t L,
    uint64_t num_rows,
    bool forward,
    uint64_t scale_mont,
    const uint64_t* __restrict__ ext_tw_lo = nullptr,
    const uint64_t* __restrict__ ext_tw_hi = nullptr,
    int ext_logM = 0,
    uint64_t ext_scale_mont = 0ULL)
{
    extern __shared__ uint64_t smem[];
    const uint64_t row = static_cast<uint64_t>(blockIdx.x) + static_cast<uint64_t>(blockIdx.y) * gridDim.x;
    if (row >= num_rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t nthr = blockDim.x;
    const uint32_t halfL = L >> 1;
    const uint64_t row_off = row * static_cast<uint64_t>(L);
    uint64_t* row_ptr = a + row_off;

    for (uint32_t r = tid; r < L; r += nthr) {
        uint64_t v = row_ptr[r];
        if (!forward) {
            if (ext_tw_lo != nullptr) {
                v = mont_mul_lazy(v, bsgs_ext_twiddle(row_off + r, ext_logM, ext_tw_lo, ext_tw_hi, p), p);
            }
            if (ext_scale_mont != 0ULL) {
                v = mont_mul_lazy(v, ext_scale_mont, p);
            }
        }
        smem[r] = v;
    }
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
        if (forward) {
            if (ext_tw_lo != nullptr) {
                v = mont_mul_lazy(v, bsgs_ext_twiddle(row_off + r, ext_logM, ext_tw_lo, ext_tw_hi, p), p);
            }
            if (ext_scale_mont != 0ULL) {
                v = mont_mul_lazy(v, ext_scale_mont, p);
            }
        } else if (scale_mont != 0ULL) {
            v = reduce1q(mont_mul_lazy(v, scale_mont, p), p);
        }
        row_ptr[r] = v;
    }
}

// Fast strided axis NTT (requires L >= 16, blockDim.x == 256):
//   - Harvey-Shoup butterflies (3 mul64/bfly, Mont elements + standard Shoup roots).
//   - L1-cached 8-bit base-power tables tw_tab[tw_limbs][256] replace serial mont_pow(w_tw, lo)
//     (1-3 muls vs ~33 serial muls!).
//   - Bit-reversed sequential twiddle stepping eliminates s_tw_lo/s_tw_hi tables & extra barriers:
//       For r = r0 + 16*bitrev(k, logK), bitrev(r, logL) = (bitrev(r0, 4) << logK) + k.
//     Only 640 bytes of extra SMEM (s_b1[16] + s_bK_pow[4][16])!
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
    // Extra SMEM: s_b1[TILE] + s_bK_pow[4 * TILE] = 5 * 16 * 8 = 640 B!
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

    const uint32_t r0 = tid >> 4;          // 0..15 (since nthr == 256)
    const uint32_t t = tid & (TILE - 1u);  // 0..15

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
        // Overlap twiddle base-power lookup/squaring with global DRAM load latency!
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

// =============================================================================
// Specialized L=256 Register-Only 16-elems/thread Kernels (96.6% of D2D on row!)
//   - Stages (256..32) and (16..2) run purely in registers (1 barrier vs 8!).
//   - Skips w=1 butterflies (m=2 completely, j=0 on m=4,8,16).
//   - Supports optional L2 256x256 Shoup twiddle table (suffix==256) and
//     L2 bK Shoup table (suffix<=65536).
// =============================================================================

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
    uint64_t num_rows, bool forward, uint64_t scale_mont,
    const uint64_t* __restrict__ ext_tw_lo = nullptr,
    const uint64_t* __restrict__ ext_tw_hi = nullptr,
    int ext_logM = 0, uint64_t ext_scale_mont = 0ULL)
{
    __shared__ uint64_t smem[16][256]; // 32 KiB
    const uint32_t tid = threadIdx.x;
    const uint32_t row_in_blk = tid >> 4; // 0..15
    const uint32_t lane = tid & 15u;      // 0..15
    const uint64_t row = static_cast<uint64_t>(blockIdx.x) * 16ULL + row_in_blk;
    const bool valid = (row < num_rows);
    const uint64_t row_off = row * 256ULL;
    uint64_t* rp = a + row_off;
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
            for (uint32_t k = 0; k < 16u; ++k) {
                const uint32_t off = lane + (k << 4);
                uint64_t v = smem[row_in_blk][off];
                if (ext_tw_lo != nullptr) {
                    v = mont_mul_lazy(v, bsgs_ext_twiddle(row_off + off, ext_logM, ext_tw_lo, ext_tw_hi, p), p);
                }
                if (ext_scale_mont != 0ULL) v = mont_mul_lazy(v, ext_scale_mont, p);
                rp[off] = v;
            }
        }
    } else {
        if (valid) {
            #pragma unroll
            for (uint32_t k = 0; k < 16u; ++k) {
                const uint32_t off = lane + (k << 4);
                uint64_t v = rp[off];
                if (ext_tw_lo != nullptr) {
                    v = mont_mul_lazy(v, bsgs_ext_twiddle(row_off + off, ext_logM, ext_tw_lo, ext_tw_hi, p), p);
                }
                if (ext_scale_mont != 0ULL) v = mont_mul_lazy(v, ext_scale_mont, p);
                smem[row_in_blk][off] = v;
            }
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
    __shared__ uint64_t smem[256u * TILE]; // 32 KiB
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

// Convert canonical bn-128 F_p array [0, len) into Montgomery mod q_i (zero-padded to N).
__global__ void k_fp128_to_ntt_mont(const bn128::Fp* __restrict__ src, uint64_t len,
                                    uint64_t* __restrict__ dst, uint64_t N, Prime62 p) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    dst[i] = (i < len) ? to_mont(fp128_mod_q(src[i], p), p) : 0ULL;
}

// 5-prime Garner CRT constants (all precomputed on host; primes embedded by value
// so k_crt5_to_fp128 needs no device __constant__ symbol).
struct Garner5Gpu {
    bn128::Curve128 curve;
    Prime62 primes[NUM_CRT_PRIMES];
    uint64_t inv_prod[NUM_CRT_PRIMES][NUM_CRT_PRIMES]; // (q_j)^{-1} mod q_i for j < i (Mont form)
    bn128::Fp q_mont[NUM_CRT_PRIMES];                  // q_i mod p in F_p Montgomery form
};

inline Garner5Gpu make_garner5_gpu(const bn128::Curve128& curve) {
    Garner5Gpu g{};
    g.curve = curve;
    for (int i = 0; i < NUM_CRT_PRIMES; ++i) {
        g.primes[i] = PRIMES[i];
        g.q_mont[i] = bn128::fp_to_mont(curve, bn128::fp_mod_p(curve, bn128::Fp{{PRIMES[i].q, 0ULL}}));
        for (int j = 0; j < i; ++j) {
            uint64_t qj_mod_qi = PRIMES[j].q % PRIMES[i].q;
            uint64_t inv = mont_pow(to_mont(qj_mod_qi, PRIMES[i]), PRIMES[i].q - 2ULL, PRIMES[i]);
            g.inv_prod[i][j] = inv;
        }
    }
    return g;
}

// Reconstruct canonical bn-128 F_p[out_len] from 5 Montgomery-domain residue arrays.
__global__ void k_crt5_to_fp128(
    const uint64_t* __restrict__ r0,
    const uint64_t* __restrict__ r1,
    const uint64_t* __restrict__ r2,
    const uint64_t* __restrict__ r3,
    const uint64_t* __restrict__ r4,
    bn128::Fp* __restrict__ out,
    uint64_t out_len,
    Garner5Gpu g)
{
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= out_len) return;

    const uint64_t r[5] = {
        from_mont(r0[idx], g.primes[0]),
        from_mont(r1[idx], g.primes[1]),
        from_mont(r2[idx], g.primes[2]),
        from_mont(r3[idx], g.primes[3]),
        from_mont(r4[idx], g.primes[4]),
    };

    uint64_t u[5];
    for (int i = 0; i < 5; ++i) {
        const Prime62 pi = g.primes[i];
        uint64_t x = r[i];
        for (int j = 0; j < i; ++j) {
            uint64_t uj = u[j] >= pi.q ? (u[j] % pi.q) : u[j];
            uint64_t diff = (x >= uj) ? (x - uj) : (x + pi.q - uj);
            x = mont_mul(diff, g.inv_prod[i][j], pi);
        }
        u[i] = x;
    }

    // Horner reconstruction in F_p Montgomery domain:
    //   X = ((((u4 * q3 + u3) * q2 + u2) * q1 + u1) * q0 + u0) mod p
    bn128::Fp acc = bn128::fp_to_mont(g.curve, bn128::Fp{{u[4], 0ULL}});
    for (int i = 3; i >= 0; --i) {
        acc = bn128::fp_mul(g.curve, acc, g.q_mont[i]);
        bn128::Fp ui = bn128::fp_to_mont(g.curve, bn128::Fp{{u[i], 0ULL}});
        acc = bn128::fp_add(g.curve, acc, ui);
    }
    out[idx] = bn128::fp_from_mont(g.curve, acc);
}

inline std::vector<int> split_logn(int logN) {
    if (logN <= 8) return {logN};
    if (logN <= 16) {
        int a = (logN + 1) / 2;
        return {a, logN - a};
    }
    if (logN <= 27) {
        int a = (logN + 2) / 3;
        int b = (logN - a + 1) / 2;
        int c = logN - a - b;
        return {a, b, c};
    }
    std::vector<int> out;
    int rem = logN;
    for (int p = 4; p > 0; --p) {
        int c = (rem + p - 1) / p;
        out.push_back(c);
        rem -= c;
    }
    return out;
}

inline void build_roots_shoup(Prime62 p, uint32_t L, bool forward,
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

inline std::vector<uint64_t> build_tw_base_table(Prime62 p, uint64_t w_tw_mont, int num_limbs) {
    std::vector<uint64_t> tab(static_cast<size_t>(num_limbs) * 256u, p.one_mont);
    uint64_t step = w_tw_mont;
    for (int l = 0; l < num_limbs; ++l) {
        uint64_t cur = p.one_mont;
        for (uint32_t d = 0; d < 256u; ++d) {
            tab[static_cast<size_t>(l) * 256u + d] = reduce1q(cur, p);
            cur = mont_mul(cur, step, p);
        }
        // Next limb step = step^256 (8 squarings)
        for (int s = 0; s < 8; ++s) step = mont_mul(step, step, p);
    }
    return tab;
}

inline void build_full_tw256_shoup(Prime62 p, uint64_t w_tw_mont,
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

inline void build_bK_shoup_table(Prime62 p, uint64_t w_tw_mont, uint64_t suffix,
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
                        throw std::runtime_error("NttPlan::init strided SMEM exceeds device max opt-in SMEM");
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
                  bool forward, uint64_t scale_mont = 0ULL,
                  const uint64_t* ext_tw_lo = nullptr, const uint64_t* ext_tw_hi = nullptr,
                  int ext_logM = 0, uint64_t ext_scale_mont = 0ULL) const {
        const int logL = axes[idx];
        const uint32_t L = 1u << logL;
        const uint64_t* roots = forward ? d_fwd_roots[idx] : d_inv_roots[idx];
        const uint64_t* roots_s = forward ? d_fwd_roots_shoup[idx] : d_inv_roots_shoup[idx];
        if (suffix == 1ULL) {
            if (L == 256u) {
                const uint32_t gx = static_cast<uint32_t>((num_hi + 15ULL) / 16ULL);
                k_ntt256_reg_row<<<gx, 256u>>>(
                    d_a, p, roots, roots_s, num_hi, forward, scale_mont,
                    ext_tw_lo, ext_tw_hi, ext_logM, ext_scale_mont);
            } else {
                const uint32_t smem_b = L * sizeof(uint64_t);
                const uint32_t gx = static_cast<uint32_t>(std::min<uint64_t>(num_hi, 65535ULL));
                const uint32_t gy = static_cast<uint32_t>((num_hi + gx - 1ULL) / gx);
                k_axis_ntt_row<<<dim3(gx, gy), 128u, smem_b>>>(
                    d_a, p, roots, roots_s, L, num_hi, forward, scale_mont,
                    ext_tw_lo, ext_tw_hi, ext_logM, ext_scale_mont);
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

    void forward_ntt(uint64_t* d_a,
                     const uint64_t* ext_tw_lo = nullptr, const uint64_t* ext_tw_hi = nullptr,
                     uint64_t ext_scale_mont = 0ULL) const {
        uint64_t suffix = N;
        uint64_t num_hi = 1ULL;
        for (size_t i = 0; i < axes.size(); ++i) {
            suffix >>= axes[i];
            const bool is_last = (i + 1u == axes.size());
            run_axis(d_a, i, suffix, num_hi, true, 0ULL,
                     is_last ? ext_tw_lo : nullptr,
                     is_last ? ext_tw_hi : nullptr,
                     logN,
                     is_last ? ext_scale_mont : 0ULL);
            num_hi <<= axes[i];
        }
    }

    void inverse_ntt(uint64_t* d_a,
                     const uint64_t* ext_tw_lo = nullptr, const uint64_t* ext_tw_hi = nullptr,
                     uint64_t ext_scale_mont = 0ULL) const {
        uint64_t suffix = 1ULL;
        uint64_t num_hi = N;
        for (int i = static_cast<int>(axes.size()) - 1; i >= 0; --i) {
            num_hi >>= axes[i];
            const uint64_t sc = (i == 0) ? inv_n_mont : 0ULL;
            const bool is_first = (i == static_cast<int>(axes.size()) - 1);
            run_axis(d_a, static_cast<size_t>(i), suffix, num_hi, false, sc,
                     is_first ? ext_tw_lo : nullptr,
                     is_first ? ext_tw_hi : nullptr,
                     logN,
                     is_first ? ext_scale_mont : 0ULL);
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

// Multiply two canonical bn-128 F_p polynomials on GPU using 5-prime CRT-NTT.
inline void poly_mul_crt5_gpu(const bn128::Curve128& curve,
                              const bn128::Fp* d_a, uint64_t len_a,
                              const bn128::Fp* d_b, uint64_t len_b,
                              bn128::Fp* d_out, uint64_t out_len)
{
    if (len_a == 0 || len_b == 0) {
        throw std::invalid_argument("poly_mul_crt5_gpu: empty input polynomial");
    }
    const uint64_t need = len_a + len_b - 1ULL;
    if (need > (1ULL << 36)) {
        throw std::invalid_argument("poly_mul_crt5_gpu: convolution size exceeds 2^36");
    }
    int logN = 1;
    while ((1ULL << logN) < need) ++logN;
    const uint64_t N = 1ULL << logN;
    if (out_len == 0 || out_len > N) {
        throw std::invalid_argument("poly_mul_crt5_gpu: out_len must be in [1, N]");
    }

    uint64_t* d_res[NUM_CRT_PRIMES] = {};
    uint64_t* d_tmp = nullptr;
    auto cleanup = [&]() {
        if (d_tmp) cudaFree(d_tmp);
        for (int i = 0; i < NUM_CRT_PRIMES; ++i) {
            if (d_res[i]) cudaFree(d_res[i]);
        }
    };
    try {
        CUDA_CHECK(cudaMalloc(&d_tmp, N * sizeof(uint64_t)));
        const uint32_t gridN = static_cast<uint32_t>((N + 255ULL) / 256ULL);

        for (int i = 0; i < NUM_CRT_PRIMES; ++i) {
            CUDA_CHECK(cudaMalloc(&d_res[i], N * sizeof(uint64_t)));
            NttPlan plan;
            plan.init(logN, PRIMES[i]);
            k_fp128_to_ntt_mont<<<gridN, 256u>>>(d_a, len_a, d_res[i], N, PRIMES[i]);
            k_fp128_to_ntt_mont<<<gridN, 256u>>>(d_b, len_b, d_tmp, N, PRIMES[i]);
            CUDA_CHECK(cudaGetLastError());
            plan.forward_ntt(d_res[i]);
            plan.forward_ntt(d_tmp);
            k_pointwise_mul<<<gridN, 256u>>>(d_res[i], d_tmp, N, PRIMES[i]);
            CUDA_CHECK(cudaGetLastError());
            plan.inverse_ntt(d_res[i]);
            plan.destroy();
        }
        cudaFree(d_tmp);
        d_tmp = nullptr;

        Garner5Gpu g = make_garner5_gpu(curve);
        const uint32_t gridO = static_cast<uint32_t>((out_len + 255ULL) / 256ULL);
        k_crt5_to_fp128<<<gridO, 256u>>>(d_res[0], d_res[1], d_res[2], d_res[3], d_res[4],
                                         d_out, out_len, g);
        CUDA_CHECK(cudaGetLastError());
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();
}

} // namespace bn128_gpu
