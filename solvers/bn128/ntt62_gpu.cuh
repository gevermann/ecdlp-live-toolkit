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

__global__ void k_axis_ntt_row(
    uint64_t* __restrict__ a,
    Prime62 p,
    const uint64_t* __restrict__ roots,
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
                const uint64_t w = roots[mh + j];
                const uint64_t u = smem[i0];
                const uint64_t v = smem[i1];
                smem[i0] = mont_add_lazy(u, v, p);
                smem[i1] = mont_mul_lazy(mont_sub_lazy(u, v, p), w, p);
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
                const uint64_t w = roots[mh + j];
                const uint64_t u = smem[i0];
                const uint64_t v = mont_mul_lazy(smem[i1], w, p);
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

__global__ void k_axis_ntt_strided_fast(
    uint64_t* __restrict__ a,
    Prime62 p,
    const uint64_t* __restrict__ roots,
    uint64_t w_twiddle_mont,
    uint32_t L,
    int logL,
    uint64_t suffix,
    uint64_t num_hi,
    bool forward,
    uint64_t scale_mont)
{
    extern __shared__ uint64_t smem[];
    uint64_t* s_tw_lo = smem + L * TILE;
    uint64_t* s_tw_hi = s_tw_lo + 16u * TILE;
    const uint32_t hi_lim = (L + 15u) >> 4;

    const uint64_t lo_tile = static_cast<uint64_t>(blockIdx.x) * TILE;
    const uint64_t hi = static_cast<uint64_t>(blockIdx.y) +
                        static_cast<uint64_t>(blockIdx.z) * static_cast<uint64_t>(gridDim.y);
    if (hi >= num_hi) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t nthr = blockDim.x;
    const uint32_t halfL = L >> 1;
    const uint64_t base = hi * (static_cast<uint64_t>(L) * suffix);
    const uint32_t total_elems = L * TILE;

    if (suffix > 1ULL && tid < TILE) {
        const uint64_t lo = lo_tile + tid;
        const uint64_t b1 = (lo < suffix) ? mont_pow(w_twiddle_mont, lo, p) : p.one_mont;
        uint64_t cur = p.one_mont;
        for (uint32_t k = 0; k < 16u; ++k) {
            s_tw_lo[k * TILE + tid] = cur;
            cur = mont_mul_lazy(cur, b1, p);
        }
        const uint64_t b16 = cur;
        cur = p.one_mont;
        for (uint32_t k = 0; k < hi_lim; ++k) {
            s_tw_hi[k * TILE + tid] = cur;
            cur = mont_mul_lazy(cur, b16, p);
        }
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < total_elems; idx += nthr) {
        const uint32_t r = idx >> 4;
        const uint32_t t = idx & (TILE - 1u);
        const uint64_t lo = lo_tile + t;
        if (lo < suffix) {
            uint64_t v = a[base + static_cast<uint64_t>(r) * suffix + lo];
            if (!forward && suffix > 1ULL) {
                const uint32_t br = bitrev(r, logL);
                const uint64_t tw = mont_mul_lazy(s_tw_lo[(br & 15u) * TILE + t],
                                                  s_tw_hi[(br >> 4) * TILE + t], p);
                v = mont_mul_lazy(v, tw, p);
            }
            smem[idx] = v;
        } else {
            smem[idx] = 0ULL;
        }
    }
    __syncthreads();

    if (forward) {
        for (uint32_t m = L; m >= 2u; m >>= 1) {
            const uint32_t mh = m >> 1;
            const int sh = __ffs(mh) - 1;
            for (uint32_t pidx = tid; pidx < halfL * TILE; pidx += nthr) {
                const uint32_t t = pidx & (TILE - 1u);
                const uint32_t bf = pidx >> 4;
                const uint32_t j = bf & (mh - 1u);
                const uint32_t i0 = (bf >> sh) * m + j;
                const uint32_t i1 = i0 + mh;
                const uint64_t w = roots[mh + j];
                const uint64_t u = smem[i0 * TILE + t];
                const uint64_t v = smem[i1 * TILE + t];
                smem[i0 * TILE + t] = mont_add_lazy(u, v, p);
                smem[i1 * TILE + t] = mont_mul_lazy(mont_sub_lazy(u, v, p), w, p);
            }
            __syncthreads();
        }
    } else {
        for (uint32_t m = 2u; m <= L; m <<= 1) {
            const uint32_t mh = m >> 1;
            const int sh = __ffs(mh) - 1;
            for (uint32_t pidx = tid; pidx < halfL * TILE; pidx += nthr) {
                const uint32_t t = pidx & (TILE - 1u);
                const uint32_t bf = pidx >> 4;
                const uint32_t j = bf & (mh - 1u);
                const uint32_t i0 = (bf >> sh) * m + j;
                const uint32_t i1 = i0 + mh;
                const uint64_t w = roots[mh + j];
                const uint64_t u = smem[i0 * TILE + t];
                const uint64_t v = mont_mul_lazy(smem[i1 * TILE + t], w, p);
                smem[i0 * TILE + t] = mont_add_lazy(u, v, p);
                smem[i1 * TILE + t] = mont_sub_lazy(u, v, p);
            }
            __syncthreads();
        }
    }

    for (uint32_t idx = tid; idx < total_elems; idx += nthr) {
        const uint32_t r = idx >> 4;
        const uint32_t t = idx & (TILE - 1u);
        const uint64_t lo = lo_tile + t;
        if (lo < suffix) {
            uint64_t v = smem[idx];
            if (forward && suffix > 1ULL) {
                const uint32_t br = bitrev(r, logL);
                const uint64_t tw = mont_mul_lazy(s_tw_lo[(br & 15u) * TILE + t],
                                                  s_tw_hi[(br >> 4) * TILE + t], p);
                v = mont_mul_lazy(v, tw, p);
            } else if (!forward && scale_mont != 0ULL) {
                v = reduce1q(mont_mul_lazy(v, scale_mont, p), p);
            }
            a[base + static_cast<uint64_t>(r) * suffix + lo] = v;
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

inline std::vector<uint64_t> build_roots(Prime62 p, uint32_t L, bool forward) {
    uint64_t w_base = mont_pow(p.omega_2_40_mont, 1ULL << (40 - __builtin_ctz(L)), p);
    if (!forward) w_base = mont_pow(w_base, p.q - 2ULL, p);
    std::vector<uint64_t> roots(L, p.one_mont);
    for (uint32_t mh = 1; mh < L; mh <<= 1) {
        const uint64_t step = mont_pow(w_base, L / (2u * mh), p);
        uint64_t cur = p.one_mont;
        for (uint32_t j = 0; j < mh; ++j) {
            roots[mh + j] = cur;
            cur = mont_mul(cur, step, p);
        }
    }
    return roots;
}

struct NttPlan {
    int logN = 0;
    uint64_t N = 0;
    Prime62 p{};
    std::vector<int> axes;
    std::vector<uint64_t*> d_fwd_roots;
    std::vector<uint64_t*> d_inv_roots;
    std::vector<uint64_t> w_tw_fwd;
    std::vector<uint64_t> w_tw_inv;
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

        uint32_t max_smem = 0u;
        uint64_t suffix = N;
        for (size_t i = 0; i < axes.size(); ++i) {
            const uint32_t L = 1u << axes[i];
            suffix >>= axes[i];
            const int log_prod = axes[i] + (suffix > 1ULL ? __builtin_ctzll(suffix) : 0);
            uint64_t wf = mont_pow(p.omega_2_40_mont, 1ULL << (40 - log_prod), p);
            uint64_t wi = mont_pow(wf, p.q - 2ULL, p);
            w_tw_fwd.push_back(wf);
            w_tw_inv.push_back(wi);
            if (suffix > 1ULL) {
                const uint32_t hi_lim = (L + 15u) >> 4;
                const uint32_t smem_b = (L * TILE + (16u + hi_lim) * TILE) * sizeof(uint64_t);
                if (smem_b > max_smem) max_smem = smem_b;
            }
            auto rf = build_roots(p, L, true);
            auto ri = build_roots(p, L, false);
            uint64_t *drf = nullptr, *dri = nullptr;
            CUDA_CHECK(cudaMalloc(&drf, L * sizeof(uint64_t)));
            CUDA_CHECK(cudaMalloc(&dri, L * sizeof(uint64_t)));
            CUDA_CHECK(cudaMemcpy(drf, rf.data(), L * sizeof(uint64_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dri, ri.data(), L * sizeof(uint64_t), cudaMemcpyHostToDevice));
            d_fwd_roots.push_back(drf);
            d_inv_roots.push_back(dri);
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
        const uint64_t w_tw = forward ? w_tw_fwd[idx] : w_tw_inv[idx];
        if (suffix == 1ULL) {
            const uint32_t smem_b = L * sizeof(uint64_t);
            const uint32_t gx = static_cast<uint32_t>(std::min<uint64_t>(num_hi, 65535ULL));
            const uint32_t gy = static_cast<uint32_t>((num_hi + gx - 1ULL) / gx);
            k_axis_ntt_row<<<dim3(gx, gy), 128u, smem_b>>>(d_a, p, roots, L, num_hi, forward, scale_mont);
        } else {
            const uint32_t hi_lim = (L + 15u) >> 4;
            const uint32_t smem_b = (L * TILE + (16u + hi_lim) * TILE) * sizeof(uint64_t);
            const uint32_t gx = static_cast<uint32_t>((suffix + TILE - 1ULL) / TILE);
            const uint32_t gy = static_cast<uint32_t>(std::min<uint64_t>(num_hi, 65535ULL));
            const uint32_t gz = static_cast<uint32_t>((num_hi + gy - 1ULL) / gy);
            k_axis_ntt_strided_fast<<<dim3(gx, gy, gz), 256u, smem_b>>>(
                d_a, p, roots, w_tw, L, logL, suffix, num_hi, forward, scale_mont);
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
        for (auto* ptr : d_inv_roots) cudaFree(ptr);
        d_fwd_roots.clear();
        d_inv_roots.clear();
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
