// Clean-room MIT CUDA 62-bit inner-NTT verifier & benchmarker for bn-128
// cyclic-correlation (BN128_PRIMES62, P = 2^25 = 256 MiB/prime -> < 10 GB VRAM!).
//
// Uses Harvey-Shoup butterflies (3 mul64/bfly, Mont elements + standard Shoup roots),
// L1 8-bit twiddle tables, and bit-reversed sequential twiddle stepping (640 B extra SMEM).
// All 5 primes satisfy lcm(12 * 370 * 23, 2^25) | (q - 1) and prod = 2^310.00 > 2^294.25.
//
// Credits:
//   - Cyclic-correlation 3-level splitting credited to Juho Hanhimaki (MIT License):
//       https://github.com/juho-hanhimaki/cyclic-correlation-gaussian-period-dlp
//       https://github.com/juho-hanhimaki/bls12-184-campaign
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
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

#ifndef CC_PRIME_TYPE_DEFINED
struct Prime62CC {
    uint64_t q;
    uint64_t q2;
    uint64_t q_inv;    // -q^{-1} mod 2^64
    uint64_t one_mont; // 2^64 mod q
    uint64_t r2;       // 2^128 mod q
    uint64_t w_root;   // primitive 2^CC_ROOT_EXP-th root (standard form)
};
#endif

static uint64_t mulmod_host(uint64_t a, uint64_t b, uint64_t q) {
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) % q);
}
static uint64_t powmod_host(uint64_t b, uint64_t e, uint64_t q) {
    uint64_t r = 1ULL;
    b %= q;
    while (e) {
        if (e & 1ULL) r = mulmod_host(r, b, q);
        b = mulmod_host(b, b, q);
        e >>= 1;
    }
    return r;
}
static uint64_t shoup_precomp(uint64_t w, uint64_t q) {
    return static_cast<uint64_t>((static_cast<unsigned __int128>(w) << 64) / q);
}

[[maybe_unused]] static Prime62CC make_prime(uint64_t q, uint64_t w_root_std) {
    uint64_t inv = 1ULL;
    for (int i = 0; i < 6; ++i) inv *= (2ULL - q * inv);
    const uint64_t one_m = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) % q);
    const uint64_t r2 = mulmod_host(one_m, one_m, q);
    return Prime62CC{q, 2ULL * q, static_cast<uint64_t>(0ULL - inv), one_m, r2, w_root_std};
}

// Exact verified 5 x <2^62 primes for bn-128 d=2^40.252, P=2^25 (prod = 2^310.00).
#ifndef CC_CUSTOM_PRIMES
static constexpr const char *CC_CURVE_NAME = "bn-128";
static constexpr const char *CC_PRIMES_LABEL = "BN128_PRIMES62";
static constexpr int CC_NUM_PRIMES = 5;
static constexpr int CC_ROOT_EXP = 25;
static constexpr int CC_BENCH_KS[] = {20, 24, 25};
static constexpr uint64_t CC_RNG_SEED = 0xB128CC62ULL;
static const Prime62CC PRIMES_RAW[CC_NUM_PRIMES] = {
    make_prime(4611673224558673921ULL,  790089417126145952ULL),
    make_prime(4611671939591700481ULL, 4166407633034645194ULL),
    make_prime(4611669797980078081ULL, 1121282035292673742ULL),
    make_prime(4611668084690780161ULL, 4162944954975441818ULL),
    make_prime(4611666799723806721ULL,  745801454792234057ULL),
};
#endif

__host__ __device__ __forceinline__ uint64_t mul64_hi(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
    return __umul64hi(a, b);
#else
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
}

__host__ __device__ __forceinline__ uint64_t mont_mul_lazy(uint64_t a, uint64_t b, Prime62CC p) {
    const uint64_t plo = a * b, phi = mul64_hi(a, b);
    const uint64_t m = plo * p.q_inv;
    const uint64_t mlo = m * p.q, mhi = mul64_hi(m, p.q);
    return phi + mhi + ((plo + mlo < plo) ? 1ULL : 0ULL);
}

__host__ __device__ __forceinline__ uint64_t shoup_mul_lazy(uint64_t a, uint64_t w, uint64_t ws, Prime62CC p) {
    return a * w - mul64_hi(a, ws) * p.q;
}

__host__ __device__ __forceinline__ uint64_t add_lazy(uint64_t a, uint64_t b, Prime62CC p) {
    const uint64_t s = a + b;
    return s >= p.q2 ? s - p.q2 : s;
}

__host__ __device__ __forceinline__ uint64_t sub_lazy(uint64_t a, uint64_t b, Prime62CC p) {
    const uint64_t d = a + p.q2 - b;
    return d >= p.q2 ? d - p.q2 : d;
}

__host__ __device__ __forceinline__ uint64_t reduce1q(uint64_t a, Prime62CC p) {
    return a >= p.q ? a - p.q : a;
}

__host__ __device__ __forceinline__ uint64_t to_mont(uint64_t x, Prime62CC p) {
    return reduce1q(mont_mul_lazy(x, p.r2, p), p);
}

__host__ __device__ __forceinline__ uint64_t from_mont(uint64_t x, Prime62CC p) {
    return reduce1q(mont_mul_lazy(x, 1ULL, p), p);
}

__device__ __forceinline__ uint32_t bitrev(uint32_t x, int logn) {
    return __brev(x) >> (32 - logn);
}

static constexpr uint32_t TILE = 16u;

__global__ void k_row_shoup(uint64_t* __restrict__ a, Prime62CC p,
                            const uint64_t* __restrict__ rs, const uint64_t* __restrict__ rsh,
                            uint32_t L, uint64_t num_rows, bool forward, uint64_t scale_mont) {
    extern __shared__ uint64_t smem[];
    const uint64_t row = static_cast<uint64_t>(blockIdx.x) + static_cast<uint64_t>(blockIdx.y) * gridDim.x;
    if (row >= num_rows) return;
    const uint32_t tid = threadIdx.x, nthr = blockDim.x, halfL = L >> 1;
    uint64_t* rp = a + row * static_cast<uint64_t>(L);
    for (uint32_t r = tid; r < L; r += nthr) smem[r] = rp[r];
    __syncthreads();
    if (forward) {
        for (uint32_t m = L; m >= 2u; m >>= 1) {
            const uint32_t mh = m >> 1;
            const int sh = __ffs(mh) - 1;
            for (uint32_t bf = tid; bf < halfL; bf += nthr) {
                const uint32_t j = bf & (mh - 1u), i0 = (bf >> sh) * m + j, i1 = i0 + mh;
                const uint64_t u = smem[i0], v = smem[i1];
                smem[i0] = add_lazy(u, v, p);
                smem[i1] = shoup_mul_lazy(sub_lazy(u, v, p), rs[mh + j], rsh[mh + j], p);
            }
            __syncthreads();
        }
    } else {
        for (uint32_t m = 2u; m <= L; m <<= 1) {
            const uint32_t mh = m >> 1;
            const int sh = __ffs(mh) - 1;
            for (uint32_t bf = tid; bf < halfL; bf += nthr) {
                const uint32_t j = bf & (mh - 1u), i0 = (bf >> sh) * m + j, i1 = i0 + mh;
                const uint64_t u = smem[i0];
                const uint64_t v = shoup_mul_lazy(smem[i1], rs[mh + j], rsh[mh + j], p);
                smem[i0] = add_lazy(u, v, p);
                smem[i1] = sub_lazy(u, v, p);
            }
            __syncthreads();
        }
    }
    for (uint32_t r = tid; r < L; r += nthr) {
        uint64_t v = smem[r];
        if (!forward && scale_mont != 0ULL) v = reduce1q(mont_mul_lazy(v, scale_mont, p), p);
        rp[r] = v;
    }
}

__global__ void k_strided_shoup(uint64_t* __restrict__ a, Prime62CC p,
                                const uint64_t* __restrict__ rs, const uint64_t* __restrict__ rsh,
                                const uint64_t* __restrict__ tw_tab, int tw_limbs,
                                uint32_t L, int logL, uint64_t suffix, uint64_t num_hi,
                                bool forward, uint64_t scale_mont) {
    extern __shared__ uint64_t smem[];
    const uint32_t smem_stride = TILE + 1u; // +1 eliminates 2-way SMEM bank conflicts on uint64_t[16]
    uint64_t* s_b1 = smem + L * smem_stride;
    uint64_t* s_bK_pow = s_b1 + TILE;
    const uint64_t lo_tile = static_cast<uint64_t>(blockIdx.x) * TILE;
    const uint64_t hi = static_cast<uint64_t>(blockIdx.y) + static_cast<uint64_t>(blockIdx.z) * gridDim.y;
    if (hi >= num_hi) return;
    const uint32_t tid = threadIdx.x, nthr = blockDim.x, halfL = L >> 1;
    const int logK = logL - 4;
    const uint32_t K = L >> 4;
    const uint64_t base = hi * (static_cast<uint64_t>(L) * suffix);
    const uint32_t r0 = tid >> 4, t = tid & (TILE - 1u);

    auto build_tw = [&]() {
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
            uint64_t p2 = mont_mul_lazy(bK, bK, p); s_bK_pow[TILE + tid] = p2;
            uint64_t p4 = mont_mul_lazy(p2, p2, p); s_bK_pow[2u * TILE + tid] = p4;
            uint64_t p8 = mont_mul_lazy(p4, p4, p); s_bK_pow[3u * TILE + tid] = p8;
        }
    };

    if (forward) {
        for (uint32_t idx = tid; idx < L * TILE; idx += nthr) {
            const uint32_t r = idx >> 4, tc = idx & 15u;
            const uint64_t lo = lo_tile + tc;
            smem[r * smem_stride + tc] = (lo < suffix) ? a[base + static_cast<uint64_t>(r) * suffix + lo] : 0ULL;
        }
        build_tw();
        __syncthreads();
    } else {
        build_tw();
        __syncthreads();
        const uint64_t lo = lo_tile + t;
        if (lo < suffix) {
            const uint32_t hn = bitrev(r0, 4);
            uint64_t cur = p.one_mont;
            if (hn & 1u) cur = mont_mul_lazy(cur, s_bK_pow[t], p);
            if (hn & 2u) cur = mont_mul_lazy(cur, s_bK_pow[TILE + t], p);
            if (hn & 4u) cur = mont_mul_lazy(cur, s_bK_pow[2u * TILE + t], p);
            if (hn & 8u) cur = mont_mul_lazy(cur, s_bK_pow[3u * TILE + t], p);
            const uint64_t b1 = s_b1[t];
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t j = (logK > 0) ? bitrev(k, logK) : 0u;
                const uint32_t r = r0 + (j << 4);
                smem[r * smem_stride + t] = mont_mul_lazy(a[base + static_cast<uint64_t>(r) * suffix + lo], cur, p);
                if (k + 1u < K) cur = mont_mul_lazy(cur, b1, p);
            }
        } else {
            for (uint32_t r = r0; r < L; r += (nthr >> 4)) smem[r * smem_stride + t] = 0ULL;
        }
        __syncthreads();
    }
    if (forward) {
        for (uint32_t m = L; m >= 2u; m >>= 1) {
            const uint32_t mh = m >> 1;
            const int sh = __ffs(mh) - 1;
            for (uint32_t pidx = tid; pidx < halfL * TILE; pidx += nthr) {
                const uint32_t tc = pidx & 15u, bf = pidx >> 4;
                const uint32_t j = bf & (mh - 1u), i0 = (bf >> sh) * m + j, i1 = i0 + mh;
                const uint64_t u = smem[i0 * smem_stride + tc], v = smem[i1 * smem_stride + tc];
                smem[i0 * smem_stride + tc] = add_lazy(u, v, p);
                smem[i1 * smem_stride + tc] = shoup_mul_lazy(sub_lazy(u, v, p), rs[mh + j], rsh[mh + j], p);
            }
            __syncthreads();
        }
    } else {
        for (uint32_t m = 2u; m <= L; m <<= 1) {
            const uint32_t mh = m >> 1;
            const int sh = __ffs(mh) - 1;
            for (uint32_t pidx = tid; pidx < halfL * TILE; pidx += nthr) {
                const uint32_t tc = pidx & 15u, bf = pidx >> 4;
                const uint32_t j = bf & (mh - 1u), i0 = (bf >> sh) * m + j, i1 = i0 + mh;
                const uint64_t u = smem[i0 * smem_stride + tc];
                const uint64_t v = shoup_mul_lazy(smem[i1 * smem_stride + tc], rs[mh + j], rsh[mh + j], p);
                smem[i0 * smem_stride + tc] = add_lazy(u, v, p);
                smem[i1 * smem_stride + tc] = sub_lazy(u, v, p);
            }
            __syncthreads();
        }
    }
    if (forward) {
        const uint64_t lo = lo_tile + t;
        if (lo < suffix) {
            const uint32_t hn = bitrev(r0, 4);
            uint64_t cur = p.one_mont;
            if (hn & 1u) cur = mont_mul_lazy(cur, s_bK_pow[t], p);
            if (hn & 2u) cur = mont_mul_lazy(cur, s_bK_pow[TILE + t], p);
            if (hn & 4u) cur = mont_mul_lazy(cur, s_bK_pow[2u * TILE + t], p);
            if (hn & 8u) cur = mont_mul_lazy(cur, s_bK_pow[3u * TILE + t], p);
            const uint64_t b1 = s_b1[t];
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t j = (logK > 0) ? bitrev(k, logK) : 0u;
                const uint32_t r = r0 + (j << 4);
                a[base + static_cast<uint64_t>(r) * suffix + lo] = mont_mul_lazy(smem[r * smem_stride + t], cur, p);
                if (k + 1u < K) cur = mont_mul_lazy(cur, b1, p);
            }
        }
    } else {
        for (uint32_t idx = tid; idx < L * TILE; idx += nthr) {
            const uint32_t r = idx >> 4, tc = idx & 15u;
            const uint64_t lo = lo_tile + tc;
            if (lo < suffix) {
                uint64_t v = smem[r * smem_stride + tc];
                if (scale_mont != 0ULL) v = reduce1q(mont_mul_lazy(v, scale_mont, p), p);
                a[base + static_cast<uint64_t>(r) * suffix + lo] = v;
            }
        }
    }
}

__global__ void k_pointwise_mul(uint64_t* __restrict__ a, const uint64_t* __restrict__ b, uint64_t n, Prime62CC p) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) a[i] = mont_mul_lazy(a[i], b[i], p);
}

struct PlanCC {
    int logN = 0;
    uint64_t N = 0;
    Prime62CC p{};
    std::vector<int> axes;
    std::vector<uint64_t*> d_rf, d_rf_s, d_ri, d_ri_s, d_twf, d_twi;
    std::vector<int> tw_limbs;
    uint64_t inv_n_mont = 0;

    static std::vector<int> split(int k) {
        if (k <= 8) return {k};
        if (k <= 16) return {(k + 1) / 2, k - (k + 1) / 2};
        int a = (k + 2) / 3, b = (k - a + 1) / 2;
        return {a, b, k - a - b};
    }

    PlanCC() = default;
    PlanCC(const PlanCC&) = delete;
    PlanCC& operator=(const PlanCC&) = delete;

    void init(int k, Prime62CC prime) {
        destroy();
        if (k < 1 || k > CC_ROOT_EXP) {
            fprintf(stderr, "PlanCC::init supports 1 <= k <= %d (got %d)\n", CC_ROOT_EXP, k);
            std::exit(1);
        }
        int dev = 0;
        int max_optin = 48 * 1024;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
        logN = k; N = 1ULL << k; p = prime; axes = split(k);
        auto smem_for_L = [](uint32_t L) -> uint32_t {
            return static_cast<uint32_t>((L * (TILE + 1u) + 5u * TILE) * 8u);
        };
        while (true) {
            bool split_any = false;
            for (size_t i = 0; i < axes.size(); ++i) {
                if (smem_for_L(1u << axes[i]) > static_cast<uint32_t>(max_optin) && axes[i] >= 8) {
                    const int a0 = axes[i] - 4;
                    axes[i] = 4;
                    axes.insert(axes.begin() + static_cast<std::ptrdiff_t>(i) + 1, a0);
                    split_any = true;
                    break;
                }
            }
            if (!split_any) break;
        }
        inv_n_mont = to_mont(powmod_host(N % p.q, p.q - 2ULL, p.q), p);
        uint32_t max_smem = 0;
        uint64_t suf = N;
        for (size_t i = 0; i < axes.size(); ++i) {
            const uint32_t L = 1u << axes[i];
            suf >>= axes[i];
            if (suf > 1ULL && axes[i] < 4) {
                fprintf(stderr, "PlanCC::init requires strided axis logL >= 4 (got %d)\n", axes[i]);
                std::exit(1);
            }
            const int log_suf = (suf > 1ULL) ? __builtin_ctzll(suf) : 0;
            const int lp = axes[i] + log_suf;
            const uint64_t wf_s = powmod_host(p.w_root, 1ULL << (CC_ROOT_EXP - lp), p.q);
            const uint64_t wi_s = powmod_host(wf_s, p.q - 2ULL, p.q);
            uint64_t *dtf = nullptr, *dti = nullptr;
            int limbs = 0;
            if (suf > 1ULL) {
                max_smem = std::max(max_smem, smem_for_L(L));
                limbs = (log_suf + 7) / 8;
                auto mk_tab = [&](uint64_t w_std) {
                    std::vector<uint64_t> tab(limbs * 256, p.one_mont);
                    uint64_t step = to_mont(w_std, p);
                    for (int l = 0; l < limbs; ++l) {
                        uint64_t cur = p.one_mont;
                        for (int d = 0; d < 256; ++d) {
                            tab[l * 256 + d] = reduce1q(cur, p);
                            cur = reduce1q(mont_mul_lazy(cur, step, p), p);
                        }
                        for (int s = 0; s < 8; ++s) step = reduce1q(mont_mul_lazy(step, step, p), p);
                    }
                    return tab;
                };
                auto tf = mk_tab(wf_s), ti = mk_tab(wi_s);
                CUDA_CHECK(cudaMalloc(&dtf, tf.size() * 8)); CUDA_CHECK(cudaMalloc(&dti, ti.size() * 8));
                CUDA_CHECK(cudaMemcpy(dtf, tf.data(), tf.size() * 8, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dti, ti.data(), ti.size() * 8, cudaMemcpyHostToDevice));
            }
            d_twf.push_back(dtf); d_twi.push_back(dti); tw_limbs.push_back(limbs);
            auto mk_r = [&](bool fwd) {
                uint64_t wb = powmod_host(p.w_root, 1ULL << (CC_ROOT_EXP - axes[i]), p.q);
                if (!fwd) wb = powmod_host(wb, p.q - 2ULL, p.q);
                std::vector<uint64_t> rs(L, 1ULL), rsh(L, shoup_precomp(1ULL, p.q));
                for (uint32_t mh = 1; mh < L; mh <<= 1) {
                    const uint64_t st = powmod_host(wb, L / (2u * mh), p.q);
                    uint64_t c = 1ULL;
                    for (uint32_t j = 0; j < mh; ++j) {
                        rs[mh + j] = c; rsh[mh + j] = shoup_precomp(c, p.q);
                        c = mulmod_host(c, st, p.q);
                    }
                }
                return std::pair<std::vector<uint64_t>, std::vector<uint64_t>>(rs, rsh);
            };
            auto rf = mk_r(true), ri = mk_r(false);
            uint64_t *p1, *p2, *p3, *p4;
            CUDA_CHECK(cudaMalloc(&p1, L * 8)); CUDA_CHECK(cudaMalloc(&p2, L * 8));
            CUDA_CHECK(cudaMalloc(&p3, L * 8)); CUDA_CHECK(cudaMalloc(&p4, L * 8));
            CUDA_CHECK(cudaMemcpy(p1, rf.first.data(), L * 8, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(p2, rf.second.data(), L * 8, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(p3, ri.first.data(), L * 8, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(p4, ri.second.data(), L * 8, cudaMemcpyHostToDevice));
            d_rf.push_back(p1); d_rf_s.push_back(p2); d_ri.push_back(p3); d_ri_s.push_back(p4);
        }
        if (max_smem > 48u * 1024u) {
            CUDA_CHECK(cudaFuncSetAttribute(k_strided_shoup, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(max_smem)));
        }
    }

    void run_axis(uint64_t* d_a, size_t idx, uint64_t suf, uint64_t hi, bool fwd, uint64_t sc) const {
        const int logL = axes[idx];
        const uint32_t L = 1u << logL;
        const uint64_t* rs = fwd ? d_rf[idx] : d_ri[idx];
        const uint64_t* rsh = fwd ? d_rf_s[idx] : d_ri_s[idx];
        if (suf == 1ULL) {
            const uint32_t gx = static_cast<uint32_t>(std::min<uint64_t>(hi, 65535ULL));
            const uint32_t gy = static_cast<uint32_t>((hi + gx - 1ULL) / gx);
            k_row_shoup<<<dim3(gx, gy), 128u, L * 8u>>>(d_a, p, rs, rsh, L, hi, fwd, sc);
        } else {
            const uint32_t smem = (L * (TILE + 1u) + 5u * TILE) * 8u;
            const uint32_t gx = static_cast<uint32_t>((suf + TILE - 1ULL) / TILE);
            const uint32_t gy = static_cast<uint32_t>(std::min<uint64_t>(hi, 65535ULL));
            const uint32_t gz = static_cast<uint32_t>((hi + gy - 1ULL) / gy);
            k_strided_shoup<<<dim3(gx, gy, gz), 256u, smem>>>(
                d_a, p, rs, rsh, fwd ? d_twf[idx] : d_twi[idx], tw_limbs[idx], L, logL, suf, hi, fwd, sc);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    void forward(uint64_t* d_a) const {
        uint64_t suf = N, hi = 1ULL;
        for (size_t i = 0; i < axes.size(); ++i) { suf >>= axes[i]; run_axis(d_a, i, suf, hi, true, 0ULL); hi <<= axes[i]; }
    }
    void inverse(uint64_t* d_a) const {
        uint64_t suf = 1ULL, hi = N;
        for (int i = static_cast<int>(axes.size()) - 1; i >= 0; --i) {
            hi >>= axes[i];
            run_axis(d_a, static_cast<size_t>(i), suf, hi, false, i == 0 ? inv_n_mont : 0ULL);
            suf <<= axes[i];
        }
    }
    ~PlanCC() { destroy(); }
    void destroy() noexcept {
        for (size_t i = 0; i < axes.size(); ++i) {
            (void)cudaFree(d_rf[i]); (void)cudaFree(d_rf_s[i]);
            (void)cudaFree(d_ri[i]); (void)cudaFree(d_ri_s[i]);
            if (d_twf[i]) (void)cudaFree(d_twf[i]);
            if (d_twi[i]) (void)cudaFree(d_twi[i]);
        }
        axes.clear();
        d_rf.clear(); d_rf_s.clear(); d_ri.clear(); d_ri_s.clear();
        d_twf.clear(); d_twi.clear(); tw_limbs.clear();
    }
};

} // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("%s cyclic-correlation GPU 62-bit inner-NTT suite on %s (SM %d.%d, %.2f GiB):\n",
           CC_CURVE_NAME, prop.name, prop.major, prop.minor, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    std::mt19937_64 rng(CC_RNG_SEED);
    // 1. Verify all CRT primes round-trip + cyclic convolution at k=16!
    for (int pi = 0; pi < CC_NUM_PRIMES; ++pi) {
        const int k = 16;
        const uint64_t N = 1ULL << k;
        const Prime62CC p = PRIMES_RAW[pi];
        std::vector<uint64_t> ha(N), hb(N), hma(N), hmb(N), ho(N);
        for (uint64_t i = 0; i < N; ++i) {
            ha[i] = rng() % p.q;
            hb[i] = (i < 32) ? (rng() % p.q) : 0ULL;
            hma[i] = to_mont(ha[i], p);
            hmb[i] = to_mont(hb[i], p);
        }
        PlanCC plan; plan.init(k, p);
        uint64_t *da, *db;
        CUDA_CHECK(cudaMalloc(&da, N * 8)); CUDA_CHECK(cudaMalloc(&db, N * 8));
        CUDA_CHECK(cudaMemcpy(da, hma.data(), N * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(db, hmb.data(), N * 8, cudaMemcpyHostToDevice));
        plan.forward(da); plan.forward(db);
        k_pointwise_mul<<<static_cast<uint32_t>((N + 255) / 256), 256>>>(da, db, N, p);
        CUDA_CHECK(cudaGetLastError());
        plan.inverse(da);
        CUDA_CHECK(cudaMemcpy(ho.data(), da, N * 8, cudaMemcpyDeviceToHost));
        for (int t = 0; t < 16; ++t) {
            const uint64_t idx = rng() % N;
            uint64_t ref = 0;
            for (uint64_t j = 0; j < 32; ++j) {
                ref += mulmod_host(ha[(idx + N - j) & (N - 1ULL)], hb[j], p.q);
                if (ref >= p.q) ref -= p.q;
            }
            if (from_mont(ho[idx], p) != ref) {
                fprintf(stderr, "FAIL: prime %d conv mismatch idx=%llu\n", pi, (unsigned long long)idx);
                return 1;
            }
        }
        CUDA_CHECK(cudaFree(db)); CUDA_CHECK(cudaFree(da)); plan.destroy();
        printf("  [ok] %s[%d] (q=%#llx) k=16 cyclic conv exact\n", CC_PRIMES_LABEL, pi, (unsigned long long)p.q);
    }

    // 2. Non-zero correctness verification + benchmark at curve's target P sizes
    for (int k : CC_BENCH_KS) {
        const uint64_t N = 1ULL << k;
        const Prime62CC p = PRIMES_RAW[0];
        PlanCC plan; plan.init(k, p);
        uint64_t *da, *db;
        CUDA_CHECK(cudaMalloc(&da, N * 8)); CUDA_CHECK(cudaMalloc(&db, N * 8));
        std::vector<uint64_t> ha_sparse(N, 0ULL), hb_sparse(N, 0ULL), ho(N);
        for (int i = 0; i < 8; ++i) {
            ha_sparse[(static_cast<uint64_t>(i) * 131071ULL) & (N - 1ULL)] = to_mont(rng() % p.q, p);
            hb_sparse[i] = to_mont(rng() % p.q, p);
        }
        CUDA_CHECK(cudaMemcpy(da, ha_sparse.data(), N * 8, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(db, hb_sparse.data(), N * 8, cudaMemcpyHostToDevice));
        plan.forward(da); plan.forward(db);
        k_pointwise_mul<<<static_cast<uint32_t>((N + 255) / 256), 256>>>(da, db, N, p);
        CUDA_CHECK(cudaGetLastError());
        plan.inverse(da);
        CUDA_CHECK(cudaMemcpy(ho.data(), da, N * 8, cudaMemcpyDeviceToHost));
        for (int i = 0; i < 8; ++i) {
            const uint64_t base_i = (static_cast<uint64_t>(i) * 131071ULL) & (N - 1ULL);
            const uint64_t av = from_mont(ha_sparse[base_i], p);
            for (int j = 0; j < 8; ++j) {
                const uint64_t idx = (base_i + j) & (N - 1ULL);
                const uint64_t ref = mulmod_host(av, from_mont(hb_sparse[j], p), p.q);
                if (from_mont(ho[idx], p) != ref) {
                    fprintf(stderr, "FAIL: k=%d non-zero conv mismatch at idx=%llu\n", k, (unsigned long long)idx);
                    return 1;
                }
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t e0, e1; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
        const int ITERS = 5;
        CUDA_CHECK(cudaEventRecord(e0));
        for (int it = 0; it < ITERS; ++it) {
            plan.forward(da); plan.forward(db);
            k_pointwise_mul<<<static_cast<uint32_t>((N + 255) / 256), 256>>>(da, db, N, p);
            CUDA_CHECK(cudaGetLastError());
            plan.inverse(da);
        }
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        ms /= ITERS;
        printf("  BENCH P=2^%d (%.1f MiB/buf, full conv fwd+fwd+pw+inv, verified): %.2f ms (%.2e conv/s, %.1f G elem/s)\n",
               k, N * 8.0 / (1024.0 * 1024.0), ms, 1e3 / ms, (3.0 * N / (ms * 1e-3)) / 1e9);
        CUDA_CHECK(cudaEventDestroy(e1)); CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaFree(db)); CUDA_CHECK(cudaFree(da)); plan.destroy();
    }
    printf("ALL %s CYCLIC-CORRELATION GPU INNER-NTT TESTS PASSED\n", CC_CURVE_NAME);
    return 0;
}
