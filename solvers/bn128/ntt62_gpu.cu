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
// Uses precomputed row twiddle roots in global/L1 cache (no per-butterfly mont_pow!).
__global__ void k_axis_ntt_row(
    uint64_t* __restrict__ a,
    Prime62 p,
    const uint64_t* __restrict__ roots, // length L (packed step roots: offset mh -> mh..2*mh-1)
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

// Fast strided kernel:
//   - Precomputed axis roots (eliminates O(logL) mont_pow inside butterflies).
//   - Baby-step/giant-step twiddle lookup tables s_tw_lo[16][TILE] & s_tw_hi[hi_lim][TILE]
//     in shared memory (supports L up to 512) so every element twiddle is just 1 mont_mul_lazy
//     instead of ~12 (coalesced across the 16-lane half-warp for each row r).
//   - Uses (blockIdx.y, blockIdx.z) for `hi` to support num_hi > 65535 (up to 4.29e9).
//   - Optional fused exit scaling (`scale_mont != 0`): eliminates the separate
//     k_scale_reduce DRAM read+write pass on the final inverse NTT stage!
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
    // Layout: smem[0 .. L*TILE-1] = data, then s_tw_lo[16*TILE], s_tw_hi[hi_lim*TILE]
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

    // Build BSGS twiddle table in parallel: 16 lanes (t = 0..15) compute base^k and base^(16*k)
    if (suffix > 1ULL && tid < TILE) {
        const uint64_t lo = lo_tile + tid;
        const uint64_t b1 = (lo < suffix) ? mont_pow(w_twiddle_mont, lo, p) : p.one_mont;
        uint64_t cur = p.one_mont;
        for (uint32_t k = 0; k < 16u; ++k) {
            s_tw_lo[k * TILE + tid] = cur;
            cur = mont_mul_lazy(cur, b1, p);
        }
        const uint64_t b16 = cur; // b1^16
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
            smem[idx] = 0ULL; // keep tail lanes initialized for Compute Sanitizer initcheck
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

static std::vector<uint64_t> build_roots(Prime62 p, uint32_t L, bool forward) {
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
        inv_n_mont = mont_pow(to_mont(N, p), p.q - 2ULL, p); // Mont form of N^(-1)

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
