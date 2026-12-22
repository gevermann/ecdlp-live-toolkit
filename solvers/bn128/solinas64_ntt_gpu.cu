// Clean-room MIT head-to-head CUDA 64-bit NTT arithmetic benchmark:
//   - mont62:     Harvey lazy Montgomery (q < 2^62, 4 mul64/bfly) — baseline
//   - shoup62:    Harvey-Shoup precomputed root (q < 2^62, 3 mul64/bfly)
//   - solinas64:  q = 2^64 - 2^40 + 1 (0xffffff0000000001, v_2=40, 2 mul64 + shifts!)
//   - goldilocks: q = 2^64 - 2^32 + 1 (0xffffffff00000001, v_2=32, 2 mul64 + shifts!)
//
// All 5 Solinas-64 primes with v_2 >= 37 cover bn-128 (prod = 2^320 > 2^297):
//   q0 = 2^64 - 2^40 + 1           (v2=40, w=0x7341701d1cedc2d6)
//   q1 = 2^64 - 2^41 - 2^37 + 1    (v2=37, w=0x090abaa46c84956b)
//   q2 = 2^64 - 2^43 + 2^39 + 1    (v2=39, w=0x4088398381c61459)
//   q3 = 2^64 - 2^45 + 2^41 + 1    (v2=41, w=0x73e761ad6a63d91e)
//   q4 = 2^64 - 2^45 + 2^37 + 1    (v2=37, w=0x762d5946ece8a50c)
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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

static constexpr uint32_t TILE = 16u;

__device__ __forceinline__ uint32_t bitrev(uint32_t x, int logn) {
    return __brev(x) >> (32 - logn);
}

// =============================================================================
// Arithmetic backends (all provide add, sub, mul, mul_root, one, Q, root_2_k, max_v2)
// =============================================================================

struct Mont62Ops {
    static constexpr const char* NAME = "mont62";
    static constexpr uint64_t Q = 0x3fffc00000000001ULL;
    static constexpr uint64_t Q2 = 0x7fff800000000002ULL;
    static constexpr uint64_t Q_INV = 0x3fffbfffffffffffULL;
    static constexpr uint64_t ONE = 0x0000fffffffffffcULL;
    static constexpr uint64_t R2 = 0x3ff8bffbfffc000dULL;
    static constexpr uint64_t W_MAX = 0x37a96e1b6725891eULL;
    static constexpr int MAX_V2 = 40;

    __host__ __device__ __forceinline__ static uint64_t mul64_hi(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
        return __umul64hi(a, b);
#else
        return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
    }
    __host__ __device__ __forceinline__ static uint64_t mul(uint64_t a, uint64_t b) {
        uint64_t plo = a * b, phi = mul64_hi(a, b);
        uint64_t m = plo * Q_INV;
        uint64_t mlo = m * Q, mhi = mul64_hi(m, Q);
        uint64_t c = (plo + mlo < plo) ? 1ULL : 0ULL;
        return phi + mhi + c;
    }
    __host__ __device__ __forceinline__ static uint64_t mul_root(uint64_t a, uint64_t w, uint64_t /*ws*/) {
        return mul(a, w);
    }
    __host__ __device__ __forceinline__ static uint64_t add(uint64_t a, uint64_t b) {
        uint64_t s = a + b;
        return s >= Q2 ? s - Q2 : s;
    }
    __host__ __device__ __forceinline__ static uint64_t sub(uint64_t a, uint64_t b) {
        uint64_t d = a + Q2 - b;
        return d >= Q2 ? d - Q2 : d;
    }
    __host__ __device__ __forceinline__ static uint64_t to_rep(uint64_t x) {
        uint64_t r = mul(x, R2);
        return r >= Q ? r - Q : r;
    }
    __host__ __device__ __forceinline__ static uint64_t from_rep(uint64_t x) {
        uint64_t r = mul(x, 1ULL);
        return r >= Q ? r - Q : r;
    }
    __host__ __device__ __forceinline__ static uint64_t canon(uint64_t x) {
        return x >= Q ? x - Q : x;
    }
    __host__ __device__ __forceinline__ static uint64_t shoup_of(uint64_t /*w*/) { return 0ULL; }
};

struct Shoup62Ops {
    static constexpr const char* NAME = "shoup62";
    static constexpr uint64_t Q = 0x3fffc00000000001ULL;
    static constexpr uint64_t Q2 = 0x7fff800000000002ULL;
    static constexpr uint64_t ONE = Mont62Ops::ONE; // elements live in Montgomery domain!
    static constexpr int MAX_V2 = 40;

    __host__ __device__ __forceinline__ static uint64_t mul64_hi(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
        return __umul64hi(a, b);
#else
        return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
    }
    // Root table holds STANDARD roots w; elements live in Montgomery domain a*R.
    // Shoup mul computes (a*R)*w mod Q = (a*w)*R mod Q in ONLY 3 mul64 (lo + hi + lo)!
    __host__ __device__ __forceinline__ static uint64_t shoup_of(uint64_t w_mont) {
        uint64_t w_std = Mont62Ops::from_rep(w_mont);
        return static_cast<uint64_t>((static_cast<unsigned __int128>(w_std) << 64) / Q);
    }
    __host__ __device__ __forceinline__ static uint64_t mul_root(uint64_t a_mont, uint64_t w_mont, uint64_t ws_std) {
        // Note: make_plan stores w_std in rf[] when Ops is Shoup62Ops via root_rep().
        uint64_t t = mul64_hi(a_mont, ws_std);
        return a_mont * w_mont - t * Q; // in [0, 2q)
    }
    __host__ __device__ __forceinline__ static uint64_t mul(uint64_t a, uint64_t b) {
        return Mont62Ops::mul(a, b); // exact 4-mul64 Montgomery multiply!
    }
    __host__ __device__ __forceinline__ static uint64_t add(uint64_t a, uint64_t b) {
        uint64_t s = a + b;
        return s >= Q2 ? s - Q2 : s;
    }
    __host__ __device__ __forceinline__ static uint64_t sub(uint64_t a, uint64_t b) {
        uint64_t d = a + Q2 - b;
        return d >= Q2 ? d - Q2 : d;
    }
    __host__ __device__ __forceinline__ static uint64_t to_rep(uint64_t x) { return Mont62Ops::to_rep(x); }
    __host__ __device__ __forceinline__ static uint64_t from_rep(uint64_t x) {
        uint64_t y = x >= Q2 ? x - Q2 : x;
        return Mont62Ops::from_rep(y);
    }
    __host__ __device__ __forceinline__ static uint64_t canon(uint64_t x) { return x >= Q ? x - Q : x; }
};

struct Solinas40Ops {
    static constexpr const char* NAME = "solinas64";
    static constexpr uint64_t Q = 0xffffff0000000001ULL;     // 2^64 - 2^40 + 1
    static constexpr uint64_t EPS = 0x000000ffffffffffULL;   // 2^40 - 1
    static constexpr uint64_t ONE = 1ULL;
    static constexpr uint64_t W_MAX = 0x7341701d1cedc2d6ULL; // primitive 2^40-th root
    static constexpr int MAX_V2 = 40;

    __host__ __device__ __forceinline__ static uint64_t mul64_hi(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
        return __umul64hi(a, b);
#else
        return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
    }
    // 2 mul64 (lo + hi) + shifts/adds (ZERO extra mul64s!) — exact canonical mod Q.
    __host__ __device__ __forceinline__ static uint64_t mul(uint64_t a, uint64_t b) {
        uint64_t lo = a * b;
        uint64_t hi = mul64_hi(a, b);
        // Fold hi * 2^64 -> hi * (2^40 - 1) = (hi << 40) - hi
        uint64_t h_shl = hi << 40;
        uint64_t h_shr = hi >> 24;
        uint64_t p_lo = h_shl - hi;
        uint64_t p_hi = h_shr - ((h_shl < hi) ? 1ULL : 0ULL);
        uint64_t s_lo = lo + p_lo;
        uint64_t s_hi = p_hi + ((s_lo < lo) ? 1ULL : 0ULL); // <= 2^40
        // Fold s_hi * (2^40 - 1)
        uint64_t fs = s_hi << 40;
        uint64_t f_lo = fs - s_hi;
        uint64_t f_hi = (s_hi >> 24) - ((fs < s_hi) ? 1ULL : 0ULL); // <= 2^16
        uint64_t t_lo = s_lo + f_lo;
        uint64_t t_hi = f_hi + ((t_lo < s_lo) ? 1ULL : 0ULL); // <= 2^16 + 1
        // Final fold: t_hi * EPS < 2^57 (cannot overflow)
        uint64_t g = (t_hi << 40) - t_hi;
        uint64_t r = t_lo + g;
        if (r < t_lo) r += EPS;
        return r >= Q ? r - Q : r;
    }
    __host__ __device__ __forceinline__ static uint64_t mul_root(uint64_t a, uint64_t w, uint64_t /*ws*/) {
        return mul(a, w);
    }
    __host__ __device__ __forceinline__ static uint64_t add(uint64_t a, uint64_t b) {
        uint64_t s = a + b;
        uint64_t c = (s < a) ? EPS : 0ULL;
        uint64_t r = s + c;
        if (r < s) r += EPS;
        return r >= Q ? r - Q : r;
    }
    __host__ __device__ __forceinline__ static uint64_t sub(uint64_t a, uint64_t b) {
        uint64_t d = a - b;
        if (a < b) {
            uint64_t r = d - EPS;
            if (d < EPS) r -= EPS;
            return r;
        }
        return d;
    }
    __host__ __device__ __forceinline__ static uint64_t to_rep(uint64_t x) { return x % Q; }
    __host__ __device__ __forceinline__ static uint64_t from_rep(uint64_t x) { return x >= Q ? x - Q : x; }
    __host__ __device__ __forceinline__ static uint64_t canon(uint64_t x) { return from_rep(x); }
    __host__ __device__ __forceinline__ static uint64_t shoup_of(uint64_t /*w*/) { return 0ULL; }
};

struct GoldilocksOps {
    static constexpr const char* NAME = "goldilocks";
    static constexpr uint64_t Q = 0xffffffff00000001ULL;     // 2^64 - 2^32 + 1
    static constexpr uint64_t EPS = 0x00000000ffffffffULL;   // 2^32 - 1
    static constexpr uint64_t ONE = 1ULL;
    static constexpr uint64_t W_MAX = 0x185629dcda58878cULL; // primitive 2^32-th root
    static constexpr int MAX_V2 = 32;

    __host__ __device__ __forceinline__ static uint64_t mul64_hi(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
        return __umul64hi(a, b);
#else
        return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
    }
    // Branchless PTX Goldilocks 128->64 reduction: 2 mul64 + 1 shift + add.cc/sub.cc!
    __host__ __device__ __forceinline__ static uint64_t mul(uint64_t a, uint64_t b) {
        uint64_t lo = a * b;
        uint64_t hi = mul64_hi(a, b);
        uint64_t hi_lo = hi & EPS;
        uint64_t hi_hi = hi >> 32;
        uint64_t t0 = lo - hi_hi;
        uint64_t sub_eps = (lo < hi_hi) ? EPS : 0ULL;
        t0 -= sub_eps;
        uint64_t t1 = (hi_lo << 32) - hi_lo;
        uint64_t r = t0 + t1;
        uint64_t c = (r < t0) ? EPS : 0ULL;
        uint64_t r2 = r + c;
        r2 += (r2 < r) ? EPS : 0ULL;
        return r2 >= Q ? r2 - Q : r2;
    }
    __host__ __device__ __forceinline__ static uint64_t mul_root(uint64_t a, uint64_t w, uint64_t /*ws*/) {
        return mul(a, w);
    }
    __host__ __device__ __forceinline__ static uint64_t add(uint64_t a, uint64_t b) {
        uint64_t s = a + b;
        if (s < a) {
            uint64_t r = s + EPS;
            if (r < s) r += EPS;
            return r >= Q ? r - Q : r;
        }
        return s >= Q ? s - Q : s;
    }
    __host__ __device__ __forceinline__ static uint64_t sub(uint64_t a, uint64_t b) {
        uint64_t d = a - b;
        if (a < b) {
            uint64_t r = d - EPS;
            if (d < EPS) r -= EPS;
            return r;
        }
        return d;
    }
    __host__ __device__ __forceinline__ static uint64_t to_rep(uint64_t x) { return x % Q; }
    __host__ __device__ __forceinline__ static uint64_t from_rep(uint64_t x) { return x >= Q ? x - Q : x; }
    __host__ __device__ __forceinline__ static uint64_t canon(uint64_t x) { return from_rep(x); }
    __host__ __device__ __forceinline__ static uint64_t shoup_of(uint64_t /*w*/) { return 0ULL; }
};

template <typename Ops>
static uint64_t ops_pow(uint64_t base, uint64_t exp) {
    uint64_t res = Ops::ONE;
    while (exp) {
        if (exp & 1ULL) res = Ops::mul(res, base);
        base = Ops::mul(base, base);
        exp >>= 1;
    }
    return Ops::canon(res);
}

template <typename Ops>
static uint64_t get_w_max() {
    if constexpr (std::is_same_v<Ops, Shoup62Ops>) {
        return Mont62Ops::W_MAX; // Mont form (converted to std only for root table!)
    } else {
        return Ops::W_MAX;
    }
}

template <typename Ops>
static uint64_t root_store(uint64_t r) {
    if constexpr (std::is_same_v<Ops, Shoup62Ops>) {
        return Mont62Ops::from_rep(r); // store standard w for Shoup!
    } else {
        return r;
    }
}

template <typename Ops>
__global__ void k_row(uint64_t* __restrict__ a, const uint64_t* __restrict__ roots,
                      const uint64_t* __restrict__ roots_s, uint32_t L, uint64_t num_rows,
                      bool forward, uint64_t scale) {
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
                const uint32_t j = bf & (mh - 1u);
                const uint32_t i0 = (bf >> sh) * m + j, i1 = i0 + mh;
                const uint64_t u = smem[i0], v = smem[i1];
                smem[i0] = Ops::add(u, v);
                smem[i1] = Ops::mul_root(Ops::sub(u, v), roots[mh + j], roots_s[mh + j]);
            }
            __syncthreads();
        }
    } else {
        for (uint32_t m = 2u; m <= L; m <<= 1) {
            const uint32_t mh = m >> 1;
            const int sh = __ffs(mh) - 1;
            for (uint32_t bf = tid; bf < halfL; bf += nthr) {
                const uint32_t j = bf & (mh - 1u);
                const uint32_t i0 = (bf >> sh) * m + j, i1 = i0 + mh;
                const uint64_t u = smem[i0];
                const uint64_t v = Ops::mul_root(smem[i1], roots[mh + j], roots_s[mh + j]);
                smem[i0] = Ops::add(u, v);
                smem[i1] = Ops::sub(u, v);
            }
            __syncthreads();
        }
    }
    for (uint32_t r = tid; r < L; r += nthr) {
        uint64_t v = smem[r];
        if (!forward && scale != 0ULL) v = Ops::canon(Ops::mul(v, scale));
        rp[r] = v;
    }
}

template <typename Ops>
__global__ void k_strided(uint64_t* __restrict__ a, const uint64_t* __restrict__ roots,
                          const uint64_t* __restrict__ roots_s, uint64_t w_tw,
                          uint32_t L, int logL, uint64_t suffix, uint64_t num_hi,
                          bool forward, uint64_t scale) {
    extern __shared__ uint64_t smem[];
    uint64_t* s_tw_lo = smem + L * TILE;
    uint64_t* s_tw_hi = s_tw_lo + 16u * TILE;
    const uint32_t hi_lim = (L + 15u) >> 4;
    const uint64_t lo_tile = static_cast<uint64_t>(blockIdx.x) * TILE;
    const uint64_t hi = static_cast<uint64_t>(blockIdx.y) + static_cast<uint64_t>(blockIdx.z) * gridDim.y;
    if (hi >= num_hi) return;
    const uint32_t tid = threadIdx.x, nthr = blockDim.x, halfL = L >> 1;
    const uint64_t base = hi * (static_cast<uint64_t>(L) * suffix);
    const uint32_t total_elems = L * TILE;

    if (suffix > 1ULL && tid < TILE) {
        const uint64_t lo = lo_tile + tid;
        uint64_t b1 = Ops::ONE;
        if (lo < suffix) {
            uint64_t e = lo, bb = w_tw;
            while (e) { if (e & 1ULL) b1 = Ops::mul(b1, bb); bb = Ops::mul(bb, bb); e >>= 1; }
        }
        uint64_t cur = Ops::ONE;
        for (uint32_t k = 0; k < 16u; ++k) { s_tw_lo[k * TILE + tid] = cur; cur = Ops::mul(cur, b1); }
        const uint64_t b16 = cur;
        cur = Ops::ONE;
        for (uint32_t k = 0; k < hi_lim; ++k) { s_tw_hi[k * TILE + tid] = cur; cur = Ops::mul(cur, b16); }
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < total_elems; idx += nthr) {
        const uint32_t r = idx >> 4, t = idx & (TILE - 1u);
        const uint64_t lo = lo_tile + t;
        if (lo < suffix) {
            uint64_t v = a[base + static_cast<uint64_t>(r) * suffix + lo];
            if (!forward && suffix > 1ULL) {
                const uint32_t br = bitrev(r, logL);
                v = Ops::mul(v, Ops::mul(s_tw_lo[(br & 15u) * TILE + t], s_tw_hi[(br >> 4) * TILE + t]));
            }
            smem[idx] = v;
        } else smem[idx] = 0ULL;
    }
    __syncthreads();

    if (forward) {
        for (uint32_t m = L; m >= 2u; m >>= 1) {
            const uint32_t mh = m >> 1;
            const int sh = __ffs(mh) - 1;
            for (uint32_t pidx = tid; pidx < halfL * TILE; pidx += nthr) {
                const uint32_t t = pidx & (TILE - 1u), bf = pidx >> 4;
                const uint32_t j = bf & (mh - 1u), i0 = (bf >> sh) * m + j, i1 = i0 + mh;
                const uint64_t u = smem[i0 * TILE + t], v = smem[i1 * TILE + t];
                smem[i0 * TILE + t] = Ops::add(u, v);
                smem[i1 * TILE + t] = Ops::mul_root(Ops::sub(u, v), roots[mh + j], roots_s[mh + j]);
            }
            __syncthreads();
        }
    } else {
        for (uint32_t m = 2u; m <= L; m <<= 1) {
            const uint32_t mh = m >> 1;
            const int sh = __ffs(mh) - 1;
            for (uint32_t pidx = tid; pidx < halfL * TILE; pidx += nthr) {
                const uint32_t t = pidx & (TILE - 1u), bf = pidx >> 4;
                const uint32_t j = bf & (mh - 1u), i0 = (bf >> sh) * m + j, i1 = i0 + mh;
                const uint64_t u = smem[i0 * TILE + t];
                const uint64_t v = Ops::mul_root(smem[i1 * TILE + t], roots[mh + j], roots_s[mh + j]);
                smem[i0 * TILE + t] = Ops::add(u, v);
                smem[i1 * TILE + t] = Ops::sub(u, v);
            }
            __syncthreads();
        }
    }

    for (uint32_t idx = tid; idx < total_elems; idx += nthr) {
        const uint32_t r = idx >> 4, t = idx & (TILE - 1u);
        const uint64_t lo = lo_tile + t;
        if (lo < suffix) {
            uint64_t v = smem[idx];
            if (forward && suffix > 1ULL) {
                const uint32_t br = bitrev(r, logL);
                v = Ops::mul(v, Ops::mul(s_tw_lo[(br & 15u) * TILE + t], s_tw_hi[(br >> 4) * TILE + t]));
            } else if (!forward && scale != 0ULL) {
                v = Ops::canon(Ops::mul(v, scale));
            }
            a[base + static_cast<uint64_t>(r) * suffix + lo] = v;
        }
    }
}

static std::vector<int> split_logn(int logN) {
    if (logN <= 8) return {logN};
    if (logN <= 16) return {(logN + 1) / 2, logN - (logN + 1) / 2};
    if (logN <= 24) {
        int a = (logN + 2) / 3, b = (logN - a + 1) / 2;
        return {a, b, logN - a - b};
    }
    std::vector<int> out;
    int rem = logN;
    for (int p = 4; p > 0; --p) { int c = (rem + p - 1) / p; out.push_back(c); rem -= c; }
    return out;
}

template <typename Ops>
static void run_backend(int k_verify, const std::vector<int>& k_benches) {
    auto run_plan = [&](uint64_t* d_a, int k, bool fwd, auto& rf, auto& rsf, auto& wtf, uint64_t inv_n, auto& axes) {
        const uint64_t N = 1ULL << k;
        uint64_t suffix = fwd ? N : 1ULL;
        uint64_t num_hi = fwd ? 1ULL : N;
        for (int step = 0; step < static_cast<int>(axes.size()); ++step) {
            const int idx = fwd ? step : (static_cast<int>(axes.size()) - 1 - step);
            const int logL = axes[idx];
            const uint32_t L = 1u << logL;
            if (fwd) suffix >>= logL; else num_hi >>= logL;
            const uint64_t sc = (!fwd && idx == 0) ? inv_n : 0ULL;
            if (suffix == 1ULL) {
                const uint32_t gx = static_cast<uint32_t>(std::min<uint64_t>(num_hi, 65535ULL));
                const uint32_t gy = static_cast<uint32_t>((num_hi + gx - 1ULL) / gx);
                k_row<Ops><<<dim3(gx, gy), 128u, L * sizeof(uint64_t)>>>(d_a, rf[idx], rsf[idx], L, num_hi, fwd, sc);
            } else {
                const uint32_t hi_lim = (L + 15u) >> 4;
                const uint32_t smem_b = (L * TILE + (16u + hi_lim) * TILE) * sizeof(uint64_t);
                const uint32_t gx = static_cast<uint32_t>((suffix + TILE - 1ULL) / TILE);
                const uint32_t gy = static_cast<uint32_t>(std::min<uint64_t>(num_hi, 65535ULL));
                const uint32_t gz = static_cast<uint32_t>((num_hi + gy - 1ULL) / gy);
                k_strided<Ops><<<dim3(gx, gy, gz), 256u, smem_b>>>(d_a, rf[idx], rsf[idx], wtf[idx], L, logL, suffix, num_hi, fwd, sc);
            }
            CUDA_CHECK(cudaGetLastError());
            if (fwd) num_hi <<= logL; else suffix <<= logL;
        }
    };

    auto make_plan = [&](int k, std::vector<int>& axes,
                         std::vector<uint64_t*>& drf, std::vector<uint64_t*>& drsf,
                         std::vector<uint64_t*>& dri, std::vector<uint64_t*>& drsi,
                         std::vector<uint64_t>& wtf, std::vector<uint64_t>& wti, uint64_t& inv_n) {
        axes = split_logn(k);
        const uint64_t N = 1ULL << k;
        inv_n = ops_pow<Ops>(Ops::to_rep(N), Ops::Q - 2ULL);
        const uint64_t w_max = get_w_max<Ops>();
        uint64_t suffix = N;
        for (int logL : axes) {
            const uint32_t L = 1u << logL;
            suffix >>= logL;
            const int lp = logL + (suffix > 1ULL ? __builtin_ctzll(suffix) : 0);
            uint64_t wf = ops_pow<Ops>(w_max, 1ULL << (Ops::MAX_V2 - lp));
            uint64_t wi = ops_pow<Ops>(wf, Ops::Q - 2ULL);
            wtf.push_back(wf); wti.push_back(wi);
            uint64_t wb_f = ops_pow<Ops>(w_max, 1ULL << (Ops::MAX_V2 - logL));
            uint64_t wb_i = ops_pow<Ops>(wb_f, Ops::Q - 2ULL);
            std::vector<uint64_t> rf(L, root_store<Ops>(Ops::ONE)), rsf(L, Ops::shoup_of(Ops::ONE));
            std::vector<uint64_t> ri(L, root_store<Ops>(Ops::ONE)), rsi(L, Ops::shoup_of(Ops::ONE));
            for (uint32_t mh = 1; mh < L; mh <<= 1) {
                uint64_t sf = ops_pow<Ops>(wb_f, L / (2u * mh)), si = ops_pow<Ops>(wb_i, L / (2u * mh));
                uint64_t cf = Ops::ONE, ci = Ops::ONE;
                for (uint32_t j = 0; j < mh; ++j) {
                    rf[mh + j] = root_store<Ops>(cf); rsf[mh + j] = Ops::shoup_of(cf); cf = Ops::canon(Ops::mul(cf, sf));
                    ri[mh + j] = root_store<Ops>(ci); rsi[mh + j] = Ops::shoup_of(ci); ci = Ops::canon(Ops::mul(ci, si));
                }
            }
            uint64_t *p1, *p2, *p3, *p4;
            CUDA_CHECK(cudaMalloc(&p1, L * 8)); CUDA_CHECK(cudaMalloc(&p2, L * 8));
            CUDA_CHECK(cudaMalloc(&p3, L * 8)); CUDA_CHECK(cudaMalloc(&p4, L * 8));
            CUDA_CHECK(cudaMemcpy(p1, rf.data(), L * 8, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(p2, rsf.data(), L * 8, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(p3, ri.data(), L * 8, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(p4, rsi.data(), L * 8, cudaMemcpyHostToDevice));
            drf.push_back(p1); drsf.push_back(p2); dri.push_back(p3); drsi.push_back(p4);
        }
    };

    // Wait: in Shoup62Ops, mul() above uses Mont62Ops::mul (which computes a*b*R^{-1}).
    // For host make_plan/ops_pow, use exact 128-bit mod for non-root factors!
    {
        const int k = k_verify;
        const uint64_t N = 1ULL << k;
        std::vector<int> axes;
        std::vector<uint64_t*> drf, drsf, dri, drsi;
        std::vector<uint64_t> wtf, wti;
        uint64_t inv_n = 0;
        make_plan(k, axes, drf, drsf, dri, drsi, wtf, wti, inv_n);
        std::mt19937_64 rng(0x50114564ULL);
        std::vector<uint64_t> h_a(N), h_rep(N), h_out(N);
        for (uint64_t i = 0; i < N; ++i) { h_a[i] = rng() % Ops::Q; h_rep[i] = Ops::to_rep(h_a[i]); }
        uint64_t* d_a = nullptr;
        CUDA_CHECK(cudaMalloc(&d_a, N * 8));
        CUDA_CHECK(cudaMemcpy(d_a, h_rep.data(), N * 8, cudaMemcpyHostToDevice));
        run_plan(d_a, k, true, drf, drsf, wtf, inv_n, axes);
        run_plan(d_a, k, false, dri, drsi, wti, inv_n, axes);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_a, N * 8, cudaMemcpyDeviceToHost));
        for (uint64_t i = 0; i < N; ++i) {
            if (Ops::from_rep(h_out[i]) != h_a[i]) {
                fprintf(stderr, "FAIL: %s verify k=%d idx=%llu got=%llu exp=%llu\n",
                        Ops::NAME, k, (unsigned long long)i,
                        (unsigned long long)Ops::from_rep(h_out[i]), (unsigned long long)h_a[i]);
                std::exit(1);
            }
        }
        cudaFree(d_a);
        for (size_t i = 0; i < axes.size(); ++i) { cudaFree(drf[i]); cudaFree(drsf[i]); cudaFree(dri[i]); cudaFree(drsi[i]); }
        printf("PASS: %-10s verify k=%d (v2=%d, Q=%#llx)\n", Ops::NAME, k, Ops::MAX_V2, (unsigned long long)Ops::Q);
    }

    // Benchmark
    for (int k : k_benches) {
        if (k > Ops::MAX_V2) continue;
        size_t free_b = 0, total_b = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
        if ((1ULL << k) * 8ULL + (1ULL << 26) > free_b) continue;
        const uint64_t N = 1ULL << k;
        std::vector<int> axes;
        std::vector<uint64_t*> drf, drsf, dri, drsi;
        std::vector<uint64_t> wtf, wti;
        uint64_t inv_n = 0;
        make_plan(k, axes, drf, drsf, dri, drsi, wtf, wti, inv_n);
        uint64_t* d_a = nullptr;
        CUDA_CHECK(cudaMalloc(&d_a, N * 8));
        CUDA_CHECK(cudaMemset(d_a, 0, N * 8));
        run_plan(d_a, k, true, drf, drsf, wtf, inv_n, axes);
        run_plan(d_a, k, false, dri, drsi, wti, inv_n, axes);
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaEvent_t e0, e1, e2;
        CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1)); CUDA_CHECK(cudaEventCreate(&e2));
        float fwd = 0, inv = 0;
        const int ITERS = (k >= 31) ? 3 : 5;
        for (int it = 0; it < ITERS; ++it) {
            CUDA_CHECK(cudaEventRecord(e0));
            run_plan(d_a, k, true, drf, drsf, wtf, inv_n, axes);
            CUDA_CHECK(cudaEventRecord(e1));
            run_plan(d_a, k, false, dri, drsi, wti, inv_n, axes);
            CUDA_CHECK(cudaEventRecord(e2));
            CUDA_CHECK(cudaEventSynchronize(e2));
            float f = 0, iv = 0;
            CUDA_CHECK(cudaEventElapsedTime(&f, e0, e1));
            CUDA_CHECK(cudaEventElapsedTime(&iv, e1, e2));
            fwd += f; inv += iv;
        }
        fwd /= ITERS; inv /= ITERS;
        const double bw = (static_cast<double>(N) * 8.0 * 2.0 * axes.size()) / (fwd * 1e-3) / 1e9;
        const double bfly = (static_cast<double>(N) * 0.5 * k) / (fwd * 1e-3) / 1e9;
        printf("  %-10s k=%2d (%5.2f GiB): fwd=%6.2f ms inv=%6.2f ms | rate=%.3e e/s | dram=%6.1f GB/s | bfly=%5.1f G/s\n",
               Ops::NAME, k, (double)(N * 8ULL) / (1024.0 * 1024.0 * 1024.0), fwd, inv,
               (double)N / (fwd * 1e-3), bw, bfly);
        cudaEventDestroy(e2); cudaEventDestroy(e1); cudaEventDestroy(e0);
        cudaFree(d_a);
        for (size_t i = 0; i < axes.size(); ++i) { cudaFree(drf[i]); cudaFree(drsf[i]); cudaFree(dri[i]); cudaFree(drsi[i]); }
    }
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("64-bit NTT arithmetic showdown on %s (SM %d.%d, %.2f GiB):\n",
           prop.name, prop.major, prop.minor,
           static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    const std::vector<int> ks = {28, 30, 32};
    run_backend<Mont62Ops>(20, ks);
    run_backend<Shoup62Ops>(20, ks);
    run_backend<Solinas40Ops>(20, ks);
    run_backend<GoldilocksOps>(20, ks);
    return 0;
}
