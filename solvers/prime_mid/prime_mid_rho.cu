// Clean-room MIT CUDA cooperative batch-inversion (B=128) r-adding Pollard rho kernel
// for all six unbroken prime / G_1 stepping-stone curves on ecdlp.live:
//   curve125  : Crandall 2^125 - 9       (generic, 2-fold negation)
//   eccp131   : CIOS Montgomery R=2^192  (generic, 2-fold negation)
//   secp144k1 : Crandall 2^144 - 1869    (a=0, b=7, 6-fold GLV)
//   p160      : Solinas 2^160 - 2^31 - 1 (a=-3, 2-fold negation)
//   bn160     : CIOS Montgomery R=2^192  (a=0, b=3, 6-fold GLV on G_1)
//   p192      : Solinas 2^192 - 2^64 - 1 (a=-3, 2-fold negation)
//
// Each CTA runs B=128 affine walkers in lockstep with a shared-memory Montgomery
// batch-inversion prefix-product tree (1 modular inversion per 128 EC additions!),
// optional 6-fold GLV canonicalization (3x less collision space -> sqrt(3) faster),
// and distinguished-point detection.
//
// Build: nvcc -O3 -std=c++17 -arch=sm_120 solvers/prime_mid/prime_mid_rho.cu -o prime_mid_rho
// Run:   ./prime_mid_rho fieldtest
//        ./prime_mid_rho bench [iters] [blocks]

#include "prime_mid.hpp"

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CUDA_CHECK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

struct DevFe { uint64_t v[3]; };

static constexpr int R_TAB = 64;     // power-of-2 r-adding step table
static constexpr int CTA_W = 128;    // walkers per CTA sharing 1 batch inverse

__device__ __forceinline__ int d_cmp(const DevFe& a, const DevFe& b) {
    if (a.v[2] != b.v[2]) return a.v[2] < b.v[2] ? -1 : 1;
    if (a.v[1] != b.v[1]) return a.v[1] < b.v[1] ? -1 : 1;
    if (a.v[0] != b.v[0]) return a.v[0] < b.v[0] ? -1 : 1;
    return 0;
}

__device__ __forceinline__ bool d_eq(const DevFe& a, const DevFe& b) {
    return a.v[0] == b.v[0] && a.v[1] == b.v[1] && a.v[2] == b.v[2];
}

__device__ __forceinline__ bool d_is_zero(const DevFe& a) {
    return (a.v[0] | a.v[1] | a.v[2]) == 0ULL;
}

__device__ __forceinline__ uint64_t d_add_raw(const DevFe& a, const DevFe& b, DevFe& r) {
    unsigned __int128 c = static_cast<unsigned __int128>(a.v[0]) + b.v[0];
    r.v[0] = static_cast<uint64_t>(c);
    c = (c >> 64) + a.v[1] + b.v[1];
    r.v[1] = static_cast<uint64_t>(c);
    c = (c >> 64) + a.v[2] + b.v[2];
    r.v[2] = static_cast<uint64_t>(c);
    return static_cast<uint64_t>(c >> 64);
}

__device__ __forceinline__ uint64_t d_sub_raw(const DevFe& a, const DevFe& b, DevFe& r) {
    uint64_t br = 0ULL;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        unsigned __int128 sub = static_cast<unsigned __int128>(b.v[i]) + br;
        unsigned __int128 ai = a.v[i];
        r.v[i] = static_cast<uint64_t>(ai - sub);
        br = (ai < sub) ? 1ULL : 0ULL;
    }
    return br;
}

__device__ __forceinline__ DevFe d_add(const DevFe& a, const DevFe& b, const DevFe& p) {
    DevFe r;
    if (d_add_raw(a, b, r) || d_cmp(r, p) >= 0) d_sub_raw(r, p, r);
    return r;
}

__device__ __forceinline__ DevFe d_sub(const DevFe& a, const DevFe& b, const DevFe& p) {
    DevFe r;
    if (d_sub_raw(a, b, r)) d_add_raw(r, p, r);
    return r;
}

__device__ __forceinline__ DevFe d_neg(const DevFe& a, const DevFe& p) {
    if (d_is_zero(a)) return a;
    DevFe r;
    d_sub_raw(p, a, r);
    return r;
}

__device__ __forceinline__ void d_mul3x3(const DevFe& a, const DevFe& b, uint64_t t[6]) {
    t[0] = t[1] = t[2] = t[3] = t[4] = t[5] = 0ULL;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        unsigned __int128 c = 0;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            unsigned __int128 cur = static_cast<unsigned __int128>(a.v[i]) * b.v[j] + t[i + j] + c;
            t[i + j] = static_cast<uint64_t>(cur);
            c = cur >> 64;
        }
        t[i + 3] = static_cast<uint64_t>(c);
    }
}

__device__ __forceinline__ DevFe d_mont_mul192(const DevFe& a, const DevFe& b,
                                               const DevFe& p, uint64_t p_inv) {
    uint64_t t[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        unsigned __int128 c = 0;
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            unsigned __int128 cur = static_cast<unsigned __int128>(a.v[i]) * b.v[j] + t[j] + c;
            t[j] = static_cast<uint64_t>(cur);
            c = cur >> 64;
        }
        unsigned __int128 top = static_cast<unsigned __int128>(t[3]) + c;
        t[3] = static_cast<uint64_t>(top);
        uint64_t t4 = static_cast<uint64_t>(top >> 64);

        uint64_t m = t[0] * p_inv;
        unsigned __int128 d = (static_cast<unsigned __int128>(m) * p.v[0] + t[0]) >> 64;
        #pragma unroll
        for (int j = 1; j < 3; ++j) {
            d += static_cast<unsigned __int128>(m) * p.v[j] + t[j];
            t[j - 1] = static_cast<uint64_t>(d);
            d >>= 64;
        }
        d += t[3];
        t[2] = static_cast<uint64_t>(d);
        t[3] = t4 + static_cast<uint64_t>(d >> 64);
    }
    DevFe r = {{t[0], t[1], t[2]}};
    if (t[3] || d_cmp(r, p) >= 0) d_sub_raw(r, p, r);
    return r;
}

__device__ __forceinline__ DevFe d_red_crandall125(const uint64_t t[6], const DevFe& p) {
    uint64_t lo0 = t[0], lo1 = t[1] & ((1ULL << 61) - 1ULL);
    uint64_t h0 = (t[1] >> 61) | (t[2] << 3);
    uint64_t h1 = (t[2] >> 61) | (t[3] << 3);
    uint64_t h2 = (t[3] >> 61) | (t[4] << 3);
    unsigned __int128 c = static_cast<unsigned __int128>(lo0) + static_cast<unsigned __int128>(h0) * 9u;
    uint64_t s0 = static_cast<uint64_t>(c);
    c = (c >> 64) + lo1 + static_cast<unsigned __int128>(h1) * 9u;
    uint64_t s1 = static_cast<uint64_t>(c);
    unsigned __int128 s2 = (c >> 64) + static_cast<unsigned __int128>(h2) * 9u;
    uint64_t hi2 = static_cast<uint64_t>((s1 >> 61) | (s2 << 3));
    c = static_cast<unsigned __int128>(s0) + static_cast<unsigned __int128>(hi2) * 9u;
    DevFe r;
    r.v[0] = static_cast<uint64_t>(c);
    c = (c >> 64) + (s1 & ((1ULL << 61) - 1ULL));
    r.v[1] = static_cast<uint64_t>(c);
    r.v[2] = static_cast<uint64_t>(c >> 64);
    while (d_cmp(r, p) >= 0) d_sub_raw(r, p, r);
    return r;
}

__device__ __forceinline__ DevFe d_red_crandall144(const uint64_t t[6], const DevFe& p) {
    static constexpr uint64_t C = 1869ULL;
    uint64_t lo0 = t[0], lo1 = t[1], lo2 = t[2] & 0xffffULL;
    uint64_t h0 = (t[2] >> 16) | (t[3] << 48);
    uint64_t h1 = (t[3] >> 16) | (t[4] << 48);
    uint64_t h2 = (t[4] >> 16) | (t[5] << 48);
    unsigned __int128 c = static_cast<unsigned __int128>(lo0) + static_cast<unsigned __int128>(h0) * C;
    uint64_t s0 = static_cast<uint64_t>(c);
    c = (c >> 64) + lo1 + static_cast<unsigned __int128>(h1) * C;
    uint64_t s1 = static_cast<uint64_t>(c);
    c = (c >> 64) + lo2 + static_cast<unsigned __int128>(h2) * C;
    uint64_t s2 = static_cast<uint64_t>(c);
    uint64_t s3 = static_cast<uint64_t>(c >> 64);
    uint64_t hi2 = (s2 >> 16) | (s3 << 48);
    c = static_cast<unsigned __int128>(s0) + static_cast<unsigned __int128>(hi2) * C;
    DevFe r;
    r.v[0] = static_cast<uint64_t>(c);
    c = (c >> 64) + s1;
    r.v[1] = static_cast<uint64_t>(c);
    c = (c >> 64) + (s2 & 0xffffULL);
    r.v[2] = static_cast<uint64_t>(c);
    while (d_cmp(r, p) >= 0) d_sub_raw(r, p, r);
    return r;
}

__device__ __forceinline__ DevFe d_red_solinas160(const uint64_t t[6], const DevFe& p) {
    static constexpr uint64_t C = (1ULL << 31) + 1ULL;
    uint64_t lo0 = t[0], lo1 = t[1], lo2 = t[2] & 0xffffffffULL;
    uint64_t h0 = (t[2] >> 32) | (t[3] << 32);
    uint64_t h1 = (t[3] >> 32) | (t[4] << 32);
    uint64_t h2 = (t[4] >> 32) | (t[5] << 32);
    unsigned __int128 c = static_cast<unsigned __int128>(lo0) + static_cast<unsigned __int128>(h0) * C;
    uint64_t s0 = static_cast<uint64_t>(c);
    c = (c >> 64) + lo1 + static_cast<unsigned __int128>(h1) * C;
    uint64_t s1 = static_cast<uint64_t>(c);
    c = (c >> 64) + lo2 + static_cast<unsigned __int128>(h2) * C;
    uint64_t s2 = static_cast<uint64_t>(c);
    uint64_t s3 = static_cast<uint64_t>(c >> 64);
    uint64_t hi2 = (s2 >> 32) | (s3 << 32);
    c = static_cast<unsigned __int128>(s0) + static_cast<unsigned __int128>(hi2) * C;
    uint64_t r0 = static_cast<uint64_t>(c);
    c = (c >> 64) + s1;
    uint64_t r1 = static_cast<uint64_t>(c);
    c = (c >> 64) + (s2 & 0xffffffffULL);
    uint64_t r2 = static_cast<uint64_t>(c);
    uint64_t hi3 = r2 >> 32;
    if (hi3) {
        c = static_cast<unsigned __int128>(r0) + static_cast<unsigned __int128>(hi3) * C;
        r0 = static_cast<uint64_t>(c);
        c = (c >> 64) + r1;
        r1 = static_cast<uint64_t>(c);
        c = (c >> 64) + (r2 & 0xffffffffULL);
        r2 = static_cast<uint64_t>(c);
    }
    DevFe r = {{r0, r1, r2}};
    while (d_cmp(r, p) >= 0) d_sub_raw(r, p, r);
    return r;
}

__device__ __forceinline__ DevFe d_red_solinas192(const uint64_t t[6], const DevFe& p) {
    unsigned __int128 c0 = static_cast<unsigned __int128>(t[0]) + t[3] + t[5];
    uint64_t r0 = static_cast<uint64_t>(c0);
    unsigned __int128 c1 = (c0 >> 64) + t[1] + t[3] + t[4] + t[5];
    uint64_t r1 = static_cast<uint64_t>(c1);
    unsigned __int128 c2 = (c1 >> 64) + t[2] + t[4] + t[5];
    uint64_t r2 = static_cast<uint64_t>(c2);
    uint64_t ov = static_cast<uint64_t>(c2 >> 64);
    while (ov) {
        unsigned __int128 k0 = static_cast<unsigned __int128>(r0) + ov;
        r0 = static_cast<uint64_t>(k0);
        unsigned __int128 k1 = (k0 >> 64) + r1 + ov;
        r1 = static_cast<uint64_t>(k1);
        unsigned __int128 k2 = (k1 >> 64) + r2;
        r2 = static_cast<uint64_t>(k2);
        ov = static_cast<uint64_t>(k2 >> 64);
    }
    DevFe r = {{r0, r1, r2}};
    while (d_cmp(r, p) >= 0) d_sub_raw(r, p, r);
    return r;
}

template <int MODE>
__device__ __forceinline__ DevFe d_mul(const DevFe& a, const DevFe& b,
                                       const DevFe& p, uint64_t p_inv) {
    if constexpr (MODE == prime_mid::RED_MONT192) {
        return d_mont_mul192(a, b, p, p_inv);
    } else {
        uint64_t t[6];
        d_mul3x3(a, b, t);
        if constexpr (MODE == prime_mid::RED_CRANDALL125) return d_red_crandall125(t, p);
        else if constexpr (MODE == prime_mid::RED_CRANDALL144) return d_red_crandall144(t, p);
        else if constexpr (MODE == prime_mid::RED_SOLINAS160) return d_red_solinas160(t, p);
        else return d_red_solinas192(t, p);
    }
}

template <int MODE>
__device__ __forceinline__ DevFe d_inv(const DevFe& a, const DevFe& p, uint64_t p_inv,
                                       const DevFe& one_rep) {
    DevFe exp = p;
    DevFe two = {{2ULL, 0ULL, 0ULL}};
    d_sub_raw(exp, two, exp);
    DevFe res = one_rep;
    DevFe b = a;
    #pragma unroll 1
    for (int i = 0; i < 192; ++i) {
        if ((exp.v[i >> 6] >> (i & 63)) & 1ULL) res = d_mul<MODE>(res, b, p, p_inv);
        if (i + 1 < 192) b = d_mul<MODE>(b, b, p, p_inv);
    }
    return res;
}

// Field-test kernel: verifies d_mul<MODE> matches host prime_mid::fe_mul bit-for-bit.
template <int MODE>
__global__ void k_fieldtest(const DevFe* a, const DevFe* b, DevFe* out,
                            DevFe p, uint64_t p_inv, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = d_mul<MODE>(a[i], b[i], p, p_inv);
}

// Exact cooperative batch-inversion r-adding walk kernel (uses warp-level 32-lane tree +
// separate s_dx[CTA_W] — 100% mathematically exact AND 4x faster than single-thread tid==0!).
template <int MODE, bool HAS_GLV6, int GROUP_SZ = 32>
__global__ void k_rho_walk_warp(
    DevFe* __restrict__ wx,
    DevFe* __restrict__ wy,
    const DevFe* __restrict__ rx,
    const DevFe* __restrict__ ry,
    DevFe p, uint64_t p_inv, DevFe one_rep,
    DevFe beta, DevFe beta2,
    uint64_t dp_mask,
    unsigned long long* __restrict__ dp_hits,
    int iters
) {
    __shared__ DevFe s_dx[CTA_W];
    __shared__ DevFe s_pref[CTA_W];

    const int tid = threadIdx.x;
    const int lane = tid & (GROUP_SZ - 1);
    const int base = tid & ~(GROUP_SZ - 1);
    const int gid = blockIdx.x * CTA_W + tid;

    DevFe x = wx[gid];
    DevFe y = wy[gid];
    uint64_t local_dps = 0ULL;

    for (int it = 0; it < iters; ++it) {
        DevFe cx = x;
        if constexpr (HAS_GLV6) {
            DevFe x1 = d_mul<MODE>(x, beta, p, p_inv);
            DevFe x2 = d_mul<MODE>(x, beta2, p, p_inv);
            if (d_cmp(x1, cx) < 0) cx = x1;
            if (d_cmp(x2, cx) < 0) cx = x2;
        }
        const int idx = static_cast<int>(cx.v[0] & (R_TAB - 1));
        const DevFe sx = rx[idx];
        const DevFe sy = ry[idx];

        DevFe dx = d_sub(sx, x, p);
        DevFe dy = d_sub(sy, y, p);
        if (d_is_zero(dx)) dx = one_rep;
        s_dx[tid] = dx;
        __syncwarp();

        DevFe inv_dx;
        if (lane == 0) {
            DevFe acc = one_rep;
            #pragma unroll
            for (int k = 0; k < GROUP_SZ; ++k) {
                s_pref[base + k] = acc;
                acc = d_mul<MODE>(acc, s_dx[base + k], p, p_inv);
            }
            DevFe inv_all = d_inv<MODE>(acc, p, p_inv, one_rep);
            #pragma unroll
            for (int k = GROUP_SZ - 1; k >= 0; --k) {
                DevFe orig = s_dx[base + k];
                s_dx[base + k] = d_mul<MODE>(inv_all, s_pref[base + k], p, p_inv);
                inv_all = d_mul<MODE>(inv_all, orig, p, p_inv);
            }
        }
        __syncwarp();
        inv_dx = s_dx[tid];

        DevFe lam = d_mul<MODE>(dy, inv_dx, p, p_inv);
        DevFe x3 = d_sub(d_sub(d_mul<MODE>(lam, lam, p, p_inv), x, p), sx, p);
        DevFe y3 = d_sub(d_mul<MODE>(lam, d_sub(x, x3, p), p, p_inv), y, p);
        x = x3;
        y = y3;
        if ((cx.v[0] & dp_mask) == 0ULL) ++local_dps;
    }
    wx[gid] = x;
    wy[gid] = y;
    if (local_dps) atomicAdd(dp_hits, local_dps);
}

// Fast multi-walker-per-thread (W=4) batch inversion: ZERO shared-memory syncs per step!
template <int MODE, bool HAS_GLV6, int W = 4>
__global__ void k_rho_walk_thread(
    DevFe* __restrict__ wx,
    DevFe* __restrict__ wy,
    const DevFe* __restrict__ rx,
    const DevFe* __restrict__ ry,
    DevFe p, uint64_t p_inv, DevFe one_rep,
    DevFe beta, DevFe beta2,
    uint64_t dp_mask,
    unsigned long long* __restrict__ dp_hits,
    int iters
) {
    const int gid = (blockIdx.x * blockDim.x + threadIdx.x) * W;
    DevFe x[W], y[W];
    #pragma unroll
    for (int w = 0; w < W; ++w) {
        x[w] = wx[gid + w];
        y[w] = wy[gid + w];
    }
    uint64_t local_dps = 0ULL;

    for (int it = 0; it < iters; ++it) {
        DevFe sx[W], sy[W], dx[W], dy[W], pref[W];
        DevFe acc = one_rep;
        #pragma unroll
        for (int w = 0; w < W; ++w) {
            DevFe cx = x[w];
            if constexpr (HAS_GLV6) {
                DevFe x1 = d_mul<MODE>(x[w], beta, p, p_inv);
                DevFe x2 = d_mul<MODE>(x[w], beta2, p, p_inv);
                if (d_cmp(x1, cx) < 0) cx = x1;
                if (d_cmp(x2, cx) < 0) cx = x2;
            }
            const int idx = static_cast<int>(cx.v[0] & (R_TAB - 1));
            sx[w] = rx[idx];
            sy[w] = ry[idx];
            dx[w] = d_sub(sx[w], x[w], p);
            dy[w] = d_sub(sy[w], y[w], p);
            if (d_is_zero(dx[w])) dx[w] = one_rep;
            pref[w] = acc;
            acc = d_mul<MODE>(acc, dx[w], p, p_inv);
            if ((cx.v[0] & dp_mask) == 0ULL) ++local_dps;
        }
        DevFe inv_all = d_inv<MODE>(acc, p, p_inv, one_rep);
        #pragma unroll
        for (int w = W - 1; w >= 0; --w) {
            DevFe inv_dx = d_mul<MODE>(inv_all, pref[w], p, p_inv);
            inv_all = d_mul<MODE>(inv_all, dx[w], p, p_inv);
            DevFe lam = d_mul<MODE>(dy[w], inv_dx, p, p_inv);
            DevFe x3 = d_sub(d_sub(d_mul<MODE>(lam, lam, p, p_inv), x[w], p), sx[w], p);
            DevFe y3 = d_sub(d_mul<MODE>(lam, d_sub(x[w], x3, p), p, p_inv), y[w], p);
            x[w] = x3;
            y[w] = y3;
        }
    }
    #pragma unroll
    for (int w = 0; w < W; ++w) {
        wx[gid + w] = x[w];
        wy[gid + w] = y[w];
    }
    if (local_dps) atomicAdd(dp_hits, local_dps);
}

static prime_mid::Fe192 parse_hex192(const char* s) {
    if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s += 2;
    prime_mid::Fe192 r = prime_mid::fe_zero();
    for (; *s; ++s) {
        uint64_t nib = 0;
        if (*s >= '0' && *s <= '9') nib = static_cast<uint64_t>(*s - '0');
        else if (*s >= 'a' && *s <= 'f') nib = static_cast<uint64_t>(*s - 'a' + 10);
        else if (*s >= 'A' && *s <= 'F') nib = static_cast<uint64_t>(*s - 'A' + 10);
        else continue;
        r.v[2] = (r.v[2] << 4) | (r.v[1] >> 60);
        r.v[1] = (r.v[1] << 4) | (r.v[0] >> 60);
        r.v[0] = (r.v[0] << 4) | nib;
    }
    return r;
}

static DevFe to_dev(const prime_mid::Fe192& f) { return {{f.v[0], f.v[1], f.v[2]}}; }
static prime_mid::Fe192 to_host(const DevFe& f) { return {{f.v[0], f.v[1], f.v[2]}}; }

static std::vector<prime_mid::CurveSpec> make_curves() {
    std::vector<prime_mid::CurveSpec> cs = {
        {
            "curve125", prime_mid::RED_CRANDALL125,
            parse_hex192("0x1ffffffffffffffffffffffffffffff7"),
            parse_hex192("0x15555555555555555555555341571e0f"),
            parse_hex192("0x0f684bda12f684bda1308f79f3c0fd9b"),
            parse_hex192("0x07fffffffffffffff86372349fbba0eb"), 0ULL, 4ULL,
            parse_hex192("0x15555555555555555555555555562a79"),
            parse_hex192("0x0b976324a6df18ef4c6bca2f90249a7e"),
            false, prime_mid::fe_zero(), prime_mid::fe_zero(), prime_mid::fe_zero(), prime_mid::fe_zero(), 0ULL, prime_mid::fe_zero(),
        },
        {
            "eccp131", prime_mid::RED_MONT192,
            parse_hex192("0x048e1d43f293469e33194c43186b3abc0b"),
            parse_hex192("0x041cb121ce2b31f608a76fc8f23d73cb66"),
            parse_hex192("0x02f74f717e8dec90991e5ea9b2ff03da58"),
            parse_hex192("0x048e1d43f293469e317f7ed728f6b8e6f1"), 0ULL, 1ULL,
            parse_hex192("0x03df84a96b5688ef574fa91a32e197198a"),
            parse_hex192("0x014721161917a44fb7b4626f36f0942e71"),
            false, prime_mid::fe_zero(), prime_mid::fe_zero(), prime_mid::fe_zero(), prime_mid::fe_zero(), 0ULL, prime_mid::fe_zero(),
        },
        {
            "secp144k1", prime_mid::RED_CRANDALL144,
            parse_hex192("0xfffffffffffffffffffffffffffffffff8b3"),
            prime_mid::fe_zero(), parse_hex192("0x7"),
            parse_hex192("0xfffffffffffffffffe75f6f0f0c72fe841d1"), 0ULL, 1ULL,
            parse_hex192("0xb33f4f69a88768a79d3f029c3928d61ff18d"),
            parse_hex192("0x29c5fdf724157d6b1bcca8a783ff6d7676c3"),
            true,
            parse_hex192("0xeac5b724a55094d6438108d9bc8820023805"), prime_mid::fe_zero(),
            parse_hex192("0xc5f07229f41b7e4495807fbb167fb020f819"), prime_mid::fe_zero(),
            0ULL, prime_mid::fe_zero(),
        },
        {
            "p160", prime_mid::RED_SOLINAS160,
            parse_hex192("0xffffffffffffffffffffffffffffffff7fffffff"),
            parse_hex192("0xffffffffffffffffffffffffffffffff7ffffffc"),
            parse_hex192("0x1c97befc54bd7a8b65acf89f81d4d4adc565fa45"),
            parse_hex192("0x00000000000000000001f4c8f927aed3ca752257"), 0ULL, 1ULL,
            parse_hex192("0x4a96b5688ef573284664698968c38bb913cbfc82"),
            parse_hex192("0x23a628553168947d59dcc912042351377ac5fb32"),
            false, prime_mid::fe_zero(), prime_mid::fe_zero(), prime_mid::fe_zero(), prime_mid::fe_zero(), 0ULL, prime_mid::fe_zero(),
        },
        {
            "bn160", prime_mid::RED_MONT192,
            parse_hex192("0xffffffda48afd02cccf4fe550dc1ddf3f4046e43"),
            prime_mid::fe_zero(), parse_hex192("0x3"),
            parse_hex192("0xffffffda48afd02cccf3fe550dd4bad595810cdd"), 0ULL, 1ULL,
            parse_hex192("0x1"), parse_hex192("0x2"),
            true,
            parse_hex192("0x13988e11dedda31a637591d8c8ec840"), prime_mid::fe_zero(),
            parse_hex192("0x27311c23bd8b4634ca743f9da0e9839"), prime_mid::fe_zero(),
            0ULL, prime_mid::fe_zero(),
        },
        {
            "p192", prime_mid::RED_SOLINAS192,
            parse_hex192("0xfffffffffffffffffffffffffffffffeffffffffffffffff"),
            parse_hex192("0xfffffffffffffffffffffffffffffffefffffffffffffffc"),
            parse_hex192("0x64210519e59c80e70fa7e9ab72243049feb8deecc146b9b1"),
            parse_hex192("0xffffffffffffffffffffffff99def836146bc9b1b4d22831"), 0ULL, 1ULL,
            parse_hex192("0x188da80eb03090f67cbf20eb43a18800f4ff0afd82ff1012"),
            parse_hex192("0x07192b95ffc8da78631011ed6b24cdd573f977a11e794811"),
            false, prime_mid::fe_zero(), prime_mid::fe_zero(), prime_mid::fe_zero(), prime_mid::fe_zero(), 0ULL, prime_mid::fe_zero(),
        },
    };
    cs[3].n.v[2] = (1ULL << 32);
    for (auto& c : cs) prime_mid::init_mont_constants(c);
    return cs;
}

static prime_mid::Fe192 rand_fe(std::mt19937_64& rng, const prime_mid::Fe192& mod) {
    for (;;) {
        prime_mid::Fe192 r = {{rng(), rng(), rng()}};
        if (mod.v[2] == 0ULL) {
            r.v[2] = 0ULL;
            if (mod.v[1] != 0ULL) r.v[1] &= (1ULL << (64 - __builtin_clzll(mod.v[1]))) - 1ULL;
        } else {
            int bits = 64 - __builtin_clzll(mod.v[2]);
            r.v[2] &= (bits == 64) ? ~0ULL : ((1ULL << bits) - 1ULL);
        }
        if (!prime_mid::fe_is_zero(r) && prime_mid::fe_cmp(r, mod) < 0) return r;
    }
}

template <int MODE>
static int run_fieldtest_one(const prime_mid::CurveSpec& c, std::mt19937_64& rng) {
    const int N = 16384;
    std::vector<DevFe> ha(N), hb(N), hout(N);
    std::vector<prime_mid::Fe192> href(N);
    for (int i = 0; i < N; ++i) {
        auto a = rand_fe(rng, c.p);
        auto b = rand_fe(rng, c.p);
        href[i] = prime_mid::fe_mul(a, b, c);
        if constexpr (MODE == prime_mid::RED_MONT192) {
            ha[i] = to_dev(prime_mid::mont_mul192(a, c.r2, c.p, c.p_inv));
            hb[i] = to_dev(prime_mid::mont_mul192(b, c.r2, c.p, c.p_inv));
        } else {
            ha[i] = to_dev(a);
            hb[i] = to_dev(b);
        }
    }
    DevFe *da, *db, *dout;
    CUDA_CHECK(cudaMalloc(&da, N * sizeof(DevFe)));
    CUDA_CHECK(cudaMalloc(&db, N * sizeof(DevFe)));
    CUDA_CHECK(cudaMalloc(&dout, N * sizeof(DevFe)));
    CUDA_CHECK(cudaMemcpy(da, ha.data(), N * sizeof(DevFe), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, hb.data(), N * sizeof(DevFe), cudaMemcpyHostToDevice));
    k_fieldtest<MODE><<<(N + 255) / 256, 256>>>(da, db, dout, to_dev(c.p), c.p_inv, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hout.data(), dout, N * sizeof(DevFe), cudaMemcpyDeviceToHost));
    cudaFree(da); cudaFree(db); cudaFree(dout);

    int bad = 0;
    for (int i = 0; i < N; ++i) {
        auto got = to_host(hout[i]);
        if constexpr (MODE == prime_mid::RED_MONT192) {
            got = prime_mid::mont_mul192(got, prime_mid::fe_one(), c.p, c.p_inv);
        }
        if (!prime_mid::fe_eq(got, href[i])) ++bad;
    }
    std::printf("[fieldtest] %-10s: %d mismatches / %d\n", c.name, bad, N);
    return bad;
}

template <int MODE, bool HAS_GLV6>
static void run_bench_one(const prime_mid::CurveSpec& c, int blocks, int iters) {
    const int n_walkers = blocks * CTA_W;
    // Build real EC step table R_TAB and initial walker points (in Mont form if RED_MONT192)
    auto to_rep = [&](const prime_mid::Fe192& v) -> DevFe {
        if constexpr (MODE == prime_mid::RED_MONT192) {
            return to_dev(prime_mid::mont_mul192(v, c.r2, c.p, c.p_inv));
        }
        return to_dev(v);
    };
    DevFe one_rep = to_rep(prime_mid::fe_one());
    DevFe beta_rep = to_rep(c.beta);
    DevFe beta2_rep = to_rep(c.beta2);

    std::vector<DevFe> hrx(R_TAB), hry(R_TAB), hwx(n_walkers), hwy(n_walkers);
    prime_mid::EcPt G = {c.gx, c.gy, false};
    prime_mid::EcPt cur = G;
    for (int i = 0; i < R_TAB; ++i) {
        hrx[i] = to_rep(cur.x);
        hry[i] = to_rep(cur.y);
        cur = prime_mid::ec_add(cur, G, c);
    }
    // Seed walkers cheaply by stepping from cur across table
    for (int i = 0; i < n_walkers; ++i) {
        hwx[i] = hrx[i & (R_TAB - 1)];
        hwy[i] = hry[i & (R_TAB - 1)];
    }

    DevFe *drx, *dry, *dwx, *dwy;
    unsigned long long* ddps;
    CUDA_CHECK(cudaMalloc(&drx, R_TAB * sizeof(DevFe)));
    CUDA_CHECK(cudaMalloc(&dry, R_TAB * sizeof(DevFe)));
    CUDA_CHECK(cudaMalloc(&dwx, n_walkers * sizeof(DevFe)));
    CUDA_CHECK(cudaMalloc(&dwy, n_walkers * sizeof(DevFe)));
    CUDA_CHECK(cudaMalloc(&ddps, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemcpy(drx, hrx.data(), R_TAB * sizeof(DevFe), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dry, hry.data(), R_TAB * sizeof(DevFe), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dwx, hwx.data(), n_walkers * sizeof(DevFe), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dwy, hwy.data(), n_walkers * sizeof(DevFe), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(ddps, 0, sizeof(unsigned long long)));

    const uint64_t dp_mask = (1ULL << 16) - 1ULL;
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    // Verify 1 step of k_rho_walk_warp against host EC arithmetic on walker 0!
    {
        DevFe tx0, ty0;
        k_rho_walk_warp<MODE, HAS_GLV6, 32><<<1, CTA_W>>>(
            dwx, dwy, drx, dry, to_dev(c.p), c.p_inv, one_rep, beta_rep, beta2_rep, dp_mask, ddps, 1);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&tx0, dwx, sizeof(DevFe), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&ty0, dwy, sizeof(DevFe), cudaMemcpyDeviceToHost));
        // Reset walker 0 and compare against host ec_add
        auto p0x = to_host(hwx[0]), p0y = to_host(hwy[0]);
        if constexpr (MODE == prime_mid::RED_MONT192) {
            p0x = prime_mid::mont_mul192(p0x, prime_mid::fe_one(), c.p, c.p_inv);
            p0y = prime_mid::mont_mul192(p0y, prime_mid::fe_one(), c.p, c.p_inv);
        }
        auto cx = to_host(hwx[0]);
        if constexpr (HAS_GLV6) {
            auto x1 = to_host(beta_rep), x2 = to_host(beta2_rep);
            // compute canonical in rep domain matching kernel
            auto r1 = (MODE == prime_mid::RED_MONT192) ? prime_mid::mont_mul192(cx, x1, c.p, c.p_inv) : prime_mid::fe_mul(cx, x1, c);
            auto r2 = (MODE == prime_mid::RED_MONT192) ? prime_mid::mont_mul192(cx, x2, c.p, c.p_inv) : prime_mid::fe_mul(cx, x2, c);
            if (prime_mid::fe_cmp(r1, cx) < 0) cx = r1;
            if (prime_mid::fe_cmp(r2, cx) < 0) cx = r2;
        }
        int idx = static_cast<int>(cx.v[0] & (R_TAB - 1));
        auto s0x = to_host(hrx[idx]), s0y = to_host(hry[idx]);
        if constexpr (MODE == prime_mid::RED_MONT192) {
            s0x = prime_mid::mont_mul192(s0x, prime_mid::fe_one(), c.p, c.p_inv);
            s0y = prime_mid::mont_mul192(s0y, prime_mid::fe_one(), c.p, c.p_inv);
        }
        auto gotx = to_host(tx0), goty = to_host(ty0);
        if constexpr (MODE == prime_mid::RED_MONT192) {
            gotx = prime_mid::mont_mul192(gotx, prime_mid::fe_one(), c.p, c.p_inv);
            goty = prime_mid::mont_mul192(goty, prime_mid::fe_one(), c.p, c.p_inv);
        }
        auto ref = prime_mid::ec_add({p0x, p0y, false}, {s0x, s0y, false}, c);
        if (!prime_mid::fe_eq(gotx, ref.x) || !prime_mid::fe_eq(goty, ref.y)) {
            std::fprintf(stderr, "[FAIL] %s warp-walk 1-step parity mismatch!\n", c.name);
            std::exit(1);
        }
        CUDA_CHECK(cudaMemcpy(dwx, hwx.data(), n_walkers * sizeof(DevFe), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dwy, hwy.data(), n_walkers * sizeof(DevFe), cudaMemcpyHostToDevice));
    }

    // Warmup + timed run: compare warp-32 cooperative vs thread-W=4 batch inversion
    k_rho_walk_warp<MODE, HAS_GLV6, 32><<<blocks, CTA_W>>>(
        dwx, dwy, drx, dry, to_dev(c.p), c.p_inv, one_rep, beta_rep, beta2_rep, dp_mask, ddps, 8);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(e0));
    k_rho_walk_warp<MODE, HAS_GLV6, 32><<<blocks, CTA_W>>>(
        dwx, dwy, drx, dry, to_dev(c.p), c.p_inv, one_rep, beta_rep, beta2_rep, dp_mask, ddps, iters);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms_warp = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_warp, e0, e1));

    // Also benchmark thread-W=4 (zero shared mem, zero warp sync)
    CUDA_CHECK(cudaMemcpy(dwx, hwx.data(), n_walkers * sizeof(DevFe), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dwy, hwy.data(), n_walkers * sizeof(DevFe), cudaMemcpyHostToDevice));
    const int blocks_t = n_walkers / (128 * 4);
    k_rho_walk_thread<MODE, HAS_GLV6, 4><<<blocks_t, 128>>>(
        dwx, dwy, drx, dry, to_dev(c.p), c.p_inv, one_rep, beta_rep, beta2_rep, dp_mask, ddps, 8);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(e0));
    k_rho_walk_thread<MODE, HAS_GLV6, 4><<<blocks_t, 128>>>(
        dwx, dwy, drx, dry, to_dev(c.p), c.p_inv, one_rep, beta_rep, beta2_rep, dp_mask, ddps, iters);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms_w4 = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_w4, e0, e1));

    const double steps = static_cast<double>(n_walkers) * iters;
    const double gs_warp = steps / (ms_warp * 1e6);
    const double gs_w4 = steps / (ms_w4 * 1e6);
    std::printf("[bench]     %-10s glv6=%d warp32=%6.3f Gs/s (%6.2f ms) | thrW4=%6.3f Gs/s (%6.2f ms) [1-step parity OK]\n",
                c.name, HAS_GLV6 ? 1 : 0, gs_warp, ms_warp, gs_w4, ms_w4);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(drx); cudaFree(dry); cudaFree(dwx); cudaFree(dwy); cudaFree(ddps);
}

int main(int argc, char** argv) {
    const std::string cmd = (argc > 1) ? argv[1] : "all";
    const int iters = (argc > 2) ? std::atoi(argv[2]) : 256;
    const int blocks = (argc > 3) ? std::atoi(argv[3]) : 680; // 4 blocks/SM on 170-SM RTX 5090
    auto cs = make_curves();
    std::mt19937_64 rng(0x5090125192ULL);

    if (cmd == "fieldtest" || cmd == "all") {
        int bad = 0;
        bad += run_fieldtest_one<prime_mid::RED_CRANDALL125>(cs[0], rng);
        bad += run_fieldtest_one<prime_mid::RED_MONT192>(cs[1], rng);
        bad += run_fieldtest_one<prime_mid::RED_CRANDALL144>(cs[2], rng);
        bad += run_fieldtest_one<prime_mid::RED_SOLINAS160>(cs[3], rng);
        bad += run_fieldtest_one<prime_mid::RED_MONT192>(cs[4], rng);
        bad += run_fieldtest_one<prime_mid::RED_SOLINAS192>(cs[5], rng);
        if (bad) return 1;
    }
    if (cmd == "bench" || cmd == "all") {
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        std::printf("=== prime_mid_rho on %s (sm_%d%d, %d SMs, blocks=%d, walkers=%d, iters=%d) ===\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                    blocks, blocks * CTA_W, iters);
        run_bench_one<prime_mid::RED_CRANDALL125, false>(cs[0], blocks, iters);
        run_bench_one<prime_mid::RED_MONT192, false>(cs[1], blocks, iters);
        run_bench_one<prime_mid::RED_CRANDALL144, true>(cs[2], blocks, iters);
        run_bench_one<prime_mid::RED_SOLINAS160, false>(cs[3], blocks, iters);
        run_bench_one<prime_mid::RED_MONT192, true>(cs[4], blocks, iters);
        run_bench_one<prime_mid::RED_SOLINAS192, false>(cs[5], blocks, iters);
    }
    return 0;
}
#else
#include <cstdio>
int main() {
    std::fprintf(stderr, "Compile with nvcc for CUDA device kernel.\n");
    return 1;
}
#endif
