// Clean-room MIT tuned CUDA Pollard-rho kernel for all six unbroken prime / G_1 curves
// on ecdlp.live:
//   curve125  : Crandall 2^125 - 9       (native 2x64b mul, generic 2-fold negation)
//   eccp131   : CIOS Montgomery R=2^192  (generic 2-fold negation)
//   secp144k1 : Crandall 2^144 - 1869    (a=0, b=7, 6-fold GLV)
//   p160      : Solinas 2^160 - 2^31 - 1 (a=-3, 2-fold negation)
//   bn160     : CIOS Montgomery R=2^192  (a=0, b=3, 6-fold GLV on G_1)
//   p192      : Solinas 2^192 - 2^64 - 1 (a=-3, 2-fold negation)
//
// SOTA optimizations:
//   1. Exact 192-bit Binary Extended Euclidean Algorithm (d_beea_inv) — zero Fermat muls!
//   2. Parallel warp-32 Hillis-Steele prefix product (__shfl_up_sync: 5 muls vs 32 serial!)
//   3. Multi-walker-per-lane cooperative batch inversion (coop32_W1 / W2 / W4 -> 1 inv / 128 adds!)
//   4. Native 2x64-bit fast Crandall multiply for curve125 (4 muls instead of 9).
//
// Build: nvcc -O3 -std=c++17 -arch=sm_120 solvers/prime_mid/prime_mid_rho.cu -o prime_mid_rho
// Run:   ./prime_mid_rho all [iters] [blocks]

#include "prime_mid.hpp"

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

struct DevFe { uint64_t v[3]; };

static constexpr int R_TAB = 64;
static constexpr int CTA_T = 128;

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

__device__ __forceinline__ void d_rshift1(DevFe& a) {
    a.v[0] = (a.v[0] >> 1) | (a.v[1] << 63);
    a.v[1] = (a.v[1] >> 1) | (a.v[2] << 63);
    a.v[2] >>= 1;
}

__device__ __forceinline__ void d_rshift1_c(DevFe& a, uint64_t carry) {
    a.v[0] = (a.v[0] >> 1) | (a.v[1] << 63);
    a.v[1] = (a.v[1] >> 1) | (a.v[2] << 63);
    a.v[2] = (a.v[2] >> 1) | (carry << 63);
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

__device__ __forceinline__ DevFe d_shfl_fe(unsigned mask, const DevFe& x, int src) {
    DevFe r;
    r.v[0] = __shfl_sync(mask, x.v[0], src);
    r.v[1] = __shfl_sync(mask, x.v[1], src);
    r.v[2] = __shfl_sync(mask, x.v[2], src);
    return r;
}

__device__ __forceinline__ DevFe d_shfl_up_fe(unsigned mask, const DevFe& x, unsigned delta) {
    DevFe r;
    r.v[0] = __shfl_up_sync(mask, x.v[0], delta);
    r.v[1] = __shfl_up_sync(mask, x.v[1], delta);
    r.v[2] = __shfl_up_sync(mask, x.v[2], delta);
    return r;
}

// Native 2x64b Crandall 2^125 - 9 multiply (4 limb muls instead of 9!).
__device__ __forceinline__ DevFe d_mul_crandall125(const DevFe& a, const DevFe& b, const DevFe& p) {
    unsigned __int128 c = static_cast<unsigned __int128>(a.v[0]) * b.v[0];
    uint64_t t0 = static_cast<uint64_t>(c);
    c = (c >> 64) + static_cast<unsigned __int128>(a.v[0]) * b.v[1];
    uint64_t t1 = static_cast<uint64_t>(c);
    uint64_t t2 = static_cast<uint64_t>(c >> 64);
    c = static_cast<unsigned __int128>(a.v[1]) * b.v[0] + t1;
    t1 = static_cast<uint64_t>(c);
    c = (c >> 64) + static_cast<unsigned __int128>(a.v[1]) * b.v[1] + t2;
    t2 = static_cast<uint64_t>(c);
    uint64_t t3 = static_cast<uint64_t>(c >> 64);

    // Split at bit 125
    uint64_t lo0 = t0, lo1 = t1 & ((1ULL << 61) - 1ULL);
    uint64_t h0 = (t1 >> 61) | (t2 << 3);
    uint64_t h1 = (t2 >> 61) | (t3 << 3);
    // lo + 9 * hi (9*h = (h<<3) + h)
    c = static_cast<unsigned __int128>(lo0) + static_cast<unsigned __int128>(h0) * 9u;
    uint64_t s0 = static_cast<uint64_t>(c);
    c = (c >> 64) + lo1 + static_cast<unsigned __int128>(h1) * 9u;
    uint64_t s1 = static_cast<uint64_t>(c);
    uint64_t s2 = static_cast<uint64_t>(c >> 64);
    uint64_t hi2 = (s1 >> 61) | (s2 << 3);
    c = static_cast<unsigned __int128>(s0) + static_cast<unsigned __int128>(hi2) * 9u;
    DevFe r;
    r.v[0] = static_cast<uint64_t>(c);
    c = (c >> 64) + (s1 & ((1ULL << 61) - 1ULL));
    r.v[1] = static_cast<uint64_t>(c);
    r.v[2] = static_cast<uint64_t>(c >> 64);
    if (d_cmp(r, p) >= 0) d_sub_raw(r, p, r);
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
    if (d_cmp(r, p) >= 0) d_sub_raw(r, p, r);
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
    if (d_cmp(r, p) >= 0) d_sub_raw(r, p, r);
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
    if (d_cmp(r, p) >= 0) d_sub_raw(r, p, r);
    return r;
}

template <int MODE>
__device__ __forceinline__ DevFe d_mul(const DevFe& a, const DevFe& b,
                                       const DevFe& p, uint64_t p_inv) {
    if constexpr (MODE == prime_mid::RED_CRANDALL125) {
        return d_mul_crandall125(a, b, p);
    } else if constexpr (MODE == prime_mid::RED_MONT192) {
        return d_mont_mul192(a, b, p, p_inv);
    } else {
        uint64_t t[6];
        d_mul3x3(a, b, t);
        if constexpr (MODE == prime_mid::RED_CRANDALL144) return d_red_crandall144(t, p);
        else if constexpr (MODE == prime_mid::RED_SOLINAS160) return d_red_solinas160(t, p);
        else return d_red_solinas192(t, p);
    }
}

// Exact Binary Extended Euclidean Algorithm inverse mod odd p < 2^192 (pure shifts/adds/subs!).
// Returns a^{-1} mod p (canonical). For RED_MONT192, multiply result by R^3 mod p via mont_mul.
__device__ __forceinline__ DevFe d_beea_inv_canon(const DevFe& a, const DevFe& p) {
    if (d_is_zero(a)) return {{0ULL, 0ULL, 0ULL}};
    DevFe u = a, v = p;
    DevFe x1 = {{1ULL, 0ULL, 0ULL}};
    DevFe x2 = {{0ULL, 0ULL, 0ULL}};
    const DevFe one = {{1ULL, 0ULL, 0ULL}};
    while (!d_eq(u, one) && !d_eq(v, one)) {
        while ((u.v[0] & 1ULL) == 0ULL) {
            d_rshift1(u);
            if ((x1.v[0] & 1ULL) == 0ULL) {
                d_rshift1(x1);
            } else {
                uint64_t c = d_add_raw(x1, p, x1);
                d_rshift1_c(x1, c);
            }
        }
        while ((v.v[0] & 1ULL) == 0ULL) {
            d_rshift1(v);
            if ((x2.v[0] & 1ULL) == 0ULL) {
                d_rshift1(x2);
            } else {
                uint64_t c = d_add_raw(x2, p, x2);
                d_rshift1_c(x2, c);
            }
        }
        if (d_cmp(u, v) >= 0) {
            d_sub_raw(u, v, u);
            x1 = d_sub(x1, x2, p);
        } else {
            d_sub_raw(v, u, v);
            x2 = d_sub(x2, x1, p);
        }
    }
    return d_eq(u, one) ? x1 : x2;
}

template <int MODE>
__device__ __forceinline__ DevFe d_inv(const DevFe& a, const DevFe& p, uint64_t p_inv,
                                       const DevFe& r3_mod_p) {
    DevFe r = d_beea_inv_canon(a, p);
    if constexpr (MODE == prime_mid::RED_MONT192) {
        return d_mont_mul192(r, r3_mod_p, p, p_inv);
    }
    return r;
}

template <int MODE>
__global__ void k_fieldtest(const DevFe* a, const DevFe* b, DevFe* out,
                            DevFe p, uint64_t p_inv, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = d_mul<MODE>(a[i], b[i], p, p_inv);
}

// Register-slim parallel warp-32 Hillis-Steele cooperative batch inversion:
// saves idx[W] (1 reg) instead of sx[W],sy[W] (48 regs) and parks pref_l[W] in SMEM (24 regs),
// cutting W=4 register footprint from 202-226 -> ~100-128 regs for 2x occupancy!
// Throughput-only microbenchmark kernel (NO orbit canonicalization/merging, NO a/b scalar tracking,
// NO DP export, and NO cycle escape — use curve125_ws.cu for curve125 production walks).
template <int MODE, bool HAS_GLV6, int W = 4>
__global__ __launch_bounds__(CTA_T) void k_rho_coop32(
    DevFe* __restrict__ wx,
    DevFe* __restrict__ wy,
    const DevFe* __restrict__ rx,
    const DevFe* __restrict__ ry,
    DevFe p, uint64_t p_inv, DevFe one_rep, DevFe r3_mod_p,
    DevFe beta, DevFe beta2,
    uint64_t dp_mask,
    unsigned long long* __restrict__ dp_hits,
    int iters
) {
    __shared__ DevFe s_pref[W][CTA_T];
    __shared__ DevFe s_dx[W][CTA_T];
    const unsigned FULL = 0xffffffffu;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int base = (blockIdx.x * blockDim.x + tid) * W;

    DevFe x[W], y[W];
    #pragma unroll
    for (int w = 0; w < W; ++w) {
        x[w] = wx[base + w];
        y[w] = wy[base + w];
    }
    uint64_t local_dps = 0ULL;

    for (int it = 0; it < iters; ++it) {
        uint8_t idx_w[W];
        DevFe prod_l = one_rep;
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
            idx_w[w] = static_cast<uint8_t>(idx);
            DevFe dx = d_sub(rx[idx], x[w], p);
            if (d_is_zero(dx)) dx = one_rep;
            s_pref[w][tid] = prod_l;
            s_dx[w][tid] = dx;
            prod_l = d_mul<MODE>(prod_l, dx, p, p_inv);
            if ((cx.v[0] & dp_mask) == 0ULL) ++local_dps;
        }

        // Warp-32 inclusive Hillis-Steele prefix product (5 shfl + 5 muls across ALL 32 lanes!).
        DevFe inc = prod_l;
        #pragma unroll
        for (unsigned off = 1u; off < 32u; off <<= 1) {
            DevFe left = d_shfl_up_fe(FULL, inc, off);
            if (lane >= static_cast<int>(off)) inc = d_mul<MODE>(inc, left, p, p_inv);
        }
        DevFe total = d_shfl_fe(FULL, inc, 31);
        DevFe excl = d_shfl_up_fe(FULL, inc, 1);
        if (lane == 0) excl = one_rep;

        // Only lane 31 runs the single BEEA inverse for all 32*W walkers!
        DevFe inv_tot = total;
        if (lane == 31) inv_tot = d_inv<MODE>(total, p, p_inv, r3_mod_p);
        inv_tot = d_shfl_fe(FULL, inv_tot, 31);

        // Exclusive suffix product via shuffle-down in 5 muls:
        DevFe suf = prod_l;
        #pragma unroll
        for (unsigned off = 1u; off < 32u; off <<= 1) {
            DevFe right = {{ __shfl_down_sync(FULL, suf.v[0], off),
                             __shfl_down_sync(FULL, suf.v[1], off),
                             __shfl_down_sync(FULL, suf.v[2], off) }};
            if (lane + static_cast<int>(off) < 32) suf = d_mul<MODE>(suf, right, p, p_inv);
        }
        DevFe excl_suf = {{ __shfl_down_sync(FULL, suf.v[0], 1),
                            __shfl_down_sync(FULL, suf.v[1], 1),
                            __shfl_down_sync(FULL, suf.v[2], 1) }};
        if (lane == 31) excl_suf = one_rep;

        DevFe inv_lane = d_mul<MODE>(d_mul<MODE>(inv_tot, excl, p, p_inv), excl_suf, p, p_inv);

        #pragma unroll
        for (int w = W - 1; w >= 0; --w) {
            const int idx = idx_w[w];
            const DevFe sx = rx[idx];
            const DevFe sy = ry[idx];
            DevFe inv_dx = d_mul<MODE>(inv_lane, s_pref[w][tid], p, p_inv);
            inv_lane = d_mul<MODE>(inv_lane, s_dx[w][tid], p, p_inv);
            DevFe dy = d_sub(sy, y[w], p);
            DevFe lam = d_mul<MODE>(dy, inv_dx, p, p_inv);
            DevFe x3 = d_sub(d_sub(d_mul<MODE>(lam, lam, p, p_inv), x[w], p), sx, p);
            DevFe y3 = d_sub(d_mul<MODE>(lam, d_sub(x[w], x3, p), p, p_inv), y[w], p);
            x[w] = x3;
            y[w] = y3;
        }
    }
    #pragma unroll
    for (int w = 0; w < W; ++w) {
        wx[base + w] = x[w];
        wy[base + w] = y[w];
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

static prime_mid::Fe192 compute_r3(const prime_mid::CurveSpec& c) {
    // R^3 mod p = 2^576 mod p
    prime_mid::Fe192 r = prime_mid::fe_one();
    for (int i = 0; i < 576; ++i) r = prime_mid::fe_add(r, r, c.p);
    return r;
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

template <int MODE, bool HAS_GLV6, int W>
static float time_coop(DevFe* dwx, DevFe* dwy, const std::vector<DevFe>& hwx, const std::vector<DevFe>& hwy,
                       const DevFe* drx, const DevFe* dry, const prime_mid::CurveSpec& c,
                       DevFe one_rep, DevFe r3_rep, DevFe beta_rep, DevFe beta2_rep,
                       uint64_t dp_mask, unsigned long long* ddps, int blocks, int iters,
                       bool verify_first, const std::vector<DevFe>& hrx, const std::vector<DevFe>& hry) {
    const int n_walkers = blocks * CTA_T * W;
    CUDA_CHECK(cudaMemcpy(dwx, hwx.data(), n_walkers * sizeof(DevFe), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dwy, hwy.data(), n_walkers * sizeof(DevFe), cudaMemcpyHostToDevice));
    if (verify_first) {
        k_rho_coop32<MODE, HAS_GLV6, W><<<1, CTA_T>>>(
            dwx, dwy, drx, dry, to_dev(c.p), c.p_inv, one_rep, r3_rep, beta_rep, beta2_rep, dp_mask, ddps, 1);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        DevFe tx0, ty0;
        // Verify walker 0 AND walker 31*W (lane 31!) against host EC ref
        for (int wi : {0, 31 * W, 31 * W + W - 1}) {
            CUDA_CHECK(cudaMemcpy(&tx0, dwx + wi, sizeof(DevFe), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&ty0, dwy + wi, sizeof(DevFe), cudaMemcpyDeviceToHost));
            auto p0x = to_host(hwx[wi]), p0y = to_host(hwy[wi]);
            auto cx = p0x;
            if constexpr (HAS_GLV6) {
                auto b1 = to_host(beta_rep), b2 = to_host(beta2_rep);
                auto r1 = (MODE == prime_mid::RED_MONT192) ? prime_mid::mont_mul192(cx, b1, c.p, c.p_inv) : prime_mid::fe_mul(cx, b1, c);
                auto r2 = (MODE == prime_mid::RED_MONT192) ? prime_mid::mont_mul192(cx, b2, c.p, c.p_inv) : prime_mid::fe_mul(cx, b2, c);
                if (prime_mid::fe_cmp(r1, cx) < 0) cx = r1;
                if (prime_mid::fe_cmp(r2, cx) < 0) cx = r2;
            }
            int idx = static_cast<int>(cx.v[0] & (R_TAB - 1));
            auto s0x = to_host(hrx[idx]), s0y = to_host(hry[idx]);
            auto gotx = to_host(tx0), goty = to_host(ty0);
            if constexpr (MODE == prime_mid::RED_MONT192) {
                p0x = prime_mid::mont_mul192(p0x, prime_mid::fe_one(), c.p, c.p_inv);
                p0y = prime_mid::mont_mul192(p0y, prime_mid::fe_one(), c.p, c.p_inv);
                s0x = prime_mid::mont_mul192(s0x, prime_mid::fe_one(), c.p, c.p_inv);
                s0y = prime_mid::mont_mul192(s0y, prime_mid::fe_one(), c.p, c.p_inv);
                gotx = prime_mid::mont_mul192(gotx, prime_mid::fe_one(), c.p, c.p_inv);
                goty = prime_mid::mont_mul192(goty, prime_mid::fe_one(), c.p, c.p_inv);
            }
            auto ref = prime_mid::ec_add({p0x, p0y, false}, {s0x, s0y, false}, c);
            if (!prime_mid::fe_eq(gotx, ref.x) || !prime_mid::fe_eq(goty, ref.y)) {
                std::fprintf(stderr, "[FAIL] %s coop32 W=%d wi=%d 1-step parity mismatch!\n", c.name, W, wi);
                std::exit(1);
            }
        }
        CUDA_CHECK(cudaMemcpy(dwx, hwx.data(), n_walkers * sizeof(DevFe), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dwy, hwy.data(), n_walkers * sizeof(DevFe), cudaMemcpyHostToDevice));
    }
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    k_rho_coop32<MODE, HAS_GLV6, W><<<blocks, CTA_T>>>(
        dwx, dwy, drx, dry, to_dev(c.p), c.p_inv, one_rep, r3_rep, beta_rep, beta2_rep, dp_mask, ddps, 8);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(e0));
    k_rho_coop32<MODE, HAS_GLV6, W><<<blocks, CTA_T>>>(
        dwx, dwy, drx, dry, to_dev(c.p), c.p_inv, one_rep, r3_rep, beta_rep, beta2_rep, dp_mask, ddps, iters);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms;
}

template <int MODE, bool HAS_GLV6>
static void run_bench_one(const prime_mid::CurveSpec& c, int blocks, int iters) {
    constexpr int MAX_W = 4;
    const int max_walkers = blocks * CTA_T * MAX_W;
    auto to_rep = [&](const prime_mid::Fe192& v) -> DevFe {
        if constexpr (MODE == prime_mid::RED_MONT192) {
            return to_dev(prime_mid::mont_mul192(v, c.r2, c.p, c.p_inv));
        }
        return to_dev(v);
    };
    DevFe one_rep = to_rep(prime_mid::fe_one());
    DevFe r3_rep = to_dev(compute_r3(c));
    DevFe beta_rep = to_rep(c.beta);
    DevFe beta2_rep = to_rep(c.beta2);

    std::vector<DevFe> hrx(R_TAB), hry(R_TAB), hwx(max_walkers), hwy(max_walkers);
    prime_mid::EcPt G = {c.gx, c.gy, false}, cur = G;
    for (int i = 0; i < R_TAB; ++i) {
        hrx[i] = to_rep(cur.x);
        hry[i] = to_rep(cur.y);
        cur = prime_mid::ec_add(cur, G, c);
    }
    for (int i = 0; i < max_walkers; ++i) {
        hwx[i] = hrx[(i * 7 + 3) & (R_TAB - 1)];
        hwy[i] = hry[(i * 7 + 3) & (R_TAB - 1)];
    }

    DevFe *drx, *dry, *dwx, *dwy;
    unsigned long long* ddps;
    CUDA_CHECK(cudaMalloc(&drx, R_TAB * sizeof(DevFe)));
    CUDA_CHECK(cudaMalloc(&dry, R_TAB * sizeof(DevFe)));
    CUDA_CHECK(cudaMalloc(&dwx, max_walkers * sizeof(DevFe)));
    CUDA_CHECK(cudaMalloc(&dwy, max_walkers * sizeof(DevFe)));
    CUDA_CHECK(cudaMalloc(&ddps, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemcpy(drx, hrx.data(), R_TAB * sizeof(DevFe), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dry, hry.data(), R_TAB * sizeof(DevFe), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(ddps, 0, sizeof(unsigned long long)));

    const uint64_t dp_mask = (1ULL << 16) - 1ULL;
    float ms1 = time_coop<MODE, HAS_GLV6, 1>(dwx, dwy, hwx, hwy, drx, dry, c, one_rep, r3_rep, beta_rep, beta2_rep, dp_mask, ddps, blocks, iters, true, hrx, hry);
    float ms2 = time_coop<MODE, HAS_GLV6, 2>(dwx, dwy, hwx, hwy, drx, dry, c, one_rep, r3_rep, beta_rep, beta2_rep, dp_mask, ddps, blocks, iters, true, hrx, hry);
    float ms4 = time_coop<MODE, HAS_GLV6, 4>(dwx, dwy, hwx, hwy, drx, dry, c, one_rep, r3_rep, beta_rep, beta2_rep, dp_mask, ddps, blocks, iters, true, hrx, hry);

    double gs1 = (double(blocks) * CTA_T * 1 * iters) / (ms1 * 1e6);
    double gs2 = (double(blocks) * CTA_T * 2 * iters) / (ms2 * 1e6);
    double gs4 = (double(blocks) * CTA_T * 4 * iters) / (ms4 * 1e6);
    std::printf("[bench]     %-10s glv6=%d coop32: W1=%6.3f Gs/s | W2=%6.3f Gs/s | W4=%6.3f Gs/s [parity 3/3 OK]\n",
                c.name, HAS_GLV6 ? 1 : 0, gs1, gs2, gs4);

    cudaFree(drx); cudaFree(dry); cudaFree(dwx); cudaFree(dwy); cudaFree(ddps);
}

int main(int argc, char** argv) {
    const std::string cmd = (argc > 1) ? argv[1] : "all";
    auto parse_pos_int = [](const char* s) -> int {
        if (!s || !*s) return -1;
        for (const char* p = s; *p; ++p) if (*p < '0' || *p > '9') return -1;
        char* end = nullptr;
        unsigned long v = std::strtoul(s, &end, 10);
        if (!end || *end != '\0' || v == 0ul || v > 0x7fffffffUL) return -1;
        return static_cast<int>(v);
    };
    const int iters = (argc > 2) ? parse_pos_int(argv[2]) : 512;
    const int blocks = (argc > 3) ? parse_pos_int(argv[3]) : 680;
    if (iters <= 0 || blocks <= 0) {
        std::fprintf(stderr, "Usage: %s [all|fieldtest|bench] [iters>0] [blocks>0]\n", argv[0]);
        return 2;
    }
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
        std::printf("=== prime_mid_rho (BEEA + Hillis-Steele warp32) on %s (sm_%d%d, %d SMs, blocks=%d, iters=%d) ===\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount, blocks, iters);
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
