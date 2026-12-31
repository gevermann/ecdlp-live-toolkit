// Clean-room MIT H=32 3-tier 6D special-Q sieve pipeline for MNT6-159 SexTNFS.
// Supports both Mp2d14 (default: K_D14 = (M+2)/14, 76b) and BASE (Phi_8: M = 2|x|, 80b).
//
// Pipeline stages per special-Q lattice V (6x6, |det(V)| = q):
//   1. k_proj               : projective ideal descriptors under V
//   2. k_lll_smem + retry   : FP32 6x6 LLL in SMEM (TPB=64, 24 KB) with exact FP64 k_lll_b32 fallback
//   3. k_small_plane_smem   : [11..4096] 8 KB u16 SMEM cooperative plane sieve (hardware atomicAdd, zero wrap)
//   4. k_small_gauss_l2     : [4097..65536] 2D Gauss-Lagrange lattice enumeration in L2 (hardware atomicAdd;
//                             requires a fresh zeroed [4k..65k] buffer, P(byte sum >= 256) < 1e-21)
//   5. v7 3-tier scatter    : (65536..Bg] bucket-scatter:
//        - k_big_cta  (lo_p..big_hi]   : 1 CTA/ideal flattening (u5, u4)
//        - k_med_flat (big_hi..med_hi] : 1 warp/ideal flattening (u5, u4)
//        - k_lg       (med_hi..Bg]     : 1 thread/ideal
//   6. k_apply_u16_64k_smem : 64 KB dynamic SMEM bucket-apply + threshold scan (0 DRAM d_arr)
//
// Also provides host helper build_sq_V_minkowski() for K_{3,7} Minkowski-embedding 6x6 LLL
// special-Q lattice reduction (1.10x Dickman at q~2^29, 1.19x at q~2^24 vs Euclidean LLL).
//
// Build (sm_89 / sm_120):
//   nvcc -O3 -std=c++17 -arch=sm_120 -Xcompiler "-Wall -Wextra" solvers/mnt6_159/sieve6d_h32_159.cu -lgmp -o sieve6d_h32_159
//
//   Per-kernel __launch_bounds__ replaces global -maxrregcount=72 so k_lg gets 128 regs (2 blk/SM),
//   k_med_flat/k_big_cta get 80 regs (3 blk/SM), and k_lll_smem runs spill-free at 124 regs.
//   Verified RTX 5090 (sm_120, Mp2d14, H=32, (65k..2^28], hits=19.22B, ov=0, bh=524k, mh=1.5M, bt=64):
//     - FULL (slices=1, U32_32768)    : 1,349.40 -> 1,233.03 ms (25.46 -> 27.87 Bp/s, +9.4%)
//     - HALF (slices=2, U32_HALF_16K) : 2,406.11 -> 1,824.16 ms (14.28 -> 18.84 Bp/s, +31.9%)
//     - --dump-cands (16384x64KB 1-pass MODE=3 + bitset sieve_primes): 13.03s -> 9.92s wall
//       (raw_hits=110,017,993 exact parity)
//   Prior isolated-kernel RTX 5090 timings (Mp2d14, H=32, ov=0):
//     - [LLL]      k_lll_smem (f32+d64)     : 1,188.6 -> 231.0 ms/SQ (5.15x vs d64; retried=172, fail=172)
//     - [11..4k]   k_small_plane_smem (u16) : 2,504.3 -> 278.4 ms/SQ (8.99x vs CAS)
//     - [4k..16k]  k_small_gauss_l2 (red)   :   715.0 -> 300.4 ms/SQ (2.38x vs CAS)
//     - [16k..65k] k_big_cta / gauss_l2     :   609.3 -> 482.6 ms/SQ (1.26x vs CAS)
//     - [apply64k] k_apply_u16_64k_smem     :   261.3 ms/SQ (73.83 Bh/s)
//     - Combined [11..2^28] sum             : 2,897.4 ms/SQ (11.86 Bpts/s, 1.98x vs CAS 5,733.8 ms/SQ)

#include "mnt6_159_cand_ipc.hpp"
#include <cuda_runtime.h>
#include <gmp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#define CUDA_CHECK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

using u8   = uint8_t;
using i8   = int8_t;
using u16  = uint16_t;
using u32  = uint32_t;
using u64  = uint64_t;
using i32  = int32_t;
using i64  = int64_t;
using u128 = __uint128_t;

static constexpr u64 TOT_H32 = 34359738368ULL; // 64^5 * 32 = 2^35
static constexpr const char* K_D14_STR = "56507756523875473199382";
static constexpr const char* K_BASE_STR = "791108591334256624791346";
__constant__ i64 c_V[36];

struct alignas(16) RawIdeal { u32 ell, w, r, lg; };
struct alignas(16) ProjIdeal { u32 ell, s[5], lg, pad; };
struct alignas(16) SmallIdeal { u32 ell, s[5], lg, recip; };
struct alignas(16) GaussIdeal {
    i32 ell, s0, s1, s2;
    i32 s3, s4, lg, recip;
    // 2D Gauss-reduced basis of x0 + s0*x1 == 0 (mod ell): u=(u0,u1), v=(v0,v1), |det|=ell
    i32 u0, u1, v0, v1;
    float inv_det, ra_f, rb_f, pad2;
};
struct alignas(16) BasisH {
    float lf5, hf5, lf4, hf4, lf3, hf3, lf2, hf2, lf1, hf1;
    float w5[5];
    float m54, m53, m52, m51, m43, m42, m41, m32, m31, m21;
    i8 B[6][6];
    u8 lg, ok, pad[2];
};

__device__ __forceinline__ void adj_x5(
    float lf0, float hf0, float w5, float x5_lf, float x5_hf, float& lf, float& hf
) {
    const float a = w5 * x5_lf;
    const float b = w5 * x5_hf;
    lf = lf0 + fminf(a, b);
    hf = hf0 + fmaxf(a, b);
}

__device__ __host__ __forceinline__ u32 add_mod(u32 a, u32 b, u32 m) {
    u32 s = a + b;
    return s >= m ? s - m : s;
}
__device__ __host__ __forceinline__ u32 mul_mod(u32 a, u32 b, u32 m) {
    return static_cast<u32>((static_cast<u64>(a) * b) % m);
}
__device__ __host__ __forceinline__ u32 inv_mod(u32 a, u32 m) {
    i64 t = 0, nt = 1, r = m, nr = a;
    while (nr) {
        i64 q = r / nr;
        i64 tt = t - q * nt;
        t = nt;
        nt = tt;
        i64 tr = r - q * nr;
        r = nr;
        nr = tr;
    }
    return r != 1 ? 0u : static_cast<u32>(t < 0 ? t + m : t);
}

__device__ __forceinline__ void atomic_add_u8_sat(u32* addr, u32 shift, u32 val) {
    u32 old = *addr;
    for (;;) {
        const u32 cur = (old >> shift) & 0xffu;
        const u32 nxt = (cur + val > 255u) ? 255u : (cur + val);
        if (nxt == cur) return;
        const u32 neu = (old & ~(0xffu << shift)) | (nxt << shift);
        const u32 prev = atomicCAS(addr, old, neu);
        if (prev == old) return;
        old = prev;
    }
}

__global__ void k_proj(
    const RawIdeal* __restrict__ raw, u32 n, ProjIdeal* __restrict__ out
) {
    const u32 k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const RawIdeal id = raw[k];
    const u32 ell = id.ell, w1 = id.w, w2 = mul_mod(w1, w1, ell), r = id.r;
    u32 A[6];
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        auto mm = [&](i64 x) -> u32 {
            i64 v = x % static_cast<i64>(ell);
            return static_cast<u32>(v < 0 ? v + ell : v);
        };
        u32 aw = add_mod(mm(c_V[j * 6 + 0]), mul_mod(mm(c_V[j * 6 + 1]), w1, ell), ell);
        aw = add_mod(aw, mul_mod(mm(c_V[j * 6 + 2]), w2, ell), ell);
        u32 bw = add_mod(mm(c_V[j * 6 + 3]), mul_mod(mm(c_V[j * 6 + 4]), w1, ell), ell);
        bw = add_mod(bw, mul_mod(mm(c_V[j * 6 + 5]), w2, ell), ell);
        u32 rb = mul_mod(r, bw, ell);
        A[j] = aw >= rb ? aw - rb : aw + ell - rb;
    }
    ProjIdeal p{};
    p.lg = id.lg;
    if (A[0]) {
        p.ell = ell;
        const u32 inv0 = inv_mod(A[0], ell);
        for (int j = 1; j <= 5; ++j) p.s[j - 1] = mul_mod(A[j], inv0, ell);
    } else {
        // Mark projective-in-c0 ideals as ell=0 so k_lll_b32 skips them cleanly.
        p.ell = 0u;
    }
    out[k] = p;
}

__global__ void k_lll_b32(
    const ProjIdeal* __restrict__ proj, u32 n, BasisH* __restrict__ out,
    u32* __restrict__ d_fail, const u32* __restrict__ d_idx
) {
    // TPB=32 keeps double-precision Gram-Schmidt SMEM at 24 KB (< 48 KB limit).
    constexpr u32 TPB = 32u;
    __shared__ i32 s_B[6][6][TPB];
    __shared__ double s_Bs[6][6][TPB], s_mu[6][6][TPB], s_Bn[6][TPB];
    const u32 t = threadIdx.x;
    const u32 tid = blockIdx.x * TPB + t;
    if (tid >= n) return;
    const u32 gid = d_idx ? d_idx[tid] : tid;
    const ProjIdeal p = proj[gid];
    const i32 ell = static_cast<i32>(p.ell);
    if (ell == 0) {
        BasisH z{};
        z.ok = 0;
        out[gid] = z;
        return;
    }
    for (int i = 0; i < 6; ++i)
        for (int c = 0; c < 6; ++c)
            s_B[i][c][t] = 0;
    s_B[0][0][t] = ell;
    for (int i = 1; i < 6; ++i) {
        i32 s = -static_cast<i32>(p.s[i - 1]);
        if (s < -(ell >> 1)) s += ell;
        s_B[i][0][t] = s;
        s_B[i][i][t] = 1;
    }
    // 2D Gauss pre-reduction on (b0, b1)
    {
        i64 a0 = s_B[0][0][t], a1 = s_B[0][1][t];
        i64 b0 = s_B[1][0][t], b1 = s_B[1][1][t];
        for (int it = 0; it < 32; ++it) {
            i64 n0 = a0 * a0 + a1 * a1;
            i64 n1 = b0 * b0 + b1 * b1;
            if (n1 < n0) {
                i64 t0 = a0, t1 = a1;
                a0 = b0; a1 = b1;
                b0 = t0; b1 = t1;
                n0 = n1;
            }
            if (!n0) break;
            i64 dp = b0 * a0 + b1 * a1;
            i64 q = (dp >= 0) ? ((dp + (n0 >> 1)) / n0) : ((dp - (n0 >> 1)) / n0);
            if (!q) break;
            b0 -= q * a0;
            b1 -= q * a1;
        }
        s_B[0][0][t] = static_cast<i32>(a0);
        s_B[0][1][t] = static_cast<i32>(a1);
        s_B[1][0][t] = static_cast<i32>(b0);
        s_B[1][1][t] = static_cast<i32>(b1);
    }
    auto gs_row = [&](int i) {
        for (int c = 0; c < 6; ++c) s_Bs[i][c][t] = static_cast<double>(s_B[i][c][t]);
        for (int j = 0; j < i; ++j) {
            double dp = 0.0;
            for (int c = 0; c < 6; ++c) dp += static_cast<double>(s_B[i][c][t]) * s_Bs[j][c][t];
            const double bnj = s_Bn[j][t];
            const double m = (bnj > 1e-18) ? (dp / bnj) : 0.0;
            s_mu[i][j][t] = m;
            for (int c = 0; c < 6; ++c) s_Bs[i][c][t] -= m * s_Bs[j][c][t];
        }
        double n2 = 0.0;
        for (int c = 0; c < 6; ++c) {
            const double v = s_Bs[i][c][t];
            n2 += v * v;
        }
        s_Bn[i][t] = n2;
    };
    for (int i = 0; i < 6; ++i) gs_row(i);
    int k = 1, g = 0;
    bool overflow = false;
    while (k < 6 && g < 120 && !overflow) {
        ++g;
        for (int j = k - 1; j >= 0; --j) {
            const double m = s_mu[k][j][t];
            if (fabs(m) > 0.505) {
                const double qd = rint(m);
                if (fabs(qd) > 1e9) { overflow = true; break; }
                const i64 q = static_cast<i64>(qd);
                if (q) {
                    for (int c = 0; c < 6; ++c) {
                        const i64 nv = static_cast<i64>(s_B[k][c][t]) - q * static_cast<i64>(s_B[j][c][t]);
                        if (nv < -2000000000LL || nv > 2000000000LL) { overflow = true; break; }
                        s_B[k][c][t] = static_cast<i32>(nv);
                    }
                    if (overflow) break;
                    s_mu[k][j][t] -= qd;
                    for (int l = 0; l < j; ++l) s_mu[k][l][t] -= qd * s_mu[j][l][t];
                }
            }
        }
        if (overflow) break;
        gs_row(k);
        const double mkk = s_mu[k][k - 1][t];
        if (s_Bn[k][t] >= (0.99 - mkk * mkk) * s_Bn[k - 1][t]) {
            ++k;
            if (k < 6) gs_row(k);
        } else {
            for (int c = 0; c < 6; ++c) {
                const i32 tmp = s_B[k][c][t];
                s_B[k][c][t] = s_B[k - 1][c][t];
                s_B[k - 1][c][t] = tmp;
            }
            gs_row(k - 1);
            gs_row(k);
            k = (k > 1) ? (k - 1) : 1;
        }
    }
    BasisH eb{};
    eb.lg = static_cast<u8>(p.lg);
    eb.ok = overflow ? 0 : 1;
    for (int i = 0; i < 6; ++i) {
        for (int c = 0; c < 6; ++c) {
            const i32 v = s_B[i][c][t];
            if (v < -127 || v > 127) eb.ok = 0;
            eb.B[i][c] = static_cast<i8>(v);
        }
    }
    if (eb.ok) {
        for (int i = 0; i < 6; ++i) gs_row(i);
        double w[5][6];
        for (int i = 1; i < 6; ++i) {
            if (s_Bn[i][t] < 1e-18) { eb.ok = 0; break; }
            const double inv = 1.0 / s_Bn[i][t];
            for (int c = 0; c < 6; ++c) w[i - 1][c] = s_Bs[i][c][t] * inv;
        }
        if (eb.ok) {
            auto dw = [&](int wi, int bj) -> float {
                double s = 0.0;
                for (int c = 0; c < 6; ++c) s += w[wi][c] * static_cast<double>(eb.B[bj][c]);
                return static_cast<float>(s);
            };
            eb.m54 = dw(3, 5); eb.m53 = dw(2, 5); eb.m52 = dw(1, 5); eb.m51 = dw(0, 5);
            eb.m43 = dw(2, 4); eb.m42 = dw(1, 4); eb.m41 = dw(0, 4);
            eb.m32 = dw(1, 3); eb.m31 = dw(0, 3); eb.m21 = dw(0, 2);
            auto bl = [&](int wi, float& lf, float& hf) {
                double lo = 0.0, hi = 0.0;
                for (int c = 0; c < 5; ++c) {
                    const double wc = w[wi][c];
                    const double p1 = wc * -32.0;
                    const double p2 = wc * 31.0;
                    lo += fmin(p1, p2);
                    hi += fmax(p1, p2);
                }
                lf = static_cast<float>(lo);
                hf = static_cast<float>(hi);
            };
            bl(4, eb.lf5, eb.hf5);
            bl(3, eb.lf4, eb.hf4);
            bl(2, eb.lf3, eb.hf3);
            bl(1, eb.lf2, eb.hf2);
            bl(0, eb.lf1, eb.hf1);
            for (int wi = 0; wi < 5; ++wi) eb.w5[wi] = static_cast<float>(w[wi][5]);
        }
    }
    if (!eb.ok && d_fail) atomicAdd(d_fail, 1u);
    out[gid] = eb;
}

// Fast FP32 6x6 LLL in SMEM (TPB=64, 24 KB). Exploits consumer Blackwell's 64:1 FP32:FP64
// throughput; any non-projective ideal that overflows/fails FP32 is queued for exact FP64 retry.
__global__ void k_lll_smem(
    const ProjIdeal* __restrict__ proj, u32 n, BasisH* __restrict__ out,
    u32* __restrict__ d_fail, u32* __restrict__ d_retry_idx,
    u32* __restrict__ d_retry_cnt, u32 retry_cap
) {
    constexpr u32 TPB = 64u;
    __shared__ i32 s_B[6][6][TPB];
    __shared__ float s_Bs[6][6][TPB], s_mu[6][6][TPB], s_Bn[6][TPB];
    const u32 t = threadIdx.x;
    const u32 gid = blockIdx.x * TPB + t;
    if (gid >= n) return;
    const ProjIdeal p = proj[gid];
    const i32 ell = static_cast<i32>(p.ell);
    if (ell == 0) {
        BasisH z{};
        z.ok = 0;
        out[gid] = z;
        return;
    }
    #pragma unroll
    for (int i = 0; i < 6; ++i)
        for (int c = 0; c < 6; ++c)
            s_B[i][c][t] = 0;
    s_B[0][0][t] = ell;
    for (int i = 1; i < 6; ++i) {
        i32 s = -static_cast<i32>(p.s[i - 1]);
        if (s < -(ell >> 1)) s += ell;
        s_B[i][0][t] = s;
        s_B[i][i][t] = 1;
    }
    // 2D Gauss pre-reduction on (b0, b1) in exact i64
    {
        i64 a0 = s_B[0][0][t], a1 = s_B[0][1][t];
        i64 b0 = s_B[1][0][t], b1 = s_B[1][1][t];
        for (int it = 0; it < 32; ++it) {
            i64 n0 = a0 * a0 + a1 * a1;
            i64 n1 = b0 * b0 + b1 * b1;
            if (n1 < n0) {
                i64 t0 = a0, t1 = a1;
                a0 = b0; a1 = b1;
                b0 = t0; b1 = t1;
                n0 = n1;
            }
            if (!n0) break;
            i64 dp = b0 * a0 + b1 * a1;
            i64 q = (dp >= 0) ? ((dp + (n0 >> 1)) / n0) : ((dp - (n0 >> 1)) / n0);
            if (!q) break;
            b0 -= q * a0;
            b1 -= q * a1;
        }
        s_B[0][0][t] = static_cast<i32>(a0);
        s_B[0][1][t] = static_cast<i32>(a1);
        s_B[1][0][t] = static_cast<i32>(b0);
        s_B[1][1][t] = static_cast<i32>(b1);
    }
    auto gs_row = [&](int i) {
        #pragma unroll
        for (int c = 0; c < 6; ++c) s_Bs[i][c][t] = static_cast<float>(s_B[i][c][t]);
        for (int j = 0; j < i; ++j) {
            float dp = 0.f;
            #pragma unroll
            for (int c = 0; c < 6; ++c) dp += static_cast<float>(s_B[i][c][t]) * s_Bs[j][c][t];
            const float bnj = s_Bn[j][t];
            const float m = (bnj > 1e-12f) ? (dp / bnj) : 0.f;
            s_mu[i][j][t] = m;
            #pragma unroll
            for (int c = 0; c < 6; ++c) s_Bs[i][c][t] -= m * s_Bs[j][c][t];
        }
        float n2 = 0.f;
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            const float v = s_Bs[i][c][t];
            n2 += v * v;
        }
        s_Bn[i][t] = n2;
    };
    for (int i = 0; i < 6; ++i) gs_row(i);
    int k = 1, g = 0;
    bool overflow = false;
    while (k < 6 && g < 120 && !overflow) {
        ++g;
        for (int j = k - 1; j >= 0; --j) {
            const float m = s_mu[k][j][t];
            if (fabsf(m) > 0.505f) {
                const float qd = rintf(m);
                if (fabsf(qd) > 1e9f) { overflow = true; break; }
                const i64 q = static_cast<i64>(qd);
                if (q) {
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) {
                        const i64 nv = static_cast<i64>(s_B[k][c][t]) - q * static_cast<i64>(s_B[j][c][t]);
                        if (nv < -2000000000LL || nv > 2000000000LL) { overflow = true; break; }
                        s_B[k][c][t] = static_cast<i32>(nv);
                    }
                    if (overflow) break;
                    s_mu[k][j][t] -= qd;
                    for (int l = 0; l < j; ++l) s_mu[k][l][t] -= qd * s_mu[j][l][t];
                }
            }
        }
        if (overflow) break;
        gs_row(k);
        const float mkk = s_mu[k][k - 1][t];
        if (s_Bn[k][t] >= (0.99f - mkk * mkk) * s_Bn[k - 1][t]) {
            ++k;
            if (k < 6) gs_row(k);
        } else {
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                const i32 tmp = s_B[k][c][t];
                s_B[k][c][t] = s_B[k - 1][c][t];
                s_B[k - 1][c][t] = tmp;
            }
            gs_row(k - 1);
            gs_row(k);
            k = (k > 1) ? (k - 1) : 1;
        }
    }
    BasisH eb{};
    eb.lg = static_cast<u8>(p.lg);
    eb.ok = overflow ? 0 : 1;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        for (int c = 0; c < 6; ++c) {
            const i32 v = s_B[i][c][t];
            if (v < -127 || v > 127) eb.ok = 0;
            eb.B[i][c] = static_cast<i8>(v);
        }
    }
    if (eb.ok) {
        for (int i = 0; i < 6; ++i) gs_row(i);
        float w[5][6];
        for (int i = 1; i < 6; ++i) {
            if (s_Bn[i][t] < 1e-12f) { eb.ok = 0; break; }
            const float inv = 1.f / s_Bn[i][t];
            #pragma unroll
            for (int c = 0; c < 6; ++c) w[i - 1][c] = s_Bs[i][c][t] * inv;
        }
        if (eb.ok) {
            auto dw = [&](int wi, int bj) -> float {
                float s = 0.f;
                for (int c = 0; c < 6; ++c) s += w[wi][c] * static_cast<float>(eb.B[bj][c]);
                return s;
            };
            eb.m54 = dw(3, 5); eb.m53 = dw(2, 5); eb.m52 = dw(1, 5); eb.m51 = dw(0, 5);
            eb.m43 = dw(2, 4); eb.m42 = dw(1, 4); eb.m41 = dw(0, 4);
            eb.m32 = dw(1, 3); eb.m31 = dw(0, 3); eb.m21 = dw(0, 2);
            auto bl = [&](int wi, float& lf, float& hf) {
                float lo = 0.f, hi = 0.f;
                for (int c = 0; c < 5; ++c) {
                    const float wc = w[wi][c];
                    const float p1 = wc * -32.f;
                    const float p2 = wc * 31.f;
                    lo += fminf(p1, p2);
                    hi += fmaxf(p1, p2);
                }
                lf = lo;
                hf = hi;
            };
            bl(4, eb.lf5, eb.hf5);
            bl(3, eb.lf4, eb.hf4);
            bl(2, eb.lf3, eb.hf3);
            bl(1, eb.lf2, eb.hf2);
            bl(0, eb.lf1, eb.hf1);
            for (int wi = 0; wi < 5; ++wi) eb.w5[wi] = w[wi][5];
        }
    }
    if (!eb.ok) {
        if (d_retry_idx && d_retry_cnt) {
            const u32 slot = atomicAdd(d_retry_cnt, 1u);
            if (slot < retry_cap) {
                d_retry_idx[slot] = gid;
                return;
            }
        }
        if (d_fail) atomicAdd(d_fail, 1u);
    }
    out[gid] = eb;
}

// Small primes [11..4096]: 8 KB u16 SMEM per (x3, x2) plane using hardware atomicAdd (zero wrap).
__global__ void k_small_plane_smem(
    const SmallIdeal* __restrict__ d_sm, u32 n_sm, i32 c4, i32 c5,
    u32 tg, u32* __restrict__ d_scnt
) {
    __shared__ u32 smem32[2048]; // 8 KB = 64x64 u16
    const u32 tid = threadIdx.x;
    const u32 x3 = blockIdx.x >> 4;
    const u32 x2_base = (blockIdx.x & 15u) << 2;
    const i32 c3 = static_cast<i32>(x3) - 32;
    u32 hits = 0;
    for (u32 p2 = 0; p2 < 4u; ++p2) {
        const i32 c2 = static_cast<i32>(x2_base + p2) - 32;
        for (u32 i = tid; i < 2048u; i += blockDim.x) smem32[i] = 0u;
        __syncthreads();
        for (u32 k = tid; k < n_sm; k += blockDim.x) {
            const SmallIdeal sp = d_sm[k];
            const u32 ell = sp.ell, lg = sp.lg, s0 = sp.s[0];
            i64 raw = 32LL + 32LL * static_cast<i64>(s0)
                    - static_cast<i64>(sp.s[1]) * c2 - static_cast<i64>(sp.s[2]) * c3
                    - static_cast<i64>(sp.s[3]) * c4 - static_cast<i64>(sp.s[4]) * c5;
            raw %= static_cast<i64>(ell);
            if (raw < 0) raw += static_cast<i64>(ell);
            u32 idx = static_cast<u32>(raw);
            const u32 ns0 = s0 ? (ell - s0) : 0u;
            for (u32 x1 = 0; x1 < 64u; ++x1) {
                const u32 row = x1 << 6;
                if (ell < 64u) {
                    for (u32 x0 = idx; x0 < 64u; x0 += ell) {
                        const u32 pos = row | x0;
                        atomicAdd(&smem32[pos >> 1], lg << ((pos & 1u) << 4));
                    }
                } else if (idx < 64u) {
                    const u32 pos = row | idx;
                    atomicAdd(&smem32[pos >> 1], lg << ((pos & 1u) << 4));
                }
                idx += ns0;
                if (idx >= ell) idx -= ell;
            }
        }
        __syncthreads();
        for (u32 i = tid; i < 2048u; i += blockDim.x) {
            const u32 w = smem32[i];
            if (w && ((w & 0xffffu) >= tg || (w >> 16) >= tg)) {
                ++hits;
            }
        }
        __syncthreads();
    }
    if (hits) atomicAdd(d_scnt, hits);
}

// Medium-small primes [4097..65536]: 2D Gauss-Lagrange enumeration directly into L2.
// Precondition: d_arr32 must be a zeroed buffer dedicated to this band so packed u8 lanes
// do not carry across bytes (expected hits/pt << 1, P(sum >= 256) < 10^-21).
__global__ void k_small_gauss_l2(
    const GaussIdeal* __restrict__ d_sm, u32 n_sm, i32 c4, i32 c5,
    u32* __restrict__ d_arr32, u64* __restrict__ d_hits
) {
    const u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 k = gid >> 6, x3 = gid & 63u;
    if (k >= n_sm) return;
    const GaussIdeal sp = d_sm[k];
    const i32 ell = sp.ell;
    const u32 lg = static_cast<u32>(sp.lg);
    const i32 c3 = static_cast<i32>(x3) - 32;
    // Exact rhs: c0 + s0*c1 + s1*c2 + s2*c3 + s3*c4 + s4*c5 == 0 (mod ell), c_i = x_i - 32.
    i64 r_base = 32LL + 32LL * static_cast<i64>(sp.s0) + 32LL * static_cast<i64>(sp.s1)
               - static_cast<i64>(sp.s2) * c3 - static_cast<i64>(sp.s3) * c4
               - static_cast<i64>(sp.s4) * c5;
    r_base %= static_cast<i64>(ell);
    if (r_base < 0) r_base += static_cast<i64>(ell);
    const u32 ns1 = sp.s1 ? static_cast<u32>(ell - sp.s1) : 0u;
    u32 r = static_cast<u32>(r_base);
    const u32 b3 = x3 << 18;
    const i32 u0 = sp.u0, u1 = sp.u1, v0 = sp.v0, v1 = sp.v1;
    const float idet = sp.inv_det;
    const float du0 = static_cast<float>(u0), du1 = static_cast<float>(u1);
    const float dv0 = static_cast<float>(v0), dv1 = static_cast<float>(v1);
    const i32 ra = static_cast<i32>(sp.ra_f);
    const i32 rb = static_cast<i32>(sp.rb_f);
    u64 lh = 0;
    for (u32 x2 = 0; x2 < 64u; ++x2) {
        const u32 b2 = b3 | (x2 << 12);
        const float dx = 32.f - static_cast<float>(r), dy = 32.f;
        const i32 a0 = static_cast<i32>(rintf((dx * dv1 - dy * dv0) * idet));
        const i32 b0 = static_cast<i32>(rintf((du0 * dy - du1 * dx) * idet));
        const i32 p0 = static_cast<i32>(r) + a0 * u0 + b0 * v0;
        const i32 p1 = a0 * u1 + b0 * v1;
        i32 x0_b = p0 - rb * v0 - ra * u0;
        i32 x1_b = p1 - rb * v1 - ra * u1;
        for (i32 db = -rb; db <= rb; ++db) {
            i32 x0 = x0_b;
            i32 x1 = x1_b;
            for (i32 da = -ra; da <= ra; ++da) {
                if ((static_cast<u32>(x0) | static_cast<u32>(x1)) < 64u) {
                    const u32 pos = b2 | (static_cast<u32>(x1) << 6) | static_cast<u32>(x0);
                    atomicAdd(&d_arr32[pos >> 2], lg << ((pos & 3u) << 3));
                    ++lh;
                }
                x0 += u0;
                x1 += u1;
            }
            x0_b += v0;
            x1_b += v1;
        }
        r += ns1;
        if (r >= static_cast<u32>(ell)) r -= static_cast<u32>(ell);
    }
    if (d_hits && lh) atomicAdd(reinterpret_cast<unsigned long long*>(d_hits), static_cast<unsigned long long>(lh));
}

// Reference linear-scan kernel for exact hit-count parity check in --selftest.
__global__ void k_ref_l2(
    const SmallIdeal* __restrict__ d_sm, u32 n_sm, i32 c4, i32 c5, u64* __restrict__ d_hits
) {
    const u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 k = gid >> 6, x3 = gid & 63u;
    if (k >= n_sm) return;
    const SmallIdeal sp = d_sm[k];
    const u32 ell = sp.ell, s0 = sp.s[0], s1 = sp.s[1];
    i64 raw = 32LL + 32LL * static_cast<i64>(s0 + s1)
            - static_cast<i64>(sp.s[2]) * (static_cast<i64>(x3) - 32LL)
            - static_cast<i64>(sp.s[3]) * c4 - static_cast<i64>(sp.s[4]) * c5;
    raw %= static_cast<i64>(ell);
    if (raw < 0) raw += static_cast<i64>(ell);
    u32 base = static_cast<u32>(raw);
    const u32 ns0 = s0 ? (ell - s0) : 0u;
    const u32 ns1 = s1 ? (ell - s1) : 0u;
    u64 lh = 0;
    for (u32 x2 = 0; x2 < 64u; ++x2) {
        u32 idx = base;
        for (u32 x1 = 0; x1 < 64u; ++x1) {
            if (ell < 64u) {
                for (u32 x0 = idx; x0 < 64u; x0 += ell) ++lh;
            } else if (idx < 64u) {
                ++lh;
            }
            idx += ns0;
            if (idx >= ell) idx -= ell;
        }
        base += ns1;
        if (base >= ell) base -= ell;
    }
    if (lh) atomicAdd(reinterpret_cast<unsigned long long*>(d_hits), static_cast<unsigned long long>(lh));
}

// MODE: 0 = NO_WRITE, 1 = U32_32768 (15b bucket + packed lg|pos20), 2 = U16_524k (19b bucket + u16 pos),
//       3 = U32_64K_SINGLE_PASS (14b bucket per x5 plane + packed lg|pos16; requires x5_hi == x5_lo + 1u).
template <int MODE>
__device__ __forceinline__ void emit_u5u4(
    const BasisH& eb, i32 u5, i32 u4, u32 cap, u32 x5_lo, u32 x5_hi,
    void* __restrict__ d_bkt_v, u32* __restrict__ d_bcnt,
    u32* __restrict__ d_ov, u32* __restrict__ d_sk
) {
    const u32 lg = eb.lg;
    const i32 b00 = eb.B[0][0], b01 = eb.B[0][1], b02 = eb.B[0][2];
    const i32 b03 = eb.B[0][3], b04 = eb.B[0][4], b05 = eb.B[0][5];
    const i32 b10 = eb.B[1][0], b11 = eb.B[1][1], b12 = eb.B[1][2];
    const i32 b13 = eb.B[1][3], b14 = eb.B[1][4], b15 = eb.B[1][5];
    const float i0 = b00 ? (1.f / static_cast<float>(b00)) : 0.f;
    const float i1 = b01 ? (1.f / static_cast<float>(b01)) : 0.f;
    const float i2 = b02 ? (1.f / static_cast<float>(b02)) : 0.f;
    const float i3 = b03 ? (1.f / static_cast<float>(b03)) : 0.f;
    const float i4 = b04 ? (1.f / static_cast<float>(b04)) : 0.f;
    const float i5 = b05 ? (1.f / static_cast<float>(b05)) : 0.f;
    const float d0 = -static_cast<float>(b10) * i0;
    const float d1 = -static_cast<float>(b11) * i1;
    const float d2 = -static_cast<float>(b12) * i2;
    const float d3 = -static_cast<float>(b13) * i3;
    const float d4 = -static_cast<float>(b14) * i4;
    const float d5 = -static_cast<float>(b15) * i5;
    const float x5_lf = static_cast<float>(x5_lo);
    const float x5_hf = static_cast<float>(x5_hi - 1u);
    float lf3_0, hf3_0, lf2_0, hf2_0, lf1_0, hf1_0;
    adj_x5(eb.lf3, eb.hf3, eb.w5[2], x5_lf, x5_hf, lf3_0, hf3_0);
    adj_x5(eb.lf2, eb.hf2, eb.w5[1], x5_lf, x5_hf, lf2_0, hf2_0);
    adj_x5(eb.lf1, eb.hf1, eb.w5[0], x5_lf, x5_hf, lf1_0, hf1_0);
    const float f5 = static_cast<float>(u5), f4 = static_cast<float>(u4);
    const float lf3_b = lf3_0 - f5 * eb.m53 - f4 * eb.m43;
    const float hf3_b = hf3_0 - f5 * eb.m53 - f4 * eb.m43;
    const float lf2_4 = lf2_0 - f5 * eb.m52 - f4 * eb.m42;
    const float hf2_4 = hf2_0 - f5 * eb.m52 - f4 * eb.m42;
    const float lf1_4 = lf1_0 - f5 * eb.m51 - f4 * eb.m41;
    const float hf1_4 = hf1_0 - f5 * eb.m51 - f4 * eb.m41;
    const i32 b0 = u5 * eb.B[5][0] + u4 * eb.B[4][0];
    const i32 b1 = u5 * eb.B[5][1] + u4 * eb.B[4][1];
    const i32 b2 = u5 * eb.B[5][2] + u4 * eb.B[4][2];
    const i32 b3 = u5 * eb.B[5][3] + u4 * eb.B[4][3];
    const i32 b4 = u5 * eb.B[5][4] + u4 * eb.B[4][4];
    const i32 b5 = u5 * eb.B[5][5] + u4 * eb.B[4][5];
    [[maybe_unused]] u32 sink = 0;
    for (i32 u3 = static_cast<i32>(ceilf(lf3_b - 1e-4f));
         u3 <= static_cast<i32>(floorf(hf3_b + 1e-4f)); ++u3) {
        const float f3 = static_cast<float>(u3);
        const float lf2_b = lf2_4 - f3 * eb.m32, hf2_b = hf2_4 - f3 * eb.m32;
        const float lf1_3 = lf1_4 - f3 * eb.m31, hf1_3 = hf1_4 - f3 * eb.m31;
        const i32 c0 = b0 + u3 * eb.B[3][0], c1 = b1 + u3 * eb.B[3][1], c2 = b2 + u3 * eb.B[3][2];
        const i32 c3 = b3 + u3 * eb.B[3][3], c4 = b4 + u3 * eb.B[3][4], c5 = b5 + u3 * eb.B[3][5];
        for (i32 u2 = static_cast<i32>(ceilf(lf2_b - 1e-4f));
             u2 <= static_cast<i32>(floorf(hf2_b + 1e-4f)); ++u2) {
            const float f2 = static_cast<float>(u2);
            const i32 lo1 = static_cast<i32>(ceilf((lf1_3 - f2 * eb.m21) - 1e-4f));
            const i32 hi1 = static_cast<i32>(floorf((hf1_3 - f2 * eb.m21) + 1e-4f));
            if (lo1 > hi1) continue;
            i32 e0 = c0 + u2 * eb.B[2][0] + lo1 * b10;
            i32 e1 = c1 + u2 * eb.B[2][1] + lo1 * b11;
            i32 e2 = c2 + u2 * eb.B[2][2] + lo1 * b12;
            i32 e3 = c3 + u2 * eb.B[2][3] + lo1 * b13;
            i32 e4 = c4 + u2 * eb.B[2][4] + lo1 * b14;
            i32 e5 = c5 + u2 * eb.B[2][5] + lo1 * b15;
            float p0l, p0h, p1l, p1h, p2l, p2h, p3l, p3h, p4l, p4h, p5l, p5h;
            auto ic = [](i32 b, float invb, i32 e, float lc, float hc, float& pl, float& ph) {
                float fe = static_cast<float>(e);
                if (!b) { pl = (fe < lc || fe > hc) ? 1e9f : -1e9f; ph = -pl; }
                else if (b > 0) { pl = (lc - fe) * invb; ph = (hc - fe) * invb; }
                else { pl = (hc - fe) * invb; ph = (lc - fe) * invb; }
            };
            ic(b00, i0, e0, -32.f, 31.f, p0l, p0h);
            ic(b01, i1, e1, -32.f, 31.f, p1l, p1h);
            ic(b02, i2, e2, -32.f, 31.f, p2l, p2h);
            ic(b03, i3, e3, -32.f, 31.f, p3l, p3h);
            ic(b04, i4, e4, -32.f, 31.f, p4l, p4h);
            ic(b05, i5, e5, x5_lf, x5_hf, p5l, p5h);
            const bool nz5 = (u5 | u4 | u3 | u2) != 0;
            for (i32 u1 = lo1; u1 <= hi1; ++u1) {
                float fl0 = fmaxf(fmaxf(fmaxf(p0l, p1l), fmaxf(p2l, p3l)), fmaxf(p4l, p5l));
                float fh0 = fminf(fminf(fminf(p0h, p1h), fminf(p2h, p3h)), fminf(p4h, p5h));
                if (fl0 <= fh0 + 1e-4f) {
                    i32 l0 = static_cast<i32>(ceilf(fl0 - 1e-4f));
                    i32 h0 = static_cast<i32>(floorf(fh0 + 1e-4f));
                    i32 x0 = e0 + l0 * b00 + 32, x1 = e1 + l0 * b01 + 32, x2 = e2 + l0 * b02 + 32;
                    i32 x3 = e3 + l0 * b03 + 32, x4 = e4 + l0 * b04 + 32, x5 = e5 + l0 * b05;
                    for (i32 u0 = l0; u0 <= h0; ++u0) {
                        if ((static_cast<u32>(x0) | static_cast<u32>(x1) | static_cast<u32>(x2) |
                             static_cast<u32>(x3) | static_cast<u32>(x4)) < 64u &&
                            static_cast<u32>(x5) >= x5_lo && static_cast<u32>(x5) < x5_hi) {
                            if (nz5 || (u1 | u0) != 0) {
                                if constexpr (MODE == 0) {
                                    sink += static_cast<u32>(x0) ^ lg;
                                } else if constexpr (MODE == 1) {
                                    const u64 full = (static_cast<u64>(x5 - x5_lo) << 30) |
                                                     (static_cast<u64>(x4) << 24) |
                                                     (static_cast<u64>(x3) << 18) |
                                                     (static_cast<u64>(x2) << 12) |
                                                     (static_cast<u64>(x1) << 6) |
                                                     static_cast<u64>(x0);
                                    const u32 bkt = static_cast<u32>(full >> 20);
                                    const u32 pk = (lg << 24) | (static_cast<u32>(full) & 0xfffffu);
                                    const u32 gs = atomicAdd(&d_bcnt[bkt], 1u);
                                    if (gs < cap) static_cast<u32*>(d_bkt_v)[static_cast<size_t>(bkt) * cap + gs] = pk;
                                    else atomicAdd(d_ov, 1u);
                                } else if constexpr (MODE == 2) {
                                    const u64 full = (static_cast<u64>(x5 - x5_lo) << 30) |
                                                     (static_cast<u64>(x4) << 24) |
                                                     (static_cast<u64>(x3) << 18) |
                                                     (static_cast<u64>(x2) << 12) |
                                                     (static_cast<u64>(x1) << 6) |
                                                     static_cast<u64>(x0);
                                    const u32 bkt = static_cast<u32>(full >> 16);
                                    const u16 pos = static_cast<u16>(full & 0xffffu);
                                    const u32 gs = atomicAdd(&d_bcnt[bkt], 1u);
                                    if (gs < cap) static_cast<u16*>(d_bkt_v)[static_cast<size_t>(bkt) * cap + gs] = pos;
                                    else atomicAdd(d_ov, 1u);
                                } else if constexpr (MODE == 3) {
                                    const u64 full = (static_cast<u64>(x5 - x5_lo) << 30) |
                                                     (static_cast<u64>(x4) << 24) |
                                                     (static_cast<u64>(x3) << 18) |
                                                     (static_cast<u64>(x2) << 12) |
                                                     (static_cast<u64>(x1) << 6) |
                                                     static_cast<u64>(x0);
                                    const u32 bkt = static_cast<u32>(full >> 16);
                                    const u32 pk = (lg << 16) | (static_cast<u32>(full) & 0xffffu);
                                    const u32 gs = atomicAdd(&d_bcnt[bkt], 1u);
                                    if (gs < cap) static_cast<u32*>(d_bkt_v)[static_cast<size_t>(bkt) * cap + gs] = pk;
                                    else atomicAdd(d_ov, 1u);
                                }
                            }
                        }
                        x0 += b00; x1 += b01; x2 += b02; x3 += b03; x4 += b04; x5 += b05;
                    }
                }
                e0 += b10; e1 += b11; e2 += b12; e3 += b13; e4 += b14; e5 += b15;
                p0l = b00 ? p0l + d0 : ((e0 < -32 || e0 > 31) ? 1e9f : -1e9f); p0h = b00 ? p0h + d0 : -p0l;
                p1l = b01 ? p1l + d1 : ((e1 < -32 || e1 > 31) ? 1e9f : -1e9f); p1h = b01 ? p1h + d1 : -p1l;
                p2l = b02 ? p2l + d2 : ((e2 < -32 || e2 > 31) ? 1e9f : -1e9f); p2h = b02 ? p2h + d2 : -p2l;
                p3l = b03 ? p3l + d3 : ((e3 < -32 || e3 > 31) ? 1e9f : -1e9f); p3h = b03 ? p3h + d3 : -p3l;
                p4l = b04 ? p4l + d4 : ((e4 < -32 || e4 > 31) ? 1e9f : -1e9f); p4h = b04 ? p4h + d4 : -p4l;
                p5l = b05 ? p5l + d5 : ((static_cast<u32>(e5) < x5_lo || static_cast<u32>(e5) >= x5_hi) ? 1e9f : -1e9f);
                p5h = b05 ? p5h + d5 : -p5l;
            }
        }
    }
    if constexpr (MODE == 0) {
        if (sink == 0xdeadbeefu) atomicAdd(d_sk, sink);
    }
}

template <int MODE>
__device__ __forceinline__ void emit_u5(
    const BasisH& eb, i32 u5, u32 cap, u32 x5_lo, u32 x5_hi,
    void* db, u32* dc, u32* ov, u32* sk
) {
    float lf4_0, hf4_0;
    adj_x5(eb.lf4, eb.hf4, eb.w5[3], static_cast<float>(x5_lo), static_cast<float>(x5_hi - 1u), lf4_0, hf4_0);
    const float f5 = static_cast<float>(u5);
    const i32 l4 = static_cast<i32>(ceilf((lf4_0 - f5 * eb.m54) - 1e-4f));
    const i32 h4 = static_cast<i32>(floorf((hf4_0 - f5 * eb.m54) + 1e-4f));
    for (i32 u4 = l4; u4 <= h4; ++u4) emit_u5u4<MODE>(eb, u5, u4, cap, x5_lo, x5_hi, db, dc, ov, sk);
}

// Tier 1: 1 CTA/ideal flattening (u5, u4) across blockDim.x threads (<= 256).
template <int MODE>
__global__ __launch_bounds__(256, 3) void k_big_cta(
    const BasisH* __restrict__ b, u32 n, u32 cap, u32 x5_lo, u32 x5_hi,
    void* __restrict__ db, u32* __restrict__ dc, u32* __restrict__ ov, u32* __restrict__ sk
) {
    const u32 bid = blockIdx.x;
    if (bid >= n) return;
    const BasisH eb = b[bid];
    if (!eb.ok) return;
    const float x5_lf = static_cast<float>(x5_lo);
    const float x5_hf = static_cast<float>(x5_hi - 1u);
    float lf5_0, hf5_0, lf4_0, hf4_0;
    adj_x5(eb.lf5, eb.hf5, eb.w5[4], x5_lf, x5_hf, lf5_0, hf5_0);
    adj_x5(eb.lf4, eb.hf4, eb.w5[3], x5_lf, x5_hf, lf4_0, hf4_0);
    const i32 lo5 = static_cast<i32>(ceilf(lf5_0 - 1e-4f));
    const i32 hi5 = static_cast<i32>(floorf(hf5_0 + 1e-4f));
    u32 task = 0;
    const u32 tid = threadIdx.x, bsz = blockDim.x;
    for (i32 u5 = lo5; u5 <= hi5; ++u5) {
        const float f5 = static_cast<float>(u5);
        const i32 lo4 = static_cast<i32>(ceilf((lf4_0 - f5 * eb.m54) - 1e-4f));
        const i32 hi4 = static_cast<i32>(floorf((hf4_0 - f5 * eb.m54) + 1e-4f));
        if (lo4 > hi4) continue;
        const u32 len = static_cast<u32>(hi4 - lo4 + 1);
        const u32 rem = (tid + bsz - (task % bsz)) % bsz;
        for (u32 k = rem; k < len; k += bsz) {
            emit_u5u4<MODE>(eb, u5, lo4 + static_cast<i32>(k), cap, x5_lo, x5_hi, db, dc, ov, sk);
        }
        task += len;
    }
}

// Tier 2: 1 warp/ideal flattening (u5, u4) across 32 lanes (256 thr/block, 3 blocks/SM -> 768 thr/SM).
template <int MODE>
__global__ __launch_bounds__(256, 3) void k_med_flat(
    const BasisH* __restrict__ b, u32 n, u32 cap, u32 x5_lo, u32 x5_hi,
    void* __restrict__ db, u32* __restrict__ dc, u32* __restrict__ ov, u32* __restrict__ sk
) {
    const u32 wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const u32 lane = threadIdx.x & 31u;
    if (wid >= n) return;
    const BasisH eb = b[wid];
    if (!eb.ok) return;
    const float x5_lf = static_cast<float>(x5_lo);
    const float x5_hf = static_cast<float>(x5_hi - 1u);
    float lf5_0, hf5_0, lf4_0, hf4_0;
    adj_x5(eb.lf5, eb.hf5, eb.w5[4], x5_lf, x5_hf, lf5_0, hf5_0);
    adj_x5(eb.lf4, eb.hf4, eb.w5[3], x5_lf, x5_hf, lf4_0, hf4_0);
    const i32 lo5 = static_cast<i32>(ceilf(lf5_0 - 1e-4f));
    const i32 hi5 = static_cast<i32>(floorf(hf5_0 + 1e-4f));
    u32 task = 0;
    for (i32 u5 = lo5; u5 <= hi5; ++u5) {
        const float f5 = static_cast<float>(u5);
        const i32 lo4 = static_cast<i32>(ceilf((lf4_0 - f5 * eb.m54) - 1e-4f));
        const i32 hi4 = static_cast<i32>(floorf((hf4_0 - f5 * eb.m54) + 1e-4f));
        if (lo4 > hi4) continue;
        const u32 len = static_cast<u32>(hi4 - lo4 + 1);
        const u32 rem = (lane - task) & 31u;
        for (u32 k = rem; k < len; k += 32u) {
            emit_u5u4<MODE>(eb, u5, lo4 + static_cast<i32>(k), cap, x5_lo, x5_hi, db, dc, ov, sk);
        }
        task += len;
    }
}

// Tier 3: 1 thread/ideal (256 thr/block, 2 blocks/SM -> 128 regs/thread eliminates local-mem spills).
template <int MODE>
__global__ __launch_bounds__(256, 2) void k_lg(
    const BasisH* __restrict__ b, u32 n, u32 cap, u32 x5_lo, u32 x5_hi,
    void* __restrict__ db, u32* __restrict__ dc, u32* __restrict__ ov, u32* __restrict__ sk
) {
    const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const BasisH eb = b[idx];
    if (!eb.ok) return;
    float lf5_0, hf5_0;
    adj_x5(eb.lf5, eb.hf5, eb.w5[4], static_cast<float>(x5_lo), static_cast<float>(x5_hi - 1u), lf5_0, hf5_0);
    const i32 lo5 = static_cast<i32>(ceilf(lf5_0 - 1e-4f));
    const i32 hi5 = static_cast<i32>(floorf(hf5_0 + 1e-4f));
    for (i32 u5 = lo5; u5 <= hi5; ++u5) emit_u5<MODE>(eb, u5, cap, x5_lo, x5_hi, db, dc, ov, sk);
}

// Single-pass real per-prime log2(p) candidate-emitting kernel for MODE==3 u32 buckets:
// pk = (lg << 16) | (full & 0xffffu), 64 KB dynamic SMEM per 2^16 bucket (16x fewer DRAM reads vs 16-pass).
__global__ void k_apply_u32_64k_smem_emit(
    const u32* __restrict__ db, const u32* __restrict__ dc, u32 cap, u32 nb,
    u32 x5_lo, u32 tg, u64* __restrict__ d_out_idx, u32* __restrict__ d_out_cnt, u32 out_cap
) {
    extern __shared__ u32 smem[];
    const u32 b = blockIdx.x;
    if (b >= nb) return;
    const u32 cnt = min(dc[b], cap);
    const u32* src = db + static_cast<size_t>(b) * cap;
    for (u32 i = threadIdx.x; i < 16384u; i += blockDim.x) smem[i] = 0u;
    __syncthreads();
    for (u32 i = threadIdx.x; i < cnt; i += blockDim.x) {
        const u32 pk = src[i];
        const u32 pos16 = pk & 0xffffu;
        const u32 lg = pk >> 16;
        atomic_add_u8_sat(&smem[pos16 >> 2], (pos16 & 3u) << 3, lg);
    }
    __syncthreads();
    for (u32 i = threadIdx.x; i < 16384u; i += blockDim.x) {
        const u32 w = smem[i];
        if (!w) continue;
        #pragma unroll
        for (u32 k = 0; k < 4u; ++k) {
            if (((w >> (k * 8u)) & 0xffu) >= tg) {
                u32 slot = atomicAdd(d_out_cnt, 1u);
                if (slot < out_cap) {
                    d_out_idx[slot] = (static_cast<u64>(x5_lo) << 30) +
                                      (static_cast<u64>(b) << 16) +
                                      static_cast<u64>(i * 4u + k);
                }
            }
        }
    }
}

// 64 KB dynamic SMEM bucket apply + zero + threshold scan for u16 pos-only buckets.
__global__ void k_apply_u16_64k_smem(
    const u16* __restrict__ db, const u32* __restrict__ dc, u32 cap, u32 nb,
    u32 lg, u32 tg, u32* __restrict__ d_sc
) {
    extern __shared__ u32 smem[];
    const u32 b = blockIdx.x;
    if (b >= nb) return;
    const u32 cnt = min(dc[b], cap);
    const u16* src = db + static_cast<size_t>(b) * cap;
    for (u32 i = threadIdx.x; i < 16384u; i += blockDim.x) smem[i] = 0u;
    __syncthreads();
    for (u32 i = threadIdx.x; i < cnt; i += blockDim.x) {
        const u32 pos = static_cast<u32>(src[i]);
        atomic_add_u8_sat(&smem[pos >> 2], (pos & 3u) << 3, lg);
    }
    __syncthreads();
    u32 hits = 0;
    for (u32 i = threadIdx.x; i < 16384u; i += blockDim.x) {
        const u32 w = smem[i];
        if (w && ((w & 0xffu) >= tg || ((w >> 8) & 0xffu) >= tg ||
                  ((w >> 16) & 0xffu) >= tg || (w >> 24) >= tg)) {
            ++hits;
        }
    }
    if (hits) atomicAdd(d_sc, hits);
}

// Candidate-emitting variant of k_apply_u16_64k_smem for production IPC -> cofac128 / cofac_ipc_159.
__global__ void k_apply_u16_64k_smem_emit(
    const u16* __restrict__ db, const u32* __restrict__ dc, u32 cap, u32 nb,
    u32 x5_lo, u32 lg, u32 tg, u64* __restrict__ d_out_idx, u32* __restrict__ d_out_cnt, u32 out_cap
) {
    extern __shared__ u32 smem[];
    const u32 b = blockIdx.x;
    if (b >= nb) return;
    const u32 cnt = min(dc[b], cap);
    const u16* src = db + static_cast<size_t>(b) * cap;
    for (u32 i = threadIdx.x; i < 16384u; i += blockDim.x) smem[i] = 0u;
    __syncthreads();
    for (u32 i = threadIdx.x; i < cnt; i += blockDim.x) {
        const u32 pos = static_cast<u32>(src[i]);
        atomic_add_u8_sat(&smem[pos >> 2], (pos & 3u) << 3, lg);
    }
    __syncthreads();
    for (u32 i = threadIdx.x; i < 16384u; i += blockDim.x) {
        const u32 w = smem[i];
        if (!w) continue;
        #pragma unroll
        for (u32 k = 0; k < 4u; ++k) {
            if (((w >> (k * 8u)) & 0xffu) >= tg) {
                u32 slot = atomicAdd(d_out_cnt, 1u);
                if (slot < out_cap) {
                    d_out_idx[slot] = (static_cast<u64>(x5_lo) << 30) +
                                      (static_cast<u64>(b) << 16) +
                                      static_cast<u64>(i * 4u + k);
                }
            }
        }
    }
}

static void gauss2d(i64 ell, i64 s0, i32& u0, i32& u1, i32& v0, i32& v1) {
    i64 a0 = ell, a1 = 0, b0 = -s0, b1 = 1;
    if (b0 < -(ell >> 1)) b0 += ell;
    for (int it = 0; it < 64; ++it) {
        i64 n0 = a0 * a0 + a1 * a1;
        i64 n1 = b0 * b0 + b1 * b1;
        if (n1 < n0) {
            std::swap(a0, b0);
            std::swap(a1, b1);
            std::swap(n0, n1);
        }
        if (!n0) break;
        i64 dp = a0 * b0 + a1 * b1;
        i64 q = (dp >= 0) ? ((dp + (n0 >> 1)) / n0) : ((dp - (n0 >> 1)) / n0);
        if (!q) break;
        b0 -= q * a0;
        b1 -= q * a1;
    }
    u0 = static_cast<i32>(a0);
    u1 = static_cast<i32>(a1);
    v0 = static_cast<i32>(b0);
    v1 = static_cast<i32>(b1);
}

static std::vector<u32> sieve_primes(u32 lim) {
    if (lim < 2u) return {};
    // Odd-only bitset sieve: 16 MB for lim=2^28 (fits in L3 cache vs 268 MB byte array).
    const u32 half = (lim - 1u) >> 1; // represents odd 2*idx + 3 for idx in [0, half)
    std::vector<u64> bits((static_cast<size_t>(half) + 63u) >> 6, 0ULL);
    const u32 root = static_cast<u32>(std::sqrt(static_cast<double>(lim)));
    for (u32 i = 3u; i <= root; i += 2u) {
        const u32 idx = (i - 3u) >> 1;
        if ((bits[idx >> 6] >> (idx & 63u)) & 1ULL) continue;
        for (u64 q = static_cast<u64>(i) * i; q <= lim; q += static_cast<u64>(i) * 2u) {
            const u64 qi = (q - 3u) >> 1;
            bits[qi >> 6] |= (1ULL << (qi & 63u));
        }
    }
    std::vector<u32> p;
    p.reserve(static_cast<size_t>(lim / std::max(1.0, std::log(static_cast<double>(lim)) - 1.1)));
    p.push_back(2u);
    for (u32 idx = 0u; idx < half; ++idx) {
        if (!((bits[idx >> 6] >> (idx & 63u)) & 1ULL)) p.push_back(2u * idx + 3u);
    }
    return p;
}

static bool sqrt_mod_p(u64 a, u64 p, u64& o) {
    a %= p;
    if (!a) { o = 0; return true; }
    auto pm = [&](u64 b, u64 e) {
        u64 r = 1;
        b %= p;
        while (e) {
            if (e & 1) r = static_cast<u64>((static_cast<u128>(r) * b) % p);
            b = static_cast<u64>((static_cast<u128>(b) * b) % p);
            e >>= 1;
        }
        return r;
    };
    if (pm(a, (p - 1) >> 1) != 1) return false;
    if ((p & 3) == 3) { o = pm(a, (p + 1) >> 2); return true; }
    u64 q = p - 1, s = 0;
    while (!(q & 1)) { q >>= 1; ++s; }
    u64 z = 2;
    while (pm(z, (p - 1) >> 1) != p - 1) ++z;
    u64 m = s, c = pm(z, q), t = pm(a, q), r = pm(a, (q + 1) >> 1);
    while (t != 1) {
        u64 i = 1, tt = static_cast<u64>((static_cast<u128>(t) * t) % p);
        while (tt != 1) { tt = static_cast<u64>((static_cast<u128>(tt) * tt) % p); ++i; }
        u64 b = c;
        for (u64 k = 0; k < m - i - 1; ++k) b = static_cast<u64>((static_cast<u128>(b) * b) % p);
        m = i;
        c = static_cast<u64>((static_cast<u128>(b) * b) % p);
        t = static_cast<u64>((static_cast<u128>(t) * c) % p);
        r = static_cast<u64>((static_cast<u128>(r) * b) % p);
    }
    o = r;
    return true;
}

static int roots_k3(u32 p, u32 rs[3]) {
    if (p % 7 != 1 && p % 7 != 6) return 0;
    auto pm = [&](u64 b, u64 e) {
        u64 r = 1;
        b %= p;
        while (e) {
            if (e & 1) r = r * b % p;
            b = b * b % p;
            e >>= 1;
        }
        return r;
    };
    if (p % 7 == 1) {
        for (u64 a = 2; a < p; ++a) {
            u64 z = pm(a, (p - 1) / 7);
            if (z != 1) {
                u64 z2 = z * z % p, z3 = z2 * z % p, z4 = z3 * z % p;
                u64 z5 = z4 * z % p, z6 = z5 * z % p;
                rs[0] = static_cast<u32>((z + z6) % p);
                rs[1] = static_cast<u32>((z2 + z5) % p);
                rs[2] = static_cast<u32>((z3 + z4) % p);
                return 3;
            }
        }
        return 0;
    }
    u64 d = 2;
    while (pm(d, (p - 1) >> 1) != p - 1) ++d;
    auto m2 = [&](std::pair<u64, u64> x, std::pair<u64, u64> y) {
        return std::pair<u64, u64>{
            (x.first * y.first + x.second * y.second % p * d) % p,
            (x.first * y.second + x.second * y.first) % p
        };
    };
    auto p2 = [&](std::pair<u64, u64> b, u128 e) {
        std::pair<u64, u64> r{1, 0};
        while (e) {
            if (e & 1) r = m2(r, b);
            b = m2(b, b);
            e >>= 1;
        }
        return r;
    };
    for (u64 b = 1; b < p; ++b) {
        auto z = p2({1, b}, (static_cast<u128>(p) * p - 1) / 7);
        if (z.first == 1 && z.second == 0) continue;
        auto z2 = m2(z, z), z3 = m2(z2, z);
        rs[0] = static_cast<u32>((2 * z.first) % p);
        rs[1] = static_cast<u32>((2 * z2.first) % p);
        rs[2] = static_cast<u32>((2 * z3.first) % p);
        return 3;
    }
    return 0;
}

static void lll6_emb(i64 Bi[6][6], bool mink) {
    static constexpr long double PI = 3.14159265358979323846264338327950288L;
    const long double w_roots[3] = {
        2.0L * std::cos(2.0L * PI * 1.0L / 7.0L),
        2.0L * std::cos(2.0L * PI * 2.0L / 7.0L),
        2.0L * std::cos(2.0L * PI * 3.0L / 7.0L),
    };
    long double E[6][6], Bs[6][6], mu[6][6], Bn[6];
    auto embed = [&](const i64 v[6], long double o[6]) {
        if (!mink) {
            for (int i = 0; i < 6; ++i) o[i] = static_cast<long double>(v[i]);
            return;
        }
        for (int off = 0; off < 2; ++off) {
            const long double c0 = static_cast<long double>(v[off * 3 + 0]);
            const long double c1 = static_cast<long double>(v[off * 3 + 1]);
            const long double c2 = static_cast<long double>(v[off * 3 + 2]);
            for (int k = 0; k < 3; ++k) {
                const long double w = w_roots[k];
                o[off * 3 + k] = c0 + c1 * w + c2 * w * w;
            }
        }
    };
    auto gs = [&]() {
        for (int i = 0; i < 6; ++i) {
            embed(Bi[i], E[i]);
            for (int c = 0; c < 6; ++c) Bs[i][c] = E[i][c];
            for (int j = 0; j < i; ++j) {
                long double dp = 0.0L;
                for (int c = 0; c < 6; ++c) dp += E[i][c] * Bs[j][c];
                mu[i][j] = (Bn[j] > 1e-18L) ? (dp / Bn[j]) : 0.0L;
                for (int c = 0; c < 6; ++c) Bs[i][c] -= mu[i][j] * Bs[j][c];
            }
            long double n2 = 0.0L;
            for (int c = 0; c < 6; ++c) n2 += Bs[i][c] * Bs[i][c];
            Bn[i] = n2;
        }
    };
    gs();
    int k = 1, it = 0;
    while (k < 6 && it++ < 256) {
        for (int j = k - 1; j >= 0; --j) {
            if (std::fabs(mu[k][j]) > 0.5L && std::fabs(mu[k][j]) <= 1e12L) {
                const i64 q = static_cast<i64>(std::llround(mu[k][j]));
                if (q) {
                    for (int c = 0; c < 6; ++c) Bi[k][c] -= q * Bi[j][c];
                    gs();
                }
            }
        }
        if (Bn[k] >= (0.99L - mu[k][k - 1] * mu[k][k - 1]) * Bn[k - 1]) {
            ++k;
        } else {
            for (int c = 0; c < 6; ++c) std::swap(Bi[k][c], Bi[k - 1][c]);
            gs();
            k = (k > 1) ? (k - 1) : 1;
        }
    }
}

// Build special-Q lattice V (6x6, |det(V)| = q) for ideal (q, w - wq, a - rq*b).
// Runs exact Euclidean pre-LLL (avoids float cancellation) followed by K_{3,7} Minkowski-embedding LLL.
static bool build_sq_V_minkowski(u64 q, u64 wq, u64 rq, i64 V[36]) {
    if (q == 0 || q > (1ULL << 62)) return false;
    const u64 w2 = static_cast<u64>((static_cast<u128>(wq) * wq) % q);
    auto nm = [&](u64 x) -> i64 { return x ? static_cast<i64>(q) - static_cast<i64>(x) : 0LL; };
    i64 Bi[6][6] = {};
    Bi[0][0] = static_cast<i64>(q);
    Bi[1][0] = nm(wq); Bi[1][1] = 1;
    Bi[2][0] = nm(w2); Bi[2][2] = 1;
    Bi[3][0] = static_cast<i64>(rq); Bi[3][3] = 1;
    Bi[4][0] = static_cast<i64>((static_cast<u128>(rq) * wq) % q); Bi[4][4] = 1;
    Bi[5][0] = static_cast<i64>((static_cast<u128>(rq) * w2) % q); Bi[5][5] = 1;
    lll6_emb(Bi, false);
    lll6_emb(Bi, true);
    for (int i = 0; i < 6; ++i) {
        for (int c = 0; c < 6; ++c) V[i * 6 + c] = Bi[i][c];
    }
    return true;
}

static bool test_minkowski_lll(const char* k_str) {
    mpz_t Km;
    mpz_init_set_str(Km, k_str, 10);
    // Use first split prime q >= 2^20 + 1 with K_3 root and sqrt(K) mod q.
    u64 q = 0, rq = 0, wq = 0;
    for (u64 cand = (1ULL << 20) + 1ULL; cand < (1ULL << 21); cand += 2ULL) {
        if (cand % 7ULL != 1ULL && cand % 7ULL != 6ULL) continue;
        bool prime = true;
        for (u64 d = 3ULL; d * d <= cand; d += 2ULL) {
            if (cand % d == 0ULL) { prime = false; break; }
        }
        if (!prime) continue;
        const u64 kp = mpz_fdiv_ui(Km, cand);
        if (!kp || !sqrt_mod_p(kp, cand, rq)) continue;
        u32 ws[3];
        if (roots_k3(static_cast<u32>(cand), ws) != 3) continue;
        q = cand;
        wq = ws[0];
        break;
    }
    mpz_clear(Km);
    if (!q) return false;

    i64 V[36];
    if (!build_sq_V_minkowski(q, wq, rq, V)) return false;

    // Verify all 6 rows satisfy a(wq) - rq*b(wq) == 0 (mod q) and are unimodular (|det(V)| == q mod M).
    const u64 w2 = static_cast<u64>((static_cast<u128>(wq) * wq) % q);
    auto mm_q = [&](i64 x) -> u64 {
        i64 r = x % static_cast<i64>(q);
        return static_cast<u64>(r < 0 ? r + static_cast<i64>(q) : r);
    };
    for (int j = 0; j < 6; ++j) {
        u64 aw = (mm_q(V[j * 6 + 0]) + static_cast<u64>((static_cast<u128>(mm_q(V[j * 6 + 1])) * wq) % q) +
                  static_cast<u64>((static_cast<u128>(mm_q(V[j * 6 + 2])) * w2) % q)) % q;
        u64 bw = (mm_q(V[j * 6 + 3]) + static_cast<u64>((static_cast<u128>(mm_q(V[j * 6 + 4])) * wq) % q) +
                  static_cast<u64>((static_cast<u128>(mm_q(V[j * 6 + 5])) * w2) % q)) % q;
        u64 rb = static_cast<u64>((static_cast<u128>(rq) * bw) % q);
        if (aw != rb) return false;
    }
    static constexpr u64 MOD = 1000000007ULL;
    u64 A[6][6];
    for (int i = 0; i < 6; ++i) {
        for (int c = 0; c < 6; ++c) {
            i64 r = V[i * 6 + c] % static_cast<i64>(MOD);
            A[i][c] = static_cast<u64>(r < 0 ? r + static_cast<i64>(MOD) : r);
        }
    }
    auto pm = [&](u64 b, u64 e) -> u64 {
        u64 r = 1;
        while (e) { if (e & 1) r = r * b % MOD; b = b * b % MOD; e >>= 1; }
        return r;
    };
    u64 det = 1, sign = 1;
    for (int i = 0; i < 6; ++i) {
        int piv = i;
        while (piv < 6 && A[piv][i] == 0) ++piv;
        if (piv == 6) return false;
        if (piv != i) {
            for (int c = i; c < 6; ++c) std::swap(A[i][c], A[piv][c]);
            sign = MOD - sign;
        }
        const u64 pv = A[i][i];
        det = det * pv % MOD;
        const u64 ip = pm(pv, MOD - 2);
        for (int r = i + 1; r < 6; ++r) {
            if (!A[r][i]) continue;
            const u64 f = A[r][i] * ip % MOD;
            for (int c = i; c < 6; ++c) {
                const u64 sub = f * A[i][c] % MOD;
                A[r][c] = A[r][c] >= sub ? A[r][c] - sub : A[r][c] + MOD - sub;
            }
        }
    }
    det = det * sign % MOD;
    const u64 qm = q % MOD;
    return (det == qm) || (det == (MOD - qm) % MOD);
}

static int run_selftest(const char* k_str) {
    mpz_t Km;
    mpz_init_set_str(Km, k_str, 10);
    auto ps = sieve_primes(65536u);
    std::vector<GaussIdeal> gs;
    std::vector<SmallIdeal> rf;
    for (u32 p : ps) {
        if (p < 4097u || (p % 7 != 1 && p % 7 != 6)) continue;
        u64 kp = mpz_fdiv_ui(Km, p), rp = 0;
        if (!kp || !sqrt_mod_p(kp, p, rp)) continue;
        u32 ws[3];
        if (roots_k3(p, ws) != 3) continue;
        u32 l = static_cast<u32>(std::max(1, static_cast<int>(lround(std::log2(static_cast<double>(p))))));
        for (int wi = 0; wi < 3; ++wi) {
            u32 s0a = (p * 13u + ws[wi] * 7u) % p;
            u32 s1 = (p * 29u + static_cast<u32>(rp)) % p;
            u32 s2 = (p * 3u + 17u) % p, s3 = (p * 11u + 5u) % p, s4 = (p * 19u + 2u) % p;
            u32 s0_vals[2] = {s0a, s0a ? (p - s0a) : 0u};
            for (u32 s0 : s0_vals) {
                GaussIdeal g{};
                g.ell = static_cast<i32>(p);
                g.s0 = static_cast<i32>(s0);
                g.s1 = static_cast<i32>(s1);
                g.s2 = static_cast<i32>(s2);
                g.s3 = static_cast<i32>(s3);
                g.s4 = static_cast<i32>(s4);
                g.lg = static_cast<i32>(l);
                g.recip = static_cast<i32>((1ULL << 32) / p);
                gauss2d(p, s0, g.u0, g.u1, g.v0, g.v1);
                const double det = static_cast<double>(g.u0) * g.v1 - static_cast<double>(g.u1) * g.v0;
                g.inv_det = static_cast<float>(1.0 / det);
                g.ra_f = std::ceil((std::fabs(static_cast<float>(g.v1)) + std::fabs(static_cast<float>(g.v0))) *
                                   32.f * std::fabs(g.inv_det) + 1.f);
                g.rb_f = std::ceil((std::fabs(static_cast<float>(g.u1)) + std::fabs(static_cast<float>(g.u0))) *
                                   32.f * std::fabs(g.inv_det) + 1.f);
                gs.push_back(g);
                rf.push_back({p, {s0, s1, s2, s3, s4}, l, static_cast<u32>((1ULL << 32) / p)});
            }
        }
    }
    mpz_clear(Km);

    const u32 n_sm = static_cast<u32>(gs.size());
    GaussIdeal* d_gs = nullptr;
    SmallIdeal* d_rf = nullptr;
    u32* d_arr = nullptr;
    u64 *d_h1 = nullptr, *d_h2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_gs, static_cast<size_t>(n_sm) * sizeof(GaussIdeal)));
    CUDA_CHECK(cudaMalloc(&d_rf, static_cast<size_t>(n_sm) * sizeof(SmallIdeal)));
    CUDA_CHECK(cudaMalloc(&d_arr, 16777216u));
    CUDA_CHECK(cudaMalloc(&d_h1, sizeof(u64)));
    CUDA_CHECK(cudaMalloc(&d_h2, sizeof(u64)));
    CUDA_CHECK(cudaMemcpy(d_gs, gs.data(), static_cast<size_t>(n_sm) * sizeof(GaussIdeal), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rf, rf.data(), static_cast<size_t>(n_sm) * sizeof(SmallIdeal), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_arr, 0, 16777216u));
    CUDA_CHECK(cudaMemset(d_h1, 0, sizeof(u64)));
    CUDA_CHECK(cudaMemset(d_h2, 0, sizeof(u64)));
    k_ref_l2<<<(n_sm * 64u + 255u) / 256u, 256u>>>(d_rf, n_sm, 1, 2, d_h1);
    CUDA_CHECK(cudaGetLastError());
    k_small_gauss_l2<<<(n_sm * 64u + 255u) / 256u, 256u>>>(d_gs, n_sm, 1, 2, d_arr, d_h2);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    u64 h1 = 0, h2 = 0;
    CUDA_CHECK(cudaMemcpy(&h1, d_h1, sizeof(u64), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h2, d_h2, sizeof(u64), cudaMemcpyDeviceToHost));
    cudaFree(d_gs); cudaFree(d_rf); cudaFree(d_arr); cudaFree(d_h1); cudaFree(d_h2);

    // Verify k_proj + k_lll_b32 (including A[0]==0 skip) and k_apply_u16_64k_smem.
    const i64 V_id[36] = {
        38, -11, 17, 29, -13, 19,
       -14,  31, -9, 11,  37,-15,
        21,  15, 33,-17,  12, 27,
       -19,  23,-12, 35,  14,-21,
        13, -27, 22, 16, -29, 18,
        25,   8,-31,-13,  21, 33
    };
    const u32 n_proj_test = 2u;
    RawIdeal h_raw[2] = {{65537u, 100u, 200u, 16u}, {65537u, 1u, 1u, 16u}};
    RawIdeal* d_raw = nullptr;
    ProjIdeal* d_proj = nullptr;
    BasisH* d_bas = nullptr;
    u32* d_fail = nullptr;
    CUDA_CHECK(cudaMalloc(&d_raw, n_proj_test * sizeof(RawIdeal)));
    CUDA_CHECK(cudaMalloc(&d_proj, n_proj_test * sizeof(ProjIdeal)));
    CUDA_CHECK(cudaMalloc(&d_bas, n_proj_test * sizeof(BasisH)));
    CUDA_CHECK(cudaMalloc(&d_fail, sizeof(u32)));
    CUDA_CHECK(cudaMemcpy(d_raw, h_raw, n_proj_test * sizeof(RawIdeal), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpyToSymbol(c_V, V_id, 36 * sizeof(i64)));
    CUDA_CHECK(cudaMemset(d_fail, 0, sizeof(u32)));
    k_proj<<<1, 32>>>(d_raw, n_proj_test, d_proj);
    CUDA_CHECK(cudaGetLastError());
    k_lll_b32<<<1, 32>>>(d_proj, n_proj_test, d_bas, d_fail, nullptr);
    CUDA_CHECK(cudaGetLastError());
    k_lll_smem<<<1, 64>>>(d_proj, n_proj_test, d_bas, d_fail, nullptr, nullptr, 0u);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    BasisH h_bas[2];
    CUDA_CHECK(cudaMemcpy(h_bas, d_bas, n_proj_test * sizeof(BasisH), cudaMemcpyDeviceToHost));
    cudaFree(d_raw); cudaFree(d_proj); cudaFree(d_bas); cudaFree(d_fail);
    const bool lll_ok = (h_bas[0].ok == 1);

    u16 h_u16[16];
    for (u32 i = 0; i < 16u; ++i) h_u16[i] = 42u;
    u16* d_u16 = nullptr;
    u32 *d_cnt = nullptr, *d_sc = nullptr;
    const u32 h_cnt = 16u;
    CUDA_CHECK(cudaMalloc(&d_u16, 16u * sizeof(u16)));
    CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_sc, sizeof(u32)));
    CUDA_CHECK(cudaMemcpy(d_u16, h_u16, 16u * sizeof(u16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cnt, &h_cnt, sizeof(u32), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_sc, 0, sizeof(u32)));
    CUDA_CHECK(cudaFuncSetAttribute(k_apply_u16_64k_smem, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CUDA_CHECK(cudaFuncSetAttribute(k_apply_u16_64k_smem_emit, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CUDA_CHECK(cudaFuncSetAttribute(k_apply_u32_64k_smem_emit, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    k_apply_u16_64k_smem<<<1, 256, 65536>>>(d_u16, d_cnt, 16u, 1u, 20u, 250u, d_sc);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    u32 smem_hits = 0;
    CUDA_CHECK(cudaMemcpy(&smem_hits, d_sc, sizeof(u32), cudaMemcpyDeviceToHost));
    cudaFree(d_u16); cudaFree(d_cnt); cudaFree(d_sc);

    // Verify MODE==3 single-pass k_apply_u32_64k_smem_emit (16x (lg=20 | pos=42) saturates >= 250 -> 1 hit at x5=3).
    u32 h_u32[16];
    for (u32 i = 0; i < 16u; ++i) h_u32[i] = (20u << 16) | 42u;
    u32 *d_u32 = nullptr, *d_cnt3 = nullptr, *d_ocnt3 = nullptr;
    u64* d_oidx3 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_u32, 16u * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_cnt3, sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_ocnt3, sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_oidx3, 4u * sizeof(u64)));
    CUDA_CHECK(cudaMemcpy(d_u32, h_u32, 16u * sizeof(u32), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cnt3, &h_cnt, sizeof(u32), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_ocnt3, 0, sizeof(u32)));
    k_apply_u32_64k_smem_emit<<<1, 256, 65536>>>(d_u32, d_cnt3, 16u, 1u, 3u, 250u, d_oidx3, d_ocnt3, 4u);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    u32 emit3_cnt = 0;
    u64 emit3_idx = 0;
    CUDA_CHECK(cudaMemcpy(&emit3_cnt, d_ocnt3, sizeof(u32), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&emit3_idx, d_oidx3, sizeof(u64), cudaMemcpyDeviceToHost));
    cudaFree(d_u32); cudaFree(d_cnt3); cudaFree(d_ocnt3); cudaFree(d_oidx3);
    const bool emit3_ok = (emit3_cnt == 1u) && (emit3_idx == ((3ULL << 30) | 42ULL));

    // Verify odd-only bitset sieve_primes edge cases.
    const bool sp_ok = sieve_primes(0u).empty() && sieve_primes(1u).empty() &&
                       sieve_primes(2u).size() == 1u && sieve_primes(3u).size() == 2u &&
                       sieve_primes(25u).size() == 9u && sieve_primes(1000u).size() == 168u;

    const bool mink_ok = test_minkowski_lll(k_str);

    // 16 * 20 saturates at 255 (>= 250) on byte 42 ONLY -> exactly 1 u32 word hit, zero bleed to byte 43.
    if (h1 != h2 || h1 == 0 || smem_hits != 1u || !emit3_ok || !sp_ok || !mink_ok || !lll_ok) {
        std::fprintf(stderr, "[FAIL] sieve6d_h32_159 selftest: gauss=%llu/%llu smem_hits=%u emit3=%d sp=%d mink_lll=%d lll_smem=%d\n",
                     static_cast<unsigned long long>(h1), static_cast<unsigned long long>(h2),
                     smem_hits, emit3_ok ? 1 : 0, sp_ok ? 1 : 0, mink_ok ? 1 : 0, lll_ok ? 1 : 0);
        return 1;
    }
    std::printf("[PASS] sieve6d_h32_159 selftest: small_gauss_l2 %llu == %llu (%u ideals), apply64k_smem sat=1, emit3=ok, sp=ok, mink_lll=ok, lll_smem=ok\n",
                static_cast<unsigned long long>(h1), static_cast<unsigned long long>(h2), n_sm);
    return 0;
}

static void print_usage(const char* argv0) {
    std::printf("Usage: %s [--d14|--base] [--selftest] [--bg N] [--lo-p N] [--big-hi N] "
                "[--med-hi N] [--big-tpb N] [--half] [--lll-d64] "
                "[--dump-cands PATH] [--q-ell Q] [--x5-lo X] [--emit-lg L] [--emit-tg T] [--max-cands M]\n", argv0);
}

static bool find_split_special_q(const char* k_str, u64 q_min, u64& q_out, u64& wq_out, u64& rq_out) {
    if (q_min >= (1ULL << 32)) return false;
    mpz_t Km;
    mpz_init_set_str(Km, k_str, 10);
    if (q_min < 29u) q_min = 29u;
    if ((q_min & 1ULL) == 0ULL) ++q_min;
    const u64 q_end = std::min<u64>((1ULL << 32) - 1ULL, q_min + 200000ULL);
    for (u64 cand = q_min; cand < q_end; cand += 2ULL) {
        if (cand % 7ULL != 1ULL && cand % 7ULL != 6ULL) continue;
        bool prime = true;
        for (u64 d = 3ULL; d * d <= cand; d += 2ULL) {
            if (cand % d == 0ULL) { prime = false; break; }
        }
        if (!prime) continue;
        const u64 kp = mpz_fdiv_ui(Km, cand);
        if (!kp || !sqrt_mod_p(kp, cand, rq_out)) continue;
        u32 ws[3];
        if (roots_k3(static_cast<u32>(cand), ws) != 3) continue;
        q_out = cand;
        wq_out = ws[0];
        mpz_clear(Km);
        return true;
    }
    mpz_clear(Km);
    return false;
}

static bool parse_u64_arg(const char* s, u64& out) {
    if (!s || !*s) return false;
    for (const char* p = s; *p; ++p) if (*p < '0' || *p > '9') return false;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (!end || *end != '\0') return false;
    out = static_cast<u64>(v);
    return true;
}

static u64 ab_gcd6_i64(const i64 ab[6]) {
    u64 g = 0u;
    for (int i = 0; i < 6; ++i) {
        u64 v = (ab[i] < 0) ? (0ULL - static_cast<u64>(ab[i])) : static_cast<u64>(ab[i]);
        while (v != 0u) { u64 t = g % v; g = v; v = t; }
    }
    return g;
}

int main(int argc, char** argv) {
    bool use_d14 = true;
    bool selftest = false;
    bool half_mode = false;
    bool lll_d64 = false;
    std::string dump_cands_path;
    u64 req_q_ell = 0ULL;
    u32 x5_slice_lo = 0u;
    u32 emit_lg = 18u;
    u32 emit_tg = 36u;
    u32 max_cands = 4096u;
    u32 Bg = 268435456u;
    u32 lo_p = 65536u;
    u32 big_hi = 524288u;
    u32 med_hi = 1572864u;
    int big_tpb = 64;

    for (int i = 1; i < argc; ++i) {
        u64 tmp_u = 0ULL;
        if (std::strcmp(argv[i], "--d14") == 0) use_d14 = true;
        else if (std::strcmp(argv[i], "--base") == 0) use_d14 = false;
        else if (std::strcmp(argv[i], "--selftest") == 0) selftest = true;
        else if (std::strcmp(argv[i], "--half") == 0) half_mode = true;
        else if (std::strcmp(argv[i], "--lll-d64") == 0) lll_d64 = true;
        else if (std::strcmp(argv[i], "--dump-cands") == 0 && i + 1 < argc) dump_cands_path = argv[++i];
        else if (std::strcmp(argv[i], "--q-ell") == 0 && i + 1 < argc && parse_u64_arg(argv[i + 1], tmp_u)) { req_q_ell = tmp_u; ++i; }
        else if (std::strcmp(argv[i], "--x5-lo") == 0 && i + 1 < argc && parse_u64_arg(argv[i + 1], tmp_u) && tmp_u < 32u) { x5_slice_lo = static_cast<u32>(tmp_u); ++i; }
        else if (std::strcmp(argv[i], "--emit-lg") == 0 && i + 1 < argc && parse_u64_arg(argv[i + 1], tmp_u) && tmp_u <= 64u) { emit_lg = static_cast<u32>(tmp_u); ++i; }
        else if (std::strcmp(argv[i], "--emit-tg") == 0 && i + 1 < argc && parse_u64_arg(argv[i + 1], tmp_u) && tmp_u <= 255u) { emit_tg = static_cast<u32>(tmp_u); ++i; }
        else if (std::strcmp(argv[i], "--max-cands") == 0 && i + 1 < argc && parse_u64_arg(argv[i + 1], tmp_u) && tmp_u <= 16777216u) { max_cands = static_cast<u32>(tmp_u); ++i; }
        else if (std::strcmp(argv[i], "--bg") == 0 && i + 1 < argc && parse_u64_arg(argv[i + 1], tmp_u) && tmp_u < (1ULL << 30)) { Bg = static_cast<u32>(tmp_u); ++i; }
        else if (std::strcmp(argv[i], "--lo-p") == 0 && i + 1 < argc && parse_u64_arg(argv[i + 1], tmp_u) && tmp_u < (1ULL << 30)) { lo_p = static_cast<u32>(tmp_u); ++i; }
        else if (std::strcmp(argv[i], "--big-hi") == 0 && i + 1 < argc && parse_u64_arg(argv[i + 1], tmp_u) && tmp_u < (1ULL << 30)) { big_hi = static_cast<u32>(tmp_u); ++i; }
        else if (std::strcmp(argv[i], "--med-hi") == 0 && i + 1 < argc && parse_u64_arg(argv[i + 1], tmp_u) && tmp_u < (1ULL << 30)) { med_hi = static_cast<u32>(tmp_u); ++i; }
        else if (std::strcmp(argv[i], "--big-tpb") == 0 && i + 1 < argc && parse_u64_arg(argv[i + 1], tmp_u) && tmp_u <= 256u) { big_tpb = static_cast<int>(tmp_u); ++i; }
        else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown/invalid option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (Bg < 100u || Bg >= (1u << 30) || lo_p >= Bg || big_tpb <= 0 || big_tpb > 256 ||
        x5_slice_lo >= 32u || emit_lg == 0u || emit_lg > 64u || emit_tg == 0u || emit_tg > 255u ||
        max_cands == 0u || max_cands > 16777216u || req_q_ell >= (1ULL << 32)) {
        std::fprintf(stderr, "ERROR: invalid CLI parameters\n");
        return 1;
    }

    const char* k_str = use_d14 ? K_D14_STR : K_BASE_STR;
    if (selftest) return run_selftest(k_str);

    mpz_t Km;
    mpz_init_set_str(Km, k_str, 10);
    auto ps = sieve_primes(Bg);
    std::vector<RawIdeal> big, med, lg;
    for (u32 p : ps) {
        if (p <= lo_p || (p % 7 != 1 && p % 7 != 6)) continue;
        u64 kp = mpz_fdiv_ui(Km, p), rp = 0;
        if (!kp || !sqrt_mod_p(kp, p, rp)) continue;
        u32 ws[3];
        if (roots_k3(p, ws) != 3) continue;
        u32 l = static_cast<u32>(std::max(1, static_cast<int>(lround(std::log2(static_cast<double>(p))))));
        for (int wi = 0; wi < 3; ++wi) {
            RawIdeal r1{p, ws[wi], static_cast<u32>(rp), l};
            RawIdeal r2{p, ws[wi], static_cast<u32>(p - rp), l};
            if (p <= big_hi) { big.push_back(r1); big.push_back(r2); }
            else if (p <= med_hi) { med.push_back(r1); med.push_back(r2); }
            else { lg.push_back(r1); lg.push_back(r2); }
        }
    }
    mpz_clear(Km);

    const u32 n_ch = (Bg >= 200000000u) ? 8u : 6u;
    auto rr = [&](std::vector<RawIdeal>& v) {
        std::vector<RawIdeal> o;
        o.reserve(v.size());
        for (u32 r = 0; r < n_ch; ++r) {
            for (size_t i = r; i < v.size(); i += n_ch) o.push_back(v[i]);
        }
        v.swap(o);
    };
    rr(big); rr(med); rr(lg);

    i64 V[36];
    u64 q_ell = 0ULL, wq = 0ULL, rq = 0ULL;
    if (!dump_cands_path.empty()) {
        const u64 q_start = req_q_ell ? req_q_ell : ((1ULL << 20) + 1ULL);
        if (!find_split_special_q(k_str, q_start, q_ell, wq, rq)) {
            std::fprintf(stderr, "ERROR: no split special-Q prime found near %llu\n",
                         static_cast<unsigned long long>(q_start));
            return 1;
        }
        if (req_q_ell && q_ell != req_q_ell) {
            std::fprintf(stderr, "ERROR: requested --q-ell %llu is not a valid split K_{3,7}+sqrt(K) prime\n",
                         static_cast<unsigned long long>(req_q_ell));
            return 1;
        }
        if (!build_sq_V_minkowski(q_ell, wq, rq, V)) {
            std::fprintf(stderr, "ERROR: build_sq_V_minkowski failed for q=%llu\n",
                         static_cast<unsigned long long>(q_ell));
            return 1;
        }
        std::printf("  [SQ] live Minkowski basis: q_ell=%llu wq=%llu rq=%llu x5=[%u,%u)\n",
                    static_cast<unsigned long long>(q_ell),
                    static_cast<unsigned long long>(wq),
                    static_cast<unsigned long long>(rq),
                    x5_slice_lo, x5_slice_lo + 1u);
    } else {
        const i64 V_bench[36] = {
            38, -11, 17, 29, -13, 19,
           -14,  31, -9, 11,  37,-15,
            21,  15, 33,-17,  12, 27,
           -19,  23,-12, 35,  14,-21,
            13, -27, 22, 16, -29, 18,
            25,   8,-31,-13,  21, 33
        };
        std::memcpy(V, V_bench, sizeof(V));
    }
    const u32 nb_i = static_cast<u32>(big.size());
    const u32 nm = static_cast<u32>(med.size());
    const u32 nl = static_cast<u32>(lg.size());
    const u32 n_slices = half_mode ? 2u : 1u;
    const u32 nb = half_mode ? 16384u : 32768u;
    const u32 cap = 98304u; // half: 6.44 GB, full: 12.88 GB

    RawIdeal *drb = nullptr, *drm = nullptr, *drl = nullptr;
    ProjIdeal *dpb = nullptr, *dpm = nullptr, *dpl = nullptr;
    BasisH *dbb = nullptr, *dbm = nullptr, *dbl = nullptr;
    u32 *df = nullptr, *dbkt = nullptr, *dbc = nullptr, *dov = nullptr, *dsk = nullptr, *dsc = nullptr;
    CUDA_CHECK(cudaMalloc(&drb, std::max(1u, nb_i) * sizeof(RawIdeal)));
    CUDA_CHECK(cudaMalloc(&drm, std::max(1u, nm) * sizeof(RawIdeal)));
    CUDA_CHECK(cudaMalloc(&drl, std::max(1u, nl) * sizeof(RawIdeal)));
    CUDA_CHECK(cudaMalloc(&dpb, std::max(1u, nb_i) * sizeof(ProjIdeal)));
    CUDA_CHECK(cudaMalloc(&dpm, std::max(1u, nm) * sizeof(ProjIdeal)));
    CUDA_CHECK(cudaMalloc(&dpl, std::max(1u, nl) * sizeof(ProjIdeal)));
    CUDA_CHECK(cudaMalloc(&dbb, std::max(1u, nb_i) * sizeof(BasisH)));
    CUDA_CHECK(cudaMalloc(&dbm, std::max(1u, nm) * sizeof(BasisH)));
    CUDA_CHECK(cudaMalloc(&dbl, std::max(1u, nl) * sizeof(BasisH)));
    CUDA_CHECK(cudaMalloc(&df, sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&dov, sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&dsk, sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&dsc, sizeof(u32)));
    if (dump_cands_path.empty()) {
        CUDA_CHECK(cudaMalloc(&dbkt, static_cast<size_t>(nb) * cap * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&dbc, static_cast<size_t>(nb) * sizeof(u32)));
    }
    CUDA_CHECK(cudaMemset(df, 0, sizeof(u32)));
    if (nb_i) CUDA_CHECK(cudaMemcpy(drb, big.data(), nb_i * sizeof(RawIdeal), cudaMemcpyHostToDevice));
    if (nm) CUDA_CHECK(cudaMemcpy(drm, med.data(), nm * sizeof(RawIdeal), cudaMemcpyHostToDevice));
    if (nl) CUDA_CHECK(cudaMemcpy(drl, lg.data(), nl * sizeof(RawIdeal), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpyToSymbol(c_V, V, 36 * sizeof(i64)));
    if (nb_i) { k_proj<<<(nb_i + 255u) / 256u, 256u>>>(drb, nb_i, dpb); CUDA_CHECK(cudaGetLastError()); }
    if (nm) { k_proj<<<(nm + 255u) / 256u, 256u>>>(drm, nm, dpm); CUDA_CHECK(cudaGetLastError()); }
    if (nl) { k_proj<<<(nl + 255u) / 256u, 256u>>>(drl, nl, dpl); CUDA_CHECK(cudaGetLastError()); }
    cudaEvent_t lll_e0, lll_e1;
    CUDA_CHECK(cudaEventCreate(&lll_e0));
    CUDA_CHECK(cudaEventCreate(&lll_e1));
    const u32 retry_cap = 65536u;
    u32 *d_retry_idx = nullptr, *d_retry_cnt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_retry_idx, retry_cap * sizeof(u32)));
    CUDA_CHECK(cudaMalloc(&d_retry_cnt, sizeof(u32)));
    u32 tot_retried = 0;

    CUDA_CHECK(cudaEventRecord(lll_e0));
    auto run_lll_tier = [&](const ProjIdeal* dp, u32 n, BasisH* db) {
        if (!n) return;
        if (lll_d64) {
            k_lll_b32<<<(n + 31u) / 32u, 32u>>>(dp, n, db, df, nullptr);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        CUDA_CHECK(cudaMemset(d_retry_cnt, 0, sizeof(u32)));
        k_lll_smem<<<(n + 63u) / 64u, 64u>>>(dp, n, db, df, d_retry_idx, d_retry_cnt, retry_cap);
        CUDA_CHECK(cudaGetLastError());
        u32 rc = 0;
        CUDA_CHECK(cudaMemcpy(&rc, d_retry_cnt, sizeof(u32), cudaMemcpyDeviceToHost));
        if (rc) {
            const u32 n_run = std::min(rc, retry_cap);
            tot_retried += n_run;
            k_lll_b32<<<(n_run + 31u) / 32u, 32u>>>(dp, n_run, db, df, d_retry_idx);
            CUDA_CHECK(cudaGetLastError());
        }
    };
    run_lll_tier(dpb, nb_i, dbb);
    run_lll_tier(dpm, nm, dbm);
    run_lll_tier(dpl, nl, dbl);
    CUDA_CHECK(cudaEventRecord(lll_e1));
    CUDA_CHECK(cudaEventSynchronize(lll_e1));
    float lll_ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&lll_ms, lll_e0, lll_e1));
    cudaEventDestroy(lll_e0); cudaEventDestroy(lll_e1);
    cudaFree(d_retry_idx); cudaFree(d_retry_cnt);
    u32 lll_fail = 0;
    CUDA_CHECK(cudaMemcpy(&lll_fail, df, sizeof(u32), cudaMemcpyDeviceToHost));
    std::printf("  [LLL] %s (%u ideals): %.2f ms (retried_d64=%u, fail=%u)\n",
                lll_d64 ? "k_lll_b32(d64)" : "k_lll_smem(f32+d64)",
                nb_i + nm + nl, lll_ms, tot_retried, lll_fail);
    cudaFree(drb); cudaFree(drm); cudaFree(drl); drb = drm = drl = nullptr;
    cudaFree(dpb); cudaFree(dpm); cudaFree(dpl); dpb = dpm = dpl = nullptr;
    if (lll_fail) {
        std::printf("  [WARN] LLL skipped %u ideals (A[0]==0 or reduction overflow/bound)\n", lll_fail);
    }

    CUDA_CHECK(cudaFuncSetAttribute(k_apply_u16_64k_smem, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CUDA_CHECK(cudaFuncSetAttribute(k_apply_u16_64k_smem_emit, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    CUDA_CHECK(cudaFuncSetAttribute(k_apply_u32_64k_smem_emit, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    std::printf("=== H=32 3-TIER (%s) (%u, %u] big_hi=%u(%u) med_hi=%u(%u) lg(%u) big_tpb=%d ch=%u slices=%u ===\n",
                use_d14 ? "Mp2d14" : "BASE", lo_p, Bg, big_hi, nb_i, med_hi, nm, nl, big_tpb, n_ch, n_slices);

    u32 tot_ov = 0;
    auto run_pass = [&](const char* name, int wr) {
        float tb = 0.f, tm = 0.f, tl = 0.f;
        u32 ov = 0;
        u64 hits = 0;
        const u32 cb = (nb_i + n_ch - 1u) / n_ch;
        const u32 cm = (nm + n_ch - 1u) / n_ch;
        const u32 cl = (nl + n_ch - 1u) / n_ch;
        for (u32 sl = 0; sl < n_slices; ++sl) {
            const u32 x5_lo = half_mode ? (sl * 16u) : 0u;
            const u32 x5_hi = half_mode ? ((sl + 1u) * 16u) : 32u;
            for (u32 ch = 0; ch < n_ch; ++ch) {
                const u32 ob = ch * cb, lb = (ob < nb_i) ? std::min(cb, nb_i - ob) : 0u;
                const u32 om = ch * cm, lm = (om < nm) ? std::min(cm, nm - om) : 0u;
                const u32 ol = ch * cl, ll = (ol < nl) ? std::min(cl, nl - ol) : 0u;
                CUDA_CHECK(cudaMemset(dbc, 0, nb * sizeof(u32)));
                CUDA_CHECK(cudaMemset(dov, 0, sizeof(u32)));
                if (lb) {
                    CUDA_CHECK(cudaEventRecord(e0));
                    if (wr) k_big_cta<1><<<lb, big_tpb>>>(dbb + ob, lb, cap, x5_lo, x5_hi, dbkt, dbc, dov, dsk);
                    else k_big_cta<0><<<lb, big_tpb>>>(dbb + ob, lb, cap, x5_lo, x5_hi, dbkt, dbc, dov, dsk);
                    CUDA_CHECK(cudaGetLastError());
                    CUDA_CHECK(cudaEventRecord(e1));
                    CUDA_CHECK(cudaEventSynchronize(e1));
                    float t = 0.f;
                    CUDA_CHECK(cudaEventElapsedTime(&t, e0, e1));
                    tb += t;
                }
                if (lm) {
                    CUDA_CHECK(cudaEventRecord(e0));
                    if (wr) k_med_flat<1><<<(lm + 7u) / 8u, 256u>>>(dbm + om, lm, cap, x5_lo, x5_hi, dbkt, dbc, dov, dsk);
                    else k_med_flat<0><<<(lm + 7u) / 8u, 256u>>>(dbm + om, lm, cap, x5_lo, x5_hi, dbkt, dbc, dov, dsk);
                    CUDA_CHECK(cudaGetLastError());
                    CUDA_CHECK(cudaEventRecord(e1));
                    CUDA_CHECK(cudaEventSynchronize(e1));
                    float t = 0.f;
                    CUDA_CHECK(cudaEventElapsedTime(&t, e0, e1));
                    tm += t;
                }
                if (ll) {
                    CUDA_CHECK(cudaEventRecord(e0));
                    if (wr) k_lg<1><<<(ll + 255u) / 256u, 256u>>>(dbl + ol, ll, cap, x5_lo, x5_hi, dbkt, dbc, dov, dsk);
                    else k_lg<0><<<(ll + 255u) / 256u, 256u>>>(dbl + ol, ll, cap, x5_lo, x5_hi, dbkt, dbc, dov, dsk);
                    CUDA_CHECK(cudaGetLastError());
                    CUDA_CHECK(cudaEventRecord(e1));
                    CUDA_CHECK(cudaEventSynchronize(e1));
                    float t = 0.f;
                    CUDA_CHECK(cudaEventElapsedTime(&t, e0, e1));
                    tl += t;
                }
                if (wr) {
                    u32 lo = 0;
                    CUDA_CHECK(cudaMemcpy(&lo, dov, sizeof(u32), cudaMemcpyDeviceToHost));
                    ov += lo;
                    std::vector<u32> hc(nb);
                    CUDA_CHECK(cudaMemcpy(hc.data(), dbc, nb * sizeof(u32), cudaMemcpyDeviceToHost));
                    for (u32 x : hc) hits += x;
                }
            }
        }
        tot_ov += ov;
        const float tot = tb + tm + tl;
        std::printf("  %-14s: big=%6.1f + med=%6.1f + lg=%6.1f = %7.2f ms (%.2f Bp/s) hits=%.2fB ov=%u\n",
                    name, tb, tm, tl, tot, (tot > 0.f ? (static_cast<double>(TOT_H32) / (tot * 1e6)) : 0.0),
                    static_cast<double>(hits) / 1e9, ov);
    };

    if (dump_cands_path.empty()) {
        run_pass("NO_WRITE", 0);
        run_pass(half_mode ? "U32_HALF_16K" : "U32_32768", 1);
    }

    if (!dump_cands_path.empty()) {
        // Single-pass real-lg emission via MODE==3: 16384 buckets of 2^16 points per x5 plane,
        // pk = (lg << 16) | pos16 -> k_apply_u32_64k_smem_emit reads every bucket ONCE (16x fewer DRAM reads).
        double sum_inv_p = 0.0;
        for (const auto& r : big) sum_inv_p += 1.0 / static_cast<double>(r.ell);
        for (const auto& r : med) sum_inv_p += 1.0 / static_cast<double>(r.ell);
        for (const auto& r : lg) sum_inv_p += 1.0 / static_cast<double>(r.ell);
        const u32 nb_e = 16384u; // 2^30 / 2^16 buckets per x5 plane
        const u32 est_hits = static_cast<u32>(std::ceil(65536.0 * sum_inv_p * 1.45));
        const u32 cap_e = std::max<u32>(4096u, ((est_hits + 1023u) / 1024u) * 1024u);
        u32* dbkt_e = nullptr;
        u32 *dbc_e = nullptr, *d_out_cnt = nullptr;
        u64* d_out_idx = nullptr;
        CUDA_CHECK(cudaMalloc(&dbkt_e, static_cast<size_t>(nb_e) * cap_e * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&dbc_e, static_cast<size_t>(nb_e) * sizeof(u32)));
        CUDA_CHECK(cudaMalloc(&d_out_idx, static_cast<size_t>(max_cands) * sizeof(u64)));
        CUDA_CHECK(cudaMalloc(&d_out_cnt, sizeof(u32)));
        CUDA_CHECK(cudaMemset(dbc_e, 0, static_cast<size_t>(nb_e) * sizeof(u32)));
        CUDA_CHECK(cudaMemset(dov, 0, sizeof(u32)));
        CUDA_CHECK(cudaMemset(d_out_cnt, 0, sizeof(u32)));
        const u32 xlo = x5_slice_lo, xhi = x5_slice_lo + 1u;
        if (nb_i) { k_big_cta<3><<<nb_i, big_tpb>>>(dbb, nb_i, cap_e, xlo, xhi, dbkt_e, dbc_e, dov, dsk); CUDA_CHECK(cudaGetLastError()); }
        if (nm) { k_med_flat<3><<<(nm + 7u) / 8u, 256u>>>(dbm, nm, cap_e, xlo, xhi, dbkt_e, dbc_e, dov, dsk); CUDA_CHECK(cudaGetLastError()); }
        if (nl) { k_lg<3><<<(nl + 255u) / 256u, 256u>>>(dbl, nl, cap_e, xlo, xhi, dbkt_e, dbc_e, dov, dsk); CUDA_CHECK(cudaGetLastError()); }
        k_apply_u32_64k_smem_emit<<<nb_e, 256u, 65536u>>>(
            dbkt_e, dbc_e, cap_e, nb_e, xlo, emit_tg, d_out_idx, d_out_cnt, max_cands);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        u32 ov_e = 0u, n_emit_tot = 0u;
        CUDA_CHECK(cudaMemcpy(&ov_e, dov, sizeof(u32), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&n_emit_tot, d_out_cnt, sizeof(u32), cudaMemcpyDeviceToHost));
        const u32 n_copy = std::min(n_emit_tot, max_cands);
        std::vector<u64> h_idx(n_copy);
        if (n_copy) CUDA_CHECK(cudaMemcpy(h_idx.data(), d_out_idx, static_cast<size_t>(n_copy) * sizeof(u64), cudaMemcpyDeviceToHost));
        cudaFree(dbkt_e); cudaFree(dbc_e); cudaFree(d_out_idx); cudaFree(d_out_cnt);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(dbb); cudaFree(dbm); cudaFree(dbl);
        cudaFree(df); cudaFree(dov); cudaFree(dsk); cudaFree(dsc);
        if (dbkt) cudaFree(dbkt);
        if (dbc) cudaFree(dbc);
        if (ov_e) {
            std::fprintf(stderr, "ERROR: u32 real-lg emit overflowed (ov=%u, cap_e=%u, sum_inv_p=%.4f); refusing to write truncated %s\n",
                         ov_e, cap_e, sum_inv_p, dump_cands_path.c_str());
            return 1;
        }
        try {
            mnt6_ipc::CandHeader hdr{};
            hdr.poly_id = use_d14 ? mnt6_ipc::MNT6_POLY_MP2D14 : mnt6_ipc::MNT6_POLY_PHI8;
            hdr.q_ell = q_ell;
            hdr.wq = wq;
            hdr.rq = rq;
            for (int i = 0; i < 36; ++i) hdr.V[i] = V[i];
            std::vector<mnt6_ipc::CandRec> out_recs;
            out_recs.reserve(n_copy);
            for (u64 flat : h_idx) {
                mnt6_ipc::CandRec cr{};
                mnt6_ipc::decode_h32_ab(flat, V, cr.ab);
                if (ab_gcd6_i64(cr.ab) != 1ULL) continue;
                out_recs.push_back(cr);
            }
            mnt6_ipc::write_cand_file(dump_cands_path, hdr, out_recs);
            if (n_emit_tot > max_cands) {
                std::fprintf(stderr, "  [WARN] truncated emission: raw_hits=%u > max_cands=%u\n", n_emit_tot, max_cands);
            }
            std::printf("  [IPC] u32 real-lg emit (cap=%u sum_inv_p=%.3f tg=%u ov=0 raw_hits=%u) -> %zu primitive MNT6C159 cands in %s\n",
                        cap_e, sum_inv_p, emit_tg, n_emit_tot, out_recs.size(), dump_cands_path.c_str());
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "ERROR: IPC write failed: %s\n", ex.what());
            return 1;
        }
        return 0;
    }

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(dbb); cudaFree(dbm); cudaFree(dbl);
    cudaFree(df); cudaFree(dov); cudaFree(dsk); cudaFree(dsc);
    cudaFree(dbkt); cudaFree(dbc);
    return tot_ov ? 1 : 0;
}
