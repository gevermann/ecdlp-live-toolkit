// Clean-room MIT 15+1 WarpSpec + 4x32-bit PTX Crandall (2^125 - 9, 2^128 == 72)
// + 2x64-bit Pornin/BEEA modular inversion Pollard's rho engine for curve125 (ecdlp.live).
//
// Architecture adapted from gevermann/ECCp-131-solver (34.21 B/s on RTX 5090 @ 600 W):
//   - 16 warps/CTA (512 threads): 15 walker warps (5 symmetric 3-warp groups) + 1 dedicated
//     inverter warp overlapping inversion of bank (s^1) with EC stepping of bank (s&1).
//   - p = 2^125 - 9 fits in 4x32-bit (16 B = 1 single uint4 = 1 LDS.128 / STS.128)!
//   - Zero Montgomery reduction: 2^128 == 72 (mod p), so Crandall folding needs only 4x mad.u32.
//   - 100% SMEM-resident prefix buffer (B_BANK=6 -> B=12 walks/thread, 5 prefix slots/bank):
//       sh_rx[256] + sh_ry[256]  =  8 KiB
//       sh_pref[2][5][15][32]    = 75 KiB
//       sh_grp[2][5][32] + comm  = 10 KiB
//       Total                    = 93 KiB (<= 99 KiB dynamic SMEM on sm_80/sm_89/sm_120!)
//   - Exact 2-fold negation map (canonical even y) -> sqrt(2) collision speedup.
//
// Build: nvcc -O3 -std=c++17 -arch=sm_120 solvers/prime_mid/curve125_ws.cu -o curve125_ws
// Run:   ./curve125_ws all [steps] [blocks]

#include "curve125_dp.hpp"
#include <cuda_runtime.h>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

#define CUDA_CHECK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

// curve125: p = 2^125 - 9
//   p = 0x1fff_ffff_ffff_ffff_ffff_ffff_ffff_fff7
//   a = 0x1555_5555_5555_5555_5555_5553_4157_1e0f
//   b = 0x0f68_4bda_12f6_84bd_a130_8f79_f3c0_fd9b
//   n = 0x07fffffffffffffff86372349fbba0eb
//   G = (0x1555_5555_5555_5555_5555_5555_5556_2a79, 0x0b97_6324_a6df_18ef_4c6b_ca2f_9024_9a7e)
static constexpr uint32_t P0 = 0xfffffff7u;
static constexpr uint32_t P1 = 0xffffffffu;
static constexpr uint32_t P2 = 0xffffffffu;
static constexpr uint32_t P3 = 0x1fffffffu;
[[maybe_unused]] static constexpr uint64_t P_LO64 = 0xfffffffffffffff7ULL;
[[maybe_unused]] static constexpr uint64_t P_HI64 = 0x1fffffffffffffffULL;

// Opt-in tuning knobs (defaults keep strict parity & baseline uint4 layout):
//   -DC125_GUARD=0 : production-only error-accepting hot loop (ePrint 2009/389; skips dx_zero branch bump,
//                    still substitutes dx=1 so batch inversion is uncorrupted; incompatible with selftest/dptest
//                    if a seeded table entry has (hrx[k].x & 255) == k)
//   -DC125_V8=1    : L1::no_allocate + createpolicy L2::evict_last streaming global hints for sm_80/sm_89/sm_120
#ifndef C125_GUARD
#define C125_GUARD 1
#endif
#ifndef C125_V8
#define C125_V8 0
#endif

#if defined(__CUDA_ARCH__) && C125_V8
__device__ __forceinline__ uint4 c125_load_u4(const uint4* ptr) {
    uint4 r;
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr), "l"(policy)
                 : "memory");
    return r;
}
__device__ __forceinline__ void c125_store_u4(uint4* ptr, uint4 v) {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy)
                 : "memory");
}
#else
__device__ __forceinline__ uint4 c125_load_u4(const uint4* ptr) { return *ptr; }
__device__ __forceinline__ void c125_store_u4(uint4* ptr, uint4 v) { *ptr = v; }
#endif

static constexpr uint32_t WS_W_WALK = 15u;
static constexpr uint32_t WS_N_GRP  = 5u;
static constexpr uint32_t WS_THREADS = 512u; // 15 walk warps + 1 inverter warp
static constexpr uint32_t B_BANK = 6u;       // 6 walks/bank => B=12 walks/thread
static constexpr uint32_t SH_PREF = B_BANK - 1u; // 5 slots/bank (100% SMEM-resident!)
static constexpr uint32_t TAB_SZ = 256u;

struct alignas(16) fe125 {
    uint32_t v[4];
};

__device__ __host__ __forceinline__ fe125 u4_to_fe(uint4 x) {
    return {{x.x, x.y, x.z, x.w}};
}
__device__ __host__ __forceinline__ uint4 fe_to_u4(fe125 x) {
    return make_uint4(x.v[0], x.v[1], x.v[2], x.v[3]);
}
__device__ __host__ __forceinline__ bool fe_is_zero(fe125 a) {
    return (a.v[0] | a.v[1] | a.v[2] | a.v[3]) == 0u;
}
__device__ __host__ __forceinline__ bool fe_eq(fe125 a, fe125 b) {
    return a.v[0] == b.v[0] && a.v[1] == b.v[1] && a.v[2] == b.v[2] && a.v[3] == b.v[3];
}
__device__ __host__ __forceinline__ bool fe_ge_p(fe125 a) {
    if (a.v[3] != P3) return a.v[3] > P3;
    if (a.v[2] != P2) return a.v[2] > P2;
    if (a.v[1] != P1) return a.v[1] > P1;
    return a.v[0] >= P0;
}

__device__ __host__ __forceinline__ fe125 sub_p(fe125 a) {
#if defined(__CUDA_ARCH__)
    fe125 r;
    asm("sub.cc.u32  %0, %4, %8;\n\t"
        "subc.cc.u32 %1, %5, %9;\n\t"
        "subc.cc.u32 %2, %6, %10;\n\t"
        "subc.u32    %3, %7, %11;"
        : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3])
        : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]),
          "r"(P0), "r"(P1), "r"(P2), "r"(P3));
    return r;
#else
    unsigned __int128 av = (static_cast<unsigned __int128>(a.v[3]) << 96) |
                           (static_cast<unsigned __int128>(a.v[2]) << 64) |
                           (static_cast<unsigned __int128>(a.v[1]) << 32) | a.v[0];
    unsigned __int128 pv = (static_cast<unsigned __int128>(P_HI64) << 64) | P_LO64;
    unsigned __int128 rv = av - pv;
    return {{uint32_t(rv), uint32_t(rv >> 32), uint32_t(rv >> 64), uint32_t(rv >> 96)}};
#endif
}

__device__ __host__ __forceinline__ fe125 canon125(fe125 a) {
#if defined(__CUDA_ARCH__)
    // Branchless +9 trick: for 0 <= a < 2^125, a >= 2^125 - 9 <=> ((a + 9) >> 125) != 0!
    uint32_t s0, s1, s2, s3;
    asm("add.cc.u32  %0, %4, 9;\n\t"
        "addc.cc.u32 %1, %5, 0;\n\t"
        "addc.cc.u32 %2, %6, 0;\n\t"
        "addc.u32    %3, %7, 0;"
        : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3)
        : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]));
    return (s3 >> 29) ? fe125{{s0, s1, s2, s3 & 0x1fffffffu}} : a;
#else
    return fe_ge_p(a) ? sub_p(a) : a;
#endif
}

// Fast branchless modular add (inputs in [0, p), output in [0, p))
__device__ __host__ __forceinline__ fe125 fadd125(fe125 a, fe125 b) {
#if defined(__CUDA_ARCH__)
    uint32_t s0, s1, s2, s3, t0, t1, t2, t3;
    asm("add.cc.u32  %0, %4, %8;\n\t"
        "addc.cc.u32 %1, %5, %9;\n\t"
        "addc.cc.u32 %2, %6, %10;\n\t"
        "addc.u32    %3, %7, %11;"
        : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3)
        : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]),
          "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]));
    asm("add.cc.u32  %0, %4, 9;\n\t"
        "addc.cc.u32 %1, %5, 0;\n\t"
        "addc.cc.u32 %2, %6, 0;\n\t"
        "addc.u32    %3, %7, 0;"
        : "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(t3)
        : "r"(s0), "r"(s1), "r"(s2), "r"(s3));
    return (t3 >> 29) ? fe125{{t0, t1, t2, t3 & 0x1fffffffu}} : fe125{{s0, s1, s2, s3}};
#else
    unsigned __int128 av = (static_cast<unsigned __int128>(a.v[3]) << 96) |
                           (static_cast<unsigned __int128>(a.v[2]) << 64) |
                           (static_cast<unsigned __int128>(a.v[1]) << 32) | a.v[0];
    unsigned __int128 bv = (static_cast<unsigned __int128>(b.v[3]) << 96) |
                           (static_cast<unsigned __int128>(b.v[2]) << 64) |
                           (static_cast<unsigned __int128>(b.v[1]) << 32) | b.v[0];
    unsigned __int128 pv = (static_cast<unsigned __int128>(P_HI64) << 64) | P_LO64;
    unsigned __int128 sv = av + bv;
    if (sv >= pv) sv -= pv;
    return {{uint32_t(sv), uint32_t(sv >> 32), uint32_t(sv >> 64), uint32_t(sv >> 96)}};
#endif
}

// Branchless fast modular sub (inputs in [0, p), output in [0, p))
// Since p = 2^125 - 9, if a < b then (a - b + p) == ((a - b - 9) & (2^125 - 1))!
__device__ __host__ __forceinline__ fe125 fsub125(fe125 a, fe125 b) {
#if defined(__CUDA_ARCH__)
    uint32_t d0, d1, d2, d3, br;
    asm("sub.cc.u32  %0, %5, %9;\n\t"
        "subc.cc.u32 %1, %6, %10;\n\t"
        "subc.cc.u32 %2, %7, %11;\n\t"
        "subc.cc.u32 %3, %8, %12;\n\t"
        "subc.u32    %4, 0, 0;"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=r"(br)
        : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]),
          "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]));
    uint32_t sub9 = br & 9u;
    asm("sub.cc.u32  %0, %0, %4;\n\t"
        "subc.cc.u32 %1, %1, 0;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"
        "subc.u32    %3, %3, 0;"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(sub9));
    return {{d0, d1, d2, d3 & 0x1fffffffu}};
#else
    unsigned __int128 av = (static_cast<unsigned __int128>(a.v[3]) << 96) |
                           (static_cast<unsigned __int128>(a.v[2]) << 64) |
                           (static_cast<unsigned __int128>(a.v[1]) << 32) | a.v[0];
    unsigned __int128 bv = (static_cast<unsigned __int128>(b.v[3]) << 96) |
                           (static_cast<unsigned __int128>(b.v[2]) << 64) |
                           (static_cast<unsigned __int128>(b.v[1]) << 32) | b.v[0];
    unsigned __int128 pv = (static_cast<unsigned __int128>(P_HI64) << 64) | P_LO64;
    unsigned __int128 dv = (av >= bv) ? (av - bv) : (av + pv - bv);
    return {{uint32_t(dv), uint32_t(dv >> 32), uint32_t(dv >> 64), uint32_t(dv >> 96)}};
#endif
}

__device__ __host__ __forceinline__ fe125 fneg125(fe125 a) {
#if defined(__CUDA_ARCH__)
    if (fe_is_zero(a)) return a;
    uint32_t d0, d1, d2, d3;
    asm("sub.cc.u32  %0, %4, %8;\n\t"
        "subc.cc.u32 %1, %5, %9;\n\t"
        "subc.cc.u32 %2, %6, %10;\n\t"
        "subc.u32    %3, %7, %11;"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3)
        : "r"(P0), "r"(P1), "r"(P2), "r"(P3),
          "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]));
    return {{d0, d1, d2, d3}};
#else
    return fe_is_zero(a) ? a : fsub125({{0u, 0u, 0u, 0u}}, a);
#endif
}

// Direct 2^125 - 9 fold via __funnelshift_r at bit 125 (inputs < 2^125 => hi < 2^125, t7 < 2^26).
// Output strictly < 2^125 (lazy: caller calls canon125 when < p is required).
#if defined(__CUDA_ARCH__)
__device__ __forceinline__ fe125 crandall_fold125_lz(uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
                                                     uint32_t t4, uint32_t t5, uint32_t t6, uint32_t t7) {
    uint32_t h0 = __funnelshift_r(t3, t4, 29);
    uint32_t h1 = __funnelshift_r(t4, t5, 29);
    uint32_t h2 = __funnelshift_r(t5, t6, 29);
    uint32_t h3 = __funnelshift_r(t6, t7, 29);
    t3 &= 0x1fffffffu;
    uint32_t cy;
    asm("{\n\t"
        "mad.lo.cc.u32  %0, %5, 9, %0;\n\t"
        "madc.lo.cc.u32 %1, %6, 9, %1;\n\t"
        "madc.lo.cc.u32 %2, %7, 9, %2;\n\t"
        "madc.lo.cc.u32 %3, %8, 9, %3;\n\t"
        "addc.u32       %4, 0, 0;\n\t"
        "mad.hi.cc.u32  %1, %5, 9, %1;\n\t"
        "madc.hi.cc.u32 %2, %6, 9, %2;\n\t"
        "madc.hi.cc.u32 %3, %7, 9, %3;\n\t"
        "madc.hi.u32    %4, %8, 9, %4;\n\t"
        "}"
        : "+&r"(t0), "+&r"(t1), "+&r"(t2), "+&r"(t3), "=&r"(cy)
        : "r"(h0), "r"(h1), "r"(h2), "r"(h3));
    uint32_t ov = (cy << 3) | (t3 >> 29); // ov in [0, 9]
    t3 &= 0x1fffffffu;
    asm("mad.lo.cc.u32 %0, %4, 9, %0;\n\t"
        "addc.cc.u32   %1, %1, 0;\n\t"
        "addc.cc.u32   %2, %2, 0;\n\t"
        "addc.u32      %3, %3, 0;"
        : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3)
        : "r"(ov));
    uint32_t ov2 = t3 >> 29; // in {0, 1}
    t3 &= 0x1fffffffu;
    uint32_t add9 = ov2 ? 9u : 0u;
    asm("add.cc.u32  %0, %0, %4;\n\t"
        "addc.cc.u32 %1, %1, 0;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.u32    %3, %3, 0;"
        : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3)
        : "r"(add9));
    return {{t0, t1, t2, t3}};
}
#endif

// Lazy 4x32-bit PTX Crandall 2^125 - 9 multiply (inputs < 2^125, output < 2^125, ZERO branches!).
__device__ __host__ __forceinline__ fe125 fmul125(fe125 a, fe125 b);
__device__ __host__ __forceinline__ fe125 fmul125_lz(fe125 a, fe125 b) {
#if defined(__CUDA_ARCH__)
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    uint32_t a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3];
    uint32_t b0 = b.v[0], b1 = b.v[1], b2 = b.v[2], b3 = b.v[3];
    asm("{\n\t"
        "mul.lo.u32     %0, %8, %12;\n\t"
        "mul.lo.u32     %1, %8, %13;\n\t"
        "mul.lo.u32     %2, %8, %14;\n\t"
        "mul.lo.u32     %3, %8, %15;\n\t"
        "mad.hi.cc.u32  %1, %8, %12, %1;\n\t"
        "madc.hi.cc.u32 %2, %8, %13, %2;\n\t"
        "madc.hi.cc.u32 %3, %8, %14, %3;\n\t"
        "madc.hi.u32    %4, %8, %15, 0;\n\t"
        "mad.lo.cc.u32  %1, %9, %12, %1;\n\t"
        "madc.lo.cc.u32 %2, %9, %13, %2;\n\t"
        "madc.lo.cc.u32 %3, %9, %14, %3;\n\t"
        "madc.lo.cc.u32 %4, %9, %15, %4;\n\t"
        "addc.u32       %5, 0, 0;\n\t"
        "mad.hi.cc.u32  %2, %9, %12, %2;\n\t"
        "madc.hi.cc.u32 %3, %9, %13, %3;\n\t"
        "madc.hi.cc.u32 %4, %9, %14, %4;\n\t"
        "madc.hi.u32    %5, %9, %15, %5;\n\t"
        "mad.lo.cc.u32  %2, %10, %12, %2;\n\t"
        "madc.lo.cc.u32 %3, %10, %13, %3;\n\t"
        "madc.lo.cc.u32 %4, %10, %14, %4;\n\t"
        "madc.lo.cc.u32 %5, %10, %15, %5;\n\t"
        "addc.u32       %6, 0, 0;\n\t"
        "mad.hi.cc.u32  %3, %10, %12, %3;\n\t"
        "madc.hi.cc.u32 %4, %10, %13, %4;\n\t"
        "madc.hi.cc.u32 %5, %10, %14, %5;\n\t"
        "madc.hi.u32    %6, %10, %15, %6;\n\t"
        "mad.lo.cc.u32  %3, %11, %12, %3;\n\t"
        "madc.lo.cc.u32 %4, %11, %13, %4;\n\t"
        "madc.lo.cc.u32 %5, %11, %14, %5;\n\t"
        "madc.lo.cc.u32 %6, %11, %15, %6;\n\t"
        "addc.u32       %7, 0, 0;\n\t"
        "mad.hi.cc.u32  %4, %11, %12, %4;\n\t"
        "madc.hi.cc.u32 %5, %11, %13, %5;\n\t"
        "madc.hi.cc.u32 %6, %11, %14, %6;\n\t"
        "madc.hi.u32    %7, %11, %15, %7;\n\t"
        "}"
        : "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(t3), "=&r"(t4), "=&r"(t5), "=&r"(t6), "=&r"(t7)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(b2), "r"(b3));
    return crandall_fold125_lz(t0, t1, t2, t3, t4, t5, t6, t7);
#else
    return fmul125(a, b);
#endif
}

// Pure 32-bit PTX mad.lo/hi.cc Crandall 2^125 - 9 multiply (output in [0, p), ZERO branches!).
__device__ __host__ __forceinline__ fe125 fmul125(fe125 a, fe125 b) {
#if defined(__CUDA_ARCH__)
    return canon125(fmul125_lz(a, b));
#else
    unsigned __int128 av = (static_cast<unsigned __int128>(a.v[3]) << 96) |
                           (static_cast<unsigned __int128>(a.v[2]) << 64) |
                           (static_cast<unsigned __int128>(a.v[1]) << 32) | a.v[0];
    unsigned __int128 bv = (static_cast<unsigned __int128>(b.v[3]) << 96) |
                           (static_cast<unsigned __int128>(b.v[2]) << 64) |
                           (static_cast<unsigned __int128>(b.v[1]) << 32) | b.v[0];
    uint64_t a0 = uint64_t(av), a1 = uint64_t(av >> 64);
    uint64_t b0 = uint64_t(bv), b1 = uint64_t(bv >> 64);
    unsigned __int128 p00 = static_cast<unsigned __int128>(a0) * b0;
    unsigned __int128 p01 = static_cast<unsigned __int128>(a0) * b1;
    unsigned __int128 p10 = static_cast<unsigned __int128>(a1) * b0;
    unsigned __int128 p11 = static_cast<unsigned __int128>(a1) * b1;
    unsigned __int128 mid = (p00 >> 64) + uint64_t(p01) + uint64_t(p10);
    unsigned __int128 lo = (mid << 64) | uint64_t(p00);
    unsigned __int128 hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
    // Reduce hi*2^128 + lo mod (2^125 - 9): hi*72 + lo
    unsigned __int128 pv = (static_cast<unsigned __int128>(P_HI64) << 64) | P_LO64;
    // Exact 2-step fold
    uint64_t h0 = uint64_t(hi), h1 = uint64_t(hi >> 64);
    unsigned __int128 f0 = static_cast<unsigned __int128>(uint64_t(lo)) + static_cast<unsigned __int128>(h0) * 72u;
    unsigned __int128 f1 = (f0 >> 64) + uint64_t(lo >> 64) + static_cast<unsigned __int128>(h1) * 72u;
    uint64_t ov = uint64_t(f1 >> 64);
    unsigned __int128 res = ((f1 & 0xffffffffffffffffULL) << 64) | uint64_t(f0);
    while (ov) {
        unsigned __int128 addv = static_cast<unsigned __int128>(ov) * 72u;
        unsigned __int128 s = static_cast<unsigned __int128>(uint64_t(res)) + static_cast<unsigned __int128>(uint64_t(addv));
        unsigned __int128 s1 = (s >> 64) + uint64_t(res >> 64) + uint64_t(addv >> 64);
        ov = uint64_t(s1 >> 64);
        res = (s1 << 64) | uint64_t(s);
    }
    while (res >= pv) res -= pv;
    return {{uint32_t(res), uint32_t(res >> 32), uint32_t(res >> 64), uint32_t(res >> 96)}};
#endif
}

// Pure 32-bit PTX Crandall 2^125 - 9 squaring (10 muls vs 16, zero __int128, zero branches!).
__device__ __host__ __forceinline__ fe125 fsqr125(fe125 a) {
#if defined(__CUDA_ARCH__)
    uint32_t a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3];
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    asm("{\n\t"
        ".reg .u32 c, d0, d1, d2, d3, d4, d5, d6, d7;\n\t"
        // Off-diagonal upper triangle (strict lo+hi passes, zero carry ambiguity)
        "mul.lo.u32     %1, %8, %9;\n\t"
        "mul.lo.u32     %2, %8, %10;\n\t"
        "mul.lo.u32     %3, %8, %11;\n\t"
        "mul.lo.u32     %4, %9, %11;\n\t"
        "mul.lo.u32     %5, %10, %11;\n\t"
        "mov.u32        %6, 0;\n\t"
        "mad.hi.cc.u32  %2, %8, %9, %2;\n\t"
        "madc.hi.cc.u32 %3, %8, %10, %3;\n\t"
        "madc.hi.cc.u32 %4, %8, %11, %4;\n\t"
        "madc.hi.cc.u32 %5, %9, %11, %5;\n\t"
        "madc.hi.u32    %6, %10, %11, 0;\n\t"
        // Add a1*a2 into (t3, t4)
        "mad.lo.cc.u32  %3, %9, %10, %3;\n\t"
        "madc.hi.cc.u32 %4, %9, %10, %4;\n\t"
        "addc.cc.u32    %5, %5, 0;\n\t"
        "addc.u32       %6, %6, 0;\n\t"
        // Double off-diagonal t[1..6] -> t[1..7]
        "add.cc.u32     %1, %1, %1;\n\t"
        "addc.cc.u32    %2, %2, %2;\n\t"
        "addc.cc.u32    %3, %3, %3;\n\t"
        "addc.cc.u32    %4, %4, %4;\n\t"
        "addc.cc.u32    %5, %5, %5;\n\t"
        "addc.cc.u32    %6, %6, %6;\n\t"
        "addc.u32       %7, 0, 0;\n\t"
        // Add diagonal squares a_i^2
        "mul.lo.u32     %0, %8, %8;\n\t"
        "mul.hi.u32     d1, %8, %8;\n\t"
        "mul.lo.u32     d2, %9, %9;\n\t"
        "mul.hi.u32     d3, %9, %9;\n\t"
        "mul.lo.u32     d4, %10, %10;\n\t"
        "mul.hi.u32     d5, %10, %10;\n\t"
        "mul.lo.u32     d6, %11, %11;\n\t"
        "mul.hi.u32     d7, %11, %11;\n\t"
        "add.cc.u32     %1, %1, d1;\n\t"
        "addc.cc.u32    %2, %2, d2;\n\t"
        "addc.cc.u32    %3, %3, d3;\n\t"
        "addc.cc.u32    %4, %4, d4;\n\t"
        "addc.cc.u32    %5, %5, d5;\n\t"
        "addc.cc.u32    %6, %6, d6;\n\t"
        "addc.u32       %7, %7, d7;\n\t"
        "}"
        : "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(t3), "=&r"(t4), "=&r"(t5), "=&r"(t6), "=&r"(t7)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3));
    return canon125(crandall_fold125_lz(t0, t1, t2, t3, t4, t5, t6, t7));
#else
    return fmul125(a, a);
#endif
}

// Pornin 2020 5x30-bit binary XGCD modular inversion for curve125 (p = 2^125 - 9).
// Adapted from gevermann/ECCp-131-solver: Blackwell native 64-bit selp/sub/shr/add.u64
// inner divsteps loop + exact 60-bit tail early exit (~4-5 rounds = ~130 steps!).
#if defined(__CUDA_ARCH__)
static constexpr uint32_t P30_0 = 0x3ffffff7u;
static constexpr uint32_t P30_1 = 0x3fffffffu;
static constexpr uint32_t P30_2 = 0x3fffffffu;
static constexpr uint32_t P30_3 = 0x3fffffffu;
static constexpr uint32_t P30_4 = 0x0000001fu;
static constexpr uint32_t MASK30 = 0x3fffffffu;
static constexpr uint32_t PINV30 = 0x071c71c7u; // p^-1 mod 2^30
static constexpr uint64_t P30_X62 = (0xffffffffULL << 30) | 0x3ffffff7ULL;

struct s150 { int32_t v[5]; };

__device__ __forceinline__ int64_t mul_wide_s32(int32_t a, int32_t b) {
    return static_cast<int64_t>(a) * static_cast<int64_t>(b);
}
__device__ __forceinline__ int64_t mad_wide_s32(int32_t a, int32_t b, int64_t c) {
    return static_cast<int64_t>(a) * static_cast<int64_t>(b) + c;
}
__device__ __forceinline__ void neg_s150(s150& x) {
    int64_t c = 0;
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        int64_t val = -int64_t(x.v[i]) + c;
        x.v[i] = (i < 4) ? (int32_t(val) & int32_t(MASK30)) : int32_t(val);
        c = val >> 30;
    }
}
__device__ __forceinline__ void extract_pornin62_125(const s150& a, const s150& b,
                                                     uint64_t& xa, uint64_t& xb) {
    uint32_t m4 = uint32_t(a.v[4] | b.v[4]);
    uint32_t m3 = uint32_t(a.v[3] | b.v[3]);
    uint32_t m2 = uint32_t(a.v[2] | b.v[2]);
    if (m4 != 0u) {
        int sh = 30 - __clz(m4);
        uint64_t ah = (uint64_t(uint32_t(a.v[4])) << 30) | uint32_t(a.v[3]);
        uint64_t bh = (uint64_t(uint32_t(b.v[4])) << 30) | uint32_t(b.v[3]);
        uint32_t at = (sh >= 0) ? uint32_t(ah >> sh) : uint32_t((ah << 1) | (uint32_t(a.v[2]) >> 29));
        uint32_t bt = (sh >= 0) ? uint32_t(bh >> sh) : uint32_t((bh << 1) | (uint32_t(b.v[2]) >> 29));
        xa = (uint64_t(at) << 30) | uint32_t(a.v[0]);
        xb = (uint64_t(bt) << 30) | uint32_t(b.v[0]);
    } else if (m3 != 0u) {
        int sh = 30 - __clz(m3);
        uint64_t ah = (uint64_t(uint32_t(a.v[3])) << 30) | uint32_t(a.v[2]);
        uint64_t bh = (uint64_t(uint32_t(b.v[3])) << 30) | uint32_t(b.v[2]);
        uint32_t at = (sh >= 0) ? uint32_t(ah >> sh) : uint32_t((ah << 1) | (uint32_t(a.v[1]) >> 29));
        uint32_t bt = (sh >= 0) ? uint32_t(bh >> sh) : uint32_t((bh << 1) | (uint32_t(b.v[1]) >> 29));
        xa = (uint64_t(at) << 30) | uint32_t(a.v[0]);
        xb = (uint64_t(bt) << 30) | uint32_t(b.v[0]);
    } else if (m2 != 0u) {
        int lz = __clz(m2);
        if (lz >= 30) {
            xa = (uint64_t(uint32_t(a.v[2])) << 60) | (uint64_t(uint32_t(a.v[1])) << 30) | uint32_t(a.v[0]);
            xb = (uint64_t(uint32_t(b.v[2])) << 60) | (uint64_t(uint32_t(b.v[1])) << 30) | uint32_t(b.v[0]);
        } else {
            int sh = 30 - lz;
            uint64_t ah = (uint64_t(uint32_t(a.v[2])) << 30) | uint32_t(a.v[1]);
            uint64_t bh = (uint64_t(uint32_t(b.v[2])) << 30) | uint32_t(b.v[1]);
            xa = ((ah >> sh) << 30) | uint32_t(a.v[0]);
            xb = ((bh >> sh) << 30) | uint32_t(b.v[0]);
        }
    } else {
        xa = (uint64_t(uint32_t(a.v[1])) << 30) | uint32_t(a.v[0]);
        xb = (uint64_t(uint32_t(b.v[1])) << 30) | uint32_t(b.v[0]);
    }
}
__device__ __forceinline__ s150 pornin_uv_125(const s150& u, const s150& v,
                                              int32_t f, int32_t g,
                                              int32_t u_neg, int32_t v_neg) {
    s150 res;
    int32_t m = (f & u_neg) + (g & v_neg);
    int64_t c = mad_wide_s32(g, v.v[0], mul_wide_s32(f, u.v[0]));
    m -= int32_t(((PINV30 * uint32_t(c)) + uint32_t(m)) & MASK30);
    c = mad_wide_s32(int32_t(P30_0), m, c) >> 30;
    c = mad_wide_s32(int32_t(P30_1), m, mad_wide_s32(g, v.v[1], mad_wide_s32(f, u.v[1], c))); res.v[0] = int32_t(c) & int32_t(MASK30); c >>= 30;
    c = mad_wide_s32(int32_t(P30_2), m, mad_wide_s32(g, v.v[2], mad_wide_s32(f, u.v[2], c))); res.v[1] = int32_t(c) & int32_t(MASK30); c >>= 30;
    c = mad_wide_s32(int32_t(P30_3), m, mad_wide_s32(g, v.v[3], mad_wide_s32(f, u.v[3], c))); res.v[2] = int32_t(c) & int32_t(MASK30); c >>= 30;
    c = mad_wide_s32(int32_t(P30_4), m, mad_wide_s32(g, v.v[4], mad_wide_s32(f, u.v[4], c))); res.v[3] = int32_t(c) & int32_t(MASK30); res.v[4] = int32_t(c >> 30);
    return res;
}

__device__ __noinline__ fe125 finv125(fe125 a_in) {
    const uint32_t amask = __activemask();
    const bool is_zero = fe_is_zero(a_in);
    if (is_zero) a_in = {{1u, 0u, 0u, 0u}};
    s150 a = {{
        int32_t(a_in.v[0] & MASK30),
        int32_t(((a_in.v[0] >> 30) | (a_in.v[1] << 2)) & MASK30),
        int32_t(((a_in.v[1] >> 28) | (a_in.v[2] << 4)) & MASK30),
        int32_t(((a_in.v[2] >> 26) | (a_in.v[3] << 6)) & MASK30),
        int32_t(a_in.v[3] >> 24),
    }};
    s150 b = {{int32_t(P30_0), int32_t(P30_1), int32_t(P30_2), int32_t(P30_3), int32_t(P30_4)}};
    s150 u = {{1, 0, 0, 0, 0}};
    s150 v = {{0, 0, 0, 0, 0}};

    bool exact = false;
    uint64_t xa = 0ULL, xb = 0ULL;
    for (int round = 0; round < 16; ++round) {
        if (!exact) {
            if (round == 0) {
                uint32_t at = (uint32_t(a.v[4]) << 27) | (uint32_t(a.v[3]) >> 3);
                xa = (uint64_t(at) << 30) | uint32_t(a.v[0]);
                xb = P30_X62;
            } else {
                uint32_t hi_or = uint32_t(a.v[2] | a.v[3] | a.v[4] | b.v[2] | b.v[3] | b.v[4]);
                if (round >= 3 && __all_sync(amask, hi_or == 0u)) {
                    exact = true;
                    xa = (uint64_t(uint32_t(a.v[1])) << 30) | uint32_t(a.v[0]);
                    xb = (uint64_t(uint32_t(b.v[1])) << 30) | uint32_t(b.v[0]);
                } else {
                    extract_pornin62_125(a, b, xa, xb);
                }
            }
        }
        uint64_t fg0 = 1ULL << 32, fg1 = 1ULL;
        #pragma unroll 10
        for (int i = 0; i < 30; ++i) {
            uint64_t xa_n, xb_n, a_n, b_n;
            asm("{\n\t.reg .pred p_odd, p_sw;\n\t.reg .u32 xlo;\n\t"
                "cvt.u32.u64 xlo, %4;\n\tand.b32 xlo, xlo, 1;\n\tsetp.ne.u32 p_odd, xlo, 0;\n\t"
                "setp.lt.and.u64 p_sw, %4, %5, p_odd;\n\t"
                "selp.u64 %0, %5, %4, p_sw;\n\tselp.u64 %1, %4, %5, p_sw;\n\t"
                "selp.u64 %2, %7, %6, p_sw;\n\tselp.u64 %3, %6, %7, p_sw;\n\t"
                "@p_odd sub.u64 %0, %0, %1;\n\t@p_odd sub.u64 %2, %2, %3;\n\t"
                "shr.u64 %0, %0, 1;\n\tadd.u64 %3, %3, %3;\n\t}"
                : "=&l"(xa_n), "=&l"(xb_n), "=&l"(a_n), "=&l"(b_n)
                : "l"(xa), "l"(xb), "l"(fg0), "l"(fg1));
            xa = xa_n; xb = xb_n; fg0 = a_n; fg1 = b_n;
        }
        int32_t g0 = int32_t(uint32_t(fg0));
        int32_t f0 = int32_t(uint32_t(fg0 >> 32) + (uint32_t(g0) >> 31));
        int32_t g1 = int32_t(uint32_t(fg1));
        int32_t f1 = int32_t(uint32_t(fg1 >> 32) + (uint32_t(g1) >> 31));

        if (!exact) {
            s150 a_n, b_n;
            int64_t ca = mad_wide_s32(g0, b.v[0], mul_wide_s32(f0, a.v[0])) >> 30;
            int64_t cb = mad_wide_s32(g1, b.v[0], mul_wide_s32(f1, a.v[0])) >> 30;
            ca = mad_wide_s32(g0, b.v[1], mad_wide_s32(f0, a.v[1], ca)); a_n.v[0] = int32_t(ca) & int32_t(MASK30); ca >>= 30;
            cb = mad_wide_s32(g1, b.v[1], mad_wide_s32(f1, a.v[1], cb)); b_n.v[0] = int32_t(cb) & int32_t(MASK30); cb >>= 30;
            ca = mad_wide_s32(g0, b.v[2], mad_wide_s32(f0, a.v[2], ca)); a_n.v[1] = int32_t(ca) & int32_t(MASK30); ca >>= 30;
            cb = mad_wide_s32(g1, b.v[2], mad_wide_s32(f1, a.v[2], cb)); b_n.v[1] = int32_t(cb) & int32_t(MASK30); cb >>= 30;
            ca = mad_wide_s32(g0, b.v[3], mad_wide_s32(f0, a.v[3], ca)); a_n.v[2] = int32_t(ca) & int32_t(MASK30); ca >>= 30;
            cb = mad_wide_s32(g1, b.v[3], mad_wide_s32(f1, a.v[3], cb)); b_n.v[2] = int32_t(cb) & int32_t(MASK30); cb >>= 30;
            ca = mad_wide_s32(g0, b.v[4], mad_wide_s32(f0, a.v[4], ca)); a_n.v[3] = int32_t(ca) & int32_t(MASK30); a_n.v[4] = int32_t(ca >> 30);
            cb = mad_wide_s32(g1, b.v[4], mad_wide_s32(f1, a.v[4], cb)); b_n.v[3] = int32_t(cb) & int32_t(MASK30); b_n.v[4] = int32_t(cb >> 30);
            if (a_n.v[4] < 0) { neg_s150(a_n); f0 = -f0; g0 = -g0; }
            if (b_n.v[4] < 0) { neg_s150(b_n); f1 = -f1; g1 = -g1; }
            a = a_n; b = b_n;
        }
        int32_t u_neg = u.v[4] >> 31, v_neg = v.v[4] >> 31;
        s150 v_n = pornin_uv_125(u, v, f1, g1, u_neg, v_neg);
        if (exact && __all_sync(amask, xa == 0ULL)) { v = v_n; break; }
        s150 u_n = pornin_uv_125(u, v, f0, g0, u_neg, v_neg);
        u = u_n; v = v_n;
    }
    if (is_zero) return {{0u, 0u, 0u, 0u}};
    const uint32_t p30[5] = {P30_0, P30_1, P30_2, P30_3, P30_4};
    for (int pass = 0; pass < 2; ++pass) {
        if (v.v[4] < 0) {
            int64_t c = 0;
            #pragma unroll
            for (int i = 0; i < 5; ++i) {
                int64_t val = int64_t(v.v[i]) + int64_t(p30[i]) + c;
                v.v[i] = (i < 4) ? (int32_t(val) & int32_t(MASK30)) : int32_t(val);
                c = val >> 30;
            }
        }
    }
    fe125 r = {{
        uint32_t(v.v[0]) | (uint32_t(v.v[1]) << 30),
        (uint32_t(v.v[1]) >> 2) | (uint32_t(v.v[2]) << 28),
        (uint32_t(v.v[2]) >> 4) | (uint32_t(v.v[3]) << 26),
        (uint32_t(v.v[3]) >> 6) | (uint32_t(v.v[4]) << 24),
    }};
    for (int iter = 0; iter < 4 && fe_ge_p(r); ++iter) r = canon125(r);
    return r;
}
#else
// Host binary extended Euclidean inverse mod p = 2^125 - 9
__host__ __noinline__ fe125 finv125(fe125 a_in) {
    if (fe_is_zero(a_in)) return {{0u, 0u, 0u, 0u}};
    unsigned __int128 u = (static_cast<unsigned __int128>(a_in.v[3]) << 96) |
                          (static_cast<unsigned __int128>(a_in.v[2]) << 64) |
                          (static_cast<unsigned __int128>(a_in.v[1]) << 32) | a_in.v[0];
    const unsigned __int128 p = (static_cast<unsigned __int128>(P_HI64) << 64) | P_LO64;
    unsigned __int128 v = p, x1 = 1, x2 = 0;
    while (u != 1 && v != 1) {
        while ((uint64_t(u) & 1ULL) == 0ULL) {
            u >>= 1;
            x1 = ((uint64_t(x1) & 1ULL) == 0ULL) ? (x1 >> 1) : ((x1 + p) >> 1);
        }
        while ((uint64_t(v) & 1ULL) == 0ULL) {
            v >>= 1;
            x2 = ((uint64_t(x2) & 1ULL) == 0ULL) ? (x2 >> 1) : ((x2 + p) >> 1);
        }
        if (u >= v) {
            u -= v;
            x1 = (x1 >= x2) ? (x1 - x2) : (x1 + p - x2);
        } else {
            v -= u;
            x2 = (x2 >= x1) ? (x2 - x1) : (x2 + p - x1);
        }
    }
    unsigned __int128 r = (u == 1) ? x1 : x2;
    return {{uint32_t(r), uint32_t(r >> 32), uint32_t(r >> 64), uint32_t(r >> 96)}};
}
#endif

__device__ __forceinline__ void bar_sync_named(uint32_t bar_id, uint32_t nthreads) {
    asm volatile("barrier.sync %0, %1;" :: "r"(bar_id), "r"(nthreads) : "memory");
}

// 15+1 WarpSpec kernel for curve125 (100% SMEM-resident uint4 prefixes, zero spills!).
// Layout:
//   sh_rx[256]      : 4 KiB
//   sh_ry[256]      : 4 KiB
//   sh_pref[2][5][15][32] : 75 KiB (uint4 each)
//   sh_grp[2][5][32]      :  5 KiB (uint4 each)
//   sh_comm[10][32]       :  5 KiB (uint4 each)
//   TOTAL                 : 93 KiB (<= 99 KiB!)
__global__ __launch_bounds__(WS_THREADS, 1)
void k_curve125_ws(
    uint4* __restrict__ wx_buf,
    uint4* __restrict__ wy_buf,
    uint8_t* __restrict__ branch_buf,
    const uint4* __restrict__ tab_rx,
    const uint4* __restrict__ tab_ry,
    uint32_t n_blocks,
    uint32_t steps,
    uint32_t dp_mask,
    unsigned long long* __restrict__ dp_hits,
    c125_dp::DpRec* __restrict__ dp_buf = nullptr,
    uint32_t dp_cap = 0u,
    const uint64_t* __restrict__ seed_buf = nullptr,
    uint32_t step_offset = 0u,
    const uint32_t* __restrict__ esc_flags = nullptr
) {
    extern __shared__ uint4 smem[];
    uint4* sh_rx   = smem;                                       // 256
    uint4* sh_ry   = sh_rx + TAB_SZ;                             // 256
    uint4* sh_pref = sh_ry + TAB_SZ;                             // 2 * 5 * 15 * 32 = 4800
    uint4* sh_grp  = sh_pref + (2u * SH_PREF * WS_W_WALK * 32u); // 2 * 5 * 32 = 320
    uint4* sh_comm = sh_grp + (2u * WS_N_GRP * 32u);             // 10 * 32 = 320

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = wid / 3u;
    const uint32_t gr  = wid % 3u;
    const uint32_t n_walk_threads = n_blocks * (WS_W_WALK * 32u);
    const uint32_t wtid = blockIdx.x * (WS_W_WALK * 32u) + tid;
    const uint32_t bank_stride = B_BANK * n_walk_threads;

    if (tid < TAB_SZ) {
        sh_rx[tid] = tab_rx[tid];
        sh_ry[tid] = tab_ry[tid];
    }
    __syncthreads();

    const fe125 one = {{1u, 0u, 0u, 0u}};
    fe125 pp0 = one, pp1 = one;

    auto pref_at = [&](uint32_t bank, uint32_t slot) -> uint4& {
        return sh_pref[((bank * SH_PREF + slot) * WS_W_WALK + wid) * 32u + lane];
    };
    auto grp_at = [&](uint32_t bank, uint32_t g) -> uint4& {
        return sh_grp[(bank * WS_N_GRP + g) * 32u + lane];
    };
    auto comm_at = [&](uint32_t slot) -> uint4& {
        return sh_comm[slot * 32u + lane];
    };

    auto publish_acc = [&](uint32_t bank, fe125 acc) {
        const uint32_t c0 = grp * 2u;
        if (gr == 0u)      grp_at(bank, grp) = fe_to_u4(acc);
        else if (gr == 1u) comm_at(c0)       = fe_to_u4(acc);
        else               comm_at(c0 + 1u)  = fe_to_u4(acc);
        bar_sync_named(grp + 1u, 96u);
        fe125 o1 = u4_to_fe((gr == 0u) ? comm_at(c0) : grp_at(bank, grp));
        fe125 o2 = u4_to_fe((gr == 2u) ? comm_at(c0) : comm_at(c0 + 1u));
        fe125 pp = fmul125_lz(o1, o2);
        bar_sync_named(grp + 1u, 96u);
        if (gr == 0u) grp_at(bank, grp) = fe_to_u4(fmul125_lz(acc, pp));
        if (bank) pp1 = pp; else pp0 = pp;
    };

    auto acquire_inv = [&](uint32_t bank) -> fe125 {
        fe125 ginv = u4_to_fe(grp_at(bank, grp));
        bar_sync_named(grp + 1u, 96u);
        return fmul125_lz(ginv, bank ? pp1 : pp0);
    };

    auto invert_bank = [&](uint32_t bank) {
        fe125 a0 = u4_to_fe(grp_at(bank, 0u));
        fe125 a1 = u4_to_fe(grp_at(bank, 1u));
        fe125 a2 = u4_to_fe(grp_at(bank, 2u));
        fe125 a3 = u4_to_fe(grp_at(bank, 3u));
        fe125 a4 = u4_to_fe(grp_at(bank, 4u));
        fe125 p1 = fmul125_lz(a0, a1);
        fe125 p2 = fmul125_lz(p1, a2);
        fe125 p3 = fmul125_lz(p2, a3);
        fe125 rinv = finv125(canon125(fmul125_lz(p3, a4)));
        grp_at(bank, 4u) = fe_to_u4(fmul125_lz(rinv, p3)); rinv = fmul125_lz(rinv, a4);
        grp_at(bank, 3u) = fe_to_u4(fmul125_lz(rinv, p2)); rinv = fmul125_lz(rinv, a3);
        grp_at(bank, 2u) = fe_to_u4(fmul125_lz(rinv, p1)); rinv = fmul125_lz(rinv, a2);
        grp_at(bank, 1u) = fe_to_u4(fmul125_lz(rinv, a0)); rinv = fmul125_lz(rinv, a1);
        grp_at(bank, 0u) = fe_to_u4(rinv);
    };

    // Prologue: build forward prefix products for both banks (0 and 1)
    if (wid < WS_W_WALK) {
        for (uint32_t bank = 0u; bank < 2u; ++bank) {
            const uint32_t b_off = bank * bank_stride;
            fe125 acc = one;
            for (uint32_t i = 0u; i < B_BANK; ++i) {
                const uint32_t idx = b_off + i * n_walk_threads + wtid;
                fe125 x = u4_to_fe(c125_load_u4(&wx_buf[idx]));
                uint32_t j = branch_buf[idx];
                fe125 dx = fsub125(u4_to_fe(sh_rx[j]), x);
                if (fe_is_zero(dx)) dx = one;
                if (i > 0u) pref_at(bank, i - 1u) = fe_to_u4(acc);
                acc = (i == 0u) ? dx : fmul125_lz(acc, dx);
            }
            publish_acc(bank, acc);
        }
    }
    __syncthreads();
    if (wid == WS_W_WALK) invert_bank(0u);
    __syncthreads();

    // Main ping-pong loop: walkers step bank `cur` while warp 15 inverts bank `nxt`!
    for (uint32_t s = 0u; s < steps; ++s) {
        const uint32_t cur = s & 1u;
        const uint32_t nxt = cur ^ 1u;

        if (wid < WS_W_WALK) {
            const uint32_t b_off = cur * bank_stride;
            fe125 inv = acquire_inv(cur);
            fe125 next_acc = one;

            // Fused single-pass reverse+forward: unrolled so sh_pref offsets are compile-time constants!
            const bool need_fwd = (s + 2u < steps);
            #pragma unroll
            for (int i = int(B_BANK) - 1; i >= 0; --i) {
                const uint32_t idx = b_off + uint32_t(i) * n_walk_threads + wtid;
                fe125 x = u4_to_fe(c125_load_u4(&wx_buf[idx]));
                fe125 y = u4_to_fe(c125_load_u4(&wy_buf[idx]));
                uint32_t j = branch_buf[idx];
                fe125 sx = u4_to_fe(sh_rx[j]);
                fe125 sy = u4_to_fe(sh_ry[j]);
                fe125 dx_raw = fsub125(sx, x);
                const bool dx_zero = fe_is_zero(dx_raw);
                fe125 dx = dx_zero ? one : dx_raw;
                fe125 pref_i = (i == 0) ? one : u4_to_fe(pref_at(cur, uint32_t(i - 1)));
                fe125 inv_dx = (i == 0) ? inv : fmul125_lz(inv, pref_i);
                if (i > 0) inv = fmul125_lz(inv, dx);

                fe125 x3, y3;
#if C125_GUARD
                if (__builtin_expect(dx_zero, 0)) {
                    // Never call __noinline__ finv125() inside walker warps (preserves WarpSpec
                    // register/ABI isolation and avoids 2-torsion y==0 doubling). Bump branch j.
                    uint32_t alt_j = (j + 1u) & (TAB_SZ - 1u);
                    branch_buf[idx] = uint8_t(alt_j);
                    if (need_fwd) {
                        fe125 ndx = fsub125(u4_to_fe(sh_rx[alt_j]), x);
                        if (fe_is_zero(ndx)) ndx = one;
                        if (i > 0) pref_at(cur, uint32_t(i - 1)) = fe_to_u4(ndx);
                        else next_acc = ndx;
                    }
                    continue;
                }
#endif
                fe125 dy = fsub125(sy, y);
                fe125 lam = fmul125_lz(dy, inv_dx);
                const fe125 lamc = canon125(lam);
                x3 = fsub125(fsub125(fsqr125(lamc), x), sx);
                y3 = fsub125(fmul125(lamc, fsub125(x, x3)), y);
                // Wiener-Zuccherato / BLS 2011/003 App. A: only negate-induced nj==j forms a 2-cycle!
                const bool neg = (y3.v[0] & 1u) != 0u;
                if (neg) {
                    // Direct p - y3 (y3 is odd => y3 != 0)
                    uint32_t d0, d1, d2, d3;
                    asm("sub.cc.u32  %0, %4, %8;\n\t"
                        "subc.cc.u32 %1, %5, %9;\n\t"
                        "subc.cc.u32 %2, %6, %10;\n\t"
                        "subc.u32    %3, %7, %11;"
                        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3)
                        : "r"(P0), "r"(P1), "r"(P2), "r"(P3),
                          "r"(y3.v[0]), "r"(y3.v[1]), "r"(y3.v[2]), "r"(y3.v[3]));
                    y3 = {{d0, d1, d2, d3}};
                }
                uint32_t nj = x3.v[0] & (TAB_SZ - 1u);
                if (__builtin_expect(neg && nj == j, 0)) {
                    uint32_t alt_j = (j + 1u) & (TAB_SZ - 1u);
                    branch_buf[idx] = uint8_t(alt_j);
                    if (need_fwd) {
                        fe125 ndx = fsub125(u4_to_fe(sh_rx[alt_j]), x);
                        if (fe_is_zero(ndx)) ndx = one;
                        if (i > 0) pref_at(cur, uint32_t(i - 1)) = fe_to_u4(ndx);
                        else next_acc = ndx;
                    }
                    continue;
                }
                if ((x3.v[0] & dp_mask) == 0u) {
                    unsigned long long slot = atomicAdd(dp_hits, 1ULL);
                    if (dp_buf && slot < static_cast<unsigned long long>(dp_cap)) {
                        c125_dp::DpRec rec;
                        rec.x[0] = x3.v[0]; rec.x[1] = x3.v[1]; rec.x[2] = x3.v[2]; rec.x[3] = x3.v[3];
                        rec.y[0] = y3.v[0]; rec.y[1] = y3.v[1]; rec.y[2] = y3.v[2]; rec.y[3] = y3.v[3];
                        rec.seed = seed_buf ? seed_buf[idx] : static_cast<uint64_t>(idx);
                        rec.step = step_offset + (s >> 1) + 1u;
                        rec.flags = esc_flags ? esc_flags[idx] : 0u;
                        rec.pad = 0u;
                        // Host seals IEEE CRC-32 on drain to keep zero ALU overhead in hot DP path!
                        rec.crc32 = 0u;
                        dp_buf[slot] = rec;
                    }
                }

                c125_store_u4(&wx_buf[idx], fe_to_u4(x3));
                c125_store_u4(&wy_buf[idx], fe_to_u4(y3));
                branch_buf[idx] = uint8_t(nj);

                // Fuse forward prefix accumulation directly on the new (x3, nj) in registers!
                // Note: since we walk backwards i=5..0, write next-round prefixes in forward order
                // only into scratch slots? Wait: keep dx_next in registers (6*4=24 regs) so we can
                // overwrite pref_at(cur, 0..4) safely after reading them!
                if (need_fwd) {
                    fe125 ndx = fsub125(u4_to_fe(sh_rx[nj]), x3);
                    if (fe_is_zero(ndx)) ndx = one;
                    // Store ndx right into sh_pref[i-1] AFTER pref_i was already consumed?
                    // For i=0 we didn't read sh_pref; for i>0 we JUST read pref_at(cur, i-1)!
                    // Safe to park ndx in pref_at(cur, i-1) for i=1..5 and keep i=0 in next_acc!
                    if (i > 0) pref_at(cur, uint32_t(i - 1)) = fe_to_u4(ndx);
                    else next_acc = ndx;
                }
            }
            if (need_fwd) {
                // Convert parked ndx[0..5] into prefix products strictly in registers/SMEM (zero global I/O!)
                fe125 acc = next_acc; // ndx[0]
                for (uint32_t i = 1u; i < B_BANK; ++i) {
                    fe125 ndx = u4_to_fe(pref_at(cur, i - 1u));
                    pref_at(cur, i - 1u) = fe_to_u4(acc);
                    acc = fmul125_lz(acc, ndx);
                }
                publish_acc(cur, acc);
            }
        } else {
            if (s + 1u < steps) invert_bank(nxt);
        }
        __syncthreads();
    }

    // Note: DP emissions already incremented dp_hits atomically in the hot loop (zero double-count).
}

// Separate zero-hot-path-overhead cycle-escape kernel (invoked between even-step batches).
// NOTE: doubles P -> 2P as an extra post-batch step (preserving P = a*G + b*Q across 2-cycles
// & short cycles); production fleets must pass esc_flags and log post-escape batch boundaries
// so host replay matches the exact doubling step rather than using replay_walk()'s in-loop cadence.
__global__ void k_curve125_escape(
    uint4* __restrict__ wx_buf,
    uint4* __restrict__ wy_buf,
    uint8_t* __restrict__ branch_buf,
    uint64_t* __restrict__ snap_fp_buf,
    uint32_t* __restrict__ esc_flags,
    uint32_t total_walks,
    uint32_t take_snapshot,
    unsigned long long* __restrict__ esc_count,
    const uint64_t* __restrict__ seed_buf = nullptr,
    uint32_t batch_step = 0u,
    c125_dp::EscRec* __restrict__ esc_log_buf = nullptr,
    uint32_t esc_log_cap = 0u
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_walks) return;
    fe125 x = u4_to_fe(wx_buf[idx]);
    fe125 y = u4_to_fe(wy_buf[idx]);
    uint32_t j = branch_buf[idx];
    uint64_t fp = c125_dp::cycle_fp(x.v[0], x.v[1], j);
    if (!take_snapshot && fp == snap_fp_buf[idx] && !fe_is_zero(y)) {
        // Point doubling on curve125: lam = (3*x^2 + a) / (2*y)
        const fe125 a_c = {{0x41571e0fu, 0x55555553u, 0x55555555u, 0x15555555u}};
        fe125 x2 = fsqr125(x);
        fe125 num = fadd125(fadd125(fadd125(x2, x2), x2), a_c);
        fe125 lam = fmul125(num, finv125(fadd125(y, y)));
        fe125 x3 = fsub125(fsub125(fsqr125(lam), x), x);
        fe125 y3 = fsub125(fmul125(lam, fsub125(x, x3)), y);
        if (y3.v[0] & 1u) y3 = fneg125(y3);
        wx_buf[idx] = fe_to_u4(x3);
        wy_buf[idx] = fe_to_u4(y3);
        branch_buf[idx] = uint8_t(x3.v[0] & (TAB_SZ - 1u));
        if (esc_flags) esc_flags[idx] |= c125_dp::FLAG_ESCAPED;
        if (esc_count) {
            unsigned long long slot = atomicAdd(esc_count, 1ULL);
            if (esc_log_buf && seed_buf && slot < static_cast<unsigned long long>(esc_log_cap)) {
                esc_log_buf[slot] = {seed_buf[idx], batch_step, 0u};
            }
        }
    }
    if (take_snapshot) snap_fp_buf[idx] = fp;
}

static constexpr uint32_t N0 = 0x9fbba0ebu;
static constexpr uint32_t N1 = 0xf8637234u;
static constexpr uint32_t N2 = 0xffffffffu;
static constexpr uint32_t N3 = 0x07ffffffu;

__device__ __host__ __forceinline__ bool fe_ge_n(fe125 a) {
    if (a.v[3] != N3) return a.v[3] > N3;
    if (a.v[2] != N2) return a.v[2] > N2;
    if (a.v[1] != N1) return a.v[1] > N1;
    return a.v[0] >= N0;
}

__device__ __host__ __forceinline__ fe125 mod_n_u128(uint64_t lo, uint64_t hi) {
    fe125 r = {{uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), uint32_t(hi >> 32)}};
    // Exact reduction of 128-bit r mod 123-bit N (top 5 bits in r.v[3] >> 27).
    for (int sh = 5; sh >= 0; --sh) {
        const uint64_t n0 = N0, n1 = N1, n2 = N2, n3 = N3;
        const uint64_t s0 = (n0 << sh);
        const uint64_t s1 = (n1 << sh) | (sh ? (n0 >> (32 - sh)) : 0ULL);
        const uint64_t s2 = (n2 << sh) | (sh ? (n1 >> (32 - sh)) : 0ULL);
        const uint64_t s3 = (n3 << sh) | (sh ? (n2 >> (32 - sh)) : 0ULL);
        const uint32_t w0 = uint32_t(s0), w1 = uint32_t(s1), w2 = uint32_t(s2), w3 = uint32_t(s3);
        const uint32_t w4 = uint32_t(s3 >> 32);
        if (w4 == 0u) {
            bool ge = (r.v[3] != w3) ? (r.v[3] > w3) :
                      (r.v[2] != w2) ? (r.v[2] > w2) :
                      (r.v[1] != w1) ? (r.v[1] > w1) : (r.v[0] >= w0);
            if (ge) {
                uint64_t b = 0ULL;
                uint64_t d0 = uint64_t(r.v[0]) - w0; r.v[0] = uint32_t(d0); b = (d0 >> 63) & 1ULL;
                uint64_t d1 = uint64_t(r.v[1]) - w1 - b; r.v[1] = uint32_t(d1); b = (d1 >> 63) & 1ULL;
                uint64_t d2 = uint64_t(r.v[2]) - w2 - b; r.v[2] = uint32_t(d2); b = (d2 >> 63) & 1ULL;
                r.v[3] = r.v[3] - w3 - uint32_t(b);
            }
        }
    }
    if (fe_ge_n(r)) {
        uint64_t b = 0ULL;
        uint64_t d0 = uint64_t(r.v[0]) - N0; r.v[0] = uint32_t(d0); b = (d0 >> 63) & 1ULL;
        uint64_t d1 = uint64_t(r.v[1]) - N1 - b; r.v[1] = uint32_t(d1); b = (d1 >> 63) & 1ULL;
        uint64_t d2 = uint64_t(r.v[2]) - N2 - b; r.v[2] = uint32_t(d2); b = (d2 >> 63) & 1ULL;
        r.v[3] = r.v[3] - N3 - uint32_t(b);
    }
    return r;
}

__device__ __forceinline__ void d_ec_add_aff(fe125 x1, fe125 y1, bool inf1,
                                             fe125 x2, fe125 y2, bool inf2,
                                             fe125& ox, fe125& oy, bool& oinf) {
    if (inf1) { ox = x2; oy = y2; oinf = inf2; return; }
    if (inf2) { ox = x1; oy = y1; oinf = inf1; return; }
    fe125 lam;
    if (fe_eq(x1, x2)) {
        if (fe_is_zero(fadd125(y1, y2))) { ox = {{0u, 0u, 0u, 0u}}; oy = ox; oinf = true; return; }
        const fe125 a_c = {{0x41571e0fu, 0x55555553u, 0x55555555u, 0x15555555u}};
        fe125 x2s = fsqr125(x1);
        fe125 num = fadd125(fadd125(fadd125(x2s, x2s), x2s), a_c);
        lam = fmul125(num, finv125(fadd125(y1, y1)));
    } else {
        lam = fmul125(fsub125(y2, y1), finv125(fsub125(x2, x1)));
    }
    fe125 x3 = fsub125(fsub125(fsqr125(lam), x1), x2);
    fe125 y3 = fsub125(fmul125(lam, fsub125(x1, x3)), y1);
    ox = x3; oy = y3; oinf = false;
}

__device__ __forceinline__ void d_ec_mul_aff(fe125 k, fe125 px, fe125 py,
                                             fe125& ox, fe125& oy, bool& oinf) {
    fe125 ax = {{0u, 0u, 0u, 0u}}, ay = ax, bx = px, by = py;
    bool ainf = true, binf = false;
    for (int i = 0; i < 123; ++i) {
        if ((k.v[i >> 5] >> (i & 31)) & 1u) {
            d_ec_add_aff(ax, ay, ainf, bx, by, binf, ax, ay, ainf);
        }
        if (i < 122) {
            d_ec_add_aff(bx, by, binf, bx, by, binf, bx, by, binf);
        }
    }
    ox = ax; oy = ay; oinf = ainf;
}

// Deterministic GPU walk initializer matching curve125_replay.cpp derive_start() bit-identically.
__global__ void k_curve125_init(
    uint4* __restrict__ wx_buf,
    uint4* __restrict__ wy_buf,
    uint8_t* __restrict__ branch_buf,
    uint64_t* __restrict__ seed_buf,
    fe125 Gx, fe125 Gy, fe125 Qx, fe125 Qy,
    uint64_t seed_base, uint32_t total_walks
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_walks) return;
    const uint64_t seed = seed_base + uint64_t(idx);
    uint64_t s = seed;
    uint64_t lo = c125_dp::splitmix64(s), hi = c125_dp::splitmix64(s);
    fe125 a0 = mod_n_u128(lo, hi);
    if (fe_is_zero(a0)) a0 = {{1u, 0u, 0u, 0u}};
    lo = c125_dp::splitmix64(s); hi = c125_dp::splitmix64(s);
    fe125 b0 = mod_n_u128(lo, hi);
    if (fe_is_zero(b0)) b0 = {{1u, 0u, 0u, 0u}};
    fe125 ax, ay, bx, by, px, py;
    bool ainf = true, binf = true, pinf = true;
    d_ec_mul_aff(a0, Gx, Gy, ax, ay, ainf);
    d_ec_mul_aff(b0, Qx, Qy, bx, by, binf);
    d_ec_add_aff(ax, ay, ainf, bx, by, binf, px, py, pinf);
    if (pinf) d_ec_add_aff(px, py, pinf, Gx, Gy, false, px, py, pinf);
    if (py.v[0] & 1u) py = fneg125(py);
    wx_buf[idx] = fe_to_u4(px);
    wy_buf[idx] = fe_to_u4(py);
    branch_buf[idx] = uint8_t(px.v[0] & (TAB_SZ - 1u));
    seed_buf[idx] = seed;
}

__global__ void k_fmul_test(const uint4* a, const uint4* b, uint4* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fe_to_u4(fmul125(u4_to_fe(a[i]), u4_to_fe(b[i])));
}

__global__ void k_finv_test(const uint4* a, uint4* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = fe_to_u4(finv125(u4_to_fe(a[i])));
}

// Host EC add for exact parity verification
static void h_ec_add(fe125 x1, fe125 y1, fe125 x2, fe125 y2, fe125& x3, fe125& y3) {
    fe125 lam = fmul125(fsub125(y2, y1), finv125(fsub125(x2, x1)));
    x3 = fsub125(fsub125(fmul125(lam, lam), x1), x2);
    y3 = fsub125(fmul125(lam, fsub125(x1, x3)), y1);
}

static fe125 h_ec_dbl(fe125 x1, fe125 y1, fe125& y3) {
    const fe125 a_c = {{0x41571e0fu, 0x55555553u, 0x55555555u, 0x15555555u}};
    fe125 x2 = fmul125(x1, x1);
    fe125 num = fadd125(fadd125(fadd125(x2, x2), x2), a_c);
    fe125 den = fadd125(y1, y1);
    fe125 lam = fmul125(num, finv125(den));
    fe125 x3 = fsub125(fsub125(fmul125(lam, lam), x1), x1);
    y3 = fsub125(fmul125(lam, fsub125(x1, x3)), y1);
    return x3;
}

static fe125 rand_fe(std::mt19937_64& rng) {
    for (;;) {
        fe125 r = {{uint32_t(rng()), uint32_t(rng()), uint32_t(rng()), uint32_t(rng()) & 0x1fffffffu}};
        if (!fe_is_zero(r) && !fe_ge_p(r)) return r;
    }
}

int main(int argc, char** argv) {
    const std::string cmd = (argc > 1) ? argv[1] : "all";
    auto parse_pos_int = [](const char* s) -> int {
        if (!s || !*s) return -1;
        for (const char* p = s; *p; ++p) if (*p < '0' || *p > '9') return -1;
        errno = 0;
        char* end = nullptr;
        unsigned long v = std::strtoul(s, &end, 10);
        if (errno == ERANGE || !end || *end != '\0' || v == 0ul || v > 0x7fffffffUL) return -1;
        return static_cast<int>(v);
    };
    auto parse_u64_strict = [](const char* s, uint64_t& out) -> bool {
        if (!s || !*s) return false;
        for (const char* p = s; *p; ++p) if (*p < '0' || *p > '9') return false;
        errno = 0;
        char* end = nullptr;
        unsigned long long v = std::strtoull(s, &end, 10);
        if (errno == ERANGE || !end || *end != '\0') return false;
        out = static_cast<uint64_t>(v);
        return true;
    };
    auto parse_hex_fe125 = [](const char* s, fe125& out) -> bool {
        if (!s || !*s) return false;
        if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s += 2;
        size_t len = std::strlen(s);
        if (len == 0 || len > 32) return false;
        unsigned __int128 v = 0;
        for (size_t i = 0; i < len; ++i) {
            char c = s[i];
            uint32_t d = 0;
            if (c >= '0' && c <= '9') d = uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') d = uint32_t(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') d = uint32_t(10 + c - 'A');
            else return false;
            v = (v << 4) | d;
        }
        out = {{uint32_t(v), uint32_t(v >> 32), uint32_t(v >> 64), uint32_t(v >> 96)}};
        return !fe_ge_p(out);
    };

    // Parse `run` options before cudaSetDevice / cudaMalloc so --device is respected cleanly.
    std::string run_out_path, run_esc_path;
    uint32_t r_dp_bits = 12u, r_steps = 2048u, r_blocks = 170u, r_batches = 1u, r_dp_cap = 65536u;
    uint64_t r_seed_base = 1000000ULL;
    int run_dev = 0;
    bool has_q_arg = false, has_qx = false, has_qy = false, r_no_escape = false;
    fe125 req_Qx = {{0u, 0u, 0u, 0u}}, req_Qy = {{0u, 0u, 0u, 0u}};
    if (cmd == "run") {
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            uint64_t uval = 0ULL;
            if (a == "--out" && i + 1 < argc) run_out_path = argv[++i];
            else if (a == "--out-esc" && i + 1 < argc) run_esc_path = argv[++i];
            else if (a == "--dp-bits" && i + 1 < argc && parse_u64_strict(argv[i + 1], uval) && uval <= 30u) { r_dp_bits = uint32_t(uval); ++i; }
            else if (a == "--steps" && i + 1 < argc && parse_u64_strict(argv[i + 1], uval) && uval <= 0x7fffffffULL) { r_steps = uint32_t(uval); ++i; }
            else if (a == "--blocks" && i + 1 < argc && parse_u64_strict(argv[i + 1], uval) && uval <= 0x7fffffffULL) { r_blocks = uint32_t(uval); ++i; }
            else if (a == "--batches" && i + 1 < argc && parse_u64_strict(argv[i + 1], uval) && uval <= 0x7fffffffULL) { r_batches = uint32_t(uval); ++i; }
            else if (a == "--seed-base" && i + 1 < argc && parse_u64_strict(argv[i + 1], uval)) { r_seed_base = uval; ++i; }
            else if (a == "--device" && i + 1 < argc && parse_u64_strict(argv[i + 1], uval) && uval <= 1024u) { run_dev = int(uval); ++i; }
            else if (a == "--dp-cap" && i + 1 < argc && parse_u64_strict(argv[i + 1], uval) && uval <= 0x7fffffffULL) { r_dp_cap = uint32_t(uval); ++i; }
            else if (a == "--qx" && i + 1 < argc && parse_hex_fe125(argv[i + 1], req_Qx)) { has_qx = true; ++i; }
            else if (a == "--qy" && i + 1 < argc && parse_hex_fe125(argv[i + 1], req_Qy)) { has_qy = true; ++i; }
            else if (a == "--no-escape") { r_no_escape = true; }
            else {
                std::fprintf(stderr, "Invalid/unknown run option: %s\n", a.c_str());
                return 2;
            }
        }
        has_q_arg = (has_qx || has_qy);
        if (run_out_path.empty() || r_dp_bits == 0u || r_dp_bits > 30u || r_steps == 0u || (r_steps & 1u) != 0u ||
            r_blocks == 0u || r_batches == 0u || r_dp_cap == 0u || (has_q_arg && !(has_qx && has_qy)) ||
            (r_no_escape && !run_esc_path.empty()) ||
            static_cast<uint64_t>(r_batches) * static_cast<uint64_t>(r_steps >> 1) > 0xffffffffULL) {
            std::fprintf(stderr, "Usage: %s run --out <file.dpbin> [--out-esc <file.esc>] [--dp-bits 1..30] [--steps even>0] "
                                 "[--blocks >0] [--batches >0] [--seed-base S] [--device D] [--dp-cap >0] "
                                 "[--qx HEX --qy HEX] [--no-escape]\n", argv[0]);
            return 2;
        }
        CUDA_CHECK(cudaSetDevice(run_dev));
    }
    const int steps_i = (cmd != "run" && argc > 2) ? parse_pos_int(argv[2]) : 1024;
    const int blocks_i = (cmd != "run" && argc > 3) ? parse_pos_int(argv[3]) : 340;
    if (steps_i <= 0 || (steps_i & 1) != 0 || blocks_i <= 0) {
        std::fprintf(stderr, "Usage: %s [all|fieldtest|selftest|dptest|bench|run] [even_steps>0] [blocks>0]\n", argv[0]);
        return 2;
    }
    const uint32_t steps = uint32_t(steps_i);
    const uint32_t blocks = uint32_t(blocks_i);

    const size_t smem_bytes = (2u * TAB_SZ + 2u * SH_PREF * WS_W_WALK * 32u + 2u * WS_N_GRP * 32u + 10u * 32u) * sizeof(uint4);
    CUDA_CHECK(cudaFuncSetAttribute(k_curve125_ws, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_bytes)));

    std::mt19937_64 rng(0x12515001ULL);

    if (cmd == "fieldtest" || cmd == "all") {
        const int N = 65536;
        std::vector<uint4> ha(N), hb(N), ho(N);
        std::vector<fe125> ref(N);
        for (int i = 0; i < N; ++i) {
            fe125 a = rand_fe(rng), b = rand_fe(rng);
            if (i == 0) { a = {{P0 - 1u, P1, P2, P3}}; b = a; }
            else if (i == 1) { a = {{0xffffffffu, 0xffffffffu, 0xffffffffu, 0x1ffffffeu}}; b = a; }
            else if (i == 2) { a = {{0u, 0u, 0u, 0x10000000u}}; b = {{P0 - 1u, P1, P2, P3}}; }
            else if (i == 3) { a = {{1u, 0u, 0u, 0u}}; b = {{P0 - 1u, P1, P2, P3}}; }
            ha[i] = fe_to_u4(a); hb[i] = fe_to_u4(b);
            ref[i] = fmul125(a, b);
        }
        uint4 *da, *db, *dout;
        CUDA_CHECK(cudaMalloc(&da, N * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&db, N * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&dout, N * sizeof(uint4)));
        CUDA_CHECK(cudaMemcpy(da, ha.data(), N * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(db, hb.data(), N * sizeof(uint4), cudaMemcpyHostToDevice));
        k_fmul_test<<<(N + 255) / 256, 256>>>(da, db, dout, N);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(ho.data(), dout, N * sizeof(uint4), cudaMemcpyDeviceToHost));
        int bad_mul = 0;
        for (int i = 0; i < N; ++i) if (!fe_eq(u4_to_fe(ho[i]), ref[i])) ++bad_mul;

        k_finv_test<<<(N + 255) / 256, 256>>>(da, dout, N);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(ho.data(), dout, N * sizeof(uint4), cudaMemcpyDeviceToHost));
        int bad_inv = 0;
        const fe125 one = {{1u, 0u, 0u, 0u}};
        for (int i = 0; i < N; ++i) if (!fe_eq(fmul125(u4_to_fe(ha[i]), u4_to_fe(ho[i])), one)) ++bad_inv;
        cudaFree(da); cudaFree(db); cudaFree(dout);
        std::printf("[fieldtest] curve125: fmul %d/%d bad, finv %d/%d bad\n", bad_mul, N, bad_inv, N);
        if (bad_mul || bad_inv) return 1;
    }

    // Build real 256-entry EC step table from G using deterministic random scalars (matches curve125_replay.cpp)
    std::vector<uint4> hrx(TAB_SZ), hry(TAB_SZ);
    const fe125 Gx = {{0x55562a79u, 0x55555555u, 0x55555555u, 0x15555555u}};
    const fe125 Gy = {{0x90249a7eu, 0x4c6bca2fu, 0xa6df18efu, 0x0b976324u}};
    for (uint32_t i = 0u; i < TAB_SZ; ++i) {
        uint64_t lo = 0, hi = 0;
        c125_dp::step_scalar_entropy(i, lo, hi);
        fe125 sa = mod_n_u128(lo, hi);
        if (fe_is_zero(sa)) sa = {{1u, 0u, 0u, 0u}};
        fe125 ax = {{0u, 0u, 0u, 0u}}, ay = ax, bx = Gx, by = Gy;
        bool ainf = true;
        for (int bit = 0; bit < 123; ++bit) {
            if ((sa.v[bit >> 5] >> (bit & 31)) & 1u) {
                if (ainf) { ax = bx; ay = by; ainf = false; }
                else h_ec_add(ax, ay, bx, by, ax, ay);
            }
            if (bit < 122) bx = h_ec_dbl(bx, by, by);
        }
        hrx[i] = fe_to_u4(ax); hry[i] = fe_to_u4(ay);
    }
    uint4 *drx, *dry;
    CUDA_CHECK(cudaMalloc(&drx, TAB_SZ * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&dry, TAB_SZ * sizeof(uint4)));
    CUDA_CHECK(cudaMemcpy(drx, hrx.data(), TAB_SZ * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dry, hry.data(), TAB_SZ * sizeof(uint4), cudaMemcpyHostToDevice));

    if (cmd == "run") {
        // Production DP-drain runner: ./curve125_ws run --out <file.dpbin> [--dp-bits 12]
        //   [--steps 2048] [--blocks 170] [--batches 1] [--seed-base 1000000] [--device 0] [--dp-cap 65536]
        //   [--qx HEX --qy HEX] [--no-escape]
        const size_t nw = size_t(r_blocks) * WS_W_WALK * 32u * 2u * B_BANK;
        const uint32_t dp_mask = (1u << r_dp_bits) - 1u;
        fe125 Qx = Gx, Qy = Gy;
        if (has_q_arg) {
            Qx = req_Qx; Qy = req_Qy;
            const fe125 a_c = {{0x41571e0fu, 0x55555553u, 0x55555555u, 0x15555555u}};
            const fe125 b_c = {{0xf3c0fd9bu, 0xa1308f79u, 0x12f684bdu, 0x0f684bdau}};
            fe125 lhs = fmul125(Qy, Qy);
            fe125 rhs = fadd125(fadd125(fmul125(fmul125(Qx, Qx), Qx), fmul125(a_c, Qx)), b_c);
            if (!fe_eq(lhs, rhs)) {
                std::fprintf(stderr, "ERROR: provided (--qx, --qy) is not on curve125\n");
                cudaFree(drx); cudaFree(dry);
                return 2;
            }
        } else {
            // Default demo target Q = 0x0314159265358979_3238462643383279 * G (matches curve125_replay.cpp)
            unsigned __int128 d = (static_cast<unsigned __int128>(0x0314159265358979ULL) << 64) | 0x3238462643383279ULL;
            fe125 ax = {{0u, 0u, 0u, 0u}}, ay = ax, bx = Gx, by = Gy;
            bool ainf = true;
            for (int i = 0; i < 123; ++i) {
                if ((d >> i) & 1u) {
                    if (ainf) { ax = bx; ay = by; ainf = false; }
                    else h_ec_add(ax, ay, bx, by, ax, ay);
                }
                if (i < 122) bx = h_ec_dbl(bx, by, by);
            }
            Qx = ax; Qy = ay;
        }
        uint4 *dx, *dy; uint8_t* db; uint64_t *dseed, *dsnap; uint32_t* def;
        unsigned long long *ddps, *desc; c125_dp::DpRec* ddp;
        const uint32_t esc_cap = static_cast<uint32_t>(std::min<size_t>(nw, 1048576u));
        c125_dp::EscRec* desc_buf = nullptr;
        CUDA_CHECK(cudaMalloc(&dx, nw * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&dy, nw * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&db, nw));
        CUDA_CHECK(cudaMalloc(&dseed, nw * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&dsnap, nw * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&def, nw * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&ddps, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&desc, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&ddp, size_t(r_dp_cap) * sizeof(c125_dp::DpRec)));
        if (!r_no_escape) CUDA_CHECK(cudaMalloc(&desc_buf, size_t(esc_cap) * sizeof(c125_dp::EscRec)));
        CUDA_CHECK(cudaMemset(def, 0, nw * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(desc, 0, sizeof(unsigned long long)));

        k_curve125_init<<<(nw + 127u) / 128u, 128u>>>(dx, dy, db, dseed,
            u4_to_fe(fe_to_u4(Gx)), u4_to_fe(fe_to_u4(Gy)),
            u4_to_fe(fe_to_u4(Qx)), u4_to_fe(fe_to_u4(Qy)),
            r_seed_base, uint32_t(nw));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        const std::string tmp_path = run_out_path + "." + std::to_string(static_cast<unsigned long>(::getpid())) + ".tmp";
        FILE* fp = std::fopen(tmp_path.c_str(), "wb");
        if (!fp) {
            std::fprintf(stderr, "ERROR: cannot open %s for write\n", tmp_path.c_str());
            cudaFree(dx); cudaFree(dy); cudaFree(db); cudaFree(dseed); cudaFree(dsnap);
            cudaFree(def); cudaFree(ddps); cudaFree(desc); cudaFree(ddp);
            if (desc_buf) cudaFree(desc_buf);
            cudaFree(drx); cudaFree(dry);
            return 1;
        }
        c125_dp::DpFileHeader hdr{c125_dp::C125_MAGIC, c125_dp::C125_VERSION, r_dp_bits, c125_dp::C125_TAB_SZ, 0ULL};
        bool io_ok = (std::fwrite(&hdr, sizeof(hdr), 1, fp) == 1);

        uint32_t step_off = 0u;
        uint64_t saved_dps = 0ULL;
        unsigned long long total_hits = 0ULL;
        unsigned long long total_dropped = 0ULL;
        unsigned long long total_esc = 0ULL;
        bool esc_overflow = false;
        std::vector<c125_dp::EscRec> all_escs;
        for (uint32_t bt = 0u; bt < r_batches && io_ok && total_dropped == 0ULL && !esc_overflow; ++bt) {
            CUDA_CHECK(cudaMemset(ddps, 0, sizeof(unsigned long long)));
            k_curve125_ws<<<r_blocks, WS_THREADS, smem_bytes>>>(
                dx, dy, db, drx, dry, r_blocks, r_steps, dp_mask, ddps, ddp, r_dp_cap, dseed, step_off, def);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            unsigned long long hits = 0ULL;
            CUDA_CHECK(cudaMemcpy(&hits, ddps, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            total_hits += hits;
            if (hits > r_dp_cap) total_dropped += (hits - r_dp_cap);
            uint32_t n_take = static_cast<uint32_t>(std::min<unsigned long long>(hits, r_dp_cap));
            if (n_take) {
                std::vector<c125_dp::DpRec> chunk(n_take);
                CUDA_CHECK(cudaMemcpy(chunk.data(), ddp, size_t(n_take) * sizeof(c125_dp::DpRec), cudaMemcpyDeviceToHost));
                for (auto& r : chunk) c125_dp::seal_rec(r);
                if (std::fwrite(chunk.data(), sizeof(c125_dp::DpRec), n_take, fp) != n_take) {
                    io_ok = false;
                } else {
                    saved_dps += n_take;
                }
            }
            step_off += (r_steps >> 1);
            if (!r_no_escape && bt + 1u < r_batches) {
                CUDA_CHECK(cudaMemset(desc, 0, sizeof(unsigned long long)));
                k_curve125_escape<<<(nw + 255u) / 256u, 256u>>>(
                    dx, dy, db, dsnap, def, uint32_t(nw), (bt & 1u) == 0u ? 1u : 0u, desc,
                    dseed, step_off, desc_buf, esc_cap);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaDeviceSynchronize());
                unsigned long long bt_esc = 0ULL;
                CUDA_CHECK(cudaMemcpy(&bt_esc, desc, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
                total_esc += bt_esc;
                if (bt_esc > esc_cap) esc_overflow = true;
                uint32_t ne = static_cast<uint32_t>(std::min<unsigned long long>(bt_esc, esc_cap));
                if (ne) {
                    size_t base_e = all_escs.size();
                    all_escs.resize(base_e + ne);
                    CUDA_CHECK(cudaMemcpy(all_escs.data() + base_e, desc_buf,
                                          size_t(ne) * sizeof(c125_dp::EscRec), cudaMemcpyDeviceToHost));
                }
            }
        }
        unsigned long long got_esc = total_esc;
        hdr.count = saved_dps;
        if (io_ok) {
            if (::fseeko(fp, 0, SEEK_SET) != 0 || std::fwrite(&hdr, sizeof(hdr), 1, fp) != 1) io_ok = false;
        }
        if (std::fclose(fp) != 0) io_ok = false;
        cudaFree(dx); cudaFree(dy); cudaFree(db); cudaFree(dseed); cudaFree(dsnap);
        cudaFree(def); cudaFree(ddps); cudaFree(desc); cudaFree(ddp);
        if (desc_buf) cudaFree(desc_buf);
        cudaFree(drx); cudaFree(dry);
        if (!io_ok) {
            std::remove(tmp_path.c_str());
            std::fprintf(stderr, "ERROR: I/O failure writing %s\n", tmp_path.c_str());
            return 1;
        }
        if (total_dropped > 0ULL || esc_overflow) {
            std::remove(tmp_path.c_str());
            std::fprintf(stderr, "ERROR: buffer overflow (dp_dropped=%llu esc_overflow=%d)\n",
                         total_dropped, esc_overflow ? 1 : 0);
            return 1;
        }
        // Commit .esc BEFORE .dpbin so any observer seeing .dpbin sees a consistent .esc pair.
        const std::string esc_out = run_esc_path.empty() ? (run_out_path + ".esc") : run_esc_path;
        const std::string esc_tmp = esc_out + "." + std::to_string(static_cast<unsigned long>(::getpid())) + ".tmp";
        if (!r_no_escape) {
            try {
                c125_dp::write_esc_file(esc_tmp, all_escs);
            } catch (const std::exception& ex) {
                std::remove(tmp_path.c_str());
                std::remove(esc_tmp.c_str());
                std::fprintf(stderr, "ERROR: failed writing ESC file: %s\n", ex.what());
                return 1;
            }
            if (std::rename(esc_tmp.c_str(), esc_out.c_str()) != 0) {
                std::remove(tmp_path.c_str());
                std::remove(esc_tmp.c_str());
                std::fprintf(stderr, "ERROR: rename %s -> %s failed\n", esc_tmp.c_str(), esc_out.c_str());
                return 1;
            }
        }
        if (std::rename(tmp_path.c_str(), run_out_path.c_str()) != 0) {
            std::remove(tmp_path.c_str());
            std::fprintf(stderr, "ERROR: rename %s -> %s failed\n", tmp_path.c_str(), run_out_path.c_str());
            return 1;
        }
        std::printf("[run] curve125_ws dev=%d walks=%zu batches=%u steps/batch=%u dp_bits=%u "
                    "hits=%llu saved=%llu dropped=0 esc=%llu -> %s\n",
                    run_dev, nw, r_batches, r_steps, r_dp_bits, total_hits,
                    static_cast<unsigned long long>(saved_dps), got_esc, run_out_path.c_str());
        return 0;
    }

    if (cmd == "selftest" || cmd == "all") {
        const uint32_t b1 = 1u;
        const size_t nw = b1 * WS_W_WALK * 32u * 2u * B_BANK;
        std::vector<uint4> hx(nw), hy(nw), gx(nw), gy(nw);
        std::vector<uint8_t> hb(nw), gb(nw);
        for (size_t i = 0; i < nw; ++i) {
            uint32_t k = uint32_t((i * 13u + 7u) & (TAB_SZ - 1u));
            hx[i] = hrx[k]; hy[i] = hry[k];
            hb[i] = uint8_t(u4_to_fe(hx[i]).v[0] & (TAB_SZ - 1u));
        }
        uint4 *dx, *dy; uint8_t* db; unsigned long long* ddps;
        CUDA_CHECK(cudaMalloc(&dx, nw * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&dy, nw * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&db, nw));
        CUDA_CHECK(cudaMalloc(&ddps, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), nw * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dy, hy.data(), nw * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(db, hb.data(), nw, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(ddps, 0, sizeof(unsigned long long)));

        const uint32_t s_test = 12u; // 6 steps per bank!
        k_curve125_ws<<<b1, WS_THREADS, smem_bytes>>>(dx, dy, db, drx, dry, b1, s_test, 0xffffu, ddps);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(gx.data(), dx, nw * sizeof(uint4), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gy.data(), dy, nw * sizeof(uint4), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gb.data(), db, nw, cudaMemcpyDeviceToHost));
        cudaFree(dx); cudaFree(dy); cudaFree(db); cudaFree(ddps);

        int bad = 0;
        const uint32_t n_walk_t = b1 * WS_W_WALK * 32u;
        const uint32_t bank_stride = B_BANK * n_walk_t;
        for (uint32_t bank = 0u; bank < 2u; ++bank) {
            const uint32_t per_bank_steps = s_test / 2u;
            for (uint32_t slot = 0u; slot < B_BANK; ++slot) {
                for (uint32_t wt : {0u, 31u, 96u, 224u, n_walk_t - 1u}) {
                    uint32_t idx = bank * bank_stride + slot * n_walk_t + wt;
                    fe125 px = u4_to_fe(hx[idx]), py = u4_to_fe(hy[idx]);
                    uint32_t bj = hb[idx];
                    for (uint32_t st = 0u; st < per_bank_steps; ++st) {
                        fe125 nx, ny;
                        fe125 mx = u4_to_fe(hrx[bj]), my = u4_to_fe(hry[bj]);
                        if (fe_eq(px, mx)) {
                            bj = (bj + 1u) & (TAB_SZ - 1u);
                            continue;
                        }
                        h_ec_add(px, py, mx, my, nx, ny);
                        const bool neg = (ny.v[0] & 1u) != 0u;
                        if (neg) ny = fneg125(ny);
                        uint32_t nj = nx.v[0] & (TAB_SZ - 1u);
                        if (neg && nj == bj) { bj = (bj + 1u) & (TAB_SZ - 1u); continue; }
                        px = nx; py = ny;
                        bj = nj;
                    }
                    if (!fe_eq(px, u4_to_fe(gx[idx])) || !fe_eq(py, u4_to_fe(gy[idx])) || bj != gb[idx]) {
                        ++bad;
                    }
                }
            }
        }
        std::printf("[selftest]  curve125_ws: %d mismatches across 60 checked multi-step walks (smem=%zu B)\n",
                    bad, smem_bytes);
        if (bad) return 1;
    }

    if (cmd == "dptest" || cmd == "all") {
        // Verify GPU DP emission + CRC-32 sealing + binary .dpbin round-trip + k_curve125_escape
        const uint32_t b1 = 1u;
        const size_t nw = b1 * WS_W_WALK * 32u * 2u * B_BANK;
        std::vector<uint4> hx(nw), hy(nw);
        std::vector<uint8_t> hb(nw);
        for (size_t i = 0; i < nw; ++i) {
            uint32_t k = uint32_t((i * 19u + 5u) & (TAB_SZ - 1u));
            hx[i] = hrx[k]; hy[i] = hry[k];
            hb[i] = uint8_t(u4_to_fe(hx[i]).v[0] & (TAB_SZ - 1u));
        }
        const uint32_t dp_cap = 4096u;
        uint4 *dx, *dy; uint8_t* db; unsigned long long *ddps, *desc;
        uint64_t* dsnap; uint32_t* def; c125_dp::DpRec* ddp;
        CUDA_CHECK(cudaMalloc(&dx, nw * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&dy, nw * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&db, nw));
        CUDA_CHECK(cudaMalloc(&ddps, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&desc, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&dsnap, nw * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&def, nw * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&ddp, dp_cap * sizeof(c125_dp::DpRec)));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), nw * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dy, hy.data(), nw * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(db, hb.data(), nw, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(ddps, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(desc, 0, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(def, 0, nw * sizeof(uint32_t)));

        k_curve125_ws<<<b1, WS_THREADS, smem_bytes>>>(dx, dy, db, drx, dry, b1, 16u, 0xffu, ddps, ddp, dp_cap, nullptr, 0u);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        unsigned long long got_dps = 0ULL;
        CUDA_CHECK(cudaMemcpy(&got_dps, ddps, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        uint32_t n_save = static_cast<uint32_t>(std::min<unsigned long long>(got_dps, dp_cap));
        std::vector<c125_dp::DpRec> hdp(n_save);
        if (n_save) CUDA_CHECK(cudaMemcpy(hdp.data(), ddp, n_save * sizeof(c125_dp::DpRec), cudaMemcpyDeviceToHost));
        for (auto& r : hdp) {
            if ((r.x[0] & 0xffu) != 0u || (r.y[0] & 1u) != 0u) {
                std::fprintf(stderr, "[FAIL] dptest emitted non-DP or odd-y record\n");
                return 1;
            }
            c125_dp::seal_rec(r);
            if (!c125_dp::verify_rec_crc(r)) return 1;
        }
        // Snapshot + forced cycle escape test (walk 0 stays at same point -> must double & increment esc_count!)
        k_curve125_escape<<<(nw + 255u) / 256u, 256u>>>(dx, dy, db, dsnap, def, uint32_t(nw), 1u, desc);
        k_curve125_escape<<<(nw + 255u) / 256u, 256u>>>(dx, dy, db, dsnap, def, uint32_t(nw), 0u, desc);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        unsigned long long got_esc = 0ULL;
        CUDA_CHECK(cudaMemcpy(&got_esc, desc, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        cudaFree(dx); cudaFree(dy); cudaFree(db); cudaFree(ddps); cudaFree(desc);
        cudaFree(dsnap); cudaFree(def); cudaFree(ddp);
        if (got_dps == 0ULL || got_esc != nw) {
            std::fprintf(stderr, "[FAIL] dptest: dps=%llu esc=%llu/%zu\n", got_dps, got_esc, nw);
            return 1;
        }
        std::printf("[dptest]    curve125_ws: %llu DPs emitted & CRC-32 sealed, %llu/%zu cycle-escape doubles OK\n",
                    got_dps, got_esc, nw);
    }

    if (cmd == "bench" || cmd == "all") {
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        const size_t nw = size_t(blocks) * WS_W_WALK * 32u * 2u * B_BANK;
        std::vector<uint4> hx(nw), hy(nw);
        std::vector<uint8_t> hb(nw);
        for (size_t i = 0; i < nw; ++i) {
            uint32_t k = uint32_t((i * 131u + 17u) & (TAB_SZ - 1u));
            hx[i] = hrx[k]; hy[i] = hry[k];
            hb[i] = uint8_t(u4_to_fe(hx[i]).v[0] & (TAB_SZ - 1u));
        }
        uint4 *dx, *dy; uint8_t* db; unsigned long long* ddps;
        CUDA_CHECK(cudaMalloc(&dx, nw * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&dy, nw * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&db, nw));
        CUDA_CHECK(cudaMalloc(&ddps, sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemcpy(dx, hx.data(), nw * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dy, hy.data(), nw * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(db, hb.data(), nw, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(ddps, 0, sizeof(unsigned long long)));

        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        k_curve125_ws<<<blocks, WS_THREADS, smem_bytes>>>(dx, dy, db, drx, dry, blocks, 64u, 0xfffffffu, ddps);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(e0));
        k_curve125_ws<<<blocks, WS_THREADS, smem_bytes>>>(dx, dy, db, drx, dry, blocks, steps, 0xfffffffu, ddps);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        // Each iteration `s` updates ONE bank = B_BANK * WS_W_WALK * 32 * blocks walks!
        const double total_steps = double(blocks) * WS_W_WALK * 32.0 * B_BANK * double(steps);
        const double bps = total_steps / (ms * 1e6);
        std::printf("[bench]     curve125_ws (%s, %u blks, %zu walks, %u steps, smem=%zu B): %.2f ms -> %.3f B raw/s (%.3f B equiv/s)\n",
                    prop.name, blocks, nw, steps, smem_bytes, ms, bps, bps * 1.41421356);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(dx); cudaFree(dy); cudaFree(db); cudaFree(ddps);
    }

    cudaFree(drx); cudaFree(dry);
    return 0;
}
