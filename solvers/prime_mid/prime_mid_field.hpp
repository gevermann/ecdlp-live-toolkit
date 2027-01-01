// Clean-room MIT __host__ __device__-compatible C++20 32-bit limb field arithmetic
// and Pornin divsteps modular inversion for solvers/prime_mid/:
//   - Crandall-125 (curve125)  : 4x32b, p = 2^125 - 9
//   - Crandall-144 (secp144k1) : 5x32b, p = 2^144 - 1869
//   - Solinas-160  (p160)      : 5x32b, p = 2^160 - 2^31 - 1
//   - Mont-160     (bn-160)    : 5x32b CIOS, R = 2^160
//   - Solinas-192  (p192)      : 6x32b, p = 2^192 - 2^64 - 1
//
// All reduction routines are bit-exact against formal/verify_field_ptx.py and
// tested with -Wall -Wextra -Werror in solvers/prime_mid/prime_mid_host.cpp.
#pragma once

#include "prime_mid.hpp"
#include <cstdint>

#if defined(__CUDACC__)
#define PM_HD __host__ __device__ __forceinline__
#define PM_D  __device__ __forceinline__
#else
#define PM_HD inline
#define PM_D  inline
#endif

namespace prime_mid_32 {

template <int NL>
struct alignas(NL == 4 ? 16 : 8) Fe32 {
    uint32_t v[NL];
};

using Fe128 = Fe32<4>;
using Fe160 = Fe32<5>;
using Fe192_32 = Fe32<6>;

// ---------------- conversion helpers with prime_mid::Fe192 ----------------
template <int NL>
PM_HD Fe32<NL> fe_from_fe192(const prime_mid::Fe192& a) noexcept {
    Fe32<NL> r{};
    for (int i = 0; i < NL; ++i) {
        int w = i >> 1;
        if (w < 3) r.v[i] = (i & 1) ? static_cast<uint32_t>(a.v[w] >> 32)
                                    : static_cast<uint32_t>(a.v[w]);
    }
    return r;
}

template <int NL>
PM_HD prime_mid::Fe192 fe_to_fe192(const Fe32<NL>& a) noexcept {
    prime_mid::Fe192 r{};
    for (int i = 0; i < NL; ++i) {
        int w = i >> 1;
        if (w < 3) {
            if (i & 1) r.v[w] |= (static_cast<uint64_t>(a.v[i]) << 32);
            else       r.v[w] |= static_cast<uint64_t>(a.v[i]);
        }
    }
    return r;
}

template <int NL>
PM_HD bool fe32_is_zero(Fe32<NL> a) noexcept {
    uint32_t o = 0u;
    for (int i = 0; i < NL; ++i) o |= a.v[i];
    return o == 0u;
}

template <int NL>
PM_HD bool fe32_eq(Fe32<NL> a, Fe32<NL> b) noexcept {
    uint32_t d = 0u;
    for (int i = 0; i < NL; ++i) d |= (a.v[i] ^ b.v[i]);
    return d == 0u;
}

template <int NL>
PM_HD int fe32_cmp(Fe32<NL> a, Fe32<NL> b) noexcept {
    for (int i = NL - 1; i >= 0; --i) {
        if (a.v[i] != b.v[i]) return a.v[i] < b.v[i] ? -1 : 1;
    }
    return 0;
}

template <int NL>
PM_HD Fe32<NL> fe32_zero() noexcept {
    Fe32<NL> r{};
    for (int i = 0; i < NL; ++i) r.v[i] = 0u;
    return r;
}

template <int NL>
PM_HD Fe32<NL> fe32_one() noexcept {
    Fe32<NL> r = fe32_zero<NL>();
    r.v[0] = 1u;
    return r;
}

// Generic 32-bit multi-limb add/sub/mul
template <int NL>
PM_HD uint32_t add_raw32(Fe32<NL> a, Fe32<NL> b, Fe32<NL>& r) noexcept {
    uint64_t c = 0ULL;
    for (int i = 0; i < NL; ++i) {
        c += static_cast<uint64_t>(a.v[i]) + b.v[i];
        r.v[i] = static_cast<uint32_t>(c);
        c >>= 32;
    }
    return static_cast<uint32_t>(c);
}

template <int NL>
PM_HD uint32_t sub_raw32(Fe32<NL> a, Fe32<NL> b, Fe32<NL>& r) noexcept {
    uint64_t bw = 0ULL;
    for (int i = 0; i < NL; ++i) {
        uint64_t ai = a.v[i];
        uint64_t sub = static_cast<uint64_t>(b.v[i]) + bw;
        if (ai >= sub) {
            r.v[i] = static_cast<uint32_t>(ai - sub);
            bw = 0ULL;
        } else {
            r.v[i] = static_cast<uint32_t>((1ULL << 32) + ai - sub);
            bw = 1ULL;
        }
    }
    return static_cast<uint32_t>(bw);
}

template <int NL>
PM_HD void mul_nxn32(Fe32<NL> a, Fe32<NL> b, uint32_t t[2 * NL]) noexcept {
    for (int i = 0; i < 2 * NL; ++i) t[i] = 0u;
    for (int i = 0; i < NL; ++i) {
        uint64_t c = 0ULL;
        for (int j = 0; j < NL; ++j) {
            c += static_cast<uint64_t>(a.v[i]) * b.v[j] + t[i + j];
            t[i + j] = static_cast<uint32_t>(c);
            c >>= 32;
        }
        t[i + NL] = static_cast<uint32_t>(c);
    }
}

template <int NL>
PM_HD Fe32<NL> canon_sub32(Fe32<NL> a, Fe32<NL> p) noexcept {
    if (fe32_cmp(a, p) < 0) return a;
    Fe32<NL> r{};
    sub_raw32(a, p, r);
    return r;
}

constexpr uint32_t compute_neg_inv32(uint32_t p0) noexcept {
    uint32_t x = p0;
    for (int i = 0; i < 5; ++i) x *= (2u - p0 * x);
    return 0u - x;
}

// ============================================================================
// 1. Crandall-125 (curve125): 4x32b, p = 2^125 - 9
// ============================================================================
struct Crandall125 {
    static constexpr int NL = 4;
    static constexpr int K30 = 5;
    static constexpr bool IS_MONT = false;
    static constexpr uint32_t P0 = 0xfffffff7u;
    static constexpr uint32_t P1 = 0xffffffffu;
    static constexpr uint32_t P2 = 0xffffffffu;
    static constexpr uint32_t P3 = 0x1fffffffu;
    static constexpr uint32_t C  = 9u;
    static constexpr Fe128 P = {{P0, P1, P2, P3}};
    static constexpr Fe128 ONE = {{1u, 0u, 0u, 0u}};
    PM_HD static Fe128 to_field(Fe128 a) noexcept { return canon(a); }
    PM_HD static Fe128 from_field(Fe128 a) noexcept { return canon(a); }

    PM_HD static Fe128 canon(Fe128 a) noexcept {
#if defined(__CUDA_ARCH__)
        uint32_t s0, s1, s2, s3;
        asm("add.cc.u32  %0, %4, 9;\n\t"
            "addc.cc.u32 %1, %5, 0;\n\t"
            "addc.cc.u32 %2, %6, 0;\n\t"
            "addc.u32    %3, %7, 0;"
            : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3)
            : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]));
        return (s3 >> 29) ? Fe128{{s0, s1, s2, s3 & 0x1fffffffu}} : a;
#else
        return canon_sub32(a, P);
#endif
    }

    // Precondition: inputs a, b must be canonical in [0, p).
    PM_HD static Fe128 add(Fe128 a, Fe128 b) noexcept {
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
        return (t3 >> 29) ? Fe128{{t0, t1, t2, t3 & 0x1fffffffu}} : Fe128{{s0, s1, s2, s3}};
#else
        Fe128 s{};
        add_raw32(a, b, s);
        return canon(s);
#endif
    }

    PM_HD static Fe128 sub(Fe128 a, Fe128 b) noexcept {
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
        Fe128 r{};
        if (sub_raw32(a, b, r)) add_raw32(r, P, r);
        return r;
#endif
    }

    PM_HD static Fe128 neg(Fe128 a) noexcept {
        return fe32_is_zero(a) ? a : sub(fe32_zero<4>(), a);
    }

    PM_HD static Fe128 fold_lz(const uint32_t t[8]) noexcept {
#if defined(__CUDA_ARCH__)
        uint32_t t0 = t[0], t1 = t[1], t2 = t[2], t3 = t[3] & 0x1fffffffu;
        uint32_t h0 = __funnelshift_r(t[3], t[4], 29);
        uint32_t h1 = __funnelshift_r(t[4], t[5], 29);
        uint32_t h2 = __funnelshift_r(t[5], t[6], 29);
        uint32_t h3 = __funnelshift_r(t[6], t[7], 29);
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
        uint32_t ov = (cy << 3) | (t3 >> 29);
        t3 &= 0x1fffffffu;
        asm("mad.lo.cc.u32 %0, %4, 9, %0;\n\t"
            "addc.cc.u32   %1, %1, 0;\n\t"
            "addc.cc.u32   %2, %2, 0;\n\t"
            "addc.u32      %3, %3, 0;"
            : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3)
            : "r"(ov));
        uint32_t ov2 = t3 >> 29;
        t3 &= 0x1fffffffu;
        uint32_t add9 = ov2 ? 9u : 0u;
        asm("add.cc.u32  %0, %0, %4;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.u32    %3, %3, 0;"
            : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3)
            : "r"(add9));
        return {{t0, t1, t2, t3}};
#else
        uint32_t h0 = (t[3] >> 29) | (t[4] << 3);
        uint32_t h1 = (t[4] >> 29) | (t[5] << 3);
        uint32_t h2 = (t[5] >> 29) | (t[6] << 3);
        uint32_t h3 = (t[6] >> 29) | (t[7] << 3);
        uint64_t c = static_cast<uint64_t>(t[0]) + static_cast<uint64_t>(h0) * C;
        uint32_t s0 = static_cast<uint32_t>(c); c >>= 32;
        c += static_cast<uint64_t>(t[1]) + static_cast<uint64_t>(h1) * C;
        uint32_t s1 = static_cast<uint32_t>(c); c >>= 32;
        c += static_cast<uint64_t>(t[2]) + static_cast<uint64_t>(h2) * C;
        uint32_t s2 = static_cast<uint32_t>(c); c >>= 32;
        c += static_cast<uint64_t>(t[3] & 0x1fffffffu) + static_cast<uint64_t>(h3) * C;
        uint32_t s3 = static_cast<uint32_t>(c);
        uint64_t ov = (c >> 29);
        c = static_cast<uint64_t>(s0) + ov * C;
        uint32_t r0 = static_cast<uint32_t>(c); c >>= 32;
        c += s1; uint32_t r1 = static_cast<uint32_t>(c); c >>= 32;
        c += s2; uint32_t r2 = static_cast<uint32_t>(c); c >>= 32;
        c += (s3 & 0x1fffffffu);
        uint32_t r3 = static_cast<uint32_t>(c);
        uint32_t ov2 = r3 >> 29;
        if (ov2) {
            c = static_cast<uint64_t>(r0) + static_cast<uint64_t>(ov2) * C;
            r0 = static_cast<uint32_t>(c); c >>= 32;
            c += r1; r1 = static_cast<uint32_t>(c); c >>= 32;
            c += r2; r2 = static_cast<uint32_t>(c); c >>= 32;
            r3 = static_cast<uint32_t>(c + (r3 & 0x1fffffffu));
        }
        return {{r0, r1, r2, r3}};
#endif
    }

    PM_HD static Fe128 mul_lz(Fe128 a, Fe128 b) noexcept {
        uint32_t t[8];
        mul_nxn32<4>(a, b, t);
        return fold_lz(t);
    }

    PM_HD static Fe128 mul(Fe128 a, Fe128 b) noexcept { return canon(mul_lz(a, b)); }
    PM_HD static Fe128 sqr(Fe128 a) noexcept { return mul(a, a); }
};

// ============================================================================
// 2. Crandall-144 (secp144k1): 5x32b, p = 2^144 - 1869
// ============================================================================
struct Crandall144 {
    static constexpr int NL = 5;
    static constexpr int K30 = 5;
    static constexpr bool IS_MONT = false;
    static constexpr uint32_t P0 = 0xfffff8b3u;
    static constexpr uint32_t P1 = 0xffffffffu;
    static constexpr uint32_t P2 = 0xffffffffu;
    static constexpr uint32_t P3 = 0xffffffffu;
    static constexpr uint32_t P4 = 0x0000ffffu;
    static constexpr uint32_t C  = 1869u;
    static constexpr Fe160 P = {{P0, P1, P2, P3, P4}};
    static constexpr Fe160 ONE = {{1u, 0u, 0u, 0u, 0u}};
    PM_HD static Fe160 to_field(Fe160 a) noexcept { return canon(a); }
    PM_HD static Fe160 from_field(Fe160 a) noexcept { return canon(a); }

    PM_HD static Fe160 canon(Fe160 a) noexcept {
#if defined(__CUDA_ARCH__)
        uint32_t s0, s1, s2, s3, s4;
        asm("add.cc.u32  %0, %5, 1869;\n\t"
            "addc.cc.u32 %1, %6, 0;\n\t"
            "addc.cc.u32 %2, %7, 0;\n\t"
            "addc.cc.u32 %3, %8, 0;\n\t"
            "addc.u32    %4, %9, 0;"
            : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3), "=&r"(s4)
            : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(a.v[4]));
        return (s4 >> 16) ? Fe160{{s0, s1, s2, s3, s4 & 0xffffu}} : a;
#else
        return canon_sub32(a, P);
#endif
    }

    // Precondition: inputs a, b must be canonical in [0, p).
    PM_HD static Fe160 add(Fe160 a, Fe160 b) noexcept {
#if defined(__CUDA_ARCH__)
        uint32_t s0, s1, s2, s3, s4, t0, t1, t2, t3, t4;
        asm("add.cc.u32  %0, %5, %10;\n\t"
            "addc.cc.u32 %1, %6, %11;\n\t"
            "addc.cc.u32 %2, %7, %12;\n\t"
            "addc.cc.u32 %3, %8, %13;\n\t"
            "addc.u32    %4, %9, %14;"
            : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3), "=&r"(s4)
            : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(a.v[4]),
              "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]), "r"(b.v[4]));
        asm("add.cc.u32  %0, %5, 1869;\n\t"
            "addc.cc.u32 %1, %6, 0;\n\t"
            "addc.cc.u32 %2, %7, 0;\n\t"
            "addc.cc.u32 %3, %8, 0;\n\t"
            "addc.u32    %4, %9, 0;"
            : "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(t3), "=&r"(t4)
            : "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4));
        return (t4 >> 16) ? Fe160{{t0, t1, t2, t3, t4 & 0xffffu}} : Fe160{{s0, s1, s2, s3, s4}};
#else
        Fe160 s{};
        add_raw32(a, b, s);
        return canon(s);
#endif
    }

    PM_HD static Fe160 sub(Fe160 a, Fe160 b) noexcept {
#if defined(__CUDA_ARCH__)
        uint32_t d0, d1, d2, d3, d4, br;
        asm("sub.cc.u32  %0, %6, %11;\n\t"
            "subc.cc.u32 %1, %7, %12;\n\t"
            "subc.cc.u32 %2, %8, %13;\n\t"
            "subc.cc.u32 %3, %9, %14;\n\t"
            "subc.cc.u32 %4, %10, %15;\n\t"
            "subc.u32    %5, 0, 0;"
            : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=&r"(d4), "=r"(br)
            : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(a.v[4]),
              "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]), "r"(b.v[4]));
        uint32_t subc = br & 1869u;
        asm("sub.cc.u32  %0, %0, %5;\n\t"
            "subc.cc.u32 %1, %1, 0;\n\t"
            "subc.cc.u32 %2, %2, 0;\n\t"
            "subc.cc.u32 %3, %3, 0;\n\t"
            "subc.u32    %4, %4, 0;"
            : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3), "+r"(d4)
            : "r"(subc));
        return {{d0, d1, d2, d3, d4 & 0xffffu}};
#else
        Fe160 r{};
        if (sub_raw32(a, b, r)) add_raw32(r, P, r);
        return r;
#endif
    }

    PM_HD static Fe160 neg(Fe160 a) noexcept {
        return fe32_is_zero(a) ? a : sub(fe32_zero<5>(), a);
    }

    // Fold 10x32b (t[0..8] + t[9]==0 for inputs < 2^144, or up to full 10 limbs < 2^288)
    PM_HD static Fe160 fold_lz(const uint32_t t[10]) noexcept {
#if defined(__CUDA_ARCH__)
        uint32_t r0 = t[0], r1 = t[1], r2 = t[2], r3 = t[3], r4 = t[4] & 0xffffu;
        uint32_t h0 = __funnelshift_r(t[4], t[5], 16);
        uint32_t h1 = __funnelshift_r(t[5], t[6], 16);
        uint32_t h2 = __funnelshift_r(t[6], t[7], 16);
        uint32_t h3 = __funnelshift_r(t[7], t[8], 16);
        uint32_t h4 = __funnelshift_r(t[8], t[9], 16);
        uint32_t cy;
        asm("{\n\t"
            "mad.lo.cc.u32  %0, %6,  1869, %0;\n\t"
            "madc.lo.cc.u32 %1, %7,  1869, %1;\n\t"
            "madc.lo.cc.u32 %2, %8,  1869, %2;\n\t"
            "madc.lo.cc.u32 %3, %9,  1869, %3;\n\t"
            "madc.lo.cc.u32 %4, %10, 1869, %4;\n\t"
            "addc.u32       %5, 0, 0;\n\t"
            "mad.hi.cc.u32  %1, %6,  1869, %1;\n\t"
            "madc.hi.cc.u32 %2, %7,  1869, %2;\n\t"
            "madc.hi.cc.u32 %3, %8,  1869, %3;\n\t"
            "madc.hi.cc.u32 %4, %9,  1869, %4;\n\t"
            "madc.hi.u32    %5, %10, 1869, %5;\n\t"
            "}"
            : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3), "+&r"(r4), "=&r"(cy)
            : "r"(h0), "r"(h1), "r"(h2), "r"(h3), "r"(h4));
        uint32_t ov = (cy << 16) | (r4 >> 16); // < 1870
        r4 &= 0xffffu;
        asm("mad.lo.cc.u32 %0, %5, 1869, %0;\n\t"
            "addc.cc.u32   %1, %1, 0;\n\t"
            "addc.cc.u32   %2, %2, 0;\n\t"
            "addc.cc.u32   %3, %3, 0;\n\t"
            "addc.u32      %4, %4, 0;"
            : "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3), "+r"(r4)
            : "r"(ov));
        uint32_t ov2 = r4 >> 16; // 0 or 1
        r4 &= 0xffffu;
        uint32_t addc = ov2 ? 1869u : 0u;
        asm("add.cc.u32  %0, %0, %5;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.u32    %4, %4, 0;"
            : "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3), "+r"(r4)
            : "r"(addc));
        return {{r0, r1, r2, r3, r4}};
#else
        uint32_t h0 = (t[4] >> 16) | (t[5] << 16);
        uint32_t h1 = (t[5] >> 16) | (t[6] << 16);
        uint32_t h2 = (t[6] >> 16) | (t[7] << 16);
        uint32_t h3 = (t[7] >> 16) | (t[8] << 16);
        uint32_t h4 = (t[8] >> 16) | (t[9] << 16);
        uint64_t c = static_cast<uint64_t>(t[0]) + static_cast<uint64_t>(h0) * C;
        uint32_t s0 = static_cast<uint32_t>(c); c >>= 32;
        c += static_cast<uint64_t>(t[1]) + static_cast<uint64_t>(h1) * C;
        uint32_t s1 = static_cast<uint32_t>(c); c >>= 32;
        c += static_cast<uint64_t>(t[2]) + static_cast<uint64_t>(h2) * C;
        uint32_t s2 = static_cast<uint32_t>(c); c >>= 32;
        c += static_cast<uint64_t>(t[3]) + static_cast<uint64_t>(h3) * C;
        uint32_t s3 = static_cast<uint32_t>(c); c >>= 32;
        c += static_cast<uint64_t>(t[4] & 0xffffu) + static_cast<uint64_t>(h4) * C;
        uint32_t s4 = static_cast<uint32_t>(c);
        uint64_t ov = c >> 16;
        c = static_cast<uint64_t>(s0) + ov * C;
        uint32_t r0 = static_cast<uint32_t>(c); c >>= 32;
        c += s1; uint32_t r1 = static_cast<uint32_t>(c); c >>= 32;
        c += s2; uint32_t r2 = static_cast<uint32_t>(c); c >>= 32;
        c += s3; uint32_t r3 = static_cast<uint32_t>(c); c >>= 32;
        c += (s4 & 0xffffu);
        uint32_t r4 = static_cast<uint32_t>(c);
        uint32_t ov2 = r4 >> 16;
        if (ov2) {
            c = static_cast<uint64_t>(r0) + static_cast<uint64_t>(ov2) * C;
            r0 = static_cast<uint32_t>(c); c >>= 32;
            c += r1; r1 = static_cast<uint32_t>(c); c >>= 32;
            c += r2; r2 = static_cast<uint32_t>(c); c >>= 32;
            c += r3; r3 = static_cast<uint32_t>(c); c >>= 32;
            r4 = static_cast<uint32_t>(c + (r4 & 0xffffu));
        }
        return {{r0, r1, r2, r3, r4}};
#endif
    }

    PM_HD static Fe160 mul_lz(Fe160 a, Fe160 b) noexcept {
        uint32_t t[10];
        mul_nxn32<5>(a, b, t);
        return fold_lz(t);
    }

    PM_HD static Fe160 mul(Fe160 a, Fe160 b) noexcept { return canon(mul_lz(a, b)); }
    PM_HD static Fe160 sqr(Fe160 a) noexcept { return mul(a, a); }
};

// ============================================================================
// 3. Solinas-160 (p160): 5x32b, p = 2^160 - 2^31 - 1 (ZERO-mul reduction!)
// ============================================================================
struct Solinas160 {
    static constexpr int NL = 5;
    static constexpr int K30 = 6;
    static constexpr bool IS_MONT = false;
    static constexpr uint32_t P0 = 0x7fffffffu;
    static constexpr uint32_t P1 = 0xffffffffu;
    static constexpr uint32_t P2 = 0xffffffffu;
    static constexpr uint32_t P3 = 0xffffffffu;
    static constexpr uint32_t P4 = 0xffffffffu;
    static constexpr uint32_t C  = 0x80000001u; // 2^31 + 1
    static constexpr Fe160 P = {{P0, P1, P2, P3, P4}};
    static constexpr Fe160 ONE = {{1u, 0u, 0u, 0u, 0u}};
    PM_HD static Fe160 to_field(Fe160 a) noexcept { return canon(a); }
    PM_HD static Fe160 from_field(Fe160 a) noexcept { return canon(a); }

    PM_HD static Fe160 canon(Fe160 a) noexcept {
#if defined(__CUDA_ARCH__)
        uint32_t t0, t1, t2, t3, t4, cy;
        asm("add.cc.u32  %0, %6, %11;\n\t"
            "addc.cc.u32 %1, %7, 0;\n\t"
            "addc.cc.u32 %2, %8, 0;\n\t"
            "addc.cc.u32 %3, %9, 0;\n\t"
            "addc.cc.u32 %4, %10, 0;\n\t"
            "addc.u32    %5, 0, 0;"
            : "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(t3), "=&r"(t4), "=&r"(cy)
            : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(a.v[4]), "r"(C));
        return cy ? Fe160{{t0, t1, t2, t3, t4}} : a;
#else
        return canon_sub32(a, P);
#endif
    }

    // Precondition: inputs a, b must be canonical in [0, p).
    PM_HD static Fe160 add(Fe160 a, Fe160 b) noexcept {
#if defined(__CUDA_ARCH__)
        uint32_t s0, s1, s2, s3, s4, cy;
        asm("add.cc.u32  %0, %6, %11;\n\t"
            "addc.cc.u32 %1, %7, %12;\n\t"
            "addc.cc.u32 %2, %8, %13;\n\t"
            "addc.cc.u32 %3, %9, %14;\n\t"
            "addc.cc.u32 %4, %10, %15;\n\t"
            "addc.u32    %5, 0, 0;"
            : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3), "=&r"(s4), "=&r"(cy)
            : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(a.v[4]),
              "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]), "r"(b.v[4]));
        uint32_t addc = cy ? C : 0u;
        asm("add.cc.u32  %0, %0, %5;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.u32    %4, %4, 0;"
            : "+r"(s0), "+r"(s1), "+r"(s2), "+r"(s3), "+r"(s4)
            : "r"(addc));
        return canon(Fe160{{s0, s1, s2, s3, s4}});
#else
        Fe160 s{};
        uint32_t cy = add_raw32(a, b, s);
        if (cy) {
            Fe160 cv = {{C, 0u, 0u, 0u, 0u}};
            add_raw32(s, cv, s);
        }
        return canon(s);
#endif
    }

    PM_HD static Fe160 sub(Fe160 a, Fe160 b) noexcept {
#if defined(__CUDA_ARCH__)
        uint32_t d0, d1, d2, d3, d4, br;
        asm("sub.cc.u32  %0, %6, %11;\n\t"
            "subc.cc.u32 %1, %7, %12;\n\t"
            "subc.cc.u32 %2, %8, %13;\n\t"
            "subc.cc.u32 %3, %9, %14;\n\t"
            "subc.cc.u32 %4, %10, %15;\n\t"
            "subc.u32    %5, 0, 0;"
            : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=&r"(d4), "=r"(br)
            : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(a.v[4]),
              "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]), "r"(b.v[4]));
        uint32_t subc = br & C;
        asm("sub.cc.u32  %0, %0, %5;\n\t"
            "subc.cc.u32 %1, %1, 0;\n\t"
            "subc.cc.u32 %2, %2, 0;\n\t"
            "subc.cc.u32 %3, %3, 0;\n\t"
            "subc.u32    %4, %4, 0;"
            : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3), "+r"(d4)
            : "r"(subc));
        return {{d0, d1, d2, d3, d4}};
#else
        Fe160 r{};
        if (sub_raw32(a, b, r)) add_raw32(r, P, r);
        return r;
#endif
    }

    PM_HD static Fe160 neg(Fe160 a) noexcept {
        return fe32_is_zero(a) ? a : sub(fe32_zero<5>(), a);
    }

    // Zero-multiplication Solinas-160 fold: t[0..9] -> Fe160 in [0, 2^160)
    PM_HD static Fe160 fold_lz(const uint32_t t[10]) noexcept {
        const uint32_t h0 = t[5], h1 = t[6], h2 = t[7], h3 = t[8], h4 = t[9];
        const uint32_t s0 = (h0 << 31);
        const uint32_t s1 = (h0 >> 1) | (h1 << 31);
        const uint32_t s2 = (h1 >> 1) | (h2 << 31);
        const uint32_t s3 = (h2 >> 1) | (h3 << 31);
        const uint32_t s4 = (h3 >> 1) | (h4 << 31);
        const uint32_t s5 = (h4 >> 1);
#if defined(__CUDA_ARCH__)
        uint32_t r0 = t[0], r1 = t[1], r2 = t[2], r3 = t[3], r4 = t[4], r5 = s5;
        asm("add.cc.u32  %0, %0, %6;\n\t"
            "addc.cc.u32 %1, %1, %7;\n\t"
            "addc.cc.u32 %2, %2, %8;\n\t"
            "addc.cc.u32 %3, %3, %9;\n\t"
            "addc.cc.u32 %4, %4, %10;\n\t"
            "addc.u32    %5, %5, 0;\n\t"
            "add.cc.u32  %0, %0, %11;\n\t"
            "addc.cc.u32 %1, %1, %12;\n\t"
            "addc.cc.u32 %2, %2, %13;\n\t"
            "addc.cc.u32 %3, %3, %14;\n\t"
            "addc.cc.u32 %4, %4, %15;\n\t"
            "addc.u32    %5, %5, 0;"
            : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3), "+&r"(r4), "+&r"(r5)
            : "r"(h0), "r"(h1), "r"(h2), "r"(h3), "r"(h4),
              "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4));
        const uint32_t f0 = r5;
        const uint32_t f1 = r5 << 31;
        const uint32_t f2 = r5 >> 1;
        uint32_t ov;
        asm("add.cc.u32  %0, %0, %6;\n\t"
            "addc.cc.u32 %1, %1, %7;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.u32    %5, 0, 0;\n\t"
            "add.cc.u32  %0, %0, %8;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.u32    %5, %5, 0;"
            : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3), "+&r"(r4), "=&r"(ov)
            : "r"(f0), "r"(f2), "r"(f1));
        uint32_t addc = ov ? C : 0u; // ov is 0 or 1
        asm("add.cc.u32  %0, %0, %5;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.u32    %4, %4, 0;"
            : "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3), "+r"(r4)
            : "r"(addc));
        return {{r0, r1, r2, r3, r4}};
#else
        uint64_t c = static_cast<uint64_t>(t[0]) + h0 + s0;
        uint32_t r0 = static_cast<uint32_t>(c); c >>= 32;
        c += static_cast<uint64_t>(t[1]) + h1 + s1;
        uint32_t r1 = static_cast<uint32_t>(c); c >>= 32;
        c += static_cast<uint64_t>(t[2]) + h2 + s2;
        uint32_t r2 = static_cast<uint32_t>(c); c >>= 32;
        c += static_cast<uint64_t>(t[3]) + h3 + s3;
        uint32_t r3 = static_cast<uint32_t>(c); c >>= 32;
        c += static_cast<uint64_t>(t[4]) + h4 + s4;
        uint32_t r4 = static_cast<uint32_t>(c); c >>= 32;
        uint32_t r5 = static_cast<uint32_t>(c + s5);
        // Fold r5 * (2^31 + 1)
        c = static_cast<uint64_t>(r0) + r5 + (r5 << 31);
        r0 = static_cast<uint32_t>(c); c >>= 32;
        c += static_cast<uint64_t>(r1) + (r5 >> 1);
        r1 = static_cast<uint32_t>(c); c >>= 32;
        c += r2; r2 = static_cast<uint32_t>(c); c >>= 32;
        c += r3; r3 = static_cast<uint32_t>(c); c >>= 32;
        c += r4; r4 = static_cast<uint32_t>(c); c >>= 32;
        if (c) {
            uint64_t k = static_cast<uint64_t>(r0) + C;
            r0 = static_cast<uint32_t>(k); k >>= 32;
            k += r1; r1 = static_cast<uint32_t>(k); k >>= 32;
            k += r2; r2 = static_cast<uint32_t>(k); k >>= 32;
            k += r3; r3 = static_cast<uint32_t>(k); k >>= 32;
            r4 = static_cast<uint32_t>(k + r4);
        }
        return {{r0, r1, r2, r3, r4}};
#endif
    }

    PM_HD static Fe160 mul_lz(Fe160 a, Fe160 b) noexcept {
        uint32_t t[10];
        mul_nxn32<5>(a, b, t);
        return fold_lz(t);
    }

    PM_HD static Fe160 mul(Fe160 a, Fe160 b) noexcept { return canon(mul_lz(a, b)); }
    PM_HD static Fe160 sqr(Fe160 a) noexcept { return mul(a, a); }
};

// ============================================================================
// 4. Mont-160 (bn-160): 5x32b CIOS Montgomery, R = 2^160
// ============================================================================
struct Mont160 {
    static constexpr int NL = 5;
    static constexpr int K30 = 6;
    static constexpr bool IS_MONT = true;
    // bn-160: p = 0xffffffda48afd02cccf4fe550dc1ddf3f4046e43
    static constexpr uint32_t P0 = 0xf4046e43u;
    static constexpr uint32_t P1 = 0x0dc1ddf3u;
    static constexpr uint32_t P2 = 0xccf4fe55u;
    static constexpr uint32_t P3 = 0x48afd02cu;
    static constexpr uint32_t P4 = 0xffffffdau;
    static constexpr Fe160 P = {{P0, P1, P2, P3, P4}};
    // -p^{-1} mod 2^32 (computed via Newton: p0 * (-pinv) == -1 mod 2^32)
    static constexpr uint32_t PINV32 = compute_neg_inv32(P0);
    // 2^160 mod p, 2^320 mod p, 2^480 mod p
    static constexpr Fe160 ONE_MONT = {{0x0bfb91bdu, 0xf23e220cu, 0x330b01aau, 0xb7502fd3u, 0x00000025u}};
    static constexpr Fe160 ONE      = ONE_MONT;
    static constexpr Fe160 R2_MONT  = {{0x03f323f9u, 0x157fdc37u, 0x24184e1eu, 0xd9e80df4u, 0xcaaea936u}};
    static constexpr Fe160 R3_MONT  = {{0x664f8a95u, 0xb8a103f8u, 0x989b1911u, 0xcd2d2102u, 0x7958a31au}};

    PM_HD static Fe160 canon(Fe160 a) noexcept {
        if (fe32_cmp(a, P) >= 0) sub_raw32(a, P, a);
        return a;
    }
    PM_HD static Fe160 to_field(Fe160 a) noexcept { return mul(a, R2_MONT); }
    PM_HD static Fe160 from_field(Fe160 a) noexcept { return mul(a, fe32_one<5>()); }
    PM_HD static Fe160 mul_lz(Fe160 a, Fe160 b) noexcept { return mul(a, b); }

    // Precondition: inputs a, b must be canonical in [0, p).
    PM_HD static Fe160 add(Fe160 a, Fe160 b) noexcept {
        Fe160 s{};
        uint32_t cy = add_raw32(a, b, s);
        if (cy || fe32_cmp(s, P) >= 0) sub_raw32(s, P, s);
        return s;
    }

    PM_HD static Fe160 sub(Fe160 a, Fe160 b) noexcept {
        Fe160 r{};
        if (sub_raw32(a, b, r)) add_raw32(r, P, r);
        return r;
    }

    PM_HD static Fe160 neg(Fe160 a) noexcept {
        return fe32_is_zero(a) ? a : sub(fe32_zero<5>(), a);
    }

    PM_HD static Fe160 mul(Fe160 a, Fe160 b) noexcept {
        uint32_t t[6] = {0u, 0u, 0u, 0u, 0u, 0u};
        const uint32_t pv[5] = {P0, P1, P2, P3, P4};
        for (int i = 0; i < 5; ++i) {
            uint64_t c = 0ULL;
            for (int j = 0; j < 5; ++j) {
                c += static_cast<uint64_t>(a.v[i]) * b.v[j] + t[j];
                t[j] = static_cast<uint32_t>(c);
                c >>= 32;
            }
            uint64_t top = static_cast<uint64_t>(t[5]) + c;
            t[5] = static_cast<uint32_t>(top);
            uint32_t t6 = static_cast<uint32_t>(top >> 32);

            const uint32_t m = t[0] * PINV32;
            uint64_t d = static_cast<uint64_t>(m) * pv[0] + t[0];
            d >>= 32;
            for (int j = 1; j < 5; ++j) {
                d += static_cast<uint64_t>(m) * pv[j] + t[j];
                t[j - 1] = static_cast<uint32_t>(d);
                d >>= 32;
            }
            d += t[5];
            t[4] = static_cast<uint32_t>(d);
            t[5] = t6 + static_cast<uint32_t>(d >> 32);
        }
        Fe160 r = {{t[0], t[1], t[2], t[3], t[4]}};
        if (t[5] || fe32_cmp(r, P) >= 0) sub_raw32(r, P, r);
        return r;
    }

    PM_HD static Fe160 sqr(Fe160 a) noexcept { return mul(a, a); }
};

// ============================================================================
// 5. Solinas-192 (p192): 6x32b, p = 2^192 - 2^64 - 1 (ZERO-mul reduction!)
// ============================================================================
struct Solinas192 {
    static constexpr int NL = 6;
    static constexpr int K30 = 7;
    static constexpr bool IS_MONT = false;
    static constexpr uint32_t P0 = 0xffffffffu;
    static constexpr uint32_t P1 = 0xffffffffu;
    static constexpr uint32_t P2 = 0xfffffffeu;
    static constexpr uint32_t P3 = 0xffffffffu;
    static constexpr uint32_t P4 = 0xffffffffu;
    static constexpr uint32_t P5 = 0xffffffffu;
    static constexpr Fe192_32 P = {{P0, P1, P2, P3, P4, P5}};
    static constexpr Fe192_32 ONE = {{1u, 0u, 0u, 0u, 0u, 0u}};
    PM_HD static Fe192_32 to_field(Fe192_32 a) noexcept { return canon(a); }
    PM_HD static Fe192_32 from_field(Fe192_32 a) noexcept { return canon(a); }

    PM_HD static Fe192_32 canon(Fe192_32 a) noexcept {
#if defined(__CUDA_ARCH__)
        uint32_t t0, t1, t2, t3, t4, t5, cy;
        asm("add.cc.u32  %0, %7, 1;\n\t"
            "addc.cc.u32 %1, %8, 0;\n\t"
            "addc.cc.u32 %2, %9, 1;\n\t"
            "addc.cc.u32 %3, %10, 0;\n\t"
            "addc.cc.u32 %4, %11, 0;\n\t"
            "addc.cc.u32 %5, %12, 0;\n\t"
            "addc.u32    %6, 0, 0;"
            : "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(t3), "=&r"(t4), "=&r"(t5), "=&r"(cy)
            : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(a.v[4]), "r"(a.v[5]));
        return cy ? Fe192_32{{t0, t1, t2, t3, t4, t5}} : a;
#else
        return canon_sub32(a, P);
#endif
    }

    PM_HD static Fe192_32 add(Fe192_32 a, Fe192_32 b) noexcept {
#if defined(__CUDA_ARCH__)
        uint32_t s0, s1, s2, s3, s4, s5, cy;
        asm("add.cc.u32  %0, %7,  %13;\n\t"
            "addc.cc.u32 %1, %8,  %14;\n\t"
            "addc.cc.u32 %2, %9,  %15;\n\t"
            "addc.cc.u32 %3, %10, %16;\n\t"
            "addc.cc.u32 %4, %11, %17;\n\t"
            "addc.cc.u32 %5, %12, %18;\n\t"
            "addc.u32    %6, 0, 0;"
            : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3), "=&r"(s4), "=&r"(s5), "=&r"(cy)
            : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(a.v[4]), "r"(a.v[5]),
              "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]), "r"(b.v[4]), "r"(b.v[5]));
        uint32_t c_add = cy ? 1u : 0u;
        asm("add.cc.u32  %0, %0, %6;\n\t"
            "addc.cc.u32 %1, %1, 0;\n\t"
            "addc.cc.u32 %2, %2, %6;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.u32    %5, %5, 0;"
            : "+r"(s0), "+r"(s1), "+r"(s2), "+r"(s3), "+r"(s4), "+r"(s5)
            : "r"(c_add));
        return canon(Fe192_32{{s0, s1, s2, s3, s4, s5}});
#else
        Fe192_32 s{};
        uint32_t cy = add_raw32(a, b, s);
        if (cy) {
            Fe192_32 c1 = {{1u, 0u, 1u, 0u, 0u, 0u}};
            add_raw32(s, c1, s);
        }
        return canon(s);
#endif
    }

    PM_HD static Fe192_32 sub(Fe192_32 a, Fe192_32 b) noexcept {
#if defined(__CUDA_ARCH__)
        uint32_t d0, d1, d2, d3, d4, d5, br;
        asm("sub.cc.u32  %0, %7,  %13;\n\t"
            "subc.cc.u32 %1, %8,  %14;\n\t"
            "subc.cc.u32 %2, %9,  %15;\n\t"
            "subc.cc.u32 %3, %10, %16;\n\t"
            "subc.cc.u32 %4, %11, %17;\n\t"
            "subc.cc.u32 %5, %12, %18;\n\t"
            "subc.u32    %6, 0, 0;"
            : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=&r"(d4), "=&r"(d5), "=r"(br)
            : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(a.v[4]), "r"(a.v[5]),
              "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]), "r"(b.v[4]), "r"(b.v[5]));
        uint32_t sub1 = br & 1u;
        asm("sub.cc.u32  %0, %0, %6;\n\t"
            "subc.cc.u32 %1, %1, 0;\n\t"
            "subc.cc.u32 %2, %2, %6;\n\t"
            "subc.cc.u32 %3, %3, 0;\n\t"
            "subc.cc.u32 %4, %4, 0;\n\t"
            "subc.u32    %5, %5, 0;"
            : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3), "+r"(d4), "+r"(d5)
            : "r"(sub1));
        return {{d0, d1, d2, d3, d4, d5}};
#else
        Fe192_32 r{};
        if (sub_raw32(a, b, r)) add_raw32(r, P, r);
        return r;
#endif
    }

    PM_HD static Fe192_32 neg(Fe192_32 a) noexcept {
        return fe32_is_zero(a) ? a : sub(fe32_zero<6>(), a);
    }

    PM_HD static Fe192_32 fold_lz(const uint32_t t[12]) noexcept {
#if defined(__CUDA_ARCH__)
        uint32_t r0 = t[0], r1 = t[1], r2 = t[2], r3 = t[3], r4 = t[4], r5 = t[5], ov;
        asm("add.cc.u32  %0, %0, %7;\n\t"
            "addc.cc.u32 %1, %1, %8;\n\t"
            "addc.cc.u32 %2, %2, %7;\n\t"
            "addc.cc.u32 %3, %3, %8;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.u32    %6, 0, 0;\n\t"
            "add.cc.u32  %2, %2, %9;\n\t"
            "addc.cc.u32 %3, %3, %10;\n\t"
            "addc.cc.u32 %4, %4, %9;\n\t"
            "addc.cc.u32 %5, %5, %10;\n\t"
            "addc.u32    %6, %6, 0;\n\t"
            "add.cc.u32  %0, %0, %11;\n\t"
            "addc.cc.u32 %1, %1, %12;\n\t"
            "addc.cc.u32 %2, %2, %11;\n\t"
            "addc.cc.u32 %3, %3, %12;\n\t"
            "addc.cc.u32 %4, %4, %11;\n\t"
            "addc.cc.u32 %5, %5, %12;\n\t"
            "addc.u32    %6, %6, 0;"
            : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3), "+&r"(r4), "+&r"(r5), "=&r"(ov)
            : "r"(t[6]), "r"(t[7]), "r"(t[8]), "r"(t[9]), "r"(t[10]), "r"(t[11]));
        while (ov) {
            uint32_t ov2;
            asm("add.cc.u32  %0, %0, %7;\n\t"
                "addc.cc.u32 %1, %1, 0;\n\t"
                "addc.cc.u32 %2, %2, %7;\n\t"
                "addc.cc.u32 %3, %3, 0;\n\t"
                "addc.cc.u32 %4, %4, 0;\n\t"
                "addc.cc.u32 %5, %5, 0;\n\t"
                "addc.u32    %6, 0, 0;"
                : "+&r"(r0), "+&r"(r1), "+&r"(r2), "+&r"(r3), "+&r"(r4), "+&r"(r5), "=&r"(ov2)
                : "r"(ov));
            ov = ov2;
        }
        return {{r0, r1, r2, r3, r4, r5}};
#else
        uint64_t c0 = static_cast<uint64_t>(t[0]) + t[6] + t[10];
        uint32_t r0 = static_cast<uint32_t>(c0);
        uint64_t c1 = (c0 >> 32) + t[1] + t[7] + t[11];
        uint32_t r1 = static_cast<uint32_t>(c1);
        uint64_t c2 = (c1 >> 32) + t[2] + t[6] + t[8] + t[10];
        uint32_t r2 = static_cast<uint32_t>(c2);
        uint64_t c3 = (c2 >> 32) + t[3] + t[7] + t[9] + t[11];
        uint32_t r3 = static_cast<uint32_t>(c3);
        uint64_t c4 = (c3 >> 32) + t[4] + t[8] + t[10];
        uint32_t r4 = static_cast<uint32_t>(c4);
        uint64_t c5 = (c4 >> 32) + t[5] + t[9] + t[11];
        uint32_t r5 = static_cast<uint32_t>(c5);
        uint32_t ov = static_cast<uint32_t>(c5 >> 32);
        while (ov) {
            uint64_t k0 = static_cast<uint64_t>(r0) + ov; r0 = static_cast<uint32_t>(k0);
            uint64_t k1 = (k0 >> 32) + r1;                 r1 = static_cast<uint32_t>(k1);
            uint64_t k2 = (k1 >> 32) + r2 + ov;            r2 = static_cast<uint32_t>(k2);
            uint64_t k3 = (k2 >> 32) + r3;                 r3 = static_cast<uint32_t>(k3);
            uint64_t k4 = (k3 >> 32) + r4;                 r4 = static_cast<uint32_t>(k4);
            uint64_t k5 = (k4 >> 32) + r5;                 r5 = static_cast<uint32_t>(k5);
            ov = static_cast<uint32_t>(k5 >> 32);
        }
        return {{r0, r1, r2, r3, r4, r5}};
#endif
    }

    PM_HD static Fe192_32 mul_lz(Fe192_32 a, Fe192_32 b) noexcept {
        uint32_t t[12];
        mul_nxn32<6>(a, b, t);
        return fold_lz(t);
    }

    PM_HD static Fe192_32 mul(Fe192_32 a, Fe192_32 b) noexcept { return canon(mul_lz(a, b)); }
    PM_HD static Fe192_32 sqr(Fe192_32 a) noexcept { return mul(a, a); }
};

// ============================================================================
// 6. Pornin 2020 divsteps Modular Inversion (30-bit signed limbs, any odd p < 2^192)
// ============================================================================
template <int K30>
struct s30_vec {
    int32_t v[K30];
};

static constexpr uint32_t PORNIN_MASK30 = 0x3fffffffu;

template <int NL, int K30>
PM_HD void pack_to_s30(Fe32<NL> src, s30_vec<K30>& dst) noexcept {
    for (int i = 0; i < K30; ++i) {
        const int bit = i * 30;
        const int w = bit >> 5;
        const int sh = bit & 31;
        uint32_t lo = (w < NL) ? (src.v[w] >> sh) : 0u;
        uint32_t hi = (sh > 0 && w + 1 < NL) ? (src.v[w + 1] << (32 - sh)) : 0u;
        dst.v[i] = static_cast<int32_t>((lo | hi) & PORNIN_MASK30);
    }
}

template <int NL, int K30>
PM_HD Fe32<NL> unpack_from_s30(const s30_vec<K30>& src) noexcept {
    Fe32<NL> dst = fe32_zero<NL>();
    for (int i = 0; i < K30; ++i) {
        const int bit = i * 30;
        const int w = bit >> 5;
        const int sh = bit & 31;
        const uint32_t limb = static_cast<uint32_t>(src.v[i]);
        if (w < NL) dst.v[w] |= (limb << sh);
        if (sh > 2 && w + 1 < NL) dst.v[w + 1] |= (limb >> (32 - sh));
    }
    return dst;
}

template <int K30>
PM_HD void neg_s30(s30_vec<K30>& x) noexcept {
    int64_t c = 0;
    for (int i = 0; i < K30; ++i) {
        int64_t val = -static_cast<int64_t>(x.v[i]) + c;
        x.v[i] = (i + 1 < K30) ? (static_cast<int32_t>(val) & static_cast<int32_t>(PORNIN_MASK30))
                               : static_cast<int32_t>(val);
        c = val >> 30;
    }
}

template <int K30>
PM_HD void extract_pornin62(const s30_vec<K30>& a, const s30_vec<K30>& b,
                            uint64_t& xa, uint64_t& xb) noexcept {
    int top = K30 - 1;
    while (top > 1 && (uint32_t(a.v[top]) | uint32_t(b.v[top])) == 0u) --top;
    if (top <= 1) {
        xa = (static_cast<uint64_t>(static_cast<uint32_t>(a.v[1])) << 30) | static_cast<uint32_t>(a.v[0]);
        xb = (static_cast<uint64_t>(static_cast<uint32_t>(b.v[1])) << 30) | static_cast<uint32_t>(b.v[0]);
        return;
    }
    const uint32_t m = static_cast<uint32_t>(a.v[top]) | static_cast<uint32_t>(b.v[top]);
#if defined(__CUDA_ARCH__)
    const int bit_len = 32 - __clz(m);
#else
    const int bit_len = 32 - __builtin_clz(m);
#endif
    const int sh = bit_len - 1; // 0..29 -> top 31 bits fit in [0, 2^31)
    const uint64_t ah = (static_cast<uint64_t>(static_cast<uint32_t>(a.v[top])) << 30) |
                        static_cast<uint32_t>(a.v[top - 1]);
    const uint64_t bh = (static_cast<uint64_t>(static_cast<uint32_t>(b.v[top])) << 30) |
                        static_cast<uint32_t>(b.v[top - 1]);
    const uint32_t at = static_cast<uint32_t>(ah >> sh);
    const uint32_t bt = static_cast<uint32_t>(bh >> sh);
    xa = (static_cast<uint64_t>(at) << 30) | static_cast<uint32_t>(a.v[0]);
    xb = (static_cast<uint64_t>(bt) << 30) | static_cast<uint32_t>(b.v[0]);
}

template <int K30>
PM_HD s30_vec<K30> pornin_uv(const s30_vec<K30>& u, const s30_vec<K30>& v,
                             const uint32_t p30[K30], uint32_t pinv30,
                             int32_t f, int32_t g, int32_t u_neg, int32_t v_neg) noexcept {
    s30_vec<K30> res{};
    int32_t m = (f & u_neg) + (g & v_neg);
    int64_t c = static_cast<int64_t>(f) * u.v[0] + static_cast<int64_t>(g) * v.v[0];
    m -= static_cast<int32_t>(((pinv30 * static_cast<uint32_t>(c)) + static_cast<uint32_t>(m)) & PORNIN_MASK30);
    c = (c + static_cast<int64_t>(static_cast<int32_t>(p30[0])) * m) >> 30;
    for (int i = 1; i < K30; ++i) {
        c = c + static_cast<int64_t>(f) * u.v[i]
              + static_cast<int64_t>(g) * v.v[i]
              + static_cast<int64_t>(static_cast<int32_t>(p30[i])) * m;
        if (i + 1 < K30) {
            res.v[i - 1] = static_cast<int32_t>(c) & static_cast<int32_t>(PORNIN_MASK30);
            c >>= 30;
        } else {
            res.v[i - 1] = static_cast<int32_t>(c) & static_cast<int32_t>(PORNIN_MASK30);
            res.v[i] = static_cast<int32_t>(c >> 30);
        }
    }
    return res;
}

template <int NL, int K30>
PM_HD Fe32<NL> pornin_inv_mod_p(Fe32<NL> a_in, Fe32<NL> p_mod, int max_rounds = 24) noexcept {
    if (fe32_is_zero(a_in)) return fe32_zero<NL>();
    s30_vec<K30> p30_s{};
    pack_to_s30<NL, K30>(p_mod, p30_s);
    uint32_t p30[K30]{};
    for (int i = 0; i < K30; ++i) p30[i] = static_cast<uint32_t>(p30_s.v[i]);
    uint32_t pinv30 = p30[0];
    for (int i = 0; i < 5; ++i) pinv30 *= (2u - p30[0] * pinv30);
    pinv30 &= PORNIN_MASK30; // p^{-1} mod 2^30

    s30_vec<K30> a{}, b = p30_s, u{}, v{};
    pack_to_s30<NL, K30>(a_in, a);
    u.v[0] = 1;

    for (int round = 0; round < max_rounds; ++round) {
        uint32_t a_or = 0u;
        for (int i = 0; i < K30; ++i) a_or |= static_cast<uint32_t>(a.v[i]);
#if !defined(__CUDA_ARCH__)
        if (a_or == 0u) break;
#else
        if (__all_sync(__activemask(), a_or == 0u)) break;
#endif
        uint64_t xa = 0ULL, xb = 0ULL;
        if (a_or != 0u) extract_pornin62<K30>(a, b, xa, xb);
        uint64_t fg0 = 1ULL << 32, fg1 = 1ULL;

#if defined(__CUDA_ARCH__)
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
#else
        for (int i = 0; i < 30; ++i) {
            if (xa & 1ULL) {
                if (xa < xb) {
                    uint64_t t = xa; xa = xb; xb = t;
                    uint64_t tf = fg0; fg0 = fg1; fg1 = tf;
                }
                xa -= xb;
                fg0 -= fg1;
            }
            xa >>= 1;
            fg1 <<= 1;
        }
#endif
        if (a_or != 0u) {
            int32_t g0 = static_cast<int32_t>(static_cast<uint32_t>(fg0));
            int32_t f0 = static_cast<int32_t>(static_cast<uint32_t>(fg0 >> 32) + (static_cast<uint32_t>(g0) >> 31));
            int32_t g1 = static_cast<int32_t>(static_cast<uint32_t>(fg1));
            int32_t f1 = static_cast<int32_t>(static_cast<uint32_t>(fg1 >> 32) + (static_cast<uint32_t>(g1) >> 31));

            s30_vec<K30> a_n{}, b_n{};
            int64_t ca = (static_cast<int64_t>(f0) * a.v[0] + static_cast<int64_t>(g0) * b.v[0]) >> 30;
            int64_t cb = (static_cast<int64_t>(f1) * a.v[0] + static_cast<int64_t>(g1) * b.v[0]) >> 30;
            for (int i = 1; i < K30; ++i) {
                ca = ca + static_cast<int64_t>(f0) * a.v[i] + static_cast<int64_t>(g0) * b.v[i];
                cb = cb + static_cast<int64_t>(f1) * a.v[i] + static_cast<int64_t>(g1) * b.v[i];
                if (i + 1 < K30) {
                    a_n.v[i - 1] = static_cast<int32_t>(ca) & static_cast<int32_t>(PORNIN_MASK30); ca >>= 30;
                    b_n.v[i - 1] = static_cast<int32_t>(cb) & static_cast<int32_t>(PORNIN_MASK30); cb >>= 30;
                } else {
                    a_n.v[i - 1] = static_cast<int32_t>(ca) & static_cast<int32_t>(PORNIN_MASK30);
                    a_n.v[i] = static_cast<int32_t>(ca >> 30);
                    b_n.v[i - 1] = static_cast<int32_t>(cb) & static_cast<int32_t>(PORNIN_MASK30);
                    b_n.v[i] = static_cast<int32_t>(cb >> 30);
                }
            }
            if (a_n.v[K30 - 1] < 0) { neg_s30<K30>(a_n); f0 = -f0; g0 = -g0; }
            if (b_n.v[K30 - 1] < 0) { neg_s30<K30>(b_n); f1 = -f1; g1 = -g1; }
            a = a_n; b = b_n;

            const int32_t u_neg = u.v[K30 - 1] >> 31;
            const int32_t v_neg = v.v[K30 - 1] >> 31;
            s30_vec<K30> u_n = pornin_uv<K30>(u, v, p30, pinv30, f0, g0, u_neg, v_neg);
            s30_vec<K30> v_n = pornin_uv<K30>(u, v, p30, pinv30, f1, g1, u_neg, v_neg);
            u = u_n; v = v_n;
        }
    }

    for (int pass = 0; pass < 4; ++pass) {
        if (v.v[K30 - 1] < 0) {
            int64_t c = 0;
            for (int i = 0; i < K30; ++i) {
                int64_t val = static_cast<int64_t>(v.v[i]) + static_cast<int64_t>(p30[i]) + c;
                v.v[i] = (i + 1 < K30) ? (static_cast<int32_t>(val) & static_cast<int32_t>(PORNIN_MASK30))
                                       : static_cast<int32_t>(val);
                c = val >> 30;
            }
        } else {
            break;
        }
    }
    for (int pass = 0; pass < 4; ++pass) {
        s30_vec<K30> d{};
        int64_t bw = 0;
        for (int i = 0; i < K30; ++i) {
            int64_t val = static_cast<int64_t>(v.v[i]) - static_cast<int64_t>(p30[i]) + bw;
            if (i + 1 < K30) {
                d.v[i] = static_cast<int32_t>(val) & static_cast<int32_t>(PORNIN_MASK30);
                bw = val >> 30;
            } else {
                d.v[i] = static_cast<int32_t>(val);
            }
        }
        if (d.v[K30 - 1] >= 0) v = d;
        else break;
    }
    return unpack_from_s30<NL, K30>(v);
}

template <typename Field>
PM_HD Fe32<Field::NL> field_inv(Fe32<Field::NL> a) noexcept {
    Fe32<Field::NL> inv = pornin_inv_mod_p<Field::NL, Field::K30>(a, Field::P);
    if constexpr (Field::IS_MONT) {
        return Mont160::mul(inv, Mont160::R3_MONT);
    } else {
        return inv;
    }
}

} // namespace prime_mid_32
