// Clean-room MIT 6x22-bit IEEE-754 FP64 exact-mantissa Montgomery multiplication
// for generic <=131-bit prime fields (curve125, eccp-131).
//
// Targets HPC/datacenter GPUs with high FP64 throughput (H100, GH200, B200,
// AMD Instinct MI250X / MI300X) where 64-bit FP64 FMA has 53 exact integer mantissa
// bits: 6 limbs x 22 bits = 132 > 131 bits, and any column sum of up to 6 limb
// products satisfies 6 * (2^22 - 1)^2 < 2^46.585 < 2^53 (zero rounding error!).
#pragma once

#include <cmath>
#include <cstdint>

namespace prime_mid {

struct FeFP64 {
    double v[6]; // exact integers in [0, 2^22 - 1]
};

static constexpr uint64_t FP64_LIMB_BITS = 22u;
static constexpr uint64_t FP64_LIMB_MASK = (1ULL << FP64_LIMB_BITS) - 1ULL;
static constexpr double   FP64_RADIX     = 4194304.0;      // 2^22
static constexpr double   FP64_INV_RADIX = 1.0 / 4194304.0;

struct MontFP64Ctx {
    uint64_t p_limbs[6];
    double   p[6];
    uint32_t n0; // -p[0]^{-1} mod 2^22
};

inline MontFP64Ctx make_fp64_mont_ctx(uint64_t p0, uint64_t p1, uint64_t p2) {
    MontFP64Ctx ctx{};
    uint64_t w[3] = {p0, p1, p2};
    for (int i = 0; i < 6; ++i) {
        int bit = i * 22;
        int wi = bit >> 6;
        int bo = bit & 63;
        uint64_t lo = w[wi] >> bo;
        uint64_t hi = (bo > 42 && wi + 1 < 3) ? (w[wi + 1] << (64 - bo)) : 0ULL;
        ctx.p_limbs[i] = (lo | hi) & FP64_LIMB_MASK;
        ctx.p[i] = static_cast<double>(ctx.p_limbs[i]);
    }
    // Newton invert p_limbs[0] mod 2^22
    uint64_t inv = 1ULL;
    for (int k = 0; k < 5; ++k) {
        inv = (inv * (2ULL - ctx.p_limbs[0] * inv)) & FP64_LIMB_MASK;
    }
    ctx.n0 = static_cast<uint32_t>((0ULL - inv) & FP64_LIMB_MASK);
    return ctx;
}

inline FeFP64 to_fp64_limbs(uint64_t w0, uint64_t w1, uint64_t w2) {
    uint64_t w[3] = {w0, w1, w2};
    FeFP64 out{};
    for (int i = 0; i < 6; ++i) {
        int bit = i * 22;
        int wi = bit >> 6;
        int bo = bit & 63;
        uint64_t lo = w[wi] >> bo;
        uint64_t hi = (bo > 42 && wi + 1 < 3) ? (w[wi + 1] << (64 - bo)) : 0ULL;
        out.v[i] = static_cast<double>((lo | hi) & FP64_LIMB_MASK);
    }
    return out;
}

inline void from_fp64_limbs(const FeFP64& x, uint64_t& w0, uint64_t& w1, uint64_t& w2) {
    w0 = w1 = w2 = 0ULL;
    for (int i = 0; i < 6; ++i) {
        uint64_t d = static_cast<uint64_t>(x.v[i]) & FP64_LIMB_MASK;
        int bit = i * 22;
        int wi = bit >> 6;
        int bo = bit & 63;
        if (wi == 0) {
            w0 |= d << bo;
            if (bo > 42) w1 |= d >> (64 - bo);
        } else if (wi == 1) {
            w1 |= d << bo;
            if (bo > 42) w2 |= d >> (64 - bo);
        } else {
            w2 |= d << bo;
        }
    }
}

// Exact CIOS Montgomery multiply a * b * 2^(-132) mod p using IEEE-754 FP64 FMAs.
// Preconditions:
//   - p is odd and strictly < 2^132 (bits >= 132 are ignored by make_fp64_mont_ctx)
//   - a, b are canonical in [0, p) (so (a*b + Q*p)/2^132 < 2p and one final sub suffices)
// Every intermediate accumulator fits strictly below 2^46 << 2^53 (exact integer arithmetic).
inline FeFP64 fp64_mont_mul(const FeFP64& a, const FeFP64& b, const MontFP64Ctx& ctx) {
    double t[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int i = 0; i < 6; ++i) {
        const double bi = b.v[i];
        // Multiply-accumulate a * b[i] (max col sum <= 6*(2^22-1)^2 + carry < 2^47)
        for (int j = 0; j < 6; ++j) {
            t[j] = std::fma(a.v[j], bi, t[j]);
        }
        // Choose q = (t[0] * n0) mod 2^22 (exact low 22 bits via integer cast of exact FP64 value)
        const uint64_t q_u = (static_cast<uint64_t>(t[0]) * ctx.n0) & FP64_LIMB_MASK;
        const double q = static_cast<double>(q_u);
        // Add q * p (still < 2^48 << 2^53) and normalize exact right shift by 22 bits
        double carry = 0.0;
        {
            double s = std::fma(q, ctx.p[0], t[0]);
            carry = s * FP64_INV_RADIX; // exact division by 2^22 because low 22 bits are zero!
        }
        for (int j = 1; j < 6; ++j) {
            double s = std::fma(q, ctx.p[j], t[j] + carry);
            uint64_t su = static_cast<uint64_t>(s);
            t[j - 1] = static_cast<double>(su & FP64_LIMB_MASK);
            carry = static_cast<double>(su >> FP64_LIMB_BITS);
        }
        double s6 = t[6] + carry;
        uint64_t s6u = static_cast<uint64_t>(s6);
        t[5] = static_cast<double>(s6u & FP64_LIMB_MASK);
        t[6] = static_cast<double>(s6u >> FP64_LIMB_BITS);
    }
    // Conditional final subtraction: output < p
    uint64_t out[6];
    for (int i = 0; i < 6; ++i) out[i] = static_cast<uint64_t>(t[i]);
    bool ge = (t[6] != 0.0);
    if (!ge) {
        for (int i = 5; i >= 0; --i) {
            if (out[i] != ctx.p_limbs[i]) {
                ge = (out[i] > ctx.p_limbs[i]);
                break;
            }
            if (i == 0) ge = true;
        }
    }
    if (ge) {
        int64_t borrow = 0;
        for (int i = 0; i < 6; ++i) {
            int64_t d = static_cast<int64_t>(out[i]) - static_cast<int64_t>(ctx.p_limbs[i]) - borrow;
            if (d < 0) {
                d += static_cast<int64_t>(1ULL << FP64_LIMB_BITS);
                borrow = 1;
            } else {
                borrow = 0;
            }
            out[i] = static_cast<uint64_t>(d);
        }
    }
    FeFP64 r{};
    for (int i = 0; i < 6; ++i) r.v[i] = static_cast<double>(out[i]);
    return r;
}

} // namespace prime_mid
