// Clean-room MIT N x 22-bit IEEE-754 FP64 exact-mantissa CIOS Montgomery multiplication
// for generic <=197-bit prime fields (curve125, eccp-131, secp144k1, p160, bn160, p192).
//
// Targets HPC/datacenter GPUs with high FP64 throughput (H100, GH200, B200,
// AMD Instinct MI250X / MI300X) where 64-bit FP64 FMA has 53 exact integer mantissa
// bits: with carry propagation after every outer limb i, every intermediate sum
// satisfies s <= 2*(2^22 - 1)^2 + 2^22 + 2^23 < 2^46 << 2^53 (zero rounding error!).
#pragma once

#include <cmath>
#include <cstdint>

namespace prime_mid {

static constexpr uint64_t FP64_LIMB_BITS = 22u;
static constexpr uint64_t FP64_LIMB_MASK = (1ULL << FP64_LIMB_BITS) - 1ULL;
static constexpr double   FP64_RADIX     = 4194304.0;      // 2^22
static constexpr double   FP64_INV_RADIX = 1.0 / 4194304.0;

template <int N>
struct FeFP64N {
    static_assert(N >= 6 && N <= 9, "FeFP64N supports N in [6, 9] (132b..198b)");
    double v[N]; // exact integers in [0, 2^22 - 1]
};

template <int N>
struct MontFP64CtxN {
    static_assert(N >= 6 && N <= 9, "MontFP64CtxN supports N in [6, 9] (132b..198b)");
    uint64_t p_limbs[N];
    double   p[N];
    uint32_t n0; // -p[0]^{-1} mod 2^22
};

using FeFP64 = FeFP64N<6>;
using MontFP64Ctx = MontFP64CtxN<6>;

template <int N>
inline MontFP64CtxN<N> make_fp64_mont_ctx_n(uint64_t p0, uint64_t p1, uint64_t p2) {
    MontFP64CtxN<N> ctx{};
    uint64_t w[3] = {p0, p1, p2};
    for (int i = 0; i < N; ++i) {
        int bit = i * 22;
        int wi = bit >> 6;
        int bo = bit & 63;
        uint64_t lo = (wi < 3) ? (w[wi] >> bo) : 0ULL;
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

template <int N>
inline FeFP64N<N> to_fp64_limbs_n(uint64_t w0, uint64_t w1, uint64_t w2) {
    uint64_t w[3] = {w0, w1, w2};
    FeFP64N<N> out{};
    for (int i = 0; i < N; ++i) {
        int bit = i * 22;
        int wi = bit >> 6;
        int bo = bit & 63;
        uint64_t lo = (wi < 3) ? (w[wi] >> bo) : 0ULL;
        uint64_t hi = (bo > 42 && wi + 1 < 3) ? (w[wi + 1] << (64 - bo)) : 0ULL;
        out.v[i] = static_cast<double>((lo | hi) & FP64_LIMB_MASK);
    }
    return out;
}

template <int N>
inline void from_fp64_limbs_n(const FeFP64N<N>& x, uint64_t& w0, uint64_t& w1, uint64_t& w2) {
    w0 = w1 = w2 = 0ULL;
    for (int i = 0; i < N; ++i) {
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
        } else if (wi == 2) {
            w2 |= d << bo;
        }
    }
}

// Exact CIOS Montgomery multiply a * b * 2^(-22*N) mod p using IEEE-754 FP64 FMAs.
// Preconditions:
//   - p is odd and strictly < 2^(22*N - 1) (so 2p < 2^(22*N) and one final sub suffices)
//   - a, b are canonical in [0, p) (so (a*b + Q*p)/2^(22*N) < 2p)
// Every intermediate accumulator fits strictly below 2^46 << 2^53 (exact integer arithmetic).
template <int N>
inline FeFP64N<N> fp64_mont_mul_n(const FeFP64N<N>& a, const FeFP64N<N>& b, const MontFP64CtxN<N>& ctx) {
    double t[N + 1];
    for (int i = 0; i <= N; ++i) t[i] = 0.0;
    for (int i = 0; i < N; ++i) {
        const double bi = b.v[i];
        for (int j = 0; j < N; ++j) {
            t[j] = std::fma(a.v[j], bi, t[j]);
        }
        const uint64_t q_u = (static_cast<uint64_t>(t[0]) * ctx.n0) & FP64_LIMB_MASK;
        const double q = static_cast<double>(q_u);
        double carry = std::fma(q, ctx.p[0], t[0]) * FP64_INV_RADIX; // exact: low 22 bits are 0
        for (int j = 1; j < N; ++j) {
            double s = std::fma(q, ctx.p[j], t[j] + carry);
            uint64_t su = static_cast<uint64_t>(s);
            t[j - 1] = static_cast<double>(su & FP64_LIMB_MASK);
            carry = static_cast<double>(su >> FP64_LIMB_BITS);
        }
        double sn = t[N] + carry;
        uint64_t snu = static_cast<uint64_t>(sn);
        t[N - 1] = static_cast<double>(snu & FP64_LIMB_MASK);
        t[N] = static_cast<double>(snu >> FP64_LIMB_BITS);
    }
    uint64_t out[N];
    for (int i = 0; i < N; ++i) out[i] = static_cast<uint64_t>(t[i]);
    bool ge = (t[N] != 0.0);
    if (!ge) {
        for (int i = N - 1; i >= 0; --i) {
            if (out[i] != ctx.p_limbs[i]) {
                ge = (out[i] > ctx.p_limbs[i]);
                break;
            }
            if (i == 0) ge = true;
        }
    }
    if (ge) {
        int64_t borrow = 0;
        for (int i = 0; i < N; ++i) {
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
    FeFP64N<N> r{};
    for (int i = 0; i < N; ++i) r.v[i] = static_cast<double>(out[i]);
    return r;
}

inline MontFP64Ctx make_fp64_mont_ctx(uint64_t p0, uint64_t p1, uint64_t p2) {
    return make_fp64_mont_ctx_n<6>(p0, p1, p2);
}

inline FeFP64 to_fp64_limbs(uint64_t w0, uint64_t w1, uint64_t w2) {
    return to_fp64_limbs_n<6>(w0, w1, w2);
}

inline void from_fp64_limbs(const FeFP64& x, uint64_t& w0, uint64_t& w1, uint64_t& w2) {
    from_fp64_limbs_n<6>(x, w0, w1, w2);
}

inline FeFP64 fp64_mont_mul(const FeFP64& a, const FeFP64& b, const MontFP64Ctx& ctx) {
    return fp64_mont_mul_n<6>(a, b, ctx);
}

} // namespace prime_mid
