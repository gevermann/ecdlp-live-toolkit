// Clean-room MIT __host__ __device__ C++17/C++20 EC point arithmetic,
// GLV-6 / 2-fold orbit canonicalization, mod-n scalar tracking, and
// curve125_dp-compatible DP record sealing for solvers/prime_mid/:
//   - curve125  (2-fold negation)
//   - secp144k1 (GLV-6, b=7)
//   - p160      (2-fold negation, 161-bit order)
//   - bn160     (GLV-6, b=3, Montgomery domain)
//   - p192      (2-fold negation)
// (eccp-131 is excluded.)
#pragma once

#include "prime_mid_field.hpp"
#include "curve125_dp.hpp"
#include <cstddef>
#include <cstdint>

namespace prime_mid_32 {

enum CurveId : int {
    CID_CURVE125  = 0,
    CID_SECP144K1 = 1,
    CID_P160      = 2,
    CID_BN160     = 3,
    CID_P192      = 4,
};

template <int CID>
struct CurveTraits;

template <>
struct CurveTraits<CID_CURVE125> {
    using Field = Crandall125;
    static constexpr int NL = Field::NL;
    static constexpr int ID = CID_CURVE125;
    static constexpr const char* NAME = "curve125";
    static constexpr bool HAS_GLV6 = false;
    static constexpr bool A_IS_M3 = false;
    static constexpr uint32_t N_HI = 0u;
    static constexpr uint64_t COFACTOR = 4ULL;
    static constexpr Fe128 P     = Field::P;
    static constexpr Fe128 A_F   = {{0x41571e0fu, 0x55555553u, 0x55555555u, 0x15555555u}};
    static constexpr Fe128 B_F   = {{0xf3c0fd9bu, 0xa1308f79u, 0x12f684bdu, 0x0f684bdau}};
    static constexpr Fe128 GX_F  = {{0x55562a79u, 0x55555555u, 0x55555555u, 0x15555555u}};
    static constexpr Fe128 GY_F  = {{0x90249a7eu, 0x4c6bca2fu, 0xa6df18efu, 0x0b976324u}};
    static constexpr Fe128 N     = {{0x9fbba0ebu, 0xf8637234u, 0xffffffffu, 0x07ffffffu}};
    static constexpr Fe128 BETA_F  = {{0u, 0u, 0u, 0u}};
    static constexpr Fe128 BETA2_F = {{0u, 0u, 0u, 0u}};
    static constexpr Fe128 LAM     = {{0u, 0u, 0u, 0u}};
    static constexpr Fe128 LAM2    = {{0u, 0u, 0u, 0u}};
};

template <>
struct CurveTraits<CID_SECP144K1> {
    using Field = Crandall144;
    static constexpr int NL = Field::NL;
    static constexpr int ID = CID_SECP144K1;
    static constexpr const char* NAME = "secp144k1";
    static constexpr bool HAS_GLV6 = true;
    static constexpr bool A_IS_M3 = false;
    static constexpr uint32_t N_HI = 0u;
    static constexpr uint64_t COFACTOR = 1ULL;
    static constexpr Fe160 P     = Field::P;
    static constexpr Fe160 A_F   = {{0u, 0u, 0u, 0u, 0u}};
    static constexpr Fe160 B_F   = {{7u, 0u, 0u, 0u, 0u}};
    static constexpr Fe160 GX_F  = {{0xd61ff18du, 0x029c3928u, 0x68a79d3fu, 0x4f69a887u, 0x0000b33fu}};
    static constexpr Fe160 GY_F  = {{0x6d7676c3u, 0xa8a783ffu, 0x7d6b1bccu, 0xfdf72415u, 0x000029c5u}};
    static constexpr Fe160 N     = {{0x2fe841d1u, 0xf6f0f0c7u, 0xfffffe75u, 0xffffffffu, 0x0000ffffu}};
    static constexpr Fe160 BETA_F  = {{0x20023805u, 0x08d9bc88u, 0x94d64381u, 0xb724a550u, 0x0000eac5u}};
    static constexpr Fe160 BETA2_F = {{0xdffdc0adu, 0xf7264377u, 0x6b29bc7eu, 0x48db5aafu, 0x0000153au}};
    static constexpr Fe160 LAM     = {{0xb020f819u, 0x7fbb167fu, 0x7e449580u, 0x7229f41bu, 0x0000c5f0u}};
    static constexpr Fe160 LAM2    = {{0x7fc749b7u, 0x7735da47u, 0x81bb68f5u, 0x8dd60be4u, 0x00003a0fu}};
};

template <>
struct CurveTraits<CID_P160> {
    using Field = Solinas160;
    static constexpr int NL = Field::NL;
    static constexpr int ID = CID_P160;
    static constexpr const char* NAME = "p160";
    static constexpr bool HAS_GLV6 = false;
    static constexpr bool A_IS_M3 = true;
    static constexpr uint32_t N_HI = 1u; // 161-bit order: (1 << 160) + N
    static constexpr uint64_t COFACTOR = 1ULL;
    static constexpr Fe160 P     = Field::P;
    static constexpr Fe160 A_F   = {{0x7ffffffcu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu}};
    static constexpr Fe160 B_F   = {{0xc565fa45u, 0x81d4d4adu, 0x65acf89fu, 0x54bd7a8bu, 0x1c97befcu}};
    static constexpr Fe160 GX_F  = {{0x13cbfc82u, 0x68c38bb9u, 0x46646989u, 0x8ef57328u, 0x4a96b568u}};
    static constexpr Fe160 GY_F  = {{0x7ac5fb32u, 0x04235137u, 0x59dcc912u, 0x3168947du, 0x23a62855u}};
    static constexpr Fe160 N     = {{0xca752257u, 0xf927aed3u, 0x0001f4c8u, 0x00000000u, 0x00000000u}};
    static constexpr Fe160 BETA_F  = {{0u, 0u, 0u, 0u, 0u}};
    static constexpr Fe160 BETA2_F = {{0u, 0u, 0u, 0u, 0u}};
    static constexpr Fe160 LAM     = {{0u, 0u, 0u, 0u, 0u}};
    static constexpr Fe160 LAM2    = {{0u, 0u, 0u, 0u, 0u}};
};

template <>
struct CurveTraits<CID_BN160> {
    using Field = Mont160;
    static constexpr int NL = Field::NL;
    static constexpr int ID = CID_BN160;
    static constexpr const char* NAME = "bn160";
    static constexpr bool HAS_GLV6 = true;
    static constexpr bool A_IS_M3 = false;
    static constexpr uint32_t N_HI = 0u;
    static constexpr uint64_t COFACTOR = 1ULL;
    static constexpr Fe160 P     = Field::P;
    static constexpr Fe160 A_F   = {{0u, 0u, 0u, 0u, 0u}};
    // Montgomery domain constants (val * 2^160 mod p)
    static constexpr Fe160 B_F     = {{0x23f2b537u, 0xd6ba6624u, 0x99210500u, 0x25f08f79u, 0x00000071u}};
    static constexpr Fe160 GX_F    = {{0x0bfb91bdu, 0xf23e220cu, 0x330b01aau, 0xb7502fd3u, 0x00000025u}};
    static constexpr Fe160 GY_F    = {{0x17f7237au, 0xe47c4418u, 0x66160355u, 0x6ea05fa6u, 0x0000004bu}};
    static constexpr Fe160 N       = {{0x95810cddu, 0x0dd4bad5u, 0xccf3fe55u, 0x48afd02cu, 0xffffffdau}};
    static constexpr Fe160 BETA_F  = {{0x5b2c6ef4u, 0xdf0b7842u, 0x06ede4bau, 0xa4db1b09u, 0x4f445e63u}};
    static constexpr Fe160 BETA2_F = {{0x8cdc6d92u, 0x3c7843a5u, 0x92fc17efu, 0xec848550u, 0xb0bba150u}};
    static constexpr Fe160 LAM     = {{0xda0e9839u, 0x4ca743f9u, 0x3bd8b463u, 0x027311c2u, 0x00000000u}};
    static constexpr Fe160 LAM2    = {{0xbb7274a3u, 0xc12d76dbu, 0x911b49f1u, 0x463cbe6au, 0xffffffdau}};
};

template <>
struct CurveTraits<CID_P192> {
    using Field = Solinas192;
    static constexpr int NL = Field::NL;
    static constexpr int ID = CID_P192;
    static constexpr const char* NAME = "p192";
    static constexpr bool HAS_GLV6 = false;
    static constexpr bool A_IS_M3 = true;
    static constexpr uint32_t N_HI = 0u;
    static constexpr uint64_t COFACTOR = 1ULL;
    static constexpr Fe192_32 P    = Field::P;
    static constexpr Fe192_32 A_F  = {{0xfffffffcu, 0xffffffffu, 0xfffffffeu, 0xffffffffu, 0xffffffffu, 0xffffffffu}};
    static constexpr Fe192_32 B_F  = {{0xc146b9b1u, 0xfeb8deecu, 0x72243049u, 0x0fa7e9abu, 0xe59c80e7u, 0x64210519u}};
    static constexpr Fe192_32 GX_F = {{0x82ff1012u, 0xf4ff0afdu, 0x43a18800u, 0x7cbf20ebu, 0xb03090f6u, 0x188da80eu}};
    static constexpr Fe192_32 GY_F = {{0x1e794811u, 0x73f977a1u, 0x6b24cdd5u, 0x631011edu, 0xffc8da78u, 0x07192b95u}};
    static constexpr Fe192_32 N    = {{0xb4d22831u, 0x146bc9b1u, 0x99def836u, 0xffffffffu, 0xffffffffu, 0xffffffffu}};
    static constexpr Fe192_32 BETA_F  = {{0u, 0u, 0u, 0u, 0u, 0u}};
    static constexpr Fe192_32 BETA2_F = {{0u, 0u, 0u, 0u, 0u, 0u}};
    static constexpr Fe192_32 LAM     = {{0u, 0u, 0u, 0u, 0u, 0u}};
    static constexpr Fe192_32 LAM2    = {{0u, 0u, 0u, 0u, 0u, 0u}};
};

// ---------------- Affine & Jacobian Elliptic Curve Ops (field domain) ----------------
template <int NL>
struct EcPt32 {
    Fe32<NL> x;
    Fe32<NL> y;
    uint32_t inf;
};

template <int NL>
struct JacPt32 {
    Fe32<NL> x;
    Fe32<NL> y;
    Fe32<NL> z;
    uint32_t inf;
};

template <typename Traits>
PM_HD EcPt32<Traits::NL> ec_add_known_inv(const EcPt32<Traits::NL>& p,
                                          const EcPt32<Traits::NL>& q,
                                          const Fe32<Traits::NL>& inv_dx) noexcept {
    using F = typename Traits::Field;
    constexpr int NL = Traits::NL;
    if (p.inf) return q;
    if (q.inf) return p;
    Fe32<NL> dx = F::sub(q.x, p.x);
    if (fe32_is_zero(dx)) {
        if (fe32_eq(p.y, q.y) && !fe32_is_zero(p.y)) {
            // Calling site should use ec_dbl or provide (2y)^{-1}; handle gracefully via field_inv
            Fe32<NL> dy2 = F::add(p.y, p.y);
            Fe32<NL> inv2y = field_inv<F>(dy2);
            Fe32<NL> x2 = F::sqr(p.x);
            Fe32<NL> three_x2 = F::add(F::add(x2, x2), x2);
            Fe32<NL> num = fe32_is_zero(Traits::A_F) ? three_x2 : F::add(three_x2, Traits::A_F);
            Fe32<NL> lam = F::mul(num, inv2y);
            Fe32<NL> x3 = F::sub(F::sub(F::sqr(lam), p.x), p.x);
            Fe32<NL> y3 = F::sub(F::mul(lam, F::sub(p.x, x3)), p.y);
            return {x3, y3, 0u};
        }
        return {fe32_zero<NL>(), fe32_zero<NL>(), 1u};
    }
    Fe32<NL> dy = F::sub(q.y, p.y);
    Fe32<NL> lam = F::mul(dy, inv_dx);
    Fe32<NL> x3 = F::sub(F::sub(F::sqr(lam), p.x), q.x);
    Fe32<NL> y3 = F::sub(F::mul(lam, F::sub(p.x, x3)), p.y);
    return {x3, y3, 0u};
}

template <typename Traits>
PM_HD EcPt32<Traits::NL> ec_add32(const EcPt32<Traits::NL>& p,
                                  const EcPt32<Traits::NL>& q) noexcept {
    using F = typename Traits::Field;
    constexpr int NL = Traits::NL;
    if (p.inf) return q;
    if (q.inf) return p;
    Fe32<NL> dx = F::sub(q.x, p.x);
    if (fe32_is_zero(dx)) {
        if (fe32_eq(p.y, q.y) && !fe32_is_zero(p.y)) {
            Fe32<NL> inv2y = field_inv<F>(F::add(p.y, p.y));
            Fe32<NL> x2 = F::sqr(p.x);
            Fe32<NL> three_x2 = F::add(F::add(x2, x2), x2);
            Fe32<NL> num = fe32_is_zero(Traits::A_F) ? three_x2 : F::add(three_x2, Traits::A_F);
            Fe32<NL> lam = F::mul(num, inv2y);
            Fe32<NL> x3 = F::sub(F::sub(F::sqr(lam), p.x), p.x);
            Fe32<NL> y3 = F::sub(F::mul(lam, F::sub(p.x, x3)), p.y);
            return {x3, y3, 0u};
        }
        return {fe32_zero<NL>(), fe32_zero<NL>(), 1u};
    }
    Fe32<NL> inv = field_inv<F>(dx);
    return ec_add_known_inv<Traits>(p, q, inv);
}

template <typename Traits>
PM_HD JacPt32<Traits::NL> jac_dbl32(const JacPt32<Traits::NL>& p) noexcept {
    using F = typename Traits::Field;
    constexpr int NL = Traits::NL;
    if (p.inf || fe32_is_zero(p.y)) return {fe32_zero<NL>(), fe32_zero<NL>(), fe32_zero<NL>(), 1u};
    Fe32<NL> y2 = F::sqr(p.y);
    Fe32<NL> y4 = F::sqr(y2);
    Fe32<NL> xy2 = F::mul(p.x, y2);
    Fe32<NL> s = F::add(xy2, xy2);
    s = F::add(s, s);
    Fe32<NL> m;
    if (Traits::A_IS_M3) {
        Fe32<NL> z2 = F::sqr(p.z);
        Fe32<NL> xp = F::add(p.x, z2);
        Fe32<NL> xm = F::sub(p.x, z2);
        Fe32<NL> t = F::mul(xp, xm);
        m = F::add(F::add(t, t), t);
    } else if (fe32_is_zero(Traits::A_F)) {
        Fe32<NL> x2 = F::sqr(p.x);
        m = F::add(F::add(x2, x2), x2);
    } else {
        Fe32<NL> x2 = F::sqr(p.x);
        Fe32<NL> three_x2 = F::add(F::add(x2, x2), x2);
        Fe32<NL> z4 = F::sqr(F::sqr(p.z));
        m = F::add(three_x2, F::mul(Traits::A_F, z4));
    }
    Fe32<NL> x3 = F::sub(F::sqr(m), F::add(s, s));
    Fe32<NL> y4_8 = F::add(y4, y4);
    y4_8 = F::add(y4_8, y4_8);
    y4_8 = F::add(y4_8, y4_8);
    Fe32<NL> y3 = F::sub(F::mul(m, F::sub(s, x3)), y4_8);
    Fe32<NL> yz = F::mul(p.y, p.z);
    Fe32<NL> z3 = F::add(yz, yz);
    return {x3, y3, z3, 0u};
}

template <typename Traits>
PM_HD JacPt32<Traits::NL> jac_add_mixed32(const JacPt32<Traits::NL>& p,
                                           const EcPt32<Traits::NL>& q) noexcept {
    using F = typename Traits::Field;
    constexpr int NL = Traits::NL;
    if (q.inf) return p;
    if (p.inf) return {q.x, q.y, F::ONE, 0u};
    Fe32<NL> z1z1 = F::sqr(p.z);
    Fe32<NL> u2 = F::mul(q.x, z1z1);
    Fe32<NL> s2 = F::mul(q.y, F::mul(p.z, z1z1));
    Fe32<NL> h = F::sub(u2, p.x);
    Fe32<NL> rr = F::sub(s2, p.y);
    if (fe32_is_zero(h)) {
        if (fe32_is_zero(rr)) return jac_dbl32<Traits>(p);
        return {fe32_zero<NL>(), fe32_zero<NL>(), fe32_zero<NL>(), 1u};
    }
    Fe32<NL> hh = F::sqr(h);
    Fe32<NL> hhh = F::mul(h, hh);
    Fe32<NL> v = F::mul(p.x, hh);
    Fe32<NL> x3 = F::sub(F::sub(F::sqr(rr), hhh), F::add(v, v));
    Fe32<NL> y3 = F::sub(F::mul(rr, F::sub(v, x3)), F::mul(p.y, hhh));
    Fe32<NL> z3 = F::mul(p.z, h);
    return {x3, y3, z3, 0u};
}

template <typename Traits>
PM_HD EcPt32<Traits::NL> jac_to_aff32(const JacPt32<Traits::NL>& p) noexcept {
    using F = typename Traits::Field;
    constexpr int NL = Traits::NL;
    if (p.inf || fe32_is_zero(p.z)) return {fe32_zero<NL>(), fe32_zero<NL>(), 1u};
    Fe32<NL> zi = field_inv<F>(p.z);
    Fe32<NL> zi2 = F::sqr(zi);
    Fe32<NL> zi3 = F::mul(zi2, zi);
    return {F::mul(p.x, zi2), F::mul(p.y, zi3), 0u};
}

// ---------------- Mod-n Scalar Arithmetic (supports 161-bit N_HI=1 for p160) ----------------
template <int NL>
struct Scalar32 {
    uint32_t v[NL];
    uint32_t hi;
};

template <typename Traits>
PM_HD int scalar_cmp(const Scalar32<Traits::NL>& a, const Scalar32<Traits::NL>& b) noexcept {
    if (a.hi != b.hi) return a.hi < b.hi ? -1 : 1;
    for (int i = Traits::NL - 1; i >= 0; --i) {
        if (a.v[i] != b.v[i]) return a.v[i] < b.v[i] ? -1 : 1;
    }
    return 0;
}

template <int NL>
PM_HD Scalar32<NL> fe32_to_scalar(Fe32<NL> v, uint32_t hi = 0u) noexcept {
    Scalar32<NL> s{};
    for (int i = 0; i < NL; ++i) s.v[i] = v.v[i];
    s.hi = hi;
    return s;
}

template <typename Traits>
PM_HD Scalar32<Traits::NL> scalar_order() noexcept {
    return fe32_to_scalar<Traits::NL>(Traits::N, Traits::N_HI);
}

template <typename Traits>
PM_HD bool scalar_is_zero(const Scalar32<Traits::NL>& a) noexcept {
    uint32_t o = a.hi;
    for (int i = 0; i < Traits::NL; ++i) o |= a.v[i];
    return o == 0u;
}

template <typename Traits>
PM_HD Scalar32<Traits::NL> scalar_canon(Scalar32<Traits::NL> a) noexcept {
    const Scalar32<Traits::NL> n = scalar_order<Traits>();
    while (scalar_cmp<Traits>(a, n) >= 0) {
        uint64_t bw = 0ULL;
        for (int i = 0; i < Traits::NL; ++i) {
            uint64_t sub = static_cast<uint64_t>(n.v[i]) + bw;
            if (a.v[i] >= sub) { a.v[i] = static_cast<uint32_t>(a.v[i] - sub); bw = 0ULL; }
            else { a.v[i] = static_cast<uint32_t>((1ULL << 32) + a.v[i] - sub); bw = 1ULL; }
        }
        a.hi -= (n.hi + static_cast<uint32_t>(bw));
    }
    return a;
}

template <typename Traits>
PM_HD Scalar32<Traits::NL> scalar_add(Scalar32<Traits::NL> a, Scalar32<Traits::NL> b) noexcept {
    Scalar32<Traits::NL> s{};
    uint64_t c = 0ULL;
    for (int i = 0; i < Traits::NL; ++i) {
        c += static_cast<uint64_t>(a.v[i]) + b.v[i];
        s.v[i] = static_cast<uint32_t>(c);
        c >>= 32;
    }
    s.hi = a.hi + b.hi + static_cast<uint32_t>(c);
    return scalar_canon<Traits>(s);
}

template <typename Traits>
PM_HD Scalar32<Traits::NL> scalar_sub(Scalar32<Traits::NL> a, Scalar32<Traits::NL> b) noexcept {
    const Scalar32<Traits::NL> n = scalar_order<Traits>();
    Scalar32<Traits::NL> r{};
    uint64_t bw = 0ULL;
    for (int i = 0; i < Traits::NL; ++i) {
        uint64_t sub = static_cast<uint64_t>(b.v[i]) + bw;
        if (a.v[i] >= sub) { r.v[i] = static_cast<uint32_t>(a.v[i] - sub); bw = 0ULL; }
        else { r.v[i] = static_cast<uint32_t>((1ULL << 32) + a.v[i] - sub); bw = 1ULL; }
    }
    if (a.hi >= b.hi + static_cast<uint32_t>(bw)) {
        r.hi = a.hi - (b.hi + static_cast<uint32_t>(bw));
        return r;
    }
    r.hi = a.hi - (b.hi + static_cast<uint32_t>(bw));
    uint64_t c = 0ULL;
    for (int i = 0; i < Traits::NL; ++i) {
        c += static_cast<uint64_t>(r.v[i]) + n.v[i];
        r.v[i] = static_cast<uint32_t>(c);
        c >>= 32;
    }
    r.hi += n.hi + static_cast<uint32_t>(c);
    return r;
}

template <typename Traits>
PM_HD Scalar32<Traits::NL> scalar_neg(Scalar32<Traits::NL> a) noexcept {
    if (scalar_is_zero<Traits>(a)) return a;
    return scalar_sub<Traits>(scalar_order<Traits>(), a);
}

template <typename Traits>
PM_HD Scalar32<Traits::NL> scalar_mul(Scalar32<Traits::NL> a, Scalar32<Traits::NL> b) noexcept {
    Scalar32<Traits::NL> res{};
    a = scalar_canon<Traits>(a);
    b = scalar_canon<Traits>(b);
    const int top_bit = (Traits::N_HI > 0) ? (Traits::NL * 32) : (Traits::NL * 32 - 1);
    for (int bit = top_bit; bit >= 0; --bit) {
        res = scalar_add<Traits>(res, res);
        uint32_t bbit = (bit >= Traits::NL * 32)
            ? ((b.hi >> (bit - Traits::NL * 32)) & 1u)
            : ((b.v[bit >> 5] >> (bit & 31)) & 1u);
        if (bbit) res = scalar_add<Traits>(res, a);
    }
    return res;
}

template <typename Traits>
inline Scalar32<Traits::NL> scalar_zero() noexcept {
    Scalar32<Traits::NL> r{};
    return r;
}

template <typename Traits>
inline Scalar32<Traits::NL> scalar_one() noexcept {
    Scalar32<Traits::NL> r{};
    r.v[0] = 1u;
    return r;
}

template <typename Traits>
inline bool scalar_is_one(const Scalar32<Traits::NL>& a) noexcept {
    if (a.hi != 0u || a.v[0] != 1u) return false;
    for (int i = 1; i < Traits::NL; ++i) {
        if (a.v[i] != 0u) return false;
    }
    return true;
}

template <typename Traits>
inline Scalar32<Traits::NL> scalar_shr1(Scalar32<Traits::NL> a) noexcept {
    for (int i = 0; i < Traits::NL - 1; ++i) {
        a.v[i] = (a.v[i] >> 1) | (a.v[i + 1] << 31);
    }
    a.v[Traits::NL - 1] = (a.v[Traits::NL - 1] >> 1) | (a.hi << 31);
    a.hi >>= 1;
    return a;
}

template <typename Traits>
inline Scalar32<Traits::NL> scalar_half_mod(Scalar32<Traits::NL> a) noexcept {
    if ((a.v[0] & 1u) != 0u) {
        const Scalar32<Traits::NL> n = scalar_order<Traits>();
        uint64_t c = 0ULL;
        for (int i = 0; i < Traits::NL; ++i) {
            c += static_cast<uint64_t>(a.v[i]) + n.v[i];
            a.v[i] = static_cast<uint32_t>(c);
            c >>= 32;
        }
        a.hi += n.hi + static_cast<uint32_t>(c);
    }
    return scalar_shr1<Traits>(a);
}

// Binary extended GCD modular inverse mod odd prime order n (supports N_HI = 1 for p160).
template <typename Traits>
inline Scalar32<Traits::NL> scalar_inv(Scalar32<Traits::NL> a) noexcept {
    Scalar32<Traits::NL> u = scalar_canon<Traits>(a);
    if (scalar_is_zero<Traits>(u)) return scalar_zero<Traits>();
    Scalar32<Traits::NL> v = scalar_order<Traits>();
    Scalar32<Traits::NL> x1 = scalar_one<Traits>();
    Scalar32<Traits::NL> x2 = scalar_zero<Traits>();
    while (!scalar_is_one<Traits>(u) && !scalar_is_one<Traits>(v)) {
        if (scalar_is_zero<Traits>(u) || scalar_is_zero<Traits>(v)) {
            return scalar_zero<Traits>();
        }
        while ((u.v[0] & 1u) == 0u) {
            u = scalar_shr1<Traits>(u);
            x1 = scalar_half_mod<Traits>(x1);
        }
        while ((v.v[0] & 1u) == 0u) {
            v = scalar_shr1<Traits>(v);
            x2 = scalar_half_mod<Traits>(x2);
        }
        if (scalar_cmp<Traits>(u, v) >= 0) {
            u = scalar_sub<Traits>(u, v);
            x1 = scalar_sub<Traits>(x1, x2);
        } else {
            v = scalar_sub<Traits>(v, u);
            x2 = scalar_sub<Traits>(x2, x1);
        }
    }
    return scalar_is_one<Traits>(u) ? x1 : x2;
}

template <typename Traits>
PM_HD Scalar32<Traits::NL> scalar_from_u128(uint64_t lo, uint64_t hi64) noexcept {
    Scalar32<Traits::NL> r{};
    if (Traits::NL >= 1) r.v[0] = static_cast<uint32_t>(lo);
    if (Traits::NL >= 2) r.v[1] = static_cast<uint32_t>(lo >> 32);
    if (Traits::NL >= 3) r.v[2] = static_cast<uint32_t>(hi64);
    if (Traits::NL >= 4) r.v[3] = static_cast<uint32_t>(hi64 >> 32);
    return scalar_canon<Traits>(r);
}

template <typename Traits>
PM_HD EcPt32<Traits::NL> ec_mul32(const EcPt32<Traits::NL>& p, const Scalar32<Traits::NL>& k) noexcept {
    constexpr int NL = Traits::NL;
    JacPt32<NL> acc = {fe32_zero<NL>(), fe32_zero<NL>(), fe32_zero<NL>(), 1u};
    const int top_bit = (k.hi > 0u) ? (NL * 32) : (NL * 32 - 1);
    for (int bit = top_bit; bit >= 0; --bit) {
        acc = jac_dbl32<Traits>(acc);
        uint32_t bbit = (bit >= NL * 32) ? ((k.hi >> (bit - NL * 32)) & 1u)
                                         : ((k.v[bit >> 5] >> (bit & 31)) & 1u);
        if (bbit) acc = jac_add_mixed32<Traits>(acc, p);
    }
    return jac_to_aff32<Traits>(acc);
}

template <typename Traits>
PM_HD bool ec_on_curve32(const EcPt32<Traits::NL>& p) noexcept {
    using F = typename Traits::Field;
    constexpr int NL = Traits::NL;
    if (p.inf) return true;
    Fe32<NL> lhs = F::sqr(p.y);
    Fe32<NL> x2 = F::sqr(p.x);
    Fe32<NL> ax = fe32_is_zero(Traits::A_F) ? fe32_zero<NL>() : F::mul(Traits::A_F, p.x);
    Fe32<NL> rhs = F::add(F::mul(x2, p.x), F::add(ax, Traits::B_F));
    return fe32_eq(lhs, rhs);
}

// ---------------- GLV-6 & 2-fold Orbit Canonicalization ----------------
// Maps P (in field domain!) to its canonical representative within:
//   { +-P }                             (HAS_GLV6 == false: neg in {0,1}, rot == 0)
//   { +-P, +-phi(P), +-phi^2(P) }       (HAS_GLV6 == true:  neg in {0,1}, rot in {0,1,2})
// Returns both field-domain canonical point out_f AND canonical [0,p) point out_c,
// such that out = (-1)^out_neg * phi^{out_rot}(P).
template <typename Traits>
PM_HD void canon_orbit32(const EcPt32<Traits::NL>& p_f,
                         EcPt32<Traits::NL>& out_f,
                         EcPt32<Traits::NL>& out_c,
                         uint32_t& out_neg,
                         uint32_t& out_rot) noexcept {
    using F = typename Traits::Field;
    constexpr int NL = Traits::NL;
    if (p_f.inf) {
        out_f = p_f;
        out_c = p_f;
        out_neg = 0u;
        out_rot = 0u;
        return;
    }

    Fe32<NL> best_xf = p_f.x;
    Fe32<NL> best_xc = F::from_field(p_f.x);
    uint32_t rot = 0u;

    if (Traits::HAS_GLV6) {
        Fe32<NL> x1_f = F::mul(p_f.x, Traits::BETA_F);
        Fe32<NL> x2_f = F::mul(p_f.x, Traits::BETA2_F);
        Fe32<NL> x1_c = F::from_field(x1_f);
        Fe32<NL> x2_c = F::from_field(x2_f);
        if (fe32_cmp(x1_c, best_xc) < 0) {
            best_xc = x1_c;
            best_xf = x1_f;
            rot = 1u;
        }
        if (fe32_cmp(x2_c, best_xc) < 0) {
            best_xc = x2_c;
            best_xf = x2_f;
            rot = 2u;
        }
    }

    Fe32<NL> y_c = F::from_field(p_f.y);
    Fe32<NL> ny_c = y_c;
    if (!fe32_is_zero(y_c)) sub_raw32(F::P, y_c, ny_c);
    uint32_t neg = (fe32_cmp(y_c, ny_c) > 0) ? 1u : 0u;
    Fe32<NL> best_yc = neg ? ny_c : y_c;
    Fe32<NL> best_yf = neg ? F::neg(p_f.y) : p_f.y;

    out_f = {best_xf, best_yf, 0u};
    out_c = {best_xc, best_yc, 0u};
    out_neg = neg;
    out_rot = rot;
}

template <typename Traits>
PM_HD Scalar32<Traits::NL> apply_orbit_scalar(const Scalar32<Traits::NL>& s,
                                              uint32_t neg, uint32_t rot) noexcept {
    Scalar32<Traits::NL> r = s;
    if (Traits::HAS_GLV6) {
        if (rot == 1u) {
            r = scalar_mul<Traits>(r, fe32_to_scalar<Traits::NL>(Traits::LAM));
        } else if (rot == 2u) {
            r = scalar_mul<Traits>(r, fe32_to_scalar<Traits::NL>(Traits::LAM2));
        }
    }
    if (neg) r = scalar_neg<Traits>(r);
    return r;
}

// ---------------- Shared Walk Constants, Header & Replay Helpers ----------------
static constexpr uint32_t PM_TAB_SZ         = 64u;
static constexpr uint32_t PM_CYC_PERIOD     = 2048u;
static constexpr uint32_t PM_CYC_LAG        = 12u;
static constexpr uint32_t PM_CYC_BUMP       = 13u;
static constexpr uint32_t PM_FLAG_ESCAPED   = 1u << 0;
static constexpr uint32_t PM_FLAG_NEG_BIT   = 1u << 1;
static constexpr uint32_t PM_FLAG_ROT_SHIFT = 2u;

static constexpr uint64_t PM_DEFAULT_TABLE_SEED = 0x5090cafe1234ULL;

static constexpr uint32_t PM_DP_MAGIC      = 0x32444d50u; // "PMD2" (legacy v1)
static constexpr uint32_t PM_DP_VERSION    = 1u;
static constexpr uint32_t PM_DP_MAGIC_V3   = 0x33444d50u; // "PMD3" (self-describing v2)
static constexpr uint32_t PM_DP_VERSION_V3 = 2u;
static constexpr uint32_t PM_HDR_Q_MODE    = 1u;

#pragma pack(push, 1)
struct PrimeMidFileHeader {
    uint32_t magic;      // PM_DP_MAGIC_V3 ("PMD3")
    uint32_t version;    // PM_DP_VERSION_V3 (2u)
    uint32_t curve_id;   // CurveId (0..4)
    uint32_t dp_bits;    // DP trailing zero bits [1, 32]
    uint32_t tab_sz;     // PM_TAB_SZ (64u)
    uint32_t flags;      // PM_HDR_Q_MODE (bit 0)
    uint64_t n_rec;      // number of PrimeMidDpRec records following header
    uint64_t table_seed; // step-table seed
    uint32_t qx[6];      // canonical target Q.x in [0, p) (0 if table mode)
    uint32_t qy[6];      // canonical target Q.y in [0, p) (0 if table mode)
    uint32_t reserved;   // 0u
    uint32_t crc32;      // IEEE CRC-32 over preceding 92 bytes
};

struct PrimeMidDpRec {
    uint32_t x[6];     // canonical x in [0, p) (unused high limbs 0)
    uint32_t y[6];     // canonical y in [0, p) (y <= p - y)
    uint64_t seed;     // deterministic walk start seed
    uint32_t step;     // walk step count
    uint32_t flags;    // PM_FLAG_ESCAPED | (neg << 1) | (rot << 2)
    uint32_t rot;      // GLV-6 rotation index at canonicalization (0..2)
    uint32_t crc32;    // IEEE CRC-32 over preceding 68 bytes
};
#pragma pack(pop)

static_assert(sizeof(PrimeMidFileHeader) == 96, "PrimeMidFileHeader must be 96 bytes");
static_assert(sizeof(PrimeMidDpRec) == 72, "PrimeMidDpRec must be 72 bytes");

inline void seal_pm_hdr(PrimeMidFileHeader& h) {
    h.crc32 = c125_dp::ieee_crc32(&h, offsetof(PrimeMidFileHeader, crc32));
}

inline bool verify_pm_hdr_crc(const PrimeMidFileHeader& h) {
    return h.crc32 == c125_dp::ieee_crc32(&h, offsetof(PrimeMidFileHeader, crc32));
}

inline void seal_pm_rec(PrimeMidDpRec& r) {
    r.crc32 = c125_dp::ieee_crc32(&r, offsetof(PrimeMidDpRec, crc32));
}

inline bool verify_pm_rec_crc(const PrimeMidDpRec& r) {
    return r.crc32 == c125_dp::ieee_crc32(&r, offsetof(PrimeMidDpRec, crc32));
}

template <typename Traits>
inline void pm_walk_start_scalars(uint64_t seed,
                                  bool q_mode,
                                  Scalar32<Traits::NL>& a0,
                                  Scalar32<Traits::NL>& b0) noexcept {
    uint64_t st_a = seed ^ 0xa0761d6478bd642fULL;
    uint64_t alo = c125_dp::splitmix64(st_a);
    uint64_t ahi = c125_dp::splitmix64(st_a);
    a0 = scalar_from_u128<Traits>(alo, ahi);
    if (scalar_is_zero<Traits>(a0)) a0.v[0] = 1u;
    if (q_mode) {
        uint64_t st_b = seed ^ 0xe7037ed1a0b428dbULL;
        uint64_t blo = c125_dp::splitmix64(st_b);
        uint64_t bhi = c125_dp::splitmix64(st_b);
        b0 = scalar_from_u128<Traits>(blo, bhi);
        if (scalar_is_zero<Traits>(b0)) b0.v[0] = 1u;
    } else {
        b0 = scalar_zero<Traits>();
    }
}

template <typename Traits>
inline void pm_walk_start_point(uint64_t seed,
                                bool q_mode,
                                const EcPt32<Traits::NL>& Q_f,
                                Scalar32<Traits::NL>& a0,
                                Scalar32<Traits::NL>& b0,
                                EcPt32<Traits::NL>& out_pf,
                                EcPt32<Traits::NL>& out_pc,
                                uint32_t& out_neg,
                                uint32_t& out_rot) noexcept {
    constexpr int NL = Traits::NL;
    const EcPt32<NL> G32 = {Traits::GX_F, Traits::GY_F, 0u};
    pm_walk_start_scalars<Traits>(seed, q_mode, a0, b0);
    EcPt32<NL> p0 = ec_mul32<Traits>(G32, a0);
    if (q_mode) {
        p0 = ec_add32<Traits>(p0, ec_mul32<Traits>(Q_f, b0));
    }
    const Scalar32<NL> one_s = scalar_one<Traits>();
    while (p0.inf) {
        a0 = scalar_add<Traits>(a0, one_s);
        p0 = ec_add32<Traits>(p0, G32);
    }
    canon_orbit32<Traits>(p0, out_pf, out_pc, out_neg, out_rot);
}

template <typename Traits>
inline void pm_step_table(EcPt32<Traits::NL>* tab_pt,
                          Scalar32<Traits::NL>* tab_sc,
                          uint64_t table_seed = PM_DEFAULT_TABLE_SEED) noexcept {
    constexpr int NL = Traits::NL;
    const EcPt32<NL> G32 = {Traits::GX_F, Traits::GY_F, 0u};
    for (uint32_t j = 0u; j < PM_TAB_SZ; ++j) {
        uint64_t rng = table_seed ^ (0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(j + 1u));
        uint64_t lo = c125_dp::splitmix64(rng);
        uint64_t hi = c125_dp::splitmix64(rng);
        Scalar32<NL> s = scalar_from_u128<Traits>(lo, hi);
        if (scalar_is_zero<Traits>(s)) s.v[0] = 1u;
        tab_sc[j] = s;
        tab_pt[j] = ec_mul32<Traits>(G32, s);
    }
}

// Bit-exact step-for-step CPU/device replay matching k_prime_mid_ws:
// includes dx_zero bump, (neg||rot) && nj == j bump, and PM_CYC_PERIOD/LAG/BUMP escape.
// Returns true iff target_step >= 1, was not a skipped bump step, and (pc.x.v[0] & dp_mask) == 0.
template <typename Traits>
inline bool pm_replay_walk(uint64_t rec_seed,
                           bool q_mode,
                           const EcPt32<Traits::NL>& Q_f,
                           const EcPt32<Traits::NL>* tab_pt,
                           const Scalar32<Traits::NL>* tab_sc,
                           uint32_t target_step,
                           uint32_t dp_mask,
                           EcPt32<Traits::NL>* out_pf,
                           EcPt32<Traits::NL>* out_pc,
                           Scalar32<Traits::NL>* out_a,
                           Scalar32<Traits::NL>* out_b,
                           uint32_t* out_flags,
                           uint32_t* out_rot) noexcept {
    using F = typename Traits::Field;
    constexpr int NL = Traits::NL;

    EcPt32<NL> pf{}, pc{};
    Scalar32<NL> a{}, b{};
    uint32_t neg = 0u, rot = 0u;
    pm_walk_start_point<Traits>(rec_seed, q_mode, Q_f, a, b, pf, pc, neg, rot);
    a = apply_orbit_scalar<Traits>(a, neg, rot);
    b = apply_orbit_scalar<Traits>(b, neg, rot);

    uint32_t j = pc.x.v[0] & (PM_TAB_SZ - 1u);
    uint32_t cyc_tag = pc.x.v[0];
    uint32_t esc = 0u;
    uint32_t last_neg = neg;
    uint32_t last_rot = rot;
    bool last_was_bump = (target_step == 0u);

    if (target_step == 0u) return false;
    for (uint32_t st = 1u; ; ++st) {
        Fe32<NL> dx = F::sub(tab_pt[j].x, pf.x);
        if (fe32_is_zero(dx)) {
            j = (j + 1u) & (PM_TAB_SZ - 1u);
            last_was_bump = true;
            if (st == target_step) break;
            continue;
        }
        EcPt32<NL> nxt_raw = ec_add32<Traits>(pf, tab_pt[j]);
        EcPt32<NL> nf{}, nc{};
        uint32_t nneg = 0u, nrot = 0u;
        canon_orbit32<Traits>(nxt_raw, nf, nc, nneg, nrot);
        uint32_t nj = nc.x.v[0] & (PM_TAB_SZ - 1u);
        if ((nneg != 0u || nrot != 0u) && nj == j) {
            j = (j + 1u) & (PM_TAB_SZ - 1u);
            last_was_bump = true;
            if (st == target_step) break;
            continue;
        }
        a = apply_orbit_scalar<Traits>(scalar_add<Traits>(a, tab_sc[j]), nneg, nrot);
        b = apply_orbit_scalar<Traits>(b, nneg, nrot);
        pf = nf;
        pc = nc;
        last_neg = nneg;
        last_rot = nrot;
        last_was_bump = false;

        const uint32_t ph = st & (PM_CYC_PERIOD - 1u);
        if (ph == 0u) {
            cyc_tag = pc.x.v[0];
        } else if (ph == PM_CYC_LAG && pc.x.v[0] == cyc_tag) {
            nj = (nj + PM_CYC_BUMP) & (PM_TAB_SZ - 1u);
            esc |= PM_FLAG_ESCAPED;
        }
        j = nj;
        if (st == target_step) break;
    }

    const uint32_t flags = esc
        | ((last_neg & 1u) ? PM_FLAG_NEG_BIT : 0u)
        | ((last_rot & 3u) << PM_FLAG_ROT_SHIFT);
    if (out_pf) *out_pf = pf;
    if (out_pc) *out_pc = pc;
    if (out_a) *out_a = a;
    if (out_b) *out_b = b;
    if (out_flags) *out_flags = flags;
    if (out_rot) *out_rot = last_rot;
    return (!last_was_bump) && ((pc.x.v[0] & dp_mask) == 0u);
}

// Note: format/CRC adapter only — NOT walk-compatible with curve125_ws.cu / curve125_replay.cpp:
//   - PM_TAB_SZ=64 != C125_TAB_SZ=256
//   - canon_orbit32 picks min(y, p - y) rather than even-y parity used by curve125_dp.hpp
//   - flags bits 1..3 (neg bit 1, rot bits 2..3) differ from curve125_dp.hpp (bit 0 FLAG_ESCAPED only)
inline c125_dp::DpRec to_c125_dprec(const PrimeMidDpRec& r) {
    c125_dp::DpRec d{};
    for (int i = 0; i < 4; ++i) {
        d.x[i] = r.x[i];
        d.y[i] = r.y[i];
    }
    d.seed = r.seed;
    d.step = r.step;
    d.flags = r.flags;
    c125_dp::seal_rec(d);
    return d;
}

template <int NL>
PM_HD void pack_pm_rec(PrimeMidDpRec& dst, const Fe32<NL>& xc, const Fe32<NL>& yc,
                       uint64_t seed, uint32_t step, uint32_t flags, uint32_t rot) noexcept {
    for (int i = 0; i < 6; ++i) {
        dst.x[i] = (i < NL) ? xc.v[i] : 0u;
        dst.y[i] = (i < NL) ? yc.v[i] : 0u;
    }
    dst.seed = seed;
    dst.step = step;
    dst.flags = flags;
    dst.rot = rot;
    dst.crc32 = c125_dp::ieee_crc32(&dst, offsetof(PrimeMidDpRec, crc32));
}

} // namespace prime_mid_32
