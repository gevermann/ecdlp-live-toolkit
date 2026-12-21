// Clean-room MIT native 2-limb (128-bit) Montgomery field, F_{p^12} tower,
// Frobenius, and T_12(Fp) orbit-leaf identity for bn-128 (ecdlp.live).
//
// Curve constants:
//   p = 0x800035859fb80c906d94fd828a58b687 (128b, p == 3 mod 4, p == 1 mod 6)
//   r = 0x800035859fb80c8fb88fe477193955c1 (128b, p/r = 1.0000000000)
//   u = 1474441105, k = 12, E: y^2 = x^3 + 3
// Tower:
//   Fp2  = Fp[i]  / (i^2 + 1)
//   Fp6  = Fp2[v] / (v^3 - xi),  xi = 5 + i  (non-square & non-cube in Fp2)
//   Fp12 = Fp6[w] / (w^2 - v)
//
// Host-and-CUDA compatible (uses __uint128_t on host and PTX-friendly carry/mulhi).
#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>

namespace bn128 {

#if defined(__CUDACC__)
#define BN_HD __host__ __device__ inline
#else
#define BN_HD inline
#endif

struct Fp {
    uint64_t v[2];
};

struct Fr {
    uint64_t v[2];
};

struct Fp2 {
    Fp c0, c1;
};

struct Fp6 {
    Fp2 c0, c1, c2;
};

struct Fp12 {
    Fp6 c0, c1;
};

struct Mod128 {
    uint64_t m[2];      // modulus (< 2^128, odd)
    uint64_t inv64;     // -m^{-1} mod 2^64
    uint64_t one[2];    // 2^128 mod m (Montgomery 1)
    uint64_t r2[2];     // 2^256 mod m
};

struct Curve128 {
    Mod128 p;
    Mod128 r;
    Fr frob_p_mod_r;      // canonical p mod r
    Fp2 frob_g1[5];       // Montgomery xi^{k*(p-1)/6} for k = 1..5
};

// -----------------------------------------------------------------------------
// Predicates & 128-bit helpers
// -----------------------------------------------------------------------------

BN_HD constexpr Fp fp_zero() { return Fp{{0ULL, 0ULL}}; }
BN_HD constexpr Fp fp_one_canon() { return Fp{{1ULL, 0ULL}}; }
BN_HD constexpr Fr fr_zero() { return Fr{{0ULL, 0ULL}}; }
BN_HD constexpr Fr fr_one_canon() { return Fr{{1ULL, 0ULL}}; }

BN_HD bool u128_is_zero(const uint64_t a[2]) { return (a[0] | a[1]) == 0ULL; }
BN_HD bool u128_eq(const uint64_t a[2], const uint64_t b[2]) { return a[0] == b[0] && a[1] == b[1]; }
BN_HD int u128_cmp(const uint64_t a[2], const uint64_t b[2]) {
    if (a[1] != b[1]) return a[1] < b[1] ? -1 : 1;
    if (a[0] != b[0]) return a[0] < b[0] ? -1 : 1;
    return 0;
}

BN_HD bool fp_is_zero(const Fp& a) { return u128_is_zero(a.v); }
BN_HD bool fp_eq(const Fp& a, const Fp& b) { return u128_eq(a.v, b.v); }
BN_HD int fp_cmp(const Fp& a, const Fp& b) { return u128_cmp(a.v, b.v); }
BN_HD bool fp_lt(const Fp& a, const Fp& b) { return u128_cmp(a.v, b.v) < 0; }

BN_HD bool fr_is_zero(const Fr& a) { return u128_is_zero(a.v); }
BN_HD bool fr_eq(const Fr& a, const Fr& b) { return u128_eq(a.v, b.v); }
BN_HD bool fr_lt(const Fr& a, const Fr& b) { return u128_cmp(a.v, b.v) < 0; }

namespace detail {

BN_HD uint64_t mul64_hi(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
    return __umul64hi(a, b);
#else
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
}

// 2-limb add with carry out (0 or 1).
BN_HD uint64_t add2(const uint64_t a[2], const uint64_t b[2], uint64_t out[2]) {
    uint64_t s0 = a[0] + b[0];
    uint64_t c0 = (s0 < a[0]) ? 1ULL : 0ULL;
    uint64_t s1 = a[1] + b[1];
    uint64_t c1 = (s1 < a[1]) ? 1ULL : 0ULL;
    uint64_t s1c = s1 + c0;
    uint64_t c2 = (s1c < s1) ? 1ULL : 0ULL;
    out[0] = s0;
    out[1] = s1c;
    return c1 + c2;
}

// 2-limb sub with borrow out (0 or 1).
BN_HD uint64_t sub2(const uint64_t a[2], const uint64_t b[2], uint64_t out[2]) {
    uint64_t b0 = (a[0] < b[0]) ? 1ULL : 0ULL;
    uint64_t d0 = a[0] - b[0];
    uint64_t d1a = a[1] - b[1];
    uint64_t b1 = (a[1] < b[1]) ? 1ULL : 0ULL;
    uint64_t d1 = d1a - b0;
    uint64_t b2 = (d1a < b0) ? 1ULL : 0ULL;
    out[0] = d0;
    out[1] = d1;
    return b1 + b2;
}

BN_HD void mod_add(const Mod128& mod, const uint64_t a[2], const uint64_t b[2], uint64_t out[2]) {
    uint64_t c = add2(a, b, out);
    if (c || u128_cmp(out, mod.m) >= 0) sub2(out, mod.m, out);
}

BN_HD void mod_sub(const Mod128& mod, const uint64_t a[2], const uint64_t b[2], uint64_t out[2]) {
    uint64_t br = sub2(a, b, out);
    if (br) add2(out, mod.m, out);
}

BN_HD void mod_neg(const Mod128& mod, const uint64_t a[2], uint64_t out[2]) {
    if (u128_is_zero(a)) {
        out[0] = out[1] = 0ULL;
    } else {
        sub2(mod.m, a, out);
    }
}

// CIOS 2-limb Montgomery multiplication: out = a * b * 2^{-128} mod m.
// Tracks the top carry in `extra` so all odd moduli m < 2^128 work cleanly
// (including bn-128 p and r, which have bit 127 set).
BN_HD void mod_mont_mul(const Mod128& mod, const uint64_t a[2], const uint64_t b[2], uint64_t out[2]) {
    uint64_t t[3] = {0ULL, 0ULL, 0ULL};
    uint64_t extra = 0ULL;

    for (int i = 0; i < 2; ++i) {
        // t += a * b[i]
        uint64_t carry = 0ULL;
        for (int j = 0; j < 2; ++j) {
            uint64_t lo = a[j] * b[i];
            uint64_t hi = mul64_hi(a[j], b[i]);
            uint64_t s1 = t[j] + lo;
            uint64_t c1 = (s1 < t[j]) ? 1ULL : 0ULL;
            uint64_t s2 = s1 + carry;
            uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
            t[j] = s2;
            carry = hi + c1 + c2;
        }
        uint64_t s = t[2] + carry;
        extra = (s < t[2]) ? 1ULL : 0ULL;
        t[2] = s;

        // m_i = t[0] * inv64 mod 2^64; t = (t + m_i * mod.m) >> 64
        uint64_t mi = t[0] * mod.inv64;
        carry = 0ULL;
        {
            uint64_t lo = mi * mod.m[0];
            uint64_t hi = mul64_hi(mi, mod.m[0]);
            uint64_t s1 = t[0] + lo;
            uint64_t c1 = (s1 < t[0]) ? 1ULL : 0ULL;
            carry = hi + c1;
        }
        {
            uint64_t lo = mi * mod.m[1];
            uint64_t hi = mul64_hi(mi, mod.m[1]);
            uint64_t s1 = t[1] + lo;
            uint64_t c1 = (s1 < t[1]) ? 1ULL : 0ULL;
            uint64_t s2 = s1 + carry;
            uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
            t[0] = s2;
            carry = hi + c1 + c2;
        }
        uint64_t st2 = t[2] + carry;
        uint64_t c3 = (st2 < t[2]) ? 1ULL : 0ULL;
        t[1] = st2;
        t[2] = extra + c3;
        extra = 0ULL;
    }
    out[0] = t[0];
    out[1] = t[1];
    if (t[2] || u128_cmp(out, mod.m) >= 0) sub2(out, mod.m, out);
}

BN_HD int clz64(uint64_t w) {
#ifdef __CUDA_ARCH__
    return __clzll(static_cast<long long>(w));
#else
    return __builtin_clzll(w);
#endif
}

BN_HD void mod_mont_pow(const Mod128& mod, const uint64_t base_in[2], const uint64_t exp[2], uint64_t out[2]) {
    uint64_t res[2] = {mod.one[0], mod.one[1]};
    uint64_t base[2] = {base_in[0], base_in[1]};
    for (int l = 0; l < 2; ++l) {
        uint64_t w = exp[l];
        int bits = (l == 0 && exp[1] != 0ULL) ? 64 : (w ? (64 - clz64(w)) : 0);
        for (int b = 0; b < bits; ++b) {
            if (w & 1ULL) mod_mont_mul(mod, res, base, res);
            if (b + 1 < bits || (l == 0 && exp[1] != 0ULL)) {
                mod_mont_mul(mod, base, base, base);
            }
            w >>= 1;
        }
    }
    out[0] = res[0];
    out[1] = res[1];
}

BN_HD void mod_mont_inv(const Mod128& mod, const uint64_t a[2], uint64_t out[2]) {
    if (u128_is_zero(a)) {
        out[0] = out[1] = 0ULL;
        return;
    }
    uint64_t e[2] = {mod.m[0], mod.m[1]};
    uint64_t two[2] = {2ULL, 0ULL};
    sub2(e, two, e);
    mod_mont_pow(mod, a, e, out);
}

} // namespace detail

// -----------------------------------------------------------------------------
// Fp & Fr operations (Montgomery domain unless named *_canon)
// -----------------------------------------------------------------------------

BN_HD Fp fp_add(const Curve128& c, const Fp& a, const Fp& b) { Fp o; detail::mod_add(c.p, a.v, b.v, o.v); return o; }
BN_HD Fp fp_sub(const Curve128& c, const Fp& a, const Fp& b) { Fp o; detail::mod_sub(c.p, a.v, b.v, o.v); return o; }
BN_HD Fp fp_neg(const Curve128& c, const Fp& a) { Fp o; detail::mod_neg(c.p, a.v, o.v); return o; }
BN_HD Fp fp_dbl(const Curve128& c, const Fp& a) { return fp_add(c, a, a); }
BN_HD Fp fp_mul(const Curve128& c, const Fp& a, const Fp& b) { Fp o; detail::mod_mont_mul(c.p, a.v, b.v, o.v); return o; }
BN_HD Fp fp_sqr(const Curve128& c, const Fp& a) { return fp_mul(c, a, a); }
BN_HD Fp fp_inv(const Curve128& c, const Fp& a) { Fp o; detail::mod_mont_inv(c.p, a.v, o.v); return o; }
BN_HD Fp fp_to_mont(const Curve128& c, const Fp& a) { Fp o; detail::mod_mont_mul(c.p, a.v, c.p.r2, o.v); return o; }
BN_HD Fp fp_from_mont(const Curve128& c, const Fp& a) { uint64_t one[2] = {1ULL, 0ULL}; Fp o; detail::mod_mont_mul(c.p, a.v, one, o.v); return o; }
BN_HD Fp fp_one_mont(const Curve128& c) { return Fp{{c.p.one[0], c.p.one[1]}}; }
BN_HD Fp fp_mod_p(const Curve128& c, const Fp& a) {
    Fp o = a;
    if (u128_cmp(o.v, c.p.m) >= 0) detail::sub2(o.v, c.p.m, o.v);
    return o;
}

BN_HD Fr fr_to_mont(const Curve128& c, const Fr& a) { Fr o; detail::mod_mont_mul(c.r, a.v, c.r.r2, o.v); return o; }
BN_HD Fr fr_from_mont(const Curve128& c, const Fr& a) { uint64_t one[2] = {1ULL, 0ULL}; Fr o; detail::mod_mont_mul(c.r, a.v, one, o.v); return o; }
BN_HD Fr fr_mod_r(const Curve128& c, const Fr& a) {
    Fr o = a;
    if (u128_cmp(o.v, c.r.m) >= 0) detail::sub2(o.v, c.r.m, o.v);
    return o;
}
BN_HD Fr fr_add_canon(const Curve128& c, const Fr& a, const Fr& b) { Fr o; detail::mod_add(c.r, a.v, b.v, o.v); return o; }
BN_HD Fr fr_sub_canon(const Curve128& c, const Fr& a, const Fr& b) { Fr o; detail::mod_sub(c.r, a.v, b.v, o.v); return o; }
BN_HD Fr fr_neg_canon(const Curve128& c, const Fr& a) { Fr o; detail::mod_neg(c.r, a.v, o.v); return o; }
BN_HD Fr fr_mul_canon(const Curve128& c, const Fr& a, const Fr& b) {
    Fr am = fr_to_mont(c, a);
    Fr bm = fr_to_mont(c, b);
    Fr om;
    detail::mod_mont_mul(c.r, am.v, bm.v, om.v);
    return fr_from_mont(c, om);
}
BN_HD Fr fr_inv_canon(const Curve128& c, const Fr& a) {
    Fr am = fr_to_mont(c, a);
    Fr im;
    detail::mod_mont_inv(c.r, am.v, im.v);
    return fr_from_mont(c, im);
}
BN_HD Fr fr_pow_u64_canon(const Curve128& c, const Fr& a, uint64_t e) {
    uint64_t ev[2] = {e, 0ULL};
    Fr am = fr_to_mont(c, a);
    Fr om;
    detail::mod_mont_pow(c.r, am.v, ev, om.v);
    return fr_from_mont(c, om);
}

// -----------------------------------------------------------------------------
// Fp2 = Fp[i] / (i^2 + 1)  (Montgomery domain)
// -----------------------------------------------------------------------------

BN_HD Fp2 fp2_zero() { return Fp2{fp_zero(), fp_zero()}; }
BN_HD Fp2 fp2_one(const Curve128& c) { return Fp2{fp_one_mont(c), fp_zero()}; }
BN_HD bool fp2_is_zero(const Fp2& a) { return fp_is_zero(a.c0) && fp_is_zero(a.c1); }
BN_HD bool fp2_eq(const Fp2& a, const Fp2& b) { return fp_eq(a.c0, b.c0) && fp_eq(a.c1, b.c1); }
BN_HD Fp2 fp2_add(const Curve128& c, const Fp2& a, const Fp2& b) { return Fp2{fp_add(c, a.c0, b.c0), fp_add(c, a.c1, b.c1)}; }
BN_HD Fp2 fp2_sub(const Curve128& c, const Fp2& a, const Fp2& b) { return Fp2{fp_sub(c, a.c0, b.c0), fp_sub(c, a.c1, b.c1)}; }
BN_HD Fp2 fp2_neg(const Curve128& c, const Fp2& a) { return Fp2{fp_neg(c, a.c0), fp_neg(c, a.c1)}; }
BN_HD Fp2 fp2_dbl(const Curve128& c, const Fp2& a) { return Fp2{fp_dbl(c, a.c0), fp_dbl(c, a.c1)}; }
BN_HD Fp2 fp2_conj(const Curve128& c, const Fp2& a) { return Fp2{a.c0, fp_neg(c, a.c1)}; }

BN_HD Fp2 fp2_mul(const Curve128& c, const Fp2& a, const Fp2& b) {
    Fp aa = fp_mul(c, a.c0, b.c0);
    Fp bb = fp_mul(c, a.c1, b.c1);
    Fp c0 = fp_sub(c, aa, bb);
    Fp c1 = fp_sub(c, fp_mul(c, fp_add(c, a.c0, a.c1), fp_add(c, b.c0, b.c1)), fp_add(c, aa, bb));
    return Fp2{c0, c1};
}

BN_HD Fp2 fp2_sqr(const Curve128& c, const Fp2& a) {
    Fp c0 = fp_mul(c, fp_sub(c, a.c0, a.c1), fp_add(c, a.c0, a.c1));
    Fp c1 = fp_dbl(c, fp_mul(c, a.c0, a.c1));
    return Fp2{c0, c1};
}

// Multiply by xi = 5 + i: 0 Fp-muls! ((5*a0 - a1) + (a0 + 5*a1)*i)
BN_HD Fp2 fp2_mul_xi(const Curve128& c, const Fp2& a) {
    Fp a0_5 = fp_add(c, fp_dbl(c, fp_dbl(c, a.c0)), a.c0);
    Fp a1_5 = fp_add(c, fp_dbl(c, fp_dbl(c, a.c1)), a.c1);
    return Fp2{fp_sub(c, a0_5, a.c1), fp_add(c, a.c0, a1_5)};
}

BN_HD Fp2 fp2_inv(const Curve128& c, const Fp2& a) {
    if (fp2_is_zero(a)) return fp2_zero();
    Fp ninv = fp_inv(c, fp_add(c, fp_sqr(c, a.c0), fp_sqr(c, a.c1)));
    return Fp2{fp_mul(c, a.c0, ninv), fp_neg(c, fp_mul(c, a.c1, ninv))};
}

BN_HD Fp2 fp2_to_mont(const Curve128& c, const Fp2& a) { return Fp2{fp_to_mont(c, a.c0), fp_to_mont(c, a.c1)}; }
BN_HD Fp2 fp2_from_mont(const Curve128& c, const Fp2& a) { return Fp2{fp_from_mont(c, a.c0), fp_from_mont(c, a.c1)}; }

// -----------------------------------------------------------------------------
// Fp6 = Fp2[v] / (v^3 - xi)  (Montgomery domain)
// -----------------------------------------------------------------------------

BN_HD Fp6 fp6_zero() { return Fp6{fp2_zero(), fp2_zero(), fp2_zero()}; }
BN_HD Fp6 fp6_one(const Curve128& c) { return Fp6{fp2_one(c), fp2_zero(), fp2_zero()}; }
BN_HD bool fp6_is_zero(const Fp6& a) { return fp2_is_zero(a.c0) && fp2_is_zero(a.c1) && fp2_is_zero(a.c2); }
BN_HD bool fp6_eq(const Fp6& a, const Fp6& b) { return fp2_eq(a.c0, b.c0) && fp2_eq(a.c1, b.c1) && fp2_eq(a.c2, b.c2); }
BN_HD Fp6 fp6_add(const Curve128& c, const Fp6& a, const Fp6& b) { return Fp6{fp2_add(c, a.c0, b.c0), fp2_add(c, a.c1, b.c1), fp2_add(c, a.c2, b.c2)}; }
BN_HD Fp6 fp6_sub(const Curve128& c, const Fp6& a, const Fp6& b) { return Fp6{fp2_sub(c, a.c0, b.c0), fp2_sub(c, a.c1, b.c1), fp2_sub(c, a.c2, b.c2)}; }
BN_HD Fp6 fp6_neg(const Curve128& c, const Fp6& a) { return Fp6{fp2_neg(c, a.c0), fp2_neg(c, a.c1), fp2_neg(c, a.c2)}; }
BN_HD Fp6 fp6_dbl(const Curve128& c, const Fp6& a) { return Fp6{fp2_dbl(c, a.c0), fp2_dbl(c, a.c1), fp2_dbl(c, a.c2)}; }
BN_HD Fp6 fp6_mul_v(const Curve128& c, const Fp6& a) { return Fp6{fp2_mul_xi(c, a.c2), a.c0, a.c1}; }

BN_HD Fp6 fp6_mul(const Curve128& c, const Fp6& a, const Fp6& b) {
    Fp2 v0 = fp2_mul(c, a.c0, b.c0);
    Fp2 v1 = fp2_mul(c, a.c1, b.c1);
    Fp2 v2 = fp2_mul(c, a.c2, b.c2);
    Fp2 c0 = fp2_add(c, v0, fp2_mul_xi(c, fp2_sub(c, fp2_mul(c, fp2_add(c, a.c1, a.c2), fp2_add(c, b.c1, b.c2)), fp2_add(c, v1, v2))));
    Fp2 c1 = fp2_add(c, fp2_sub(c, fp2_mul(c, fp2_add(c, a.c0, a.c1), fp2_add(c, b.c0, b.c1)), fp2_add(c, v0, v1)), fp2_mul_xi(c, v2));
    Fp2 c2 = fp2_add(c, fp2_sub(c, fp2_mul(c, fp2_add(c, a.c0, a.c2), fp2_add(c, b.c0, b.c2)), fp2_add(c, v0, v2)), v1);
    return Fp6{c0, c1, c2};
}

BN_HD Fp6 fp6_sqr(const Curve128& c, const Fp6& a) {
    Fp2 s0 = fp2_sqr(c, a.c0);
    Fp2 ab = fp2_mul(c, a.c0, a.c1);
    Fp2 s1 = fp2_dbl(c, ab);
    Fp2 s2 = fp2_sqr(c, fp2_add(c, fp2_sub(c, a.c0, a.c1), a.c2));
    Fp2 bc = fp2_mul(c, a.c1, a.c2);
    Fp2 s3 = fp2_dbl(c, bc);
    Fp2 s4 = fp2_sqr(c, a.c2);
    Fp2 c0 = fp2_add(c, s0, fp2_mul_xi(c, s3));
    Fp2 c1 = fp2_add(c, s1, fp2_mul_xi(c, s4));
    Fp2 c2 = fp2_sub(c, fp2_add(c, fp2_add(c, s1, s2), s3), fp2_add(c, s0, s4));
    return Fp6{c0, c1, c2};
}

BN_HD Fp6 fp6_inv(const Curve128& c, const Fp6& a) {
    if (fp6_is_zero(a)) return fp6_zero();
    Fp2 t0 = fp2_sub(c, fp2_sqr(c, a.c0), fp2_mul_xi(c, fp2_mul(c, a.c1, a.c2)));
    Fp2 t1 = fp2_sub(c, fp2_mul_xi(c, fp2_sqr(c, a.c2)), fp2_mul(c, a.c0, a.c1));
    Fp2 t2 = fp2_sub(c, fp2_sqr(c, a.c1), fp2_mul(c, a.c0, a.c2));
    Fp2 det = fp2_add(c, fp2_mul(c, a.c0, t0),
                      fp2_mul_xi(c, fp2_add(c, fp2_mul(c, a.c2, t1), fp2_mul(c, a.c1, t2))));
    Fp2 dinv = fp2_inv(c, det);
    return Fp6{fp2_mul(c, t0, dinv), fp2_mul(c, t1, dinv), fp2_mul(c, t2, dinv)};
}

BN_HD Fp6 fp6_to_mont(const Curve128& c, const Fp6& a) { return Fp6{fp2_to_mont(c, a.c0), fp2_to_mont(c, a.c1), fp2_to_mont(c, a.c2)}; }
BN_HD Fp6 fp6_from_mont(const Curve128& c, const Fp6& a) { return Fp6{fp2_from_mont(c, a.c0), fp2_from_mont(c, a.c1), fp2_from_mont(c, a.c2)}; }

// -----------------------------------------------------------------------------
// Fp12 = Fp6[w] / (w^2 - v)  (Montgomery domain)
// -----------------------------------------------------------------------------

BN_HD Fp12 fp12_zero() { return Fp12{fp6_zero(), fp6_zero()}; }
BN_HD Fp12 fp12_one(const Curve128& c) { return Fp12{fp6_one(c), fp6_zero()}; }
BN_HD bool fp12_is_zero(const Fp12& a) { return fp6_is_zero(a.c0) && fp6_is_zero(a.c1); }
BN_HD bool fp12_is_one(const Curve128& c, const Fp12& a) { return fp6_eq(a.c0, fp6_one(c)) && fp6_is_zero(a.c1); }
BN_HD bool fp12_eq(const Fp12& a, const Fp12& b) { return fp6_eq(a.c0, b.c0) && fp6_eq(a.c1, b.c1); }
BN_HD Fp12 fp12_conj(const Curve128& c, const Fp12& a) { return Fp12{a.c0, fp6_neg(c, a.c1)}; }

BN_HD Fp12 fp12_mul(const Curve128& c, const Fp12& a, const Fp12& b) {
    Fp6 aa = fp6_mul(c, a.c0, b.c0);
    Fp6 bb = fp6_mul(c, a.c1, b.c1);
    Fp6 c0 = fp6_add(c, aa, fp6_mul_v(c, bb));
    Fp6 c1 = fp6_sub(c, fp6_mul(c, fp6_add(c, a.c0, a.c1), fp6_add(c, b.c0, b.c1)), fp6_add(c, aa, bb));
    return Fp12{c0, c1};
}

BN_HD Fp12 fp12_sqr(const Curve128& c, const Fp12& a) {
    Fp6 ab = fp6_mul(c, a.c0, a.c1);
    Fp6 c0 = fp6_sub(c, fp6_mul(c, fp6_add(c, a.c0, a.c1), fp6_add(c, a.c0, fp6_mul_v(c, a.c1))),
                     fp6_add(c, ab, fp6_mul_v(c, ab)));
    return Fp12{c0, fp6_dbl(c, ab)};
}

BN_HD Fp12 fp12_inv(const Curve128& c, const Fp12& a) {
    if (fp12_is_zero(a)) return fp12_zero();
    Fp6 norm = fp6_sub(c, fp6_sqr(c, a.c0), fp6_mul_v(c, fp6_sqr(c, a.c1)));
    Fp6 ninv = fp6_inv(c, norm);
    return Fp12{fp6_mul(c, a.c0, ninv), fp6_neg(c, fp6_mul(c, a.c1, ninv))};
}

BN_HD Fp12 fp12_frobenius_1(const Curve128& c, const Fp12& a) {
    return Fp12{
        Fp6{fp2_conj(c, a.c0.c0),
            fp2_mul(c, fp2_conj(c, a.c0.c1), c.frob_g1[1]),
            fp2_mul(c, fp2_conj(c, a.c0.c2), c.frob_g1[3])},
        Fp6{fp2_mul(c, fp2_conj(c, a.c1.c0), c.frob_g1[0]),
            fp2_mul(c, fp2_conj(c, a.c1.c1), c.frob_g1[2]),
            fp2_mul(c, fp2_conj(c, a.c1.c2), c.frob_g1[4])}};
}

BN_HD Fp12 fp12_scale_fp(const Curve128& c, const Fp12& a, const Fp& s) {
    return Fp12{
        Fp6{Fp2{fp_mul(c, a.c0.c0.c0, s), fp_mul(c, a.c0.c0.c1, s)},
            Fp2{fp_mul(c, a.c0.c1.c0, s), fp_mul(c, a.c0.c1.c1, s)},
            Fp2{fp_mul(c, a.c0.c2.c0, s), fp_mul(c, a.c0.c2.c1, s)}},
        Fp6{Fp2{fp_mul(c, a.c1.c0.c0, s), fp_mul(c, a.c1.c0.c1, s)},
            Fp2{fp_mul(c, a.c1.c1.c0, s), fp_mul(c, a.c1.c1.c1, s)},
            Fp2{fp_mul(c, a.c1.c2.c0, s), fp_mul(c, a.c1.c2.c1, s)}}};
}

BN_HD Fp12 fp12_to_mont(const Curve128& c, const Fp12& a) { return Fp12{fp6_to_mont(c, a.c0), fp6_to_mont(c, a.c1)}; }
BN_HD Fp12 fp12_from_mont(const Curve128& c, const Fp12& a) { return Fp12{fp6_from_mont(c, a.c0), fp6_from_mont(c, a.c1)}; }

BN_HD Fp12 fp12_pow_u128(const Curve128& c, const Fp12& a, const uint64_t exp[2]) {
    Fp12 res = fp12_one(c);
    Fp12 base = a;
    for (int l = 0; l < 2; ++l) {
        uint64_t w = exp[l];
        int bits = (l == 0 && exp[1] != 0ULL) ? 64 : (w ? (64 - detail::clz64(w)) : 0);
        for (int b = 0; b < bits; ++b) {
            if (w & 1ULL) res = fp12_mul(c, res, base);
            if (b + 1 < bits || (l == 0 && exp[1] != 0ULL)) base = fp12_sqr(c, base);
            w >>= 1;
        }
    }
    return res;
}

BN_HD Fp12 fp12_pow_fr(const Curve128& c, const Fp12& a, const Fr& e_canon) {
    return fp12_pow_u128(c, a, e_canon.v);
}

inline std::array<Fp, 12> fp12_to_array(const Fp12& a) {
    return {{a.c0.c0.c0, a.c0.c0.c1, a.c0.c1.c0, a.c0.c1.c1,
             a.c0.c2.c0, a.c0.c2.c1, a.c1.c0.c0, a.c1.c0.c1,
             a.c1.c1.c0, a.c1.c1.c1, a.c1.c2.c0, a.c1.c2.c1}};
}

inline bool fp12_lex_lt(const Fp12& a, const Fp12& b) {
    auto pa = fp12_to_array(a);
    auto pb = fp12_to_array(b);
    for (int i = 0; i < 12; ++i) {
        int cmp = fp_cmp(pa[i], pb[i]);
        if (cmp < 0) return true;
        if (cmp > 0) return false;
    }
    return false;
}

// -----------------------------------------------------------------------------
// Botrel's 21-mul T_12(Fp) Orbit-Leaf Identity (adapted for xi = 5 + i, 0 extra muls)
//   N_leaf(X) / D_leaf(X) = sum_{t=0}^{11} nu^{p^t} / (1 - omega^{p^t} X)
// Outputs canonical [0, p) Fp coefficients; D_leaf(X) = 1 + X * D_tilde(X).
// -----------------------------------------------------------------------------

namespace detail {

BN_HD Fp mul2(const Curve128& c, const Fp& x) { return fp_dbl(c, x); }
BN_HD Fp mul3(const Curve128& c, const Fp& x) { return fp_add(c, x, fp_dbl(c, x)); }
BN_HD Fp mul4(const Curve128& c, const Fp& x) { return fp_dbl(c, fp_dbl(c, x)); }
BN_HD Fp mul5(const Curve128& c, const Fp& x) { return fp_add(c, x, mul4(c, x)); }
BN_HD Fp mul6(const Curve128& c, const Fp& x) { return fp_dbl(c, mul3(c, x)); }
BN_HD Fp mul10(const Curve128& c, const Fp& x) { return fp_dbl(c, mul5(c, x)); }

BN_HD Fp fp2_norm2(const Curve128& c, const Fp2& x) {
    return fp_add(c, fp_sqr(c, x.c0), fp_sqr(c, x.c1));
}
BN_HD Fp fp2_trace_conj_mul(const Curve128& c, const Fp2& x, const Fp2& y) {
    return fp_dbl(c, fp_add(c, fp_mul(c, x.c0, y.c0), fp_mul(c, x.c1, y.c1)));
}
BN_HD Fp fp6_mul_c0_re(const Curve128& c, const Fp6& A, const Fp6& B) {
    Fp re0 = fp_sub(c, fp_mul(c, A.c0.c0, B.c0.c0), fp_mul(c, A.c0.c1, B.c0.c1));
    Fp2 z = fp2_add(c, fp2_mul(c, A.c1, B.c2), fp2_mul(c, A.c2, B.c1));
    return fp_add(c, re0, fp2_mul_xi(c, z).c0);
}
BN_HD void expand_trace_u5(const Curve128& c, const Fp q[6], Fp S[11]) {
    S[0] = S[10] = q[5];
    S[1] = S[9] = q[4];
    S[2] = S[8] = fp_add(c, q[3], mul5(c, q[5]));
    S[3] = S[7] = fp_add(c, q[2], mul4(c, q[4]));
    S[4] = S[6] = fp_add(c, q[1], fp_add(c, mul3(c, q[3]), mul10(c, q[5])));
    S[5] = fp_add(c, q[0], fp_add(c, mul2(c, q[2]), mul6(c, q[4])));
}

} // namespace detail

BN_HD void torus12_orbit_leaf(
    const Curve128& ctx,
    const Fp12& omega,
    const Fp12& nu,
    Fp out_N[12],
    Fp out_D_tilde[12])
{
    Fp6 tau = fp6_dbl(ctx, omega.c0);
    Fp2 a1 = fp2_add(ctx, tau.c0, fp2_dbl(ctx, tau.c0));
    Fp2 t0_sq = fp2_sqr(ctx, tau.c0);
    Fp2 xi_t1_t2 = fp2_mul_xi(ctx, fp2_mul(ctx, tau.c1, tau.c2));
    Fp2 diff = fp2_sub(ctx, t0_sq, xi_t1_t2);
    Fp2 a2 = fp2_add(ctx, diff, fp2_dbl(ctx, diff));
    Fp2 t0_sq_3 = fp2_add(ctx, t0_sq, fp2_dbl(ctx, t0_sq));
    Fp2 a1_sq = fp2_add(ctx, t0_sq_3, fp2_dbl(ctx, t0_sq_3));
    Fp one = fp_one_mont(ctx);
    Fp four = fp_dbl(ctx, fp_dbl(ctx, one));
    Fp2 a3 = fp2_sub(ctx, a1_sq, fp2_dbl(ctx, a2));
    a3.c0 = fp_sub(ctx, a3.c0, four);

    Fp2 p2 = fp2_neg(ctx, a1);
    const Fp2& p1 = a2;
    Fp2 p0 = fp2_neg(ctx, a3);

    Fp u[7];
    u[6] = one;
    u[5] = fp_dbl(ctx, p2.c0);
    u[4] = fp_add(ctx, fp_dbl(ctx, p1.c0), detail::fp2_norm2(ctx, p2));
    u[3] = fp_add(ctx, fp_dbl(ctx, p0.c0), detail::fp2_trace_conj_mul(ctx, p1, p2));
    u[2] = fp_add(ctx, detail::fp2_norm2(ctx, p1), detail::fp2_trace_conj_mul(ctx, p0, p2));
    u[1] = detail::fp2_trace_conj_mul(ctx, p0, p1);
    u[0] = detail::fp2_norm2(ctx, p0);

    Fp six = fp_add(ctx, four, fp_dbl(ctx, one));
    Fp sixteen = fp_dbl(ctx, fp_dbl(ctx, four));
    Fp fifteen = fp_sub(ctx, sixteen, one);
    Fp twenty = fp_add(ctx, sixteen, four);

    Fp dm[11];
    dm[0] = u[5];
    dm[1] = fp_add(ctx, u[4], six);
    dm[2] = fp_add(ctx, u[3], detail::mul5(ctx, u[5]));
    dm[3] = fp_add(ctx, u[2], fp_add(ctx, detail::mul4(ctx, u[4]), fifteen));
    dm[4] = fp_add(ctx, u[1], fp_add(ctx, detail::mul3(ctx, u[3]), detail::mul10(ctx, u[5])));
    dm[5] = fp_add(ctx, u[0], fp_add(ctx, detail::mul2(ctx, u[2]), fp_add(ctx, detail::mul6(ctx, u[4]), twenty)));
    dm[6] = dm[4];
    dm[7] = dm[3];
    dm[8] = dm[2];
    dm[9] = dm[1];
    dm[10] = dm[0];

    for (int k = 0; k < 11; ++k) out_D_tilde[k] = fp_from_mont(ctx, dm[k]);
    out_D_tilde[11] = fp_one_canon();

    Fp6 A = fp6_dbl(ctx, nu.c0);
    Fp6 B = fp6_dbl(ctx, fp6_sub(ctx, fp6_mul(ctx, nu.c0, omega.c0),
                                 fp6_mul_v(ctx, fp6_mul(ctx, nu.c1, omega.c1))));
    Fp6 c[6];
    c[5] = fp6_one(ctx);
    for (int k = 4; k >= 0; --k) {
        c[k] = fp6_mul(ctx, c[k + 1], tau);
        c[k].c0.c0 = fp_add(ctx, c[k].c0.c0, u[k + 1]);
    }
    Fp qA[6], qB[6];
    qA[5] = detail::mul6(ctx, A.c0.c0);
    qB[5] = detail::mul6(ctx, B.c0.c0);
    for (int k = 0; k < 5; ++k) {
        qA[k] = detail::mul6(ctx, detail::fp6_mul_c0_re(ctx, A, c[k]));
        qB[k] = detail::mul6(ctx, detail::fp6_mul_c0_re(ctx, B, c[k]));
    }
    Fp SA[11], SB[11];
    detail::expand_trace_u5(ctx, qA, SA);
    detail::expand_trace_u5(ctx, qB, SB);

    out_N[0] = fp_from_mont(ctx, SA[0]);
    for (int i = 1; i <= 10; ++i) out_N[i] = fp_from_mont(ctx, fp_sub(ctx, SA[i], SB[i - 1]));
    out_N[11] = fp_from_mont(ctx, fp_neg(ctx, SB[10]));
}

// -----------------------------------------------------------------------------
// Exact bn-128 parameters (verified against Python big-int arithmetic)
// -----------------------------------------------------------------------------

inline Curve128 make_bn128_params() {
    Curve128 c{};
    c.p = Mod128{
        {0x6d94fd828a58b687ULL, 0x800035859fb80c90ULL},
        0x17fcd15b5b5dd0c9ULL,
        {0x926b027d75a74979ULL, 0x7fffca7a6047f36fULL},
        {0xc9ed6646cb49e87cULL, 0x4f16bcabc9609ddeULL},
    };
    c.r = Mod128{
        {0xb88fe477193955c1ULL, 0x800035859fb80c8fULL},
        0x0463b352991c45bfULL,
        {0x47701b88e6c6aa3fULL, 0x7fffca7a6047f370ULL},
        {0x96aa973539f1ec8fULL, 0x35d3b400aca4e8b4ULL},
    };
    c.frob_p_mod_r = Fr{{0xb505190b711f60c6ULL, 0x0000000000000000ULL}};
    const Fp2 g1_canon[5] = {
        {{{0x26f639ad5595d92cULL, 0x21778e1f4251b93cULL}}, {{0x8017b20c01befb8fULL, 0x602af031a5435be4ULL}}},
        {{{0x129e4258cc4a0e7dULL, 0x54b767a7291cb001ULL}}, {{0x41b68f3c79c1191aULL, 0x19e963dcc9c6a99aULL}}},
        {{{0xc82b5689e56cd878ULL, 0x0c478798a46acbe1ULL}}, {{0xe8d8b0b17b203a58ULL, 0x3d65a5fb3615fb68ULL}}},
        {{{0x4e4dcf49d2dc5199ULL, 0x7178bb6f90162b9fULL}}, {{0xed60d9c9c209fde2ULL, 0x77383ef464cb4c19ULL}}},
        {{{0xd6befa2799f6fc87ULL, 0x75091c3b2ace7963ULL}}, {{0xca30eef71508d0feULL, 0x711caced9afc7ff5ULL}}},
    };
    for (int k = 0; k < 5; ++k) c.frob_g1[k] = fp2_to_mont(c, g1_canon[k]);
    return c;
}

// Canonical order-r subgroup generators omega_H (primitive d-th root mod r, 12 | d | r-1).
inline Fr bn128_omega_for_d(const Curve128& c, uint64_t d) {
    // Primitive root mod r is g_r = 14 (verified against complete factorization of r - 1).
    if (d < 12ULL || (d % 12ULL) != 0ULL) throw std::invalid_argument("bn128_omega_for_d: 12 | d required");
    // Compute (r - 1) / d via __uint128_t
    unsigned __int128 rm1 = (static_cast<unsigned __int128>(c.r.m[1]) << 64) | c.r.m[0];
    rm1 -= 1;
    if (rm1 % d != 0) throw std::invalid_argument("bn128_omega_for_d: d does not divide r - 1");
    unsigned __int128 e = rm1 / d;
    uint64_t ev[2] = {static_cast<uint64_t>(e), static_cast<uint64_t>(e >> 64)};
    Fr g_mont = fr_to_mont(c, Fr{{14ULL, 0ULL}});
    Fr om;
    detail::mod_mont_pow(c.r, g_mont.v, ev, om.v);
    return fr_from_mont(c, om);
}

// Derive a deterministic order-r generator g in G_T subset T_12(Fp) from F_{p^12} seed.
inline Fp12 bn128_gt_generator(const Curve128& c, uint64_t seed_c1 = 1ULL) {
    // Exact base-p decomposition of (p^4 - p^2 + 1) / r (verified against Python big ints):
    static constexpr uint64_t HARD_C[4][2] = {
        {0x1a4c9b3bd0cf7d91ULL, 0x800035842adc06acULL},
        {0x8456cd54c25b5c85ULL, 0x800035842adc06adULL},
        {0xb505190b711f60c6ULL, 0x0000000000000000ULL},
        {0x0000000000000001ULL, 0x0000000000000000ULL},
    };
    for (uint64_t s = seed_c1; s < seed_c1 + 64ULL; ++s) {
        Fp12 cand = fp12_zero();
        cand.c0.c0.c0 = fp_one_mont(c);
        cand.c1.c0.c0 = fp_to_mont(c, Fp{{s, 0ULL}});
        // Easy part: f1 = cand^{p^6 - 1}, f2 = f1^{p^2 + 1}
        Fp12 f1 = fp12_mul(c, fp12_conj(c, cand), fp12_inv(c, cand));
        Fp12 f2 = fp12_mul(c, fp12_frobenius_1(c, fp12_frobenius_1(c, f1)), f1);
        if (fp12_is_one(c, f2)) continue;
        // Hard part: f2^{(p^4 - p^2 + 1)/r} = prod_{k=0..3} (f2^{p^k})^{HARD_C[k]}
        Fp12 fp_cur = f2;
        Fp12 g = fp12_one(c);
        for (int k = 0; k < 4; ++k) {
            g = fp12_mul(c, g, fp12_pow_u128(c, fp_cur, HARD_C[k]));
            if (k < 3) fp_cur = fp12_frobenius_1(c, fp_cur);
        }
        if (!fp12_is_one(c, g)) return g;
    }
    throw std::runtime_error("bn128_gt_generator: failed to find generator");
}

} // namespace bn128
