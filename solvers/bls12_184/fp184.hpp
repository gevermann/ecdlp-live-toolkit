#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace bls12_184 {

// -----------------------------------------------------------------------------
// Core Fixed-Width Limb Types (little-endian)
// -----------------------------------------------------------------------------

struct Fp {
    uint64_t v[3];
};

struct Fr {
    uint64_t v[2];
};

struct Fp2 {
    Fp c0;
    Fp c1;
};

struct G1Point {
    Fp x;
    Fp y;
    bool inf;
};

struct G2Point {
    Fp2 x;
    Fp2 y;
    bool inf;
};

// -----------------------------------------------------------------------------
// Fp Predicates & Comparisons
// -----------------------------------------------------------------------------

inline constexpr Fp fp_zero() { return Fp{{0ULL, 0ULL, 0ULL}}; }
inline constexpr Fp fp_one_canon() { return Fp{{1ULL, 0ULL, 0ULL}}; }

inline bool fp_is_zero(const Fp& a) {
    return (a.v[0] | a.v[1] | a.v[2]) == 0ULL;
}

inline bool fp_eq(const Fp& a, const Fp& b) {
    return a.v[0] == b.v[0] && a.v[1] == b.v[1] && a.v[2] == b.v[2];
}

inline int fp_cmp(const Fp& a, const Fp& b) {
    for (int i = 2; i >= 0; --i) {
        if (a.v[i] < b.v[i]) return -1;
        if (a.v[i] > b.v[i]) return 1;
    }
    return 0;
}

inline bool fp_lt(const Fp& a, const Fp& b) {
    return fp_cmp(a, b) < 0;
}

// -----------------------------------------------------------------------------
// Fr Predicates & Comparisons
// -----------------------------------------------------------------------------

inline constexpr Fr fr_zero() { return Fr{{0ULL, 0ULL}}; }
inline constexpr Fr fr_one_canon() { return Fr{{1ULL, 0ULL}}; }

inline bool fr_is_zero(const Fr& a) {
    return (a.v[0] | a.v[1]) == 0ULL;
}

inline bool fr_eq(const Fr& a, const Fr& b) {
    return a.v[0] == b.v[0] && a.v[1] == b.v[1];
}

inline int fr_cmp(const Fr& a, const Fr& b) {
    for (int i = 1; i >= 0; --i) {
        if (a.v[i] < b.v[i]) return -1;
        if (a.v[i] > b.v[i]) return 1;
    }
    return 0;
}

inline bool fr_lt(const Fr& a, const Fr& b) {
    return fr_cmp(a, b) < 0;
}

// -----------------------------------------------------------------------------
// Low-level Multi-Precision Helpers
// -----------------------------------------------------------------------------

namespace detail {

inline uint64_t add3(const Fp& a, const Fp& b, Fp& out) {
    __uint128_t s = static_cast<__uint128_t>(a.v[0]) + b.v[0];
    out.v[0] = static_cast<uint64_t>(s);
    s = static_cast<__uint128_t>(a.v[1]) + b.v[1] + static_cast<uint64_t>(s >> 64);
    out.v[1] = static_cast<uint64_t>(s);
    s = static_cast<__uint128_t>(a.v[2]) + b.v[2] + static_cast<uint64_t>(s >> 64);
    out.v[2] = static_cast<uint64_t>(s);
    return static_cast<uint64_t>(s >> 64);
}

inline uint64_t sub3(const Fp& a, const Fp& b, Fp& out) {
    uint64_t borrow = 0;
    for (int i = 0; i < 3; ++i) {
        uint64_t bi = b.v[i] + borrow;
        uint64_t c1 = (bi < borrow) ? 1ULL : 0ULL;
        uint64_t c2 = (a.v[i] < bi) ? 1ULL : 0ULL;
        out.v[i] = a.v[i] - bi;
        borrow = c1 | c2;
    }
    return borrow;
}

inline uint64_t add2(const Fr& a, const Fr& b, Fr& out) {
    __uint128_t s = static_cast<__uint128_t>(a.v[0]) + b.v[0];
    out.v[0] = static_cast<uint64_t>(s);
    s = static_cast<__uint128_t>(a.v[1]) + b.v[1] + static_cast<uint64_t>(s >> 64);
    out.v[1] = static_cast<uint64_t>(s);
    return static_cast<uint64_t>(s >> 64);
}

inline uint64_t sub2(const Fr& a, const Fr& b, Fr& out) {
    uint64_t borrow = 0;
    for (int i = 0; i < 2; ++i) {
        uint64_t bi = b.v[i] + borrow;
        uint64_t c1 = (bi < borrow) ? 1ULL : 0ULL;
        uint64_t c2 = (a.v[i] < bi) ? 1ULL : 0ULL;
        out.v[i] = a.v[i] - bi;
        borrow = c1 | c2;
    }
    return borrow;
}

// Compute -m^{-1} mod 2^64 for odd m
inline uint64_t mont_inv64(uint64_t m0) {
    uint64_t inv = 1ULL;
    for (int i = 0; i < 6; ++i) {
        inv = inv * (2ULL - m0 * inv);
    }
    return 0ULL - inv;
}

inline uint64_t shl1_3(Fp& a) {
    uint64_t c0 = a.v[0] >> 63;
    uint64_t c1 = a.v[1] >> 63;
    uint64_t c2 = a.v[2] >> 63;
    a.v[2] = (a.v[2] << 1) | c1;
    a.v[1] = (a.v[1] << 1) | c0;
    a.v[0] = (a.v[0] << 1);
    return c2;
}

inline uint64_t shl1_2(Fr& a) {
    uint64_t c0 = a.v[0] >> 63;
    uint64_t c1 = a.v[1] >> 63;
    a.v[1] = (a.v[1] << 1) | c0;
    a.v[0] = (a.v[0] << 1);
    return c1;
}

}  // namespace detail

// -----------------------------------------------------------------------------
// Curve-Parameterized Raw Fp Arithmetic (Canonical [0, p) & Montgomery)
// -----------------------------------------------------------------------------

inline Fp fp_add_mod(const Fp& p, const Fp& a, const Fp& b) {
    Fp r;
    uint64_t carry = detail::add3(a, b, r);
    if (carry != 0 || !fp_lt(r, p)) {
        detail::sub3(r, p, r);
    }
    return r;
}

inline Fp fp_sub_mod(const Fp& p, const Fp& a, const Fp& b) {
    Fp r;
    if (detail::sub3(a, b, r) != 0) {
        detail::add3(r, p, r);
    }
    return r;
}

inline Fp fp_neg_mod(const Fp& p, const Fp& a) {
    if (fp_is_zero(a)) return fp_zero();
    Fp r;
    detail::sub3(p, a, r);
    return r;
}

inline Fp fp_dbl_mod(const Fp& p, const Fp& a) {
    Fp r = a;
    uint64_t carry = detail::shl1_3(r);
    if (carry != 0 || !fp_lt(r, p)) {
        detail::sub3(r, p, r);
    }
    return r;
}

// Reduce an arbitrary 192-bit integer a modulo p into [0, p).
inline Fp fp_mod_p(const Fp& p, const Fp& a) {
    if (fp_lt(a, p)) return a;
    Fp rem = fp_zero();
    for (int i = 191; i >= 0; --i) {
        uint64_t carry = detail::shl1_3(rem);
        uint64_t bit = (a.v[i >> 6] >> (i & 63)) & 1ULL;
        rem.v[0] |= bit;
        if (carry != 0 || !fp_lt(rem, p)) {
            detail::sub3(rem, p, rem);
        }
    }
    return rem;
}

// 3-limb CIOS Montgomery multiplication: returns a * b * 2^{-192} mod p in [0, p).
// Precondition: a, b < p and 2*p < 2^{192} (holds for all p < 2^{191}).
inline Fp fp_mont_mul_raw(const Fp& p, uint64_t p_inv64, const Fp& a, const Fp& b) {
    uint64_t t[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    for (int i = 0; i < 3; ++i) {
        __uint128_t carry = 0;
        for (int j = 0; j < 3; ++j) {
            __uint128_t prod = static_cast<__uint128_t>(a.v[i]) * b.v[j] + t[j] + carry;
            t[j] = static_cast<uint64_t>(prod);
            carry = prod >> 64;
        }
        __uint128_t top = static_cast<__uint128_t>(t[3]) + carry;
        t[3] = static_cast<uint64_t>(top);

        uint64_t m = t[0] * p_inv64;
        __uint128_t prod0 = static_cast<__uint128_t>(m) * p.v[0] + t[0];
        carry = prod0 >> 64;
        for (int j = 1; j < 3; ++j) {
            __uint128_t prod = static_cast<__uint128_t>(m) * p.v[j] + t[j] + carry;
            t[j - 1] = static_cast<uint64_t>(prod);
            carry = prod >> 64;
        }
        __uint128_t end = static_cast<__uint128_t>(t[3]) + carry;
        t[2] = static_cast<uint64_t>(end);
        t[3] = static_cast<uint64_t>(end >> 64);
    }
    Fp res{{t[0], t[1], t[2]}};
    if (t[3] != 0 || !fp_lt(res, p)) {
        detail::sub3(res, p, res);
    }
    return res;
}

inline Fp fp_mont_sqr_raw(const Fp& p, uint64_t p_inv64, const Fp& a) {
    return fp_mont_mul_raw(p, p_inv64, a, a);
}

inline Fp fp_from_mont_raw(const Fp& p, uint64_t p_inv64, const Fp& a) {
    return fp_mont_mul_raw(p, p_inv64, a, fp_one_canon());
}

inline Fp fp_to_mont_raw(const Fp& p, uint64_t p_inv64, const Fp& r2_mod_p, const Fp& a) {
    Fp red = fp_lt(a, p) ? a : fp_mod_p(p, a);
    return fp_mont_mul_raw(p, p_inv64, red, r2_mod_p);
}

// -----------------------------------------------------------------------------
// Curve-Parameterized Raw Fr Arithmetic (Canonical [0, r) & Montgomery)
// -----------------------------------------------------------------------------

inline Fr fr_add_mod(const Fr& r, const Fr& a, const Fr& b) {
    Fr out;
    uint64_t carry = detail::add2(a, b, out);
    if (carry != 0 || !fr_lt(out, r)) {
        detail::sub2(out, r, out);
    }
    return out;
}

inline Fr fr_sub_mod(const Fr& r, const Fr& a, const Fr& b) {
    Fr out;
    if (detail::sub2(a, b, out) != 0) {
        detail::add2(out, r, out);
    }
    return out;
}

inline Fr fr_neg_mod(const Fr& r, const Fr& a) {
    if (fr_is_zero(a)) return fr_zero();
    Fr out;
    detail::sub2(r, a, out);
    return out;
}

inline Fr fr_dbl_mod(const Fr& r, const Fr& a) {
    Fr out = a;
    uint64_t carry = detail::shl1_2(out);
    if (carry != 0 || !fr_lt(out, r)) {
        detail::sub2(out, r, out);
    }
    return out;
}

inline Fr fr_mod_r(const Fr& r, const Fr& a) {
    if (fr_lt(a, r)) return a;
    Fr rem = fr_zero();
    for (int i = 127; i >= 0; --i) {
        uint64_t carry = detail::shl1_2(rem);
        uint64_t bit = (a.v[i >> 6] >> (i & 63)) & 1ULL;
        rem.v[0] |= bit;
        if (carry != 0 || !fr_lt(rem, r)) {
            detail::sub2(rem, r, rem);
        }
    }
    return rem;
}

// 2-limb CIOS Montgomery multiplication: returns a * b * 2^{-128} mod r in [0, r).
inline Fr fr_mont_mul_raw(const Fr& r, uint64_t r_inv64, const Fr& a, const Fr& b) {
    uint64_t t[3] = {0ULL, 0ULL, 0ULL};
    for (int i = 0; i < 2; ++i) {
        __uint128_t carry = 0;
        for (int j = 0; j < 2; ++j) {
            __uint128_t prod = static_cast<__uint128_t>(a.v[i]) * b.v[j] + t[j] + carry;
            t[j] = static_cast<uint64_t>(prod);
            carry = prod >> 64;
        }
        __uint128_t top = static_cast<__uint128_t>(t[2]) + carry;
        t[2] = static_cast<uint64_t>(top);

        uint64_t m = t[0] * r_inv64;
        __uint128_t prod0 = static_cast<__uint128_t>(m) * r.v[0] + t[0];
        carry = prod0 >> 64;
        __uint128_t prod1 = static_cast<__uint128_t>(m) * r.v[1] + t[1] + carry;
        t[0] = static_cast<uint64_t>(prod1);
        carry = prod1 >> 64;
        __uint128_t end = static_cast<__uint128_t>(t[2]) + carry;
        t[1] = static_cast<uint64_t>(end);
        t[2] = static_cast<uint64_t>(end >> 64);
    }
    Fr res{{t[0], t[1]}};
    if (t[2] != 0 || !fr_lt(res, r)) {
        detail::sub2(res, r, res);
    }
    return res;
}

// -----------------------------------------------------------------------------
// Runtime CurveParams Struct
// -----------------------------------------------------------------------------

struct CurveParams {
    const char* name;
    Fp p;
    Fr r;
    uint64_t u_seed;
    uint64_t h;

    // Fp Montgomery constants (R = 2^{192})
    uint64_t p_inv64;
    Fp one_mont;
    Fp r2_mod_p;

    // Fr Montgomery constants (R_r = 2^{128})
    uint64_t r_inv64;
    Fr one_mont_r;
    Fr rr2_mod_r;

    // Curve & twist parameters (Montgomery domain)
    Fp b_curve;
    Fp2 xi;
    bool xi_is_2_plus_i;
    Fp2 b_twist;
    Fp2 xi_p1_6[5];  // xi^{j*(p-1)/6} for j = 1..5 in Montgomery Fp2

    // Frobenius action on subgroup order r: p mod r (canonical Fr)
    Fr frob_p_mod_r;

    // Subgroup generators (Montgomery domain)
    G1Point G;
    G2Point Q;
};

// -----------------------------------------------------------------------------
// Context-Based Fp Operations (Montgomery Domain)
// -----------------------------------------------------------------------------

inline Fp fp_add(const CurveParams& ctx, const Fp& a, const Fp& b) {
    return fp_add_mod(ctx.p, a, b);
}

inline Fp fp_sub(const CurveParams& ctx, const Fp& a, const Fp& b) {
    return fp_sub_mod(ctx.p, a, b);
}

inline Fp fp_neg(const CurveParams& ctx, const Fp& a) {
    return fp_neg_mod(ctx.p, a);
}

inline Fp fp_dbl(const CurveParams& ctx, const Fp& a) {
    return fp_dbl_mod(ctx.p, a);
}

inline Fp fp_mul(const CurveParams& ctx, const Fp& a, const Fp& b) {
    return fp_mont_mul_raw(ctx.p, ctx.p_inv64, a, b);
}

inline Fp fp_sqr(const CurveParams& ctx, const Fp& a) {
    return fp_mont_mul_raw(ctx.p, ctx.p_inv64, a, a);
}

inline Fp fp_to_mont(const CurveParams& ctx, const Fp& a) {
    return fp_to_mont_raw(ctx.p, ctx.p_inv64, ctx.r2_mod_p, a);
}

inline Fp fp_from_mont(const CurveParams& ctx, const Fp& a) {
    return fp_from_mont_raw(ctx.p, ctx.p_inv64, a);
}

inline Fp fp_to_canon(const CurveParams& ctx, const Fp& a) {
    return fp_from_mont_raw(ctx.p, ctx.p_inv64, a);
}

inline Fp fp_from_u64(const CurveParams& ctx, uint64_t x) {
    return fp_to_mont(ctx, Fp{{x, 0ULL, 0ULL}});
}

// Canonical-to-canonical multiplication mod p: (a * b) mod p in [0, p).
inline Fp fp_mul_canon(const CurveParams& ctx, const Fp& a, const Fp& b) {
    Fp a_red = fp_lt(a, ctx.p) ? a : fp_mod_p(ctx.p, a);
    Fp b_red = fp_lt(b, ctx.p) ? b : fp_mod_p(ctx.p, b);
    Fp ab_rinv = fp_mont_mul_raw(ctx.p, ctx.p_inv64, a_red, b_red);
    return fp_mont_mul_raw(ctx.p, ctx.p_inv64, ab_rinv, ctx.r2_mod_p);
}

inline Fp fp_pow(const CurveParams& ctx, const Fp& a, const uint64_t* exp, size_t nlimbs) {
    Fp res = ctx.one_mont;
    Fp base = a;
    for (size_t l = 0; l < nlimbs; ++l) {
        uint64_t w = exp[l];
        if (l + 1 < nlimbs) {
            for (int bit = 0; bit < 64; ++bit) {
                if (w & 1ULL) res = fp_mul(ctx, res, base);
                base = fp_sqr(ctx, base);
                w >>= 1;
            }
        } else {
            while (w != 0ULL) {
                if (w & 1ULL) res = fp_mul(ctx, res, base);
                w >>= 1;
                if (w != 0ULL || l + 1 < nlimbs) {
                    base = fp_sqr(ctx, base);
                }
            }
        }
    }
    return res;
}

inline Fp fp_pow_u64(const CurveParams& ctx, const Fp& a, uint64_t e) {
    return fp_pow(ctx, a, &e, 1);
}

inline Fp fp_inv(const CurveParams& ctx, const Fp& a) {
    if (fp_is_zero(a)) return fp_zero();
    Fp p_minus_2;
    detail::sub3(ctx.p, Fp{{2ULL, 0ULL, 0ULL}}, p_minus_2);
    return fp_pow(ctx, a, p_minus_2.v, 3);
}

// -----------------------------------------------------------------------------
// Context-Based Fr Operations (Canonical [0, r) & Montgomery Helpers)
// -----------------------------------------------------------------------------

inline Fr fr_add(const CurveParams& ctx, const Fr& a, const Fr& b) {
    return fr_add_mod(ctx.r, a, b);
}

inline Fr fr_sub(const CurveParams& ctx, const Fr& a, const Fr& b) {
    return fr_sub_mod(ctx.r, a, b);
}

inline Fr fr_neg(const CurveParams& ctx, const Fr& a) {
    return fr_neg_mod(ctx.r, a);
}

inline Fr fr_dbl(const CurveParams& ctx, const Fr& a) {
    return fr_dbl_mod(ctx.r, a);
}

inline Fr fr_mont_mul(const CurveParams& ctx, const Fr& a, const Fr& b) {
    return fr_mont_mul_raw(ctx.r, ctx.r_inv64, a, b);
}

inline Fr fr_to_mont(const CurveParams& ctx, const Fr& a) {
    Fr red = fr_lt(a, ctx.r) ? a : fr_mod_r(ctx.r, a);
    return fr_mont_mul_raw(ctx.r, ctx.r_inv64, red, ctx.rr2_mod_r);
}

inline Fr fr_from_mont(const CurveParams& ctx, const Fr& a) {
    return fr_mont_mul_raw(ctx.r, ctx.r_inv64, a, fr_one_canon());
}

inline Fr fr_from_u64(const CurveParams& ctx, uint64_t x) {
    return fr_mod_r(ctx.r, Fr{{x, 0ULL}});
}

// Canonical-to-canonical multiplication mod r: (a * b) mod r in [0, r).
inline Fr fr_mul_canon(const CurveParams& ctx, const Fr& a, const Fr& b) {
    Fr a_red = fr_lt(a, ctx.r) ? a : fr_mod_r(ctx.r, a);
    Fr b_red = fr_lt(b, ctx.r) ? b : fr_mod_r(ctx.r, b);
    Fr ab_rinv = fr_mont_mul_raw(ctx.r, ctx.r_inv64, a_red, b_red);
    return fr_mont_mul_raw(ctx.r, ctx.r_inv64, ab_rinv, ctx.rr2_mod_r);
}

inline Fr fr_sqr_canon(const CurveParams& ctx, const Fr& a) {
    return fr_mul_canon(ctx, a, a);
}

inline Fr fr_pow_canon(const CurveParams& ctx, const Fr& a, const uint64_t* exp, size_t nlimbs) {
    Fr res = fr_one_canon();
    Fr base = fr_lt(a, ctx.r) ? a : fr_mod_r(ctx.r, a);
    for (size_t l = 0; l < nlimbs; ++l) {
        uint64_t w = exp[l];
        if (l + 1 < nlimbs) {
            for (int bit = 0; bit < 64; ++bit) {
                if (w & 1ULL) res = fr_mul_canon(ctx, res, base);
                base = fr_sqr_canon(ctx, base);
                w >>= 1;
            }
        } else {
            while (w != 0ULL) {
                if (w & 1ULL) res = fr_mul_canon(ctx, res, base);
                w >>= 1;
                if (w != 0ULL) {
                    base = fr_sqr_canon(ctx, base);
                }
            }
        }
    }
    return res;
}

inline Fr fr_pow_u64_canon(const CurveParams& ctx, const Fr& a, uint64_t e) {
    return fr_pow_canon(ctx, a, &e, 1);
}

inline Fr fr_inv_canon(const CurveParams& ctx, const Fr& a) {
    if (fr_is_zero(a)) return fr_zero();
    Fr r_minus_2;
    detail::sub2(ctx.r, Fr{{2ULL, 0ULL}}, r_minus_2);
    return fr_pow_canon(ctx, a, r_minus_2.v, 2);
}

// -----------------------------------------------------------------------------
// Hex Parsing & Formatting Helpers
// -----------------------------------------------------------------------------

namespace detail {

inline uint8_t hex_nibble(char c) {
    if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(c - 'A' + 10);
    throw std::invalid_argument("invalid hex character");
}

template <size_t N>
inline void parse_hex_limbs(const std::string& s, uint64_t (&limbs)[N]) {
    std::fill(limbs, limbs + N, 0ULL);
    size_t pos = 0;
    if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        pos = 2;
    }
    while (pos < s.size() && s[pos] == '0') ++pos;
    size_t len = s.size() - pos;
    if (len > N * 16) {
        throw std::invalid_argument("hex integer exceeds limb capacity");
    }
    size_t bit_pos = 0;
    for (size_t i = s.size(); i > pos; --i) {
        uint64_t nib = hex_nibble(s[i - 1]);
        size_t limb_idx = bit_pos >> 6;
        size_t shift = bit_pos & 63;
        limbs[limb_idx] |= (nib << shift);
        bit_pos += 4;
    }
}

template <size_t N>
inline std::string limbs_to_hex(const uint64_t (&limbs)[N], bool prefix = true) {
    static constexpr char kHex[] = "0123456789abcdef";
    int top = static_cast<int>(N) - 1;
    while (top > 0 && limbs[top] == 0ULL) --top;
    std::string out;
    if (prefix) out += "0x";
    uint64_t w = limbs[top];
    if (w == 0ULL) {
        out.push_back('0');
        return out;
    }
    int started = 0;
    for (int nib = 15; nib >= 0; --nib) {
        uint8_t d = static_cast<uint8_t>((w >> (nib * 4)) & 0xFULL);
        if (d != 0 || started) {
            out.push_back(kHex[d]);
            started = 1;
        }
    }
    for (int l = top - 1; l >= 0; --l) {
        for (int nib = 15; nib >= 0; --nib) {
            uint8_t d = static_cast<uint8_t>((limbs[l] >> (nib * 4)) & 0xFULL);
            out.push_back(kHex[d]);
        }
    }
    return out;
}

// Minimal Fp2 helpers for CurveParams initialization (reused by pairing184.hpp)
inline Fp2 fp2_mul_init(const CurveParams& ctx, const Fp2& a, const Fp2& b) {
    Fp aa = fp_mul(ctx, a.c0, b.c0);
    Fp bb = fp_mul(ctx, a.c1, b.c1);
    Fp a01 = fp_add(ctx, a.c0, a.c1);
    Fp b01 = fp_add(ctx, b.c0, b.c1);
    Fp c0 = fp_sub(ctx, aa, bb);
    Fp c1 = fp_sub(ctx, fp_mul(ctx, a01, b01), fp_add(ctx, aa, bb));
    return Fp2{c0, c1};
}

inline Fp2 fp2_sqr_init(const CurveParams& ctx, const Fp2& a) {
    Fp t0 = fp_sub(ctx, a.c0, a.c1);
    Fp t1 = fp_add(ctx, a.c0, a.c1);
    Fp c0 = fp_mul(ctx, t0, t1);
    Fp c1 = fp_dbl(ctx, fp_mul(ctx, a.c0, a.c1));
    return Fp2{c0, c1};
}

inline Fp2 fp2_inv_init(const CurveParams& ctx, const Fp2& a) {
    Fp norm = fp_add(ctx, fp_sqr(ctx, a.c0), fp_sqr(ctx, a.c1));
    Fp ninv = fp_inv(ctx, norm);
    return Fp2{fp_mul(ctx, a.c0, ninv), fp_neg(ctx, fp_mul(ctx, a.c1, ninv))};
}

inline Fp2 fp2_pow_init(const CurveParams& ctx, const Fp2& a, const uint64_t* exp, size_t nlimbs) {
    Fp2 res{ctx.one_mont, fp_zero()};
    Fp2 base = a;
    for (size_t l = 0; l < nlimbs; ++l) {
        uint64_t w = exp[l];
        if (l + 1 < nlimbs) {
            for (int bit = 0; bit < 64; ++bit) {
                if (w & 1ULL) res = fp2_mul_init(ctx, res, base);
                base = fp2_sqr_init(ctx, base);
                w >>= 1;
            }
        } else {
            while (w != 0ULL) {
                if (w & 1ULL) res = fp2_mul_init(ctx, res, base);
                w >>= 1;
                if (w != 0ULL) base = fp2_sqr_init(ctx, base);
            }
        }
    }
    return res;
}

// Divide 3-limb integer x by small divisor d (e.g. 6) -> quotient q
inline Fp fp_div_u64(const Fp& x, uint64_t d) {
    Fp q = fp_zero();
    __uint128_t rem = 0;
    for (int i = 2; i >= 0; --i) {
        __uint128_t cur = (rem << 64) | x.v[i];
        q.v[i] = static_cast<uint64_t>(cur / d);
        rem = cur % d;
    }
    return q;
}

}  // namespace detail

inline Fp fp_from_hex(const std::string& hex) {
    Fp a;
    detail::parse_hex_limbs(hex, a.v);
    return a;
}

inline std::string fp_to_hex(const Fp& a, bool prefix = true) {
    return detail::limbs_to_hex(a.v, prefix);
}

inline Fr fr_from_hex(const std::string& hex) {
    Fr a;
    detail::parse_hex_limbs(hex, a.v);
    return a;
}

inline std::string fr_to_hex(const Fr& a, bool prefix = true) {
    return detail::limbs_to_hex(a.v, prefix);
}

// -----------------------------------------------------------------------------
// Runtime CurveParams Initialization & Presets
// -----------------------------------------------------------------------------

inline CurveParams make_bls12_params(
    const char* name,
    const Fp& p,
    const Fr& r,
    uint64_t u_seed,
    uint64_t h,
    uint64_t b_curve_u64,
    const Fp2& xi_canon,
    const Fp& gx_canon,
    const Fp& gy_canon,
    const Fp2& qx_canon,
    const Fp2& qy_canon) {
    CurveParams ctx{};
    ctx.name = name;
    ctx.p = p;
    ctx.r = r;
    ctx.u_seed = u_seed;
    ctx.h = h;

    ctx.p_inv64 = detail::mont_inv64(p.v[0]);
    Fp pow2 = fp_one_canon();
    for (int i = 0; i < 192; ++i) {
        pow2 = fp_dbl_mod(p, pow2);
    }
    ctx.one_mont = pow2;
    for (int i = 0; i < 192; ++i) {
        pow2 = fp_dbl_mod(p, pow2);
    }
    ctx.r2_mod_p = pow2;

    ctx.r_inv64 = detail::mont_inv64(r.v[0]);
    Fr rpow2 = fr_one_canon();
    for (int i = 0; i < 128; ++i) {
        rpow2 = fr_dbl_mod(r, rpow2);
    }
    ctx.one_mont_r = rpow2;
    for (int i = 0; i < 128; ++i) {
        rpow2 = fr_dbl_mod(r, rpow2);
    }
    ctx.rr2_mod_r = rpow2;

    ctx.b_curve = fp_from_u64(ctx, b_curve_u64);
    ctx.xi = Fp2{fp_to_mont(ctx, xi_canon.c0), fp_to_mont(ctx, xi_canon.c1)};
    ctx.xi_is_2_plus_i = fp_eq(xi_canon.c0, Fp{{2ULL, 0ULL, 0ULL}}) &&
                         fp_eq(xi_canon.c1, Fp{{1ULL, 0ULL, 0ULL}});

    // D-type twist: b' = b / xi
    ctx.b_twist = detail::fp2_mul_init(ctx, Fp2{ctx.b_curve, fp_zero()}, detail::fp2_inv_init(ctx, ctx.xi));

    // Precompute xi^{j*(p-1)/6} for j = 1..5 in Montgomery Fp2
    Fp p_minus_1;
    detail::sub3(p, fp_one_canon(), p_minus_1);
    Fp e1 = detail::fp_div_u64(p_minus_1, 6ULL);
    ctx.xi_p1_6[0] = detail::fp2_pow_init(ctx, ctx.xi, e1.v, 3);
    for (int j = 1; j < 5; ++j) {
        ctx.xi_p1_6[j] = detail::fp2_mul_init(ctx, ctx.xi_p1_6[j - 1], ctx.xi_p1_6[0]);
    }

    // frob_p_mod_r = p mod r (canonical Fr)
    Fr rem = fr_zero();
    for (int bit = 191; bit >= 0; --bit) {
        uint64_t carry = detail::shl1_2(rem);
        rem.v[0] |= (p.v[bit >> 6] >> (bit & 63)) & 1ULL;
        if (carry != 0 || !fr_lt(rem, r)) {
            detail::sub2(rem, r, rem);
        }
    }
    ctx.frob_p_mod_r = rem;

    ctx.G = G1Point{fp_to_mont(ctx, gx_canon), fp_to_mont(ctx, gy_canon), false};
    ctx.Q = G2Point{
        Fp2{fp_to_mont(ctx, qx_canon.c0), fp_to_mont(ctx, qx_canon.c1)},
        Fp2{fp_to_mont(ctx, qy_canon.c0), fp_to_mont(ctx, qy_canon.c1)},
        false};
    return ctx;
}

inline const CurveParams& bls12_184_params() {
    static const CurveParams params = make_bls12_params(
        "bls12-184",
        Fp{{0x923dd44d82589c4fULL, 0x5b8b8e94ab0bb5d9ULL, 0x00b551a9c27acd33ULL}},
        Fr{{0xf19cd85de7627b71ULL, 0x0a7e999cce302f6fULL}},
        0x73310b6cULL,
        0x1147088d2b281f93ULL,
        4ULL,
        Fp2{Fp{{2ULL, 0ULL, 0ULL}}, Fp{{1ULL, 0ULL, 0ULL}}},
        Fp{{0xa6492077c843f6eaULL, 0xd2f46948f928a1cfULL, 0x0094a6a017efa689ULL}},
        Fp{{0x7fcd77cc6a37c0b2ULL, 0x4a4529787e752094ULL, 0x000fe45b7f3727efULL}},
        Fp2{
            Fp{{0xba6203df41857b02ULL, 0x8fdfc97f1b7eb567ULL, 0x005202962fbf61c8ULL}},
            Fp{{0xa7297e19a8cc9ed4ULL, 0x388fe15f132dd6d0ULL, 0x0056b38be0bf9ef4ULL}}},
        Fp2{
            Fp{{0x7b006a1f2fe95419ULL, 0xeb6826f4ec9f39adULL, 0x0082ffbcaf702defULL}},
            Fp{{0x3f97f3664cd5fff4ULL, 0x7a02e7f554ce7dcaULL, 0x005e8ea8e9b942e2ULL}}});
    return params;
}

inline const CurveParams& bls12_toy_params() {
    static const CurveParams params = make_bls12_params(
        "bls12_toy",
        Fp{{0x6879486c54ef3e17ULL, 0x0000000000000004ULL, 0x0000000000000000ULL}},
        Fr{{0x00002386f21062f1ULL, 0x0000000000000000ULL}},
        2500ULL,
        0x1fc383ULL,
        4ULL,
        Fp2{Fp{{2ULL, 0ULL, 0ULL}}, Fp{{1ULL, 0ULL, 0ULL}}},
        Fp{{0xe315ab64d8ff37e7ULL, 0x0000000000000002ULL, 0x0000000000000000ULL}},
        Fp{{0x262b48b336981451ULL, 0x0000000000000001ULL, 0x0000000000000000ULL}},
        Fp2{
            Fp{{0xdba599fbdcaf5f44ULL, 0x0000000000000001ULL, 0x0000000000000000ULL}},
            Fp{{0x1372a89d6f271bc3ULL, 0x0000000000000001ULL, 0x0000000000000000ULL}}},
        Fp2{
            Fp{{0x446118a7a55c1a3aULL, 0x0000000000000000ULL, 0x0000000000000000ULL}},
            Fp{{0x6b89cae52b959882ULL, 0x0000000000000000ULL, 0x0000000000000000ULL}}});
    return params;
}

}  // namespace bls12_184
