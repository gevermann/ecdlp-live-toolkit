// Clean-room MIT unified 3x64-bit (192b) field, EC, GLV-6 canonicalization, and r-adding
// Pollard rho core for the six unbroken prime / G_1 stepping-stone curves on ecdlp.live:
//   - curve125  : Crandall 2^125 - 9         (zero-mul fold, h=4, generic)
//   - eccp-131  : CIOS Montgomery R=2^192    (131b, h=1, generic)
//   - secp144k1 : Crandall 2^144 - 1869      (a=0, b=7, 6-fold GLV)
//   - p160      : Solinas 2^160 - 2^31 - 1   (a=-3, generic, 161b order n)
//   - bn-160    : CIOS Montgomery R=2^192    (a=0, b=3, 6-fold GLV on G_1)
//   - p192      : Solinas 2^192 - 2^64 - 1   (a=-3, generic, NIST P-192)
//
// Host/CUDA dual-compatible (uses __uint128_t on host and standard 64-bit limbs).
#pragma once

#include <cstdint>
#include <cstring>

namespace prime_mid {

struct Fe192 {
    uint64_t v[3];
};

struct EcPt {
    Fe192 x, y;
    bool inf;
};

enum RedMode : int {
    RED_MONT192 = 0,
    RED_CRANDALL125 = 1,
    RED_CRANDALL144 = 2,
    RED_SOLINAS160 = 3,
    RED_SOLINAS192 = 4,
};

struct CurveSpec {
    const char* name;
    RedMode mode;
    Fe192 p, a, b;
    Fe192 n;
    uint64_t n_hi; // bit 160 for p160 (161-bit order n)
    uint64_t h;
    Fe192 gx, gy;
    bool has_glv6;
    Fe192 beta, beta2; // cube roots of 1 mod p (in canonical form)
    Fe192 lam, lam2;   // cube roots of 1 mod n
    // Montgomery R = 2^192 constants (used when mode == RED_MONT192)
    uint64_t p_inv;    // -p^{-1} mod 2^64
    Fe192 r2;          // 2^384 mod p
};

inline bool fe_is_zero(const Fe192& a) {
    return (a.v[0] | a.v[1] | a.v[2]) == 0ULL;
}

inline bool fe_eq(const Fe192& a, const Fe192& b) {
    return a.v[0] == b.v[0] && a.v[1] == b.v[1] && a.v[2] == b.v[2];
}

inline int fe_cmp(const Fe192& a, const Fe192& b) {
    for (int i = 2; i >= 0; --i) {
        if (a.v[i] < b.v[i]) return -1;
        if (a.v[i] > b.v[i]) return 1;
    }
    return 0;
}

inline Fe192 fe_zero() { return {{0ULL, 0ULL, 0ULL}}; }
inline Fe192 fe_one()  { return {{1ULL, 0ULL, 0ULL}}; }

inline uint64_t add_raw(const Fe192& a, const Fe192& b, Fe192& r) {
    unsigned __int128 c = 0;
    for (int i = 0; i < 3; ++i) {
        c = static_cast<unsigned __int128>(a.v[i]) + b.v[i] + c;
        r.v[i] = static_cast<uint64_t>(c);
        c >>= 64;
    }
    return static_cast<uint64_t>(c);
}

inline uint64_t sub_raw(const Fe192& a, const Fe192& b, Fe192& r) {
    unsigned __int128 borrow = 0;
    for (int i = 0; i < 3; ++i) {
        unsigned __int128 ai = a.v[i];
        unsigned __int128 sub = static_cast<unsigned __int128>(b.v[i]) + borrow;
        if (ai >= sub) {
            r.v[i] = static_cast<uint64_t>(ai - sub);
            borrow = 0;
        } else {
            r.v[i] = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) + ai - sub);
            borrow = 1;
        }
    }
    return static_cast<uint64_t>(borrow);
}

inline Fe192 fe_add(const Fe192& a, const Fe192& b, const Fe192& mod) {
    Fe192 r{};
    uint64_t c = add_raw(a, b, r);
    if (c || fe_cmp(r, mod) >= 0) sub_raw(r, mod, r);
    return r;
}

inline Fe192 fe_sub(const Fe192& a, const Fe192& b, const Fe192& mod) {
    Fe192 r{};
    if (sub_raw(a, b, r)) add_raw(r, mod, r);
    return r;
}

inline Fe192 fe_neg(const Fe192& a, const Fe192& mod) {
    if (fe_is_zero(a)) return a;
    Fe192 r{};
    sub_raw(mod, a, r);
    return r;
}

inline void mul3x3(const Fe192& a, const Fe192& b, uint64_t t[6]) {
    t[0] = t[1] = t[2] = t[3] = t[4] = t[5] = 0ULL;
    for (int i = 0; i < 3; ++i) {
        unsigned __int128 c = 0;
        for (int j = 0; j < 3; ++j) {
            unsigned __int128 cur = static_cast<unsigned __int128>(a.v[i]) * b.v[j] + t[i + j] + c;
            t[i + j] = static_cast<uint64_t>(cur);
            c = cur >> 64;
        }
        t[i + 3] = static_cast<uint64_t>(c);
    }
}

// Generic 384->192 reduction via shift-and-subtract (used in specialized fast paths' rare fallback
// and for exact initialization of Montgomery constants).
inline Fe192 reduce_384(const uint64_t t[6], const Fe192& mod) {
    Fe192 acc = {{t[3], t[4], t[5]}};
    while (fe_cmp(acc, mod) >= 0) sub_raw(acc, mod, acc);
    for (int i = 191; i >= 0; --i) {
        uint64_t carry = add_raw(acc, acc, acc);
        uint64_t bit = (t[i >> 6] >> (i & 63)) & 1ULL;
        if (bit) carry += add_raw(acc, fe_one(), acc);
        if (carry || fe_cmp(acc, mod) >= 0) sub_raw(acc, mod, acc);
    }
    return acc;
}

// Fast specialized reduction for curve125: p = 2^125 - 9 (2^125 == 9 mod p).
// Precondition: input t < 2^256 (t[4..5] must be 0 or folded by reduce_384).
inline Fe192 red_crandall125(const uint64_t t[6], const Fe192& p) {
    // 256-bit product fits in t[0..3]; split at bit 125.
    uint64_t lo0 = t[0];
    uint64_t lo1 = t[1] & ((1ULL << 61) - 1ULL);
    // hi = (t >> 125) fits in <= 125 bits (2 limbs + tiny top)
    uint64_t h0 = (t[1] >> 61) | (t[2] << 3);
    uint64_t h1 = (t[2] >> 61) | (t[3] << 3);
    uint64_t h2 = (t[3] >> 61) | (t[4] << 3);
    // acc = lo + 9 * hi (at most ~129 bits, fold once more)
    unsigned __int128 c = static_cast<unsigned __int128>(lo0) + static_cast<unsigned __int128>(h0) * 9u;
    uint64_t s0 = static_cast<uint64_t>(c);
    c = (c >> 64) + lo1 + static_cast<unsigned __int128>(h1) * 9u;
    uint64_t s1 = static_cast<uint64_t>(c);
    unsigned __int128 s2 = (c >> 64) + static_cast<unsigned __int128>(h2) * 9u;
    uint64_t hi2 = static_cast<uint64_t>((s1 >> 61) | (s2 << 3));
    uint64_t fl0 = s0;
    uint64_t fl1 = s1 & ((1ULL << 61) - 1ULL);
    c = static_cast<unsigned __int128>(fl0) + static_cast<unsigned __int128>(hi2) * 9u;
    Fe192 r{};
    r.v[0] = static_cast<uint64_t>(c);
    c = (c >> 64) + fl1;
    r.v[1] = static_cast<uint64_t>(c);
    r.v[2] = static_cast<uint64_t>(c >> 64);
    while (fe_cmp(r, p) >= 0) sub_raw(r, p, r);
    return r;
}

// Fast specialized reduction for secp144k1: p = 2^144 - 1869 (2^144 == 1869 mod p).
inline Fe192 red_crandall144(const uint64_t t[6], const Fe192& p) {
    static constexpr uint64_t C = 1869ULL;
    // split at bit 144 (t[0..1] + low 16b of t[2])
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
    // second fold from bit 144
    uint64_t hi2 = (s2 >> 16) | (s3 << 48);
    c = static_cast<unsigned __int128>(s0) + static_cast<unsigned __int128>(hi2) * C;
    Fe192 r{};
    r.v[0] = static_cast<uint64_t>(c);
    c = (c >> 64) + s1;
    r.v[1] = static_cast<uint64_t>(c);
    c = (c >> 64) + (s2 & 0xffffULL);
    r.v[2] = static_cast<uint64_t>(c);
    while (fe_cmp(r, p) >= 0) sub_raw(r, p, r);
    return r;
}

// Fast specialized reduction for p160 (secp160r1): p = 2^160 - 2^31 - 1 (2^160 == 2^31 + 1 mod p).
inline Fe192 red_solinas160(const uint64_t t[6], const Fe192& p) {
    static constexpr uint64_t C = (1ULL << 31) + 1ULL;
    // split at bit 160 (low 32b of t[2])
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
    // One more tiny fold if bit >= 160 set
    uint64_t hi3 = r2 >> 32;
    if (hi3) {
        c = static_cast<unsigned __int128>(r0) + static_cast<unsigned __int128>(hi3) * C;
        r0 = static_cast<uint64_t>(c);
        c = (c >> 64) + r1;
        r1 = static_cast<uint64_t>(c);
        c = (c >> 64) + (r2 & 0xffffffffULL);
        r2 = static_cast<uint64_t>(c);
    }
    Fe192 r = {{r0, r1, r2}};
    while (fe_cmp(r, p) >= 0) sub_raw(r, p, r);
    return r;
}

// Fast NIST P-192 Solinas reduction: p = 2^192 - 2^64 - 1 (pure 64-bit add, ZERO mul!).
inline Fe192 red_solinas192(const uint64_t t[6], const Fe192& p) {
    // s1 = (t2, t1, t0)
    // s2 = (0,  t3, t3)
    // s3 = (t4, t4, 0)
    // s4 = (t5, t5, t5)
    unsigned __int128 c0 = static_cast<unsigned __int128>(t[0]) + t[3] + t[5];
    uint64_t r0 = static_cast<uint64_t>(c0);
    unsigned __int128 c1 = (c0 >> 64) + t[1] + t[3] + t[4] + t[5];
    uint64_t r1 = static_cast<uint64_t>(c1);
    unsigned __int128 c2 = (c1 >> 64) + t[2] + t[4] + t[5];
    uint64_t r2 = static_cast<uint64_t>(c2);
    uint64_t ov = static_cast<uint64_t>(c2 >> 64);
    while (ov) {
        // ov * 2^192 == ov * (2^64 + 1)
        unsigned __int128 k0 = static_cast<unsigned __int128>(r0) + ov;
        r0 = static_cast<uint64_t>(k0);
        unsigned __int128 k1 = (k0 >> 64) + r1 + ov;
        r1 = static_cast<uint64_t>(k1);
        unsigned __int128 k2 = (k1 >> 64) + r2;
        r2 = static_cast<uint64_t>(k2);
        ov = static_cast<uint64_t>(k2 >> 64);
    }
    Fe192 r = {{r0, r1, r2}};
    while (fe_cmp(r, p) >= 0) sub_raw(r, p, r);
    return r;
}

inline uint64_t inv64_mod_2_64(uint64_t a) {
    uint64_t x = a;
    for (int i = 0; i < 6; ++i) x *= (2ULL - a * x);
    return x;
}

inline Fe192 mont_mul192(const Fe192& a, const Fe192& b, const Fe192& p, uint64_t p_inv) {
    uint64_t t[4] = {0ULL, 0ULL, 0ULL, 0ULL};
    uint64_t t4 = 0ULL;
    for (int i = 0; i < 3; ++i) {
        unsigned __int128 c = 0;
        for (int j = 0; j < 3; ++j) {
            unsigned __int128 cur = static_cast<unsigned __int128>(a.v[i]) * b.v[j] + t[j] + c;
            t[j] = static_cast<uint64_t>(cur);
            c = cur >> 64;
        }
        unsigned __int128 top = static_cast<unsigned __int128>(t[3]) + c;
        t[3] = static_cast<uint64_t>(top);
        t4 = static_cast<uint64_t>(top >> 64);

        uint64_t m = t[0] * p_inv;
        unsigned __int128 d = static_cast<unsigned __int128>(m) * p.v[0] + t[0];
        d >>= 64;
        for (int j = 1; j < 3; ++j) {
            d += static_cast<unsigned __int128>(m) * p.v[j] + t[j];
            t[j - 1] = static_cast<uint64_t>(d);
            d >>= 64;
        }
        d += t[3];
        t[2] = static_cast<uint64_t>(d);
        d >>= 64;
        t[3] = t4 + static_cast<uint64_t>(d);
    }
    Fe192 r = {{t[0], t[1], t[2]}};
    if (t[3] || fe_cmp(r, p) >= 0) sub_raw(r, p, r);
    return r;
}

// Unified field multiply (canonical form for all modes except RED_MONT192, which uses mont_mul192).
inline Fe192 fe_mul(const Fe192& a, const Fe192& b, const CurveSpec& c) {
    if (c.mode == RED_MONT192) {
        Fe192 am = mont_mul192(a, c.r2, c.p, c.p_inv);
        Fe192 bm = mont_mul192(b, c.r2, c.p, c.p_inv);
        Fe192 pm = mont_mul192(am, bm, c.p, c.p_inv);
        return mont_mul192(pm, fe_one(), c.p, c.p_inv);
    }
    uint64_t t[6];
    mul3x3(a, b, t);
    switch (c.mode) {
        case RED_CRANDALL125: return red_crandall125(t, c.p);
        case RED_CRANDALL144: return red_crandall144(t, c.p);
        case RED_SOLINAS160:  return red_solinas160(t, c.p);
        case RED_SOLINAS192:  return red_solinas192(t, c.p);
        default:              return reduce_384(t, c.p);
    }
}

// Fast Montgomery-domain mul (callers using internal Mont representation call this directly).
inline Fe192 fe_mul_fast(const Fe192& a, const Fe192& b, const CurveSpec& c) {
    if (c.mode == RED_MONT192) return mont_mul192(a, b, c.p, c.p_inv);
    return fe_mul(a, b, c);
}

inline Fe192 fe_pow(const Fe192& base, const Fe192& exp, const CurveSpec& c) {
    Fe192 res = fe_one();
    Fe192 b = base;
    for (int i = 0; i < 192; ++i) {
        if ((exp.v[i >> 6] >> (i & 63)) & 1ULL) res = fe_mul(res, b, c);
        if (i + 1 < 192) b = fe_mul(b, b, c);
    }
    return res;
}

inline Fe192 fe_inv(const Fe192& a, const CurveSpec& c) {
    Fe192 exp = c.p;
    sub_raw(exp, {{2ULL, 0ULL, 0ULL}}, exp);
    return fe_pow(a, exp, c);
}

inline void fe_batch_inv(const Fe192* in, Fe192* out, int count, const CurveSpec& c) {
    if (count <= 0) return;
    Fe192 acc = fe_one();
    for (int i = 0; i < count; ++i) {
        out[i] = acc;
        acc = fe_mul(acc, in[i], c);
    }
    // Precondition: all inputs non-zero (otherwise acc==0 and fe_inv returns 0).
    Fe192 inv_all = fe_inv(acc, c);
    for (int i = count - 1; i >= 0; --i) {
        Fe192 prev = out[i];
        out[i] = fe_mul(inv_all, prev, c);
        inv_all = fe_mul(inv_all, in[i], c);
    }
}

// ---------------- Affine EC operations & 6-fold GLV / negation canonicalizer ----------------
inline EcPt ec_add(const EcPt& P1, const EcPt& P2, const CurveSpec& c) {
    if (P1.inf) return P2;
    if (P2.inf) return P1;
    Fe192 lam{};
    if (fe_eq(P1.x, P2.x)) {
        if (fe_eq(fe_add(P1.y, P2.y, c.p), fe_zero())) return {fe_zero(), fe_zero(), true};
        Fe192 x2 = fe_mul(P1.x, P1.x, c);
        Fe192 num = fe_add(fe_add(x2, x2, c.p), x2, c.p);
        num = fe_add(num, c.a, c.p);
        Fe192 den = fe_add(P1.y, P1.y, c.p);
        lam = fe_mul(num, fe_inv(den, c), c);
    } else {
        Fe192 num = fe_sub(P2.y, P1.y, c.p);
        Fe192 den = fe_sub(P2.x, P1.x, c.p);
        lam = fe_mul(num, fe_inv(den, c), c);
    }
    Fe192 x3 = fe_sub(fe_sub(fe_mul(lam, lam, c), P1.x, c.p), P2.x, c.p);
    Fe192 y3 = fe_sub(fe_mul(lam, fe_sub(P1.x, x3, c.p), c), P1.y, c.p);
    return {x3, y3, false};
}

inline EcPt ec_mul_affine(const EcPt& P, const Fe192& k, uint64_t k_hi, const CurveSpec& c) {
    EcPt acc = {fe_zero(), fe_zero(), true};
    EcPt b = P;
    for (int i = 0; i < 192; ++i) {
        if ((k.v[i >> 6] >> (i & 63)) & 1ULL) acc = ec_add(acc, b, c);
        b = ec_add(b, b, c);
    }
    for (int i = 0; i < 64; ++i) {
        if ((k_hi >> i) & 1ULL) acc = ec_add(acc, b, c);
        b = ec_add(b, b, c);
    }
    return acc;
}

struct JacPt {
    Fe192 x, y, z;
    bool inf;
};

inline JacPt jac_dbl(const JacPt& P, const CurveSpec& c) {
    if (P.inf || fe_is_zero(P.y)) return {fe_zero(), fe_zero(), fe_zero(), true};
    Fe192 xx = fe_mul(P.x, P.x, c);
    Fe192 yy = fe_mul(P.y, P.y, c);
    Fe192 yyyy = fe_mul(yy, yy, c);
    Fe192 zz = fe_mul(P.z, P.z, c);
    Fe192 x_yy = fe_add(P.x, yy, c.p);
    Fe192 s = fe_sub(fe_sub(fe_mul(x_yy, x_yy, c), xx, c.p), yyyy, c.p);
    s = fe_add(s, s, c.p);
    Fe192 m = fe_add(fe_add(xx, xx, c.p), xx, c.p);
    if (!fe_is_zero(c.a)) {
        Fe192 zzzz = fe_mul(zz, zz, c);
        m = fe_add(m, fe_mul(c.a, zzzz, c), c.p);
    }
    Fe192 x3 = fe_sub(fe_mul(m, m, c), fe_add(s, s, c.p), c.p);
    Fe192 y8 = fe_add(yyyy, yyyy, c.p);
    y8 = fe_add(y8, y8, c.p);
    y8 = fe_add(y8, y8, c.p);
    Fe192 y3 = fe_sub(fe_mul(m, fe_sub(s, x3, c.p), c), y8, c.p);
    Fe192 y_z = fe_add(P.y, P.z, c.p);
    Fe192 z3 = fe_sub(fe_sub(fe_mul(y_z, y_z, c), yy, c.p), zz, c.p);
    return {x3, y3, z3, false};
}

inline JacPt jac_add_mixed(const JacPt& P, const EcPt& Q, const CurveSpec& c) {
    if (Q.inf) return P;
    if (P.inf) return {Q.x, Q.y, fe_one(), false};
    Fe192 z1z1 = fe_mul(P.z, P.z, c);
    Fe192 u2 = fe_mul(Q.x, z1z1, c);
    Fe192 s2 = fe_mul(Q.y, fe_mul(P.z, z1z1, c), c);
    Fe192 h = fe_sub(u2, P.x, c.p);
    if (fe_is_zero(h)) {
        if (fe_eq(s2, P.y)) return jac_dbl(P, c);
        return {fe_zero(), fe_zero(), fe_zero(), true};
    }
    Fe192 hh = fe_mul(h, h, c);
    Fe192 i = fe_add(hh, hh, c.p);
    i = fe_add(i, i, c.p);
    Fe192 j = fe_mul(h, i, c);
    Fe192 r = fe_sub(s2, P.y, c.p);
    r = fe_add(r, r, c.p);
    Fe192 v = fe_mul(P.x, i, c);
    Fe192 x3 = fe_sub(fe_sub(fe_mul(r, r, c), j, c.p), fe_add(v, v, c.p), c.p);
    Fe192 y1j = fe_mul(P.y, j, c);
    Fe192 y3 = fe_sub(fe_mul(r, fe_sub(v, x3, c.p), c), fe_add(y1j, y1j, c.p), c.p);
    Fe192 z1_h = fe_add(P.z, h, c.p);
    Fe192 z3 = fe_sub(fe_sub(fe_mul(z1_h, z1_h, c), z1z1, c.p), hh, c.p);
    return {x3, y3, z3, false};
}

inline EcPt jac_to_aff(const JacPt& P, const CurveSpec& c) {
    if (P.inf || fe_is_zero(P.z)) return {fe_zero(), fe_zero(), true};
    Fe192 zi = fe_inv(P.z, c);
    Fe192 zi2 = fe_mul(zi, zi, c);
    Fe192 zi3 = fe_mul(zi2, zi, c);
    return {fe_mul(P.x, zi2, c), fe_mul(P.y, zi3, c), false};
}

inline EcPt ec_mul_jac(const EcPt& P, const Fe192& k, uint64_t k_hi, const CurveSpec& c) {
    if (P.inf) return {fe_zero(), fe_zero(), true};
    int top = -1;
    if (k_hi != 0ULL) {
        top = 192 + (63 - __builtin_clzll(k_hi));
    } else {
        for (int limb = 2; limb >= 0; --limb) {
            if (k.v[limb] != 0ULL) {
                top = (limb << 6) + (63 - __builtin_clzll(k.v[limb]));
                break;
            }
        }
    }
    if (top < 0) return {fe_zero(), fe_zero(), true};
    JacPt acc = {P.x, P.y, fe_one(), false};
    for (int i = top - 1; i >= 0; --i) {
        acc = jac_dbl(acc, c);
        uint64_t bit = (i >= 192) ? ((k_hi >> (i - 192)) & 1ULL)
                                  : ((k.v[i >> 6] >> (i & 63)) & 1ULL);
        if (bit) acc = jac_add_mixed(acc, P, c);
    }
    return jac_to_aff(acc, c);
}

inline EcPt ec_mul(const EcPt& P, const Fe192& k, uint64_t k_hi, const CurveSpec& c) {
    return ec_mul_jac(P, k, k_hi, c);
}

inline bool ec_on_curve(const EcPt& P, const CurveSpec& c) {
    if (P.inf) return true;
    Fe192 lhs = fe_mul(P.y, P.y, c);
    Fe192 x2 = fe_mul(P.x, P.x, c);
    Fe192 rhs = fe_add(fe_mul(x2, P.x, c), fe_add(fe_mul(c.a, P.x, c), c.b, c.p), c.p);
    return fe_eq(lhs, rhs);
}

// Canonicalize P into its {+-P} (2-fold) or {+-P, +-phi(P), +-phi^2(P)} (6-fold GLV) orbit.
// Returns (canonical_x, orbit_sign in {-1, +1}, glv_pow in {0, 1, 2}) such that:
//   canon_pt = orbit_sign * phi^{glv_pow}(P).
inline Fe192 canon_orbit(const EcPt& P, int& out_sign, int& out_glv, const CurveSpec& c) {
    Fe192 best_x = P.x;
    out_glv = 0;
    if (c.has_glv6) {
        Fe192 x1 = fe_mul(P.x, c.beta, c);
        Fe192 x2 = fe_mul(P.x, c.beta2, c);
        if (fe_cmp(x1, best_x) < 0) { best_x = x1; out_glv = 1; }
        if (fe_cmp(x2, best_x) < 0) { best_x = x2; out_glv = 2; }
    }
    Fe192 neg_y = fe_neg(P.y, c.p);
    out_sign = (fe_cmp(P.y, neg_y) <= 0) ? 1 : -1;
    return best_x;
}

inline void init_mont_constants(CurveSpec& c) {
    c.p_inv = 0ULL - inv64_mod_2_64(c.p.v[0]);
    // Compute R^2 mod p = 2^384 mod p
    Fe192 r = fe_one();
    for (int i = 0; i < 384; ++i) r = fe_add(r, r, c.p);
    c.r2 = r;
    if (c.has_glv6) {
        c.beta2 = fe_mul(c.beta, c.beta, c);
        uint64_t t[6];
        mul3x3(c.lam, c.lam, t);
        c.lam2 = reduce_384(t, c.n);
    } else {
        c.beta2 = fe_zero();
        c.lam2 = fe_zero();
    }
}

} // namespace prime_mid
