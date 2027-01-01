// Clean-room MIT native C++20/GMP fast-path acceleration for ss-128.
// Accelerates:
//   - F_{p^2} Tate pairing & incremental g_T stepping (128-bit CIOS Montgomery)
//   - Montgomery batch t2_compress
//   - 2D Lagrange-Gauss Z[i] lattice lift (exact 256-bit norms, zero overflow)
//   - SS128FB1 Bernstein product/remainder-tree stripping (GMP mpz_t) + OneMissTable
//
// Compile as shared library: libss128_fast.{so,dylib}
// Compile as standalone test: -DSS128_FAST_MAIN

#include <gmp.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ss128_fast {

using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i64 = int64_t;
using u128 = unsigned __int128;
using i128 = __int128;

// RAII wrapper for GMP mpz_t (since mpz_t is an array typedef and cannot live directly in std::vector)
struct Mpz {
    mpz_t v;
    Mpz() { mpz_init(v); }
    explicit Mpz(unsigned long x) { mpz_init_set_ui(v, x); }
    Mpz(const Mpz &o) { mpz_init_set(v, o.v); }
    Mpz(Mpz &&o) noexcept {
        mpz_init(v);
        mpz_swap(v, o.v);
    }
    Mpz &operator=(const Mpz &o) {
        if (this != &o) mpz_set(v, o.v);
        return *this;
    }
    Mpz &operator=(Mpz &&o) noexcept {
        if (this != &o) mpz_swap(v, o.v);
        return *this;
    }
    ~Mpz() { mpz_clear(v); }
};

// Exact ss-128 parameters: P = 0x91e871f6ce770231df3fcc62d6ef8a9b, N = 0x247a1c7db39dc08c77cff318b5bbe2a7
static constexpr u64 P_LO = 0xdf3fcc62d6ef8a9bULL;
static constexpr u64 P_HI = 0x91e871f6ce770231ULL;
static constexpr u128 P_U128 = ((u128)P_HI << 64) | P_LO;

static constexpr u64 N_LO = 0x77cff318b5bbe2a7ULL;
static constexpr u64 N_HI = 0x247a1c7db39dc08cULL;
static constexpr u128 N_U128 = ((u128)N_HI << 64) | N_LO;

#ifdef SS128_FAST_MAIN
static constexpr u64 GX_LO = 0xbULL, GX_HI = 0ULL;
static constexpr u64 GY_LO = 0xc5569eb310504222ULL, GY_HI = 0x144770100b24a018ULL;
#endif

static constexpr u128 HALF_EEA_LIM = (u128)1 << 64;

static inline u64 inv_mod_2_64(u64 p) {
    u64 inv = p;
    inv *= 2ULL - p * inv;
    inv *= 2ULL - p * inv;
    inv *= 2ULL - p * inv;
    inv *= 2ULL - p * inv;
    inv *= 2ULL - p * inv;
    return inv;
}

static const u64 P_NP0 = (~inv_mod_2_64(P_LO)) + 1ULL; // -P^{-1} mod 2^64
static constexpr u128 MONT_ONE = (u128)0 - P_U128;    // 2^128 mod P = 2^128 - P

static inline u128 mont_mul(u128 a, u128 b) {
    const u64 a0 = (u64)a, a1 = (u64)(a >> 64);
    const u64 b0 = (u64)b, b1 = (u64)(b >> 64);
    u64 t0 = 0, t1 = 0, t2 = 0;
    for (int i = 0; i < 2; i++) {
        const u64 ai = (i == 0) ? a0 : a1;
        u128 p = (u128)ai * b0 + t0;
        const u64 p0 = (u64)p;
        u64 c = (u64)(p >> 64);
        p = (u128)ai * b1 + t1 + c;
        const u64 p1 = (u64)p;
        u128 s2 = (u128)t2 + (u64)(p >> 64);

        const u64 m = p0 * P_NP0;
        p = (u128)m * P_LO + p0;
        c = (u64)(p >> 64);
        p = (u128)m * P_HI + p1 + c;
        t0 = (u64)p;
        s2 += (u64)(p >> 64);
        t1 = (u64)s2;
        t2 = (u64)(s2 >> 64);
    }
    u128 res = ((u128)t1 << 64) | t0;
    if (t2 || res >= P_U128) res -= P_U128;
    return res;
}

static inline u128 mont_sqr(u128 a) { return mont_mul(a, a); }

static inline u128 fp_add(u128 a, u128 b) {
    u128 s = a + b;
    if (s < a || s >= P_U128) s -= P_U128;
    return s;
}

static inline u128 fp_sub(u128 a, u128 b) {
    return (a >= b) ? (a - b) : (P_U128 - (b - a));
}

static inline u128 fp_neg(u128 a) {
    return a ? (P_U128 - a) : 0;
}

static u128 compute_r2_mod_p() {
    u128 r = MONT_ONE;
    for (int i = 0; i < 128; i++) r = fp_add(r, r);
    return r;
}
static const u128 MONT_R2 = compute_r2_mod_p();

static inline u128 to_mont(u128 a) { return mont_mul(a % P_U128, MONT_R2); }
static inline u128 from_mont(u128 a) { return mont_mul(a, 1); }

static void u128_to_mpz(mpz_t out, u128 v) {
    u64 limbs[2] = {(u64)v, (u64)(v >> 64)};
    mpz_import(out, 2, -1, sizeof(u64), 0, 0, limbs);
}

static u128 mpz_to_u128(const mpz_t v) {
    u64 limbs[2] = {0, 0};
    size_t cnt = 0;
    if (mpz_sgn(v) != 0) {
        mpz_export(limbs, &cnt, -1, sizeof(u64), 0, 0, v);
    }
    return ((u128)limbs[1] << 64) | limbs[0];
}

static u128 fp_inv_std(u128 a) {
    a %= P_U128;
    if (a == 0) return 0;
    Mpz ma, mp, minv;
    u128_to_mpz(ma.v, a);
    u128_to_mpz(mp.v, P_U128);
    mpz_invert(minv.v, ma.v, mp.v);
    return mpz_to_u128(minv.v);
}

static u128 mont_inv(u128 a_m) {
    if (a_m == 0) return 0;
    return to_mont(fp_inv_std(from_mont(a_m)));
}

struct Fp2 {
    u128 c0, c1;
};

static inline Fp2 fp2_mul_m(const Fp2 &a, const Fp2 &b) {
    u128 a0b0 = mont_mul(a.c0, b.c0);
    u128 a1b1 = mont_mul(a.c1, b.c1);
    u128 a0b1 = mont_mul(a.c0, b.c1);
    u128 a1b0 = mont_mul(a.c1, b.c0);
    return {fp_sub(a0b0, a1b1), fp_add(a0b1, a1b0)};
}

static inline Fp2 fp2_sqr_m(const Fp2 &a) {
    u128 d = fp_sub(a.c0, a.c1);
    u128 s = fp_add(a.c0, a.c1);
    u128 ab = mont_mul(a.c0, a.c1);
    return {mont_mul(d, s), fp_add(ab, ab)};
}

static Fp2 fp2_pow_m(Fp2 base, u128 e) {
    Fp2 res = {MONT_ONE, 0};
    while (e > 0) {
        if (e & 1) res = fp2_mul_m(res, base);
        e >>= 1;
        if (e > 0) base = fp2_sqr_m(base);
    }
    return res;
}

static Fp2 tate_pairing_std(u128 px_s, u128 py_s, u128 gx_s, u128 gy_s) {
    u128 px = to_mont(px_s);
    u128 py = to_mont(py_s);
    u128 qx0 = fp_neg(to_mont(gx_s));
    u128 qy1 = to_mont(gy_s);

    u128 tx = px, ty = py, tz = MONT_ONE;
    bool t_inf = false;
    Fp2 f = {MONT_ONE, 0};

    int msb = 127;
    while (msb > 0 && ((N_U128 >> msb) & 1) == 0) msb--;

    for (int bit = msb - 1; bit >= 0; bit--) {
        f = fp2_sqr_m(f);
        if (!t_inf) {
            if (ty == 0) {
                t_inf = true;
            } else {
                u128 yy = mont_sqr(ty);
                u128 zz = mont_sqr(tz);
                u128 s = fp_add(tx, tx);
                s = fp_add(s, s);
                s = mont_mul(s, yy);
                u128 tx2 = mont_sqr(tx);
                u128 zz2 = mont_sqr(zz);
                u128 m = fp_add(fp_add(tx2, tx2), tx2);
                m = fp_add(m, zz2);
                u128 x3 = fp_sub(mont_sqr(m), fp_add(s, s));
                u128 yy2 = mont_sqr(yy);
                u128 y8 = fp_add(yy2, yy2);
                y8 = fp_add(y8, y8);
                y8 = fp_add(y8, y8);
                u128 y3 = fp_sub(mont_mul(m, fp_sub(s, x3)), y8);
                u128 z3 = mont_mul(fp_add(ty, ty), tz);
                u128 z3_zz = mont_mul(z3, zz);
                u128 lr = fp_neg(fp_add(fp_add(yy, yy), mont_mul(m, fp_sub(mont_mul(zz, qx0), tx))));
                u128 li = mont_mul(z3_zz, qy1);
                f = fp2_mul_m(f, {lr, li});
                tx = x3;
                ty = y3;
                tz = z3;
            }
        }
        if ((N_U128 >> bit) & 1) {
            if (t_inf) {
                tx = px;
                ty = py;
                tz = MONT_ONE;
                t_inf = false;
                continue;
            }
            u128 zz = mont_sqr(tz);
            u128 zzz = mont_mul(zz, tz);
            u128 u2 = mont_mul(px, zz);
            u128 s2 = mont_mul(py, zzz);
            u128 h = fp_sub(u2, tx);
            u128 r = fp_sub(s2, ty);
            if (h == 0) {
                if (r == 0) {
                    if (ty == 0) {
                        t_inf = true;
                    } else {
                        u128 yy = mont_sqr(ty);
                        u128 s = fp_add(tx, tx);
                        s = fp_add(s, s);
                        s = mont_mul(s, yy);
                        u128 tx2 = mont_sqr(tx);
                        u128 zz2 = mont_sqr(zz);
                        u128 m = fp_add(fp_add(tx2, tx2), tx2);
                        m = fp_add(m, zz2);
                        u128 x3 = fp_sub(mont_sqr(m), fp_add(s, s));
                        u128 yy2 = mont_sqr(yy);
                        u128 y8 = fp_add(yy2, yy2);
                        y8 = fp_add(y8, y8);
                        y8 = fp_add(y8, y8);
                        u128 y3 = fp_sub(mont_mul(m, fp_sub(s, x3)), y8);
                        u128 z3 = mont_mul(fp_add(ty, ty), tz);
                        u128 z3_zz = mont_mul(z3, zz);
                        u128 lr = fp_neg(fp_add(fp_add(yy, yy), mont_mul(m, fp_sub(mont_mul(zz, qx0), tx))));
                        u128 li = mont_mul(z3_zz, qy1);
                        f = fp2_mul_m(f, {lr, li});
                        tx = x3;
                        ty = y3;
                        tz = z3;
                    }
                } else {
                    t_inf = true;
                }
            } else {
                u128 hh = mont_sqr(h);
                u128 hhh = mont_mul(h, hh);
                u128 v = mont_mul(tx, hh);
                u128 x3 = fp_sub(fp_sub(mont_sqr(r), hhh), fp_add(v, v));
                u128 y3 = fp_sub(mont_mul(r, fp_sub(v, x3)), mont_mul(ty, hhh));
                u128 z3 = mont_mul(tz, h);
                u128 lr = fp_neg(fp_add(mont_mul(z3, py), mont_mul(r, fp_sub(qx0, px))));
                u128 li = mont_mul(z3, qy1);
                f = fp2_mul_m(f, {lr, li});
                tx = x3;
                ty = y3;
                tz = z3;
            }
        }
    }

    u128 f0_2 = mont_sqr(f.c0);
    u128 f1_2 = mont_sqr(f.c1);
    u128 norm = fp_add(f0_2, f1_2);
    if (norm == 0) return {1, 0};
    u128 inv_n = mont_inv(norm);
    u128 two_f0f1 = fp_add(f.c0, f.c0);
    two_f0f1 = mont_mul(two_f0f1, f.c1);
    Fp2 u = {mont_mul(fp_sub(f0_2, f1_2), inv_n), mont_mul(fp_neg(two_f0f1), inv_n)};
    u = fp2_sqr_m(u);
    u = fp2_sqr_m(u);
    return {from_mont(u.c0), from_mont(u.c1)};
}

// ---------------- Fixed 256-bit unsigned integer for exact 2D Gauss norm/dot ----------------
struct u256 {
    u64 w[4];
    static inline u256 zero() { return {{0, 0, 0, 0}}; }
};

static inline int cmp_u256(const u256 &a, const u256 &b) {
    for (int i = 3; i >= 0; i--) {
        if (a.w[i] != b.w[i]) return (a.w[i] > b.w[i]) ? 1 : -1;
    }
    return 0;
}

static inline u256 add_u256(const u256 &a, const u256 &b) {
    u256 r;
    u128 c = 0;
    for (int i = 0; i < 4; i++) {
        u128 s = (u128)a.w[i] + b.w[i] + c;
        r.w[i] = (u64)s;
        c = s >> 64;
    }
    return r;
}

static inline u256 sub_u256(const u256 &a, const u256 &b) {
    u256 r;
    u64 borrow = 0;
    for (int i = 0; i < 4; i++) {
        u64 bi = b.w[i] + borrow;
        u64 b1 = (bi < b.w[i]) ? 1ULL : 0ULL;
        u64 d = a.w[i] - bi;
        u64 b2 = (a.w[i] < bi) ? 1ULL : 0ULL;
        r.w[i] = d;
        borrow = b1 | b2;
    }
    return r;
}

static inline u256 shl1_u256(const u256 &a) {
    return {{a.w[0] << 1, (a.w[1] << 1) | (a.w[0] >> 63), (a.w[2] << 1) | (a.w[1] >> 63), (a.w[3] << 1) | (a.w[2] >> 63)}};
}

static inline u256 sqr_u128_to_u256(u128 x) {
    u64 x0 = (u64)x, x1 = (u64)(x >> 64);
    u128 p00 = (u128)x0 * x0;
    u128 p01 = (u128)x0 * x1;
    u128 p11 = (u128)x1 * x1;
    u256 r;
    r.w[0] = (u64)p00;
    u128 s1 = (p00 >> 64) + ((u64)p01) + ((u64)p01);
    r.w[1] = (u64)s1;
    u128 s2 = (s1 >> 64) + (p01 >> 64) + (p01 >> 64) + (u64)p11;
    r.w[2] = (u64)s2;
    r.w[3] = (u64)(s2 >> 64) + (u64)(p11 >> 64);
    return r;
}

static inline u256 mul_u128_to_u256(u128 a, u128 b) {
    u64 a0 = (u64)a, a1 = (u64)(a >> 64);
    u64 b0 = (u64)b, b1 = (u64)(b >> 64);
    u128 p00 = (u128)a0 * b0;
    u128 p01 = (u128)a0 * b1;
    u128 p10 = (u128)a1 * b0;
    u128 p11 = (u128)a1 * b1;
    u256 r;
    r.w[0] = (u64)p00;
    u128 s1 = (p00 >> 64) + (u64)p01 + (u64)p10;
    r.w[1] = (u64)s1;
    u128 s2 = (s1 >> 64) + (p01 >> 64) + (p10 >> 64) + (u64)p11;
    r.w[2] = (u64)s2;
    r.w[3] = (u64)(s2 >> 64) + (u64)(p11 >> 64);
    return r;
}

struct s128 {
    u128 mag;
    bool neg;
    static inline s128 from_u128(u128 x) { return {x, false}; }
    static inline s128 from_i128(i128 x) {
        if (x < 0) return {(u128)(-(x + 1)) + 1, true};
        return {(u128)x, false};
    }
    inline bool is_zero() const { return mag == 0; }
};

static inline s128 sub_mul_s128(const s128 &a, u128 q, const s128 &b) {
    if (q == 0 || b.mag == 0) return a;
    u128 qb_mag = q * b.mag;
    bool add_neg = !b.neg;
    if (a.mag == 0) return {qb_mag, add_neg};
    if (a.neg == add_neg) return {a.mag + qb_mag, a.neg};
    if (a.mag >= qb_mag) return {a.mag - qb_mag, (a.mag == qb_mag) ? false : a.neg};
    return {qb_mag - a.mag, add_neg};
}

static inline s128 add_s128(const s128 &a, const s128 &b) {
    if (b.mag == 0) return a;
    if (a.mag == 0) return b;
    if (a.neg == b.neg) return {a.mag + b.mag, a.neg};
    if (a.mag >= b.mag) return {a.mag - b.mag, (a.mag == b.mag) ? false : a.neg};
    return {b.mag - a.mag, b.neg};
}

static inline s128 sub_s128(const s128 &a, const s128 &b) {
    return add_s128(a, {b.mag, b.mag ? !b.neg : false});
}

static inline u128 div_u256_u256(const u256 &num, const u256 &den) {
    if (cmp_u256(num, den) < 0) return 0;
    if (num.w[2] == 0 && num.w[3] == 0 && den.w[2] == 0 && den.w[3] == 0) {
        u128 n128 = ((u128)num.w[1] << 64) | num.w[0];
        u128 d128 = ((u128)den.w[1] << 64) | den.w[0];
        return n128 / d128;
    }
    int top = 3;
    while (top > 0 && num.w[top] == 0) top--;
    int hi_bit = top * 64 + (63 - __builtin_clzll(num.w[top]));
    int dtop = 3;
    while (dtop > 0 && den.w[dtop] == 0) dtop--;
    int d_bit = dtop * 64 + (63 - __builtin_clzll(den.w[dtop]));
    int sh = hi_bit - d_bit;
    u256 rem = num;
    u256 cur = u256::zero();
    int word_sh = sh / 64, bit_sh = sh % 64;
    for (int i = 0; i < 4; i++) {
        if (den.w[i] == 0) continue;
        if (i + word_sh < 4) cur.w[i + word_sh] |= (den.w[i] << bit_sh);
        if (bit_sh && i + word_sh + 1 < 4) cur.w[i + word_sh + 1] |= (den.w[i] >> (64 - bit_sh));
    }
    u128 q = 0;
    for (int k = sh; k >= 0; k--) {
        if (cmp_u256(rem, cur) >= 0) {
            rem = sub_u256(rem, cur);
            if (k < 128) q |= ((u128)1 << k);
        }
        cur.w[0] = (cur.w[0] >> 1) | (cur.w[1] << 63);
        cur.w[1] = (cur.w[1] >> 1) | (cur.w[2] << 63);
        cur.w[2] = (cur.w[2] >> 1) | (cur.w[3] << 63);
        cur.w[3] >>= 1;
    }
    return q;
}

struct GaussVec {
    s128 a, b;
};

static void gauss_lift_t2_basis_c(u128 c, GaussVec &v_out, GaussVec &u_out) {
    u128 r0 = P_U128, r1 = c % P_U128;
    i128 t0 = 0, t1 = 1;
    while (r1 > HALF_EEA_LIM) {
        u128 q = r0 / r1;
        u128 r2 = r0 - q * r1;
        r0 = r1;
        r1 = r2;
        i128 t2 = t0 - (i128)q * t1;
        t0 = t1;
        t1 = t2;
    }
    GaussVec u = {s128::from_u128(r0), s128::from_i128(t0)};
    GaussVec v = {s128::from_u128(r1), s128::from_i128(t1)};

    auto norm2 = [](const GaussVec &x) -> u256 {
        return add_u256(sqr_u128_to_u256(x.a.mag), sqr_u128_to_u256(x.b.mag));
    };
    u256 nu = norm2(u);
    u256 nv = norm2(v);
    if (cmp_u256(nv, nu) > 0) {
        std::swap(u, v);
        std::swap(nu, nv);
    }
    while (true) {
        if ((nv.w[0] | nv.w[1] | nv.w[2] | nv.w[3]) == 0) break;
        u256 p0 = mul_u128_to_u256(u.a.mag, v.a.mag);
        bool n0 = (u.a.mag && v.a.mag) ? (u.a.neg != v.a.neg) : false;
        u256 p1 = mul_u128_to_u256(u.b.mag, v.b.mag);
        bool n1 = (u.b.mag && v.b.mag) ? (u.b.neg != v.b.neg) : false;
        u256 dot_mag;
        bool dot_neg = false;
        if (n0 == n1) {
            dot_mag = add_u256(p0, p1);
            dot_neg = n0;
        } else if (cmp_u256(p0, p1) >= 0) {
            dot_mag = sub_u256(p0, p1);
            dot_neg = (cmp_u256(p0, p1) == 0) ? false : n0;
        } else {
            dot_mag = sub_u256(p1, p0);
            dot_neg = n1;
        }
        u256 two_dot = shl1_u256(dot_mag);
        u256 two_nv = shl1_u256(nv);
        u128 q_abs = div_u256_u256(add_u256(two_dot, nv), two_nv);
        if (q_abs == 0) break;
        if (dot_neg) {
            u.a = sub_mul_s128(u.a, q_abs, {v.a.mag, v.a.mag ? !v.a.neg : false});
            u.b = sub_mul_s128(u.b, q_abs, {v.b.mag, v.b.mag ? !v.b.neg : false});
        } else {
            u.a = sub_mul_s128(u.a, q_abs, v.a);
            u.b = sub_mul_s128(u.b, q_abs, v.b);
        }
        nu = norm2(u);
        if (cmp_u256(nu, nv) >= 0) break;
        std::swap(u, v);
        std::swap(nu, nv);
    }
    v_out = v;
    u_out = u;
}

static inline void u256_to_mpz(mpz_t out, const u256 &x) {
    mpz_import(out, 4, -1, sizeof(u64), 0, 0, x.w);
}

static inline void mpz_to_u256(u256 &out, const mpz_t x) {
    out = u256::zero();
    size_t cnt = 0;
    if (mpz_sgn(x) != 0) {
        mpz_export(out.w, &cnt, -1, sizeof(u64), 0, 0, x);
    }
}

// ---------------- GMP Product Tree / Remainder Tree ----------------
static void build_product_tree_mpz(std::vector<std::vector<Mpz>> &tree) {
    while (tree.back().size() > 1) {
        const auto &cur = tree.back();
        size_t n = cur.size();
        size_t nxt_n = (n + 1) >> 1;
        std::vector<Mpz> nxt(nxt_n);
        for (size_t i = 0; i < nxt_n; i++) {
            if (2 * i + 1 < n) {
                mpz_mul(nxt[i].v, cur[2 * i].v, cur[2 * i + 1].v);
            } else {
                mpz_set(nxt[i].v, cur[2 * i].v);
            }
        }
        tree.push_back(std::move(nxt));
    }
}

static void batch_strip_product_mpz(std::vector<Mpz> &norms, const mpz_t fb_prod, u32 odd_exp) {
    if (norms.empty()) return;
    std::vector<size_t> active;
    active.reserve(norms.size());
    for (size_t i = 0; i < norms.size(); i++) {
        if (mpz_cmp_ui(norms[i].v, 1) > 0) active.push_back(i);
    }
    if (active.empty()) return;
    std::vector<std::vector<Mpz>> tree(1);
    tree[0].reserve(active.size());
    for (size_t idx : active) tree[0].push_back(norms[idx]);
    build_product_tree_mpz(tree);
    const size_t depth = tree.size();
    std::vector<Mpz> rems(1);
    mpz_mod(rems[0].v, fb_prod, tree[depth - 1][0].v);

    for (size_t lvl = depth - 1; lvl > 0; lvl--) {
        const auto &nodes = tree[lvl - 1];
        std::vector<Mpz> nxt(nodes.size());
        for (size_t i = 0; i < nodes.size(); i++) {
            mpz_mod(nxt[i].v, rems[i >> 1].v, nodes[i].v);
        }
        rems = std::move(nxt);
    }
    Mpz pw, g;
    for (size_t i = 0; i < active.size(); i++) {
        size_t idx = active[i];
        mpz_powm_ui(pw.v, rems[i].v, odd_exp, norms[idx].v);
        mpz_gcd(g.v, norms[idx].v, pw.v);
        mpz_divexact(norms[idx].v, norms[idx].v, g.v);
    }
}

// ---------------- Primality & Factoring (64-bit fast + mpz fallback) ----------------
static inline u64 gcd64(u64 a, u64 b) {
    while (b) {
        u64 t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static inline u128 gcd128(u128 a, u128 b) {
    while (b) {
        u128 t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static u64 pow_mod64(u64 a, u64 d, u64 mod) {
    u64 res = 1 % mod;
    a %= mod;
    while (d) {
        if (d & 1ULL) res = (u64)(((u128)res * a) % mod);
        a = (u64)(((u128)a * a) % mod);
        d >>= 1;
    }
    return res;
}

static bool is_prime_u64(u64 n) {
    if (n < 2) return false;
    static const u64 sprimes[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (u64 p : sprimes) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    u64 d = n - 1;
    int s = __builtin_ctzll(d);
    d >>= s;
    for (u64 a : sprimes) {
        if (a >= n) break;
        u64 x = pow_mod64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (int r = 1; r < s; r++) {
            x = (u64)(((u128)x * x) % n);
            if (x == n - 1) {
                comp = false;
                break;
            }
        }
        if (comp) return false;
    }
    return true;
}

static u64 rho_split_u64(u64 n) {
    if ((n & 1ULL) == 0) return 2;
    for (u64 c = 1; c < 32; c++) {
        u64 y = 2, r = 1, q = 1, g = 1;
        const u64 m = 64;
        u64 x = 0, ys = 0;
        while (g == 1) {
            x = y;
            for (u64 i = 0; i < r; i++) y = (u64)(((u128)y * y + c) % n);
            u64 k = 0;
            while (k < r && g == 1) {
                ys = y;
                u64 lim = std::min(m, r - k);
                for (u64 i = 0; i < lim; i++) {
                    y = (u64)(((u128)y * y + c) % n);
                    u64 diff = (x >= y) ? (x - y) : (y - x);
                    q = (u64)(((u128)q * diff) % n);
                }
                g = gcd64(q, n);
                k += m;
            }
            r <<= 1;
        }
        if (g == n) {
            do {
                ys = (u64)(((u128)ys * ys + c) % n);
                u64 diff = (x >= ys) ? (x - ys) : (ys - x);
                g = gcd64(diff, n);
            } while (g == 1);
        }
        if (g > 1 && g < n) return g;
    }
    return 0;
}

static void rho_split_mpz(mpz_t out, const mpz_t n) {
    if (mpz_even_p(n)) {
        mpz_set_ui(out, 2);
        return;
    }
    Mpz y, x, ys, q, g, diff;
    for (u64 c = 1; c < 32; c++) {
        mpz_set_ui(y.v, 2);
        mpz_set_ui(q.v, 1);
        mpz_set_ui(g.v, 1);
        u64 r = 1;
        const u64 m = 64;
        while (mpz_cmp_ui(g.v, 1) == 0) {
            mpz_set(x.v, y.v);
            for (u64 i = 0; i < r; i++) {
                mpz_mul(y.v, y.v, y.v);
                mpz_add_ui(y.v, y.v, c);
                mpz_mod(y.v, y.v, n);
            }
            u64 k = 0;
            while (k < r && mpz_cmp_ui(g.v, 1) == 0) {
                mpz_set(ys.v, y.v);
                u64 lim = std::min(m, r - k);
                for (u64 i = 0; i < lim; i++) {
                    mpz_mul(y.v, y.v, y.v);
                    mpz_add_ui(y.v, y.v, c);
                    mpz_mod(y.v, y.v, n);
                    mpz_sub(diff.v, x.v, y.v);
                    mpz_abs(diff.v, diff.v);
                    mpz_mul(q.v, q.v, diff.v);
                    mpz_mod(q.v, q.v, n);
                }
                mpz_gcd(g.v, q.v, n);
                k += m;
            }
            r <<= 1;
        }
        if (mpz_cmp(g.v, n) == 0) {
            do {
                mpz_mul(ys.v, ys.v, ys.v);
                mpz_add_ui(ys.v, ys.v, c);
                mpz_mod(ys.v, ys.v, n);
                mpz_sub(diff.v, x.v, ys.v);
                mpz_abs(diff.v, diff.v);
                mpz_gcd(g.v, diff.v, n);
            } while (mpz_cmp_ui(g.v, 1) == 0);
        }
        if (mpz_cmp_ui(g.v, 1) > 0 && mpz_cmp(g.v, n) < 0) {
            mpz_set(out, g.v);
            return;
        }
    }
    mpz_set_ui(out, 0);
}

struct PrimeFac {
    u64 p;
    u32 e;
};

static bool factor_if_smooth_mpz(const mpz_t n_in, u32 max_prime_bits, std::vector<PrimeFac> &out) {
    out.clear();
    if (mpz_cmp_ui(n_in, 1) <= 0) return true;
    static const u32 sprimes[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97};
    Mpz n;
    mpz_abs(n.v, n_in);
    auto add_fac = [&](u64 p) {
        for (auto &f : out) {
            if (f.p == p) {
                f.e++;
                return;
            }
        }
        out.push_back({p, 1});
    };
    for (u32 p : sprimes) {
        if (mpz_divisible_ui_p(n.v, p)) {
            if (p > 2 && (32u - (u32)__builtin_clz(p)) > max_prime_bits) return false;
            u32 cnt = 0;
            while (mpz_divisible_ui_p(n.v, p)) {
                mpz_divexact_ui(n.v, n.v, p);
                cnt++;
            }
            out.push_back({p, cnt});
        }
    }
    if (mpz_cmp_ui(n.v, 1) == 0) return true;

    std::vector<Mpz> stack(1);
    mpz_set(stack[0].v, n.v);

    while (!stack.empty()) {
        Mpz cur = std::move(stack.back());
        stack.pop_back();
        if (mpz_cmp_ui(cur.v, 1) <= 0) continue;

        if (mpz_fits_ulong_p(cur.v)) {
            u64 v = (u64)mpz_get_ui(cur.v);
            if (is_prime_u64(v)) {
                if ((64u - (u32)__builtin_clzll(v)) > max_prime_bits) return false;
                add_fac(v);
                continue;
            }
            u64 d = rho_split_u64(v);
            if (d <= 1 || d >= v) return false;
            stack.emplace_back((unsigned long)d);
            stack.emplace_back((unsigned long)(v / d));
            continue;
        }
        if (mpz_probab_prime_p(cur.v, 25) > 0) {
            size_t bl = mpz_sizeinbase(cur.v, 2);
            if (bl > max_prime_bits || bl > 64) return false;
            u64 v = (u64)mpz_to_u128(cur.v);
            add_fac(v);
            continue;
        }
        Mpz d, q;
        rho_split_mpz(d.v, cur.v);
        if (mpz_cmp_ui(d.v, 1) <= 0 || mpz_cmp(d.v, cur.v) >= 0) return false;
        mpz_divexact(q.v, cur.v, d.v);
        stack.push_back(std::move(d));
        stack.push_back(std::move(q));
    }
    return true;
}

// ---------------- SS128Ctx & Full Lift Engine ----------------
struct OneMissKey {
    u8 kind; // 0 = "one", 1 = "anti"
    u32 p;
    u32 r;
    bool operator==(const OneMissKey &o) const {
        return kind == o.kind && p == o.p && r == o.r;
    }
};
struct OneMissKeyHash {
    size_t operator()(const OneMissKey &k) const {
        return std::hash<u64>{}(((u64)k.kind << 60) | ((u64)k.p << 32) | k.r);
    }
};
struct OneMissVal {
    u128 base;
    u128 coeff;
};

static inline u128 add_mod_N(u128 a, u128 b) {
    u128 s = (a % N_U128) + (b % N_U128);
    return (s >= N_U128) ? (s - N_U128) : s;
}
static inline u128 sub_mod_N(u128 a, u128 b) {
    a %= N_U128;
    b %= N_U128;
    return (a >= b) ? (a - b) : (N_U128 - (b - a));
}
static u128 mul_mod_N(u128 a, u128 b) {
    a %= N_U128;
    b %= N_U128;
    u128 res = 0;
    while (b > 0) {
        if (b & 1) res = add_mod_N(res, a);
        b >>= 1;
        if (b > 0) a = add_mod_N(a, a);
    }
    return res;
}
static u128 inv_mod_N(u128 a) {
    a %= N_U128;
    if (a == 0) return 0;
    Mpz ma, mn, minv;
    u128_to_mpz(ma.v, a);
    u128_to_mpz(mn.v, N_U128);
    mpz_invert(minv.v, ma.v, mn.v);
    return mpz_to_u128(minv.v);
}

struct SS128Ctx {
    std::unordered_map<u64, u128> logs; // key = (u64(p) << 32) | u32(r)
    Mpz fb_prod;
    u128 log_g;
    bool has_log_g;

    SS128Ctx(u32 n_entries, const u32 *primes, const u32 *roots,
             const u64 *lv_lo, const u64 *lv_hi, u128 lg, bool has_lg)
        : fb_prod(1UL), log_g(lg % N_U128), has_log_g(has_lg && (lg % N_U128) != 0) {
        logs.reserve((size_t)n_entries * 2u + 16u);
        std::vector<u32> distinct_ps;
        distinct_ps.reserve(n_entries);
        for (u32 i = 0; i < n_entries; i++) {
            u32 p = primes[i];
            u32 r = roots[i];
            u64 key = ((u64)p << 32) | (u64)r;
            u128 lv = (((u128)lv_hi[i] << 64) | lv_lo[i]) % N_U128;
            logs[key] = lv;
            if (p > 2) distinct_ps.push_back(p);
        }
        if (!distinct_ps.empty()) {
            std::sort(distinct_ps.begin(), distinct_ps.end());
            distinct_ps.erase(std::unique(distinct_ps.begin(), distinct_ps.end()), distinct_ps.end());
            std::vector<std::vector<Mpz>> tree(1);
            tree[0].reserve(distinct_ps.size());
            for (u32 p : distinct_ps) tree[0].emplace_back((unsigned long)p);
            build_product_tree_mpz(tree);
            mpz_set(fb_prod.v, tree.back()[0].v);
        }
    }
};

struct SplitMix64 {
    u64 state;
    explicit SplitMix64(u64 s) : state(s) {}
    u64 next() {
        u64 z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    u128 randrange_N() {
        u128 r = ((u128)next() << 64) | next();
        r %= (N_U128 - 1);
        return r + 1;
    }
};

static void t2_compress_batch_mont(size_t count, const Fp2 *zs_m, u128 *out_c, u8 *out_ok) {
    std::vector<size_t> nz_idx;
    std::vector<u128> prefs;
    nz_idx.reserve(count);
    prefs.reserve(count);
    u128 acc = MONT_ONE;
    for (size_t i = 0; i < count; i++) {
        out_ok[i] = 0;
        out_c[i] = 0;
        u128 v = zs_m[i].c1;
        if (v == 0) continue;
        nz_idx.push_back(i);
        prefs.push_back(acc);
        acc = mont_mul(acc, v);
    }
    if (nz_idx.empty()) return;
    u128 inv = mont_inv(acc);
    for (size_t k = nz_idx.size(); k-- > 0;) {
        size_t idx = nz_idx[k];
        u128 u = zs_m[idx].c0;
        u128 v = zs_m[idx].c1;
        u128 vi = mont_mul(inv, prefs[k]);
        inv = mont_mul(inv, v);
        u128 c_m = mont_mul(fp_add(u, MONT_ONE), vi);
        out_c[idx] = from_mont(c_m);
        out_ok[idx] = 1;
    }
}

static int lift_log_from_table_c(
    SS128Ctx *ctx,
    const Fp2 &z_std,
    const Fp2 &gt_std,
    u32 max_prime_bits,
    u32 max_trials,
    u64 seed,
    u32 batch_size,
    bool use_log_g,
    u128 &out_a,
    u128 &out_b
) {
    if (!ctx || batch_size == 0) return -1;
    const bool have_lg = use_log_g && ctx->has_log_g;
    const u32 one_miss_bits = (max_prime_bits >= 28u) ? 32u : (max_prime_bits + 4u);

    SplitMix64 rng(seed ? seed : 0x517cc1b727220a95ULL);
    u128 e_cur = rng.randrange_N();

    Fp2 z_m = {to_mont(z_std.c0), to_mont(z_std.c1)};
    Fp2 gt_m = {to_mont(gt_std.c0), to_mont(gt_std.c1)};
    Fp2 cand = fp2_mul_m(z_m, fp2_pow_m(gt_m, e_cur));

    std::unordered_map<OneMissKey, OneMissVal, OneMissKeyHash> one_miss;
    one_miss.reserve(256);

    struct CandInfo {
        u128 e_val;
        s128 a, b;
        u256 nrm;
    };
    std::vector<Fp2> b_zs(batch_size);
    std::vector<u128> b_es(batch_size);
    std::vector<u128> cs(batch_size);
    std::vector<u8> ok(batch_size);
    std::vector<CandInfo> b_cands;
    b_cands.reserve(batch_size * 4);
    std::vector<Mpz> b_norms;
    std::vector<PrimeFac> facs;

    auto lookup_log = [&](u32 p, u32 r, u128 &lv) -> bool {
        u64 key = ((u64)p << 32) | (u64)r;
        auto it = ctx->logs.find(key);
        if (it == ctx->logs.end()) return false;
        lv = it->second;
        return true;
    };

    u32 checked = 0;
    while (checked < max_trials) {
        u32 lim = std::min(batch_size, max_trials - checked);
        for (u32 i = 0; i < lim; i++) {
            checked++;
            b_zs[i] = cand;
            b_es[i] = e_cur;
            cand = fp2_mul_m(cand, gt_m);
            e_cur++;
            if (e_cur >= N_U128) e_cur -= N_U128;
        }
        t2_compress_batch_mont(lim, b_zs.data(), cs.data(), ok.data());

        b_cands.clear();
        b_norms.clear();

        for (u32 i = 0; i < lim; i++) {
            if (!ok[i]) continue;
            GaussVec v, u;
            gauss_lift_t2_basis_c(cs[i], v, u);
            GaussVec vecs[4] = {
                v, u,
                {add_s128(u.a, v.a), add_s128(u.b, v.b)},
                {sub_s128(u.a, v.a), sub_s128(u.b, v.b)}
            };
            for (const auto &gv : vecs) {
                s128 a0 = gv.a, b0 = gv.b;
                if (a0.is_zero() && b0.is_zero()) continue;
                u128 g_ab = gcd128(a0.mag, b0.mag);
                if (g_ab > 1) {
                    a0.mag /= g_ab;
                    b0.mag /= g_ab;
                }
                u256 nrm = add_u256(sqr_u128_to_u256(a0.mag), sqr_u128_to_u256(b0.mag));
                if ((nrm.w[0] | nrm.w[1] | nrm.w[2] | nrm.w[3]) == 0) continue;

                u256 n_odd = nrm;
                while (n_odd.w[0] == 0) {
                    n_odd.w[0] = n_odd.w[1];
                    n_odd.w[1] = n_odd.w[2];
                    n_odd.w[2] = n_odd.w[3];
                    n_odd.w[3] = 0;
                }
                int tz = __builtin_ctzll(n_odd.w[0]);
                if (tz > 0) {
                    n_odd.w[0] = (n_odd.w[0] >> tz) | (n_odd.w[1] << (64 - tz));
                    n_odd.w[1] = (n_odd.w[1] >> tz) | (n_odd.w[2] << (64 - tz));
                    n_odd.w[2] = (n_odd.w[2] >> tz) | (n_odd.w[3] << (64 - tz));
                    n_odd.w[3] >>= tz;
                }

                b_cands.push_back({b_es[i], a0, b0, nrm});
                b_norms.emplace_back();
                u256_to_mpz(b_norms.back().v, n_odd);
            }
        }

        batch_strip_product_mpz(b_norms, ctx->fb_prod.v, 64);

        for (size_t idx = 0; idx < b_cands.size(); idx++) {
            const auto &ci = b_cands[idx];
            const mpz_t &cof = b_norms[idx].v;
            bool cof_is_one = (mpz_cmp_ui(cof, 1) == 0);
            Mpz nrm_mpz, rem_mpz;
            u256_to_mpz(nrm_mpz.v, ci.nrm);

            if (cof_is_one) {
                if (!factor_if_smooth_mpz(nrm_mpz.v, max_prime_bits, facs)) continue;
            } else if (have_lg && mpz_sizeinbase(cof, 2) <= one_miss_bits &&
                       mpz_fits_ulong_p(cof) && ((mpz_get_ui(cof) & 3ULL) == 1ULL) &&
                       is_prime_u64((u64)mpz_get_ui(cof))) {
                u64 extra_p = (u64)mpz_get_ui(cof);
                mpz_divexact(rem_mpz.v, nrm_mpz.v, cof);
                if (!factor_if_smooth_mpz(rem_mpz.v, max_prime_bits, facs)) continue;
                bool found_ep = false;
                for (auto &f : facs) {
                    if (f.p == extra_p) {
                        f.e++;
                        found_ep = true;
                        break;
                    }
                }
                if (!found_ep) facs.push_back({extra_p, 1});
            } else {
                continue;
            }

            bool bad_inert = false;
            u128 known_sum = 0;
            struct UnkEntry {
                OneMissKey key;
                u128 coeff;
            };
            std::vector<UnkEntry> unknown;

            auto add_unk = [&](const OneMissKey &k, i64 delta) {
                u128 d_mod = (delta >= 0) ? ((u128)delta % N_U128) : (N_U128 - ((u128)(-delta) % N_U128));
                for (auto &u : unknown) {
                    if (u.key == k) {
                        u.coeff = add_mod_N(u.coeff, d_mod);
                        return;
                    }
                }
                unknown.push_back({k, d_mod});
            };

            for (const auto &f : facs) {
                u64 p = f.p;
                u32 mult = f.e;
                if (p == 2) continue; // (1+i)/(1-i) contributes mult*(lv1 - lv1) == 0
                if ((p & 3ULL) == 3ULL) {
                    if ((ci.a.mag % p) == 0 && (ci.b.mag % p) == 0) continue;
                    bad_inert = true;
                    break;
                }
                if (p >= (1ULL << 32)) {
                    bad_inert = true;
                    break;
                }
                u32 p32 = (u32)p;
                u32 bm = (u32)(ci.b.mag % p32);
                u32 r_root = 0;
                if (bm == 0) {
                    r_root = p32;
                } else {
                    u32 b_abs_inv = (u32)pow_mod64(bm, p32 - 2, p32);
                    u32 am = (u32)(ci.a.mag % p32);
                    u64 num = (ci.a.neg == ci.b.neg) ? am : (am ? (p32 - am) : 0);
                    r_root = (u32)((num * b_abs_inv) % p32);
                }
                u32 r_conj = (r_root == p32) ? p32 : ((p32 - r_root) % p32);

                u128 lv1 = 0, lv2 = 0;
                bool has1 = lookup_log(p32, r_root, lv1);
                bool has2 = lookup_log(p32, r_conj, lv2);
                if (has1) known_sum = add_mod_N(known_sum, mul_mod_N(mult, lv1));
                if (has2) known_sum = sub_mod_N(known_sum, mul_mod_N(mult, lv2));
                if (!has1 && !has2) {
                    if (r_root == r_conj) continue;
                    if (r_root <= r_conj) add_unk({1, p32, r_root}, (i64)mult);
                    else add_unk({1, p32, r_conj}, -(i64)mult);
                } else if (!has1) {
                    add_unk({0, p32, r_root}, (i64)mult);
                } else if (!has2) {
                    add_unk({0, p32, r_conj}, -(i64)mult);
                }
            }
            if (bad_inert) continue;

            size_t write_i = 0;
            for (size_t ui = 0; ui < unknown.size(); ui++) {
                if (unknown[ui].coeff != 0) unknown[write_i++] = unknown[ui];
            }
            unknown.resize(write_i);

            if (unknown.empty()) {
                if (have_lg) {
                    out_a = sub_mod_N(known_sum, mul_mod_N(ci.e_val, ctx->log_g));
                    out_b = 0;
                    return 1;
                }
                if ((ci.e_val + 1) % N_U128 == 0 && z_std.c0 == gt_std.c0 && z_std.c1 == gt_std.c1) {
                    continue;
                }
                out_a = known_sum;
                out_b = ci.e_val;
                return 2;
            }
            if (unknown.size() == 1 && have_lg) {
                const auto &uk = unknown[0];
                if ((32u - (u32)__builtin_clz(uk.key.p)) <= one_miss_bits) {
                    u128 eff_base = sub_mod_N(known_sum, mul_mod_N(ci.e_val, ctx->log_g));
                    auto it = one_miss.find(uk.key);
                    if (it == one_miss.end()) {
                        one_miss[uk.key] = {eff_base, uk.coeff};
                    } else {
                        u128 dc = sub_mod_N(it->second.coeff, uk.coeff);
                        if (dc != 0) {
                            u128 log_q = mul_mod_N(sub_mod_N(eff_base, it->second.base), inv_mod_N(dc));
                            u128 log_z = add_mod_N(it->second.base, mul_mod_N(it->second.coeff, log_q));
                            out_a = log_z;
                            out_b = 0;
                            return 1;
                        }
                    }
                }
            }
        }
    }
    return 0;
}

} // namespace ss128_fast

// ---------------- C ABI Exports ----------------
extern "C" {

void ss128_tate_pairing(
    uint64_t px_lo, uint64_t px_hi,
    uint64_t py_lo, uint64_t py_hi,
    uint64_t gx_lo, uint64_t gx_hi,
    uint64_t gy_lo, uint64_t gy_hi,
    uint64_t *out_r_lo, uint64_t *out_r_hi,
    uint64_t *out_i_lo, uint64_t *out_i_hi
) {
    using namespace ss128_fast;
    u128 px = ((u128)px_hi << 64) | px_lo;
    u128 py = ((u128)py_hi << 64) | py_lo;
    u128 gx = ((u128)gx_hi << 64) | gx_lo;
    u128 gy = ((u128)gy_hi << 64) | gy_lo;
    Fp2 r = tate_pairing_std(px, py, gx, gy);
    *out_r_lo = (u64)r.c0;
    *out_r_hi = (u64)(r.c0 >> 64);
    *out_i_lo = (u64)r.c1;
    *out_i_hi = (u64)(r.c1 >> 64);
}

void ss128_t2_compress_batch(
    size_t count,
    const uint64_t *u_lo, const uint64_t *u_hi,
    const uint64_t *v_lo, const uint64_t *v_hi,
    uint64_t *out_lo, uint64_t *out_hi,
    uint8_t *out_ok
) {
    using namespace ss128_fast;
    std::vector<Fp2> zs_m(count);
    for (size_t i = 0; i < count; i++) {
        u128 u = ((u128)u_hi[i] << 64) | u_lo[i];
        u128 v = ((u128)v_hi[i] << 64) | v_lo[i];
        zs_m[i] = {to_mont(u), to_mont(v)};
    }
    std::vector<u128> cs(count);
    t2_compress_batch_mont(count, zs_m.data(), cs.data(), out_ok);
    for (size_t i = 0; i < count; i++) {
        out_lo[i] = (u64)cs[i];
        out_hi[i] = (u64)(cs[i] >> 64);
    }
}

void ss128_gauss_lift_batch(
    size_t count,
    const uint64_t *c_lo, const uint64_t *c_hi,
    uint64_t *va_mag_lo, uint64_t *va_mag_hi, uint8_t *va_neg,
    uint64_t *vb_mag_lo, uint64_t *vb_mag_hi, uint8_t *vb_neg,
    uint64_t *ua_mag_lo, uint64_t *ua_mag_hi, uint8_t *ua_neg,
    uint64_t *ub_mag_lo, uint64_t *ub_mag_hi, uint8_t *ub_neg
) {
    using namespace ss128_fast;
    for (size_t i = 0; i < count; i++) {
        u128 c = ((u128)c_hi[i] << 64) | c_lo[i];
        GaussVec v, u;
        gauss_lift_t2_basis_c(c, v, u);
        va_mag_lo[i] = (u64)v.a.mag; va_mag_hi[i] = (u64)(v.a.mag >> 64); va_neg[i] = v.a.neg ? 1 : 0;
        vb_mag_lo[i] = (u64)v.b.mag; vb_mag_hi[i] = (u64)(v.b.mag >> 64); vb_neg[i] = v.b.neg ? 1 : 0;
        ua_mag_lo[i] = (u64)u.a.mag; ua_mag_hi[i] = (u64)(u.a.mag >> 64); ua_neg[i] = u.a.neg ? 1 : 0;
        ub_mag_lo[i] = (u64)u.b.mag; ub_mag_hi[i] = (u64)(u.b.mag >> 64); ub_neg[i] = u.b.neg ? 1 : 0;
    }
}

void *ss128_ctx_create(
    uint32_t n_entries,
    const uint32_t *primes,
    const uint32_t *roots,
    const uint64_t *lv_lo,
    const uint64_t *lv_hi,
    uint64_t log_g_lo,
    uint64_t log_g_hi
) {
    using namespace ss128_fast;
    if (n_entries > 0 && (!primes || !roots || !lv_lo || !lv_hi)) {
        return nullptr;
    }
    u128 lg = ((u128)log_g_hi << 64) | log_g_lo;
    return new SS128Ctx(n_entries, primes, roots, lv_lo, lv_hi, lg, lg != 0);
}

void ss128_ctx_set_log_g(void *handle, uint64_t log_g_lo, uint64_t log_g_hi) {
    using namespace ss128_fast;
    if (!handle) {
        return;
    }
    auto *ctx = static_cast<SS128Ctx *>(handle);
    u128 lg = (((u128)log_g_hi << 64) | log_g_lo) % N_U128;
    ctx->log_g = lg;
    ctx->has_log_g = (lg != 0);
}

void ss128_ctx_free(void *handle) {
    delete static_cast<ss128_fast::SS128Ctx *>(handle);
}

void ss128_batch_strip_product(
    void *handle,
    size_t count,
    const uint64_t *n_w0, const uint64_t *n_w1,
    const uint64_t *n_w2, const uint64_t *n_w3,
    uint32_t odd_exp,
    uint64_t *out_w0, uint64_t *out_w1,
    uint64_t *out_w2, uint64_t *out_w3
) {
    using namespace ss128_fast;
    if (!handle || count == 0 || !n_w0 || !n_w1 || !n_w2 || !n_w3 ||
        !out_w0 || !out_w1 || !out_w2 || !out_w3) {
        return;
    }
    auto *ctx = static_cast<SS128Ctx *>(handle);
    std::vector<Mpz> norms(count);
    for (size_t i = 0; i < count; i++) {
        u256 nw = {{n_w0[i], n_w1[i], n_w2[i], n_w3[i]}};
        u256_to_mpz(norms[i].v, nw);
    }
    batch_strip_product_mpz(norms, ctx->fb_prod.v, odd_exp);
    for (size_t i = 0; i < count; i++) {
        u256 nw;
        mpz_to_u256(nw, norms[i].v);
        out_w0[i] = nw.w[0];
        out_w1[i] = nw.w[1];
        out_w2[i] = nw.w[2];
        out_w3[i] = nw.w[3];
    }
}

int ss128_lift_log(
    void *handle,
    uint64_t z0_lo, uint64_t z0_hi, uint64_t z1_lo, uint64_t z1_hi,
    uint64_t gt0_lo, uint64_t gt0_hi, uint64_t gt1_lo, uint64_t gt1_hi,
    uint32_t max_prime_bits,
    uint32_t max_trials,
    uint64_t seed,
    uint32_t batch_size,
    int use_log_g,
    uint64_t *out_a_lo, uint64_t *out_a_hi,
    uint64_t *out_b_lo, uint64_t *out_b_hi
) {
    using namespace ss128_fast;
    if (!handle || !out_a_lo || !out_a_hi || !out_b_lo || !out_b_hi || batch_size == 0) {
        return -1;
    }
    auto *ctx = static_cast<SS128Ctx *>(handle);
    Fp2 z = {((u128)z0_hi << 64) | z0_lo, ((u128)z1_hi << 64) | z1_lo};
    Fp2 gt = {((u128)gt0_hi << 64) | gt0_lo, ((u128)gt1_hi << 64) | gt1_lo};
    u128 a = 0, b = 0;
    int rc = lift_log_from_table_c(ctx, z, gt, max_prime_bits, max_trials, seed, batch_size, use_log_g != 0, a, b);
    *out_a_lo = (u64)a;
    *out_a_hi = (u64)(a >> 64);
    *out_b_lo = (u64)b;
    *out_b_hi = (u64)(b >> 64);
    return rc;
}

} // extern "C"

#ifdef SS128_FAST_MAIN
#include <cassert>

int main() {
    using namespace ss128_fast;
    printf("=== ss128_fast C++20/GMP Unit Tests ===\n");

    for (u64 x = 1; x < 1000; x += 17) {
        u128 xv = ((u128)x << 64) | (x * 0x9e3779b97f4a7c15ULL);
        xv %= P_U128;
        u128 xm = to_mont(xv);
        assert(from_mont(xm) == xv);
        u128 inv_m = mont_inv(xm);
        assert(from_mont(mont_mul(xm, inv_m)) == 1);
    }
    printf("[PASS] 1. 128-bit CIOS Montgomery arithmetic & inverse verified\n");

    u128 gx = ((u128)GX_HI << 64) | GX_LO;
    u128 gy = ((u128)GY_HI << 64) | GY_LO;
    Fp2 gt = tate_pairing_std(gx, gy, gx, gy);
    assert(!(gt.c0 == 1 && gt.c1 == 0));
    Fp2 gt_m = {to_mont(gt.c0), to_mont(gt.c1)};
    Fp2 gt_pow_n = fp2_pow_m(gt_m, N_U128);
    assert(from_mont(gt_pow_n.c0) == 1 && from_mont(gt_pow_n.c1) == 0);
    printf("[PASS] 2. Tate pairing e_N(G, phi(G))^N == 1 verified\n");

    const size_t B = 64;
    std::vector<u64> u_lo(B), u_hi(B), v_lo(B), v_hi(B), c_lo(B), c_hi(B);
    std::vector<u8> ok(B);
    Fp2 cur_m = gt_m;
    for (size_t i = 0; i < B; i++) {
        u128 u = from_mont(cur_m.c0), v = from_mont(cur_m.c1);
        u_lo[i] = (u64)u; u_hi[i] = (u64)(u >> 64);
        v_lo[i] = (u64)v; v_hi[i] = (u64)(v >> 64);
        cur_m = fp2_mul_m(cur_m, gt_m);
    }
    ss128_t2_compress_batch(B, u_lo.data(), u_hi.data(), v_lo.data(), v_hi.data(), c_lo.data(), c_hi.data(), ok.data());
    for (size_t i = 0; i < B; i++) {
        assert(ok[i] == 1);
        u128 c = ((u128)c_hi[i] << 64) | c_lo[i];
        GaussVec gv, gu;
        gauss_lift_t2_basis_c(c, gv, gu);
        assert(!(gv.a.is_zero() && gv.b.is_zero()));
        u128 am = gv.a.mag % P_U128;
        if (gv.a.neg && am) am = P_U128 - am;
        u128 bm = gv.b.mag % P_U128;
        if (gv.b.neg && bm) bm = P_U128 - bm;
        u128 bc = from_mont(mont_mul(to_mont(bm), to_mont(c)));
        assert(am == bc);
        if (i == 0) {
            GaussVec ev, eu;
            gauss_lift_t2_basis_c(1, ev, eu);
            assert(ev.a.mag == 1 && !ev.a.neg && ev.b.mag == 1 && !ev.b.neg);
        }
    }
    printf("[PASS] 3. Batch t2_compress & 2D Gauss Z[i] lift (incl. c=1 edge) verified\n");

    u32 ps[6] = {2, 3, 5, 7, 11, 13};
    u32 rs[6] = {1, 0, 2, 0, 0, 5};
    u64 l0[6] = {11, 22, 33, 44, 55, 66}, l1[6] = {0, 0, 0, 0, 0, 0};
    void *ctx = ss128_ctx_create(6, ps, rs, l0, l1, 12345, 0);
    u64 nw0[5] = {0ULL, 1ULL, 2ULL * 3 * 5 * 5, 5ULL * 17, 13ULL * 13 * 29 * 31};
    u64 z0[5] = {0, 0, 0, 0, 0};
    u64 ow0[5], ow1[5], ow2[5], ow3[5];
    ss128_batch_strip_product(ctx, 5, nw0, z0, z0, z0, 64, ow0, ow1, ow2, ow3);
    assert(ow0[0] == 0 && ow0[1] == 1 && ow0[2] == 2 && ow0[3] == 17 && ow0[4] == 29ULL * 31);
    u64 all_small[2] = {0ULL, 1ULL};
    ss128_batch_strip_product(ctx, 2, all_small, z0, z0, z0, 64, ow0, ow1, ow2, ow3);
    assert(ow0[0] == 0 && ow0[1] == 1);
    ss128_ctx_free(ctx);
    printf("[PASS] 4. SS128FB1 GMP remainder-tree stripping (incl. 0/1 zero-input guards) verified\n");

    return 0;
}
#endif
