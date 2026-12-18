#pragma once

#include "fp184.hpp"

namespace bls12_184 {

// -----------------------------------------------------------------------------
// Fp2 = Fp[i] / (i^2 + 1)  (Montgomery Domain)
// -----------------------------------------------------------------------------

inline Fp2 fp2_zero() { return Fp2{fp_zero(), fp_zero()}; }

inline Fp2 fp2_one(const CurveParams& ctx) { return Fp2{ctx.one_mont, fp_zero()}; }

inline bool fp2_is_zero(const Fp2& a) {
    return fp_is_zero(a.c0) && fp_is_zero(a.c1);
}

inline bool fp2_eq(const Fp2& a, const Fp2& b) {
    return fp_eq(a.c0, b.c0) && fp_eq(a.c1, b.c1);
}

inline Fp2 fp2_add(const CurveParams& ctx, const Fp2& a, const Fp2& b) {
    return Fp2{fp_add(ctx, a.c0, b.c0), fp_add(ctx, a.c1, b.c1)};
}

inline Fp2 fp2_sub(const CurveParams& ctx, const Fp2& a, const Fp2& b) {
    return Fp2{fp_sub(ctx, a.c0, b.c0), fp_sub(ctx, a.c1, b.c1)};
}

inline Fp2 fp2_neg(const CurveParams& ctx, const Fp2& a) {
    return Fp2{fp_neg(ctx, a.c0), fp_neg(ctx, a.c1)};
}

inline Fp2 fp2_dbl(const CurveParams& ctx, const Fp2& a) {
    return Fp2{fp_dbl(ctx, a.c0), fp_dbl(ctx, a.c1)};
}

inline Fp2 fp2_conj(const CurveParams& ctx, const Fp2& a) {
    return Fp2{a.c0, fp_neg(ctx, a.c1)};
}

inline Fp2 fp2_mul(const CurveParams& ctx, const Fp2& a, const Fp2& b) {
    Fp aa = fp_mul(ctx, a.c0, b.c0);
    Fp bb = fp_mul(ctx, a.c1, b.c1);
    Fp a01 = fp_add(ctx, a.c0, a.c1);
    Fp b01 = fp_add(ctx, b.c0, b.c1);
    Fp c0 = fp_sub(ctx, aa, bb);
    Fp c1 = fp_sub(ctx, fp_mul(ctx, a01, b01), fp_add(ctx, aa, bb));
    return Fp2{c0, c1};
}

inline Fp2 fp2_sqr(const CurveParams& ctx, const Fp2& a) {
    Fp t0 = fp_sub(ctx, a.c0, a.c1);
    Fp t1 = fp_add(ctx, a.c0, a.c1);
    Fp c0 = fp_mul(ctx, t0, t1);
    Fp c1 = fp_dbl(ctx, fp_mul(ctx, a.c0, a.c1));
    return Fp2{c0, c1};
}

// Multiply by non-residue xi (fast 0-mul path when xi = 2 + i)
inline Fp2 fp2_mul_xi(const CurveParams& ctx, const Fp2& a) {
    if (ctx.xi_is_2_plus_i) {
        Fp a0_2 = fp_dbl(ctx, a.c0);
        Fp a1_2 = fp_dbl(ctx, a.c1);
        return Fp2{fp_sub(ctx, a0_2, a.c1), fp_add(ctx, a.c0, a1_2)};
    }
    return fp2_mul(ctx, a, ctx.xi);
}

inline Fp2 fp2_inv(const CurveParams& ctx, const Fp2& a) {
    if (fp2_is_zero(a)) return fp2_zero();
    Fp norm = fp_add(ctx, fp_sqr(ctx, a.c0), fp_sqr(ctx, a.c1));
    Fp ninv = fp_inv(ctx, norm);
    return Fp2{fp_mul(ctx, a.c0, ninv), fp_neg(ctx, fp_mul(ctx, a.c1, ninv))};
}

inline Fp2 fp2_pow(const CurveParams& ctx, const Fp2& a, const uint64_t* exp, size_t nlimbs) {
    Fp2 res = fp2_one(ctx);
    Fp2 base = a;
    for (size_t l = 0; l < nlimbs; ++l) {
        uint64_t w = exp[l];
        if (l + 1 < nlimbs) {
            for (int bit = 0; bit < 64; ++bit) {
                if (w & 1ULL) res = fp2_mul(ctx, res, base);
                base = fp2_sqr(ctx, base);
                w >>= 1;
            }
        } else {
            while (w != 0ULL) {
                if (w & 1ULL) res = fp2_mul(ctx, res, base);
                w >>= 1;
                if (w != 0ULL) base = fp2_sqr(ctx, base);
            }
        }
    }
    return res;
}

inline Fp2 fp2_pow_u64(const CurveParams& ctx, const Fp2& a, uint64_t e) {
    return fp2_pow(ctx, a, &e, 1);
}

inline Fp2 fp2_to_mont(const CurveParams& ctx, const Fp2& a) {
    return Fp2{fp_to_mont(ctx, a.c0), fp_to_mont(ctx, a.c1)};
}

inline Fp2 fp2_from_mont(const CurveParams& ctx, const Fp2& a) {
    return Fp2{fp_from_mont(ctx, a.c0), fp_from_mont(ctx, a.c1)};
}

// -----------------------------------------------------------------------------
// Fp6 = Fp2[v] / (v^3 - xi)  (Montgomery Domain)
// -----------------------------------------------------------------------------

struct Fp6 {
    Fp2 c0;
    Fp2 c1;
    Fp2 c2;
};

inline Fp6 fp6_zero() { return Fp6{fp2_zero(), fp2_zero(), fp2_zero()}; }

inline Fp6 fp6_one(const CurveParams& ctx) {
    return Fp6{fp2_one(ctx), fp2_zero(), fp2_zero()};
}

inline bool fp6_is_zero(const Fp6& a) {
    return fp2_is_zero(a.c0) && fp2_is_zero(a.c1) && fp2_is_zero(a.c2);
}

inline bool fp6_eq(const Fp6& a, const Fp6& b) {
    return fp2_eq(a.c0, b.c0) && fp2_eq(a.c1, b.c1) && fp2_eq(a.c2, b.c2);
}

inline Fp6 fp6_add(const CurveParams& ctx, const Fp6& a, const Fp6& b) {
    return Fp6{fp2_add(ctx, a.c0, b.c0), fp2_add(ctx, a.c1, b.c1), fp2_add(ctx, a.c2, b.c2)};
}

inline Fp6 fp6_sub(const CurveParams& ctx, const Fp6& a, const Fp6& b) {
    return Fp6{fp2_sub(ctx, a.c0, b.c0), fp2_sub(ctx, a.c1, b.c1), fp2_sub(ctx, a.c2, b.c2)};
}

inline Fp6 fp6_neg(const CurveParams& ctx, const Fp6& a) {
    return Fp6{fp2_neg(ctx, a.c0), fp2_neg(ctx, a.c1), fp2_neg(ctx, a.c2)};
}

inline Fp6 fp6_dbl(const CurveParams& ctx, const Fp6& a) {
    return Fp6{fp2_dbl(ctx, a.c0), fp2_dbl(ctx, a.c1), fp2_dbl(ctx, a.c2)};
}

inline Fp6 fp6_mul_v(const CurveParams& ctx, const Fp6& a) {
    return Fp6{fp2_mul_xi(ctx, a.c2), a.c0, a.c1};
}

inline Fp6 fp6_mul(const CurveParams& ctx, const Fp6& a, const Fp6& b) {
    Fp2 v0 = fp2_mul(ctx, a.c0, b.c0);
    Fp2 v1 = fp2_mul(ctx, a.c1, b.c1);
    Fp2 v2 = fp2_mul(ctx, a.c2, b.c2);

    Fp2 t01 = fp2_sub(ctx, fp2_mul(ctx, fp2_add(ctx, a.c0, a.c1), fp2_add(ctx, b.c0, b.c1)),
                      fp2_add(ctx, v0, v1));
    Fp2 t02 = fp2_sub(ctx, fp2_mul(ctx, fp2_add(ctx, a.c0, a.c2), fp2_add(ctx, b.c0, b.c2)),
                      fp2_add(ctx, v0, v2));
    Fp2 t12 = fp2_sub(ctx, fp2_mul(ctx, fp2_add(ctx, a.c1, a.c2), fp2_add(ctx, b.c1, b.c2)),
                      fp2_add(ctx, v1, v2));

    Fp2 c0 = fp2_add(ctx, v0, fp2_mul_xi(ctx, t12));
    Fp2 c1 = fp2_add(ctx, t01, fp2_mul_xi(ctx, v2));
    Fp2 c2 = fp2_add(ctx, t02, v1);
    return Fp6{c0, c1, c2};
}

// Chung-Hasan SQR2: 3 Fp2 sqrs + 2 Fp2 muls
inline Fp6 fp6_sqr(const CurveParams& ctx, const Fp6& a) {
    Fp2 s0 = fp2_sqr(ctx, a.c0);
    Fp2 ab = fp2_mul(ctx, a.c0, a.c1);
    Fp2 s1 = fp2_dbl(ctx, ab);
    Fp2 s2 = fp2_sqr(ctx, fp2_add(ctx, fp2_sub(ctx, a.c0, a.c1), a.c2));
    Fp2 bc = fp2_mul(ctx, a.c1, a.c2);
    Fp2 s3 = fp2_dbl(ctx, bc);
    Fp2 s4 = fp2_sqr(ctx, a.c2);

    Fp2 c0 = fp2_add(ctx, s0, fp2_mul_xi(ctx, s3));
    Fp2 c1 = fp2_add(ctx, s1, fp2_mul_xi(ctx, s4));
    Fp2 c2 = fp2_sub(ctx, fp2_add(ctx, fp2_add(ctx, s1, s2), s3), fp2_add(ctx, s0, s4));
    return Fp6{c0, c1, c2};
}

inline Fp6 fp6_inv(const CurveParams& ctx, const Fp6& a) {
    if (fp6_is_zero(a)) return fp6_zero();
    Fp2 t0 = fp2_sub(ctx, fp2_sqr(ctx, a.c0), fp2_mul_xi(ctx, fp2_mul(ctx, a.c1, a.c2)));
    Fp2 t1 = fp2_sub(ctx, fp2_mul_xi(ctx, fp2_sqr(ctx, a.c2)), fp2_mul(ctx, a.c0, a.c1));
    Fp2 t2 = fp2_sub(ctx, fp2_sqr(ctx, a.c1), fp2_mul(ctx, a.c0, a.c2));

    Fp2 norm = fp2_add(ctx, fp2_mul(ctx, a.c0, t0),
                       fp2_mul_xi(ctx, fp2_add(ctx, fp2_mul(ctx, a.c2, t1),
                                               fp2_mul(ctx, a.c1, t2))));
    Fp2 ninv = fp2_inv(ctx, norm);
    return Fp6{fp2_mul(ctx, t0, ninv), fp2_mul(ctx, t1, ninv), fp2_mul(ctx, t2, ninv)};
}

inline Fp6 fp6_to_mont(const CurveParams& ctx, const Fp6& a) {
    return Fp6{fp2_to_mont(ctx, a.c0), fp2_to_mont(ctx, a.c1), fp2_to_mont(ctx, a.c2)};
}

inline Fp6 fp6_from_mont(const CurveParams& ctx, const Fp6& a) {
    return Fp6{fp2_from_mont(ctx, a.c0), fp2_from_mont(ctx, a.c1), fp2_from_mont(ctx, a.c2)};
}

// -----------------------------------------------------------------------------
// Fp12 = Fp6[w] / (w^2 - v)  (Montgomery Domain)
// -----------------------------------------------------------------------------

struct Fp12 {
    Fp6 c0;
    Fp6 c1;
};

inline Fp12 fp12_zero() { return Fp12{fp6_zero(), fp6_zero()}; }

inline Fp12 fp12_one(const CurveParams& ctx) {
    return Fp12{fp6_one(ctx), fp6_zero()};
}

inline bool fp12_is_zero(const Fp12& a) {
    return fp6_is_zero(a.c0) && fp6_is_zero(a.c1);
}

inline bool fp12_is_one(const CurveParams& ctx, const Fp12& a) {
    return fp6_eq(a.c0, fp6_one(ctx)) && fp6_is_zero(a.c1);
}

inline bool fp12_eq(const Fp12& a, const Fp12& b) {
    return fp6_eq(a.c0, b.c0) && fp6_eq(a.c1, b.c1);
}

inline Fp12 fp12_add(const CurveParams& ctx, const Fp12& a, const Fp12& b) {
    return Fp12{fp6_add(ctx, a.c0, b.c0), fp6_add(ctx, a.c1, b.c1)};
}

inline Fp12 fp12_sub(const CurveParams& ctx, const Fp12& a, const Fp12& b) {
    return Fp12{fp6_sub(ctx, a.c0, b.c0), fp6_sub(ctx, a.c1, b.c1)};
}

inline Fp12 fp12_neg(const CurveParams& ctx, const Fp12& a) {
    return Fp12{fp6_neg(ctx, a.c0), fp6_neg(ctx, a.c1)};
}

inline Fp12 fp12_dbl(const CurveParams& ctx, const Fp12& a) {
    return Fp12{fp6_dbl(ctx, a.c0), fp6_dbl(ctx, a.c1)};
}

// Fp12/Fp6 conjugation: (c0 + c1 w) -> (c0 - c1 w) = x^{p^6}
inline Fp12 fp12_conj(const CurveParams& ctx, const Fp12& a) {
    return Fp12{a.c0, fp6_neg(ctx, a.c1)};
}

inline Fp12 fp12_mul(const CurveParams& ctx, const Fp12& a, const Fp12& b) {
    Fp6 v0 = fp6_mul(ctx, a.c0, b.c0);
    Fp6 v1 = fp6_mul(ctx, a.c1, b.c1);
    Fp6 c0 = fp6_add(ctx, v0, fp6_mul_v(ctx, v1));
    Fp6 c1 = fp6_sub(ctx, fp6_mul(ctx, fp6_add(ctx, a.c0, a.c1), fp6_add(ctx, b.c0, b.c1)),
                     fp6_add(ctx, v0, v1));
    return Fp12{c0, c1};
}

// Complex squaring in Fp12: 2 Fp6 muls
inline Fp12 fp12_sqr(const CurveParams& ctx, const Fp12& a) {
    Fp6 ab = fp6_mul(ctx, a.c0, a.c1);
    Fp6 t0 = fp6_add(ctx, a.c0, a.c1);
    Fp6 t1 = fp6_add(ctx, a.c0, fp6_mul_v(ctx, a.c1));
    Fp6 c0 = fp6_sub(ctx, fp6_mul(ctx, t0, t1), fp6_add(ctx, ab, fp6_mul_v(ctx, ab)));
    Fp6 c1 = fp6_dbl(ctx, ab);
    return Fp12{c0, c1};
}

inline Fp12 fp12_inv(const CurveParams& ctx, const Fp12& a) {
    if (fp12_is_zero(a)) return fp12_zero();
    Fp6 denom = fp6_sub(ctx, fp6_sqr(ctx, a.c0), fp6_mul_v(ctx, fp6_sqr(ctx, a.c1)));
    Fp6 dinv = fp6_inv(ctx, denom);
    return Fp12{fp6_mul(ctx, a.c0, dinv), fp6_mul(ctx, fp6_neg(ctx, a.c1), dinv)};
}

// Frobenius endomorphism x -> x^p
inline Fp12 fp12_frobenius_1(const CurveParams& ctx, const Fp12& a) {
    Fp2 a0 = fp2_conj(ctx, a.c0.c0);
    Fp2 a1 = fp2_mul(ctx, fp2_conj(ctx, a.c0.c1), ctx.xi_p1_6[1]);
    Fp2 a2 = fp2_mul(ctx, fp2_conj(ctx, a.c0.c2), ctx.xi_p1_6[3]);
    Fp2 b0 = fp2_mul(ctx, fp2_conj(ctx, a.c1.c0), ctx.xi_p1_6[0]);
    Fp2 b1 = fp2_mul(ctx, fp2_conj(ctx, a.c1.c1), ctx.xi_p1_6[2]);
    Fp2 b2 = fp2_mul(ctx, fp2_conj(ctx, a.c1.c2), ctx.xi_p1_6[4]);
    return Fp12{Fp6{a0, a1, a2}, Fp6{b0, b1, b2}};
}

// Frobenius endomorphism x -> x^{p^k} for any integer k >= 0
inline Fp12 fp12_frobenius(const CurveParams& ctx, const Fp12& a, int k) {
    int r = k % 12;
    if (r < 0) r += 12;
    Fp12 cur = a;
    if (r >= 6) {
        cur = fp12_conj(ctx, cur);
        r -= 6;
    }
    for (int i = 0; i < r; ++i) {
        cur = fp12_frobenius_1(ctx, cur);
    }
    return cur;
}

inline Fp12 fp12_pow(const CurveParams& ctx, const Fp12& a, const uint64_t* exp, size_t nlimbs) {
    Fp12 res = fp12_one(ctx);
    Fp12 base = a;
    for (size_t l = 0; l < nlimbs; ++l) {
        uint64_t w = exp[l];
        if (l + 1 < nlimbs) {
            for (int bit = 0; bit < 64; ++bit) {
                if (w & 1ULL) res = fp12_mul(ctx, res, base);
                base = fp12_sqr(ctx, base);
                w >>= 1;
            }
        } else {
            while (w != 0ULL) {
                if (w & 1ULL) res = fp12_mul(ctx, res, base);
                w >>= 1;
                if (w != 0ULL) base = fp12_sqr(ctx, base);
            }
        }
    }
    return res;
}

inline Fp12 fp12_pow_u64(const CurveParams& ctx, const Fp12& a, uint64_t e) {
    return fp12_pow(ctx, a, &e, 1);
}

inline Fp12 fp12_pow_fr(const CurveParams& ctx, const Fp12& a, const Fr& e) {
    return fp12_pow(ctx, a, e.v, 2);
}

inline Fp12 fp12_to_mont(const CurveParams& ctx, const Fp12& a) {
    return Fp12{fp6_to_mont(ctx, a.c0), fp6_to_mont(ctx, a.c1)};
}

inline Fp12 fp12_from_mont(const CurveParams& ctx, const Fp12& a) {
    return Fp12{fp6_from_mont(ctx, a.c0), fp6_from_mont(ctx, a.c1)};
}

inline std::array<Fp, 12> fp12_to_array(const Fp12& a) {
    return {a.c0.c0.c0, a.c0.c0.c1, a.c0.c1.c0, a.c0.c1.c1,
            a.c0.c2.c0, a.c0.c2.c1, a.c1.c0.c0, a.c1.c0.c1,
            a.c1.c1.c0, a.c1.c1.c1, a.c1.c2.c0, a.c1.c2.c1};
}

inline std::array<Fp, 12> fp12_to_canon_array(const CurveParams& ctx, const Fp12& a) {
    Fp12 c = fp12_from_mont(ctx, a);
    return fp12_to_array(c);
}

inline Fp12 fp12_scale_fp(const CurveParams& ctx, const Fp12& a, const Fp& s) {
    return Fp12{
        Fp6{Fp2{fp_mul(ctx, a.c0.c0.c0, s), fp_mul(ctx, a.c0.c0.c1, s)},
            Fp2{fp_mul(ctx, a.c0.c1.c0, s), fp_mul(ctx, a.c0.c1.c1, s)},
            Fp2{fp_mul(ctx, a.c0.c2.c0, s), fp_mul(ctx, a.c0.c2.c1, s)}},
        Fp6{Fp2{fp_mul(ctx, a.c1.c0.c0, s), fp_mul(ctx, a.c1.c0.c1, s)},
            Fp2{fp_mul(ctx, a.c1.c1.c0, s), fp_mul(ctx, a.c1.c1.c1, s)},
            Fp2{fp_mul(ctx, a.c1.c2.c0, s), fp_mul(ctx, a.c1.c2.c1, s)}}};
}

// Lexicographical comparison over the 12 Fp components (expected canonical [0, p))
inline bool fp12_lex_lt(const Fp12& a, const Fp12& b) {
    std::array<Fp, 12> pa = fp12_to_array(a);
    std::array<Fp, 12> pb = fp12_to_array(b);
    for (int i = 0; i < 12; ++i) {
        int c = fp_cmp(pa[i], pb[i]);
        if (c < 0) return true;
        if (c > 0) return false;
    }
    return false;
}

// -----------------------------------------------------------------------------
// G1 Operations on E(Fp): y^2 = x^3 + b  (Montgomery Domain)
// -----------------------------------------------------------------------------

inline G1Point g1_infinity() {
    return G1Point{fp_zero(), fp_zero(), true};
}

inline bool g1_eq(const CurveParams& /*ctx*/, const G1Point& P, const G1Point& Q) {
    if (P.inf || Q.inf) return P.inf && Q.inf;
    return fp_eq(P.x, Q.x) && fp_eq(P.y, Q.y);
}

inline G1Point g1_neg(const CurveParams& ctx, const G1Point& P) {
    if (P.inf) return P;
    return G1Point{P.x, fp_neg(ctx, P.y), false};
}

inline bool g1_is_on_curve(const CurveParams& ctx, const G1Point& P) {
    if (P.inf) return true;
    Fp y2 = fp_sqr(ctx, P.y);
    Fp x3 = fp_mul(ctx, fp_sqr(ctx, P.x), P.x);
    return fp_eq(y2, fp_add(ctx, x3, ctx.b_curve));
}

inline G1Point g1_double(const CurveParams& ctx, const G1Point& P) {
    if (P.inf || fp_is_zero(P.y)) return g1_infinity();
    Fp x2 = fp_sqr(ctx, P.x);
    Fp num = fp_add(ctx, x2, fp_dbl(ctx, x2));  // 3 x^2
    Fp den = fp_dbl(ctx, P.y);                  // 2 y
    Fp lam = fp_mul(ctx, num, fp_inv(ctx, den));
    Fp x3 = fp_sub(ctx, fp_sqr(ctx, lam), fp_dbl(ctx, P.x));
    Fp y3 = fp_sub(ctx, fp_mul(ctx, lam, fp_sub(ctx, P.x, x3)), P.y);
    return G1Point{x3, y3, false};
}

inline G1Point g1_add(const CurveParams& ctx, const G1Point& P, const G1Point& Q) {
    if (P.inf) return Q;
    if (Q.inf) return P;
    if (fp_eq(P.x, Q.x)) {
        if (fp_eq(P.y, Q.y)) {
            return g1_double(ctx, P);
        }
        return g1_infinity();
    }
    Fp lam = fp_mul(ctx, fp_sub(ctx, Q.y, P.y), fp_inv(ctx, fp_sub(ctx, Q.x, P.x)));
    Fp x3 = fp_sub(ctx, fp_sub(ctx, fp_sqr(ctx, lam), P.x), Q.x);
    Fp y3 = fp_sub(ctx, fp_mul(ctx, lam, fp_sub(ctx, P.x, x3)), P.y);
    return G1Point{x3, y3, false};
}

namespace detail {

struct G1Jac {
    Fp X, Y, Z;
    bool inf;
};

inline G1Jac g1_jac_double(const CurveParams& ctx, const G1Jac& P) {
    if (P.inf || fp_is_zero(P.Y)) return G1Jac{fp_zero(), fp_zero(), fp_zero(), true};
    Fp A = fp_sqr(ctx, P.X);
    Fp B = fp_sqr(ctx, P.Y);
    Fp C = fp_sqr(ctx, B);
    Fp X_B = fp_add(ctx, P.X, B);
    Fp D = fp_dbl(ctx, fp_sub(ctx, fp_sqr(ctx, X_B), fp_add(ctx, A, C)));
    Fp E = fp_add(ctx, A, fp_dbl(ctx, A));
    Fp F = fp_sqr(ctx, E);
    Fp X3 = fp_sub(ctx, F, fp_dbl(ctx, D));
    Fp C8 = fp_dbl(ctx, fp_dbl(ctx, fp_dbl(ctx, C)));
    Fp Y3 = fp_sub(ctx, fp_mul(ctx, E, fp_sub(ctx, D, X3)), C8);
    Fp Z3 = fp_dbl(ctx, fp_mul(ctx, P.Y, P.Z));
    return G1Jac{X3, Y3, Z3, false};
}

inline G1Jac g1_jac_add_mixed(const CurveParams& ctx, const G1Jac& P, const G1Point& Q) {
    if (Q.inf) return P;
    if (P.inf) return G1Jac{Q.x, Q.y, ctx.one_mont, false};
    Fp Z1Z1 = fp_sqr(ctx, P.Z);
    Fp U2 = fp_mul(ctx, Q.x, Z1Z1);
    Fp S2 = fp_mul(ctx, Q.y, fp_mul(ctx, P.Z, Z1Z1));
    Fp H = fp_sub(ctx, U2, P.X);
    Fp R = fp_sub(ctx, S2, P.Y);
    if (fp_is_zero(H)) {
        if (fp_is_zero(R)) {
            return g1_jac_double(ctx, P);
        }
        return G1Jac{fp_zero(), fp_zero(), fp_zero(), true};
    }
    Fp HH = fp_sqr(ctx, H);
    Fp HHH = fp_mul(ctx, H, HH);
    Fp V = fp_mul(ctx, P.X, HH);
    Fp X3 = fp_sub(ctx, fp_sub(ctx, fp_sqr(ctx, R), HHH), fp_dbl(ctx, V));
    Fp Y3 = fp_sub(ctx, fp_mul(ctx, R, fp_sub(ctx, V, X3)), fp_mul(ctx, P.Y, HHH));
    Fp Z3 = fp_mul(ctx, P.Z, H);
    return G1Jac{X3, Y3, Z3, false};
}

inline G1Point g1_jac_to_affine(const CurveParams& ctx, const G1Jac& P) {
    if (P.inf || fp_is_zero(P.Z)) return g1_infinity();
    Fp zinv = fp_inv(ctx, P.Z);
    Fp zinv2 = fp_sqr(ctx, zinv);
    Fp zinv3 = fp_mul(ctx, zinv2, zinv);
    return G1Point{fp_mul(ctx, P.X, zinv2), fp_mul(ctx, P.Y, zinv3), false};
}

}  // namespace detail

inline G1Point g1_mul_limbs(const CurveParams& ctx, const G1Point& P,
                            const uint64_t* k, size_t nlimbs) {
    if (P.inf) return g1_infinity();
    int top_bit = -1;
    for (int l = static_cast<int>(nlimbs) - 1; l >= 0; --l) {
        if (k[l] != 0ULL) {
            for (int b = 63; b >= 0; --b) {
                if ((k[l] >> b) & 1ULL) {
                    top_bit = l * 64 + b;
                    break;
                }
            }
            break;
        }
    }
    if (top_bit < 0) return g1_infinity();
    detail::G1Jac acc{P.x, P.y, ctx.one_mont, false};
    for (int bit = top_bit - 1; bit >= 0; --bit) {
        acc = detail::g1_jac_double(ctx, acc);
        if ((k[bit >> 6] >> (bit & 63)) & 1ULL) {
            acc = detail::g1_jac_add_mixed(ctx, acc, P);
        }
    }
    return detail::g1_jac_to_affine(ctx, acc);
}

inline G1Point g1_mul(const CurveParams& ctx, const G1Point& P, const Fr& k) {
    return g1_mul_limbs(ctx, P, k.v, 2);
}

inline G1Point g1_mul_u64(const CurveParams& ctx, const G1Point& P, uint64_t k) {
    return g1_mul_limbs(ctx, P, &k, 1);
}

// -----------------------------------------------------------------------------
// G2 Operations on E'(Fp2): y^2 = x^3 + b_twist  (Montgomery Domain)
// -----------------------------------------------------------------------------

inline G2Point g2_infinity() {
    return G2Point{fp2_zero(), fp2_zero(), true};
}

inline bool g2_eq(const CurveParams& /*ctx*/, const G2Point& P, const G2Point& Q) {
    if (P.inf || Q.inf) return P.inf && Q.inf;
    return fp2_eq(P.x, Q.x) && fp2_eq(P.y, Q.y);
}

inline G2Point g2_neg(const CurveParams& ctx, const G2Point& P) {
    if (P.inf) return P;
    return G2Point{P.x, fp2_neg(ctx, P.y), false};
}

inline bool g2_is_on_curve(const CurveParams& ctx, const G2Point& P) {
    if (P.inf) return true;
    Fp2 y2 = fp2_sqr(ctx, P.y);
    Fp2 x3 = fp2_mul(ctx, fp2_sqr(ctx, P.x), P.x);
    return fp2_eq(y2, fp2_add(ctx, x3, ctx.b_twist));
}

inline G2Point g2_double(const CurveParams& ctx, const G2Point& P) {
    if (P.inf || fp2_is_zero(P.y)) return g2_infinity();
    Fp2 x2 = fp2_sqr(ctx, P.x);
    Fp2 num = fp2_add(ctx, x2, fp2_dbl(ctx, x2));
    Fp2 den = fp2_dbl(ctx, P.y);
    Fp2 lam = fp2_mul(ctx, num, fp2_inv(ctx, den));
    Fp2 x3 = fp2_sub(ctx, fp2_sqr(ctx, lam), fp2_dbl(ctx, P.x));
    Fp2 y3 = fp2_sub(ctx, fp2_mul(ctx, lam, fp2_sub(ctx, P.x, x3)), P.y);
    return G2Point{x3, y3, false};
}

inline G2Point g2_add(const CurveParams& ctx, const G2Point& P, const G2Point& Q) {
    if (P.inf) return Q;
    if (Q.inf) return P;
    if (fp2_eq(P.x, Q.x)) {
        if (fp2_eq(P.y, Q.y)) {
            return g2_double(ctx, P);
        }
        return g2_infinity();
    }
    Fp2 lam = fp2_mul(ctx, fp2_sub(ctx, Q.y, P.y), fp2_inv(ctx, fp2_sub(ctx, Q.x, P.x)));
    Fp2 x3 = fp2_sub(ctx, fp2_sub(ctx, fp2_sqr(ctx, lam), P.x), Q.x);
    Fp2 y3 = fp2_sub(ctx, fp2_mul(ctx, lam, fp2_sub(ctx, P.x, x3)), P.y);
    return G2Point{x3, y3, false};
}

namespace detail {

struct G2Jac {
    Fp2 X, Y, Z;
    bool inf;
};

inline G2Jac g2_jac_double(const CurveParams& ctx, const G2Jac& P) {
    if (P.inf || fp2_is_zero(P.Y)) return G2Jac{fp2_zero(), fp2_zero(), fp2_zero(), true};
    Fp2 A = fp2_sqr(ctx, P.X);
    Fp2 B = fp2_sqr(ctx, P.Y);
    Fp2 C = fp2_sqr(ctx, B);
    Fp2 X_B = fp2_add(ctx, P.X, B);
    Fp2 D = fp2_dbl(ctx, fp2_sub(ctx, fp2_sqr(ctx, X_B), fp2_add(ctx, A, C)));
    Fp2 E = fp2_add(ctx, A, fp2_dbl(ctx, A));
    Fp2 F = fp2_sqr(ctx, E);
    Fp2 X3 = fp2_sub(ctx, F, fp2_dbl(ctx, D));
    Fp2 C8 = fp2_dbl(ctx, fp2_dbl(ctx, fp2_dbl(ctx, C)));
    Fp2 Y3 = fp2_sub(ctx, fp2_mul(ctx, E, fp2_sub(ctx, D, X3)), C8);
    Fp2 Z3 = fp2_dbl(ctx, fp2_mul(ctx, P.Y, P.Z));
    return G2Jac{X3, Y3, Z3, false};
}

inline G2Jac g2_jac_add_mixed(const CurveParams& ctx, const G2Jac& P, const G2Point& Q) {
    if (Q.inf) return P;
    if (P.inf) return G2Jac{Q.x, Q.y, fp2_one(ctx), false};
    Fp2 Z1Z1 = fp2_sqr(ctx, P.Z);
    Fp2 U2 = fp2_mul(ctx, Q.x, Z1Z1);
    Fp2 S2 = fp2_mul(ctx, Q.y, fp2_mul(ctx, P.Z, Z1Z1));
    Fp2 H = fp2_sub(ctx, U2, P.X);
    Fp2 R = fp2_sub(ctx, S2, P.Y);
    if (fp2_is_zero(H)) {
        if (fp2_is_zero(R)) {
            return g2_jac_double(ctx, P);
        }
        return G2Jac{fp2_zero(), fp2_zero(), fp2_zero(), true};
    }
    Fp2 HH = fp2_sqr(ctx, H);
    Fp2 HHH = fp2_mul(ctx, H, HH);
    Fp2 V = fp2_mul(ctx, P.X, HH);
    Fp2 X3 = fp2_sub(ctx, fp2_sub(ctx, fp2_sqr(ctx, R), HHH), fp2_dbl(ctx, V));
    Fp2 Y3 = fp2_sub(ctx, fp2_mul(ctx, R, fp2_sub(ctx, V, X3)), fp2_mul(ctx, P.Y, HHH));
    Fp2 Z3 = fp2_mul(ctx, P.Z, H);
    return G2Jac{X3, Y3, Z3, false};
}

inline G2Point g2_jac_to_affine(const CurveParams& ctx, const G2Jac& P) {
    if (P.inf || fp2_is_zero(P.Z)) return g2_infinity();
    Fp2 zinv = fp2_inv(ctx, P.Z);
    Fp2 zinv2 = fp2_sqr(ctx, zinv);
    Fp2 zinv3 = fp2_mul(ctx, zinv2, zinv);
    return G2Point{fp2_mul(ctx, P.X, zinv2), fp2_mul(ctx, P.Y, zinv3), false};
}

}  // namespace detail

inline G2Point g2_mul_limbs(const CurveParams& ctx, const G2Point& P,
                            const uint64_t* k, size_t nlimbs) {
    if (P.inf) return g2_infinity();
    int top_bit = -1;
    for (int l = static_cast<int>(nlimbs) - 1; l >= 0; --l) {
        if (k[l] != 0ULL) {
            for (int b = 63; b >= 0; --b) {
                if ((k[l] >> b) & 1ULL) {
                    top_bit = l * 64 + b;
                    break;
                }
            }
            break;
        }
    }
    if (top_bit < 0) return g2_infinity();
    detail::G2Jac acc{P.x, P.y, fp2_one(ctx), false};
    for (int bit = top_bit - 1; bit >= 0; --bit) {
        acc = detail::g2_jac_double(ctx, acc);
        if ((k[bit >> 6] >> (bit & 63)) & 1ULL) {
            acc = detail::g2_jac_add_mixed(ctx, acc, P);
        }
    }
    return detail::g2_jac_to_affine(ctx, acc);
}

inline G2Point g2_mul(const CurveParams& ctx, const G2Point& P, const Fr& k) {
    return g2_mul_limbs(ctx, P, k.v, 2);
}

inline G2Point g2_mul_u64(const CurveParams& ctx, const G2Point& P, uint64_t k) {
    return g2_mul_limbs(ctx, P, &k, 1);
}

// -----------------------------------------------------------------------------
// Optimal Ate Pairing for BLS12 (u > 0, D-type Twist)
// -----------------------------------------------------------------------------

namespace detail {

// Scale an Fp2 by an Fp element
inline Fp2 fp2_scale_fp(const CurveParams& ctx, const Fp2& a, const Fp& s) {
    return Fp2{fp_mul(ctx, a.c0, s), fp_mul(ctx, a.c1, s)};
}

// Jacobian Miller doubling step: T <- 2*T and evaluate line at P = (xP, yP).
// Returns (Z3 * Z_T^2) * ell_{T,T}(P) where factor in Fp2* vanishes in final_exponentiation.
inline Fp12 miller_double_step(const CurveParams& ctx, G2Jac& T, const G1Point& P) {
    Fp2 Z_sq = fp2_sqr(ctx, T.Z);
    Fp2 A = fp2_sqr(ctx, T.X);
    Fp2 B = fp2_sqr(ctx, T.Y);
    Fp2 C = fp2_sqr(ctx, B);
    Fp2 X_B = fp2_add(ctx, T.X, B);
    Fp2 D = fp2_dbl(ctx, fp2_sub(ctx, fp2_sqr(ctx, X_B), fp2_add(ctx, A, C)));
    Fp2 E = fp2_add(ctx, A, fp2_dbl(ctx, A));  // 3 * X^2
    Fp2 F = fp2_sqr(ctx, E);
    Fp2 X3 = fp2_sub(ctx, F, fp2_dbl(ctx, D));
    Fp2 C8 = fp2_dbl(ctx, fp2_dbl(ctx, fp2_dbl(ctx, C)));
    Fp2 Y3 = fp2_sub(ctx, fp2_mul(ctx, E, fp2_sub(ctx, D, X3)), C8);
    Fp2 Z3 = fp2_dbl(ctx, fp2_mul(ctx, T.Y, T.Z));

    Fp2 c00 = fp2_scale_fp(ctx, fp2_mul(ctx, Z3, Z_sq), P.y);
    Fp2 c10 = fp2_neg(ctx, fp2_scale_fp(ctx, fp2_mul(ctx, E, Z_sq), P.x));
    Fp2 c11 = fp2_sub(ctx, fp2_mul(ctx, E, T.X), fp2_dbl(ctx, B));

    T = G2Jac{X3, Y3, Z3, false};
    return Fp12{Fp6{c00, fp2_zero(), fp2_zero()}, Fp6{c10, c11, fp2_zero()}};
}

// Jacobian Miller mixed addition step: T <- T + Q and evaluate line at P = (xP, yP).
inline Fp12 miller_add_step(const CurveParams& ctx, G2Jac& T, const G2Point& Q, const G1Point& P) {
    Fp2 Z1Z1 = fp2_sqr(ctx, T.Z);
    Fp2 U2 = fp2_mul(ctx, Q.x, Z1Z1);
    Fp2 S2 = fp2_mul(ctx, Q.y, fp2_mul(ctx, T.Z, Z1Z1));
    Fp2 H = fp2_sub(ctx, U2, T.X);
    Fp2 R = fp2_sub(ctx, S2, T.Y);

    if (fp2_is_zero(H)) {
        if (fp2_is_zero(R)) {
            return miller_double_step(ctx, T, P);
        }
        // Vertical line: x_P - x_Q * v (in Fp6, vanishes after p^6-1)
        T = G2Jac{fp2_zero(), fp2_zero(), fp2_zero(), true};
        return Fp12{Fp6{Fp2{P.x, fp_zero()}, fp2_neg(ctx, Q.x), fp2_zero()}, fp6_zero()};
    }

    Fp2 HH = fp2_sqr(ctx, H);
    Fp2 HHH = fp2_mul(ctx, H, HH);
    Fp2 V = fp2_mul(ctx, T.X, HH);
    Fp2 X3 = fp2_sub(ctx, fp2_sub(ctx, fp2_sqr(ctx, R), HHH), fp2_dbl(ctx, V));
    Fp2 Y3 = fp2_sub(ctx, fp2_mul(ctx, R, fp2_sub(ctx, V, X3)), fp2_mul(ctx, T.Y, HHH));
    Fp2 Z3 = fp2_mul(ctx, T.Z, H);

    Fp2 c00 = fp2_scale_fp(ctx, Z3, P.y);
    Fp2 c10 = fp2_neg(ctx, fp2_scale_fp(ctx, R, P.x));
    Fp2 c11 = fp2_sub(ctx, fp2_mul(ctx, R, Q.x), fp2_mul(ctx, Z3, Q.y));

    T = G2Jac{X3, Y3, Z3, false};
    return Fp12{Fp6{c00, fp2_zero(), fp2_zero()}, Fp6{c10, c11, fp2_zero()}};
}

}  // namespace detail

inline Fp12 miller_loop(const CurveParams& ctx, const G1Point& P, const G2Point& Q) {
    if (P.inf || Q.inf || ctx.u_seed == 0ULL) {
        return fp12_one(ctx);
    }
    int msb = 63 - __builtin_clzll(ctx.u_seed);
    detail::G2Jac T{Q.x, Q.y, fp2_one(ctx), false};
    Fp12 f = fp12_one(ctx);
    for (int bit = msb - 1; bit >= 0; --bit) {
        f = fp12_sqr(ctx, f);
        Fp12 ell_dbl = detail::miller_double_step(ctx, T, P);
        f = fp12_mul(ctx, f, ell_dbl);
        if ((ctx.u_seed >> bit) & 1ULL) {
            Fp12 ell_add = detail::miller_add_step(ctx, T, Q, P);
            f = fp12_mul(ctx, f, ell_add);
        }
    }
    return f;
}

inline Fp12 final_exponentiation(const CurveParams& ctx, const Fp12& f) {
    if (fp12_is_zero(f)) return fp12_zero();
    // Easy part: f1 = f^{p^6 - 1}, f2 = f1^{p^2 + 1}
    Fp12 f1 = fp12_mul(ctx, fp12_conj(ctx, f), fp12_inv(ctx, f));
    Fp12 f2 = fp12_mul(ctx, fp12_frobenius(ctx, f1, 2), f1);

    // Hard part: E = (p^4 - p^2 + 1) / r = h * (p^3 + u*p^2 + u^2*p + u^3 - p - u) + 1
    // where h = (u - 1)^2 / 3 (ctx.h) and u = ctx.u_seed.
    Fp12 y0 = fp12_pow_u64(ctx, f2, ctx.h);
    Fp12 y1 = fp12_pow_u64(ctx, y0, ctx.u_seed);
    Fp12 y2 = fp12_pow_u64(ctx, y1, ctx.u_seed);
    Fp12 y3 = fp12_pow_u64(ctx, y2, ctx.u_seed);

    Fp12 t1 = fp12_frobenius(ctx, y0, 3);
    Fp12 t2 = fp12_frobenius(ctx, y1, 2);
    Fp12 t3 = fp12_frobenius_1(ctx, fp12_mul(ctx, y2, fp12_conj(ctx, y0)));
    Fp12 res = fp12_mul(ctx, fp12_mul(ctx, t1, t2), fp12_mul(ctx, t3, y3));
    res = fp12_mul(ctx, res, fp12_mul(ctx, fp12_conj(ctx, y1), f2));
    return res;
}

inline Fp12 optimal_ate_pairing(const CurveParams& ctx, const G1Point& P, const G2Point& Q) {
    if (P.inf || Q.inf) return fp12_one(ctx);
    return final_exponentiation(ctx, miller_loop(ctx, P, Q));
}

// -----------------------------------------------------------------------------
// Botrel's 21-mul T_12(Fp) Orbit-Leaf Identity (prop:torus12 + Trace-12/6)
// -----------------------------------------------------------------------------

namespace detail {

inline Fp fp_mul2(const CurveParams& ctx, const Fp& x) { return fp_dbl(ctx, x); }
inline Fp fp_mul3(const CurveParams& ctx, const Fp& x) {
    return fp_add(ctx, x, fp_dbl(ctx, x));
}
inline Fp fp_mul4(const CurveParams& ctx, const Fp& x) {
    return fp_dbl(ctx, fp_dbl(ctx, x));
}
inline Fp fp_mul5(const CurveParams& ctx, const Fp& x) {
    return fp_add(ctx, x, fp_mul4(ctx, x));
}
inline Fp fp_mul6(const CurveParams& ctx, const Fp& x) {
    return fp_dbl(ctx, fp_mul3(ctx, x));
}
inline Fp fp_mul10(const CurveParams& ctx, const Fp& x) {
    return fp_dbl(ctx, fp_mul5(ctx, x));
}

// |x|^2 = x.c0^2 + x.c1^2 (2 Fp-muls)
inline Fp fp2_norm2_mont(const CurveParams& ctx, const Fp2& x) {
    return fp_add(ctx, fp_sqr(ctx, x.c0), fp_sqr(ctx, x.c1));
}

// x * conj(y) + conj(x) * y = 2 * (x.c0 * y.c0 + x.c1 * y.c1) (2 Fp-muls)
inline Fp fp2_trace_conj_mul(const CurveParams& ctx, const Fp2& x, const Fp2& y) {
    return fp_dbl(ctx, fp_add(ctx, fp_mul(ctx, x.c0, y.c0), fp_mul(ctx, x.c1, y.c1)));
}

// Re((A * B).c0) where A, B in Fp6 (Montgomery domain)
// (A * B).c0 = A0*B0 + xi*(A1*B2 + A2*B1)
inline Fp fp6_mul_c0_re(const CurveParams& ctx, const Fp6& A, const Fp6& B) {
    Fp re_a0b0 = fp_sub(ctx, fp_mul(ctx, A.c0.c0, B.c0.c0), fp_mul(ctx, A.c0.c1, B.c0.c1));
    Fp2 z = fp2_add(ctx, fp2_mul(ctx, A.c1, B.c2), fp2_mul(ctx, A.c2, B.c1));
    Fp2 xi_z = fp2_mul_xi(ctx, z);
    return fp_add(ctx, re_a0b0, xi_z.c0);
}

inline void expand_trace_u5(const CurveParams& ctx, const Fp q[6], Fp S[11]) {
    S[0] = S[10] = q[5];
    S[1] = S[9] = q[4];
    S[2] = S[8] = fp_add(ctx, q[3], fp_mul5(ctx, q[5]));
    S[3] = S[7] = fp_add(ctx, q[2], fp_mul4(ctx, q[4]));
    S[4] = S[6] = fp_add(ctx, q[1], fp_add(ctx, fp_mul3(ctx, q[3]), fp_mul10(ctx, q[5])));
    S[5] = fp_add(ctx, q[0], fp_add(ctx, fp_mul2(ctx, q[2]), fp_mul6(ctx, q[4])));
}

}  // namespace detail

// Computes the Frobenius orbit leaf:
//   N_leaf(X) / D_leaf(X) = sum_{t=0}^{11} nu^{p^t} / (1 - omega^{p^t} X)
// Inputs:
//   omega, nu: Montgomery Fp12 elements with omega in T_12(Fp) (omega^{p^6} = omega^{-1}).
// Outputs:
//   out_N[0..11]: canonical [0, p) Fp integers (coefficients of N_leaf(X), deg <= 11)
//   out_D_tilde[0..11]: canonical [0, p) Fp integers with D_leaf(X) = 1 + X * D_tilde(X),
//                       and out_D_tilde[11] = Fp{1, 0, 0}.
inline void torus12_orbit_leaf(
    const CurveParams& ctx,
    const Fp12& omega,
    const Fp12& nu,
    Fp out_N[12],
    Fp out_D_tilde[12]) {
    // --- Step 1: prop:torus12 denominator (17 Fp-muls when xi = 2 + i, <= 20 in general) ---
    Fp6 tau = fp6_dbl(ctx, omega.c0);
    Fp2 a1 = fp2_add(ctx, tau.c0, fp2_dbl(ctx, tau.c0));  // 3 * tau0 (0 muls)

    Fp2 t0_sq = fp2_sqr(ctx, tau.c0);                     // 2 Fp-muls
    Fp2 t1_t2 = fp2_mul(ctx, tau.c1, tau.c2);             // 3 Fp-muls
    Fp2 xi_t1_t2 = fp2_mul_xi(ctx, t1_t2);                // 0 Fp-muls (for xi = 2+i)
    Fp2 diff = fp2_sub(ctx, t0_sq, xi_t1_t2);
    Fp2 a2 = fp2_add(ctx, diff, fp2_dbl(ctx, diff));      // 3*(tau0^2 - xi*tau1*tau2)

    Fp2 t0_sq_3 = fp2_add(ctx, t0_sq, fp2_dbl(ctx, t0_sq));
    Fp2 a1_sq = fp2_add(ctx, t0_sq_3, fp2_dbl(ctx, t0_sq_3));  // 9*tau0^2 (0 extra muls)
    Fp four = fp_dbl(ctx, fp_dbl(ctx, ctx.one_mont));
    Fp2 a3 = fp2_sub(ctx, a1_sq, fp2_dbl(ctx, a2));
    a3.c0 = fp_sub(ctx, a3.c0, four);                     // a1^2 - 2*a2 - 4

    // P3(Z) = Z^3 + p2*Z^2 + p1*Z + p0
    Fp2 p2 = fp2_neg(ctx, a1);
    const Fp2& p1 = a2;
    Fp2 p0 = fp2_neg(ctx, a3);

    // U6(Z) = P3(Z) * conj(P3(Z)) in Fp[Z] (12 Fp-muls)
    Fp u[7];
    u[6] = ctx.one_mont;
    u[5] = fp_dbl(ctx, p2.c0);
    u[4] = fp_add(ctx, fp_dbl(ctx, p1.c0), detail::fp2_norm2_mont(ctx, p2));
    u[3] = fp_add(ctx, fp_dbl(ctx, p0.c0), detail::fp2_trace_conj_mul(ctx, p1, p2));
    u[2] = fp_add(ctx, detail::fp2_norm2_mont(ctx, p1), detail::fp2_trace_conj_mul(ctx, p0, p2));
    u[1] = detail::fp2_trace_conj_mul(ctx, p0, p1);
    u[0] = detail::fp2_norm2_mont(ctx, p0);

    // D_leaf(X) = X^6 * U6(X + X^{-1}) (palindromic, 0 muls)
    Fp six = fp_add(ctx, four, fp_dbl(ctx, ctx.one_mont));
    Fp sixteen = fp_dbl(ctx, fp_dbl(ctx, four));
    Fp fifteen = fp_sub(ctx, sixteen, ctx.one_mont);
    Fp twenty = fp_add(ctx, sixteen, four);

    Fp d_tilde_mont[11];
    d_tilde_mont[0] = u[5];
    d_tilde_mont[1] = fp_add(ctx, u[4], six);
    d_tilde_mont[2] = fp_add(ctx, u[3], detail::fp_mul5(ctx, u[5]));
    d_tilde_mont[3] = fp_add(ctx, u[2], fp_add(ctx, detail::fp_mul4(ctx, u[4]), fifteen));
    d_tilde_mont[4] = fp_add(ctx, u[1], fp_add(ctx, detail::fp_mul3(ctx, u[3]),
                                               detail::fp_mul10(ctx, u[5])));
    d_tilde_mont[5] = fp_add(ctx, u[0], fp_add(ctx, detail::fp_mul2(ctx, u[2]),
                                               fp_add(ctx, detail::fp_mul6(ctx, u[4]), twenty)));
    d_tilde_mont[6] = d_tilde_mont[4];
    d_tilde_mont[7] = d_tilde_mont[3];
    d_tilde_mont[8] = d_tilde_mont[2];
    d_tilde_mont[9] = d_tilde_mont[1];
    d_tilde_mont[10] = d_tilde_mont[0];

    for (int k = 0; k < 11; ++k) {
        out_D_tilde[k] = fp_from_mont(ctx, d_tilde_mont[k]);
    }
    out_D_tilde[11] = fp_one_canon();

    // --- Step 2: Trace-12/6 numerator N_leaf(X) ---
    Fp6 A = fp6_dbl(ctx, nu.c0);
    Fp6 nu_ombar_c0 = fp6_sub(ctx, fp6_mul(ctx, nu.c0, omega.c0),
                              fp6_mul_v(ctx, fp6_mul(ctx, nu.c1, omega.c1)));
    Fp6 B = fp6_dbl(ctx, nu_ombar_c0);

    // Synthetic division of U6(Z) by Z - tau in Fp6[Z]
    Fp6 c[6];
    c[5] = fp6_one(ctx);
    for (int k = 4; k >= 0; --k) {
        c[k] = fp6_mul(ctx, c[k + 1], tau);
        c[k].c0.c0 = fp_add(ctx, c[k].c0.c0, u[k + 1]);
    }

    Fp qA[6], qB[6];
    qA[5] = detail::fp_mul6(ctx, A.c0.c0);
    qB[5] = detail::fp_mul6(ctx, B.c0.c0);
    for (int k = 0; k < 5; ++k) {
        qA[k] = detail::fp_mul6(ctx, detail::fp6_mul_c0_re(ctx, A, c[k]));
        qB[k] = detail::fp_mul6(ctx, detail::fp6_mul_c0_re(ctx, B, c[k]));
    }

    Fp SA[11], SB[11];
    detail::expand_trace_u5(ctx, qA, SA);
    detail::expand_trace_u5(ctx, qB, SB);

    out_N[0] = fp_from_mont(ctx, SA[0]);
    for (int i = 1; i <= 10; ++i) {
        out_N[i] = fp_from_mont(ctx, fp_sub(ctx, SA[i], SB[i - 1]));
    }
    out_N[11] = fp_from_mont(ctx, fp_neg(ctx, SB[10]));
}

}  // namespace bls12_184
