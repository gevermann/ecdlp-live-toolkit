#pragma once

#include "gf3m.hpp"

namespace char3 {

// ============================================================================
// GF(3^(3m)) = GF(3^m)[rho] / (rho^3 - rho - b)
// ============================================================================
template <typename Cfg>
struct GF3_3m {
    using F = GF3m<Cfg>;
    F c[3]{};

    static GF3_3m zero() { return GF3_3m{}; }
    static GF3_3m one() { return GF3_3m{{F::one(), F::zero(), F::zero()}}; }

    bool is_zero() const { return c[0].is_zero() && c[1].is_zero() && c[2].is_zero(); }
    bool is_one() const { return c[0].is_one() && c[1].is_zero() && c[2].is_zero(); }

    bool operator==(const GF3_3m& o) const { return c[0] == o.c[0] && c[1] == o.c[1] && c[2] == o.c[2]; }
    bool operator!=(const GF3_3m& o) const { return !(*this == o); }

    GF3_3m operator-() const { return GF3_3m{{-c[0], -c[1], -c[2]}}; }
    GF3_3m operator+(const GF3_3m& o) const { return GF3_3m{{c[0] + o.c[0], c[1] + o.c[1], c[2] + o.c[2]}}; }
    GF3_3m operator-(const GF3_3m& o) const { return GF3_3m{{c[0] - o.c[0], c[1] - o.c[1], c[2] - o.c[2]}}; }

    static F mul_b(const F& x) {
        if constexpr (Cfg::B == 1) return x;
        else return -x;
    }

    static GF3_3m mul(const GF3_3m& a, const GF3_3m& d) {
        F p0 = a.c[0] * d.c[0];
        F p1 = a.c[0] * d.c[1] + a.c[1] * d.c[0];
        F p2 = a.c[0] * d.c[2] + a.c[1] * d.c[1] + a.c[2] * d.c[0];
        F p3 = a.c[1] * d.c[2] + a.c[2] * d.c[1];
        F p4 = a.c[2] * d.c[2];
        // rho^3 = rho + b, rho^4 = rho^2 + b*rho
        return GF3_3m{{
            p0 + mul_b(p3),
            p1 + p3 + mul_b(p4),
            p2 + p4
        }};
    }

    GF3_3m operator*(const GF3_3m& o) const { return mul(*this, o); }

    static GF3_3m sqr(const GF3_3m& a) { return mul(a, a); }

    // 3^m Frobenius: rho^(3^m) = rho + m*b = rho + b (since m in {97, 163} is 1 mod 3)
    // (rho^2)^(3^m) = rho^2 - b*rho + 1
    GF3_3m frob_m() const {
        static_assert(Cfg::M % 3 == 1, "frob_m assumes m == 1 (mod 3)");
        return GF3_3m{{
            c[0] + mul_b(c[1]) + c[2],
            c[1] - mul_b(c[2]),
            c[2]
        }};
    }

    // Cubing: cube each coeff + apply same rho^3 map
    static GF3_3m cube(const GF3_3m& a) {
        F c0 = F::cube(a.c[0]);
        F c1 = F::cube(a.c[1]);
        F c2 = F::cube(a.c[2]);
        return GF3_3m{{
            c0 + mul_b(c1) + c2,
            c1 - mul_b(c2),
            c2
        }};
    }

    static bool inv(const GF3_3m& a, GF3_3m& out) {
        if (a.is_zero()) return false;
        GF3_3m a1 = a.frob_m();
        GF3_3m a2 = a1.frob_m();
        GF3_3m adj = a1 * a2;
        GF3_3m norm_el = a * adj; // lies in GF(3^m)
        F norm_inv;
        if (!F::inv(norm_el.c[0], norm_inv)) return false;
        out = GF3_3m{{adj.c[0] * norm_inv, adj.c[1] * norm_inv, adj.c[2] * norm_inv}};
        return true;
    }
};

// ============================================================================
// GF(3^(6m)) = GF(3^(3m))[sigma] / (sigma^2 + 1)
// ============================================================================
template <typename Cfg>
struct GF3_6m {
    using F = GF3m<Cfg>;
    using F3 = GF3_3m<Cfg>;

    F3 re; // coefficient of 1
    F3 im; // coefficient of sigma

    static GF3_6m zero() { return GF3_6m{F3::zero(), F3::zero()}; }
    static GF3_6m one() { return GF3_6m{F3::one(), F3::zero()}; }

    bool is_zero() const { return re.is_zero() && im.is_zero(); }
    bool is_one() const { return re.is_one() && im.is_zero(); }

    bool operator==(const GF3_6m& o) const { return re == o.re && im == o.im; }
    bool operator!=(const GF3_6m& o) const { return !(*this == o); }

    GF3_6m conj() const { return GF3_6m{re, -im}; } // x^(3^(3m))

    GF3_6m operator+(const GF3_6m& o) const { return GF3_6m{re + o.re, im + o.im}; }
    GF3_6m operator-(const GF3_6m& o) const { return GF3_6m{re - o.re, im - o.im}; }
    GF3_6m operator-() const { return GF3_6m{-re, -im}; }

    static GF3_6m mul(const GF3_6m& a, const GF3_6m& b) {
        // Karatsuba over sigma^2 = -1
        F3 ac = a.re * b.re;
        F3 bd = a.im * b.im;
        F3 ad_bc = (a.re + a.im) * (b.re + b.im) - ac - bd;
        return GF3_6m{ac - bd, ad_bc};
    }

    GF3_6m operator*(const GF3_6m& o) const { return mul(*this, o); }

    static GF3_6m sqr(const GF3_6m& a) {
        F3 r = F3::sqr(a.re) - F3::sqr(a.im);
        F3 two_ab = -(a.re * a.im); // 2 == -1 mod 3
        return GF3_6m{r, two_ab};
    }

    static GF3_6m cube(const GF3_6m& a) {
        // sigma^3 = -sigma
        return GF3_6m{F3::cube(a.re), -F3::cube(a.im)};
    }

    // 3^m Frobenius: sigma^(3^m) = -sigma (odd m), rho^(3^m) = rho + b
    GF3_6m frob_m() const {
        static_assert((Cfg::M & 1) == 1, "frob_m assumes odd m");
        return GF3_6m{re.frob_m(), -im.frob_m()};
    }

    static GF3_6m frob_pow(GF3_6m a, int count) {
        for (int i = 0; i < count; ++i) a = cube(a);
        return a;
    }

    static bool inv(const GF3_6m& a, GF3_6m& out) {
        if (a.is_zero()) return false;
        F3 norm = F3::sqr(a.re) + F3::sqr(a.im);
        F3 norm_inv;
        if (!F3::inv(norm, norm_inv)) return false;
        out = GF3_6m{a.re * norm_inv, -(a.im * norm_inv)};
        return true;
    }

    static GF3_6m pow(GF3_6m base, const U320& exp) {
        GF3_6m res = one();
        int bits = exp.bit_length();
        for (int i = bits - 1; i >= 0; --i) {
            res = sqr(res);
            if (exp.get_bit(i)) res = res * base;
        }
        return res;
    }

    static GF3_6m pow_u64(GF3_6m base, uint64_t exp) {
        GF3_6m res = one();
        while (exp > 0) {
            if (exp & 1u) res = res * base;
            base = sqr(base);
            exp >>= 1;
        }
        return res;
    }
};

// ============================================================================
// Modified Reduced Tate Pairing on E(GF(3^m)): y^2 = x^3 - x + b
//   e(P, Q) = f_{n, P}(psi(Q))^((3^(6m) - 1) / n) in GF(3^(6m))*
// where psi(x, y) = (-x + rho, sigma * y)
// ============================================================================
template <typename Cfg>
GF3_6m<Cfg> tate_pairing(const CurvePoint<Cfg>& P, const CurvePoint<Cfg>& Q) {
    using F = GF3m<Cfg>;
    using F3 = GF3_3m<Cfg>;
    using F6 = GF3_6m<Cfg>;

    if (P.inf || Q.inf) return F6::one();

    U320 n = Char3Curve<Cfg>::n_order();
    int bits = n.bit_length();

    auto eval_line = [&](const F& xT, const F& yT, const F& lam) -> F6 {
        // ell(psi(Q)) = sigma*yQ - yT - lam*(-xQ - xT + rho)
        //             = (-yT + lam*(xQ + xT)) + (-lam)*rho + yQ*sigma
        F c0 = -yT + lam * (Q.x + xT);
        F c1 = -lam;
        return F6{F3{{c0, c1, F::zero()}}, F3{{Q.y, F::zero(), F::zero()}}};
    };

    CurvePoint<Cfg> T = P;
    F6 f = F6::one();

    for (int i = bits - 2; i >= 0; --i) {
        f = F6::sqr(f);

        // Double T: slope lam = 1 / yT (since 3*x^2 - 1 = -1 and 2*y = -y in char 3)
        if (!T.inf) {
            F yT_inv;
            if (!F::inv(T.y, yT_inv)) {
                T = CurvePoint<Cfg>::infinity();
            } else {
                F lam = yT_inv;
                f = f * eval_line(T.x, T.y, lam);
                F lam2 = F::sqr(lam);
                F x2 = lam2 + T.x; // lam^2 - 2*xT = lam^2 + xT
                F y2 = lam * (T.x - x2) - T.y;
                T = CurvePoint<Cfg>::affine(x2, y2);
            }
        }

        if (n.get_bit(i)) {
            if (T.inf) {
                T = P;
            } else if (T.x == P.x) {
                if (T.y == P.y) {
                    F yinv;
                    if (!F::inv(T.y, yinv)) {
                        T = CurvePoint<Cfg>::infinity();
                    } else {
                        f = f * eval_line(T.x, T.y, yinv);
                        F x2 = F::sqr(yinv) + T.x;
                        F y2 = yinv * (T.x - x2) - T.y;
                        T = CurvePoint<Cfg>::affine(x2, y2);
                    }
                } else {
                    // T + P = O: vertical line lies in GF(3^(3m)) and is killed by final exp
                    T = CurvePoint<Cfg>::infinity();
                }
            } else {
                F dx_inv;
                CHAR3_REQUIRE(F::inv(P.x - T.x, dx_inv), "tate_pairing: zero dx inversion");
                F lam = (P.y - T.y) * dx_inv;
                f = f * eval_line(T.x, T.y, lam);
                F x3 = F::sqr(lam) - T.x - P.x;
                F y3 = lam * (T.x - x3) - T.y;
                T = CurvePoint<Cfg>::affine(x3, y3);
            }
        }
    }

    // Final exponentiation: (3^(6m) - 1) / n = (3^(3m) - 1) * h * (3^m + 1) * (3^m - 3^((m+1)/2) + 1)
    // Wait: check sign of middle term in #E = h*n = 3^m + 3^((m+1)/2) + 1!
    // (3^m + 3^((m+1)/2) + 1) * (3^m - 3^((m+1)/2) + 1) = (3^m + 1)^2 - 3^(m+1) = 3^(2m) - 3^m + 1
    // (3^m + 1) * (3^(2m) - 3^m + 1) = 3^(3m) + 1. Exact for both char3-97 and char3-163!
    F6 f_inv;
    CHAR3_REQUIRE(F6::inv(f, f_inv), "tate_pairing: degenerate Miller output f == 0");
    F6 f1 = f.conj() * f_inv; // f^(3^(3m) - 1), now in unitary cyclotomic subgroup (inv == conj)
    F6 f2 = f1.frob_m() * f1; // f1^(3^m + 1)
    F6 f2_mid = F6::frob_pow(f2, (Cfg::M + 1) / 2); // f2^(3^((m+1)/2))
    F6 f3 = f2.frob_m() * f2 * f2_mid.conj(); // f2^(3^m + 1 - 3^((m+1)/2))
    if constexpr (Cfg::H > 1) {
        f3 = F6::pow_u64(f3, Cfg::H);
    }
    return f3;
}

} // namespace char3
