#pragma once

#include "gf3_12.hpp"
#include "gf3m.hpp"
#include "pairing3.hpp"

#include <array>
#include <cassert>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace char3 {

// ============================================================================
// Frobenius representation for char3-97:
//   Base field: GF(3^12) = GF(q^3) with q = 3^4 = 81
//   h0(X) = 1, h1(X) = X^2 + 2 = (X - 1)(X + 1) in GF(3)[X]
//   I97(X) in GF(3)[X] = unique degree-97 irreducible factor of X*h1(X^81) - h0(X^81) = X^163 + 2X + 2
//   Field: GF(3^(12*97)) = GF(3^12)[X] / (I97(X)), containing target GF(3^(6*97)) = GF(3^6)[X] / (I97(X))
//
// Galois symmetry over GF(3):
//   Phi(z) = z^(3^97) fixes X and maps a -> a^3 on GF(3^12) (since 97 == 1 mod 12).
//   Since n | (3^(3*97) + 1), we have 3^(3*97) == -1 (mod n), 3^(6*97) == +1 (mod n).
//   For every a in GF(3^12):
//     log(X - a^(3^j)) == 3^(97*j) * log(X - a) (mod n)
//   Every element in GF(3), GF(9), GF(27), GF(81) has log(X - a) == 0 (mod n).
//   The remaining elements collapse into 44,336 Galois orbits (116 of size 6 + 44,220 of size 12).
// ============================================================================
struct Char3_97FrobRep {
    static constexpr int M = 97;
    static constexpr uint32_t Q_SMALL = 81;

    // Exact degree-97 irreducible factor of X^163 + 2X + 2 over GF(3) (coeffs low to high)
    static constexpr const char* I97_COEFFS =
        "22220100011002001221211220001221021111122010201201021102010112000101222201212002200010112020121221";

    Poly12 I_poly;
    Poly12 h0_poly; // 1
    Poly12 h1_poly; // X^2 + 2

    // Bluher splitting polynomial X^82 + B*X + B over GF(3^12)
    uint32_t bluher_B = GF3_12::ZERO;
    std::array<uint32_t, 82> bluher_roots{};

    // Isomorphism phi: GF(3^(6*97)) -> GF(3^6)[X] / (I97(X))
    uint32_t sigma_img = GF3_12::ZERO; // root of Z^2 + 1 = 0 in GF(3^6)
    uint32_t rho_img = GF3_12::ZERO;   // root of Z^3 - Z - 1 = 0 in GF(3^3)
    Poly12 t_img;                      // root of T^97 + T^12 + 2 = 0 in GF(3)[X]/(I97(X))
    std::vector<Poly12> t_pows;        // t_pows[i] = t_img^i mod I97 for i = 0..96

    // Galois orbit folding table for B1 = {X - a : a in GF(3^12)}
    // orbit_id[a] = -1 if log(X - a) == 0 mod n (i.e. a in GF(81) or GF(27))
    // else orbit_id[a] in [0, num_orbits - 1]
    // orbit_bucket[a] in {0, 1, 2} (multiplier c_0=1, c_1=3^97, c_2=3^194 mod n)
    // orbit_sign[a] in {+1, -1}
    uint32_t num_orbits = 0;
    std::vector<int32_t> orbit_id;
    std::vector<uint8_t> orbit_bucket;
    std::vector<int8_t> orbit_sign;
    std::vector<uint32_t> orbit_rep; // representative a in GF(3^12) for each orbit

    // Multipliers c1 = 3^97 mod n, c2 = 3^(2*97) mod n
    U320 n_mod;
    U320 c1_mod_n;
    U320 c2_mod_n;

    Char3_97FrobRep() {
        const auto& F = GF3_12::instance();
        n_mod = Char3Curve<Char3_97Cfg>::n_order();
        c1_mod_n = U320::pow_mod(U320(3), U320(M), n_mod);
        c2_mod_n = U320::mul_mod(c1_mod_n, c1_mod_n, n_mod);
        // Verify 3^(3*97) == -1 (mod n)
        U320 c3 = U320::mul_mod(c2_mod_n, c1_mod_n, n_mod);
        CHAR3_REQUIRE(c3 == U320::sub(n_mod, U320(1)), "char3-97: 3^(3*97) != -1 mod n");

        // Build I97, h0, h1
        I_poly.c.resize(M + 1);
        for (int i = 0; i <= M; ++i) {
            I_poly.c[i] = GF3_12::from_gf3(I97_COEFFS[i] - '0');
        }
        I_poly.trim();
        CHAR3_REQUIRE(I_poly.deg() == M, "char3-97: deg(I97) != 97");

        h0_poly = Poly12::constant(GF3_12::ONE);
        h1_poly = Poly12({GF3_12::TWO, GF3_12::ZERO, GF3_12::ONE}); // X^2 + 2

        // Verify X * h1(X^81) - h0(X^81) == 0 mod I97
        {
            Poly12 x81 = Poly12::frob_pow_mod(Poly12::x(), 4, I_poly); // X^81 mod I97
            Poly12 h1_x81 = Poly12::add(Poly12::mulmod(x81, x81, I_poly), Poly12::constant(GF3_12::TWO));
            Poly12 lhs = Poly12::sub(Poly12::mulmod(Poly12::x(), h1_x81, I_poly), h0_poly);
            CHAR3_REQUIRE(lhs.is_zero(), "char3-97: Frobenius representation check failed");
        }

        // Find unique Bluher B in GF(3^12) such that X^82 + B*X + B splits completely over GF(3^12)
        // Note: For k=3 (odd), Bluher's theorem says there is a unique B in GF(3^12), so B MUST be in GF(3)!
        find_bluher_B();

        // Build Galois orbit table
        build_orbits();

        // Build exact field isomorphism phi: GF(3^(6*97)) -> GF(3^6)[X]/(I97)
        sigma_img = GF3_12::QM1 / 4; // 132860: sigma^2 = v^265720 = -1, and 132860 % 730 == 0 (in GF(3^6))
        CHAR3_REQUIRE(GF3_12::sqr(sigma_img) == GF3_12::TWO, "char3-97: sigma^2 != -1");
        CHAR3_REQUIRE(GF3_12::is_in_gf729(sigma_img), "char3-97: sigma not in GF(729)");

        // Find root of rho^3 - rho - 1 = 0 in GF(3^3) (multiples of STEP_GF27 = 20440)
        rho_img = GF3_12::ZERO;
        for (uint32_t k = 0; k < 26; ++k) {
            uint32_t r = k * GF3_12::STEP_GF27;
            uint32_t val = F.sub(F.sub(GF3_12::cube(r), r), GF3_12::ONE);
            if (val == GF3_12::ZERO) {
                rho_img = r;
                break;
            }
        }
        CHAR3_REQUIRE(rho_img != GF3_12::ZERO && GF3_12::is_in_gf729(rho_img),
                      "char3-97: failed to find rho in GF(729)");

        compute_t_img();
    }

    // Map an element z of GF(3^(6*97)) (from pairing3.hpp) into GF(3^6)[X]/(I97)
    Poly12 map_pairing_element(const GF3_6m<Char3_97Cfg>& z) const {
        const auto& F = GF3_12::instance();
        auto map_base = [&](const GF3m<Char3_97Cfg>& a) -> Poly12 {
            std::vector<uint32_t> acc(M, GF3_12::ZERO);
            for (int i = 0; i < M; ++i) {
                int tr = a.coeff(i);
                if (tr == 0) continue;
                const auto& tp = t_pows[i];
                if (tr == 1) {
                    for (size_t j = 0; j < tp.c.size(); ++j) {
                        if (tp.c[j] != GF3_12::ZERO) acc[j] = F.add(acc[j], tp.c[j]);
                    }
                } else {
                    for (size_t j = 0; j < tp.c.size(); ++j) {
                        if (tp.c[j] != GF3_12::ZERO) acc[j] = F.sub(acc[j], tp.c[j]);
                    }
                }
            }
            return Poly12(std::move(acc));
        };

        uint32_t rho2 = GF3_12::sqr(rho_img);
        uint32_t s_rho = GF3_12::mul(sigma_img, rho_img);
        uint32_t s_rho2 = GF3_12::mul(sigma_img, rho2);

        Poly12 res = map_base(z.re.c[0]);
        res = Poly12::add(res, Poly12::scalar_mul(map_base(z.re.c[1]), rho_img));
        res = Poly12::add(res, Poly12::scalar_mul(map_base(z.re.c[2]), rho2));
        res = Poly12::add(res, Poly12::scalar_mul(map_base(z.im.c[0]), sigma_img));
        res = Poly12::add(res, Poly12::scalar_mul(map_base(z.im.c[1]), s_rho));
        res = Poly12::add(res, Poly12::scalar_mul(map_base(z.im.c[2]), s_rho2));
        return res;
    }

    // Powering in GF(3^12)[X]/(I97)
    Poly12 field_pow(Poly12 base, const U320& exp) const {
        Poly12 res = Poly12::constant(GF3_12::ONE);
        base = Poly12::mod(base, I_poly);
        int bits = exp.bit_length();
        for (int i = bits - 1; i >= 0; --i) {
            res = Poly12::mulmod(res, res, I_poly);
            if (exp.get_bit(i)) res = Poly12::mulmod(res, base, I_poly);
        }
        return res;
    }

    // A single degree-1 relation from (a, b) -> unique c in S_3:
    //   prod_{i=0..81} (X - lhs_roots[i]) == scalar * h1(Y)^(-1) * prod_{j=0..2} (X - rhs_roots[j])^81 (mod I97)
    struct RawRelation {
        uint32_t a, b, c;
        std::array<uint32_t, 82> lhs_roots;
        std::array<uint32_t, 3> rhs_roots; // beta_j^(1/81)
    };

    // Attempt to generate a relation from (a, b) with a != 0 and b != a^81.
    // Returns true iff RHS cubic splits completely over GF(3^12).
    bool try_relation(uint32_t a, uint32_t b, RawRelation& rel) const {
        const auto& F = GF3_12::instance();
        if (a == GF3_12::ZERO) return false;
        uint32_t a81 = GF3_12::frob81(a);
        uint32_t denom = F.sub(b, a81); // b - a^81
        if (denom == GF3_12::ZERO) return false;

        // B = (b - a^81)^82 / (c - a*b)^81 => (c - a*b)^81 = (b - a^81)^82 / B
        uint32_t denom82 = GF3_12::mul(GF3_12::frob81(denom), denom);
        uint32_t rhs_ratio = GF3_12::div(denom82, bluher_B);
        uint32_t c_minus_ab = GF3_12::inv_frob81(rhs_ratio);
        if (c_minus_ab == GF3_12::ZERO) return false;
        uint32_t c = F.add(c_minus_ab, GF3_12::mul(a, b));

        // RHS numerator for h0 = 1, h1 = Y^2 + 2:
        //   Y*h0 + a*Y*h1 + b*h0 + c*h1 = a*Y^3 + c*Y^2 + (2*a + 1)*Y + (b + 2*c)
        // Monic form: Y^3 + (c/a)*Y^2 + (2 + 1/a)*Y + (b + 2*c)/a
        uint32_t inv_a = GF3_12::inv(a);
        uint32_t c2 = GF3_12::mul(c, inv_a);
        uint32_t c1 = F.add(GF3_12::TWO, inv_a); // 2 + 1/a (since 2*a/a = 2)
        uint32_t c0 = GF3_12::mul(F.sub(b, c), inv_a); // b + 2*c = b - c in char 3

        uint32_t y_roots[3];
        if (F.roots_deg3(c2, c1, c0, y_roots) != 3) return false;

        rel.a = a;
        rel.b = b;
        rel.c = c;
        // LHS roots: root_i = ((c - a*b)/(b - a^81)) * bluher_roots[i] - a
        uint32_t scale = GF3_12::div(c_minus_ab, denom);
        for (int i = 0; i < 82; ++i) {
            rel.lhs_roots[i] = F.sub(GF3_12::mul(scale, bluher_roots[i]), a);
        }
        // RHS roots in X: (Y - y_j) = (X - y_j^(1/81))^81
        for (int j = 0; j < 3; ++j) {
            rel.rhs_roots[j] = GF3_12::inv_frob81(y_roots[j]);
        }
        return true;
    }

    // Verify a RawRelation algebraically modulo I97(X)
    bool verify_raw_relation(const RawRelation& rel) const {
        // Compute LHS = prod_{i=0..81} (X - lhs_roots[i]) mod I97
        // Should equal X^82 + a*X^81 + b*X + c mod I97
        Poly12 lhs = Poly12::constant(GF3_12::ONE);
        for (int i = 0; i < 82; ++i) {
            lhs = Poly12::mulmod(lhs, Poly12::linear(GF3_12::neg(rel.lhs_roots[i])), I_poly);
        }
        // Compute RHS = a * h1(X^81)^(-1) * prod_{j=0..2} (X - rhs_roots[j])^81 mod I97
        Poly12 x81 = Poly12::frob_pow_mod(Poly12::x(), 4, I_poly);
        Poly12 h1_y = Poly12::add(Poly12::mulmod(x81, x81, I_poly), Poly12::constant(GF3_12::TWO));
        Poly12 rhs_prod = Poly12::constant(GF3_12::ONE);
        for (int j = 0; j < 3; ++j) {
            Poly12 lin = Poly12::linear(GF3_12::neg(rel.rhs_roots[j]));
            rhs_prod = Poly12::mulmod(rhs_prod, lin, I_poly);
        }
        Poly12 rhs_num = Poly12::scalar_mul(Poly12::frob_pow_mod(rhs_prod, 4, I_poly), rel.a);
        Poly12 lhs_times_h1 = Poly12::mulmod(lhs, h1_y, I_poly);
        return lhs_times_h1 == rhs_num;
    }

private:
    void find_bluher_B() {
        const auto& F = GF3_12::instance();
        // Check B in GF(3)* first (by Bluher's theorem, unique B for k=3 must be fixed by Gal(F_{q^3}/F_q),
        // and in fact fixed by Gal(F_{3^12}/F_3), so B in {1, 2}!)
        for (uint32_t B : {GF3_12::ONE, GF3_12::TWO}) {
            std::vector<uint32_t> roots;
            roots.reserve(82);
            for (uint32_t x = 0; x < GF3_12::Q; ++x) {
                // Evaluate x^82 + B*x + B
                uint32_t x82 = GF3_12::mul(GF3_12::frob81(x), x);
                uint32_t val = F.add(F.add(x82, GF3_12::mul(B, x)), B);
                if (val == GF3_12::ZERO) roots.push_back(x);
            }
            if (roots.size() == 82) {
                bluher_B = B;
                for (int i = 0; i < 82; ++i) bluher_roots[i] = roots[i];
                return;
            }
        }
        CHAR3_REQUIRE(false, "Failed to find Bluher B for q=81, k=3");
    }

    void build_orbits() {
        orbit_id.assign(GF3_12::Q, -1);
        orbit_bucket.assign(GF3_12::Q, 0);
        orbit_sign.assign(GF3_12::Q, 1);
        orbit_rep.clear();

        // Any element a in GF(3), GF(9), GF(27), or GF(81) satisfies log(X - a) == 0 mod n.
        // Remaining elements form orbits under a -> a^3 of size 6 (in GF(729)) or 12 (not in GF(729)).
        for (uint32_t a = 0; a < GF3_12::Q; ++a) {
            if (orbit_id[a] != -1) continue;
            if (GF3_12::is_in_gf81(a) || GF3_12::is_in_gf27(a)) continue;

            int32_t oid = static_cast<int32_t>(orbit_rep.size());
            orbit_rep.push_back(a);

            uint32_t cur = a;
            for (int j = 0; j < 12; ++j) {
                if (orbit_id[cur] == -1) {
                    orbit_id[cur] = oid;
                    // 3^(97*j) mod n: j%6 gives {+1, +c1, +c2, -1, -c1, -c2}
                    int r = j % 6;
                    orbit_bucket[cur] = static_cast<uint8_t>(r % 3);
                    orbit_sign[cur] = (r < 3) ? 1 : -1;
                } else {
                    // Check consistency if orbit size is 6: (r_old == r_new)
                    CHAR3_REQUIRE(orbit_id[cur] == oid, "char3-97: orbit id mismatch");
                    int r = j % 6;
                    CHAR3_REQUIRE(orbit_bucket[cur] == static_cast<uint8_t>(r % 3),
                                  "char3-97: orbit bucket mismatch");
                    CHAR3_REQUIRE(orbit_sign[cur] == ((r < 3) ? 1 : -1),
                                  "char3-97: orbit sign mismatch");
                }
                cur = GF3_12::frob3(cur);
            }
        }
        num_orbits = static_cast<uint32_t>(orbit_rep.size());
    }

    // Find a root t_img(X) in GF(3)[X]/(I97(X)) of f_curve(T) = T^97 + T^12 + 2 = 0
    // Using GF(3^97) arithmetic directly inside L = GF(3)[X]/(I97) (bit-sliced poly over L[T])
    // Even simpler: compute roots via Berlekamp/Cantor-Zassenhaus in GF(3^97)[T]!
    void compute_t_img() {
        // Represent elements of L = GF(3)[X]/(I97(X)) as bit-sliced 2x64-bit limbs (since M=97 <= 128!)
        struct LEl {
            uint64_t lo[2]{};
            uint64_t hi[2]{};
            bool is_zero() const { return (lo[0] | lo[1] | hi[0] | hi[1]) == 0; }
            bool is_one() const { return lo[0] == 1 && lo[1] == 0 && hi[0] == 0 && hi[1] == 0; }
            bool operator==(const LEl& o) const {
                return lo[0] == o.lo[0] && lo[1] == o.lo[1] && hi[0] == o.hi[0] && hi[1] == o.hi[1];
            }
            static LEl zero() { return LEl{}; }
            static LEl one() { LEl r; r.lo[0] = 1; return r; }
            static LEl two() { LEl r; r.hi[0] = 1; return r; }
            LEl neg() const { return LEl{{hi[0], hi[1]}, {lo[0], lo[1]}}; }
            static LEl add(const LEl& a, const LEl& b) {
                LEl r;
                f3_word_add(a.lo[0], a.hi[0], b.lo[0], b.hi[0], r.lo[0], r.hi[0]);
                f3_word_add(a.lo[1], a.hi[1], b.lo[1], b.hi[1], r.lo[1], r.hi[1]);
                return r;
            }
            static LEl sub(const LEl& a, const LEl& b) { return add(a, b.neg()); }
        };

        // Precompute I97 bit-sliced for fast reduction
        LEl I_lo_part; // -(I97 - X^97) mod 3 (so X^97 == I_lo_part)
        for (int i = 0; i < M; ++i) {
            int c = I97_COEFFS[i] - '0';
            int nc = (3 - c) % 3; // negate
            if (nc == 1) I_lo_part.lo[i >> 6] |= (uint64_t(1) << (i & 63));
            else if (nc == 2) I_lo_part.hi[i >> 6] |= (uint64_t(1) << (i & 63));
        }

        auto shl1_mod = [&](const LEl& a) -> LEl {
            // Multiply a by X mod I97
            int top1 = (a.lo[1] >> 32) & 1u; // bit 96 = bit 32 of limb 1
            int top2 = (a.hi[1] >> 32) & 1u;
            LEl r;
            r.lo[1] = ((a.lo[1] << 1) | (a.lo[0] >> 63)) & ((uint64_t(1) << 33) - 1);
            r.lo[0] = a.lo[0] << 1;
            r.hi[1] = ((a.hi[1] << 1) | (a.hi[0] >> 63)) & ((uint64_t(1) << 33) - 1);
            r.hi[0] = a.hi[0] << 1;
            if (top1) r = LEl::add(r, I_lo_part);
            else if (top2) r = LEl::add(r, I_lo_part.neg());
            return r;
        };

        auto l_mul = [&](const LEl& a, const LEl& b) -> LEl {
            LEl res = LEl::zero();
            LEl cur = a;
            for (int i = 0; i < M; ++i) {
                int w = i >> 6, bt = i & 63;
                if ((b.lo[w] >> bt) & 1u) res = LEl::add(res, cur);
                else if ((b.hi[w] >> bt) & 1u) res = LEl::sub(res, cur);
                cur = shl1_mod(cur);
            }
            return res;
        };

        auto l_cube = [&](const LEl& a) -> LEl { return l_mul(l_mul(a, a), a); };

        auto l_inv = [&](const LEl& z) -> LEl {
            // Itoh-Tsujii in L: z^(3^97 - 2)
            LEl w = l_cube(l_mul(z, z)); // z^6
            auto frob = [&](LEl x, int k) {
                for (int i = 0; i < k; ++i) x = l_cube(x);
                return x;
            };
            auto prod3 = [&](auto&& self, int cnt) -> LEl {
                if (cnt == 1) return w;
                int half = cnt >> 1;
                LEl p = self(self, half);
                LEl res = l_mul(p, frob(p, half));
                if (cnt & 1) res = l_mul(w, l_cube(res));
                return res;
            };
            return l_mul(z, prod3(prod3, M - 1));
        };

        // Polynomials in L[T]
        using LPoly = std::vector<LEl>;
        auto lp_trim = [](LPoly& p) { while (!p.empty() && p.back().is_zero()) p.pop_back(); };
        auto lp_sub = [&](const LPoly& a, const LPoly& b) {
            size_t n = std::max(a.size(), b.size());
            LPoly r(n);
            for (size_t i = 0; i < n; ++i) {
                r[i] = LEl::sub(i < a.size() ? a[i] : LEl::zero(), i < b.size() ? b[i] : LEl::zero());
            }
            lp_trim(r);
            return r;
        };
        auto lp_mul = [&](const LPoly& a, const LPoly& b) {
            if (a.empty() || b.empty()) return LPoly{};
            LPoly r(a.size() + b.size() - 1);
            for (size_t i = 0; i < a.size(); ++i) {
                if (a[i].is_zero()) continue;
                for (size_t j = 0; j < b.size(); ++j) {
                    if (b[j].is_zero()) continue;
                    r[i + j] = LEl::add(r[i + j], l_mul(a[i], b[j]));
                }
            }
            lp_trim(r);
            return r;
        };
        auto lp_mod = [&](LPoly a, const LPoly& b) {
            lp_trim(a);
            int db = static_cast<int>(b.size()) - 1;
            LEl inv_lc = l_inv(b.back());
            while (static_cast<int>(a.size()) - 1 >= db) {
                int sh = static_cast<int>(a.size()) - 1 - db;
                LEl co = l_mul(a.back(), inv_lc);
                for (int i = 0; i <= db; ++i) {
                    if (!b[i].is_zero()) a[sh + i] = LEl::sub(a[sh + i], l_mul(co, b[i]));
                }
                lp_trim(a);
            }
            return a;
        };
        auto lp_gcd = [&](LPoly a, LPoly b) {
            lp_trim(a); lp_trim(b);
            while (!b.empty()) {
                LPoly r = lp_mod(a, b);
                a = std::move(b);
                b = std::move(r);
            }
            if (!a.empty()) {
                LEl inv_lc = l_inv(a.back());
                for (auto& c : a) c = l_mul(c, inv_lc);
            }
            return a;
        };
        auto lp_cube_mod = [&](const LPoly& a, const LPoly& m) {
            if (a.empty()) return LPoly{};
            LPoly r(3 * (a.size() - 1) + 1);
            for (size_t i = 0; i < a.size(); ++i) {
                if (!a[i].is_zero()) r[3 * i] = l_cube(a[i]);
            }
            lp_trim(r);
            return lp_mod(r, m);
        };

        // f(T) = T^97 + T^12 + 2 splits into 97 linear factors over L = GF(3^97)!
        LPoly f(M + 1);
        f[M] = LEl::one();
        f[12] = LEl::one();
        f[0] = LEl::two();

        // Cantor-Zassenhaus: split f until deg == 1 using (T + alpha)^((3^97 - 1)/2) - 1 mod f
        // Notice (T + alpha)^((3^97 - 1)/2) = prod_{j=0}^{96} (T + alpha)^(3^j) mod f!
        std::mt19937_64 rng(0x123456789abcdef0ULL);
        while (f.size() > 2) {
            // Random alpha in L
            LEl alpha;
            for (int i = 0; i < M; ++i) {
                uint64_t r = rng() % 3;
                if (r == 1) alpha.lo[i >> 6] |= (uint64_t(1) << (i & 63));
                else if (r == 2) alpha.hi[i >> 6] |= (uint64_t(1) << (i & 63));
            }
            LPoly cur = {alpha, LEl::one()}; // T + alpha
            LPoly prod = cur;
            for (int j = 1; j < M; ++j) {
                cur = lp_cube_mod(cur, f);
                prod = lp_mod(lp_mul(prod, cur), f);
            }
            LPoly g = lp_gcd(lp_sub(prod, LPoly{LEl::one()}), f);
            if (g.size() > 1 && g.size() < f.size()) {
                // Keep smaller factor for speed!
                if (2 * (g.size() - 1) <= f.size() - 1) {
                    f = std::move(g);
                } else {
                    // f = f / g
                    LPoly rem = f;
                    int dg = static_cast<int>(g.size()) - 1;
                    LPoly q(rem.size() - dg);
                    LEl inv_lc = l_inv(g.back());
                    while (static_cast<int>(rem.size()) - 1 >= dg) {
                        int sh = static_cast<int>(rem.size()) - 1 - dg;
                        LEl co = l_mul(rem.back(), inv_lc);
                        q[sh] = co;
                        for (int i = 0; i <= dg; ++i) {
                            rem[sh + i] = LEl::sub(rem[sh + i], l_mul(co, g[i]));
                        }
                        lp_trim(rem);
                    }
                    f = std::move(q);
                }
            }
        }
        CHAR3_REQUIRE(f.size() == 2 && f[1].is_one(), "char3-97: compute_t_img failed");
        LEl root = f[0].neg(); // T - root = 0 => root = -f[0]

        // Convert root into Poly12 over GF(3) subset of GF(3^12)
        t_img.c.assign(M, GF3_12::ZERO);
        for (int i = 0; i < M; ++i) {
            int w = i >> 6, bt = i & 63;
            if ((root.lo[w] >> bt) & 1u) t_img.c[i] = GF3_12::ONE;
            else if ((root.hi[w] >> bt) & 1u) t_img.c[i] = GF3_12::TWO;
        }
        t_img.trim();

        // Precompute t_pows[i] = t_img^i mod I97 for i = 0..96 and verify t_img^97 + t_img^12 + 2 == 0
        t_pows.resize(M);
        t_pows[0] = Poly12::constant(GF3_12::ONE);
        t_pows[1] = t_img;
        for (int i = 2; i < M; ++i) {
            t_pows[i] = Poly12::mulmod(t_pows[i - 1], t_img, I_poly);
        }
        Poly12 t97 = Poly12::mulmod(t_pows[M - 1], t_img, I_poly);
        Poly12 chk = Poly12::add(Poly12::add(t97, t_pows[12]), Poly12::constant(GF3_12::TWO));
        CHAR3_REQUIRE(chk.is_zero(), "char3-97: t_img root verification failed");
    }
};

} // namespace char3
