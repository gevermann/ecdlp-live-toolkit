#pragma once

#include "gf3_12.hpp"
#include "gf3m.hpp"
#include "pairing3.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace char3 {

// ============================================================================
// Frobenius representation for char3-163:
//   Base field: GF(3^12) = GF(q^3) with q = 3^4 = 81
//   h0(X) = sigma (root of sigma^2 = -1 in GF(9), log = 132860)
//   h1(X) = X^2 + X = X*(X + 1) in GF(3)[X]
//   I163(X) = X*h1(X^81) - h0(X^81) = X^163 + X^82 - sigma  (irreducible trinomial over GF(9)!)
//   Field: GF(3^(12*163)) = GF(3^12)[X] / (I163(X)), containing GF(3^(6*163)) = GF(3^6)[X] / (I163(X))
//
// 6-fold Galois symmetry over GF(9):
//   Phi_2(z) = z^(3^(2*163)) fixes X (since I163 in GF(9)[X]) and maps a -> a^9 on GF(3^12)
//   (because 2*163 = 326 == 2 mod 12).
//   Since n = 3^163 + 3^82 + 1 divides 3^(3*163) + 1:
//     3^(3*163) == -1 (mod n),  3^(6*163) == +1 (mod n).
//   So the 6 Frobenius powers 3^(2*163*j) mod n (j = 0..5) take ONLY 3 values (all positive!):
//     j in {0, 3} -> c_0 = 1
//     j in {1, 4} -> c_1 = 3^(2*163) mod n
//     j in {2, 5} -> c_2 = 3^(4*163) == -3^163 mod n
//   Elements a in GF(81) (which includes GF(3), GF(9)) satisfy log(X - a) == 0 mod n.
//   Remaining elements collapse into 88,680 orbits (240 of size 3 + 88,440 of size 6).
// ============================================================================
struct Char3_163FrobRep {
    static constexpr int M = 163;
    static constexpr uint32_t Q_SMALL = 81;
    static constexpr uint32_t SIGMA = GF3_12::QM1 / 4; // 132860: sigma^2 = -1, in GF(9)
    // Precomputed root t_img(X) in GF(9)[X]/(I163) of T^163 + 2*T^59 + 1 = 0 (digit d = re + 3*im; verified at startup)
    static constexpr const char* T_IMG_163_COEFFS =
        "0340522806460037512126523756467711420178050332511212555734182720045660534226536270460367143754717674858766817408876730660547306714443376627271847400502236017102272";
    static_assert(std::string_view(T_IMG_163_COEFFS).size() == static_cast<size_t>(M),
                  "T_IMG_163_COEFFS length must equal M");

    Poly12 I_poly;
    Poly12 h0_poly; // sigma
    Poly12 h1_poly; // X^2 + X

    // Bluher splitting polynomial X^82 + B*X + B over GF(3^12) (B = ONE)
    uint32_t bluher_B = GF3_12::ONE;
    std::array<uint32_t, 82> bluher_roots{};

    // Isomorphism phi: GF(3^(6*163)) -> GF(3^6)[X]/(I163)
    uint32_t sigma_img = SIGMA;
    uint32_t rho_img = GF3_12::ZERO; // root of Z^3 - Z - 2 = 0 in GF(3^3)
    Poly12 t_img;                    // root of T^163 + 2*T^59 + 1 = 0 in GF(9)[X]/(I163)
    std::vector<Poly12> t_pows;      // t_pows[i] = t_img^i mod I163 for i = 0..162

    // 6-fold Galois orbit table for B1 = {X - a : a in GF(3^12)}
    // Note: ALL signs are +1! Multiplier is simply mult_bucket[orbit_bucket[a]] in {1, c2, -c1} mod n!
    uint32_t num_orbits = 0;
    std::vector<int32_t> orbit_id;     // -1 iff a in GF(81)
    std::vector<uint8_t> orbit_bucket; // 0, 1, 2
    std::vector<uint32_t> orbit_rep;

    U320 n_mod;
    U320 b_mult[3]; // b_mult[0] = 1, b_mult[1] = 3^(2*163) mod n, b_mult[2] = -3^163 mod n

    Char3_163FrobRep(bool need_isomorphism = true) {
        const auto& F = GF3_12::instance();
        n_mod = Char3Curve<Char3_163Cfg>::n_order();
        U320 p163 = U320::pow_mod(U320(3), U320(M), n_mod);
        U320 p326 = U320::mul_mod(p163, p163, n_mod);
        U320 p489 = U320::mul_mod(p326, p163, n_mod);
        CHAR3_REQUIRE(p489 == U320::sub(n_mod, U320(1)), "char3-163: 3^(3*163) != -1 mod n");

        b_mult[0] = U320(1);
        b_mult[1] = p326;
        b_mult[2] = U320::sub(n_mod, p163); // 3^(4*163) == -3^163 mod n
        CHAR3_REQUIRE(U320::mul_mod(b_mult[1], b_mult[1], n_mod) == b_mult[2],
                      "char3-163: b_mult[1]^2 != b_mult[2]");
        CHAR3_REQUIRE(U320::mul_mod(b_mult[2], b_mult[1], n_mod) == U320(1),
                      "char3-163: b_mult[2]*b_mult[1] != 1");

        // Build I163(X) = X^163 + X^82 - sigma, h0 = sigma, h1 = X^2 + X
        I_poly.c.assign(M + 1, GF3_12::ZERO);
        I_poly.c[163] = GF3_12::ONE;
        I_poly.c[82] = GF3_12::ONE;
        I_poly.c[0] = GF3_12::neg(SIGMA);

        h0_poly = Poly12::constant(SIGMA);
        h1_poly = Poly12({GF3_12::ZERO, GF3_12::ONE, GF3_12::ONE}); // X^2 + X

        // Find Bluher B = ONE roots
        find_bluher_B();

        // Build 6-fold Galois orbit table
        build_orbits();
        CHAR3_REQUIRE(num_orbits == 88680, "char3-163: unexpected orbit count");

        // Find root of rho^3 - rho - 2 = 0 in GF(3^3) (since char3-163 has b = 2 = -1)
        rho_img = GF3_12::ZERO;
        for (uint32_t k = 0; k < 26; ++k) {
            uint32_t r = k * GF3_12::STEP_GF27;
            uint32_t val = F.sub(F.sub(GF3_12::cube(r), r), GF3_12::TWO);
            if (val == GF3_12::ZERO) {
                rho_img = r;
                break;
            }
        }
        CHAR3_REQUIRE(rho_img != GF3_12::ZERO && GF3_12::is_in_gf729(rho_img),
                      "char3-163: failed to find rho in GF(729)");

        if (need_isomorphism) {
            compute_t_img();
        }
    }

    struct RawRelation {
        uint32_t a, b, c;
        std::array<uint32_t, 82> lhs_roots;
        std::array<uint32_t, 3> rhs_roots;
    };

    // Attempt to generate a degree-1 relation from (a, b) with a != 0 and b != a^81.
    // RHS numerator for h0 = sigma, h1 = Y^2 + Y:
    //   Y*sigma + a*Y*(Y^2 + Y) + b*sigma + c*(Y^2 + Y)
    //   = a*Y^3 + (a + c)*Y^2 + (c + sigma)*Y + b*sigma
    bool try_relation(uint32_t a, uint32_t b, RawRelation& rel) const {
        const auto& F = GF3_12::instance();
        if (a == GF3_12::ZERO) return false;
        uint32_t a81 = GF3_12::frob81(a);
        uint32_t denom = F.sub(b, a81);
        if (denom == GF3_12::ZERO) return false;

        uint32_t denom82 = GF3_12::mul(GF3_12::frob81(denom), denom);
        uint32_t c_minus_ab = GF3_12::inv_frob81(GF3_12::div(denom82, bluher_B));
        if (c_minus_ab == GF3_12::ZERO) return false;
        uint32_t c = F.add(c_minus_ab, GF3_12::mul(a, b));

        uint32_t inv_a = GF3_12::inv(a);
        uint32_t c2 = F.add(GF3_12::ONE, GF3_12::mul(c, inv_a));             // 1 + c/a
        uint32_t c1 = GF3_12::mul(F.add(c, SIGMA), inv_a);                   // (c + sigma)/a
        uint32_t c0 = GF3_12::mul(GF3_12::mul(b, SIGMA), inv_a);             // (b * sigma)/a

        uint32_t y_roots[3];
        if (F.roots_deg3(c2, c1, c0, y_roots) != 3) return false;

        rel.a = a; rel.b = b; rel.c = c;
        uint32_t scale = GF3_12::div(c_minus_ab, denom);
        for (int i = 0; i < 82; ++i) {
            rel.lhs_roots[i] = F.sub(GF3_12::mul(scale, bluher_roots[i]), a);
        }
        for (int j = 0; j < 3; ++j) {
            rel.rhs_roots[j] = GF3_12::inv_frob81(y_roots[j]);
        }
        return true;
    }

    bool verify_raw_relation(const RawRelation& rel) const {
        Poly12 lhs = Poly12::constant(GF3_12::ONE);
        for (int i = 0; i < 82; ++i) {
            lhs = Poly12::mulmod(lhs, Poly12::linear(GF3_12::neg(rel.lhs_roots[i])), I_poly);
        }
        Poly12 x81 = Poly12::frob_pow_mod(Poly12::x(), 4, I_poly);
        Poly12 h1_y = Poly12::add(Poly12::mulmod(x81, x81, I_poly), x81); // Y^2 + Y
        Poly12 rhs_prod = Poly12::constant(GF3_12::ONE);
        for (int j = 0; j < 3; ++j) {
            rhs_prod = Poly12::mulmod(rhs_prod, Poly12::linear(GF3_12::neg(rel.rhs_roots[j])), I_poly);
        }
        Poly12 rhs_num = Poly12::scalar_mul(Poly12::frob_pow_mod(rhs_prod, 4, I_poly), rel.a);
        return Poly12::mulmod(lhs, h1_y, I_poly) == rhs_num;
    }

    Poly12 map_pairing_element(const GF3_6m<Char3_163Cfg>& z) const {
        CHAR3_REQUIRE(t_pows.size() == static_cast<size_t>(M),
                      "char3-163: map_pairing_element requires need_isomorphism=true");
        const auto& F = GF3_12::instance();
        auto map_base = [&](const GF3m<Char3_163Cfg>& a) -> Poly12 {
            std::vector<uint32_t> acc(M, GF3_12::ZERO);
            for (int i = 0; i < M; ++i) {
                int tr = a.coeff(i);
                if (tr == 0) continue;
                const auto& tp = t_pows[i];
                if (tr == 1) {
                    for (size_t j = 0; j < tp.c.size(); ++j)
                        if (tp.c[j] != GF3_12::ZERO) acc[j] = F.add(acc[j], tp.c[j]);
                } else {
                    for (size_t j = 0; j < tp.c.size(); ++j)
                        if (tp.c[j] != GF3_12::ZERO) acc[j] = F.sub(acc[j], tp.c[j]);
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

private:
    void find_bluher_B() {
        const auto& F = GF3_12::instance();
        bluher_B = GF3_12::ONE;
        int cnt = 0;
        for (uint32_t x = 0; x < GF3_12::Q; ++x) {
            uint32_t x82 = GF3_12::mul(GF3_12::frob81(x), x);
            if (F.add(F.add(x82, x), GF3_12::ONE) == GF3_12::ZERO) {
                bluher_roots[cnt++] = x;
            }
        }
        CHAR3_REQUIRE(cnt == 82, "char3-163: expected 82 Bluher roots");
    }

    void build_orbits() {
        orbit_id.assign(GF3_12::Q, -1);
        orbit_bucket.assign(GF3_12::Q, 0);
        orbit_rep.clear();

        // Only a in GF(81) has log(X - a) == 0 mod n (since I163 in GF(9)[X], compositum with GF(27) is GF(3^(6*163)))
        for (uint32_t a = 0; a < GF3_12::Q; ++a) {
            if (orbit_id[a] != -1) continue;
            if (GF3_12::is_in_gf81(a)) continue;

            int32_t oid = static_cast<int32_t>(orbit_rep.size());
            orbit_rep.push_back(a);

            uint32_t cur = a;
            for (int j = 0; j < 6; ++j) {
                uint8_t bk = static_cast<uint8_t>(j % 3);
                if (orbit_id[cur] == -1) {
                    orbit_id[cur] = oid;
                    orbit_bucket[cur] = bk;
                } else {
                    CHAR3_REQUIRE(orbit_id[cur] == oid, "char3-163: orbit id mismatch");
                    CHAR3_REQUIRE(orbit_bucket[cur] == bk, "char3-163: orbit bucket mismatch");
                }
                cur = GF3_12::frob9(cur);
            }
        }
        num_orbits = static_cast<uint32_t>(orbit_rep.size());
    }

    // Load and algebraically verify t_img(X) in GF(9)[X]/(X^163 + X^82 - sigma) of T^163 + 2*T^59 + 1 == 0
    void compute_t_img() {
        const auto& F12 = GF3_12::instance();
        t_img.c.assign(M, GF3_12::ZERO);
        for (int i = 0; i < M; ++i) {
            int d = T_IMG_163_COEFFS[i] - '0';
            CHAR3_REQUIRE(d >= 0 && d <= 8, "char3-163: invalid T_IMG_163_COEFFS digit");
            int tr = d % 3;
            int ti = d / 3;
            uint32_t v = GF3_12::from_gf3(tr);
            if (ti == 1) v = F12.add(v, SIGMA);
            else if (ti == 2) v = F12.sub(v, SIGMA);
            t_img.c[i] = v;
        }
        t_img.trim();

        t_pows.resize(M);
        t_pows[0] = Poly12::constant(GF3_12::ONE);
        t_pows[1] = t_img;
        for (int i = 2; i < M; ++i) t_pows[i] = Poly12::mulmod(t_pows[i - 1], t_img, I_poly);
        Poly12 t163 = Poly12::mulmod(t_pows[M - 1], t_img, I_poly);
        Poly12 chk = Poly12::add(Poly12::add(t163, Poly12::scalar_mul(t_pows[59], GF3_12::TWO)),
                                 Poly12::constant(GF3_12::ONE));
        CHAR3_REQUIRE(chk.is_zero(), "char3-163: t_img root verification failed");
    }
};

} // namespace char3
