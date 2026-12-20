#pragma once

#include "gf3_12.hpp"
#include "gf3m.hpp"
#include "pairing3.hpp"

#include <array>
#include <cassert>
#include <cstdint>
#include <random>
#include <vector>

namespace char3 {

// ============================================================================
// Frobenius representation for char3-163 (First Blood target):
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

    // Find a root t_img(X) in GF(9)[X]/(X^163 + X^82 - sigma) of T^163 + 2*T^59 + 1 = 0
    void compute_t_img() {
        // Bit-sliced GF(9)[X]/(X^163 + X^82 - sigma): re + im * sigma, each in 3x64-bit bit-sliced GF(3)
        constexpr uint64_t G3_TOP_MASK = (uint64_t(1) << 35) - 1; // 163 - 128 = 35
        struct G3 {
            uint64_t lo[3]{}, hi[3]{};
            bool is_zero() const { return (lo[0]|lo[1]|lo[2]|hi[0]|hi[1]|hi[2]) == 0; }
            bool operator==(const G3& o) const {
                return lo[0]==o.lo[0]&&lo[1]==o.lo[1]&&lo[2]==o.lo[2]&&hi[0]==o.hi[0]&&hi[1]==o.hi[1]&&hi[2]==o.hi[2];
            }
            G3 neg() const { return G3{{hi[0], hi[1], hi[2]}, {lo[0], lo[1], lo[2]}}; }
            static G3 add(const G3& a, const G3& b) {
                G3 r;
                for (int i = 0; i < 3; ++i) f3_word_add(a.lo[i], a.hi[i], b.lo[i], b.hi[i], r.lo[i], r.hi[i]);
                return r;
            }
            static G3 sub(const G3& a, const G3& b) { return add(a, b.neg()); }
        };
        struct LEl {
            G3 re, im; // re + im * sigma (sigma^2 = -1)
            bool is_zero() const { return re.is_zero() && im.is_zero(); }
            bool is_one() const {
                return im.is_zero() && re.lo[0]==1 && re.lo[1]==0 && re.lo[2]==0 &&
                       re.hi[0]==0 && re.hi[1]==0 && re.hi[2]==0;
            }
            static LEl zero() { return LEl{}; }
            static LEl one() { LEl r; r.re.lo[0] = 1; return r; }
            static LEl two() { LEl r; r.re.hi[0] = 1; return r; }
            LEl neg() const { return LEl{re.neg(), im.neg()}; }
            static LEl add(const LEl& a, const LEl& b) { return LEl{G3::add(a.re, b.re), G3::add(a.im, b.im)}; }
            static LEl sub(const LEl& a, const LEl& b) { return LEl{G3::sub(a.re, b.re), G3::sub(a.im, b.im)}; }
        };

        // Multiply by X mod (X^163 + X^82 - sigma) => X^163 = 2*X^82 + sigma
        auto shl1_mod = [](const LEl& a) -> LEl {
            auto top_trit = [](const G3& g) -> int {
                if ((g.lo[2] >> 34) & 1u) return 1;
                if ((g.hi[2] >> 34) & 1u) return 2;
                return 0;
            };
            auto shl1_g3 = [](const G3& g) -> G3 {
                G3 r;
                r.lo[2] = ((g.lo[2] << 1) | (g.lo[1] >> 63)) & G3_TOP_MASK;
                r.lo[1] = (g.lo[1] << 1) | (g.lo[0] >> 63);
                r.lo[0] = g.lo[0] << 1;
                r.hi[2] = ((g.hi[2] << 1) | (g.hi[1] >> 63)) & G3_TOP_MASK;
                r.hi[1] = (g.hi[1] << 1) | (g.hi[0] >> 63);
                r.hi[0] = g.hi[0] << 1;
                return r;
            };
            auto add_trit_at = [](G3& g, int pos, int t) {
                if (t == 0) return;
                int w = pos >> 6, b = pos & 63;
                uint64_t mask = uint64_t(1) << b;
                uint64_t b0 = (t == 1) ? mask : 0, b1 = (t == 2) ? mask : 0;
                f3_word_add(g.lo[w], g.hi[w], b0, b1, g.lo[w], g.hi[w]);
            };
            int tr = top_trit(a.re);
            int ti = top_trit(a.im);
            LEl r{shl1_g3(a.re), shl1_g3(a.im)};
            // (tr + ti*sigma) * (2*X^82 + sigma) = (2*tr + 2*ti*sigma)*X^82 + (-ti + tr*sigma)
            if (tr) {
                add_trit_at(r.re, 82, (2 * tr) % 3);
                add_trit_at(r.im, 0, tr);
            }
            if (ti) {
                add_trit_at(r.im, 82, (2 * ti) % 3);
                add_trit_at(r.re, 0, (3 - ti) % 3);
            }
            return r;
        };

        auto mul_sigma = [](const LEl& a) -> LEl { return LEl{a.im.neg(), a.re}; };

        auto l_mul = [&](const LEl& a, const LEl& b) -> LEl {
            LEl res = LEl::zero();
            LEl cur = a;
            LEl cur_s = mul_sigma(a);
            for (int i = 0; i < M; ++i) {
                int w = i >> 6, bt = i & 63;
                if ((b.re.lo[w] >> bt) & 1u) res = LEl::add(res, cur);
                else if ((b.re.hi[w] >> bt) & 1u) res = LEl::sub(res, cur);
                if ((b.im.lo[w] >> bt) & 1u) res = LEl::add(res, cur_s);
                else if ((b.im.hi[w] >> bt) & 1u) res = LEl::sub(res, cur_s);
                cur = shl1_mod(cur);
                cur_s = mul_sigma(cur);
            }
            return res;
        };

        // Fast cubing in L = GF(9)[X]/(X^163 + X^82 - sigma) via spread3 + trinomial reduction!
        // Note: (re + im*sigma)^3 = re(X^3) - im(X^3)*sigma (since sigma^3 = -sigma)!
        auto l_cube = [&](const LEl& a) -> LEl {
            // Simple cube via l_mul for 100% certainty (only called ~500 times during startup? No, use fast spread3!)
            const auto& tbl = spread3_table();
            // Spread bits of re and im into 9-word (576-bit) buffers, then reduce mod X^163 = 2*X^82 + sigma
            uint64_t r0[9] = {}, r1[9] = {}, i0[9] = {}, i1[9] = {};
            for (int bi = 0; bi < 21; ++bi) {
                int w = bi >> 3, sh = (bi & 7) << 3;
                int bp = bi * 24, dw = bp >> 6, db = bp & 63;
                auto put = [&](uint64_t (&dst)[9], uint32_t x) {
                    if (!x) return;
                    uint64_t s = tbl[x];
                    dst[dw] |= (s << db);
                    if (db > 40) dst[dw + 1] |= (s >> (64 - db));
                };
                put(r0, (a.re.lo[w] >> sh) & 0xffu);
                put(r1, (a.re.hi[w] >> sh) & 0xffu);
                // -im(X^3) => swap lo/hi of im!
                put(i0, (a.im.hi[w] >> sh) & 0xffu);
                put(i1, (a.im.lo[w] >> sh) & 0xffu);
            }
            // Reduce bits >= 163 downward using X^k = 2*X^(k-81) + sigma*X^(k-163)
            for (int pos = 3 * (M - 1); pos >= M; --pos) {
                int w = pos >> 6, b = pos & 63;
                int tr = ((r0[w] >> b) & 1u) ? 1 : (((r1[w] >> b) & 1u) ? 2 : 0);
                int ti = ((i0[w] >> b) & 1u) ? 1 : (((i1[w] >> b) & 1u) ? 2 : 0);
                if (!tr && !ti) continue;
                auto add_at = [](uint64_t (&d0)[9], uint64_t (&d1)[9], int p, int t) {
                    if (!t) return;
                    int ww = p >> 6, bb = p & 63;
                    uint64_t m = uint64_t(1) << bb;
                    f3_word_add(d0[ww], d1[ww], (t == 1) ? m : 0, (t == 2) ? m : 0, d0[ww], d1[ww]);
                };
                if (tr) {
                    add_at(r0, r1, pos - 81, (2 * tr) % 3);
                    add_at(i0, i1, pos - 163, tr);
                }
                if (ti) {
                    add_at(i0, i1, pos - 81, (2 * ti) % 3);
                    add_at(r0, r1, pos - 163, (3 - ti) % 3);
                }
            }
            LEl out;
            for (int k = 0; k < 3; ++k) {
                out.re.lo[k] = r0[k]; out.re.hi[k] = r1[k];
                out.im.lo[k] = i0[k]; out.im.hi[k] = i1[k];
            }
            out.re.lo[2] &= G3_TOP_MASK; out.re.hi[2] &= G3_TOP_MASK;
            out.im.lo[2] &= G3_TOP_MASK; out.im.hi[2] &= G3_TOP_MASK;
            return out;
        };

        auto l_frob = [&](LEl x, int k) {
            for (int i = 0; i < k; ++i) x = l_cube(x);
            return x;
        };

        // Inversion in L = GF(3^326): z^(3^326 - 2) = z * (z^6)^((3^325 - 1)/2)
        auto l_inv = [&](const LEl& z) -> LEl {
            LEl w = l_cube(l_mul(z, z));
            auto prod3 = [&](auto&& self, int cnt) -> LEl {
                if (cnt == 1) return w;
                int half = cnt >> 1;
                LEl p = self(self, half);
                LEl res = l_mul(p, l_frob(p, half));
                if (cnt & 1) res = l_mul(w, l_cube(res));
                return res;
            };
            return l_mul(z, prod3(prod3, 2 * M - 1));
        };

        using LPoly = std::vector<LEl>;
        auto lp_trim = [](LPoly& p) { while (!p.empty() && p.back().is_zero()) p.pop_back(); };
        auto lp_sub = [&](const LPoly& a, const LPoly& b) {
            size_t n = std::max(a.size(), b.size());
            LPoly r(n);
            for (size_t i = 0; i < n; ++i)
                r[i] = LEl::sub(i < a.size() ? a[i] : LEl::zero(), i < b.size() ? b[i] : LEl::zero());
            lp_trim(r);
            return r;
        };
        auto lp_divmod = [&](LPoly a, const LPoly& b) -> std::pair<LPoly, LPoly> {
            lp_trim(a);
            int db = static_cast<int>(b.size()) - 1;
            if (static_cast<int>(a.size()) - 1 < db) return {{}, a};
            LPoly q(a.size() - db);
            LEl inv_lc = l_inv(b.back());
            while (static_cast<int>(a.size()) - 1 >= db) {
                int sh = static_cast<int>(a.size()) - 1 - db;
                LEl co = l_mul(a.back(), inv_lc);
                q[sh] = co;
                for (int i = 0; i <= db; ++i)
                    if (!b[i].is_zero()) a[sh + i] = LEl::sub(a[sh + i], l_mul(co, b[i]));
                lp_trim(a);
            }
            lp_trim(q);
            return {q, a};
        };
        auto lp_mod = [&](const LPoly& a, const LPoly& b) { return lp_divmod(a, b).second; };
        auto lp_gcd = [&](LPoly a, LPoly b) {
            lp_trim(a); lp_trim(b);
            while (!b.empty()) {
                LPoly r = lp_mod(a, b);
                a = std::move(b); b = std::move(r);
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
            for (size_t i = 0; i < a.size(); ++i)
                if (!a[i].is_zero()) r[3 * i] = l_cube(a[i]);
            lp_trim(r);
            return lp_mod(r, m);
        };

        // f(T) = T^163 + 2*T^59 + 1 splits into 163 roots in GF(3^163) subset of L = GF(3^326)
        LPoly f(M + 1);
        f[163] = LEl::one();
        f[59] = LEl::two();
        f[0] = LEl::one();

        // Fast characteristic-3 Trace split (ZERO lp_mul calls!):
        // For random alpha in GF(3^163), Tr(alpha * T) = sum_{j=0}^{162} (alpha * T)^(3^j) mod f
        // takes values in GF(3) = {0, 1, 2} on every root of f, splitting f in 3 pieces per step!
        std::mt19937_64 rng(0x163163163abcdef0ULL);
        auto lp_add = [&](const LPoly& a, const LPoly& b) {
            size_t n = std::max(a.size(), b.size());
            LPoly r(n);
            for (size_t i = 0; i < n; ++i)
                r[i] = LEl::add(i < a.size() ? a[i] : LEl::zero(), i < b.size() ? b[i] : LEl::zero());
            lp_trim(r);
            return r;
        };
        while (f.size() > 2) {
            LEl beta;
            for (int i = 0; i < M; ++i) {
                uint64_t r1 = rng() % 3, r2 = rng() % 3;
                int w = i >> 6, bt = i & 63;
                if (r1 == 1) beta.re.lo[w] |= (uint64_t(1) << bt);
                else if (r1 == 2) beta.re.hi[w] |= (uint64_t(1) << bt);
                if (r2 == 1) beta.im.lo[w] |= (uint64_t(1) << bt);
                else if (r2 == 2) beta.im.hi[w] |= (uint64_t(1) << bt);
            }
            LEl alpha = LEl::add(beta, l_frob(beta, M));
            if (alpha.is_zero()) continue;

            // Tr(alpha * T) = sum_{j=0}^{162} (alpha * T)^(3^j) mod f
            LPoly cur = {LEl::zero(), alpha};
            LPoly tr = cur;
            for (int j = 1; j < M; ++j) {
                cur = lp_cube_mod(cur, f);
                tr = lp_add(tr, cur);
            }
            LPoly best;
            for (int c = 0; c < 3; ++c) {
                LPoly tr_c = tr;
                if (c == 1) tr_c = lp_sub(tr_c, LPoly{LEl::one()});
                else if (c == 2) tr_c = lp_sub(tr_c, LPoly{LEl::two()});
                LPoly g = lp_gcd(tr_c, f);
                if (g.size() > 1 && g.size() < f.size()) {
                    if (best.empty() || g.size() < best.size()) best = std::move(g);
                }
            }
            if (!best.empty()) f = std::move(best);
        }
        CHAR3_REQUIRE(f.size() == 2 && f[1].is_one(), "char3-163: compute_t_img failed");
        LEl root = f[0].neg();

        // Convert root (GF(9) poly) into Poly12
        const auto& F12 = GF3_12::instance();
        t_img.c.assign(M, GF3_12::ZERO);
        for (int i = 0; i < M; ++i) {
            int w = i >> 6, bt = i & 63;
            int tr = ((root.re.lo[w] >> bt) & 1u) ? 1 : (((root.re.hi[w] >> bt) & 1u) ? 2 : 0);
            int ti = ((root.im.lo[w] >> bt) & 1u) ? 1 : (((root.im.hi[w] >> bt) & 1u) ? 2 : 0);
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
