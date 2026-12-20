#include "descent_163.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <random>

using namespace char3;

int main() try {
    auto t0 = std::chrono::steady_clock::now();
    Char3_163FrobRep rep(/*need_isomorphism=*/true);
    double init_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[PASS] Char3_163FrobRep(true) initialized in %.2fs (deg(t_img)=%d, orbits=%u)\n",
                init_sec, rep.t_img.deg(), rep.num_orbits);

    // 1. Verify pairing isomorphism phi: GF(3^(6*163)) -> GF(3^6)[X]/(I163)
    using Curve = Char3Curve<Char3_163Cfg>;
    auto G = Curve::generator();
    auto eGG = tate_pairing(G, G);
    Poly12 phi_g = rep.map_pairing_element(eGG);

    // Verify all coefficients of phi_g lie in GF(3^6) = GF(729)
    for (uint32_t c : phi_g.c) {
        CHAR3_REQUIRE(GF3_12::is_in_gf729(c), "char3-163 phi_g not in GF(729)");
    }
    // Verify order n: phi_g^n == 1 mod I163 and phi_g != 1
    CHAR3_REQUIRE(!(phi_g == Poly12::constant(GF3_12::ONE)), "char3-163 phi_g == 1");
    Poly12 gn = rep.field_pow(phi_g, rep.n_mod);
    CHAR3_REQUIRE(gn == Poly12::constant(GF3_12::ONE), "char3-163 phi_g^n != 1");

    // Verify homomorphism on e(a*G, G) == e(G, G)^a
    U320 a(1234567891234567ULL);
    auto aG = Curve::scalar_mul(a, G);
    Poly12 phi_ag = rep.map_pairing_element(tate_pairing(aG, G));
    CHAR3_REQUIRE(phi_ag == rep.field_pow(phi_g, a), "char3-163 phi homomorphism failed");
    std::printf("[PASS] Pairing isomorphism phi verified: in GF(3^6)[X]/(I163), order n, phi(e(aG,G))==phi(e(G,G))^a!\n");

    // 2. Verify algebraic identities of Char3_163Descent mod I163
    const auto& F = GF3_12::instance();
    Poly12 x81 = Poly12::frob_pow_mod(Poly12::x(), 4, rep.I_poly);
    Poly12 h1_y = Poly12::add(Poly12::mulmod(x81, x81, rep.I_poly), x81);
    {
        uint32_t p0 = 12345;
        uint32_t q0 = GF3_12::frob81(p0);
        Poly12 P({p0, GF3_12::ONE, GF3_12::ONE});
        Poly12 P81 = Poly12::frob_pow_mod(P, 4, rep.I_poly);
        uint32_t lin_c0 = GF3_12::div(Char3_163FrobRep::SIGMA, q0);
        Poly12 L({lin_c0, GF3_12::ONE});
        uint32_t sc = GF3_12::div(Char3_163FrobRep::SIGMA, q0);
        Poly12 lhs = Poly12::mulmod(L, h1_y, rep.I_poly);
        Poly12 rhs = Poly12::scalar_mul(P81, sc);
        CHAR3_REQUIRE(lhs == rhs, "GKZ Remark 1 identity failed mod I163");
        std::printf("[PASS] GKZ Remark 1 identity for X^2 + X + p0 verified mod I163!\n");
    }

    //   2b) Frobenius flip: h1(Y)^2 * P(X) == (Q'^(1/81)(X))^81 mod I163
    {
        uint32_t p1 = 54321, p0 = 98765;
        Poly12 P({p0, p1, GF3_12::ONE});
        uint32_t p1_s = GF3_12::mul(p1, Char3_163FrobRep::SIGMA);
        Poly12 Qp({GF3_12::TWO, p1_s, F.add(p0, p1_s), GF3_12::neg(p0), p0});
        Poly12 Qp_x = Qp.coeff_frob(8);
        Poly12 rhs = Poly12::frob_pow_mod(Qp_x, 4, rep.I_poly);
        Poly12 h1_y2 = Poly12::mulmod(h1_y, h1_y, rep.I_poly);
        Poly12 lhs = Poly12::mulmod(h1_y2, P, rep.I_poly);
        CHAR3_REQUIRE(lhs == rhs, "Frobenius flip identity failed mod I163");
        std::printf("[PASS] Frobenius flip identity h1(Y)^2 * P(X) == Q'(Y) verified mod I163!\n");
    }

    //   2c) Classical Special-Q (Form 2, a=1) identity mod I163 on deg 7, 11, 15, 19 irreducibles
    FactorBaseTable163 dummy_fb;
    dummy_fb.num_orbits = rep.num_orbits;
    dummy_fb.n_mod = rep.n_mod;
    dummy_fb.orbit_logs.assign(rep.num_orbits, U320(1));
    Char3_163Descent desc(rep, dummy_fb);

    std::mt19937_64 rng(0x163de5ce07ULL);
    Poly12 H6_y = Poly12::frob_pow_mod(Poly12::add(Poly12::mulmod(Poly12::x(), Poly12::x(), rep.I_poly), Poly12::x()), 5, rep.I_poly);
    Poly12 H6_y_chk = Poly12::mulmod(Poly12::mulmod(h1_y, h1_y, rep.I_poly), h1_y, rep.I_poly);
    CHAR3_REQUIRE(H6_y == H6_y_chk, "H6_y != h1_y^3");

    for (int test_d : {7, 11, 15, 19}) {
        Poly6_163 Q6;
        while (true) {
            Q6.deg = test_d;
            for (int i = 0; i < test_d; ++i) Q6.c[i] = uint16_t(rng() % GF729::Q);
            Q6.c[test_d] = GF729::ONE;
            auto fac = Poly12::factor_over_subfield(Q6.to_poly12(), 6);
            if (fac.size() == 1 && fac[0].first.deg() == test_d) break;
        }
        auto mode = (test_d <= 7) ? Char3_163Descent::TargetMode::TO_A4
                  : (test_d <= 12) ? Char3_163Descent::TargetMode::TO_8
                                   : Char3_163Descent::TargetMode::TO_12;
        auto ts0 = std::chrono::steady_clock::now();
        auto sp = desc.classical_special_q_gf729(Q6, mode);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();

        Poly12 QL = Poly12::mulmod(Q6.to_poly12(), sp.L_cof.to_poly12(), rep.I_poly);
        Poly12 QL3 = Poly12::mulmod(Poly12::mulmod(QL, QL, rep.I_poly), QL, rep.I_poly);
        Poly12 R81 = Poly12::frob_pow_mod(sp.R_real.to_poly12(), 4, rep.I_poly);
        bool matched = false;
        Poly12 cur = QL3;
        for (int d = 0; d < 24; ++d) {
            if (cur.monic() == R81.monic()) { matched = true; break; }
            cur = Poly12::mulmod(cur, H6_y, rep.I_poly);
        }
        CHAR3_REQUIRE(matched, "Classical Special-Q identity failed mod I163");
        std::printf("[PASS] ClassQ deg %2d -> L_cof(deg %2d), R_real(deg %2d) in %6.1f ms (EXACT mod I163!)\n",
                    test_d, sp.L_cof.deg, sp.R_real.deg, ms);
    }

    //   2d) Verify Poly6_163::mul/mulmod/cube_mod lane-overflow guards on extreme degrees (deg 250 mod deg 1)
    {
        Poly6_163 big_a, big_b, small_m;
        big_a.deg = 250; big_b.deg = 250;
        for (int i = 0; i <= 250; ++i) {
            big_a.c[i] = static_cast<uint16_t>(rng() % GF729::Q);
            big_b.c[i] = static_cast<uint16_t>(rng() % GF729::Q);
        }
        big_a.trim(); big_b.trim();
        small_m.deg = 1;
        small_m.c[0] = 42; small_m.c[1] = 17;
        Poly12 a12 = big_a.to_poly12(), b12 = big_b.to_poly12(), m12 = small_m.to_poly12();
        CHAR3_REQUIRE(Poly6_163::mulmod(big_a, big_b, small_m).to_poly12() == Poly12::mulmod(a12, b12, m12),
                      "Poly6_163::mulmod lane-guard mismatch on deg 250 mod deg 1");
        Poly12 a3_ref = Poly12::mulmod(Poly12::mulmod(a12, a12, m12), a12, m12);
        CHAR3_REQUIRE(Poly6_163::cube_mod(big_a, small_m).to_poly12() == a3_ref,
                      "Poly6_163::cube_mod lane-guard mismatch on deg 250 mod deg 1");
        std::printf("[PASS] Poly6_163::mulmod/cube_mod lane-overflow guards verified at deg 250 mod deg 1!\n");
    }

    std::printf("\n[ALL PHASE 2-163 + ALGEBRAIC DESCENT TESTS PASSED!]\n");
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "TEST FAILURE: %s\n", ex.what());
    return 1;
}
