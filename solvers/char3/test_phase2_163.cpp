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

    //   2e) Verify single-pass half-XGCD (half_xgcd_r1 + replay_t1_from_trace) vs reference divmod loop
    {
        Poly6_163 I6 = Poly6_163::from_poly12(rep.I_poly);
        Poly6_163::HalfXgcdTrace tr;
        for (int trial = 0; trial < 500; ++trial) {
            Poly6_163 cur;
            int deg_cur = (trial < 400) ? 162 : (trial < 450 ? static_cast<int>(82 + (rng() % 80)) : 81);
            cur.deg = deg_cur;
            for (int i = 0; i <= deg_cur; ++i) cur.c[i] = static_cast<uint16_t>(rng() % GF729::Q);
            // Force occasional sparse gaps so quotients have deg >= 2
            if (trial % 5 == 0 && deg_cur > 10) {
                for (int k = deg_cur - 3; k < deg_cur; ++k) cur.c[k] = GF729::ZERO;
            }
            cur.c[deg_cur] = static_cast<uint16_t>(1 + (rng() % GF729::QM1));
            cur.trim();

            Poly6_163 r1 = Poly6_163::half_xgcd_r1(I6, cur, 81, tr);
            Poly6_163 t1 = Poly6_163::replay_t1_from_trace(tr);

            Poly6_163 rr0 = I6, rr1 = cur;
            Poly6_163 tt0 = Poly6_163::zero(), tt1 = Poly6_163::constant(GF729::ONE);
            while (rr1.deg > 81) {
                auto [q, rr2] = Poly6_163::divmod(rr0, rr1);
                Poly6_163 tt2 = Poly6_163::sub(tt0, Poly6_163::mul(q, tt1));
                rr0 = rr1; rr1 = rr2;
                tt0 = tt1; tt1 = tt2;
            }
            CHAR3_REQUIRE(r1.deg == rr1.deg, "half_xgcd_r1 degree mismatch");
            for (int i = 0; i <= r1.deg; ++i) {
                CHAR3_REQUIRE(r1.c[i] == rr1.c[i], "half_xgcd_r1 coeff mismatch");
            }
            CHAR3_REQUIRE(t1.deg == tt1.deg, "replay_t1_from_trace degree mismatch");
            for (int i = 0; i <= t1.deg; ++i) {
                CHAR3_REQUIRE(t1.c[i] == tt1.c[i], "replay_t1_from_trace coeff mismatch");
            }
            Poly6_163 lhs = Poly6_163::mulmod(t1, cur, I6);
            Poly6_163 rhs = Poly6_163::mod(r1, I6);
            CHAR3_REQUIRE(lhs.to_poly12() == rhs.to_poly12(), "half-XGCD Bezout t1*cur == r1 mod I6 failed");
        }
        std::printf("[PASS] Single-pass half-XGCD (r1, t1) bit-exact vs reference divmod across 500 polynomials!\n");
    }

    //   2f) Verify Poly6_163::fast_smooth_test check-order parity & zero false negatives (L1, TO_A4, TO_8, TO_12)
    {
        static constexpr std::array<int, 10> L1_ASC = {11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
        static constexpr std::array<int, 10> L1_OPT = {20, 18, 16, 15, 14, 12, 19, 17, 13, 11};
        static constexpr std::array<int, 2> A4_ASC = {6, 8}, A4_OPT = {8, 6};
        static constexpr std::array<int, 4> T8_ASC = {5, 6, 7, 8}, T8_OPT = {8, 7, 6, 5};
        static constexpr std::array<int, 6> T12_ASC = {7, 8, 9, 10, 11, 12}, T12_OPT = {12, 10, 8, 9, 11, 7};

        auto rand_irred6 = [&](int d) -> Poly6_163 {
            Poly6_163 p;
            while (true) {
                p.deg = d;
                for (int i = 0; i < d; ++i) p.c[i] = static_cast<uint16_t>(rng() % GF729::Q);
                p.c[d] = GF729::ONE;
                auto fac = Poly12::factor_over_subfield(p.to_poly12(), 6);
                if (fac.size() == 1 && fac[0].second == 1) return p;
            }
        };

        std::vector<Poly6_163> test_polys;
        // Random deg-81 polynomials
        for (int i = 0; i < 60; ++i) {
            Poly6_163 p;
            p.deg = 81;
            for (int k = 0; k < 81; ++k) p.c[k] = static_cast<uint16_t>(rng() % GF729::Q);
            p.c[81] = GF729::ONE;
            test_polys.push_back(p);
        }
        // Constructed 20-smooth polynomials (including deg 20, 18, 11, and repeated powers p^2, p^3, p^4)
        Poly6_163 ir2 = rand_irred6(2), ir5 = rand_irred6(5), ir7 = rand_irred6(7);
        Poly6_163 ir11 = rand_irred6(11), ir18 = rand_irred6(18), ir20 = rand_irred6(20);
        test_polys.push_back(Poly6_163::mul(Poly6_163::mul(ir20, ir20), Poly6_163::mul(ir18, ir18)));
        test_polys.push_back(Poly6_163::mul(Poly6_163::mul(ir11, ir11), Poly6_163::mul(ir7, ir7)));
        test_polys.push_back(Poly6_163::mul(Poly6_163::mul(ir7, ir7), ir5)); // deg 7^2
        Poly6_163 ir7_3 = Poly6_163::mul(Poly6_163::mul(ir7, ir7), ir7);
        test_polys.push_back(Poly6_163::mul(ir7_3, ir2)); // deg 7^3 (f'(X) == 0 on ir7^3)
        test_polys.push_back(Poly6_163::mul(ir7_3, ir7)); // deg 7^4
        // Random smaller polynomials for A4/T8/T12
        for (int i = 0; i < 60; ++i) {
            Poly6_163 p;
            int d = 12 + static_cast<int>(rng() % 20);
            p.deg = d;
            for (int k = 0; k < d; ++k) p.c[k] = static_cast<uint16_t>(rng() % GF729::Q);
            p.c[d] = GF729::ONE;
            test_polys.push_back(p);
        }

        int smooth_hits = 0;
        for (const auto& p : test_polys) {
            bool b_asc = Poly6_163::fast_smooth_test(p, L1_ASC);
            bool b_opt = Poly6_163::fast_smooth_test(p, L1_OPT);
            CHAR3_REQUIRE(b_asc == b_opt, "fast_smooth_test L1_OPT parity mismatch vs L1_ASC");
            CHAR3_REQUIRE(Poly6_163::fast_smooth_test(p, A4_ASC) == Poly6_163::fast_smooth_test(p, A4_OPT),
                          "fast_smooth_test A4 parity mismatch");
            CHAR3_REQUIRE(Poly6_163::fast_smooth_test(p, T8_ASC) == Poly6_163::fast_smooth_test(p, T8_OPT),
                          "fast_smooth_test T8 parity mismatch");
            CHAR3_REQUIRE(Poly6_163::fast_smooth_test(p, T12_ASC) == Poly6_163::fast_smooth_test(p, T12_OPT),
                          "fast_smooth_test T12 parity mismatch");
            auto fac = Poly12::factor_over_subfield(p.to_poly12(), 6);
            bool exact_20 = true;
            for (const auto& [fp, mult] : fac) {
                if (fp.deg() > 20) { exact_20 = false; break; }
            }
            if (exact_20) {
                CHAR3_REQUIRE(b_opt, "fast_smooth_test L1_OPT false negative on 20-smooth poly");
                ++smooth_hits;
            }
        }
        std::printf("[PASS] Poly6_163::fast_smooth_test check-order parity & zero false negatives (%zu polys, %d smooth hits)!\n",
                    test_polys.size(), smooth_hits);
    }

    //   2g) Verify solve_char3_163 CLI parsing (--l1-window-ms, --fast-cost, defaults, validation)
    {
        Char3_163CliOptions opts;
        std::string err;
        {
            const char* argv[] = {"solve_char3_163", "--self-test"};
            CHAR3_REQUIRE(parse_char3_163_cli(2, argv, opts, err), "CLI default self-test failed");
            CHAR3_REQUIRE(opts.self_test && !opts.serve_mode && opts.l1_window_ms == 1200 && opts.fast_cost == 3500,
                          "CLI default tuning values mismatch");
        }
        {
            const char* argv[] = {
                "solve_char3_163", "--fb", "custom.bin", "--serve",
                "--threads", "16", "--l1-window-ms", "450", "--fast-cost", "2100"
            };
            CHAR3_REQUIRE(parse_char3_163_cli(10, argv, opts, err), "CLI custom tuning parse failed");
            CHAR3_REQUIRE(opts.serve_mode && opts.fb_path == "custom.bin" && opts.nthreads == 16 &&
                          opts.l1_window_ms == 450 && opts.fast_cost == 2100,
                          "CLI custom tuning values mismatch");
        }
        {
            const char* argv[] = {
                "solve_char3_163", "--qx", "ab", "--qy", "cd", "--round", "42", "--handle", "test",
                "--l1-window-ms", "0", "--fast-cost", "0"
            };
            CHAR3_REQUIRE(parse_char3_163_cli(13, argv, opts, err), "CLI zero tuning parse failed");
            CHAR3_REQUIRE(opts.l1_window_ms == 0 && opts.fast_cost == 0 && opts.sign_round == "42",
                          "CLI zero tuning values mismatch");
        }
        const char* bad1[] = {"solve_char3_163", "--self-test", "--l1-window-ms", "-1"};
        CHAR3_REQUIRE(!parse_char3_163_cli(4, bad1, opts, err), "CLI must reject negative --l1-window-ms");
        const char* bad2[] = {"solve_char3_163", "--self-test", "--fast-cost", "1000001"};
        CHAR3_REQUIRE(!parse_char3_163_cli(4, bad2, opts, err), "CLI must reject out-of-range --fast-cost");
        const char* bad3[] = {"solve_char3_163", "--qx", "1", "--qy", "2", "--round", "5"};
        CHAR3_REQUIRE(!parse_char3_163_cli(7, bad3, opts, err), "CLI must reject --round without --handle");
        const char* bad4[] = {"solve_char3_163", "--self-test", "--bogus"};
        CHAR3_REQUIRE(!parse_char3_163_cli(3, bad4, opts, err), "CLI must reject unknown flags");
        std::printf("[PASS] Char3-163 CLI parsing (--l1-window-ms, --fast-cost, bounds, existing flags) verified!\n");
    }

    std::printf("\n[ALL PHASE 2-163 + ALGEBRAIC DESCENT TESTS PASSED!]\n");
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "TEST FAILURE: %s\n", ex.what());
    return 1;
}
