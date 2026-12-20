#include "frob_rep.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <exception>
#include <random>

using namespace char3;

int main() try {
    auto t0 = std::chrono::steady_clock::now();
    const auto& F = GF3_12::instance();
    auto t1 = std::chrono::steady_clock::now();
    std::printf("[INFO] GF(3^12) Zech + Artin-Schreier tables built in %.1f ms\n",
                std::chrono::duration<double, std::milli>(t1 - t0).count());

    // 1. Test GF(3^12) arithmetic + quadratic + Artin-Schreier cubic root solver
    std::mt19937_64 rng(42);
    for (int i = 0; i < 10000; ++i) {
        uint32_t a = rng() % GF3_12::Q;
        uint32_t b = rng() % GF3_12::Q;
        uint32_t c = rng() % GF3_12::Q;
        CHAR3_REQUIRE(F.add(a, b) == F.add(b, a), "GF3_12 add commutativity failed");
        CHAR3_REQUIRE(F.sub(F.add(a, b), b) == a, "GF3_12 sub inverse failed");
        CHAR3_REQUIRE(GF3_12::mul(a, F.add(b, c)) == F.add(GF3_12::mul(a, b), GF3_12::mul(a, c)),
                      "GF3_12 distributivity failed");
        if (a != GF3_12::ZERO) {
            CHAR3_REQUIRE(GF3_12::mul(a, GF3_12::inv(a)) == GF3_12::ONE, "GF3_12 inv failed");
            CHAR3_REQUIRE(GF3_12::frob81(GF3_12::inv_frob81(a)) == a, "GF3_12 frob81 inv failed");
            CHAR3_REQUIRE(GF3_12::cube(GF3_12::cbrt(a)) == a, "GF3_12 cbrt failed");
        }
    }
    // Test cubic root solver on random split cubics
    for (int i = 0; i < 5000; ++i) {
        uint32_t r0 = rng() % GF3_12::Q;
        uint32_t r1 = rng() % GF3_12::Q;
        uint32_t r2 = rng() % GF3_12::Q;
        // (y - r0)(y - r1)(y - r2) = y^3 - (r0+r1+r2)y^2 + (r0r1+r1r2+r2r0)y - r0r1r2
        uint32_t c2 = GF3_12::neg(F.add(F.add(r0, r1), r2));
        uint32_t c1 = F.add(F.add(GF3_12::mul(r0, r1), GF3_12::mul(r1, r2)), GF3_12::mul(r2, r0));
        uint32_t c0 = GF3_12::neg(GF3_12::mul(GF3_12::mul(r0, r1), r2));
        uint32_t got[3];
        int nr = F.roots_deg3(c2, c1, c0, got);
        CHAR3_REQUIRE(nr == 3, "roots_deg3 failed to find 3 roots");
        std::array<uint32_t, 3> exp_arr{r0, r1, r2};
        std::array<uint32_t, 3> got_arr{got[0], got[1], got[2]};
        std::sort(exp_arr.begin(), exp_arr.end());
        std::sort(got_arr.begin(), got_arr.end());
        CHAR3_REQUIRE(exp_arr == got_arr, "roots_deg3 root mismatch");
    }
    std::printf("[PASS] GF(3^12) arithmetic & Artin-Schreier cubic solver (5000 random cubics)\n");

    // 2. Build char3-97 Frobenius representation & isomorphism
    auto t2 = std::chrono::steady_clock::now();
    Char3_97FrobRep rep;
    auto t3 = std::chrono::steady_clock::now();
    CHAR3_REQUIRE(rep.num_orbits == 44336, "char3-97 num_orbits != 44336");
    std::printf("[PASS] Char3_97FrobRep initialized in %.1f ms (Bluher B=%u, num_orbits=%u)\n",
                std::chrono::duration<double, std::milli>(t3 - t2).count(),
                rep.bluher_B, rep.num_orbits);

    // 3. Test field isomorphism phi: GF(3^(6*97)) -> GF(3^6)[X]/(I97)
    using Curve = Char3Curve<Char3_97Cfg>;
    auto G = Curve::generator();
    U320 s1 = U320::from_hex("112233445566778899aabbccddeeff01");
    auto P1 = Curve::scalar_mul(s1, G);
    auto eGG = tate_pairing(G, G);
    auto ePG = tate_pairing(P1, G);

    Poly12 phi_g = rep.map_pairing_element(eGG);
    Poly12 phi_z = rep.map_pairing_element(ePG);
    // Verify phi lands strictly inside GF(3^6)[X]/(I97)
    for (uint32_t c : phi_g.c) CHAR3_REQUIRE(GF3_12::is_in_gf729(c), "phi_g not in GF(729)");
    for (uint32_t c : phi_z.c) CHAR3_REQUIRE(GF3_12::is_in_gf729(c), "phi_z not in GF(729)");
    // Verify homomorphism: phi(eGG * ePG) == phi(eGG) * phi(ePG) mod I97
    CHAR3_REQUIRE(rep.map_pairing_element(eGG * ePG) == Poly12::mulmod(phi_g, phi_z, rep.I_poly),
                  "phi homomorphism failed");
    // Verify order n and DLP preservation: phi(eGG)^n == 1 and phi(eGG)^s1 == phi(ePG)
    CHAR3_REQUIRE(phi_g != Poly12::constant(GF3_12::ONE), "phi_g == 1");
    CHAR3_REQUIRE(rep.field_pow(phi_g, Curve::n_order()) == Poly12::constant(GF3_12::ONE),
                  "phi_g^n != 1");
    CHAR3_REQUIRE(rep.field_pow(phi_g, s1) == phi_z, "phi DLP preservation failed");
    std::printf("[PASS] Field isomorphism phi: GF(3^(6*97)) -> GF(3^6)[X]/(I97) preserves mul, order n, and DLP\n");

    // 4. Test & benchmark relation generation (and verify first 20 algebraically mod I97)
    auto t4 = std::chrono::steady_clock::now();
    int found = 0;
    int trials = 0;
    int verified = 0;
    Char3_97FrobRep::RawRelation rel;
    while (found < 50000) {
        uint32_t a = static_cast<uint32_t>(rng() % GF3_12::QM1);
        uint32_t b = static_cast<uint32_t>(rng() % GF3_12::Q);
        ++trials;
        if (rep.try_relation(a, b, rel)) {
            if (verified < 20) {
                CHAR3_REQUIRE(rep.verify_raw_relation(rel), "char3-97 raw relation failed mod I97");
                ++verified;
            }
            ++found;
        }
    }
    auto t5 = std::chrono::steady_clock::now();
    double rel_ms = std::chrono::duration<double, std::milli>(t5 - t4).count();
    std::printf("[PASS] Generated %d relations in %.1f ms (%d trials, hit rate %.3f, %d verified mod I97)\n",
                found, rel_ms, trials, double(found) / trials, verified);

    std::printf("ALL PHASE 2 TESTS PASSED.\n");
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "TEST FAILURE: %s\n", ex.what());
    return 1;
}
