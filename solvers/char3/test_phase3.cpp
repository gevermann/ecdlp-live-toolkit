#include "descent.hpp"

#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
#include <random>
#include <string>

using namespace char3;

int main() try {
    Char3_97FrobRep rep;
    const auto& F6 = GF729::instance();
    const auto& B = SubfieldBases::instance();
    std::mt19937_64 rng(314159);

    // 1. Verify GF729 subfield arithmetic matches GF3_12
    for (int i = 0; i < 5000; ++i) {
        uint16_t a = rng() % GF729::Q;
        uint16_t b = rng() % GF729::Q;
        CHAR3_REQUIRE(GF729::to12(F6.add(a, b)) == GF3_12::instance().add(GF729::to12(a), GF729::to12(b)),
                      "GF729 add mismatch");
        CHAR3_REQUIRE(GF729::to12(GF729::mul(a, b)) == GF3_12::mul(GF729::to12(a), GF729::to12(b)),
                      "GF729 mul mismatch");
        CHAR3_REQUIRE(GF729::to12(GF729::frob9(a)) == GF3_12::frob9(GF729::to12(a)),
                      "GF729 frob9 mismatch");
    }
    std::printf("[PASS] GF729 arithmetic matches GF(3^12) subfield\n");

    // 2. Verify SubfieldBases round-trip over GF(81) and GF(27)
    for (int i = 0; i < 5000; ++i) {
        uint32_t x = rng() % GF3_12::Q;
        auto c81 = B.to81[x];
        CHAR3_REQUIRE(B.from81(c81[0], c81[1], c81[2]) == x, "SubfieldBases GF(81) round-trip failed");
        auto c27 = B.to27[x];
        CHAR3_REQUIRE(B.from27(c27[0], c27[1], c27[2], c27[3]) == x, "SubfieldBases GF(27) round-trip failed");
    }
    std::printf("[PASS] SubfieldBases GF(81) & GF(27) coordinate bijections\n");

    // 3. Verify Poly6::fast_smooth_test matches exact factorization over GF(729)
    {
        static constexpr std::array<int, 2> A4 = {6, 8};
        int matches = 0, hits = 0;
        for (int i = 0; i < 300; ++i) {
            Poly6 p;
            p.deg = 16;
            for (int k = 0; k < 16; ++k) p.c[k] = rng() % GF729::Q;
            p.c[16] = GF729::ONE;
            bool fast = Poly6::fast_smooth_test(p, A4);
            auto fac = Poly12::factor_over_subfield(p.to_poly12(), 6);
            bool exact = true;
            for (const auto& [fp, mult] : fac) {
                int df = fp.deg();
                if (!(df <= 4 || df == 6 || df == 8)) exact = false;
            }
            if (exact) CHAR3_REQUIRE(fast, "Poly6::fast_smooth_test false negative");
            if (fast == exact) ++matches;
            if (exact) ++hits;
        }
        std::printf("[PASS] Poly6::fast_smooth_test zero false negatives (%d/%d exact matches, %d smooth hits)\n",
                    matches, 300, hits);
    }

    // 3b. Verify FactorBaseTable::load rejects malformed / OOM-header files cleanly
    {
        const std::string bad_path = make_unique_tmp_path("/tmp/test_char3_bad_fb.bin");
        struct FileCleanup {
            std::string path;
            ~FileCleanup() { std::remove(path.c_str()); }
        } cleanup{bad_path};
        {
            std::ofstream out(bad_path, std::ios::binary | std::ios::trunc);
            uint32_t hdr[3] = {FactorBaseTable::MAGIC, FactorBaseTable::VERSION, 0xffffffffu};
            out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
            out.close();
            CHAR3_REQUIRE(out.good(), "failed to write temp malformed factor-base test file");
        }
        FactorBaseTable bad_fb;
        CHAR3_REQUIRE(!bad_fb.load(bad_path), "FactorBaseTable::load accepted bogus OOM header");
        std::printf("[PASS] FactorBaseTable::load rejects malformed headers cleanly\n");
    }

    // 4. Verify Classical Special-Q identity mod I97 on random degree 5 and degree 7 irreducibles over GF(3^6)
    FactorBaseTable dummy_fb;
    dummy_fb.num_orbits = rep.num_orbits;
    dummy_fb.n_mod = rep.n_mod;
    dummy_fb.orbit_logs.assign(rep.num_orbits, U320(0));
    Char3_97Descent desc(rep, dummy_fb);

    for (int D : {5, 7}) {
        Poly6 Q6;
        while (true) {
            Q6.deg = D;
            for (int k = 0; k < D; ++k) Q6.c[k] = rng() % GF729::Q;
            Q6.c[D] = GF729::ONE;
            auto fac = Poly12::factor_over_subfield(Q6.to_poly12(), 6);
            if (fac.size() == 1 && fac[0].second == 1) break;
        }
        auto t0 = std::chrono::steady_clock::now();
        auto sp = desc.classical_special_q_gf729(Q6, /*to_A4=*/true);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        Poly12 Lw = Poly12::mul(Q6.to_poly12(), sp.L_cof.to_poly12());
        Poly12 Lw3 = Poly12::frob_pow_mod(Lw, 1, rep.I_poly);
        Poly12 R81 = Poly12::frob_pow_mod(sp.R_real.to_poly12(), 4, rep.I_poly);
        Poly12 x81 = Poly12::frob_pow_mod(Poly12::x(), 4, rep.I_poly);
        Poly12 h1_y = Poly12::add(Poly12::mulmod(x81, x81, rep.I_poly), Poly12::constant(GF3_12::TWO));
        Poly12 h1_y3 = Poly12::mulmod(Poly12::mulmod(h1_y, h1_y, rep.I_poly), h1_y, rep.I_poly);

        Poly12 inv_R81 = Poly12::invmod(R81, rep.I_poly);
        Poly12 ratio = Poly12::mulmod(Lw3, inv_R81, rep.I_poly);
        bool matched = false;
        Poly12 cur = ratio;
        for (int d = 0; d <= 17; ++d) {
            if (cur.deg() == 0) {
                matched = true;
                std::printf("[PASS] Classical Special-Q D=%d -> A4 in %.1f ms (L_cof deg=%d, R_real deg=%d, verified mod I97 at d=%d!)\n",
                            D, ms, sp.L_cof.deg, sp.R_real.deg, d);
                break;
            }
            cur = Poly12::mulmod(cur, h1_y3, rep.I_poly);
        }
        CHAR3_REQUIRE(matched, "Classical Special-Q identity failed mod I97");
    }

    std::printf("ALL PHASE 3 ALGEBRAIC UNIT TESTS PASSED.\n");
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "TEST FAILURE: %s\n", ex.what());
    return 1;
}
