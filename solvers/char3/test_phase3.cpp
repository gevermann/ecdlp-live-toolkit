#include "descent.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <random>
#include <string>
#include <utility>
#include <vector>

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

    // 2. Verify SubfieldBases round-trip over GF(81) and GF(27), plus roots_deg2_gf81 / roots_deg3_gf81
    for (int i = 0; i < 5000; ++i) {
        uint32_t x = rng() % GF3_12::Q;
        auto c81 = B.to81[x];
        CHAR3_REQUIRE(B.from81(c81[0], c81[1], c81[2]) == x, "SubfieldBases GF(81) round-trip failed");
        auto c27 = B.to27[x];
        CHAR3_REQUIRE(B.from27(c27[0], c27[1], c27[2], c27[3]) == x, "SubfieldBases GF(27) round-trip failed");
    }
    {
        constexpr uint8_t Z81 = SubfieldBases::Z81;
        for (int i = 0; i < 2000; ++i) {
            uint8_t b = static_cast<uint8_t>(rng() % 81);
            uint8_t c = static_cast<uint8_t>(rng() % 81);
            uint8_t got[2];
            int ng = B.roots_deg2_gf81(b, c, got);
            std::vector<uint8_t> gvec(got, got + ng), evec;
            for (uint8_t y = 0; y <= Z81; ++y) {
                uint8_t v = B.add81[B.add81[B.mul81[y][y]][B.mul81[b][y]]][c];
                if (v == Z81) evec.push_back(y);
            }
            std::sort(gvec.begin(), gvec.end());
            CHAR3_REQUIRE(gvec == evec, "SubfieldBases::roots_deg2_gf81 mismatch");
        }
        for (int i = 0; i < 3000; ++i) {
            // Exercise depressed (c2==0), pure cube (c2==c1==0), and general cubics
            uint8_t c2 = (i < 600) ? Z81 : static_cast<uint8_t>(rng() % 81);
            uint8_t c1 = (i < 200) ? Z81 : static_cast<uint8_t>(rng() % 81);
            uint8_t c0 = static_cast<uint8_t>(rng() % 81);
            uint8_t got[3];
            int ng = B.roots_deg3_gf81(c2, c1, c0, got);
            std::vector<uint8_t> gvec(got, got + ng), evec;
            for (uint8_t y = 0; y <= Z81; ++y) {
                uint8_t y2 = B.mul81[y][y];
                uint8_t y3 = B.mul81[y2][y];
                uint8_t v = B.add81[B.add81[y3][B.mul81[c2][y2]]][B.add81[B.mul81[c1][y]][c0]];
                if (v == Z81) evec.push_back(y);
            }
            std::sort(gvec.begin(), gvec.end());
            CHAR3_REQUIRE(gvec == evec, "SubfieldBases::roots_deg3_gf81 mismatch");
        }
    }
    std::printf("[PASS] SubfieldBases GF(81)/GF(27) bijections + GF(81) quadratic/cubic solvers\n");

    // 2b. Verify GF729::exp64 + Poly6::mul/mulmod/cube_mod match Poly12 reference arithmetic
    for (int i = 0; i < 200; ++i) {
        Poly6 a, b, m;
        a.deg = static_cast<int>(rng() % 45) + 1;
        b.deg = static_cast<int>(rng() % 45) + 1;
        m.deg = static_cast<int>(rng() % 40) + 5;
        for (int k = 0; k <= a.deg; ++k) a.c[k] = static_cast<uint16_t>(rng() % GF729::Q);
        for (int k = 0; k <= b.deg; ++k) b.c[k] = static_cast<uint16_t>(rng() % GF729::Q);
        for (int k = 0; k < m.deg; ++k) m.c[k] = static_cast<uint16_t>(rng() % GF729::Q);
        m.c[m.deg] = (i & 1) ? GF729::ONE : static_cast<uint16_t>(rng() % GF729::QM1); // test non-monic too!
        a.trim(); b.trim();
        CHAR3_REQUIRE(Poly6::mul(a, b).to_poly12() == Poly12::mul(a.to_poly12(), b.to_poly12()),
                      "Poly6::mul mismatch");
        CHAR3_REQUIRE(Poly6::mulmod(a, b, m).to_poly12() ==
                          Poly12::mulmod(a.to_poly12(), b.to_poly12(), m.to_poly12()),
                      "Poly6::mulmod mismatch");
        Poly12 a12 = a.to_poly12(), m12 = m.to_poly12();
        Poly12 a3_ref = Poly12::mulmod(Poly12::mulmod(a12, a12, m12), a12, m12);
        CHAR3_REQUIRE(Poly6::cube_mod(a, m).to_poly12() == a3_ref, "Poly6::cube_mod mismatch");
    }
    std::printf("[PASS] GF729::exp64 + Poly6::mul/mulmod/cube_mod exact match vs Poly12\n");

    // 2c. Verify SmallPoly12 factorers (factor_deg5_2smooth, is_deg4_3smooth, factor_deg_le3) vs Poly12
    {
        const auto& F12 = GF3_12::instance();
        auto make_lin = [](uint32_t r) { return Poly12::linear(GF3_12::neg(r)); };
        std::vector<Poly12> cases;
        for (int d = 1; d <= 5; ++d) {
            for (int t = 0; t < 80; ++t) {
                Poly12 p;
                p.c.resize(d + 1);
                for (int k = 0; k < d; ++k) p.c[k] = static_cast<uint32_t>(rng() % GF3_12::Q);
                p.c[d] = GF3_12::ONE;
                cases.push_back(std::move(p));
            }
        }
        // Add explicit non-square-free / 3rd-power / repeated-quadratic edge cases
        uint32_t r0 = 12345, r1 = 67890;
        Poly12 L0 = make_lin(r0), L1 = make_lin(r1);
        Poly12 L0_2 = Poly12::mul(L0, L0);
        Poly12 L0_3 = Poly12::mul(L0_2, L0);
        cases.push_back(L0_2);
        cases.push_back(L0_3);
        cases.push_back(Poly12::mul(L0_2, L1));
        cases.push_back(Poly12::mul(L0_3, L1));
        cases.push_back(Poly12::mul(L0_3, L0_2));
        // Find an irreducible quadratic and test Q2^2 and Q2^2 * L0
        Poly12 Q2;
        for (uint32_t p0 = 1; p0 < 1000; ++p0) {
            uint32_t rr[2];
            if (F12.roots_deg2(GF3_12::ONE, p0, rr) == 0) {
                Q2 = Poly12({p0, GF3_12::ONE, GF3_12::ONE});
                break;
            }
        }
        cases.push_back(Poly12::mul(Q2, Q2));
        cases.push_back(Poly12::mul(Poly12::mul(Q2, Q2), L0));
        cases.push_back(Poly12::mul(Q2, L0_3));

        for (const auto& P : cases) {
            SmallPoly12 sm = SmallPoly12::from_poly12(P);
            auto ref = Poly12::factor_over_subfield(P, 12);
            bool ref_2smooth = true, ref_3smooth = true;
            std::vector<uint32_t> ref_lins;
            std::vector<std::pair<uint32_t, uint32_t>> ref_d2s;
            for (const auto& [fp, mult] : ref) {
                if (fp.deg() > 2) ref_2smooth = false;
                if (fp.deg() > 3) ref_3smooth = false;
                for (int m = 0; m < mult; ++m) {
                    if (fp.deg() == 1) ref_lins.push_back(GF3_12::neg(fp.c[0]));
                    else if (fp.deg() == 2) ref_d2s.push_back({fp.c[1], fp.c[0]});
                }
            }
            uint32_t glins[5];
            std::pair<uint32_t, uint32_t> gd2s[2];
            int nl = 0, nd2 = 0;
            bool got_2s = SmallPoly12::factor_deg5_2smooth(sm, glins, nl, gd2s, nd2);
            CHAR3_REQUIRE(got_2s == ref_2smooth, "SmallPoly12::factor_deg5_2smooth bool mismatch");
            if (got_2s) {
                std::vector<uint32_t> gl(glins, glins + nl);
                std::vector<std::pair<uint32_t, uint32_t>> g2(gd2s, gd2s + nd2);
                std::sort(gl.begin(), gl.end()); std::sort(ref_lins.begin(), ref_lins.end());
                std::sort(g2.begin(), g2.end()); std::sort(ref_d2s.begin(), ref_d2s.end());
                CHAR3_REQUIRE(gl == ref_lins && g2 == ref_d2s,
                              "SmallPoly12::factor_deg5_2smooth factor mismatch");
            }
            if (P.deg() <= 4) {
                CHAR3_REQUIRE(SmallPoly12::is_deg4_3smooth(sm) == ref_3smooth,
                              "SmallPoly12::is_deg4_3smooth mismatch");
            }
            if (P.deg() <= 3) {
                uint32_t l3[3]; int nl3 = 0;
                std::pair<uint32_t, uint32_t> d2o{}; SmallPoly12 d3o{};
                bool hd2 = false, hd3 = false;
                SmallPoly12::factor_deg_le3(sm, l3, nl3, d2o, hd2, d3o, hd3);
                Poly12 prod = Poly12::constant(GF3_12::ONE);
                for (int i = 0; i < nl3; ++i) prod = Poly12::mul(prod, make_lin(l3[i]));
                if (hd2) prod = Poly12::mul(prod, Poly12({d2o.second, d2o.first, GF3_12::ONE}));
                if (hd3) prod = Poly12::mul(prod, d3o.to_poly12());
                CHAR3_REQUIRE(prod == P.monic(), "SmallPoly12::factor_deg_le3 reconstruction mismatch");
                CHAR3_REQUIRE(hd3 == (!ref_2smooth), "SmallPoly12::factor_deg_le3 irred deg-3 mismatch");
            }
        }
    }
    std::printf("[PASS] SmallPoly12 factorers match Poly12::factor_over_subfield (including non-square-free)\n");

    // 2d. Verify solve_deg2_direct_gf81 finds the exact same solution set as brute-force projective scan
    {
        const auto& F12 = GF3_12::instance();
        int tested_q = 0, solved_q = 0;
        while (tested_q < 40) {
            uint32_t p1 = static_cast<uint32_t>(rng() % GF3_12::QM1);
            uint32_t p0 = static_cast<uint32_t>(rng() % GF3_12::Q);
            uint32_t r2[2];
            if (F12.roots_deg2(p1, p0, r2) == 2) continue;
            ++tested_q;
            uint32_t q1 = GF3_12::frob81(p1), q0 = GF3_12::frob81(p0);
            uint32_t inv_q1 = GF3_12::inv(q1);
            uint32_t a1 = GF3_12::ONE, a0 = GF3_12::ZERO;
            uint32_t c1 = GF3_12::mul(F12.add(F12.sub(GF3_12::sqr(q1), q0), GF3_12::TWO), inv_q1);
            uint32_t c0 = inv_q1;
            uint32_t tmq0 = F12.sub(GF3_12::TWO, q0);
            uint32_t b1 = GF3_12::neg(F12.add(GF3_12::mul(q1, q0), GF3_12::mul(tmq0, c1)));
            uint32_t b0 = GF3_12::neg(GF3_12::mul(tmq0, c0));
            auto check_bluher = [&](uint32_t s) -> bool {
                uint32_t a = F12.add(GF3_12::mul(a1, s), a0);
                uint32_t b = F12.add(GF3_12::mul(b1, s), b0);
                uint32_t c = F12.add(GF3_12::mul(c1, s), c0);
                if (a == GF3_12::ZERO) return false;
                uint32_t denom = F12.sub(b, GF3_12::frob81(a));
                if (denom == GF3_12::ZERO) return false;
                uint32_t cmab = F12.sub(c, GF3_12::mul(a, b));
                if (cmab == GF3_12::ZERO) return false;
                return GF3_12::mul(GF3_12::frob81(denom), denom) ==
                       GF3_12::mul(rep.bluher_B, GF3_12::frob81(cmab));
            };
            std::vector<uint32_t> fast_sols;
            solve_deg2_direct_gf81(a1, a0, b1, b0, c1, c0, rep.bluher_B, [&](uint32_t s) {
                if (check_bluher(s)) fast_sols.push_back(s);
                return false; // collect ALL solutions
            });
            std::vector<uint32_t> ref_sols;
            if (check_bluher(GF3_12::ZERO)) ref_sols.push_back(GF3_12::ZERO);
            uint32_t a1_81 = GF3_12::frob81(a1);
            uint32_t uc = F12.sub(b0, GF3_12::frob81(a0)), uc_i = GF3_12::inv_frob81(uc);
            uint32_t ab = GF3_12::mul(rep.bluher_B, GF3_12::mul(a1, b1));
            uint32_t lin = GF3_12::mul(rep.bluher_B, F12.sub(c1, F12.add(GF3_12::mul(a1, b0), GF3_12::mul(a0, b1))));
            uint32_t con = GF3_12::mul(rep.bluher_B, F12.sub(c0, GF3_12::mul(a0, b0)));
            uint32_t P0 = F12.sub(GF3_12::mul(uc, uc_i), con), P0_81 = GF3_12::frob81(P0);
            for (uint32_t w = 0; w < GF3_12::STEP_GF81; ++w) {
                uint32_t u1 = F12.sub(GF3_12::mul(b1, w), GF3_12::mul(a1_81, GF3_12::frob81(w)));
                uint32_t u1_i = GF3_12::inv_frob81(u1);
                uint32_t P2 = F12.add(GF3_12::mul(u1, u1_i), GF3_12::mul(ab, GF3_12::sqr(w)));
                uint32_t P1 = F12.sub(F12.add(GF3_12::mul(u1, uc_i), GF3_12::mul(uc, u1_i)), GF3_12::mul(lin, w));
                uint32_t P2_81 = GF3_12::frob81(P2), P1_81 = GF3_12::frob81(P1);
                uint32_t det1 = F12.sub(GF3_12::mul(P2_81, P1), GF3_12::mul(P2, P1_81));
                if (det1 != GF3_12::ZERO) {
                    uint32_t det0 = F12.sub(GF3_12::mul(P2_81, P0), GF3_12::mul(P2, P0_81));
                    uint32_t lam = GF3_12::neg(GF3_12::div(det0, det1));
                    if (lam != GF3_12::ZERO && GF3_12::is_in_gf81(lam)) {
                        uint32_t s = GF3_12::mul(lam, w);
                        if (check_bluher(s)) ref_sols.push_back(s);
                    }
                } else if (P2 != GF3_12::ZERO) {
                    uint32_t r1 = GF3_12::div(P1, P2), r0 = GF3_12::div(P0, P2);
                    if (GF3_12::is_in_gf81(r1) && GF3_12::is_in_gf81(r0)) {
                        uint32_t roots[2];
                        if (F12.roots_deg2(r1, r0, roots) == 2) {
                            for (int j = 0; j < 2; ++j) {
                                if (roots[j] != GF3_12::ZERO && GF3_12::is_in_gf81(roots[j])) {
                                    uint32_t s = GF3_12::mul(roots[j], w);
                                    if (check_bluher(s)) ref_sols.push_back(s);
                                }
                            }
                        }
                    }
                } else if (P1 != GF3_12::ZERO) {
                    uint32_t lam = GF3_12::neg(GF3_12::div(P0, P1));
                    if (lam != GF3_12::ZERO && GF3_12::is_in_gf81(lam)) {
                        uint32_t s = GF3_12::mul(lam, w);
                        if (check_bluher(s)) ref_sols.push_back(s);
                    }
                } else if (P0 == GF3_12::ZERO) {
                    for (uint32_t k = 0; k < 80; ++k) {
                        uint32_t s = GF3_12::mul(k * GF3_12::STEP_GF81, w);
                        if (check_bluher(s)) ref_sols.push_back(s);
                    }
                }
            }
            std::sort(fast_sols.begin(), fast_sols.end());
            fast_sols.erase(std::unique(fast_sols.begin(), fast_sols.end()), fast_sols.end());
            std::sort(ref_sols.begin(), ref_sols.end());
            ref_sols.erase(std::unique(ref_sols.begin(), ref_sols.end()), ref_sols.end());
            CHAR3_REQUIRE(fast_sols == ref_sols, "solve_deg2_direct_gf81 solution set mismatch");
            if (!fast_sols.empty()) ++solved_q;
        }
        std::printf("[PASS] solve_deg2_direct_gf81 exact solution-set match (%d/%d solvable)\n",
                    solved_q, tested_q);
    }

    // 2e. Verify Q27FastSearch::find_hits_poly matches 27-point reference sweep on 2,000 random
    //     + degenerate (P0==0, P1==0, P0==P1==0, vt==0) Hessenberg pencils!
    {
        constexpr uint8_t Z = SubfieldBases::Z27;
        int total_hits = 0;
        for (int t = 0; t < 2012; ++t) {
            uint8_t A[6][6], vt[6], Cb[2][6], vb[2];
            for (int r = 0; r < 6; ++r) {
                for (int col = 0; col < 6; ++col) {
                    if (col > r + 1) A[r][col] = Z;
                    else if (col == r + 1) A[r][col] = static_cast<uint8_t>(rng() % 26);
                    else A[r][col] = static_cast<uint8_t>(rng() % 27);
                }
                vt[r] = static_cast<uint8_t>(rng() % 27);
            }
            for (int br = 0; br < 2; ++br) {
                for (int col = 0; col < 6; ++col) Cb[br][col] = static_cast<uint8_t>(rng() % 27);
                vb[br] = static_cast<uint8_t>(rng() % 27);
            }
            if (t >= 2000 && t < 2003) {
                // Degenerate: P0 == 0, deg(P1) >= 1
                for (int col = 0; col < 6; ++col) Cb[0][col] = Z;
                vb[0] = Z;
            } else if (t >= 2003 && t < 2006) {
                // Degenerate: P1 == 0, deg(P0) >= 1
                for (int col = 0; col < 6; ++col) Cb[1][col] = Z;
                vb[1] = Z;
            } else if (t >= 2006 && t < 2009) {
                // Degenerate: P0 == 0 and P1 == 0
                for (int br = 0; br < 2; ++br) {
                    for (int col = 0; col < 6; ++col) Cb[br][col] = Z;
                    vb[br] = Z;
                }
            } else if (t >= 2009) {
                // Degenerate: vt == 0, vb[0] == 0, vb[1] == ONE => P0 == 0, deg(P1) == 6
                for (int r = 0; r < 6; ++r) vt[r] = Z;
                vb[0] = Z;
                vb[1] = 0; // ONE
            }
            uint8_t neg_inv_sup[5];
            for (int i = 0; i < 5; ++i) neg_inv_sup[i] = B.sub27[Z][B.inv27[A[i][i + 1]]];
            uint32_t mask_ref = 0;
            for (uint8_t w3 = 0; w3 <= Z; ++w3) {
                uint8_t ex[6], ey[6];
                ex[0] = 0; ey[0] = Z;
                for (int i = 0; i < 5; ++i) {
                    uint8_t diag = B.add27[A[i][i]][w3];
                    uint8_t sx = B.mul27[diag][ex[i]];
                    uint8_t sy = B.add27[vt[i]][B.mul27[diag][ey[i]]];
                    for (int j = 0; j < i; ++j) {
                        sx = B.add27[sx][B.mul27[A[i][j]][ex[j]]];
                        if (j > 0) sy = B.add27[sy][B.mul27[A[i][j]][ey[j]]];
                    }
                    ex[i + 1] = B.mul27[sx][neg_inv_sup[i]];
                    ey[i + 1] = B.mul27[sy][neg_inv_sup[i]];
                }
                uint8_t d5 = B.add27[A[5][5]][w3];
                uint8_t r00 = B.mul27[d5][ex[5]];
                uint8_t r01 = B.add27[vt[5]][B.mul27[d5][ey[5]]];
                for (int j = 0; j < 5; ++j) {
                    r00 = B.add27[r00][B.mul27[A[5][j]][ex[j]]];
                    if (j > 0) r01 = B.add27[r01][B.mul27[A[5][j]][ey[j]]];
                }
                uint8_t r10 = Z, r11 = vb[0], r20 = Z, r21 = vb[1];
                for (int j = 0; j < 6; ++j) {
                    r10 = B.add27[r10][B.mul27[Cb[0][j]][ex[j]]];
                    r20 = B.add27[r20][B.mul27[Cb[1][j]][ex[j]]];
                    if (j > 0) {
                        r11 = B.add27[r11][B.mul27[Cb[0][j]][ey[j]]];
                        r21 = B.add27[r21][B.mul27[Cb[1][j]][ey[j]]];
                    }
                }
                if (B.mul27[r00][r11] == B.mul27[r01][r10] &&
                    B.mul27[r00][r21] == B.mul27[r01][r20] &&
                    B.mul27[r10][r21] == B.mul27[r11][r20]) {
                    mask_ref |= (1u << w3);
                }
            }
            uint8_t w3s[27];
            int nh = Q27FastSearch::find_hits_poly(B, A, vt, Cb, vb, w3s);
            uint32_t mask_new = 0;
            for (int i = 0; i < nh; ++i) mask_new |= (1u << w3s[i]);
            CHAR3_REQUIRE(mask_ref == mask_new, "Q27FastSearch::find_hits_poly bitmask mismatch");
            total_hits += nh;
        }
        std::printf("[PASS] Q27FastSearch::find_hits_poly exact match across 2012 Hessenberg pencils (2000 random + 12 degenerate, %d hits)\n",
                    total_hits);
    }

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

    // 3b. Verify Poly12::factor_over_subfield rejects non-GF(3^6) coefficients when sub_k == 6
    {
        uint32_t non_gf729 = 0;
        for (uint32_t c = 0; c < GF3_12::Q; ++c) {
            if (!GF3_12::is_in_gf729(c)) { non_gf729 = c; break; }
        }
        Poly12 bad_p;
        bad_p.c = {non_gf729, GF3_12::ONE};
        bool threw = false;
        try {
            (void)Poly12::factor_over_subfield(bad_p, 6);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHAR3_REQUIRE(threw, "Poly12::factor_over_subfield(..., 6) must reject non-GF(3^6) coeffs");
        std::printf("[PASS] Poly12::factor_over_subfield rejects non-GF(3^6) coeffs for sub_k=6\n");
    }

    // 4. Verify Classical Special-Q identity mod I97 on random degree 5 and degree 7 irreducibles over GF(3^6)
    FactorBaseTable dummy_fb;
    dummy_fb.num_orbits = rep.num_orbits;
    dummy_fb.n_mod = rep.n_mod;
    dummy_fb.orbit_logs.assign(rep.num_orbits, U320(0));
    Char3_97Descent desc(rep, dummy_fb);

    // 4. Verify Galois-orbit cycle guard in Char3_97Descent::try_deg2_promote / try_log_deg2_recursive
    {
        Poly12 P2;
        uint32_t r2[2];
        while (true) {
            uint32_t p0 = rng() % GF3_12::Q;
            uint32_t p1 = rng() % GF3_12::Q;
            if (p1 == GF3_12::ZERO) continue;
            if (GF3_12::instance().roots_deg2(p1, p0, r2) == 0) {
                P2 = Poly12({p0, p1, GF3_12::ONE});
                break;
            }
        }
        Poly12 P2_frob({GF3_12::frob3(P2.c[0]), GF3_12::frob3(P2.c[1]), GF3_12::ONE});
        auto p2_key = desc.canonical_key(P2).first;
        U320 tmp_log(0);
        uint64_t calls2_before = desc.stat_deg2_calls.load();
        uint64_t calls3_before = desc.stat_deg3_calls.load();
        {
            Char3_97Descent::ActiveOrbitGuard guard(p2_key);
            CHAR3_REQUIRE(!desc.try_log_deg2_recursive(P2_frob, 0, tmp_log),
                          "try_log_deg2_recursive must bail out on active promote Galois orbit");
            CHAR3_REQUIRE(!desc.try_deg2_promote(P2_frob, 4, tmp_log),
                          "try_deg2_promote must bail out on active promote Galois orbit");
            CHAR3_REQUIRE(desc.stat_deg2_calls.load() == calls2_before,
                          "active promote Galois-orbit guard must skip direct/q27 work");
            CHAR3_REQUIRE(desc.stat_deg3_calls.load() == calls3_before,
                          "active promote Galois-orbit guard must skip D=3 attempts");
        }
        CHAR3_REQUIRE(!Char3_97Descent::is_active_promote_orbit(p2_key),
                      "ActiveOrbitGuard must pop orbit on scope exit");
        std::printf("[PASS] Galois-orbit cycle guard blocks re-entry into Pm's orbit across Frobenius conjugates\n");
    }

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
