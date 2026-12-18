#include "fp184.hpp"
#include "pairing184.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace bls12_184;

namespace {

// Deterministic SplitMix64 PRNG for reproducible tests
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    Fp next_fp_canon(const Fp& p) {
        Fp x{{next_u64(), next_u64(), next_u64()}};
        return fp_mod_p(p, x);
    }
    Fp next_fp_mont(const CurveParams& ctx) {
        return fp_to_mont(ctx, next_fp_canon(ctx.p));
    }
    Fr next_fr_canon(const Fr& r) {
        Fr x{{next_u64(), next_u64()}};
        return fr_mod_r(r, x);
    }
    Fp2 next_fp2_mont(const CurveParams& ctx) {
        return Fp2{next_fp_mont(ctx), next_fp_mont(ctx)};
    }
    Fp12 next_fp12_mont(const CurveParams& ctx) {
        return Fp12{
            Fp6{next_fp2_mont(ctx), next_fp2_mont(ctx), next_fp2_mont(ctx)},
            Fp6{next_fp2_mont(ctx), next_fp2_mont(ctx), next_fp2_mont(ctx)}};
    }
};

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);       \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

// Reference affine Miller loop for cross-checking Jacobian Miller loop
Fp12 miller_loop_affine_ref(const CurveParams& ctx, const G1Point& P, const G2Point& Q) {
    if (P.inf || Q.inf || ctx.u_seed == 0ULL) return fp12_one(ctx);
    int msb = 63 - __builtin_clzll(ctx.u_seed);
    G2Point T = Q;
    Fp12 f = fp12_one(ctx);
    Fp2 two_fp2 = fp2_dbl(ctx, fp2_one(ctx));
    Fp2 three_fp2 = fp2_add(ctx, two_fp2, fp2_one(ctx));
    for (int bit = msb - 1; bit >= 0; --bit) {
        f = fp12_sqr(ctx, f);
        // Doubling line at T
        Fp2 lam = fp2_mul(ctx, fp2_mul(ctx, three_fp2, fp2_sqr(ctx, T.x)),
                          fp2_inv(ctx, fp2_dbl(ctx, T.y)));
        Fp2 x3 = fp2_sub(ctx, fp2_sqr(ctx, lam), fp2_dbl(ctx, T.x));
        Fp2 y3 = fp2_sub(ctx, fp2_mul(ctx, lam, fp2_sub(ctx, T.x, x3)), T.y);
        Fp2 c10 = fp2_neg(ctx, detail::fp2_scale_fp(ctx, lam, P.x));
        Fp2 c11 = fp2_sub(ctx, fp2_mul(ctx, lam, T.x), T.y);
        Fp12 ell_dbl{Fp6{Fp2{P.y, fp_zero()}, fp2_zero(), fp2_zero()},
                     Fp6{c10, c11, fp2_zero()}};
        f = fp12_mul(ctx, f, ell_dbl);
        T = G2Point{x3, y3, false};

        if ((ctx.u_seed >> bit) & 1ULL) {
            Fp2 lam_a = fp2_mul(ctx, fp2_sub(ctx, Q.y, T.y),
                                fp2_inv(ctx, fp2_sub(ctx, Q.x, T.x)));
            Fp2 xa = fp2_sub(ctx, fp2_sub(ctx, fp2_sqr(ctx, lam_a), T.x), Q.x);
            Fp2 ya = fp2_sub(ctx, fp2_mul(ctx, lam_a, fp2_sub(ctx, T.x, xa)), T.y);
            Fp2 a10 = fp2_neg(ctx, detail::fp2_scale_fp(ctx, lam_a, P.x));
            Fp2 a11 = fp2_sub(ctx, fp2_mul(ctx, lam_a, Q.x), Q.y);
            Fp12 ell_add{Fp6{Fp2{P.y, fp_zero()}, fp2_zero(), fp2_zero()},
                         Fp6{a10, a11, fp2_zero()}};
            f = fp12_mul(ctx, f, ell_add);
            T = G2Point{xa, ya, false};
        }
    }
    return f;
}

// Direct Fp12 polynomial arithmetic for bit-for-bit verification of torus12_orbit_leaf
std::vector<Fp12> fp12_poly_add(const CurveParams& ctx,
                                const std::vector<Fp12>& A,
                                const std::vector<Fp12>& B) {
    size_t n = std::max(A.size(), B.size());
    std::vector<Fp12> C(n, fp12_zero());
    for (size_t i = 0; i < n; ++i) {
        Fp12 a = (i < A.size()) ? A[i] : fp12_zero();
        Fp12 b = (i < B.size()) ? B[i] : fp12_zero();
        C[i] = fp12_add(ctx, a, b);
    }
    return C;
}

std::vector<Fp12> fp12_poly_mul(const CurveParams& ctx,
                                const std::vector<Fp12>& A,
                                const std::vector<Fp12>& B) {
    std::vector<Fp12> C(A.size() + B.size() - 1, fp12_zero());
    for (size_t i = 0; i < A.size(); ++i) {
        for (size_t j = 0; j < B.size(); ++j) {
            C[i + j] = fp12_add(ctx, C[i + j], fp12_mul(ctx, A[i], B[j]));
        }
    }
    return C;
}

void test_curve_constants() {
    const CurveParams& c184 = bls12_184_params();
    CHECK(c184.p_inv64 == 0x2b7c29ee43470551ULL);
    CHECK(fp_eq(c184.one_mont, fp_from_hex("0x4fd79cc0d4a293e833f05acc7c9030c6cf9eb3310b9499")));
    CHECK(fp_eq(c184.r2_mod_p, fp_from_hex("0x9b60e183c5fa2da45b01a1fa7fc7a288e2b4203fd1ff19")));
    CHECK(c184.r_inv64 == 0xb0366bf2b8731a6fULL);
    CHECK(fr_eq(c184.rr2_mod_r, fr_from_hex("0x357c93906a56138f716b579ebf0681c")));
    CHECK(fr_eq(c184.frob_p_mod_r, Fr{{c184.u_seed, 0ULL}}));

    Fp2 b_tw_184 = fp2_from_mont(c184, c184.b_twist);
    CHECK(fp_eq(b_tw_184.c0, fp_from_hex("0x2443885a188f70abe8b61dbbcf245eb6d92a75e6de85ab")));
    CHECK(fp_eq(b_tw_184.c1, fp_from_hex("0x488710b4311ee157d16c3b779e48bd6db254ebcdbd0b52")));

    const CurveParams& toy = bls12_toy_params();
    CHECK(toy.p_inv64 == 0x2f648e1b74c42659ULL);
    CHECK(fp_eq(toy.one_mont, fp_from_hex("0x4432e0e52229f1548")));
    CHECK(fp_eq(toy.r2_mod_p, fp_from_hex("0x34bb5ac53159643b0")));
    CHECK(toy.r_inv64 == 0xdf2895586cfbb1efULL);
    CHECK(fr_eq(toy.rr2_mod_r, fr_from_hex("0x16621230b2f5")));
    CHECK(fr_eq(toy.frob_p_mod_r, Fr{{toy.u_seed, 0ULL}}));

    Fp2 b_tw_toy = fp2_from_mont(toy, toy.b_twist);
    CHECK(fp_eq(b_tw_toy.c0, fp_from_hex("0xe1b1db48ddc972d3")));
    CHECK(fp_eq(b_tw_toy.c1, fp_from_hex("0x1c363b691bb92e5a2")));

    // Verify xi_p1_6[j] == xi^{(j+1)*(p-1)/6} and xi is QNR & CNR in Fp2
    for (const CurveParams* cp : {&c184, &toy}) {
        const CurveParams& ctx = *cp;
        Fp2 xi_6 = fp2_pow_u64(ctx, ctx.xi_p1_6[0], 6ULL);
        // xi^p = conj(xi), so xi^{p-1} = conj(xi) * xi^{-1}
        Fp2 xi_pm1 = fp2_mul(ctx, fp2_conj(ctx, ctx.xi), fp2_inv(ctx, ctx.xi));
        CHECK(fp2_eq(xi_6, xi_pm1));
        for (int j = 1; j < 5; ++j) {
            CHECK(fp2_eq(ctx.xi_p1_6[j], fp2_mul(ctx, ctx.xi_p1_6[j - 1], ctx.xi_p1_6[0])));
        }
        // Check QNR: xi^{(p^2-1)/2} == -1
        // (p^2-1)/2 = ((p-1)/2)*(p+1): compute (xi^{p+1})^{(p-1)/2} = norm(xi)^{(p-1)/2}
        Fp norm_xi = fp_add(ctx, fp_sqr(ctx, ctx.xi.c0), fp_sqr(ctx, ctx.xi.c1));
        Fp p_m1_div2 = detail::fp_div_u64(fp_sub_mod(ctx.p, ctx.p, fp_one_canon()), 2ULL);
        Fp qnr_chk = fp_pow(ctx, norm_xi, p_m1_div2.v, 3);
        CHECK(fp_eq(qnr_chk, fp_neg(ctx, ctx.one_mont)));
        // Check CNR: xi^{(p^2-1)/3} != 1
        // xi^{(p-1)/3} * xi^{p(p-1)/3} = xi_p1_6[1] * conj(xi_p1_6[1])? Wait:
        // (p^2-1)/3 = ((p-1)/6) * 2 * (p+1), so norm(xi_p1_6[1]) = (xi^{(p-1)/3})^{p+1} = xi^{(p^2-1)/3}!
        Fp cnr_chk = fp_add(ctx, fp_sqr(ctx, ctx.xi_p1_6[1].c0), fp_sqr(ctx, ctx.xi_p1_6[1].c1));
        CHECK(!fp_eq(cnr_chk, ctx.one_mont));
    }
    std::printf("[PASS] CurveParams constants & tower non-residue checks\n");
}

void test_fp_arithmetic(const CurveParams& ctx, Rng& rng) {
    // Conversions & edge cases near p and R
    Fp p_m1 = fp_sub_mod(ctx.p, ctx.p, fp_one_canon());
    Fp p_m2 = fp_sub_mod(ctx.p, ctx.p, Fp{{2ULL, 0ULL, 0ULL}});
    CHECK(fp_eq(fp_from_mont(ctx, ctx.one_mont), fp_one_canon()));
    CHECK(fp_eq(fp_to_mont(ctx, fp_one_canon()), ctx.one_mont));
    CHECK(fp_is_zero(fp_from_mont(ctx, fp_zero())));
    CHECK(fp_is_zero(fp_to_mont(ctx, fp_zero())));
    CHECK(fp_eq(fp_from_mont(ctx, fp_to_mont(ctx, p_m1)), p_m1));
    CHECK(fp_eq(fp_to_canon(ctx, fp_to_mont(ctx, p_m2)), p_m2));

    // Edge values near R = 2^192 and p
    Fp max_fp{{0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL}};
    Fp max_mod = fp_mod_p(ctx.p, max_fp);
    CHECK(fp_lt(max_mod, ctx.p));
    CHECK(fp_eq(fp_mod_p(ctx.p, ctx.p), fp_zero()));
    Fp p_plus_5 = ctx.p;
    // safe add 5 to p_plus_5
    Fp five{{5ULL, 0ULL, 0ULL}};
    detail::add3(ctx.p, five, p_plus_5);
    CHECK(fp_eq(fp_mod_p(ctx.p, p_plus_5), five));

    // (-1)^2 == 1, (p-1) + 1 == 0
    Fp neg1 = fp_to_mont(ctx, p_m1);
    CHECK(fp_eq(neg1, fp_neg(ctx, ctx.one_mont)));
    CHECK(fp_eq(fp_sqr(ctx, neg1), ctx.one_mont));
    CHECK(fp_is_zero(fp_add(ctx, neg1, ctx.one_mont)));

    // Fp inversion & Fermat's Little Theorem on random elements
    for (int i = 0; i < 64; ++i) {
        Fp a = rng.next_fp_canon(ctx.p);
        Fp b = rng.next_fp_canon(ctx.p);
        Fp c = rng.next_fp_canon(ctx.p);
        Fp am = fp_to_mont(ctx, a);
        Fp bm = fp_to_mont(ctx, b);
        Fp cm = fp_to_mont(ctx, c);

        // Round-trip & hex round-trip
        CHECK(fp_eq(fp_from_mont(ctx, am), a));
        CHECK(fp_eq(fp_from_hex(fp_to_hex(a)), a));

        // Add/sub/neg identities
        CHECK(fp_eq(fp_add(ctx, am, bm), fp_add_mod(ctx.p, am, bm)));
        CHECK(fp_eq(fp_sub(ctx, fp_add(ctx, am, bm), bm), am));
        CHECK(fp_is_zero(fp_add(ctx, am, fp_neg(ctx, am))));

        // Distributivity & commutativity
        Fp lhs = fp_mul(ctx, fp_add(ctx, am, bm), cm);
        Fp rhs = fp_add(ctx, fp_mul(ctx, am, cm), fp_mul(ctx, bm, cm));
        CHECK(fp_eq(lhs, rhs));
        CHECK(fp_eq(fp_mul(ctx, am, am), fp_sqr(ctx, am)));

        // Canonical mul matches Montgomery mul
        Fp prod_m = fp_from_mont(ctx, fp_mul(ctx, am, bm));
        Fp prod_c = fp_mul_canon(ctx, a, b);
        CHECK(fp_eq(prod_m, prod_c));

        // Inversion & a^p == a
        if (!fp_is_zero(am)) {
            Fp ainv = fp_inv(ctx, am);
            CHECK(fp_eq(fp_mul(ctx, am, ainv), ctx.one_mont));
        }
        CHECK(fp_eq(fp_pow(ctx, am, ctx.p.v, 3), am));
    }
    std::printf("[PASS] Fp Montgomery & modular arithmetic (%s)\n", ctx.name);
}

void test_fr_arithmetic(const CurveParams& ctx, Rng& rng) {
    Fr r_m1 = fr_sub_mod(ctx.r, ctx.r, fr_one_canon());
    CHECK(fr_is_zero(fr_add(ctx, r_m1, fr_one_canon())));
    CHECK(fr_eq(fr_neg(ctx, fr_one_canon()), r_m1));
    CHECK(fr_eq(fr_sqr_canon(ctx, r_m1), fr_one_canon()));

    for (int i = 0; i < 64; ++i) {
        Fr a = rng.next_fr_canon(ctx.r);
        Fr b = rng.next_fr_canon(ctx.r);
        Fr c = rng.next_fr_canon(ctx.r);

        CHECK(fr_eq(fr_from_hex(fr_to_hex(a)), a));
        CHECK(fr_eq(fr_from_mont(ctx, fr_to_mont(ctx, a)), a));
        CHECK(fr_eq(fr_sub(ctx, fr_add(ctx, a, b), b), a));
        CHECK(fr_is_zero(fr_add(ctx, a, fr_neg(ctx, a))));

        Fr lhs = fr_mul_canon(ctx, fr_add(ctx, a, b), c);
        Fr rhs = fr_add(ctx, fr_mul_canon(ctx, a, c), fr_mul_canon(ctx, b, c));
        CHECK(fr_eq(lhs, rhs));

        if (!fr_is_zero(a)) {
            Fr ainv = fr_inv_canon(ctx, a);
            CHECK(fr_eq(fr_mul_canon(ctx, a, ainv), fr_one_canon()));
        }
        CHECK(fr_eq(fr_pow_canon(ctx, a, ctx.r.v, 2), a));
    }
    std::printf("[PASS] Fr arithmetic (%s)\n", ctx.name);
}

void test_tower_and_frobenius(const CurveParams& ctx, Rng& rng) {
    for (int i = 0; i < 16; ++i) {
        Fp2 x2 = rng.next_fp2_mont(ctx);
        Fp2 y2 = rng.next_fp2_mont(ctx);
        CHECK(fp2_eq(fp2_sqr(ctx, x2), fp2_mul(ctx, x2, x2)));
        CHECK(fp2_eq(fp2_mul_xi(ctx, x2), fp2_mul(ctx, x2, ctx.xi)));
        if (!fp2_is_zero(x2)) {
            CHECK(fp2_eq(fp2_mul(ctx, x2, fp2_inv(ctx, x2)), fp2_one(ctx)));
        }
        CHECK(fp2_eq(fp2_mul(ctx, x2, y2), fp2_mul(ctx, y2, x2)));

        Fp6 x6{rng.next_fp2_mont(ctx), rng.next_fp2_mont(ctx), rng.next_fp2_mont(ctx)};
        Fp6 y6{rng.next_fp2_mont(ctx), rng.next_fp2_mont(ctx), rng.next_fp2_mont(ctx)};
        CHECK(fp6_eq(fp6_sqr(ctx, x6), fp6_mul(ctx, x6, x6)));
        if (!fp6_is_zero(x6)) {
            CHECK(fp6_eq(fp6_mul(ctx, x6, fp6_inv(ctx, x6)), fp6_one(ctx)));
        }
        CHECK(fp6_eq(fp6_mul(ctx, x6, y6), fp6_mul(ctx, y6, x6)));

        Fp12 x12 = rng.next_fp12_mont(ctx);
        Fp12 y12 = rng.next_fp12_mont(ctx);
        CHECK(fp12_eq(fp12_sqr(ctx, x12), fp12_mul(ctx, x12, x12)));
        if (!fp12_is_zero(x12)) {
            CHECK(fp12_eq(fp12_mul(ctx, x12, fp12_inv(ctx, x12)), fp12_one(ctx)));
        }
        CHECK(fp12_eq(fp12_mul(ctx, x12, y12), fp12_mul(ctx, y12, x12)));
        CHECK(fp12_eq(fp12_from_mont(ctx, fp12_to_mont(ctx, fp12_from_mont(ctx, x12))),
                      fp12_from_mont(ctx, x12)));

        // Frobenius k = 0..12 against explicit p-th powers
        Fp12 p_pow = x12;
        CHECK(fp12_eq(fp12_frobenius(ctx, x12, 0), x12));
        for (int k = 1; k <= 12; ++k) {
            p_pow = fp12_pow(ctx, p_pow, ctx.p.v, 3);
            CHECK(fp12_eq(fp12_frobenius(ctx, x12, k), p_pow));
        }
        CHECK(fp12_eq(p_pow, x12));
    }
    std::printf("[PASS] Fp2/Fp6/Fp12 tower & Frobenius k=0..12 (%s)\n", ctx.name);
}

void test_ec_groups(const CurveParams& ctx, Rng& rng) {
    // G1 checks
    CHECK(!ctx.G.inf);
    CHECK(g1_is_on_curve(ctx, ctx.G));
    CHECK(g1_mul(ctx, ctx.G, ctx.r).inf);
    CHECK(g1_mul_u64(ctx, ctx.G, 0ULL).inf);
    CHECK(g1_eq(ctx, g1_mul_u64(ctx, ctx.G, 1ULL), ctx.G));
    CHECK(g1_eq(ctx, g1_mul_u64(ctx, ctx.G, 2ULL), g1_double(ctx, ctx.G)));
    CHECK(g1_add(ctx, ctx.G, g1_neg(ctx, ctx.G)).inf);

    // G2 checks
    CHECK(!ctx.Q.inf);
    CHECK(g2_is_on_curve(ctx, ctx.Q));
    CHECK(g2_mul(ctx, ctx.Q, ctx.r).inf);
    CHECK(g2_mul_u64(ctx, ctx.Q, 0ULL).inf);
    CHECK(g2_eq(ctx, g2_mul_u64(ctx, ctx.Q, 1ULL), ctx.Q));
    CHECK(g2_eq(ctx, g2_mul_u64(ctx, ctx.Q, 2ULL), g2_double(ctx, ctx.Q)));
    CHECK(g2_add(ctx, ctx.Q, g2_neg(ctx, ctx.Q)).inf);

    for (int i = 0; i < 8; ++i) {
        Fr a = rng.next_fr_canon(ctx.r);
        Fr b = rng.next_fr_canon(ctx.r);
        Fr ab = fr_add(ctx, a, b);

        G1Point aG = g1_mul(ctx, ctx.G, a);
        G1Point bG = g1_mul(ctx, ctx.G, b);
        G1Point abG = g1_mul(ctx, ctx.G, ab);
        CHECK(g1_is_on_curve(ctx, aG));
        CHECK(g1_eq(ctx, g1_add(ctx, aG, bG), abG));

        G2Point aQ = g2_mul(ctx, ctx.Q, a);
        G2Point bQ = g2_mul(ctx, ctx.Q, b);
        G2Point abQ = g2_mul(ctx, ctx.Q, ab);
        CHECK(g2_is_on_curve(ctx, aQ));
        CHECK(g2_eq(ctx, g2_add(ctx, aQ, bQ), abQ));
    }
    std::printf("[PASS] G1 & G2 subgroup & group-law checks (%s)\n", ctx.name);
}

void test_pairing(const CurveParams& ctx, Rng& rng) {
    // Check Jacobian Miller loop vs Affine Miller loop after final exponentiation
    Fp12 g_jac = optimal_ate_pairing(ctx, ctx.G, ctx.Q);
    Fp12 g_aff = final_exponentiation(ctx, miller_loop_affine_ref(ctx, ctx.G, ctx.Q));
    CHECK(fp12_eq(g_jac, g_aff));

    // Subgroup order & T_12(Fp) membership
    CHECK(!fp12_is_one(ctx, g_jac));
    CHECK(fp12_is_one(ctx, fp12_pow_fr(ctx, g_jac, ctx.r)));
    CHECK(fp12_eq(fp12_frobenius(ctx, g_jac, 6), fp12_conj(ctx, g_jac)));
    CHECK(fp12_is_one(ctx, fp12_mul(ctx, g_jac, fp12_conj(ctx, g_jac))));

    // Infinity edge cases
    CHECK(fp12_is_one(ctx, optimal_ate_pairing(ctx, g1_infinity(), ctx.Q)));
    CHECK(fp12_is_one(ctx, optimal_ate_pairing(ctx, ctx.G, g2_infinity())));

    // Negation
    G1Point negG = g1_neg(ctx, ctx.G);
    CHECK(fp12_eq(optimal_ate_pairing(ctx, negG, ctx.Q), fp12_conj(ctx, g_jac)));

    // Bilinearity & z = e(x*G, Q) == g^x across small & full-width scalars
    std::vector<Fr> test_scalars = {
        fr_one_canon(),
        fr_from_u64(ctx, 2ULL),
        fr_from_u64(ctx, 123456789ULL),
        fr_sub_mod(ctx.r, ctx.r, fr_one_canon()),
    };
    for (int i = 0; i < 4; ++i) {
        test_scalars.push_back(rng.next_fr_canon(ctx.r));
    }

    for (size_t i = 0; i < test_scalars.size(); ++i) {
        Fr a = test_scalars[i];
        Fr b = test_scalars[(i + 3) % test_scalars.size()];
        Fr ab = fr_mul_canon(ctx, a, b);

        G1Point aG = g1_mul(ctx, ctx.G, a);
        G2Point bQ = g2_mul(ctx, ctx.Q, b);

        // z = e(aG, Q) == g^a
        Fp12 z = optimal_ate_pairing(ctx, aG, ctx.Q);
        Fp12 g_a = fp12_pow_fr(ctx, g_jac, a);
        CHECK(fp12_eq(z, g_a));

        // e(aG, bQ) == g^{ab}
        Fp12 e_ab = optimal_ate_pairing(ctx, aG, bQ);
        Fp12 g_ab = fp12_pow_fr(ctx, g_jac, ab);
        CHECK(fp12_eq(e_ab, g_ab));
    }
    std::printf("[PASS] Optimal Ate pairing bilinearity & order checks (%s)\n", ctx.name);
}

// Verify prop:torus12 denominator mul count <= 21 (17 when xi = 2 + i)
void check_torus12_mul_count(const CurveParams& ctx, const Fp12& omega) {
    int muls = 0;
    auto mul = [&](const Fp& a, const Fp& b) {
        ++muls;
        return fp_mul(ctx, a, b);
    };
    auto sqr = [&](const Fp& a) {
        ++muls;
        return fp_sqr(ctx, a);
    };
    auto fp2_mul_c = [&](const Fp2& a, const Fp2& b) {
        Fp aa = mul(a.c0, b.c0);
        Fp bb = mul(a.c1, b.c1);
        Fp c0 = fp_sub(ctx, aa, bb);
        Fp c1 = fp_sub(ctx, mul(fp_add(ctx, a.c0, a.c1), fp_add(ctx, b.c0, b.c1)),
                       fp_add(ctx, aa, bb));
        return Fp2{c0, c1};
    };
    auto fp2_sqr_c = [&](const Fp2& a) {
        Fp c0 = mul(fp_sub(ctx, a.c0, a.c1), fp_add(ctx, a.c0, a.c1));
        Fp c1 = fp_dbl(ctx, mul(a.c0, a.c1));
        return Fp2{c0, c1};
    };

    Fp6 tau = fp6_dbl(ctx, omega.c0);
    Fp2 a1 = fp2_add(ctx, tau.c0, fp2_dbl(ctx, tau.c0));
    Fp2 t0_sq = fp2_sqr_c(tau.c0);
    Fp2 t1_t2 = fp2_mul_c(tau.c1, tau.c2);
    Fp2 xi_t1_t2 = ctx.xi_is_2_plus_i ? fp2_mul_xi(ctx, t1_t2) : fp2_mul_c(t1_t2, ctx.xi);
    Fp2 diff = fp2_sub(ctx, t0_sq, xi_t1_t2);
    Fp2 a2 = fp2_add(ctx, diff, fp2_dbl(ctx, diff));
    Fp2 t0_sq_3 = fp2_add(ctx, t0_sq, fp2_dbl(ctx, t0_sq));
    Fp2 a1_sq = fp2_add(ctx, t0_sq_3, fp2_dbl(ctx, t0_sq_3));
    Fp four = fp_dbl(ctx, fp_dbl(ctx, ctx.one_mont));
    Fp2 a3 = fp2_sub(ctx, a1_sq, fp2_dbl(ctx, a2));
    a3.c0 = fp_sub(ctx, a3.c0, four);

    Fp2 p2 = fp2_neg(ctx, a1);
    Fp2 p1 = a2;
    Fp2 p0 = fp2_neg(ctx, a3);

    auto norm2_c = [&](const Fp2& x) { return fp_add(ctx, sqr(x.c0), sqr(x.c1)); };
    auto trace_conj_c = [&](const Fp2& x, const Fp2& y) {
        return fp_dbl(ctx, fp_add(ctx, mul(x.c0, y.c0), mul(x.c1, y.c1)));
    };
    Fp u4 = fp_add(ctx, fp_dbl(ctx, p1.c0), norm2_c(p2));
    Fp u3 = fp_add(ctx, fp_dbl(ctx, p0.c0), trace_conj_c(p1, p2));
    Fp u2 = fp_add(ctx, norm2_c(p1), trace_conj_c(p0, p2));
    Fp u1 = trace_conj_c(p0, p1);
    Fp u0 = norm2_c(p0);
    (void)u4;
    (void)u3;
    (void)u2;
    (void)u1;
    (void)u0;

    CHECK(muls <= 21);
    if (ctx.xi_is_2_plus_i) {
        CHECK(muls == 17);
    }
}

void verify_leaf_against_direct(const CurveParams& ctx, const Fp12& omega, const Fp12& nu) {
    Fp out_N[12];
    Fp out_D_tilde[12];
    torus12_orbit_leaf(ctx, omega, nu, out_N, out_D_tilde);

    // Check canonical [0, p) bounds & out_D_tilde[11] == 1
    CHECK(fp_eq(out_D_tilde[11], fp_one_canon()));
    for (int i = 0; i < 12; ++i) {
        CHECK(fp_lt(out_N[i], ctx.p));
        CHECK(fp_lt(out_D_tilde[i], ctx.p));
    }

    // Check palindromic symmetry of D_leaf(X) = 1 + X * D_tilde(X)
    CHECK(fp_eq(out_D_tilde[10], out_D_tilde[0]));
    CHECK(fp_eq(out_D_tilde[9], out_D_tilde[1]));
    CHECK(fp_eq(out_D_tilde[8], out_D_tilde[2]));
    CHECK(fp_eq(out_D_tilde[7], out_D_tilde[3]));
    CHECK(fp_eq(out_D_tilde[6], out_D_tilde[4]));

    // Build direct Fp12 product: sum_{t=0}^{11} nu^{p^t} / (1 - omega^{p^t} X)
    std::vector<std::pair<std::vector<Fp12>, std::vector<Fp12>>> leaves;
    Fp12 om_t = omega;
    Fp12 nu_t = nu;
    Fp12 one12 = fp12_one(ctx);
    for (int t = 0; t < 12; ++t) {
        std::vector<Fp12> num = {nu_t};
        std::vector<Fp12> den = {one12, fp12_neg(ctx, om_t)};
        leaves.push_back({num, den});
        om_t = fp12_frobenius_1(ctx, om_t);
        nu_t = fp12_frobenius_1(ctx, nu_t);
    }

    while (leaves.size() > 1) {
        std::vector<std::pair<std::vector<Fp12>, std::vector<Fp12>>> nxt;
        for (size_t i = 0; i < leaves.size(); i += 2) {
            if (i + 1 < leaves.size()) {
                auto N = fp12_poly_add(ctx,
                                       fp12_poly_mul(ctx, leaves[i].first, leaves[i + 1].second),
                                       fp12_poly_mul(ctx, leaves[i + 1].first, leaves[i].second));
                auto D = fp12_poly_mul(ctx, leaves[i].second, leaves[i + 1].second);
                nxt.push_back({N, D});
            } else {
                nxt.push_back(leaves[i]);
            }
        }
        leaves = std::move(nxt);
    }

    const auto& N_dir = leaves[0].first;
    const auto& D_dir = leaves[0].second;
    CHECK(N_dir.size() == 12);
    CHECK(D_dir.size() == 13);

    // Every coefficient of N_dir and D_dir must lie strictly in Fp
    Fp12 d0_canon = fp12_from_mont(ctx, D_dir[0]);
    CHECK(fp_eq(d0_canon.c0.c0.c0, fp_one_canon()));
    CHECK(fp_is_zero(d0_canon.c0.c0.c1));
    CHECK(fp2_is_zero(d0_canon.c0.c1) && fp2_is_zero(d0_canon.c0.c2) && fp6_is_zero(d0_canon.c1));

    for (int i = 0; i < 12; ++i) {
        Fp12 nc = fp12_from_mont(ctx, N_dir[i]);
        CHECK(fp_is_zero(nc.c0.c0.c1));
        CHECK(fp2_is_zero(nc.c0.c1) && fp2_is_zero(nc.c0.c2) && fp6_is_zero(nc.c1));
        CHECK(fp_eq(out_N[i], nc.c0.c0.c0));

        Fp12 dc = fp12_from_mont(ctx, D_dir[i + 1]);
        CHECK(fp_is_zero(dc.c0.c0.c1));
        CHECK(fp2_is_zero(dc.c0.c1) && fp2_is_zero(dc.c0.c2) && fp6_is_zero(dc.c1));
        CHECK(fp_eq(out_D_tilde[i], dc.c0.c0.c0));
    }

    // Also verify power-series expansion N_leaf / D_leaf mod X^16 matches Tr(nu * omega^i)
    Fp D_full[13];
    D_full[0] = ctx.one_mont;
    for (int i = 0; i < 12; ++i) D_full[i + 1] = fp_to_mont(ctx, out_D_tilde[i]);
    Fp N_m[12];
    for (int i = 0; i < 12; ++i) N_m[i] = fp_to_mont(ctx, out_N[i]);

    Fp series[16];
    Fp12 om_pow = fp12_one(ctx);
    for (int i = 0; i < 16; ++i) {
        Fp sum = (i < 12) ? N_m[i] : fp_zero();
        for (int j = 1; j <= std::min(i, 12); ++j) {
            sum = fp_sub(ctx, sum, fp_mul(ctx, D_full[j], series[i - j]));
        }
        series[i] = sum;

        // Tr_{Fp12/Fp}(nu * omega^i) = sum_{t=0}^{11} (nu * omega^i)^{p^t}
        Fp12 term = fp12_mul(ctx, nu, om_pow);
        Fp12 tr = fp12_zero();
        Fp12 cur = term;
        for (int t = 0; t < 12; ++t) {
            tr = fp12_add(ctx, tr, cur);
            cur = fp12_frobenius_1(ctx, cur);
        }
        CHECK(fp_eq(series[i], tr.c0.c0.c0));
        om_pow = fp12_mul(ctx, om_pow, omega);
    }
}

void test_torus12_leaves(const CurveParams& ctx, Rng& rng) {
    Fp12 g = optimal_ate_pairing(ctx, ctx.G, ctx.Q);

    // 1. Test with omega = g^{h*beta}, nu = g^{h*a} and weighted nu = w * g^{h*a}
    for (int trial = 0; trial < 8; ++trial) {
        Fr a = rng.next_fr_canon(ctx.r);
        Fr beta = rng.next_fr_canon(ctx.r);
        if (fr_is_zero(beta)) beta = fr_one_canon();
        Fp12 omega = fp12_pow_fr(ctx, g, beta);
        Fp12 nu = fp12_pow_fr(ctx, g, a);
        check_torus12_mul_count(ctx, omega);
        verify_leaf_against_direct(ctx, omega, nu);

        // Weighted by random w in Fp*
        Fp w = rng.next_fp_mont(ctx);
        if (fp_is_zero(w)) w = ctx.one_mont;
        Fp12 w_nu = fp12_scale_fp(ctx, nu, w);
        verify_leaf_against_direct(ctx, omega, w_nu);
    }

    // 2. Test with general random elements in T_12(Fp) (not necessarily in G_T)
    for (int trial = 0; trial < 4; ++trial) {
        auto rand_t12 = [&]() {
            Fp12 x = rng.next_fp12_mont(ctx);
            Fp12 x1 = fp12_mul(ctx, fp12_conj(ctx, x), fp12_inv(ctx, x));
            return fp12_mul(ctx, fp12_frobenius(ctx, x1, 2), x1);
        };
        Fp12 omega = rand_t12();
        Fp12 nu = rand_t12();
        check_torus12_mul_count(ctx, omega);
        verify_leaf_against_direct(ctx, omega, nu);
    }

    std::printf("[PASS] prop:torus12 + Trace-12/6 bit-for-bit vs Fp12 expansion (%s)\n", ctx.name);
}

}  // namespace

int main() {
    test_curve_constants();

    const CurveParams& c184 = bls12_184_params();
    const CurveParams& toy = bls12_toy_params();
    Rng rng(0x20261217ULL);

    for (const CurveParams* cp : {&toy, &c184}) {
        test_fp_arithmetic(*cp, rng);
        test_fr_arithmetic(*cp, rng);
        test_tower_and_frobenius(*cp, rng);
        test_ec_groups(*cp, rng);
        test_pairing(*cp, rng);
        test_torus12_leaves(*cp, rng);
    }

    std::printf("ALL PHASE 1 TESTS PASSED!\n");
    return 0;
}
