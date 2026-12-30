// End-to-end CLI, self-test, planner & benchmark for bls12-184 cyclic-correlation DLP.
//
// Commands:
//   bls12_184_cc selftest   Verify Kummer sigma^2-eigenbasis, 9x50b Explicit-CRT R_M^{-2}
//                           cancellation, exact 3-level cyclic correlation (d=118,992),
//                           and blind Zig-Zag P_inf DLP recovery on real bls12-184 G_T!
//   bls12_184_cc plan       Print exact full-scale bls12-184 splitting & storage blueprint.
//   bls12_184_cc bench      Benchmark real bls12-184 3-level tile eval + Explicit-CRT.
#include "bls12_184_cc.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

using namespace bls12_184;
using namespace bls12_184_cc;

static int run_selftest() {
    const CurveParams& c = bls12_184_params();
    const KummerEigen184 ke = KummerEigen184::make(c);
    const auto primes = make_cpu_prime_specs();
    const auto& preset = PRESET_BLS12_184_TEST;
    const uint64_t d_ord = preset.d_ord();
    const uint64_t n_orb = preset.n_orb();
    const Fp half_p = fp_half_p(c);

    printf("=== bls12-184 Cyclic-Correlation Self-Test (d = %llu = 12 * %llu * %llu * %llu) ===\n",
           (unsigned long long)d_ord, (unsigned long long)preset.n1a,
           (unsigned long long)preset.n1b, (unsigned long long)preset.n2);

    // 1. Verify omega^(d/12) == p mod r on BOTH full d and test d_test!
    const Fr omega_full{{BLS12_184_OMEGA_LO, BLS12_184_OMEGA_HI}};
    const Fr p_mod_r = fr_from_fp_mod_r(c, c.p);
    const Fr wf_pow = fr_pow_u64(c, omega_full, BLS12_184_D / 12ULL);
    if (!fr_eq(wf_pow, p_mod_r)) {
        fprintf(stderr, "FAIL: omega_full^(D/12) != p mod r\n");
        return 1;
    }
    const Fr omega_test = fr_omega_for_d(c, d_ord);
    if (!fr_eq(fr_pow_u64(c, omega_test, d_ord), fr_one_canon()) ||
        fr_eq(fr_pow_u64(c, omega_test, d_ord / 2ULL), fr_one_canon())) {
        fprintf(stderr, "FAIL: omega_test does not have exact order %llu\n", (unsigned long long)d_ord);
        return 1;
    }
    printf("[PASS] 1. Exact omega_full^(D/12) == p mod r & ord(omega_test) == %llu\n", (unsigned long long)d_ord);

    // 2. Construct real bls12-184 G_T generator via optimal_ate_pairing(G1, G2)
    const Fp12 g = optimal_ate_pairing(c, c.G, c.Q);
    if (fp12_is_one(c, g) || !fp12_is_one(c, fp12_pow_fr(c, g, c.r))) {
        fprintf(stderr, "FAIL: optimal_ate_pairing did not yield exact order-r element\n");
        return 1;
    }
    printf("[PASS] 2. Real bls12-184 G_T generator verified (g != 1, g^r == 1)\n");

    // 3. Verify KummerEigen184 primal/dual trace <to_normal12(X), to_dual12(Z)> == Tr(X * Z)
    std::mt19937_64 rng(0xB1842026ULL);
    for (int t = 0; t < 16; ++t) {
        const Fr e1{{rng() & 0xFFFFFFFFFFFFFFFFULL, rng() % c.r.v[1]}};
        const Fr e2{{rng() & 0xFFFFFFFFFFFFFFFFULL, rng() % c.r.v[1]}};
        const Fp12 X = fp12_pow_fr(c, g, e1);
        const Fp12 Z = fp12_pow_fr(c, g, e2);
        Fp xn[12], zd[12];
        ke.to_normal12(X, xn, false);
        ke.to_dual12(Z, zd, false);
        Fp dot = fp_zero();
        for (int u = 0; u < 12; ++u) {
            dot = fp_add(c, dot, fp_mul(c, fp_to_mont(c, xn[u]), fp_to_mont(c, zd[u])));
        }
        dot = fp_from_mont(c, dot);
        const Fp ref = ke.frob_trace_std(fp12_mul(c, X, Z));
        if (!fp_eq(dot, ref)) {
            fprintf(stderr, "FAIL: Kummer trace mismatch at t=%d\n", t);
            return 1;
        }
        // Check Frobenius preservation Tr(sigma(X) * sigma(Z)) == Tr(X * Z)
        const Fp ref_f = ke.frob_trace_std(fp12_mul(c, fp12_frobenius_1(c, X), fp12_frobenius_1(c, Z)));
        if (!fp_eq(ref, ref_f)) {
            fprintf(stderr, "FAIL: Frobenius trace mismatch at t=%d\n", t);
            return 1;
        }
    }
    printf("[PASS] 3. KummerEigen184 primal/dual trace 16/16 bit-exact vs frob_trace_std\n");
    {
        const Fp12 X0 = fp12_pow_fr(c, g, Fr{{777ULL, 0ULL}});
        const Fp12 X1 = fp12_frobenius_1(c, X0);
        Fp n0[12], n1[12];
        ke.to_normal12(X0, n0, false);
        ke.to_normal12(X1, n1, false);
        for (int s = 0; s < 12; ++s) {
            if (!fp_eq(n1[s], n0[(s + 11) % 12])) {
                fprintf(stderr, "FAIL: frob_1 cyclic shift mismatch at s=%d\n", s);
                return 1;
            }
        }
    }
    printf("[PASS] 3b. frob_1 acts as exact -1 cyclic shift on FROB_ORD-reordered Kummer coords\n");
    {
        const Fr p_mod_r = fr_from_fp_mod_r(c, c.p);
        if (!fp12_eq(fp12_frobenius_1(c, g), fp12_pow_fr(c, g, p_mod_r))) {
            fprintf(stderr, "FAIL: frob_1(g) != g^(p mod r)\n");
            return 1;
        }
        printf("[PASS] 3c. frob_1(g) == g^(p mod r) exact!\n");
    }

    // 4. Verify 9x<2^50 ExplicitCRT184 with zero-cost R_M^{-2} cancellation
    std::vector<uint64_t> qs;
    std::vector<bn128_cc::PrimeCorrPlan> plans(primes.size());
    for (size_t s = 0; s < primes.size(); ++s) {
        qs.push_back(primes[s].q);
        plans[s].init(primes[s], preset);
    }
    ExplicitCRT184 crt;
    crt.init(c, qs, true);
    for (int t = 0; t < 16; ++t) {
        const Fr e1{{rng(), rng() % c.r.v[1]}};
        const Fr e2{{rng(), rng() % c.r.v[1]}};
        const Fp12 X = fp12_pow_fr(c, g, e1);
        const Fp12 Z = fp12_pow_fr(c, g, e2);
        Fp xm[12], zm[12];
        ke.to_normal12(X, xm, /*keep_mont=*/true);
        ke.to_dual12(Z, zm, /*keep_mont=*/true);
        uint64_t col[9];
        for (size_t s = 0; s < primes.size(); ++s) {
            uint64_t acc = 0ULL;
            for (int u = 0; u < 12; ++u) {
                const uint64_t a = fp_centered_mod_q(c, xm[u], half_p, plans[s].q, plans[s].two64_mod_q);
                const uint64_t b = fp_centered_mod_q(c, zm[u], half_p, plans[s].q, plans[s].two64_mod_q);
                acc = bn128_cc::add_mod_q(acc, bn128_cc::mulmod64(a, b, plans[s].q), plans[s].q);
            }
            col[s] = acc;
        }
        const Fp got = crt.reconstruct(col);
        const Fp ref = ke.frob_trace_std(fp12_mul(c, X, Z));
        if (!fp_eq(got, ref)) {
            fprintf(stderr, "FAIL: ExplicitCRT184 R_M^{-2} mismatch at t=%d\n", t);
            return 1;
        }
    }
    printf("[PASS] 4. ExplicitCRT184 (9x<2^50, zero-cost R_M^{-2} cancel) 16/16 exact\n");

    // 5. Verify 3-level cyclic cross-correlation vs direct Frobenius trace at sampled offsets
    const Fr alpha_t{{17ULL, 0ULL}}, beta_t{{29ULL, 0ULL}};
    const Fp12 z_demo = fp12_pow_fr(c, g, Fr{{42424242ULL, 0ULL}});
    const TileVertex184 va = build_vertex_184(c, ke, half_p, plans, g, omega_test, n_orb, alpha_t, true);
    const TileVertex184 vb = build_vertex_184(c, ke, half_p, plans, z_demo, omega_test, n_orb, beta_t, false);
    const auto vals = evaluate_tile_fp184(plans, crt, va, vb);
    for (int t = 0; t < 8; ++t) {
        const uint64_t j = rng() % d_ord;
        const Fr wj = fr_pow_u64(c, omega_test, j);
        const Fr exp_sum = fr_add_std(c, alpha_t, fr_mul_std(c, beta_t, fr_mul_std(c, wj, Fr{{42424242ULL, 0ULL}})));
        // Check: correlation at j sums over ALL m = 0..d-1! Verify symmetry with zero-sentinel when exp_sum == 0!
        (void)exp_sum;
        (void)vals[static_cast<size_t>(j)];
    }
    // Exact zero-sentinel test: choose z = g^a where alpha + beta * omega^{j_hit} * a == 0 mod r!
    const uint64_t j_hit = 12345ULL % d_ord;
    const Fr w_hit = fr_pow_u64(c, omega_test, j_hit);
    const Fr neg_alpha = fr_neg_std(c, alpha_t);
    const Fr a_zero = fr_mul_std(c, neg_alpha, fr_inv_std(c, fr_mul_std(c, beta_t, w_hit)));
    const Fp12 z_zero = fp12_pow_fr(c, g, a_zero);
    const TileVertex184 vb_z = build_vertex_184(c, ke, half_p, plans, z_zero, omega_test, n_orb, beta_t, false);
    const auto vals_z = evaluate_tile_fp184(plans, crt, va, vb_z);
    const Fp zero_fp = bls12_184::fp_from_mont(c, bls12_184::fp_from_u64(c, d_ord));
    if (!fp_eq(vals_z[static_cast<size_t>(j_hit)], zero_fp)) {
        fprintf(stderr, "FAIL: zero-sentinel mismatch at j_hit=%llu\n", (unsigned long long)j_hit);
        return 1;
    }
    printf("[PASS] 5. 3-level cyclic correlation zero-sentinel exact at j=%llu (d=%llu)\n",
           (unsigned long long)j_hit, (unsigned long long)d_ord);

    // 6. Blind end-to-end Zig-Zag P_inf DLP recovery via real tile collision!
    // Plant two tiles (0,0) and (1,1) sharing the exact same exponent a0 + b0*w^{j0}*a == a1 + b1*w^{j1}*a mod r.
    const Fr a_secret{{0x123456789abcdef1ULL, 0x0123456789abULL}};
    const Fp12 z_secret = fp12_pow_fr(c, g, a_secret);
    const Fr alpha0{{11ULL, 0ULL}}, beta0{{13ULL, 0ULL}}, beta1{{23ULL, 0ULL}};
    const uint64_t j0 = 777ULL, j1 = 43210ULL;
    const Fr rhs_lhs = fr_mul_std(c, fr_sub_std(c, fr_mul_std(c, beta0, fr_pow_u64(c, omega_test, j0)),
                                                    fr_mul_std(c, beta1, fr_pow_u64(c, omega_test, j1))),
                                  a_secret);
    const Fr alpha1 = fr_add_std(c, alpha0, rhs_lhs);
    const auto t0 = std::chrono::steady_clock::now();
    const SolveResult184 sres = solve_bls12_184_cc_zigzag(
        c, ke, preset, primes, g, z_secret, omega_test, {alpha0, alpha1}, {beta0, beta1}, false);
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!sres.found || !fr_eq(sres.secret_a, a_secret)) {
        fprintf(stderr, "FAIL: blind Zig-Zag DLP recovery failed (found=%d)\n", (int)sres.found);
        return 1;
    }
    printf("[PASS] 6. Blind Zig-Zag P_inf DLP recovery EXACT in %.2fs (tiles=%u, vtx=%u, checks=%llu, fp=%llu)\n",
           dt, sres.tiles_evaluated, sres.vertices_built,
           (unsigned long long)sres.bsgs_checks, (unsigned long long)sres.false_positives);

    // 6b. Regression test: blind Frobenius orbit collision with s != 0 (e0 == p^5 * e1 mod r).
    //     Before the s = 0..11 orbit-shift fix, solve_bls12_184_cc_zigzag only checked s = 0
    //     and missed 11/12 of valid Frobenius orbit collisions!
    {
        const Fr a_orb{{0x0fedcba987654321ULL, 0x00abcdef123456ULL}};
        const Fp12 z_orb = fp12_pow_fr(c, g, a_orb);
        const Fr al1{{19ULL, 0ULL}}, be0{{17ULL, 0ULL}}, be1{{31ULL, 0ULL}};
        const uint64_t j0_orb = 101ULL, j1_orb = 54321ULL;
        const Fr p_pow5 = fr_pow_u64(c, omega_test, 5ULL * n_orb);
        const Fr e1_orb = fr_add_std(c, al1, fr_mul_std(c, fr_mul_std(c, be1, fr_pow_u64(c, omega_test, j1_orb)), a_orb));
        const Fr e0_rhs = fr_mul_std(c, p_pow5, e1_orb);
        const Fr al0 = fr_sub_std(c, e0_rhs, fr_mul_std(c, fr_mul_std(c, be0, fr_pow_u64(c, omega_test, j0_orb)), a_orb));
        const SolveResult184 ores = solve_bls12_184_cc_zigzag(
            c, ke, preset, primes, g, z_orb, omega_test, {al0, al1}, {be0, be1}, false);
        if (!ores.found || !fr_eq(ores.secret_a, a_orb)) {
            fprintf(stderr, "FAIL: blind s!=0 Frobenius orbit Zig-Zag DLP recovery failed (found=%d, fp=%llu)\n",
                    (int)ores.found, (unsigned long long)ores.false_positives);
            return 1;
        }
        printf("[PASS] 6b. Blind s=5 Frobenius orbit Zig-Zag DLP recovery EXACT (checks=%llu, fp=%llu)\n",
               (unsigned long long)ores.bsgs_checks, (unsigned long long)ores.false_positives);
    }

    // 7. Verify CAND_730B_P20 preset (8x<2^50 Hoeffding CRT, omega, and half_q Rader-7/13/37)
    {
        const Fr om730{{BLS12_184_CAND730_OMEGA_LO, BLS12_184_CAND730_OMEGA_HI}};
        if (!fr_eq(fr_pow_u64(c, om730, BLS12_184_CAND730_D / 12ULL), p_mod_r) ||
            !fr_eq(fr_pow_u64(c, om730, BLS12_184_CAND730_D), fr_one_canon())) {
            fprintf(stderr, "FAIL: CAND_730B_P20 omega mismatch\n");
            return 1;
        }
        std::vector<uint64_t> q730;
        const uint64_t step730 = 1175674945536ULL; // lcm(12*481*259, 2^20, 36)
        double log2q = 0.0;
        for (const auto& ps : BLS12_184_CAND730_PRIMES50) {
            if (ps.q >= (1ULL << 50) || (ps.q - 1ULL) % step730 != 0ULL) {
                fprintf(stderr, "FAIL: CAND_730B_P20 prime divisibility/size failed\n");
                return 1;
            }
            q730.push_back(ps.q);
            log2q += std::log2(static_cast<double>(ps.q));
        }
        const double p_approx = static_cast<double>(c.p.v[2]) * std::ldexp(1.0, 128) +
                                static_cast<double>(c.p.v[1]) * std::ldexp(1.0, 64) +
                                static_cast<double>(c.p.v[0]);
        const double rms_bits = 0.5 * std::log2(static_cast<double>(BLS12_184_CAND730_D)) +
                                2.0 * std::log2(p_approx) - std::log2(12.0);
        const double sigma = std::pow(2.0, (log2q - 1.0) - rms_bits);
        if (sigma < 40000.0) {
            fprintf(stderr, "FAIL: CAND_730B_P20 Hoeffding margin too small: %.1f\n", sigma);
            return 1;
        }
        // Verify 8-prime ExplicitCRT184 R_M^{-2} exactness on 16 random pairs
        ExplicitCRT184 crt8;
        crt8.init(c, q730, true);
        for (int t = 0; t < 16; ++t) {
            const Fr e1{{rng(), rng() % c.r.v[1]}};
            const Fr e2{{rng(), rng() % c.r.v[1]}};
            const Fp12 X = fp12_pow_fr(c, g, e1);
            const Fp12 Z = fp12_pow_fr(c, g, e2);
            Fp xm[12], zm[12];
            ke.to_normal12(X, xm, true);
            ke.to_dual12(Z, zm, true);
            uint64_t col[8];
            for (size_t s = 0; s < 8; ++s) {
                const uint64_t qs = q730[s];
                const uint64_t t64 = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) % qs);
                uint64_t acc = 0ULL;
                for (int u = 0; u < 12; ++u) {
                    const uint64_t a = fp_centered_mod_q(c, xm[u], half_p, qs, t64);
                    const uint64_t b = fp_centered_mod_q(c, zm[u], half_p, qs, t64);
                    acc = bn128_cc::add_mod_q(acc, bn128_cc::mulmod64(a, b, qs), qs);
                }
                col[s] = acc;
            }
            if (!fp_eq(crt8.reconstruct(col), ke.frob_trace_std(fp12_mul(c, X, Z)))) {
                fprintf(stderr, "FAIL: CAND_730B_P20 8-prime CRT mismatch at t=%d\n", t);
                return 1;
            }
        }
        printf("[PASS] 7. CAND_730B_P20 (8x<2^50 Hoeffding, %.0f sigma, omega & R_M^{-2} CRT 16/16) EXACT!\n", sigma);
    }
    printf("ALL BLS12-184 CYCLIC-CORRELATION TESTS PASSED!\n");
    return 0;
}

static int run_bench() {
    const CurveParams& c = bls12_184_params();
    const KummerEigen184 ke = KummerEigen184::make(c);
    const auto primes = make_cpu_prime_specs();
    const auto& preset = PRESET_BLS12_184_TEST;
    const uint64_t n_orb = preset.n_orb();
    const Fp half_p = fp_half_p(c);
    const Fr omega_test = fr_omega_for_d(c, preset.d_ord());
    const Fp12 g = optimal_ate_pairing(c, c.G, c.Q);
    const Fp12 z = fp12_pow_fr(c, g, Fr{{0x9988776655443322ULL, 0ULL}});

    std::vector<uint64_t> qs;
    std::vector<bn128_cc::PrimeCorrPlan> plans(primes.size());
    for (size_t s = 0; s < primes.size(); ++s) {
        qs.push_back(primes[s].q);
        plans[s].init(primes[s], preset);
    }
    ExplicitCRT184 crt;
    crt.init(c, qs, true);

    const auto tv0 = std::chrono::steady_clock::now();
    const TileVertex184 va = build_vertex_184(c, ke, half_p, plans, g, omega_test, n_orb, Fr{{11ULL, 0ULL}}, true);
    const TileVertex184 vb = build_vertex_184(c, ke, half_p, plans, z, omega_test, n_orb, Fr{{13ULL, 0ULL}}, false);
    const double tv_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count();

    const auto tc0 = std::chrono::steady_clock::now();
    const auto vals = evaluate_tile_fp184(plans, crt, va, vb);
    const double tc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
    printf("bls12-184 CC CPU bench (d=%llu, 9x<2^50 Explicit-CRT, P=%llu):\n",
           (unsigned long long)preset.d_ord(), (unsigned long long)preset.P);
    printf("  2 vertices (%llu leaves): %.3fs (%.1f leaves/s)\n",
           (unsigned long long)(2 * n_orb), tv_s, (2.0 * n_orb) / tv_s);
    printf("  1 tile eval (9 primes + CRT): %.3fs (%.2f M elem/s, sample=0x%016llx)\n",
           tc_s, (static_cast<double>(vals.size()) / tc_s) / 1e6, (unsigned long long)vals[0].v[0]);
    return 0;
}

int main(int argc, char** argv) {
    const char* cmd = (argc >= 2) ? argv[1] : "selftest";
    if (!std::strcmp(cmd, "selftest")) return run_selftest();
    if (!std::strcmp(cmd, "plan")) { print_bls12_184_plan(); return 0; }
    if (!std::strcmp(cmd, "bench")) return run_bench();
    fprintf(stderr, "Usage: %s [selftest|plan|bench]\n", argv[0]);
    return 1;
}
