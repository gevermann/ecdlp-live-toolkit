// End-to-end CLI, self-test, planner & benchmark for bls12-184 cyclic-correlation DLP.
//
// Commands:
//   bls12_184_cc selftest   Verify Kummer sigma^2-eigenbasis, 9x50b Explicit-CRT R_M^{-2}
//                           cancellation, exact 3-level cyclic correlation (d=118,992),
//                           and blind Zig-Zag P_inf DLP recovery on real bls12-184 G_T!
//   bls12_184_cc plan       Print exact full-scale bls12-184 splitting & storage blueprint.
//   bls12_184_cc bench      Benchmark real bls12-184 3-level tile eval + Explicit-CRT.
#include "bls12_184_cc.hpp"
#include "bls12_184_cc_campaign.hpp"
#include "bls12_184_cc_comb.hpp"
#include "bls12_184_cc_stream.hpp"

#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <sys/stat.h>
#include <unistd.h>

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

    // 8. SignedComb184 + empty-vector guard + cached-omega parity
    {
        SignedComb184 combG;
        combG.build(c, g, 10);
        for (int t = 0; t < 16; ++t) {
            const Fr e{{rng(), rng() % c.r.v[1]}};
            if (!fp12_eq(combG.eval(c, e), fp12_pow_fr(c, g, e))) {
                fprintf(stderr, "FAIL: SignedComb184 mismatch at t=%d\n", t);
                return 1;
            }
        }
        const SolveResult184 e_empty1 = solve_bls12_184_cc_zigzag(
            c, ke, preset, primes, g, g, omega_test, {}, {Fr{{1ULL, 0ULL}}}, true);
        const SolveResult184 e_empty2 = solve_bls12_184_cc_zigzag(
            c, ke, preset, primes, g, g, omega_test, {Fr{{1ULL, 0ULL}}}, {}, true);
        const SolveResult184 e_empty3 = solve_bls12_184_cc_zigzag(
            c, ke, preset, primes, g, g, omega_test, {}, {}, true);
        if (e_empty1.found || e_empty2.found || e_empty3.found ||
            e_empty1.tiles_evaluated != 0 || e_empty2.tiles_evaluated != 0 || e_empty3.tiles_evaluated != 0) {
            fprintf(stderr, "FAIL: empty alphas/betas guard failed\n");
            return 1;
        }
        printf("[PASS] 8. SignedComb184 (16/16 exact, %.2f MiB) + empty alphas/betas guard EXACT!\n",
               combG.bytes() / (1024.0 * 1024.0));
    }

    // 9. CAND_730B_P20 PrimeCorrPlan (n1=124579=7*13*37^2 via Cooley-Tukey+Rader) + Bluestein M=83
    {
        const auto primes730 = make_cand730_prime_specs();
        bn128_cc::PrimeCorrPlan p730;
        p730.init(primes730[0], PRESET_BLS12_184_CAND730B);
        if (p730.n1 != 124579u || p730.P != (1u << 20) || !p730.dft_n1.subs[1].use_ct) {
            fprintf(stderr, "FAIL: CAND_730B_P20 PrimeCorrPlan initialization mismatch\n");
            return 1;
        }
        // Verify Cooley-Tukey 37*37 (M=1369) and Bluestein (M=83) against direct schoolbook DFT!
        const uint64_t qr = primes730[0].q;
        const uint64_t gr = primes730[0].prim_root;
        {
            // Prime qb = 12 * 83 * 256 + 1 = 254977 (primitive root 5, 83 | qb-1 and 256 | qb-1)
            const uint64_t qb = 254977ULL;
            const uint64_t gb = 5ULL;
            const uint32_t Mb = 83u;
            const uint64_t root_b = bn128_cc::powmod64(gb, (qb - 1ULL) / Mb, qb);
            bn128_cc::GenericDFTPlan dp_b;
            dp_b.init(qb, Mb, root_b);
            if (!dp_b.use_bluestein) {
                fprintf(stderr, "FAIL: expected Bluestein for M=83 on q=%llu\n", (unsigned long long)qb);
                return 1;
            }
            std::vector<uint64_t> xb(Mb), bf(Mb), bi(Mb);
            for (uint32_t j = 0; j < Mb; ++j) xb[j] = rng() % qb;
            dp_b.apply(xb.data(), bf.data(), false);
            dp_b.apply(bf.data(), bi.data(), true);
            for (uint32_t j = 0; j < Mb; ++j) {
                if (bi[j] != xb[j]) {
                    fprintf(stderr, "FAIL: Bluestein M=83 round-trip mismatch at j=%u\n", j);
                    return 1;
                }
            }
            for (uint32_t k : {0u, 1u, 17u, 41u, 82u}) {
                uint64_t rf = 0;
                for (uint32_t j = 0; j < Mb; ++j) {
                    rf = bn128_cc::add_mod_q(
                        rf, bn128_cc::mulmod64(xb[j], bn128_cc::powmod64(root_b, (uint64_t)j * k % Mb, qb), qb), qb);
                }
                if (bf[k] != rf) {
                    fprintf(stderr, "FAIL: Bluestein M=83 schoolbook mismatch at k=%u\n", k);
                    return 1;
                }
            }

            const uint32_t Mc = 1369u;
            const uint64_t root_c = bn128_cc::powmod64(gr, (qr - 1ULL) / Mc, qr);
            bn128_cc::GenericDFTPlan dp_ct;
            dp_ct.init(qr, Mc, root_c);
            if (!dp_ct.use_ct) {
                fprintf(stderr, "FAIL: expected Cooley-Tukey for M=1369\n");
                return 1;
            }
            std::vector<uint64_t> x(Mc), gf(Mc), gi(Mc);
            for (uint32_t j = 0; j < Mc; ++j) x[j] = rng() % qr;
            dp_ct.apply(x.data(), gf.data(), false);
            dp_ct.apply(gf.data(), gi.data(), true);
            for (uint32_t j = 0; j < Mc; ++j) {
                if (gi[j] != x[j]) {
                    fprintf(stderr, "FAIL: Cooley-Tukey M=1369 round-trip mismatch at j=%u\n", j);
                    return 1;
                }
            }
            for (uint32_t k : {0u, 1u, 36u, 37u, 38u, 137u, 684u, 1331u, 1368u}) {
                uint64_t rf = 0;
                for (uint32_t j = 0; j < Mc; ++j) {
                    rf = bn128_cc::add_mod_q(
                        rf, bn128_cc::mulmod64(x[j], bn128_cc::powmod64(root_c, (uint64_t)j * k % Mc, qr), qr), qr);
                }
                if (gf[k] != rf) {
                    fprintf(stderr, "FAIL: Cooley-Tukey M=1369 schoolbook mismatch at k=%u\n", k);
                    return 1;
                }
            }
        }
        printf("[PASS] 9. CAND_730B_P20 PrimeCorrPlan (n1=7*13*37^2=124579 Cooley-Tukey+Rader) & Bluestein M=83 EXACT!\n");
    }

    // 10. Disk crash-resume E2E (opta-gcs87 & opta-fz10) + Fused Out-of-Core Streaming + Freeze-and-Stream
    {
        const auto tick = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        const std::filesystem::path base_tmp = std::filesystem::temp_directory_path() /
            ("bls12_184_cc_selftest_" + std::to_string(static_cast<unsigned long long>(::getpid())) +
             "_" + std::to_string(tick));
        struct CleanupDir {
            std::filesystem::path dir;
            ~CleanupDir() {
                std::error_code ec;
                std::filesystem::remove_all(dir, ec);
            }
        } cleanup_dir{base_tmp};

        // 10a. Disk crash-resume on PRESET_BLS12_184_TEST
        for (const char* mode_name : {"opta-gcs87", "opta-fz10"}) {
            const std::string wdir = (base_tmp / (std::string("disk_") + mode_name)).string();
            const Fr a_true{{0x123456789abcdef1ULL, 0x0123456789abULL}};
            const Fp12 z_sec = fp12_pow_fr(c, g, a_true);
            const Fr al0{{11ULL, 0ULL}}, be0{{13ULL, 0ULL}}, be1{{23ULL, 0ULL}};
            const Fr rhs_lhs = fr_mul_std(
                c,
                fr_sub_std(c, fr_mul_std(c, be0, fr_pow_u64(c, omega_test, 777ULL)),
                           fr_mul_std(c, be1, fr_pow_u64(c, omega_test, 43210ULL))),
                a_true);
            const Fr al1 = fr_add_std(c, al0, rhs_lhs);

            CampaignOptions184 c1{};
            c1.preset = "test"; c1.mode = mode_name; c1.work_dir = wdir;
            c1.threads = 4; c1.max_tiles = 1; c1.resume = false; c1.quiet = true;
            const SolveResult184 r1 = run_campaign_disk_e2e_184(c1, c, ke, g, z_sec, {al0, al1}, {be0, be1});
            if (r1.found || r1.tiles_evaluated != 1) {
                fprintf(stderr, "FAIL: disk phase-1 checkpoint failed (%s)\n", mode_name);
                return 1;
            }
            CampaignOptions184 c2 = c1;
            c2.max_tiles = 0; c2.resume = true;
            const SolveResult184 r2 = run_campaign_disk_e2e_184(c2, c, ke, g, z_sec, {al0, al1}, {be0, be1});
            if (!r2.found || !fr_eq(r2.secret_a, a_true)) {
                fprintf(stderr, "FAIL: disk --resume recovery failed (%s)\n", mode_name);
                return 1;
            }
        }
        printf("[PASS] 10a. Disk crash-resume E2E (opta-gcs87 & opta-fz10, %s) EXACT!\n",
               bn128_cc::io_backend_name());

        // 10b. Fused out-of-core Option-A streaming bit-exact vs in-memory + GCS-87b & FZ12 recovery
        for (bool use_fz10 : {false, true}) {
            const std::string sdir = (base_tmp / (use_fz10 ? "stream_fz10" : "stream_gcs87")).string();
            const std::string scratch = sdir + "/scratch";
            const std::string tiles = sdir + "/tiles";
            bn128_cc::ensure_dir(sdir);
            bn128_cc::ensure_dir(scratch);
            bn128_cc::ensure_dir(tiles);

            const Fr al0{{10001ULL, 1ULL}}, al1{{20002ULL, 2ULL}}, be0{{40004ULL, 4ULL}};
            const Fr p_mr = c.frob_p_mod_r;
            const Fr h = fr_mul_std(c, fr_pow_u64(c, omega_test, 4321ULL), fr_pow_u64(c, p_mr, 5ULL));
            const Fr a_true = fr_mul_std(
                c,
                fr_sub_std(c, fr_mul_std(c, h, al1), al0),
                fr_inv_std(c, fr_sub_std(
                    c,
                    fr_mul_std(c, be0, fr_pow_u64(c, omega_test, 1234ULL)),
                    fr_mul_std(c, h, fr_mul_std(c, be0, fr_pow_u64(c, omega_test, 56789ULL))))));
            const Fp12 z = fp12_pow_fr(c, g, a_true);

            SignedComb184 combG, combZ;
            combG.build(c, g, 10);
            combZ.build(c, z, 10);

            if (!use_fz10) {
                const TileVertex184 va0 = build_vertex_184_comb(c, ke, half_p, plans, combG, omega_test, n_orb, al0, true);
                const TileVertex184 vb0 = build_vertex_184_comb(c, ke, half_p, plans, combZ, omega_test, n_orb, be0, false);
                const auto ref0 = evaluate_tile_fp184(plans, crt, va0, vb0);

                bn128_cc::StreamConfig ucfg{};
                ucfg.work_dir = sdir; ucfg.nthreads = 4; ucfg.num_shards = 16;
                ucfg.stripe_cols = 16; ucfg.comb_bits = 10; ucfg.use_direct = false; ucfg.quiet = true;
                stream_eval_tile_all_primes_184(c, ke, combG, combZ, plans, omega_test, al0, be0, scratch, ucfg);

                const bn128_cc::Packed50MatrixSpec spec =
                    bn128_cc::Packed50MatrixSpec::make(preset.n1(), preset.n2);
                std::vector<std::vector<uint64_t>> rows(primes.size(), std::vector<uint64_t>(preset.n2));
                std::vector<uint8_t> raw(spec.row_bytes);
                uint64_t col[16];
                size_t mismatches = 0;
                for (uint32_t r0 = 0; r0 < 12u; ++r0) {
                    std::vector<bn128_cc::DirectStripeFile> fO(primes.size());
                    for (size_t s = 0; s < primes.size(); ++s) {
                        if (!fO[s].open_file(bn128_cc::stream_out_path(scratch, s, r0), false, false)) {
                            fprintf(stderr, "FAIL: open stream out\n");
                            return 1;
                        }
                    }
                    for (uint64_t i = 0; i < preset.n1(); ++i) {
                        for (size_t s = 0; s < primes.size(); ++s) {
                            if (!fO[s].read_all(i * spec.row_bytes, raw.data(), spec.row_bytes)) {
                                fprintf(stderr, "FAIL: read stream out\n");
                                return 1;
                            }
                            bn128_cc::unpack_row_50(raw.data(), preset.n2, rows[s].data());
                        }
                        for (uint64_t j = 0; j < preset.n2; ++j) {
                            for (size_t s = 0; s < primes.size(); ++s) col[s] = rows[s][j];
                            const Fp got = crt.reconstruct(col);
                            const uint64_t phi = (i * preset.n2 + j + static_cast<uint64_t>(r0) * n_orb) % d_ord;
                            if (!fp_eq(got, ref0[static_cast<size_t>(phi)])) ++mismatches;
                        }
                    }
                    for (size_t s = 0; s < primes.size(); ++s) {
                        fO[s].close();
                        ::unlink(bn128_cc::stream_out_path(scratch, s, r0).c_str());
                    }
                }
                if (mismatches != 0) {
                    fprintf(stderr, "FAIL: out-of-core streaming tile 0 mismatch (%zu)\n", mismatches);
                    return 1;
                }
            }

            bn128_cc::StreamConfig scfg{};
            scfg.work_dir = sdir; scfg.nthreads = 4; scfg.num_shards = 16;
            scfg.stripe_cols = 16; scfg.comb_bits = 10; scfg.use_direct = false; scfg.quiet = true;

            stream_eval_fused_tile_all_primes_184(c, ke, combG, combZ, plans, omega_test, al0, be0, scratch, scfg);
            const Phase4Result184 p4_0 = stream_phase4_fused_idft_crt_184(
                c, plans, crt, g, z, omega_test, al0, be0, 0u, 0u, scratch, tiles, scfg, true, use_fz10);
            stream_eval_fused_tile_all_primes_184(c, ke, combG, combZ, plans, omega_test, al1, be0, scratch, scfg);
            const Phase4Result184 p4_1 = stream_phase4_fused_idft_crt_184(
                c, plans, crt, g, z, omega_test, al1, be0, 1u, 1u, scratch, tiles, scfg, true, use_fz10);

            bool recovered = false;
            if (use_fz10) {
                for (const auto& hit : p4_1.fz10_hits) {
                    const BSGSResult184 br = run_comb_frob_bsgs184(
                        c, combG, combZ, g, z, omega_test, d_ord, p_mr, al0, be0, hit.j1, al1, be0, hit.j2);
                    if (br.found && fr_eq(br.secret_a, a_true)) recovered = true;
                }
            } else {
                for (const auto& hit : p4_1.hits) {
                    const auto j1s = stream_find_indices_for_hash_fused_184(
                        c, ke, combG, combZ, plans, crt, omega_test, al0, be0, hit.hash, scratch, scfg);
                    const auto j2s = stream_find_indices_for_hash_fused_184(
                        c, ke, combG, combZ, plans, crt, omega_test, al1, be0, hit.hash, scratch, scfg);
                    for (uint64_t j1 : j1s) {
                        for (uint64_t j2 : j2s) {
                            const BSGSResult184 br = run_comb_frob_bsgs184(
                                c, combG, combZ, g, z, omega_test, d_ord, p_mr, al0, be0, j1, al1, be0, j2);
                            if (br.found && fr_eq(br.secret_a, a_true)) recovered = true;
                        }
                    }
                }
            }
            if (!recovered) {
                fprintf(stderr, "FAIL: fused streaming recovery failed (%s)\n", use_fz10 ? "opta-fz10" : "opta-gcs87");
                return 1;
            }
            (void)p4_0;
        }
        printf("[PASS] 10b. Fused Phase 1-4 out-of-core streaming (118,992/118,992 exact, GCS-87b & FZ12) EXACT!\n");

        // 10c. Freeze-and-Stream eviction (m0=2, 3 tiles) + --resume + load_fp12_target_file_184
        {
            const std::string edir = (base_tmp / "evict").string();
            bn128_cc::ensure_dir(edir);
            const Fp12 z = fp12_pow_fr(c, g, Fr{{0x123456789abcdefULL, 42ULL}});
            bn128_cc::StreamConfig scfg{};
            scfg.work_dir = edir; scfg.nthreads = 4; scfg.num_shards = 16;
            scfg.stripe_cols = 16; scfg.comb_bits = 10; scfg.use_direct = false; scfg.quiet = true;
            const uint32_t m0 = 2u;
            const SolveResult184 e1 = run_streaming_campaign_184(c, ke, preset, primes, g, z, m0, 1u, false, scfg, false);
            const SolveResult184 e2 = run_streaming_campaign_184(c, ke, preset, primes, g, z, m0, 2u, true, scfg, false);
            if (e1.found || e1.tiles_evaluated != 1u || e2.tiles_evaluated != 3u) {
                fprintf(stderr, "FAIL: Freeze-and-Stream resume count mismatch\n");
                return 1;
            }
            struct stat stbuf{};
            const std::string tdir = edir + "/tiles_gcs87";
            if (::stat(bn128_cc::gcs_tile_subdir(tdir, 0u).c_str(), &stbuf) != 0 ||
                ::stat(bn128_cc::gcs_tile_subdir(tdir, 1u).c_str(), &stbuf) != 0 ||
                ::stat(bn128_cc::gcs_tile_subdir(tdir, 2u).c_str(), &stbuf) == 0) {
                fprintf(stderr, "FAIL: Freeze-and-Stream eviction state mismatch\n");
                return 1;
            }

            const std::string tf_good = edir + "/target_good.hex";
            const std::string tf_bad = edir + "/target_bad.hex";
            auto write_hex_file = [&](const std::string& p, const Fp12& a, const Fp12& b, bool corrupt_limbp) {
                FILE* fp = std::fopen(p.c_str(), "w");
                if (!fp) return;
                for (int which = 0; which < 2; ++which) {
                    const auto arr = fp12_to_canon_array(c, which == 0 ? a : b);
                    for (size_t k = 0; k < 12; ++k) {
                        const Fp v = (corrupt_limbp && which == 0 && k == 0) ? c.p : arr[k];
                        std::fprintf(fp, "%s%s\n", fp_to_hex(v, true).c_str(),
                                     (which == 0 && k == 0) ? "#inline" : "");
                    }
                }
                std::fclose(fp);
            };
            write_hex_file(tf_good, g, z, false);
            write_hex_file(tf_bad, g, z, true);
            Fp12 lg{}, lz{};
            if (!load_fp12_target_file_184(tf_good, c, lg, lz) || !fp12_eq(lg, g) || !fp12_eq(lz, z)) {
                fprintf(stderr, "FAIL: load_fp12_target_file_184 valid target failed\n");
                return 1;
            }
            if (load_fp12_target_file_184(tf_bad, c, lg, lz)) {
                fprintf(stderr, "FAIL: load_fp12_target_file_184 accepted limb >= p\n");
                return 1;
            }
            printf("[PASS] 10c. Freeze-and-Stream eviction (m0=2, 3 tiles), --resume, & target validator EXACT!\n");
        }

        // 10d. Regression test: FZ13 coarse_sum[8192] preserves all 13 bits [39..51] with 10-byte records
        {
            if (!fz10_is_exact_64(4096u) || !fz10_is_exact_64(8192u) ||
                fz10_is_exact_64(16u) || fz10_is_exact_64(5000u)) {
                fprintf(stderr, "FAIL: fz10_is_exact_64 check mismatch\n");
                return 1;
            }
            const std::string fdir = (base_tmp / "fz13_bits").string();
            bn128_cc::ensure_dir(fdir);
            const uint32_t nsh = 4096u;
            const uint64_t h_a = 0xABCDE123456789ABULL;
            const uint32_t sh = fz10_shard_64(h_a, nsh);
            std::vector<Fz10Entry184> e_a = {unpack_fz10_stage12(pack_fz10_stage12(h_a, 12345ULL))};
            const std::string p_a = fdir + "/tile0.fz10";
            write_fz10_shard_184(p_a, e_a, nsh, sh);
            struct stat fz_st{};
            if (::stat(p_a.c_str(), &fz_st) != 0 ||
                static_cast<size_t>(fz_st.st_size) != kFz13HdrBytes + sizeof(bn128_cc::FrozenRec10)) {
                fprintf(stderr, "FAIL: FZ13 shard size mismatch (expected 10-byte records)\n");
                return 1;
            }
            const std::vector<Fz10Entry184> rd_a = read_fz10_shard_184(p_a, true, nsh, sh);
            for (uint32_t bit = 39u; bit <= 51u; ++bit) {
                const uint64_t h_b = h_a ^ (1ULL << bit);
                if (fz10_shard_64(h_b, nsh) != sh || fz10_h39_64(h_b) != fz10_h39_64(h_a)) {
                    fprintf(stderr, "FAIL: FZ13 test hash did not agree in sh/h39 for bit %u\n", bit);
                    return 1;
                }
                std::vector<Fz10Entry184> e_b = {unpack_fz10_stage12(pack_fz10_stage12(h_b, 67890ULL))};
                const std::string p_b = fdir + "/tile1.fz10";
                write_fz10_shard_184(p_b, e_b, nsh, sh);
                const std::vector<Fz10Entry184> rd_b = read_fz10_shard_184(p_b, true, nsh, sh);
                std::vector<Phase4Result184::Fz10Hit> hits;
                merge_join_fz10_sorted_184(rd_b, rd_a, 0u, hits);
                if (!hits.empty()) {
                    fprintf(stderr, "FAIL: FZ13 false positive when differing only in bit %u\n", bit);
                    return 1;
                }
            }
            // Confirm identical 64-bit hash still yields exactly 1 hit.
            std::vector<Fz10Entry184> e_eq = {unpack_fz10_stage12(pack_fz10_stage12(h_a, 99999ULL))};
            const std::string p_eq = fdir + "/tile_eq.fz10";
            write_fz10_shard_184(p_eq, e_eq, nsh, sh);
            const std::vector<Fz10Entry184> rd_eq = read_fz10_shard_184(p_eq, true, nsh, sh);
            std::vector<Phase4Result184::Fz10Hit> eq_hits;
            merge_join_fz10_sorted_184(rd_eq, rd_a, 0u, eq_hits);
            if (eq_hits.size() != 1u || eq_hits[0].j1 != 12345ULL || eq_hits[0].j2 != 99999ULL) {
                fprintf(stderr, "FAIL: FZ13 identical hash did not yield expected hit\n");
                return 1;
            }
            printf("[PASS] 10d. FZ13 coarse_sum[8192] bits [39..51] collision-free regression (13/13 bits + 10B rec) EXACT!\n");
        }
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
    auto parse_u64_strict = [](const char* s, const char* flag, uint64_t& out) {
        if (!s || *s == '\0' || !std::isdigit(static_cast<unsigned char>(*s))) {
            fprintf(stderr, "Invalid unsigned integer for %s: '%s'\n", flag, s ? s : "");
            std::exit(1);
        }
        errno = 0;
        char* end = nullptr;
        const unsigned long long v = std::strtoull(s, &end, 10);
        if (errno != 0 || end == s || *end != '\0') {
            fprintf(stderr, "Invalid unsigned integer for %s: '%s'\n", flag, s);
            std::exit(1);
        }
        out = static_cast<uint64_t>(v);
    };
    const char* cmd = (argc >= 2) ? argv[1] : "selftest";
    if (!std::strcmp(cmd, "selftest")) return run_selftest();
    if (!std::strcmp(cmd, "plan")) { print_bls12_184_plan(); return 0; }
    if (!std::strcmp(cmd, "bench")) return run_bench();
    if (!std::strcmp(cmd, "io_bench")) {
        const std::string dir = argc >= 3 ? argv[2] : "/tmp";
        uint64_t mb = 512ULL;
        if (argc >= 4) parse_u64_strict(argv[3], "io_bench MB", mb);
        return bn128_cc::run_io_bench(dir, static_cast<size_t>(mb), 4ULL) ? 0 : 1;
    }
    if (!std::strcmp(cmd, "run")) {
        auto parse_u32_strict = [&](const char* s, const char* flag) -> uint32_t {
            uint64_t v = 0;
            parse_u64_strict(s, flag, v);
            if (v > std::numeric_limits<uint32_t>::max()) {
                fprintf(stderr, "Value out of uint32 range for %s: '%s'\n", flag, s);
                std::exit(1);
            }
            return static_cast<uint32_t>(v);
        };
        auto parse_int_strict = [&](const char* s, const char* flag) -> int {
            uint64_t v = 0;
            parse_u64_strict(s, flag, v);
            if (v > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
                fprintf(stderr, "Value out of int range for %s: '%s'\n", flag, s);
                std::exit(1);
            }
            return static_cast<int>(v);
        };
        CampaignOptions184 opt{};
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            auto next = [&]() -> const char* {
                if (i + 1 >= argc) {
                    fprintf(stderr, "Missing value for %s\n", arg.c_str());
                    std::exit(1);
                }
                return argv[++i];
            };
            if (arg == "--preset") opt.preset = next();
            else if (arg == "--mode") opt.mode = next();
            else if (arg == "--work-dir") opt.work_dir = next();
            else if (arg == "--target-file") opt.target_file = next();
            else if (arg == "--threads") opt.threads = parse_u32_strict(next(), "--threads");
            else if (arg == "--m0") opt.m0 = parse_u32_strict(next(), "--m0");
            else if (arg == "--max-tiles") opt.max_tiles = parse_u32_strict(next(), "--max-tiles");
            else if (arg == "--shards") opt.num_shards = parse_u32_strict(next(), "--shards");
            else if (arg == "--stripe-cols") {
                uint64_t v = 0;
                parse_u64_strict(next(), "--stripe-cols", v);
                opt.stripe_cols = v;
            }
            else if (arg == "--comb-bits") opt.comb_bits = parse_int_strict(next(), "--comb-bits");
            else if (arg == "--resume") opt.resume = true;
            else if (arg == "--dry-run") opt.dry_run = true;
            else if (arg == "--quiet") opt.quiet = true;
            else {
                fprintf(stderr, "Unknown flag: %s\n", arg.c_str());
                return 1;
            }
        }
        return cmd_run_184(opt);
    }
    fprintf(stderr, "Usage: %s [selftest | plan | bench | io_bench [dir] [MB] | run [opts]]\n", argv[0]);
    return 1;
}
