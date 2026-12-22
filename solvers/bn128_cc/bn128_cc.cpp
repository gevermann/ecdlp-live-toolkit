// CLI entrypoint for the clean-room MIT bn-128 cyclic-correlation solver.
//
// Modes:
//   ./bn128_cc selftest   - Verifies field, Kummer eigenbasis, signed comb, 6x50b Explicit-CRT,
//                           50-bit packer, 3-level cyclic correlation vs schoolbook F_p,
//                           and blind planted-x Zig-Zag P_inf E2E recovery on real bn-128!
//   ./bn128_cc bench      - Measures live CPU throughput of every hot kernel.
//   ./bn128_cc plan       - Prints optimal bn-128 CPU/NVMe blueprints (FrozenShard10 vs GCS-DupSet).
//
// Credits:
//   - Cyclic-correlation framework, <=14-mul Kummer conversion, 50-bit Harvey-lazy NTT,
//     signed-digit comb, and Zig-Zag P_inf credited to Juho Hanhimaki (MIT License):
//       https://github.com/juho-hanhimaki/cyclic-correlation-gaussian-period-dlp
//       https://github.com/juho-hanhimaki/bls12-184-campaign
//   - Companion reference: Gautam Botrel (orbit-batch).
#include "bn128_cc_comb.hpp"
#include "bn128_cc_config.hpp"
#include "bn128_cc_engine.hpp"
#include "bn128_cc_field.hpp"
#include "bn128_cc_ntt.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace bn128_cc;

static int g_fails = 0;
#define CHECK(cond, msg) do {                                                                 \
    if (!(cond)) { fprintf(stderr, "FAIL [%d]: %s\n", __LINE__, msg); ++g_fails; }            \
} while (0)

static int cmd_selftest() {
    printf("bn-128 cyclic-correlation solver selftest:\n");
    const Fp12Ctx ctx = Fp12Ctx::make(BN128_P, BN128_XI0);
    const Mod128 modr = Mod128::make(BN128_R);

    // 1. Field & Montgomery & Frobenius & G_T generator
    const Fp12 g = bn128_gt_generator(ctx, modr, 1ULL);
    CHECK(g != ctx.one12(), "g != 1");
    CHECK(ctx.pow12(g, modr.m) == ctx.one12(), "g^r == 1");
    CHECK(ctx.mul12(g, ctx.inv_cyc12(g)) == ctx.one12(), "g * inv_cyc12(g) == 1");
    CHECK(ctx.frob12(g) == ctx.pow12(g, ctx.fp.m), "frob12(g) == g^p");
    printf("  [ok] Mod128 (p, r), F_{p^12}, Frobenius, inv_cyc12, G_T order-r verified\n");

    // 2. Kummer <=14-mul primal/dual trace identity: <toNormal(X), toDual(Z)> == Tr(X * Z) mod p
    std::mt19937_64 rng(0xB128CC57ULL);
    for (int t = 0; t < 16; ++t) {
        const U128 e1{rng(), rng() & 0x7fffffffffffffffULL};
        const U128 e2{rng(), rng() & 0x7fffffffffffffffULL};
        const Fp12 X = ctx.pow12(g, modr.reduce(e1));
        const Fp12 Z = ctx.pow12(g, modr.reduce(e2));
        U128 norm[12], dual[12];
        ctx.to_normal12(X, norm, false);
        ctx.to_dual12(Z, dual, false);
        U128 dot{0, 0};
        for (int u = 0; u < 12; ++u) dot = ctx.fp.add(dot, ctx.fp.mul_std(norm[u], dual[u]));
        const U128 tr = ctx.frob_trace_std(ctx.mul12(X, Z));
        CHECK(dot == tr, "Kummer <toNormal(X), toDual(Z)> == Tr(X*Z)");
    }
    printf("  [ok] Kummer <=14-mul primal/dual trace identity (16/16 exact)\n");

    // 3. 50-bit fused packer round-trip
    {
        uint64_t a[8], b[8];
        uint8_t packed[50];
        for (int i = 0; i < 8; ++i) a[i] = rng() & ((1ULL << 50) - 1ULL);
        pack8_50bit(a, packed);
        unpack8_50bit(packed, b);
        for (int i = 0; i < 8; ++i) CHECK(a[i] == b[i], "50-bit pack/unpack exact");
    }
    printf("  [ok] 50-bit fused packer/unpacker (6.25 B/elem) exact\n");

    // 4. Signed-digit free-inversion comb vs direct pow12
    SignedComb128 combG;
    combG.build(ctx, modr, g, 10);
    for (int t = 0; t < 16; ++t) {
        const U128 e = modr.reduce(U128{rng(), rng()});
        CHECK(combG.eval(ctx, modr, e) == ctx.pow12(g, e), "SignedComb128 exact");
    }
    printf("  [ok] SignedComb128 free-inversion comb (16/16 exact, %.2f MiB)\n",
           combG.bytes() / (1024.0 * 1024.0));

    // 5. Verify BOTH 6x50-bit AND 5x62-bit Explicit-CRT with zero-cost R_M^{-2} cancellation!
    {
        const Fp12 X = ctx.pow12(g, U128{123456789ULL, 42ULL});
        const Fp12 Z = ctx.pow12(g, U128{987654321ULL, 99ULL});
        U128 nm[12], dm[12];
        ctx.to_normal12(X, nm, /*keep_mont=*/true);
        ctx.to_dual12(Z, dm, /*keep_mont=*/true);
        const U128 ref = ctx.frob_trace_std(ctx.mul12(X, Z));

        std::vector<uint64_t> q50, q62;
        for (const auto& ps : BN128_PRIMES50) q50.push_back(ps.q);
        for (const auto& ps : BN128_PRIMES62) q62.push_back(ps.q);
        ExplicitCRT128 crt50, crt62;
        crt50.init(ctx.fp, q50, true);
        crt62.init(ctx.fp, q62, true);

        uint64_t r50[6], r62[5];
        for (size_t s = 0; s < 6; ++s) {
            uint64_t acc = 0;
            for (int u = 0; u < 12; ++u) {
                const uint64_t a = ctx.fp.centered_mod_q(nm[u], q50[s], crt50.two64_mod_q[s]);
                const uint64_t b = ctx.fp.centered_mod_q(dm[u], q50[s], crt50.two64_mod_q[s]);
                acc = add_mod_q(acc, mulmod64(a, b, q50[s]), q50[s]);
            }
            r50[s] = acc;
        }
        for (size_t s = 0; s < 5; ++s) {
            uint64_t acc = 0;
            for (int u = 0; u < 12; ++u) {
                const uint64_t a = ctx.fp.centered_mod_q(nm[u], q62[s], crt62.two64_mod_q[s]);
                const uint64_t b = ctx.fp.centered_mod_q(dm[u], q62[s], crt62.two64_mod_q[s]);
                acc = add_mod_q(acc, mulmod64(a, b, q62[s]), q62[s]);
            }
            r62[s] = acc;
        }
        CHECK(crt50.reconstruct(r50) == ref, "6x50b Explicit-CRT R_M^{-2} exact");
        CHECK(crt62.reconstruct(r62) == ref, "5x62b Explicit-CRT R_M^{-2} exact");
    }
    printf("  [ok] 6x50b & 5x62b Explicit-CRT R_M^{-2} cancellation exact\n");

    // 6. Verify 3-level cyclic cross-correlation (PRESET_BN128_TEST: d=102120, n1=10*23, n2=37, P=128)
    //    directly against exact schoolbook Frobenius trace Tr(g^{alpha + beta*a*omega^j})!
    {
        const SplitPreset& pr = PRESET_BN128_TEST;
        const uint64_t d_ord = pr.d_ord();
        const uint64_t n_orb = pr.n_orb();
        const U128 omega = find_bn128_omega(modr, d_ord);
        const U128 a_true{314159265ULL, 1337ULL};
        const Fp12 z = ctx.pow12(g, a_true);
        SignedComb128 combZ;
        combZ.build(ctx, modr, z, 10);

        std::vector<PrimeSpec> p50(BN128_PRIMES50.begin(), BN128_PRIMES50.end());
        std::vector<PrimeCorrPlan> plans(p50.size());
        std::vector<uint64_t> qv;
        for (size_t s = 0; s < p50.size(); ++s) { plans[s].init(p50[s], pr); qv.push_back(p50[s].q); }
        ExplicitCRT128 crt;
        crt.init(ctx.fp, qv, true);

        const U128 alpha{11111ULL, 1ULL};
        const U128 beta{22222ULL, 3ULL};
        const TileVertex va = build_vertex(ctx, modr, combG, plans, omega, n_orb, alpha, true);
        const TileVertex vb = build_vertex(ctx, modr, combZ, plans, omega, n_orb, beta, false);
        const std::vector<U128> got = evaluate_tile_fp(plans, crt, va, vb);

        // Spot-check 16 random shifts j in [0, d_ord) against direct sum_{m=0}^{d-1} Tr(g^... * z^...)!
        for (int t = 0; t < 16; ++t) {
            const uint64_t j = rng() % d_ord;
            const U128 wj = modr.pow_std(omega, U128{j, 0});
            const U128 e0 = modr.add(alpha, modr.mul_std(modr.mul_std(beta, a_true), wj));
            // Sum over orbit m = 0..n_orb-1 of Tr(g^{e0 * omega^m})
            U128 ref{0, 0};
            U128 wm{1, 0};
            const U128 om_m = modr.to_mont(omega);
            const U128 e0_m = modr.to_mont(e0);
            for (uint64_t m = 0; m < n_orb; ++m) {
                ref = ctx.fp.add(ref, ctx.frob_trace_std(combG.eval(ctx, modr, modr.mul_by_mont(wm, e0_m))));
                wm = modr.mul_by_mont(wm, om_m);
            }
            CHECK(got[j] == ref, "3-level cyclic correlation matches direct Gaussian period T_H");
        }
        printf("  [ok] 3-level cyclic correlation (d=%llu, n1=%llu*%llu, n2=%llu, P=%llu): 16/16 bit-exact!\n",
               static_cast<unsigned long long>(d_ord),
               static_cast<unsigned long long>(pr.n1a),
               static_cast<unsigned long long>(pr.n1b),
               static_cast<unsigned long long>(pr.n2),
               static_cast<unsigned long long>(pr.P));
    }

    // 7. Full blind planted-x E2E Zig-Zag P_inf recovery on real bn-128 (d=102,120)!
    //    Plant a secret a such that tile (0,0) and tile (1,0) collide via known h = omega^k!
    {
        const SplitPreset& pr = PRESET_BN128_TEST;
        const uint64_t d_ord = pr.d_ord();
        const U128 omega = find_bn128_omega(modr, d_ord);
        const std::vector<U128> alphas = {U128{10001ULL, 1ULL}, U128{20002ULL, 2ULL}, U128{30003ULL, 3ULL}};
        const std::vector<U128> betas  = {U128{40004ULL, 4ULL}, U128{50005ULL, 5ULL}, U128{60006ULL, 6ULL}};

        // Plant collision between (u1=0, v1=0, j1=1234) and (u2=1, v2=0, j2=56789) with Frobenius h = omega^4321 * p^5
        const uint64_t j1 = 1234ULL, j2 = 56789ULL;
        const U128 p_mr = modr.reduce(ctx.fp.m);
        const U128 h = modr.mul_std(modr.pow_std(omega, U128{4321ULL, 0}), modr.pow_std(p_mr, U128{5ULL, 0}));
        const U128 be1 = modr.mul_std(betas[0], modr.pow_std(omega, U128{j1, 0}));
        const U128 be2 = modr.mul_std(betas[0], modr.pow_std(omega, U128{j2, 0}));
        const U128 a_true = modr.mul_std(modr.sub(modr.mul_std(h, alphas[1]), alphas[0]),
                                         modr.inv_std(modr.sub(be1, modr.mul_std(h, be2))));
        const Fp12 z = ctx.pow12(g, a_true);
        const std::vector<PrimeSpec> p50(BN128_PRIMES50.begin(), BN128_PRIMES50.end());

        const SolveCCResult sres = solve_bn128_cc_zigzag(ctx, modr, pr, p50, g, z, alphas, betas, true);
        CHECK(sres.found && sres.secret_a == a_true, "blind Zig-Zag P_inf E2E recovery exact");
        printf("  [ok] REAL bn-128 blind Zig-Zag P_inf E2E solve (d=%llu): EXACT a recovered! "
               "(tiles=%u, vtx=%u, bsgs=%llu, fps=%llu, gcs=%.2f b/e)\n",
               static_cast<unsigned long long>(d_ord), sres.tiles_evaluated, sres.vertices_built,
               static_cast<unsigned long long>(sres.bsgs_checks),
               static_cast<unsigned long long>(sres.false_positives),
               sres.avg_bits_per_entry);
    }

    if (g_fails != 0) {
        fprintf(stderr, "FAILED: %d check(s)\n", g_fails);
        return 1;
    }
    printf("ALL BN-128 CYCLIC-CORRELATION SELFTESTS PASSED\n");
    return 0;
}

static int cmd_bench() {
    const Fp12Ctx ctx = Fp12Ctx::make(BN128_P, BN128_XI0);
    const Mod128 modr = Mod128::make(BN128_R);
    const Fp12 g = bn128_gt_generator(ctx, modr, 1ULL);
    const uint64_t q = BN128_PRIMES50[0].q;
    const uint64_t pr = BN128_PRIMES50[0].prim_root;

    auto now_ms = [](auto&& fn) -> double {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    printf("bn-128 cyclic-correlation single-thread host benchmark:\n");

    // 1. Comb leaf + Kummer to_normal12
    SignedComb128 combG;
    combG.build(ctx, modr, g, 12);
    const size_t n_leaves = 65536;
    volatile uint64_t sink = 0;
    const double leaf_ms = now_ms([&]() {
        U128 e{12345ULL, 67ULL};
        U128 step = modr.to_mont(U128{0x9e3779b9ULL, 1ULL});
        U128 coords[12];
        for (size_t i = 0; i < n_leaves; ++i) {
            ctx.to_normal12(combG.eval(ctx, modr, e), coords, true);
            sink ^= coords[0].lo;
            e = modr.mul_by_mont(e, step);
        }
    });
    printf("  comb12 + Kummer to_normal12 (1T):  %7.3f M leaves/s\n",
           (n_leaves / (leaf_ms * 1e-3)) / 1e6);

    // 2. 50-bit Harvey-Shoup Pow2 NTT (P = 2^20, L3-sized)
    {
        const size_t P = 1u << 20;
        Pow2NTT ntt;
        ntt.init(q, P, powmod64(pr, (q - 1ULL) / P, q));
        std::vector<uint64_t> buf(P, 12345ULL);
        ntt.forward(buf.data());
        const double ms = now_ms([&]() {
            ntt.forward(buf.data());
            ntt.inverse(buf.data());
        });
        sink ^= buf[0];
        printf("  50b Harvey-Shoup NTT P=2^20 (1T):  %7.2f ms (fwd+inv, %.1f M elem/s)\n",
               ms, (2.0 * P / (ms * 1e-3)) / 1e6);
    }

    // 3. 50-bit fused packer
    {
        const size_t N = 1u << 22;
        std::vector<uint64_t> in(N, 0x123456789abcULL);
        std::vector<uint8_t> out((N / 8) * 50);
        const double ms = now_ms([&]() {
            for (size_t i = 0; i < N; i += 8) pack8_50bit(&in[i], &out[(i / 8) * 50]);
        });
        sink ^= out[0];
        printf("  50-bit pack (6.25 B/elem, 1T):     %7.2f GB/s\n",
               (static_cast<double>(N) * 8.0 / (ms * 1e-3)) / 1e9);
    }

    // 4. 6-prime Explicit-CRT RNS
    {
        std::vector<uint64_t> qv;
        for (const auto& ps : BN128_PRIMES50) qv.push_back(ps.q);
        ExplicitCRT128 crt;
        crt.init(ctx.fp, qv, true);
        const size_t N = 1u << 20;
        uint64_t r6[6] = {11, 22, 33, 44, 55, 66};
        const double ms = now_ms([&]() {
            for (size_t i = 0; i < N; ++i) {
                r6[0] = i;
                sink ^= crt.reconstruct(r6).lo;
            }
        });
        printf("  6-prime Explicit-CRT (1T):         %7.2f M recs/s\n",
               (N / (ms * 1e-3)) / 1e6);
    }
    (void)sink;
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2 || std::strcmp(argv[1], "selftest") == 0) return cmd_selftest();
    if (std::strcmp(argv[1], "bench") == 0) return cmd_bench();
    if (std::strcmp(argv[1], "plan") == 0) { print_bn128_plan(); return 0; }
    fprintf(stderr, "Usage: %s [selftest | bench | plan]\n", argv[0]);
    return 1;
}
