// CLI entrypoint for the clean-room MIT bn-128 cyclic-correlation solver.
//
// Modes:
//   ./bn128_cc selftest   - Verifies field, Kummer eigenbasis, signed comb, 6x50b Explicit-CRT,
//                           50-bit packer, 3-level cyclic correlation vs schoolbook F_p,
//                           and blind planted-x Zig-Zag P_inf E2E recovery on real bn-128!
//   ./bn128_cc bench      - Measures live CPU throughput of every hot kernel.
//   ./bn128_cc plan       - Prints optimal bn-128 CPU/NVMe blueprints (FrozenShard10 vs GCS-87b).
//   ./bn128_cc io_bench [dir] [MB] - Benchmarks NVMe O_DIRECT + io_uring sequential I/O.
//   ./bn128_cc run [opts] - Runs disk-backed, checkpoint-resumable campaign or --dry-run preflight.
//
// Credits:
//   - Cyclic-correlation framework, <=14-mul Kummer conversion, 50-bit Harvey-lazy NTT,
//     signed-digit comb, and Zig-Zag P_inf credited to Juho Hanhimaki (MIT License):
//       https://github.com/juho-hanhimaki/cyclic-correlation-gaussian-period-dlp
//       https://github.com/juho-hanhimaki/bls12-184-campaign
//   - Companion reference: Gautam Botrel (orbit-batch).
#include "bn128_cc_campaign.hpp"
#include "bn128_cc_comb.hpp"
#include "bn128_cc_config.hpp"
#include "bn128_cc_engine.hpp"
#include "bn128_cc_field.hpp"
#include "bn128_cc_io.hpp"
#include "bn128_cc_ntt.hpp"
#include "bn128_cc_simd.hpp"
#include "bn128_cc_stream.hpp"

#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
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

        // 7b. Regression test: within-tile (tile == m, j1 != j2) collision on a single tile (0,0)
        //     in both in-memory Zig-Zag and disk-backed opta-gcs87 / opta-fz10 modes.
        const U128 a_self = modr.mul_std(
            modr.mul_std(modr.sub(h, U128{1ULL, 0ULL}), alphas[0]),
            modr.inv_std(modr.sub(be1, modr.mul_std(h, be2))));
        const Fp12 z_self = ctx.pow12(g, a_self);
        const SolveCCResult sself = solve_bn128_cc_zigzag(
            ctx, modr, pr, p50, g, z_self, {alphas[0]}, {betas[0]}, true);
        CHECK(sself.found && sself.secret_a == a_self,
              "within-tile collision (tile==m, j1!=j2) exact in solve_bn128_cc_zigzag");
        for (const char* mode_name : {"opta-gcs87", "opta-fz10"}) {
            const std::string wdir = "/tmp/bn128_cc_selftest_self_" + std::string(mode_name) + "_" + std::to_string(::getpid());
            ensure_dir(wdir);
            CampaignOptions co{};
            co.preset = "test"; co.mode = mode_name; co.work_dir = wdir;
            co.threads = 2; co.max_tiles = 1; co.resume = false; co.quiet = true;
            const SolveCCResult dself = run_campaign_disk_e2e(
                co, ctx, modr, g, z_self, {alphas[0]}, {betas[0]});
            CHECK(dself.found && dself.secret_a == a_self,
                  "within-tile collision (tile==m, j1!=j2) exact in run_campaign_disk_e2e");
            ::unlink((wdir + "/campaign_state.json").c_str());
            ::unlink((wdir + "/tiles/tile_0000.gcs87").c_str());
            ::unlink((wdir + "/tiles/tile_0000.fz10").c_str());
            for (int s = 0; s < 6; ++s) ::unlink((wdir + "/scratch/prime_" + std::to_string(s) + ".bin").c_str());
            ::rmdir((wdir + "/tiles").c_str());
            ::rmdir((wdir + "/scratch").c_str());
            ::rmdir(wdir.c_str());
        }
        printf("  [ok] Within-tile (tile==m, j1!=j2) collision recovery exact (in-mem + gcs87 + fz10)\n");

        // 7c. Regression test: asymmetric alphas.size() == B + 1 = 2, betas.size() == B = 1
        //     must still visit tile (1, 0) at m = 1 (2*B = 2 tiles total).
        {
            const SolveCCResult sasym = solve_bn128_cc_zigzag(
                ctx, modr, pr, p50, g, z, {alphas[0], alphas[1]}, {betas[0]}, true);
            CHECK(sasym.found && sasym.secret_a == a_true && sasym.tiles_evaluated == 2u,
                  "asymmetric (alphas=2, betas=1) visited tile (1,0) in solve_bn128_cc_zigzag");

            const std::string wdir = "/tmp/bn128_cc_selftest_asym_" + std::to_string(::getpid());
            ensure_dir(wdir);
            CampaignOptions co{};
            co.preset = "test"; co.mode = "opta-gcs87"; co.work_dir = wdir;
            co.threads = 2; co.max_tiles = 0; co.resume = false; co.quiet = true;
            const SolveCCResult dasym = run_campaign_disk_e2e(
                co, ctx, modr, g, z, {alphas[0], alphas[1]}, {betas[0]});
            CHECK(dasym.found && dasym.secret_a == a_true && dasym.tiles_evaluated == 2u,
                  "asymmetric (alphas=2, betas=1) visited tile (1,0) in run_campaign_disk_e2e");
            ::unlink((wdir + "/campaign_state.json").c_str());
            ::unlink((wdir + "/tiles/tile_0000.gcs87").c_str());
            for (int s = 0; s < 6; ++s) ::unlink((wdir + "/scratch/prime_" + std::to_string(s) + ".bin").c_str());
            ::rmdir((wdir + "/tiles").c_str());
            ::rmdir((wdir + "/scratch").c_str());
            ::rmdir(wdir.c_str());
            printf("  [ok] Asymmetric (alphas=2, betas=1) tile (1,0) recovery exact (in-mem + disk)\n");
        }
    }

    // 8. IFMA52 Shoup 52-bit scalar/SIMD formula exactness across all 6 BN128_PRIMES50
    {
        for (const auto& ps : BN128_PRIMES50) {
            const uint64_t q = ps.q;
            CHECK(q < (1ULL << 50), "BN128_PRIMES50 q < 2^50");
            CHECK(4ULL * q < (1ULL << 52), "BN128_PRIMES50 4q < 2^52");
            for (int t = 0; t < 256; ++t) {
                const uint64_t a = rng() % (4ULL * q);
                const uint64_t w = rng() % q;
                const uint64_t ws52 = shoup_precomp52(w, q);
                const uint64_t got = ifma52_shoup_mul_lazy_scalar(a, w, ws52, q);
                CHECK(got < 2ULL * q, "IFMA52 Shoup lazy output in [0, 2q)");
                const uint64_t ref = mulmod64(a % q, w, q);
                CHECK((got >= q ? got - q : got) == ref, "IFMA52 Shoup exact mod q");
            }
        }
        printf("  [ok] IFMA52 52-bit Shoup exactness across 6x BN128_PRIMES50 (%s)\n",
               simd_backend_name());
    }

    // 9. GCS-87b Golomb-Rice tile codec + FrozenShard10 round-trip + disk crash-resume E2E
    {
        const std::string tmpdir = "/tmp/bn128_cc_selftest_campaign_" + std::to_string(::getpid());
        ensure_dir(tmpdir);
        std::vector<Hash87> hlist(1024);
        for (size_t i = 0; i < hlist.size(); ++i) {
            hlist[i] = hash_fp128_87(U128{rng(), rng()});
        }
        const std::string gpath = tmpdir + "/test_codec.gcs87";
        const double bpe = save_gcs87_tile(gpath, 0, 0, 0, hlist, 10u);
        GCSTileHeader hdr{};
        std::vector<Hash87> loaded = load_gcs87_tile(gpath, &hdr);
        std::vector<Hash87> expected = hlist;
        std::sort(expected.begin(), expected.end());
        std::sort(loaded.begin(), loaded.end());
        CHECK(hdr.entry_count == hlist.size() && loaded == expected, "GCS-87b round-trip exact");
        ::unlink(gpath.c_str());

        uint64_t h39_out = 0, j41_out = 0;
        const uint64_t h39_in = 0x5a12345678ULL & ((1ULL << 39) - 1ULL);
        const uint64_t j41_in = 1309303701239ULL; // max d-1 for full bn-128!
        unpack_frozen10(pack_frozen10(h39_in, j41_in), h39_out, j41_out);
        CHECK(h39_out == h39_in && j41_out == j41_in, "FrozenShard10 max-d round-trip exact");

        // 48-bit packer (6 B/elem) round-trip + CAND_2619B_P20x25 6x<2^48 Hoeffding check
        {
            uint64_t in48[8], out48[8];
            uint8_t packed48[48];
            for (int i = 0; i < 8; ++i) in48[i] = rng() & ((1ULL << 48) - 1ULL);
            pack8_48bit(in48, packed48);
            unpack8_48bit(packed48, out48);
            for (int i = 0; i < 8; ++i) CHECK(out48[i] == in48[i], "pack8_48bit round-trip exact");
            const U128 om2619 = BN128_OMEGA_2619B;
            const U128 p_mr_chk = modr.reduce(ctx.fp.m);
            const U128 d2619{PRESET_BN128_CAND2619B.d_ord(), 0};
            const U128 n2619{PRESET_BN128_CAND2619B.n_orb(), 0};
            const U128 one128{1, 0};
            CHECK(modr.pow_std(om2619, d2619) == one128 &&
                  modr.pow_std(om2619, n2619) == p_mr_chk,
                  "CAND_2619B_P20x25 omega exact");
            const uint64_t step2619 = 66925363200ULL;
            for (const auto& ps : BN128_PRIMES48_2619B) {
                CHECK(ps.q < (1ULL << 48) && (ps.q - 1ULL) % step2619 == 0ULL,
                      "BN128_PRIMES48_2619B divisibility exact");
            }
        }

        // Branchless half_q Rader-7/13/37 exactness vs direct DFT matrix (fwd + inv)
        {
            const uint64_t qr = 1111012823531521ULL; // prime divisible by 36 (Rader-7/13/37)
            const uint64_t gr = 17ULL;
            for (uint32_t M : {7u, 13u, 37u}) {
                const uint64_t root = powmod64(gr, (qr - 1ULL) / M, qr);
                const uint64_t iroot = invmod64(root, qr);
                const uint64_t invM = invmod64(M, qr);
                GenericDFTPlan dp;
                dp.init(qr, M, root);
                CHECK(dp.use_rader, "GenericDFTPlan activated half_q Rader");
                std::vector<uint64_t> x(M), got_f(M), got_i(M);
                for (uint32_t j = 0; j < M; ++j) x[j] = rng() % qr;
                dp.apply(x.data(), got_f.data(), false);
                dp.apply(x.data(), got_i.data(), true);
                for (uint32_t k = 0; k < M; ++k) {
                    uint64_t rf = 0, ri = 0;
                    for (uint32_t j = 0; j < M; ++j) {
                        rf = add_mod_q(rf, mulmod64(x[j], powmod64(root, (uint64_t)j * k % M, qr), qr), qr);
                        ri = add_mod_q(ri, mulmod64(x[j], powmod64(iroot, (uint64_t)j * k % M, qr), qr), qr);
                    }
                    ri = mulmod64(ri, invM, qr);
                    CHECK(got_f[k] == rf && got_i[k] == ri, "half_q Rader fwd/inv exact");
                }
            }
        }

        // Cooley-Tukey non-coprime 2D DFT (M = 1369 = 37*37) + Bluestein (M = 83) exactness
        {
            const uint64_t qr_ct = 1111012823531521ULL; // divisible by 1369 = 37*37
            const uint64_t gr_ct = 17ULL;
            if ((qr_ct - 1ULL) % 1369ULL == 0ULL) {
                const uint32_t M = 1369u;
                const uint64_t root = powmod64(gr_ct, (qr_ct - 1ULL) / M, qr_ct);
                GenericDFTPlan dp;
                dp.init(qr_ct, M, root);
                CHECK(dp.use_ct, "GenericDFTPlan activated Cooley-Tukey for M=1369");
                std::vector<uint64_t> x(M), gf(M), gi(M);
                for (uint32_t j = 0; j < M; ++j) x[j] = rng() % qr_ct;
                dp.apply(x.data(), gf.data(), false);
                dp.apply(gf.data(), gi.data(), true);
                for (uint32_t j = 0; j < M; ++j) CHECK(gi[j] == x[j], "Cooley-Tukey M=1369 round-trip exact");
            }
            const uint64_t qb = 562949953230337ULL; // < 2^49, divisible by 83 * 256
            const uint64_t gb = 5ULL;
            const uint32_t Mb = 83u;
            const uint64_t root_b = powmod64(gb, (qb - 1ULL) / Mb, qb);
            const uint64_t iroot_b = invmod64(root_b, qb);
            const uint64_t invMb = invmod64(Mb, qb);
            GenericDFTPlan dpb;
            dpb.init(qb, Mb, root_b);
            CHECK(dpb.use_bluestein, "GenericDFTPlan activated Bluestein for M=83");
            std::vector<uint64_t> x(Mb), gf(Mb), gi(Mb);
            for (uint32_t j = 0; j < Mb; ++j) x[j] = rng() % qb;
            dpb.apply(x.data(), gf.data(), false);
            dpb.apply(x.data(), gi.data(), true);
            for (uint32_t k = 0; k < Mb; ++k) {
                uint64_t rf = 0, ri = 0;
                for (uint32_t j = 0; j < Mb; ++j) {
                    rf = add_mod_q(rf, mulmod64(x[j], powmod64(root_b, (uint64_t)j * k % Mb, qb), qb), qb);
                    ri = add_mod_q(ri, mulmod64(x[j], powmod64(iroot_b, (uint64_t)j * k % Mb, qb), qb), qb);
                }
                ri = mulmod64(ri, invMb, qb);
                CHECK(gf[k] == rf && gi[k] == ri, "Bluestein M=83 fwd/inv exact");
            }
        }

        // V2 FZ12 coarse_sum[4096] index + WriteOnceIndex43Sidecar round-trip
        {
            std::vector<uint32_t> tops = {0u, 123u, 4095u, 4096u, 500000u, (1u << 24) - 1u};
            const FZ12Index idx = FZ12Index::build_from_sorted_h24(tops);
            const auto ser = idx.serialize_header_and_coarse();
            FZ12Index dec;
            CHECK(dec.deserialize_header_and_coarse(ser.data(), ser.size()), "FZ12 deserialize exact");
            CHECK(dec.seek_coarse(0u) == 0u && dec.seek_coarse(4096u) == 3u && dec.seek_coarse((1u << 24) - 1u) == 5u,
                  "FZ12 coarse_sum seek exact");

            std::vector<uint64_t> idxs = {0ULL, 1ULL, 123456789ULL, PRESET_BN128_CAND2619B.d_ord() - 1ULL, (1ULL << 43) - 1ULL};
            WriteOnceIndex43Sidecar sc;
            sc.encode(idxs);
            for (size_t i = 0; i < idxs.size(); ++i) CHECK(sc.get(i) == idxs[i], "WriteOnceIndex43Sidecar exact");
        }
        printf("  [ok] pack8_48bit, CAND_2619B_P20x25 (6x48b), half_q Rader-7/13/37, FZ12, & Index43 exact!\n");

        // Crash-resume E2E: run tile 0 only, save checkpoint, resume on tile 1 -> EXACT secret a!
        const SplitPreset& pr = PRESET_BN128_TEST;
        const U128 omega = find_bn128_omega(modr, pr.d_ord());
        const std::vector<U128> alphas = {U128{10001ULL, 1ULL}, U128{20002ULL, 2ULL}, U128{30003ULL, 3ULL}};
        const std::vector<U128> betas  = {U128{40004ULL, 4ULL}, U128{50005ULL, 5ULL}, U128{60006ULL, 6ULL}};
        const U128 p_mr = modr.reduce(ctx.fp.m);
        const U128 h = modr.mul_std(modr.pow_std(omega, U128{4321ULL, 0}), modr.pow_std(p_mr, U128{5ULL, 0}));
        const U128 be1 = modr.mul_std(betas[0], modr.pow_std(omega, U128{1234ULL, 0}));
        const U128 be2 = modr.mul_std(betas[0], modr.pow_std(omega, U128{56789ULL, 0}));
        const U128 a_true = modr.mul_std(modr.sub(modr.mul_std(h, alphas[1]), alphas[0]),
                                         modr.inv_std(modr.sub(be1, modr.mul_std(h, be2))));
        const Fp12 z = ctx.pow12(g, a_true);

        CampaignOptions c1{};
        c1.preset = "test"; c1.mode = "opta-gcs87"; c1.work_dir = tmpdir;
        c1.threads = 4; c1.max_tiles = 1; c1.resume = false; c1.quiet = true;
        const SolveCCResult r1 = run_campaign_disk_e2e(c1, ctx, modr, g, z, alphas, betas);
        CHECK(!r1.found && r1.tiles_evaluated == 1, "campaign phase-1 checkpoint stopped at 1 tile");

        CampaignOptions c2 = c1;
        c2.max_tiles = 0; c2.resume = true;
        const SolveCCResult r2 = run_campaign_disk_e2e(c2, ctx, modr, g, z, alphas, betas);
        CHECK(r2.found && r2.secret_a == a_true, "campaign --resume recovered exact a from GCS-87b disk");
        // Clean up temp selftest files
        ::unlink((tmpdir + "/campaign_state.json").c_str());
        ::unlink((tmpdir + "/tiles/tile_0000.gcs87").c_str());
        for (int s = 0; s < 6; ++s) ::unlink((tmpdir + "/scratch/prime_" + std::to_string(s) + ".bin").c_str());
        ::rmdir((tmpdir + "/tiles").c_str());
        ::rmdir((tmpdir + "/scratch").c_str());
        ::rmdir(tmpdir.c_str());
        printf("  [ok] GCS-87b codec (%.1f b/e test), FrozenShard10 (d-1), & disk crash-resume E2E (%s) exact!\n",
               bpe, io_backend_name());
    }

    // 10. Out-of-core Consume-and-Replace Option-A streaming Phase 1-4 bit-exact vs in-memory
    //     + sharded GCS-87b two-pointer sorted merge-join + hit-tile recompute + BSGS recovery!
    {
        const std::string sdir = "/tmp/bn128_cc_selftest_stream_" + std::to_string(::getpid());
        const std::string scratch = sdir + "/scratch";
        const std::string tiles = sdir + "/tiles_gcs87";
        ensure_dir(sdir); ensure_dir(scratch); ensure_dir(tiles);

        const SplitPreset& pr = PRESET_BN128_TEST;
        const uint64_t d_ord = pr.d_ord();
        const uint64_t n1 = pr.n1(), n2 = pr.n2, n_orb = pr.n_orb();
        const U128 omega = find_bn128_omega(modr, d_ord);
        const U128 p_mr = modr.reduce(ctx.fp.m);
        const U128 al0{10001ULL, 1ULL}, al1{20002ULL, 2ULL}, be0{40004ULL, 4ULL};
        const uint64_t j1_p = 1234ULL, j2_p = 56789ULL;
        const U128 h = modr.mul_std(modr.pow_std(omega, U128{4321ULL, 0}), modr.pow_std(p_mr, U128{5ULL, 0}));
        const U128 a_true = modr.mul_std(
            modr.sub(modr.mul_std(h, al1), al0),
            modr.inv_std(modr.sub(modr.mul_std(be0, modr.pow_std(omega, U128{j1_p, 0})),
                                  modr.mul_std(h, modr.mul_std(be0, modr.pow_std(omega, U128{j2_p, 0}))))));
        const Fp12 z = ctx.pow12(g, a_true);

        SignedComb128 combZ; combZ.build(ctx, modr, z, 10);
        std::vector<PrimeSpec> primes(BN128_PRIMES50.begin(), BN128_PRIMES50.end());
        std::vector<PrimeCorrPlan> plans(primes.size());
        std::vector<uint64_t> qv;
        for (size_t s = 0; s < primes.size(); ++s) { plans[s].init(primes[s], pr); qv.push_back(primes[s].q); }
        ExplicitCRT128 crt; crt.init(ctx.fp, qv, true);

        // In-memory reference tile 0
        const TileVertex va0 = build_vertex(ctx, modr, combG, plans, omega, n_orb, al0, true);
        const TileVertex vb0 = build_vertex(ctx, modr, combZ, plans, omega, n_orb, be0, false);
        const std::vector<U128> ref0 = evaluate_tile_fp(plans, crt, va0, vb0);

        // Out-of-core streaming tile 0 (stripe_cols=16 tests multi-stripe Phase 2!)
        StreamConfig scfg{};
        scfg.work_dir = sdir; scfg.nthreads = 4; scfg.num_shards = 16;
        scfg.stripe_cols = 16; scfg.comb_bits = 10; scfg.quiet = true;
        stream_eval_tile_all_primes(ctx, modr, combG, combZ, plans, omega, al0, be0, scratch, scfg);

        // Verify ALL 102,120 elements match ref0 BIT-EXACT!
        const Packed50MatrixSpec spec = Packed50MatrixSpec::make(n1, n2);
        std::vector<std::vector<uint64_t>> rows(primes.size(), std::vector<uint64_t>(n2));
        std::vector<uint8_t> raw(spec.row_bytes);
        uint64_t col[16];
        size_t mismatches = 0;
        for (uint32_t r0 = 0; r0 < 12u; ++r0) {
            std::vector<DirectStripeFile> fO(primes.size());
            for (size_t s = 0; s < primes.size(); ++s) {
                CHECK(fO[s].open_file(stream_out_path(scratch, s, r0), false, false), "open stream out");
            }
            for (uint64_t i = 0; i < n1; ++i) {
                for (size_t s = 0; s < primes.size(); ++s) {
                    CHECK(fO[s].read_all(i * spec.row_bytes, raw.data(), spec.row_bytes), "read stream out");
                    unpack_row_50(raw.data(), n2, rows[s].data());
                }
                for (uint64_t j = 0; j < n2; ++j) {
                    for (size_t s = 0; s < primes.size(); ++s) col[s] = rows[s][j];
                    const U128 got = crt.reconstruct(col);
                    const uint64_t phi = (i * n2 + j + static_cast<uint64_t>(r0) * n_orb) % d_ord;
                    if (got != ref0[static_cast<size_t>(phi)]) ++mismatches;
                }
            }
            for (size_t s = 0; s < primes.size(); ++s) fO[s].close();
        }
        CHECK(mismatches == 0, "out-of-core streaming tile 0 matches in-memory across all 102,120 entries!");

        // Run sharded GCS-87b Phase 4 on tile 0, then tile 1 -> two-pointer merge-join -> recompute -> BSGS!
        const Phase4Result p4_0 = stream_phase4_crt_and_gcs87(
            ctx, modr, crt, g, z, omega, d_ord, n1, n2, al0, be0, 0u, 0u, scratch, tiles, scfg);
        CHECK(!p4_0.hit_zero_sentinel && p4_0.hits.empty(), "tile 0 stored cleanly in 16 GCS-87b shards");

        stream_eval_tile_all_primes(ctx, modr, combG, combZ, plans, omega, al1, be0, scratch, scfg);
        const Phase4Result p4_1 = stream_phase4_crt_and_gcs87(
            ctx, modr, crt, g, z, omega, d_ord, n1, n2, al1, be0, 1u, 1u, scratch, tiles, scfg);
        CHECK(!p4_1.hits.empty(), "sharded two-pointer merge-join detected planted collision");
        bool recovered = false;
        for (const StreamHit& hit : p4_1.hits) {
            const auto j1s = stream_find_indices_for_hash(
                ctx, modr, combG, combZ, plans, crt, omega, al0, be0, hit.hash, scratch, scfg);
            const auto j2s = stream_find_indices_for_hash(
                ctx, modr, combG, combZ, plans, crt, omega, al1, be0, hit.hash, scratch, scfg);
            for (uint64_t j1 : j1s) {
                for (uint64_t j2 : j2s) {
                    const BSGSResult128 br = run_comb_frob_bsgs128(
                        ctx, modr, combG, combZ, g, z, omega, d_ord, p_mr, al0, be0, j1, al1, be0, j2);
                    if (br.found && br.secret_a == a_true) recovered = true;
                }
            }
        }
        CHECK(recovered, "out-of-core sharded GCS-87b streaming recovered EXACT secret a!");

        // Cleanup selftest stream artifacts
        for (uint32_t t_i = 0; t_i < 2u; ++t_i) {
            for (uint32_t sh = 0; sh < scfg.num_shards; ++sh) ::unlink(gcs_shard_path(tiles, t_i, sh).c_str());
            ::rmdir(gcs_tile_subdir(tiles, t_i).c_str());
        }
        ::rmdir((scratch + "/stage").c_str());
        ::rmdir(scratch.c_str());
        ::rmdir(tiles.c_str());
        ::rmdir(sdir.c_str());
        printf("  [ok] Out-of-core Option-A streaming (102,120/102,120 exact, 16-shard GCS-87b %.1f b/e): EXACT a recovered!\n",
               p4_0.avg_bits_per_entry);
    }

    // 11. Fused Phase 1+2 / lock-free O_DIRECT Phase 3 / fused Phase 4 (IDFT_{n1}+IDFT12+CRT+GCS)
    //     Measures exact disk I/O byte reduction vs unfused path AND verifies 10-byte staging + EXACT a!
    {
        // Verify exact 10-byte staging round-trip for num_shards = 256 & 4096.
        for (uint32_t ns : {256u, 4096u}) {
            CHECK(can_use_10b_stage(ns), "can_use_10b_stage true for pow2 >= 256");
            for (int t = 0; t < 256; ++t) {
                const Hash87 h = hash_fp128_87(U128{rng(), rng()});
                const uint32_t sh = h87_shard(h, ns);
                const Hash87 h2 = unpack_h87_10(pack_h87_10(h), sh, ns);
                CHECK(h2 == h, "10-byte implicit-shard Hash87 round-trip exact");
            }
        }

        const std::string sdir = "/tmp/bn128_cc_selftest_fused_" + std::to_string(::getpid());
        const std::string scratch = sdir + "/scratch";
        const std::string tiles = sdir + "/tiles_gcs87";
        ensure_dir(sdir); ensure_dir(scratch); ensure_dir(tiles);

        const SplitPreset& pr = PRESET_BN128_TEST;
        const uint64_t d_ord = pr.d_ord(), n1 = pr.n1(), n2 = pr.n2;
        const U128 omega = find_bn128_omega(modr, d_ord);
        const U128 p_mr = modr.reduce(ctx.fp.m);
        const U128 al0{10001ULL, 1ULL}, al1{20002ULL, 2ULL}, be0{40004ULL, 4ULL};
        const U128 h = modr.mul_std(modr.pow_std(omega, U128{4321ULL, 0}), modr.pow_std(p_mr, U128{5ULL, 0}));
        const U128 a_true = modr.mul_std(
            modr.sub(modr.mul_std(h, al1), al0),
            modr.inv_std(modr.sub(modr.mul_std(be0, modr.pow_std(omega, U128{1234ULL, 0})),
                                  modr.mul_std(h, modr.mul_std(be0, modr.pow_std(omega, U128{56789ULL, 0}))))));
        const Fp12 z = ctx.pow12(g, a_true);
        SignedComb128 combZ; combZ.build(ctx, modr, z, 10);
        std::vector<PrimeSpec> primes(BN128_PRIMES50.begin(), BN128_PRIMES50.end());
        std::vector<PrimeCorrPlan> plans(primes.size());
        std::vector<uint64_t> qv;
        for (size_t s = 0; s < primes.size(); ++s) { plans[s].init(primes[s], pr); qv.push_back(primes[s].q); }
        ExplicitCRT128 crt; crt.init(ctx.fp, qv, true);

        StreamConfig scfg{};
        scfg.work_dir = sdir; scfg.nthreads = 4; scfg.num_shards = 16;
        scfg.stripe_cols = 16; scfg.comb_bits = 10; scfg.use_direct = false; scfg.quiet = true;

        // Measure OLD unfused disk I/O bytes on tile 0
        global_io_stats().reset();
        stream_eval_tile_all_primes(ctx, modr, combG, combZ, plans, omega, al0, be0, scratch, scfg);
        const Phase4Result old_p4 = stream_phase4_crt_and_gcs87(
            ctx, modr, crt, g, z, omega, d_ord, n1, n2, al0, be0, 0u, 0u, scratch, tiles, scfg);
        const uint64_t old_bytes = global_io_stats().total_bytes();
        (void)old_p4;
        for (uint32_t sh = 0; sh < scfg.num_shards; ++sh) ::unlink(gcs_shard_path(tiles, 0, sh).c_str());

        // Measure NEW fused disk I/O bytes on tile 0 + tile 1 + hit-tile recompute + BSGS exact a!
        global_io_stats().reset();
        stream_eval_fused_tile_all_primes(ctx, modr, combG, combZ, plans, omega, al0, be0, scratch, scfg);
        const Phase4Result p4_0 = stream_phase4_fused_idft_crt_gcs87(
            ctx, modr, plans, crt, g, z, omega, al0, be0, 0u, 0u, scratch, tiles, scfg);
        const uint64_t new_bytes = global_io_stats().total_bytes();
        CHECK(new_bytes * 2ULL < old_bytes + (old_bytes / 10ULL), "fused pipeline cuts disk I/O by ~2x!");

        stream_eval_fused_tile_all_primes(ctx, modr, combG, combZ, plans, omega, al1, be0, scratch, scfg);
        const Phase4Result p4_1 = stream_phase4_fused_idft_crt_gcs87(
            ctx, modr, plans, crt, g, z, omega, al1, be0, 1u, 1u, scratch, tiles, scfg);
        CHECK(!p4_1.hits.empty(), "fused two-pointer merge-join detected planted collision");
        bool recovered = false;
        for (const StreamHit& hit : p4_1.hits) {
            const auto j1s = stream_find_indices_for_hash_fused(
                ctx, modr, combG, combZ, plans, crt, omega, al0, be0, hit.hash, scratch, scfg);
            const auto j2s = stream_find_indices_for_hash_fused(
                ctx, modr, combG, combZ, plans, crt, omega, al1, be0, hit.hash, scratch, scfg);
            for (uint64_t j1 : j1s) {
                for (uint64_t j2 : j2s) {
                    const BSGSResult128 br = run_comb_frob_bsgs128(
                        ctx, modr, combG, combZ, g, z, omega, d_ord, p_mr, al0, be0, j1, al1, be0, j2);
                    if (br.found && br.secret_a == a_true) recovered = true;
                }
            }
        }
        CHECK(recovered, "fused Phase 1-4 streaming recovered EXACT secret a!");
        for (uint32_t t_i = 0; t_i < 2u; ++t_i) {
            for (uint32_t sh = 0; sh < scfg.num_shards; ++sh) ::unlink(gcs_shard_path(tiles, t_i, sh).c_str());
            ::rmdir(gcs_tile_subdir(tiles, t_i).c_str());
        }
        ::rmdir((scratch + "/stage").c_str());
        ::rmdir(scratch.c_str());
        ::rmdir(tiles.c_str());
        ::rmdir(sdir.c_str());
        printf("  [ok] FUSED Phase 1-4 (lock-free O_DIRECT, 10B stage exact): I/O %.2f MB -> %.2f MB (%.2fx less!), EXACT a recovered!\n",
               old_bytes / 1e6, new_bytes / 1e6,
               new_bytes > 0 ? (static_cast<double>(old_bytes) / static_cast<double>(new_bytes)) : 0.0);
        (void)p4_0;
    }

    // 12. Freeze-and-Stream eviction (m >= m0) + run_streaming_campaign --resume test
    {
        const std::string edir = "/tmp/bn128_cc_selftest_evict_" + std::to_string(::getpid());
        ensure_dir(edir);
        const SplitPreset& pr = PRESET_BN128_TEST;
        const Fp12 z = ctx.pow12(g, U128{0x123456789abcdefULL, 42ULL});
        const std::vector<PrimeSpec> primes(BN128_PRIMES50.begin(), BN128_PRIMES50.end());

        StreamConfig scfg{};
        scfg.work_dir = edir; scfg.nthreads = 4; scfg.num_shards = 16;
        scfg.stripe_cols = 16; scfg.comb_bits = 10; scfg.use_direct = false; scfg.quiet = true;

        const uint32_t m0 = 2u;
        const SolveCCResult e1 = run_streaming_campaign(ctx, modr, pr, primes, g, z, m0, 1u, false, scfg);
        CHECK(!e1.found && e1.tiles_evaluated == 1u, "streaming phase 1 stopped at 1 tile");
        const SolveCCResult e2 = run_streaming_campaign(ctx, modr, pr, primes, g, z, m0, 2u, true, scfg);
        CHECK(e2.tiles_evaluated == 3u, "streaming --resume ran tiles 1 and 2 (total 3)");

        struct stat stbuf{};
        const std::string tdir = edir + "/tiles_gcs87";
        CHECK(::stat(gcs_tile_subdir(tdir, 0u).c_str(), &stbuf) == 0, "frozen tile 0 exists on disk");
        CHECK(::stat(gcs_tile_subdir(tdir, 1u).c_str(), &stbuf) == 0, "frozen tile 1 exists on disk");
        CHECK(::stat(gcs_tile_subdir(tdir, 2u).c_str(), &stbuf) != 0, "evicted tile 2 NOT persisted on disk");

        // Verify load_fp12_target_file inline comments + subgroup/range validation
        const std::string tf_good = edir + "/target_good.hex";
        const std::string tf_bad = edir + "/target_bad.hex";
        auto write_hex_file = [&](const std::string& p, const Fp12& a, const Fp12& b, bool corrupt_limbp) {
            FILE* fp = std::fopen(p.c_str(), "w");
            if (!fp) return;
            for (int which = 0; which < 2; ++which) {
                const Fp12& el = (which == 0) ? a : b;
                for (int k = 0; k < 6; ++k) {
                    const U128 c0 = ctx.fp.from_mont(el.c[k].c0);
                    const U128 c1 = ctx.fp.from_mont(el.c[k].c1);
                    const U128 v0 = (corrupt_limbp && which == 0 && k == 0) ? ctx.fp.m : c0;
                    std::fprintf(fp, "%016llx%016llx#inline\n",
                                 static_cast<unsigned long long>(v0.hi), static_cast<unsigned long long>(v0.lo));
                    std::fprintf(fp, "%016llx%016llx\n",
                                 static_cast<unsigned long long>(c1.hi), static_cast<unsigned long long>(c1.lo));
                }
            }
            std::fclose(fp);
        };
        write_hex_file(tf_good, g, z, false);
        write_hex_file(tf_bad, g, z, true);
        Fp12 lg{}, lz{};
        CHECK(load_fp12_target_file(tf_good, ctx, modr, lg, lz) && lg == g && lz == z,
              "load_fp12_target_file parses inline #comment and verifies G_T");
        CHECK(!load_fp12_target_file(tf_bad, ctx, modr, lg, lz),
              "load_fp12_target_file rejects limb >= p");

        // Cleanup
        ::unlink(tf_good.c_str());
        ::unlink(tf_bad.c_str());
        for (uint32_t t_i = 0; t_i < 2u; ++t_i) {
            for (uint32_t sh = 0; sh < scfg.num_shards; ++sh) ::unlink(gcs_shard_path(tdir, t_i, sh).c_str());
            ::rmdir(gcs_tile_subdir(tdir, t_i).c_str());
        }
        ::unlink((edir + "/campaign_state.json").c_str());
        ::rmdir((edir + "/scratch/stage").c_str());
        ::rmdir((edir + "/scratch").c_str());
        ::rmdir(tdir.c_str());
        ::rmdir(edir.c_str());
        printf("  [ok] Freeze-and-Stream eviction (m0=2, 3 tiles), --resume, & target validator exact!\n");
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
    if (argc < 2 || std::strcmp(argv[1], "selftest") == 0) return cmd_selftest();
    if (std::strcmp(argv[1], "bench") == 0) return cmd_bench();
    if (std::strcmp(argv[1], "plan") == 0) { print_bn128_plan(); return 0; }
    if (std::strcmp(argv[1], "io_bench") == 0) {
        const std::string dir = argc >= 3 ? argv[2] : "/tmp";
        uint64_t mb = 512ULL;
        if (argc >= 4) parse_u64_strict(argv[3], "io_bench MB", mb);
        return run_io_bench(dir, static_cast<size_t>(mb), 4ULL) ? 0 : 1;
    }
    if (std::strcmp(argv[1], "run") == 0) {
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
        CampaignOptions opt{};
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            auto next = [&]() -> const char* {
                if (i + 1 >= argc) { fprintf(stderr, "Missing value for %s\n", arg.c_str()); std::exit(1); }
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
            else if (arg == "--stripe-cols") { uint64_t v = 0; parse_u64_strict(next(), "--stripe-cols", v); opt.stripe_cols = v; }
            else if (arg == "--comb-bits") opt.comb_bits = parse_int_strict(next(), "--comb-bits");
            else if (arg == "--resume") opt.resume = true;
            else if (arg == "--dry-run") opt.dry_run = true;
            else if (arg == "--quiet") opt.quiet = true;
            else { fprintf(stderr, "Unknown flag: %s\n", arg.c_str()); return 1; }
        }
        return cmd_run(opt);
    }
    fprintf(stderr, "Usage: %s [selftest | bench | plan | io_bench [dir] [MB] | run [opts]]\n", argv[0]);
    return 1;
}
