#include "bn128_field.hpp"
#include "frob_bsgs128.hpp"
#include "gcs_external.hpp"
#include "orbit_bn128.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace bn128;

static int g_fails = 0;
#define CHECK(cond, msg) do {                                                                 \
    if (!(cond)) { fprintf(stderr, "FAIL [%d]: %s\n", __LINE__, msg); ++g_fails; }            \
} while (0)

int main() {
    printf("bn-128 Gate 1 end-to-end host test suite:\n");
    Curve128 c = make_bn128_params();

    // 1. Field & Frobenius sanity checks
    {
        Fp one_m = fp_one_mont(c);
        CHECK(fp_eq(fp_from_mont(c, one_m), fp_one_canon()), "fp one roundtrip");
        Fp a = fp_to_mont(c, Fp{{0xdeadbeefcafebabeULL, 0x123456789abcdef0ULL}});
        Fp ainv = fp_inv(c, a);
        CHECK(fp_eq(fp_mul(c, a, ainv), one_m), "fp inverse");
        Fr fr_a = Fr{{0xabcdef0123456789ULL, 0x0f0e0d0c0b0a0908ULL}};
        CHECK(fr_eq(fr_mul_canon(c, fr_a, fr_inv_canon(c, fr_a)), fr_one_canon()), "fr inverse");

        // Derive real bn-128 G_T generator and verify exact order r AND frobenius == x^p!
        Fp12 g = bn128_gt_generator(c, 1ULL);
        CHECK(!fp12_is_one(c, g), "g != 1");
        Fp12 gr = fp12_pow_u128(c, g, c.r.m);
        CHECK(fp12_is_one(c, gr), "g^r == 1 in G_T");
        Fp12 gp_frob = fp12_frobenius_1(c, g);
        Fp12 gp_pow = fp12_pow_u128(c, g, c.p.m);
        CHECK(fp12_eq(gp_frob, gp_pow), "fp12_frobenius_1(g) == g^p");
        // Verify g in T_12 (cyclotomic: g^{p^6} == conj(g) == g^{-1})
        CHECK(fp12_eq(fp12_mul(c, g, fp12_conj(c, g)), fp12_one(c)), "g * conj(g) == 1 (T_12)");
        printf("  [ok] fp/fr/Fp12/Frobenius/G_T order-r verified\n");

        // 2. Verify torus12_orbit_leaf against direct trace expansion sum_{t=0}^{11} nu^{p^t} * omega^{i*p^t}
        Fr om_e = Fr{{123456789ULL, 42ULL}};
        Fr nu_e = Fr{{987654321ULL, 77ULL}};
        Fp12 omega = fp12_pow_fr(c, g, om_e);
        Fp12 nu = fp12_pow_fr(c, g, nu_e);
        Fp n_leaf[12], dt_leaf[12];
        torus12_orbit_leaf(c, omega, nu, n_leaf, dt_leaf);
        OrbitNode leaf_node{Poly(n_leaf, n_leaf + 12), Poly(dt_leaf, dt_leaf + 12)};
        Poly ser = expand_rational_series(c, leaf_node, 16, poly_mul_schoolbook);
        for (int i = 0; i < 16; ++i) {
            // Direct trace in F_{p^12}: sum_{t=0}^{11} (nu * omega^i)^{p^t}
            Fp12 term = fp12_mul(c, nu, fp12_pow_fr(c, omega, Fr{{static_cast<uint64_t>(i), 0ULL}}));
            Fp12 sum = term;
            Fp12 cur = term;
            for (int t = 1; t < 12; ++t) {
                cur = fp12_frobenius_1(c, cur);
                sum = fp12_mul(c, fp12_one(c), Fp12{
                    Fp6{fp2_add(c, sum.c0.c0, cur.c0.c0), fp2_add(c, sum.c0.c1, cur.c0.c1), fp2_add(c, sum.c0.c2, cur.c0.c2)},
                    Fp6{fp2_add(c, sum.c1.c0, cur.c1.c0), fp2_add(c, sum.c1.c1, cur.c1.c1), fp2_add(c, sum.c1.c2, cur.c1.c2)}});
            }
            // Must descend cleanly to F_p (all 11 higher coords == 0)!
            auto arr = fp12_to_array(fp12_from_mont(c, sum));
            bool higher_zero = true;
            for (int k = 1; k < 12; ++k) if (!fp_is_zero(arr[k])) higher_zero = false;
            CHECK(higher_zero, "direct Frobenius trace lies in F_p");
            CHECK(fp_eq(ser[i], arr[0]), "torus12_orbit_leaf matches direct F_{p^12} trace");
        }
        printf("  [ok] torus12_orbit_leaf matches direct F_{p^12} trace (16/16 terms)\n");

        // 3. StreamingGcsDupSet disk shard compression + k-way merge + DP filter test
        {
            const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "bn128_stream_gcs_test";
            std::filesystem::remove_all(tmp);
            constexpr uint64_t M = 1ULL << 18; // 262,144 items across 8 shards
            const uint32_t eff = choose_eff_bits(M, 2048);
            StreamingGcsDupSet sg(tmp, eff, /*dp_bits=*/0, /*shard_limit=*/32768, 4096);
            std::unordered_map<uint64_t, uint32_t> cnt;
            for (uint64_t i = 0; i < M; ++i) {
                uint64_t h = (i == 200000ULL) ? mix64(777ULL) :
                             (i == 150000ULL || i == 250000ULL) ? mix64(13ULL) : mix64(i);
                ++cnt[h & ((1ULL << eff) - 1ULL)];
                sg.pass1_insert(h);
            }
            StreamingGcsStats st = sg.finalize_pass1();
            std::unordered_set<uint64_t> truth;
            for (const auto& kv : cnt) if (kv.second >= 2) truth.insert(kv.first);
            CHECK(st.shard_count == 8, "8 shards written and merged");
            CHECK(st.dup_keys == truth.size(), "streaming DupSet count matches exact truth");
            CHECK(sg.is_candidate(mix64(777ULL)), "streaming 2-way collision recalled");
            CHECK(sg.is_candidate(mix64(13ULL)), "streaming 3-way collision recalled");
            CHECK(st.bits_per_entry < st.shannon_bits + 1.0, "streaming compacted GCS within 1.0 b/e of global Shannon");
            printf("  [ok] StreamingGcsDupSet (8 shards): compacted=%.2f b/e (Shannon %.2f, gap +%.2f b), shard_raw=%.2f b/e, dup_keys=%llu, peak_disk=%.2f MiB, dupset_ram=%.2f KiB\n",
                   st.bits_per_entry, st.shannon_bits, st.bits_per_entry - st.shannon_bits,
                   st.shard_bits_per_entry,
                   static_cast<unsigned long long>(st.dup_keys),
                   static_cast<double>(st.peak_disk_bytes) / (1024.0 * 1024.0),
                   static_cast<double>(st.dupset_ram_bytes) / 1024.0);
            std::filesystem::remove_all(tmp);
        }

        // 3b. Regression test for CompactDupSet::grow() (count must stay exact across resizes!)
        {
            CompactDupSet cds(16);
            constexpr uint64_t N_KEYS = 10000ULL;
            for (uint64_t i = 0; i < N_KEYS; ++i) cds.insert(i);
            cds.insert(~0ULL); // EMPTY sentinel key
            cds.insert(42ULL); // duplicate insert
            CHECK(cds.size() == N_KEYS + 1ULL, "CompactDupSet::size() exact across multiple grows");
            CHECK(cds.count == N_KEYS, "CompactDupSet::count exact across multiple grows");
            bool all_ok = cds.contains(~0ULL);
            for (uint64_t i = 0; all_ok && i < N_KEYS; ++i) if (!cds.contains(i)) all_ok = false;
            CHECK(all_ok && !cds.contains(N_KEYS + 7ULL), "CompactDupSet lookup exact after grows");
            printf("  [ok] CompactDupSet grow regression (10,001 keys from cap=16, %zu slots)\n", cds.slots.size());
        }

        // 4. REAL bn-128 end-to-end planted-x G_T DLP solve (d = 60 and d = 120!)
        for (uint64_t d : {60ULL, 120ULL}) {
            Fr om = bn128_omega_for_d(c, d);
            CHECK(fr_eq(fr_pow_u64_canon(c, om, d), fr_one_canon()), "omega_H^d == 1");
            // Plant x = h * (gamma + j_star*delta) - (alpha + i_star*beta) mod r
            const size_t i_star = 17, j_star = 29;
            const Fr alpha = Fr{{111111ULL, 1ULL}};
            const Fr beta = Fr{{222222ULL, 3ULL}};
            const Fr gamma = Fr{{333333ULL, 5ULL}};
            const Fr delta = Fr{{444444ULL, 7ULL}};
            const Fr h_true = fr_pow_u64_canon(c, om, 37ULL % d);
            const Fr rhs = fr_add_canon(c, gamma, fr_mul_canon(c, Fr{{j_star, 0ULL}}, delta));
            const Fr lhs_s = fr_add_canon(c, alpha, fr_mul_canon(c, Fr{{i_star, 0ULL}}, beta));
            const Fr x_true = fr_sub_canon(c, fr_mul_canon(c, h_true, rhs), lhs_s);
            const Fp12 z = fp12_pow_fr(c, g, x_true);

            OrbitSolveConfig128 cfg{};
            cfg.d = d;
            cfg.omega_H = om;
            cfg.M_A = 48;
            cfg.M_B = 48;
            cfg.alpha = alpha;
            cfg.beta = beta;
            cfg.gamma = gamma;
            cfg.delta = delta;
            cfg.dp_bits = 0;
            cfg.work_dir = std::filesystem::temp_directory_path() / ("bn128_e2e_d" + std::to_string(d));
            std::filesystem::remove_all(cfg.work_dir);

            OrbitSolveResult128 res = solve_gt_dlp_bn128(c, g, z, cfg);
            std::filesystem::remove_all(cfg.work_dir);
            CHECK(res.found && fr_eq(res.x, x_true), "real bn-128 E2E planted-x solve recovered exact x");
            CHECK(fp12_eq(fp12_pow_fr(c, g, res.x), z), "verified g^x == z");
            printf("  [ok] REAL bn-128 E2E DLP solve d=%llu (M_A=M_B=48): EXACT x recovered (cands=%llu, fps=%llu)\n",
                   static_cast<unsigned long long>(d),
                   static_cast<unsigned long long>(res.candidates_checked),
                   static_cast<unsigned long long>(res.false_positives));
        }
    }

    if (g_fails != 0) return 1;
    printf("ALL BN-128 GATE 1 HOST E2E TESTS PASSED\n");
    return 0;
}
