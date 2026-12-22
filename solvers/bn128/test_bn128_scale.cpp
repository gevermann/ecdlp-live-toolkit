// Gate 3 Prep: larger-d bn-128 correctness (prop:cyclic multi-block streaming)
// + FastBucketGcs real NVMe throughput / disk-size benchmark!
//
// Usage:
//   ./test_bn128_scale                        (runs correctness + M=2^21 GCS NVMe test)
//   ./test_bn128_scale bench-gcs [logM] [dir] (benchmarks real NVMe FastBucketGcs!)
#include "bn128_field.hpp"
#include "frob_bsgs128.hpp"
#include "gcs_fast.hpp"
#include "orbit_bn128.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace bn128;

static int g_fails = 0;
#define CHECK(cond, msg) do {                                                                 \
    if (!(cond)) { fprintf(stderr, "FAIL [%d]: %s\n", __LINE__, msg); ++g_fails; }            \
} while (0)

// Multi-block cyclic rational series streaming (models prop:cyclic block advance):
//   Given N(X) / D(X) with D(X) = 1 + X*D_tilde(X) (deg D <= d_deg),
//   evaluates M_total terms in blocks of size B using the recurrence state
//     A(X) / D(X) -> block output s[0..B-1] = (A * I) mod X^B,
//     advance numerator: A_next(X) = (A(X) - s(X) * D(X)) >> B.
//   Notice A_next has degree < deg(D) ALWAYS, so memory is O(d) regardless of M_total!
static Poly stream_series_blocks(const Curve128& c, const OrbitNode& tree,
                                 size_t B, size_t M_total, const PolyMulFn& pmul) {
    if (M_total == 0) return {};
    Poly D = poly_full_denom(tree.D_tilde);
    Poly I = poly_inv_mod_xk(c, D, B, pmul);
    Poly A = tree.N;
    Poly out;
    out.reserve(M_total);

    while (out.size() < M_total) {
        const size_t take = std::min(B, M_total - out.size());
        Poly A_trunc(A.begin(), A.begin() + static_cast<std::ptrdiff_t>(std::min(A.size(), B)));
        Poly S = pmul(c, A_trunc, I);
        S.resize(B, fp_zero());
        for (size_t i = 0; i < take; ++i) out.push_back(S[i]);
        if (out.size() >= M_total) break;

        // Advance state: A_next = (A - S * D) / X^B (exact division: low B terms cancel!)
        Poly SD = pmul(c, S, D);
        const size_t max_len = std::max(A.size(), SD.size());
        if (max_len <= B) {
            A.clear();
        } else {
            Poly A_next(max_len - B, fp_zero());
            for (size_t i = B; i < max_len; ++i) {
                Fp ai = (i < A.size()) ? A[i] : fp_zero();
                Fp sdi = (i < SD.size()) ? SD[i] : fp_zero();
                A_next[i - B] = fp_sub(c, ai, sdi);
            }
            while (!A_next.empty() && fp_is_zero(A_next.back())) A_next.pop_back();
            A = std::move(A_next);
        }
    }
    return out;
}

static int cmd_bench_gcs(int logM, const std::filesystem::path& dir) {
    const uint64_t M = 1ULL << logM;
    const uint32_t eff = choose_eff_bits(M, std::max<uint64_t>(16ULL, M / 256ULL));
    const uint32_t bkt = (logM >= 24) ? 10u : 8u;
    const size_t batch_sz = std::min<size_t>(M, 1u << 22); // flush every 4M items

    printf("FastBucketGcs NVMe benchmark: M=2^%d (%llu items), eff=%ub, bkt=%ub, dir=%s\n",
           logM, static_cast<unsigned long long>(M), eff, bkt, dir.c_str());

    std::filesystem::remove_all(dir);
    FastBucketGcs gcs(dir, bkt, eff, /*dp_bits=*/0, /*threads=*/0, /*dup_cap_hint=*/static_cast<size_t>(M / 200));

    std::vector<uint64_t> batch(batch_sz);
    uint64_t done = 0;
    while (done < M) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(batch_sz, M - done));
        for (size_t i = 0; i < n; ++i) batch[i] = mix64(done + i);
        gcs.pass1_add_batch(batch.data(), n);
        done += n;
    }
    FastGcsStats st = gcs.finalize_pass1();
    printf("  pass1=%.2fs compact=%.2fs | rate=%.1f M/s | nvme_write=%.1f MB/s\n",
           st.pass1_sec, st.compact_sec, st.throughput_m_s, st.nvme_write_mb_s);
    printf("  peak_disk=%.2f MiB (%.2f b/e) | final_disk=%.2f MiB (%.2f b/e vs Shannon %.2f, gap +%.2f b) | dups=%llu\n",
           static_cast<double>(st.peak_disk_bytes) / (1024.0 * 1024.0), st.peak_bits_per_entry,
           static_cast<double>(st.final_disk_bytes) / (1024.0 * 1024.0), st.bits_per_entry,
           st.shannon_bits, st.bits_per_entry - st.shannon_bits,
           static_cast<unsigned long long>(st.dup_keys));
    std::filesystem::remove_all(dir);
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "bench-gcs") == 0) {
        const int logM = (argc >= 3) ? std::stoi(argv[2]) : 23;
        const std::filesystem::path dir = (argc >= 4) ? std::filesystem::path(argv[3])
                                                      : (std::filesystem::temp_directory_path() / "bn128_fast_gcs_bench");
        return cmd_bench_gcs(logM, dir);
    }

    printf("bn-128 Gate 3 prep scale & streaming test suite:\n");
    Curve128 c = make_bn128_params();
    Fp12 g = bn128_gt_generator(c, 1ULL);

    // 1. Multi-block cyclic streaming matches direct expansion & direct F_{p^12} trace!
    {
        const uint64_t d = 120ULL;
        const size_t B = 64;
        const size_t M = 320; // 5 blocks!
        Fr om = bn128_omega_for_d(c, d);
        Fr a0 = Fr{{55555ULL, 2ULL}};
        Fr beta = Fr{{77777ULL, 3ULL}};
        Fp12 g_beta = fp12_pow_fr(c, g, beta);
        Fp12 g_a0 = fp12_pow_fr(c, g, a0);
        auto leaf_gen = [&](size_t idx, Fp n_out[12], Fp dt_out[12]) {
            Fr h = fr_pow_u64_canon(c, om, static_cast<uint64_t>(idx));
            torus12_orbit_leaf(c, fp12_pow_fr(c, g_beta, h), fp12_pow_fr(c, g_a0, h), n_out, dt_out);
        };
        OrbitNode tree = build_orbit_tree(c, 0, static_cast<size_t>(d / 12ULL), leaf_gen, poly_mul_schoolbook);
        Poly ref = expand_rational_series(c, tree, M, poly_mul_schoolbook);
        Poly streamed = stream_series_blocks(c, tree, B, M, poly_mul_schoolbook);
        bool ok = (ref.size() == streamed.size());
        for (size_t i = 0; ok && i < M; ++i) if (!fp_eq(ref[i], streamed[i])) ok = false;
        CHECK(ok, "stream_series_blocks (5 blocks, B=64 < d) matches exact expansion");
        printf("  [ok] prop:cyclic 5-block streaming (d=%llu, B=%zu, M=%zu) bit-exact!\n",
               static_cast<unsigned long long>(d), B, M);
    }

    // 2. Larger-d planted-x E2E solve (d = 360? Check: 360 = 12*30; check if 360 | r-1 -> no, 2^6*3*5*23 = 12*2*2*2*2*5*23; use d = 240 and d = 360? 480 = 12*40 | r-1!)
    for (uint64_t d : {240ULL, 480ULL}) {
        Fr om = bn128_omega_for_d(c, d);
        const size_t i_star = 31, j_star = 44;
        const Fr alpha = Fr{{12345ULL, 11ULL}};
        const Fr beta = Fr{{67890ULL, 13ULL}};
        const Fr gamma = Fr{{24680ULL, 17ULL}};
        const Fr delta = Fr{{13579ULL, 19ULL}};
        const Fr h_true = fr_pow_u64_canon(c, om, 197ULL % d);
        const Fr rhs = fr_add_canon(c, gamma, fr_mul_canon(c, Fr{{j_star, 0ULL}}, delta));
        const Fr lhs_s = fr_add_canon(c, alpha, fr_mul_canon(c, Fr{{i_star, 0ULL}}, beta));
        const Fr x_true = fr_sub_canon(c, fr_mul_canon(c, h_true, rhs), lhs_s);
        const Fp12 z = fp12_pow_fr(c, g, x_true);

        OrbitSolveConfig128 cfg{};
        cfg.d = d;
        cfg.omega_H = om;
        cfg.M_A = 64;
        cfg.M_B = 64;
        cfg.alpha = alpha;
        cfg.beta = beta;
        cfg.gamma = gamma;
        cfg.delta = delta;
        cfg.work_dir = std::filesystem::temp_directory_path() / ("bn128_scale_d" + std::to_string(d));
        std::filesystem::remove_all(cfg.work_dir);
        OrbitSolveResult128 res = solve_gt_dlp_bn128(c, g, z, cfg);
        std::filesystem::remove_all(cfg.work_dir);
        CHECK(res.found && fr_eq(res.x, x_true), "larger-d bn-128 E2E planted-x solve exact");
        printf("  [ok] REAL bn-128 E2E DLP solve d=%llu (M_A=M_B=64): exact x recovered!\n",
               static_cast<unsigned long long>(d));
    }

    // 3. FastBucketGcs multi-run real NVMe correctness + global Shannon test!
    {
        const std::filesystem::path dir = std::filesystem::temp_directory_path() / "bn128_fast_gcs_test";
        std::filesystem::remove_all(dir);
        constexpr uint64_t M = 1ULL << 20; // 1,048,576 across 4 runs of 256K -> 256 real NVMe bucket files!
        const uint32_t eff = choose_eff_bits(M, 4096);
        FastBucketGcs gcs(dir, /*bucket_bits=*/8, eff, /*dp_bits=*/0, /*threads=*/0, 8192);
        std::unordered_map<uint64_t, uint32_t> cnt;
        cnt.reserve(M);
        std::vector<uint64_t> batch(1u << 18);
        for (uint64_t off = 0; off < M; off += batch.size()) {
            for (size_t i = 0; i < batch.size(); ++i) {
                uint64_t idx = off + i;
                uint64_t h = (idx == 900000ULL) ? mix64(42ULL) :
                             (idx == 500000ULL || idx == 950000ULL) ? mix64(777ULL) : mix64(idx);
                batch[i] = h;
                ++cnt[h & ((1ULL << eff) - 1ULL)];
            }
            gcs.pass1_add_batch(batch.data(), batch.size());
        }
        FastGcsStats st = gcs.finalize_pass1();
        std::unordered_set<uint64_t> truth;
        for (const auto& kv : cnt) if (kv.second >= 2) truth.insert(kv.first);
        CHECK(st.dup_keys == truth.size(), "FastBucketGcs dup_keys == exact ground truth");
        CHECK(gcs.is_candidate(mix64(42ULL)) && gcs.is_candidate(mix64(777ULL)), "FastBucketGcs planted 2-way & 3-way recalled");
        CHECK(st.bits_per_entry < st.shannon_bits + 0.5, "FastBucketGcs real NVMe file within +0.5 b/e of global Shannon");
        printf("  [ok] FastBucketGcs (4 runs x 256 NVMe bkts): final=%.2f b/e (Shannon %.2f, gap +%.2f b), peak=%.2f b/e, rate=%.1f M/s, dups=%llu\n",
               st.bits_per_entry, st.shannon_bits, st.bits_per_entry - st.shannon_bits,
               st.peak_bits_per_entry, st.throughput_m_s, static_cast<unsigned long long>(st.dup_keys));
        std::filesystem::remove_all(dir);
    }

    if (g_fails != 0) return 1;
    printf("ALL BN-128 GATE 3 PREP SCALE TESTS PASSED\n");
    return 0;
}
