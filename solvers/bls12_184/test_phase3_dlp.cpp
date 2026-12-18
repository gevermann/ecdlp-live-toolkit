#include "fp184.hpp"
#include "pairing184.hpp"
#include "ntt62.hpp"
#include "poly_crt.hpp"
#include "frob_bsgs.hpp"
#include "orbit_solver.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/resource.h>
#include <vector>

using namespace bls12_184;

namespace {

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);       \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

double current_peak_rss_gib() {
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
#ifdef __APPLE__
    return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0 * 1024.0);
#else
    return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
#endif
}

void print_stats(const char* label, const OrbitSolveResult& res) {
    std::printf(
        "  [%s] total=%.3fs (treeA=%.3fs invA=%.3fs streamA=%.3fs | "
        "treeB=%.3fs invB=%.3fs streamB=%.3fs | match=%.3fs bsgs=%.3fs) "
        "checked=%llu fp=%llu peak_rss=%.3f GiB\n",
        label,
        res.stats.total_sec,
        res.stats.tree_a_sec,
        res.stats.inv_a_sec,
        res.stats.stream_a_sec,
        res.stats.tree_b_sec,
        res.stats.inv_b_sec,
        res.stats.stream_b_sec,
        res.stats.match_sec,
        res.stats.bsgs_sec,
        static_cast<unsigned long long>(res.stats.candidates_checked),
        static_cast<unsigned long long>(res.stats.false_positives),
        current_peak_rss_gib());
    std::fflush(stdout);
}

// Sanity test for edge cases: z == 1, b_j == 0 skip, and false-positive C_lim loop
void test_solver_edge_cases(unsigned threads) {
    const CurveParams& toy = bls12_toy_params();
    const uint64_t d = 60ULL;
    const Fr omega_H = find_subgroup_generator(toy, d, {2ULL, 3ULL, 5ULL});
    const Fp12 g = optimal_ate_pairing(toy, toy.G, toy.Q);

    // 1. Identity z == 1 (Q = O)
    {
        OrbitSolverConfig cfg{};
        cfg.d = d;
        cfg.omega_H = omega_H;
        cfg.M_A = 16;
        cfg.M_B = 16;
        cfg.threads = threads;
        OrbitSolveResult res = solve_ec_dlp(toy, toy.G, g1_infinity(), cfg);
        CHECK(res.found);
        CHECK(fr_is_zero(res.x));
    }

    // 2. b_j == 0 skip: plant witness at j* = 1 while b_0 = 0 (gamma = 0)
    {
        detail::OrbitRng rng(0x1122334455ULL);
        const Fr x = rng.next_fr_nonzero(toy.r);
        const G1Point Q = g1_mul(toy, toy.G, x);
        const Fp12 z = optimal_ate_pairing(toy, Q, toy.Q);

        const Fr beta = rng.next_fr_nonzero(toy.r);
        const Fr delta = rng.next_fr_nonzero(toy.r);
        const Fr gamma = fr_zero();  // forces b_0 = 0!
        const size_t i_star = 3;
        const size_t j_star = 5;     // b_{j_star} = 5 * delta != 0
        const Fr h_star = fr_pow_u64_canon(toy, omega_H, 17ULL);
        const Fr b_jstar = fr_add(toy, gamma, fr_mul_canon(toy, fr_from_u64(toy, j_star), delta));
        CHECK(!fr_is_zero(b_jstar));
        const Fr rhs = fr_mul_canon(toy, h_star, b_jstar);
        const Fr alpha = fr_sub(
            toy, rhs, fr_add(toy, x, fr_mul_canon(toy, fr_from_u64(toy, i_star), beta)));

        OrbitSolverConfig cfg{};
        cfg.d = d;
        cfg.omega_H = omega_H;
        cfg.M_A = 16;
        cfg.M_B = 16;
        cfg.L = 1;
        cfg.threads = threads;
        cfg.has_fixed_params = true;
        cfg.fixed_alpha = alpha;
        cfg.fixed_beta = beta;
        cfg.fixed_gamma = gamma;
        cfg.fixed_delta = delta;
        cfg.fixed_u = {rng.next_fr_nonzero(toy.r)};
        cfg.fixed_w_mont = {fp_to_mont(toy, rng.next_fp_nonzero_canon(toy.p))};

        OrbitSolveResult res = solve_ec_dlp(toy, toy.G, Q, cfg);
        CHECK(res.found);
        CHECK(fr_eq(res.x, x));
        CHECK(fp12_eq(fp12_pow_fr(toy, g, res.x), z));
    }

    std::printf("[PASS] Orbit solver edge cases (z == 1, b_j == 0 skip)\n");
    std::fflush(stdout);
}

// Test 1: Unplanted cold solve on toy 46-bit BLS12 curve (u = 2500)
void test_toy_cold_solve(unsigned threads) {
    const CurveParams& toy = bls12_toy_params();
    const uint64_t d = 35700ULL;
    const Fr omega_H = find_subgroup_generator(toy, d, {2ULL, 3ULL, 5ULL, 7ULL, 17ULL});
    const size_t M = 31382;

    const Fp12 g = optimal_ate_pairing(toy, toy.G, toy.Q);
    detail::OrbitRng key_rng(0x70946b1512ULL);

    for (size_t L : {size_t(1), size_t(8)}) {
        const Fr x = key_rng.next_fr_nonzero(toy.r);
        const G1Point Q = g1_mul(toy, toy.G, x);
        const Fp12 z = optimal_ate_pairing(toy, Q, toy.Q);
        CHECK(fp12_eq(fp12_pow_fr(toy, g, x), z));

        OrbitSolveResult res{};
        uint64_t attempt = 0;
        const uint64_t max_attempts = 16;
        for (; attempt < max_attempts; ++attempt) {
            OrbitSolverConfig cfg{};
            cfg.d = d;
            cfg.omega_H = omega_H;
            cfg.M_A = M;
            cfg.M_B = M;
            cfg.L = L;
            cfg.C_lim = 1000;
            cfg.threads = threads;
            cfg.seed = 0x9e3779b97f4a7c15ULL ^ (attempt * 0xbf58476d1ce4e5b9ULL) ^ (L << 40);

            res = solve_ec_dlp(toy, toy.G, Q, cfg);
            if (res.found) break;
        }

        CHECK(res.found);
        CHECK(fr_eq(res.x, x));
        CHECK(g1_eq(toy, g1_mul(toy, toy.G, res.x), Q));
        CHECK(fp12_eq(fp12_pow_fr(toy, g, res.x), z));

        std::printf("[PASS] Cold unplanted solve on bls12_toy (46-bit r, d=%llu, M=%zu, L=%zu, attempts=%llu)\n",
                    static_cast<unsigned long long>(d), M, L,
                    static_cast<unsigned long long>(attempt + 1));
        print_stats("bls12_toy", res);
    }
}

// Test 2: Planted small-distance collision solve on bls12-184
void test_bls12_184_planted(
    uint64_t d,
    const std::vector<uint64_t>& prime_factors,
    size_t M_A,
    size_t M_B,
    unsigned threads,
    uint64_t seed,
    const char* label) {
    const CurveParams& c184 = bls12_184_params();
    const Fr omega_H = find_subgroup_generator(c184, d, prime_factors);

    detail::OrbitRng rng(seed);

    // Random full 124-bit secret x in F_r^\times
    Fr x{};
    while (true) {
        x = rng.next_fr_nonzero(c184.r);
        if (x.v[1] != 0ULL) break;
    }

    const G1Point Q = g1_mul(c184, c184.G, x);
    const Fp12 g = optimal_ate_pairing(c184, c184.G, c184.Q);
    const Fp12 z = optimal_ate_pairing(c184, Q, c184.Q);
    CHECK(fp12_eq(fp12_pow_fr(c184, g, x), z));

    // Plant collision: alpha = h* * (gamma + j* * delta) - x - i* * beta mod r
    const Fr beta = rng.next_fr_nonzero(c184.r);
    const Fr delta = rng.next_fr_nonzero(c184.r);
    const Fr gamma = rng.next_fr_canon(c184.r);

    const uint64_t i_star = rng.next_u64() % static_cast<uint64_t>(M_A);
    uint64_t j_star = 0;
    Fr b_jstar{};
    while (true) {
        j_star = rng.next_u64() % static_cast<uint64_t>(M_B);
        b_jstar = fr_add(c184, gamma, fr_mul_canon(c184, fr_from_u64(c184, j_star), delta));
        if (!fr_is_zero(b_jstar)) break;
    }

    const uint64_t k_star = rng.next_u64() % d;
    const Fr h_star = fr_pow_u64_canon(c184, omega_H, k_star);
    const Fr rhs = fr_mul_canon(c184, h_star, b_jstar);
    const Fr i_beta = fr_mul_canon(c184, fr_from_u64(c184, i_star), beta);
    const Fr alpha = fr_sub(c184, rhs, fr_add(c184, x, i_beta));

    OrbitSolverConfig cfg{};
    cfg.d = d;
    cfg.omega_H = omega_H;
    cfg.M_A = M_A;
    cfg.M_B = M_B;
    cfg.L = 1;
    cfg.C_lim = 1000;
    cfg.threads = threads;
    cfg.verbose = (d >= 16000000ULL);
    cfg.has_fixed_params = true;
    cfg.fixed_alpha = alpha;
    cfg.fixed_beta = beta;
    cfg.fixed_gamma = gamma;
    cfg.fixed_delta = delta;
    cfg.fixed_u = {rng.next_fr_nonzero(c184.r)};
    cfg.fixed_w_mont = {fp_to_mont(c184, rng.next_fp_nonzero_canon(c184.p))};

    std::printf("Running bls12-184 planted DLP (%s): d=%llu, M_A=%zu, M_B=%zu, threads=%u...\n",
                label, static_cast<unsigned long long>(d), M_A, M_B,
                detail::resolve_threads(threads));
    std::fflush(stdout);

    OrbitSolveResult res = solve_ec_dlp(c184, c184.G, Q, cfg);
    if (!res.found) {
        std::fprintf(stderr, "Solve failed (%s): %s\n", label, res.failure_reason.c_str());
    }
    CHECK(res.found);
    CHECK(fr_eq(res.x, x));
    CHECK(g1_eq(c184, g1_mul(c184, c184.G, res.x), Q));
    CHECK(fp12_eq(fp12_pow_fr(c184, g, res.x), z));

    std::printf("[PASS] bls12-184 planted DLP (%s) recovered exact 124-bit x = %s\n",
                label, fr_to_hex(res.x).c_str());
    print_stats(label, res);
}

void print_usage(const char* argv0) {
    std::printf(
        "Usage: %s [--d-pow 20|24|28|all] [--quick] [--threads <T>]\n",
        argv0);
}

}  // namespace

int main(int argc, char** argv) {
    std::string d_pow = "all";
    bool quick = false;
    unsigned threads = 0;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--d-pow") == 0 && i + 1 < argc) {
            d_pow = argv[++i];
        } else if (std::strcmp(argv[i], "--quick") == 0) {
            quick = true;
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = static_cast<unsigned>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (quick) {
        d_pow = "20";
    }

    if (d_pow != "20" && d_pow != "24" && d_pow != "28" && d_pow != "all") {
        std::fprintf(stderr, "Invalid --d-pow value: %s (expected 20|24|28|all)\n", d_pow.c_str());
        return 1;
    }

    test_solver_edge_cases(threads);

    if (quick || d_pow == "all") {
        test_toy_cold_solve(threads);
    }

    if (d_pow == "20" || d_pow == "all") {
        // Single-block M = 4096 at d = 969,252 (B = 2^20)
        test_bls12_184_planted(
            969252ULL, {2ULL, 3ULL, 37ULL, 59ULL},
            4096, 4096, threads, 0x2026121720ULL, "d~2^20 single-block");

        // Multi-block prop:cyclic + prop:palindrome at M = 2^21 + 137 > 2*B
        test_bls12_184_planted(
            969252ULL, {2ULL, 3ULL, 37ULL, 59ULL},
            (size_t(1) << 21) + 137, (size_t(1) << 21) + 137,
            threads, 0x2026121721ULL, "d~2^20 multi-block");
    }

    if (d_pow == "24" || d_pow == "all") {
        test_bls12_184_planted(
            16629936ULL, {2ULL, 3ULL, 67ULL, 5171ULL},
            4096, 4096, threads, 0x2026121724ULL, "d~2^24");
    }

    if (d_pow == "28" || d_pow == "all") {
        test_bls12_184_planted(
            267762768ULL, {2ULL, 3ULL, 7ULL, 13ULL, 59ULL, 1039ULL},
            4096, 4096, threads, 0x2026121728ULL, "d~2^28");
    }

    std::printf("ALL PHASE 3 DLP TESTS PASSED! (peak_rss=%.3f GiB)\n", current_peak_rss_gib());
    return 0;
}
