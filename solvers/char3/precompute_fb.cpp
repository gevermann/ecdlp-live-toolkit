#include "lin_alg.hpp"

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

using namespace char3;

static bool parse_int_arg(const char* s, int min_v, int max_v, int& out) {
    if (!s || !*s) return false;
    char* end = nullptr;
    errno = 0;
    long v = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < min_v || v > max_v) return false;
    out = static_cast<int>(v);
    return true;
}

int main(int argc, char** argv) try {
    std::string out_path = "fb_char3_97.bin";
    int nthreads = 0;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--out") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "ERROR: --out requires a path argument\n");
                return 1;
            }
            out_path = argv[++i];
        } else if (arg == "--threads") {
            if (i + 1 >= argc || !parse_int_arg(argv[i + 1], 0, 256, nthreads)) {
                std::fprintf(stderr, "ERROR: --threads requires an integer in [0, 256]\n");
                return 1;
            }
            ++i;
        } else {
            std::fprintf(stderr, "ERROR: Unknown argument '%s'\n", arg.c_str());
            std::fprintf(stderr, "Usage: %s [--out <path>] [--threads N]\n", argv[0]);
            return 1;
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    Char3_97FrobRep rep;
    Mod151Ctx ctx(rep.n_mod);
    std::printf("[INFO] Initialized Char3_97FrobRep (num_orbits=%u, n_bits=%d) in %.2fs\n",
                rep.num_orbits, rep.n_mod.bit_length(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    // Quick Mod151Ctx self-test (including unreduced inputs!)
    {
        std::mt19937_64 rng(999);
        for (int i = 0; i < 1000; ++i) {
            U320 a, b;
            a.w[0] = rng(); a.w[1] = rng(); a.w[2] = rng() & ((1ULL << 20) - 1);
            b.w[0] = rng(); b.w[1] = rng(); b.w[2] = rng() & ((1ULL << 20) - 1);
            while (a >= rep.n_mod) a = U320::sub(a, rep.n_mod);
            while (b >= rep.n_mod) b = U320::sub(b, rep.n_mod);
            M151 am = ctx.to_mont(a);
            M151 bm = ctx.to_mont(b);
            CHAR3_REQUIRE(ctx.to_u320(ctx.mul(am, bm)) == U320::mul_mod(a, b, rep.n_mod),
                          "Mod151Ctx mul self-test failed");
            // Test unreduced sum of 85 copies of am
            M151 acc = M151::zero();
            for (int k = 0; k < 85; ++k) acc.add_unreduced(am);
            CHAR3_REQUIRE(ctx.to_u320(ctx.mul(acc, bm)) ==
                              U320::mul_mod(U320::mul_mod(a, U320(85), rep.n_mod), b, rep.n_mod),
                          "Mod151Ctx unreduced-sum self-test failed");
            if (!a.is_zero()) {
                CHAR3_REQUIRE(ctx.mul(am, ctx.inv(am)) == ctx.r1, "Mod151Ctx inv self-test failed");
            }
        }
        std::printf("[PASS] Mod151Ctx Montgomery + unreduced-sum arithmetic verified\n");
    }

    // Generate R = num_orbits + 64 distinct non-conjugate relations
    // Pick `a` ONLY from canonical orbit_rep (guaranteed unique Galois orbit per `a`!)
    // so distinct (a, b) pairs NEVER produce Galois-conjugate folded rows!
    const uint32_t target_rels = rep.num_orbits + 64;
    std::vector<Char3_97FrobRep::RawRelation> rels;
    rels.reserve(target_rels);

    auto t_rel0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(0xc0ffee1234567890ULL);
    uint64_t trials = 0;
    // Iterate sequentially through orbit_rep for `a` (2 passes if needed) with distinct random `b`
    std::unordered_set<uint64_t> seen_ab;
    seen_ab.reserve(target_rels * 2);

    while (rels.size() < target_rels) {
        uint32_t a = rep.orbit_rep[rels.size() % rep.num_orbits];
        uint32_t b = static_cast<uint32_t>(rng() % GF3_12::Q);
        uint64_t key = (uint64_t(a) << 20) | b;
        if (!seen_ab.insert(key).second) continue;
        ++trials;
        Char3_97FrobRep::RawRelation rel;
        if (rep.try_relation(a, b, rel)) {
            rels.push_back(rel);
        }
    }
    double rel_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rel0).count();
    std::printf("[PASS] Collected %zu non-conjugate relations in %.1f ms (%llu trials)\n",
                rels.size(), rel_ms, static_cast<unsigned long long>(trials));

    // Build folded CSR/CSC sparse matrix
    auto t_mat0 = std::chrono::steady_clock::now();
    FoldedSparseMatrix mat;
    mat.build_from_relations(rep, rels, ctx, /*pin_col=*/0);
    std::printf("[INFO] Built folded matrix %u x %u (LHS nnz=%zu, RHS nnz=%zu) in %.1f ms\n",
                mat.nrows, mat.ncols, mat.lhs_entries.size(), mat.rhs_entries.size(),
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mat0).count());

    // Solve via multi-threaded Conjugate Gradient over F_n
    auto orbit_logs = ParallelCGSolver::solve(mat, ctx, nthreads);

    FactorBaseTable fb;
    fb.num_orbits = rep.num_orbits;
    fb.n_mod = rep.n_mod;
    fb.orbit_logs = std::move(orbit_logs);

    // Cryptographic verification on 1000 UNSEEN freshly generated relations!
    int unseen_ok = 0;
    int unseen_tested = 0;
    std::mt19937_64 rng_chk(0xdeadbeefcafebabeULL);
    while (unseen_tested < 1000) {
        uint32_t a = static_cast<uint32_t>(rng_chk() % GF3_12::QM1);
        uint32_t b = static_cast<uint32_t>(rng_chk() % GF3_12::Q);
        Char3_97FrobRep::RawRelation rel;
        if (rep.try_relation(a, b, rel)) {
            ++unseen_tested;
            if (fb.verify_relation(rep, rel)) ++unseen_ok;
        }
    }
    if (unseen_ok != unseen_tested) {
        std::fprintf(stderr, "ERROR: Failed unseen relation check (%d / %d)\n", unseen_ok, unseen_tested);
        return 1;
    }
    std::printf("[PASS] Verified %d / %d UNSEEN random relations mod n!\n", unseen_ok, unseen_tested);

    // Also count non-zero orbit logs (must not be trivial all-zero solution!)
    uint32_t nz = 0;
    for (const auto& v : fb.orbit_logs) {
        if (!v.is_zero()) ++nz;
    }
    std::printf("[INFO] Non-zero orbit logs: %u / %u\n", nz, fb.num_orbits);
    if (nz <= fb.num_orbits - 10) {
        std::fprintf(stderr, "ERROR: Too many zero orbit logs (%u / %u)\n", nz, fb.num_orbits);
        return 1;
    }

    if (!fb.save(out_path)) {
        std::fprintf(stderr, "ERROR: Failed to save factor-base table to %s\n", out_path.c_str());
        return 1;
    }
    std::remove((out_path + ".glog").c_str());
    std::printf("[PASS] Saved factor-base table to %s\n", out_path.c_str());
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "ERROR: %s\n", ex.what());
    return 1;
}
