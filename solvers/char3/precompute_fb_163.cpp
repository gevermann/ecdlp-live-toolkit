#include "block_wiedemann.hpp"
#include "lin_alg_block.hpp"

#include <algorithm>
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

// Unit test 1: 10-prime 60-bit NTT + Garner CRT poly matrix multiply vs exact schoolbook
static void test_ntt_poly_matmul(const Mod259Ctx& ctx, const U320& n_mod) {
    Ntt60 ntt(n_mod);
    std::mt19937_64 rng(0x47712345ULL);
    auto rand_std = [&]() -> M259 {
        U320 v; v.w[0] = rng(); v.w[1] = rng(); v.w[2] = rng(); v.w[3] = rng(); v.w[4] = rng() & 7ULL;
        while (v >= n_mod) v = U320::sub(v, n_mod);
        return M259{{v.w[0], v.w[1], v.w[2], v.w[3], v.w[4]}};
    };

    // Test Garner CRT on random 530-bit values (exact product of two 259-bit numbers * 48)
    for (int t = 0; t < 200; ++t) {
        M259 a = rand_std(), b = rand_std();
        uint64_t r[Ntt60::NUM_PRIMES];
        for (int pi = 0; pi < Ntt60::NUM_PRIMES; ++pi) {
            uint64_t ra = ntt.reduce_m259_mod_p(a, pi);
            uint64_t rb = ntt.reduce_m259_mod_p(b, pi);
            r[pi] = Ntt60::mul_p(ra, rb, Ntt60::PRIMES[pi]);
        }
        M259 got = ntt.garner_to_mod_n(ctx, r);
        M259 exp = ctx.from_mont(ctx.mul(ctx.to_mont(a), ctx.to_mont(b)));
        CHAR3_REQUIRE(got == exp, "Ntt60 Garner CRT mismatch");
    }

    // Test PolyMat multiply: 6x8 (len 70) * 8x5 (len 65), full and sliced!
    PolyMat A(6, 8, 70), B(8, 5, 65);
    for (auto& x : A.data) x = rand_std();
    for (auto& x : B.data) x = rand_std();

    PolyMat C_ntt = poly_mat_mul_slice(ctx, ntt, A, B, 0, A.len + B.len - 1, 6);
    PolyMat C_slice = poly_mat_mul_slice(ctx, ntt, A, B, 35, 100, 6);

    // Reference schoolbook
    int flen = A.len + B.len - 1;
    for (int d = 0; d < flen; ++d) {
        int ilo = std::max(0, d - (B.len - 1)), ihi = std::min(A.len - 1, d);
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 5; ++c) {
                M259 acc = M259::zero();
                for (int i = ilo; i <= ihi; ++i) {
                    int j = d - i;
                    for (int k = 0; k < 8; ++k) {
                        acc = ctx.add(acc, ctx.mul(ctx.to_mont(A.at(i, r, k)), B.at(j, k, c)));
                    }
                }
                CHAR3_REQUIRE(C_ntt.at(d, r, c) == acc, "PolyMat NTT full mismatch");
                if (d >= 35 && d < 100) {
                    CHAR3_REQUIRE(C_slice.at(d - 35, r, c) == acc, "PolyMat NTT slice mismatch");
                }
            }
        }
    }
    std::printf("[PASS] 10-prime 60-bit NTT + Garner CRT PolyMat multiply verified against schoolbook!\n");
}

// Unit test 2: PM-Basis vs M-Basis exact verification on random sequence
static void test_pm_basis(const Mod259Ctx& ctx, const U320& n_mod) {
    Ntt60 ntt(n_mod);
    std::mt19937_64 rng(0x9b451500ULL);
    auto rand_std = [&]() -> M259 {
        U320 v; v.w[0] = rng(); v.w[1] = rng(); v.w[2] = rng(); v.w[3] = rng(); v.w[4] = rng() & 7ULL;
        while (v >= n_mod) v = U320::sub(v, n_mod);
        return M259{{v.w[0], v.w[1], v.w[2], v.w[3], v.w[4]}};
    };

    const int m = 6, nw = 4, D = m + nw, sigma = 140;
    PolyMat E(m, D, sigma);
    M259 neg1 = ctx.sub_raw(ctx.mod, M259{{1, 0, 0, 0, 0}});
    for (int k = 0; k < sigma; ++k)
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < nw; ++j) E.at(k, i, j) = rand_std();
    for (int i = 0; i < m; ++i) E.at(0, i, nw + i) = neg1;

    std::vector<int> delta(D, 0);
    for (int i = nw; i < D; ++i) delta[i] = 1;

    auto [P_pm, d_pm] = pm_basis(ctx, ntt, E, sigma, delta, 6, 99);
    // Verify E * P_pm == 0 mod lambda^sigma
    PolyMat prod = poly_mat_mul_slice(ctx, ntt, E, P_pm, 0, sigma, 6);
    for (const auto& v : prod.data) CHAR3_REQUIRE(v.is_zero(), "PM-Basis E*P != 0 mod lambda^sigma");

    // Verify shifted degree bounds deg(P[r][c]) <= d_pm[c] - delta[r]
    for (int r = 0; r < D; ++r) {
        for (int c = 0; c < D; ++c) {
            int max_allowed = d_pm[c] - delta[r];
            for (int k = std::max(0, max_allowed + 1); k < P_pm.len; ++k) {
                CHAR3_REQUIRE(P_pm.at(k, r, c).is_zero(), "PM-Basis shifted degree bound violated");
            }
        }
    }
    std::printf("[PASS] PM-Basis verified E*P == 0 mod lambda^%d and exact shifted-degree bounds!\n", sigma);
}

// Unit test 3: End-to-end Block Wiedemann on synthetic 600x520 system (NW=12, M=36 AND NW=4, M=12!)
static void test_block_wiedemann_synthetic(const Char3_163FrobRep& rep, const Mod259Ctx& ctx) {
    constexpr uint32_t N = 520, EX = 20;
    SquareMatrix163 mat;
    mat.N = N;
    mat.pinned_col = 0;
    mat.n_extra = EX;
    mat.init_tables(rep.n_mod, rep.b_mult[2], ctx);

    std::mt19937_64 rng(0x57474e71cULL);
    auto rand_std = [&]() -> M259 {
        U320 v; v.w[0] = rng(); v.w[1] = rng(); v.w[2] = rng(); v.w[3] = rng(); v.w[4] = rng() & 7ULL;
        while (v >= rep.n_mod) v = U320::sub(v, rep.n_mod);
        return M259{{v.w[0], v.w[1], v.w[2], v.w[3], v.w[4]}};
    };

    std::vector<M259> x_true(N);
    for (uint32_t c = 0; c < N; ++c) x_true[c] = rand_std();

    // Deliberately make base row 100 identical to row 101 so M_base is rank-deficient in rows >= 64,
    // verifying that full-row extra folding restores full rank!
    auto fill_csr = [&](uint32_t nrows, std::vector<uint32_t>& lptr, std::vector<uint32_t>& lcol,
                        std::vector<uint32_t>& rptr, std::vector<uint32_t>& rcol, bool dup_row100) {
        lptr.assign(3 * nrows + 1, 0);
        rptr.assign(3 * nrows + 1, 0);
        std::vector<uint32_t> saved_lb[3], saved_rb[3];
        for (uint32_t r = 0; r < nrows; ++r) {
            std::vector<uint32_t> lb[3], rb[3];
            if (dup_row100 && r == 101) {
                for (int b = 0; b < 3; ++b) { lb[b] = saved_lb[b]; rb[b] = saved_rb[b]; }
            } else {
                for (int k = 0; k < 18; ++k) lb[rng() % 3].push_back(uint32_t(rng() % N));
                for (int k = 0; k < 2; ++k) rb[rng() % 3].push_back(uint32_t(rng() % N));
                for (int b = 0; b < 3; ++b) {
                    std::sort(lb[b].begin(), lb[b].end());
                    std::sort(rb[b].begin(), rb[b].end());
                }
                if (dup_row100 && r == 100) {
                    for (int b = 0; b < 3; ++b) { saved_lb[b] = lb[b]; saved_rb[b] = rb[b]; }
                }
            }
            for (int b = 0; b < 3; ++b) {
                lptr[3 * r + b] = uint32_t(lcol.size());
                for (uint32_t c : lb[b]) lcol.push_back(c);
                rptr[3 * r + b] = uint32_t(rcol.size());
                for (uint32_t c : rb[b]) rcol.push_back(c);
            }
        }
        lptr[3 * nrows] = uint32_t(lcol.size());
        rptr[3 * nrows] = uint32_t(rcol.size());
    };
    fill_csr(N, mat.lhs_ptr, mat.lhs_col, mat.rhs_ptr, mat.rhs_col, true);
    fill_csr(EX, mat.ex_lhs_ptr, mat.ex_lhs_col, mat.ex_rhs_ptr, mat.ex_rhs_col, false);

    mat.d60.resize(N);
    mat.s_extra60.resize(N);
    for (uint32_t r = 0; r < N; ++r) {
        mat.d60[r] = (rng() & ((uint64_t(1) << 60) - 1)) | 1ULL;
        mat.s_extra60[r] = (rng() & ((uint64_t(1) << 60) - 1)) | 1ULL;
    }

    mat.b_base.resize(N + EX);
    for (uint32_t r = 0; r < N; ++r) {
        mat.b_base[r] = mat.eval_single_row(ctx, x_true.data(), mat.lhs_ptr.data(), mat.lhs_col.data(),
                                            mat.rhs_ptr.data(), mat.rhs_col.data(), r);
    }
    for (uint32_t e = 0; e < EX; ++e) {
        mat.b_base[N + e] = mat.eval_single_row(ctx, x_true.data(), mat.ex_lhs_ptr.data(), mat.ex_lhs_col.data(),
                                                mat.ex_rhs_ptr.data(), mat.ex_rhs_col.data(), e);
    }
    mat.b_A.resize(N);
    mat.b_A_sparse.clear();
    for (uint32_t r = 0; r < N; ++r) {
        M259 br = mat.b_base[r];
        uint32_t e = r % EX;
        if (!mat.b_base[N + e].is_zero()) {
            br = ctx.add(br, Ntt60::mul_d60_redc1(ctx, mat.b_base[N + e], mat.s_extra60[r]));
        }
        mat.b_A[r] = Ntt60::mul_d60_redc1(ctx, br, mat.d60[r]);
        if (!mat.b_A[r].is_zero()) mat.b_A_sparse.push_back({r, mat.b_A[r]});
    }

    auto sol4 = BlockWiedemannSolver163<4, 12>::solve(mat, ctx, rep.n_mod, 4, 0x1111, /*verbose=*/false);
    for (uint32_t c = 0; c < N; ++c) {
        U320 exp; for (int k = 0; k < 5; ++k) exp.w[k] = x_true[c].w[k];
        CHAR3_REQUIRE(sol4[c + 1] == exp, "BlockWiedemann<4,12> synthetic mismatch");
    }
    auto sol12 = BlockWiedemannSolver163<12, 36>::solve(mat, ctx, rep.n_mod, 6, 0x2222, /*verbose=*/false);
    for (uint32_t c = 0; c < N; ++c) {
        U320 exp; for (int k = 0; k < 5; ++k) exp.w[k] = x_true[c].w[k];
        CHAR3_REQUIRE(sol12[c + 1] == exp, "BlockWiedemann<12,36> synthetic mismatch");
    }

    // Also test BlockCGSolver<4>::solve_sym_BxB on a zero-diagonal hyperbolic 2x2 symmetric block!
    {
        M259 A[4][4]{}, rhs[4][4]{}, sol[4][4]{};
        A[0][1] = ctx.r1; A[1][0] = ctx.r1;
        A[2][3] = ctx.to_mont_u64(7); A[3][2] = ctx.to_mont_u64(7);
        for (int i = 0; i < 4; ++i) rhs[i][i] = ctx.r1;
        int rk = BlockCGSolver<4>::solve_sym_BxB(ctx, A, rhs, sol);
        CHAR3_REQUIRE(rk == 4, "BlockCG solve_sym_BxB hyperbolic 2x2 rank != 4");
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                M259 acc = M259::zero();
                for (int k = 0; k < 4; ++k) acc = ctx.add(acc, ctx.mul(A[i][k], sol[k][j]));
                CHAR3_REQUIRE(acc == rhs[i][j], "BlockCG solve_sym_BxB hyperbolic 2x2 check failed");
            }
        }
    }
    std::printf("[PASS] BlockWiedemann<4,12>, <12,36> (w/ row>=64 rank defect), and BlockCG 2x2 pivot verified!\n");
}

int main(int argc, char** argv) try {
    std::string out_path = "fb_char3_163.bin";
    std::string algo = "bw"; // "bw" (Block Wiedemann) or "cg" (Block CG)
    int nthreads = 0;
    int block_size = 4;
    bool test_only = false;
    bool run_tests = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--out") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "ERROR: --out requires a path argument\n");
                return 1;
            }
            out_path = argv[++i];
        } else if (arg == "--algo") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "ERROR: --algo requires 'bw' or 'cg'\n");
                return 1;
            }
            algo = argv[++i];
            if (algo != "bw" && algo != "cg") {
                std::fprintf(stderr, "ERROR: Unsupported --algo '%s' (expected 'bw' or 'cg')\n", algo.c_str());
                return 1;
            }
        } else if (arg == "--threads") {
            if (i + 1 >= argc || !parse_int_arg(argv[i + 1], 0, 256, nthreads)) {
                std::fprintf(stderr, "ERROR: --threads requires an integer in [0, 256]\n");
                return 1;
            }
            ++i;
        } else if (arg == "--block") {
            if (i + 1 >= argc || !parse_int_arg(argv[i + 1], 1, 16, block_size) ||
                (block_size != 1 && block_size != 2 && block_size != 4 && block_size != 8 && block_size != 16)) {
                std::fprintf(stderr, "ERROR: --block must be one of {1, 2, 4, 8, 16}\n");
                return 1;
            }
            ++i;
        } else if (arg == "--test-only") {
            test_only = true;
        } else if (arg == "--run-tests") {
            run_tests = true;
        } else {
            std::fprintf(stderr, "ERROR: Unknown argument '%s'\n", arg.c_str());
            std::fprintf(stderr, "Usage: %s [--out <path>] [--algo bw|cg] [--block 1|2|4|8|16] [--threads N] [--test-only] [--run-tests]\n", argv[0]);
            return 1;
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    Char3_163FrobRep rep(/*need_isomorphism=*/false);
    Mod259Ctx ctx(rep.n_mod);
    std::printf("[INFO] Initialized Char3_163FrobRep (num_orbits=%u, n_bits=%d) in %.2fs\n",
                rep.num_orbits, rep.n_mod.bit_length(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    if (test_only || run_tests) {
        test_ntt_poly_matmul(ctx, rep.n_mod);
        test_pm_basis(ctx, rep.n_mod);
        test_block_wiedemann_synthetic(rep, ctx);
        if (test_only) return 0;
    }

    // Collect R = num_orbits + 64 distinct non-conjugate relations
    const uint32_t target_rels = rep.num_orbits + 64;
    std::vector<Char3_163FrobRep::RawRelation> rels;
    rels.reserve(target_rels);

    auto t_rel0 = std::chrono::steady_clock::now();
    std::mt19937_64 rng(0x163c0ffee1234567ULL);
    std::unordered_set<uint64_t> seen_ab;
    seen_ab.reserve(target_rels * 2);
    uint64_t trials = 0;
    int verified_raw = 0;

    while (rels.size() < target_rels) {
        uint32_t a = rep.orbit_rep[rels.size() % rep.num_orbits];
        uint32_t b = static_cast<uint32_t>(rng() % GF3_12::Q);
        uint64_t key = (uint64_t(a) << 20) | b;
        if (!seen_ab.insert(key).second) continue;
        ++trials;
        Char3_163FrobRep::RawRelation rel;
        if (rep.try_relation(a, b, rel)) {
            if (verified_raw < 10) {
                CHAR3_REQUIRE(rep.verify_raw_relation(rel), "char3-163 raw relation verification failed");
                ++verified_raw;
            }
            rels.push_back(rel);
        }
    }
    double rel_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rel0).count();
    std::printf("[PASS] Collected %zu non-conjugate char3-163 relations in %.1f ms (%llu trials, %d verified mod I163)\n",
                rels.size(), rel_ms, static_cast<unsigned long long>(trials), verified_raw);
    std::fflush(stdout);

    std::vector<U320> orbit_logs;
    if (algo == "bw") {
        auto t_mat0 = std::chrono::steady_clock::now();
        SquareMatrix163 smat;
        smat.build_from_relations(rep, rels, ctx, /*pin_col=*/0);
        std::printf("[INFO] Built bucket-sorted SquareMatrix163 %u x %u (+%u folded extra rows, b_A nnz=%zu) in %.1f ms\n",
                    smat.N, smat.N, smat.n_extra, smat.b_A_sparse.size(),
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mat0).count());
        std::fflush(stdout);
        orbit_logs = BlockWiedemannSolver163<12, 36>::solve(smat, ctx, rep.n_mod, nthreads);
    } else {
        FoldedSparseMatrix163 mat;
        mat.build_from_relations(rep, rels, ctx, /*pin_col=*/0);
        if (block_size == 1) orbit_logs = BlockCGSolver<1>::solve(mat, ctx, nthreads);
        else if (block_size == 2) orbit_logs = BlockCGSolver<2>::solve(mat, ctx, nthreads);
        else if (block_size == 4) orbit_logs = BlockCGSolver<4>::solve(mat, ctx, nthreads);
        else if (block_size == 8) orbit_logs = BlockCGSolver<8>::solve(mat, ctx, nthreads);
        else orbit_logs = BlockCGSolver<16>::solve(mat, ctx, nthreads);
    }

    FactorBaseTable163 fb;
    fb.num_orbits = rep.num_orbits;
    fb.n_mod = rep.n_mod;
    fb.orbit_logs = std::move(orbit_logs);

    // Cryptographic verification on 1000 UNSEEN random relations mod 259-bit n!
    int unseen_ok = 0, unseen_tested = 0;
    std::mt19937_64 rng_chk(0x163deadbeefcafeULL);
    while (unseen_tested < 1000) {
        uint32_t a = static_cast<uint32_t>(rng_chk() % GF3_12::QM1);
        uint32_t b = static_cast<uint32_t>(rng_chk() % GF3_12::Q);
        Char3_163FrobRep::RawRelation rel;
        if (rep.try_relation(a, b, rel)) {
            ++unseen_tested;
            if (fb.verify_relation(rep, rel)) ++unseen_ok;
        }
    }
    if (unseen_ok != unseen_tested) {
        std::fprintf(stderr, "ERROR: Failed unseen char3-163 relation check (%d / %d)\n",
                     unseen_ok, unseen_tested);
        return 1;
    }
    std::printf("[PASS] Verified %d / %d UNSEEN random char3-163 relations mod 259-bit n!\n",
                unseen_ok, unseen_tested);

    uint32_t nz = 0;
    for (const auto& v : fb.orbit_logs) if (!v.is_zero()) ++nz;
    std::printf("[INFO] Non-zero orbit logs: %u / %u\n", nz, fb.num_orbits);
    if (nz <= fb.num_orbits - 10) {
        std::fprintf(stderr, "ERROR: Too many zero orbit logs (%u / %u)\n", nz, fb.num_orbits);
        return 1;
    }

    if (!fb.save(out_path)) {
        std::fprintf(stderr, "ERROR: Failed to save char3-163 factor-base table to %s\n", out_path.c_str());
        return 1;
    }
    std::remove((out_path + ".glog").c_str());
    std::printf("[PASS] Saved char3-163 factor-base table to %s\n", out_path.c_str());
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "ERROR: %s\n", ex.what());
    return 1;
}
