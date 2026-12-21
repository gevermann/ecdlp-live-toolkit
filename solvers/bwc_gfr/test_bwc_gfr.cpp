#include "bwc_gfr_cpu.hpp"

#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace bwc_gfr;

static int g_failures = 0;

#define CHECK(cond, msg) do {                                                                 \
    if (!(cond)) {                                                                            \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);                       \
        ++g_failures;                                                                         \
    }                                                                                         \
} while (0)

template <typename Fn>
static bool throws_exception(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

static void test_field_arithmetic() {
    const char* primes[] = {
        "0x7fffffff",                         // 31-bit Mersenne
        "0x1fffffffffffffff",                 // 61-bit Mersenne
        "0x2F785D58139BA7A7DA292704123D69",   // cp3-240 (118-bit)
        "0x0E9A93C834234C246E64E13B4E5969B7", // mnt6-124 (124-bit)
        "0x33596BA8606BB01544A140EA0926D901", // mnt4-126 (126-bit)
        "0xffffffffffffffffffffffffffffff61", // 2^128 - 159 (tests bit-127 CIOS carry!)
    };
    std::mt19937_64 rng(0xDEADBEEF1234ULL);

    // Invalid moduli rejected
    CHECK(throws_exception([] { MontCtx128::make(U128::from_u64(0)); }), "mod=0 rejected");
    CHECK(throws_exception([] { MontCtx128::make(U128::from_u64(1)); }), "mod=1 rejected");
    CHECK(throws_exception([] { MontCtx128::make(U128::from_u64(2)); }), "mod=2 rejected");
    CHECK(throws_exception([] { MontCtx128::make(U128::from_u64(16)); }), "even mod rejected");

    for (size_t pi = 0; pi < sizeof(primes) / sizeof(primes[0]); ++pi) {
        U128 p = U128::from_hex(primes[pi]);
        MontCtx128 f = MontCtx128::make(p);
        CHECK(U128::from_hex(p.to_hex()).eq(p), "hex round-trip");

        CHECK(f.from_mont(f.one).is_one(), "from_mont(one) == 1");
        CHECK(f.neg(U128::zero()).is_zero(), "neg(0) == 0");
        U128 neg1 = f.from_i64_mont(-1);
        CHECK(f.add(f.one, neg1).is_zero(), "1 + (-1) == 0");
        CHECK(f.from_mont(f.mul(neg1, neg1)).is_one(), "(-1)*(-1) == 1");

        // Explicit boundary values including >= 2^127 for 2^128-159
        uint64_t bw = 0;
        U128 pm1{subb64(p.lo, 1ULL, 0ULL, bw), subb64(p.hi, 0ULL, bw, bw)};
        U128 pm2{subb64(p.lo, 2ULL, 0ULL, bw), subb64(p.hi, 0ULL, bw, bw)};
        std::vector<U128> edges = {U128::zero(), U128::one(), pm1, pm2,
                                   U128::from_u64(UINT64_MAX), {0ULL, 1ULL}};
        if (p.hi >> 63) {
            edges.push_back({UINT64_MAX, UINT64_MAX}); // exercises full 128-bit to_mont path
            edges.push_back({1ULL, 1ULL << 63});
        }
        for (const auto& ev : edges) {
            U128 em = f.to_mont(ev);
            CHECK(f.pow(em, U128::zero()).eq(f.one), "x^0 == 1");
            CHECK(f.pow(em, U128::one()).eq(em), "x^1 == x");
            if (!em.is_zero()) {
                CHECK(f.pow(em, pm1).eq(f.one), "Fermat x^(p-1) == 1");
                CHECK(f.mul(em, f.inv_mod(em)).eq(f.one), "edge inv_mod");
            }
            CHECK(f.mac_i32(em, INT32_MIN, f.one).eq(f.add(em, f.from_i64_mont(INT32_MIN))),
                  "mac_i32 INT32_MIN");
            CHECK(f.mac_i32(em, INT32_MAX, f.one).eq(f.add(em, f.from_i64_mont(INT32_MAX))),
                  "mac_i32 INT32_MAX");
        }
        // High-word pow paths (exp.hi == 1, 2^128-1, base == 0)
        CHECK(f.pow(U128::zero(), {0ULL, 1ULL}).is_zero(), "0^(2^64) == 0");
        CHECK(f.pow(f.one, {UINT64_MAX, UINT64_MAX}).eq(f.one), "1^(2^128-1) == 1");

        // Distributivity, inverse, and signed mac_i32
        for (int t = 0; t < 200; ++t) {
            U128 ra = {rng(), rng()};
            U128 rb = {rng(), rng()};
            U128 rc = {rng(), rng()};
            if (!(p.hi >> 63)) {
                ra.hi &= (1ULL << 62) - 1ULL;
                rb.hi &= (1ULL << 62) - 1ULL;
                rc.hi &= (1ULL << 62) - 1ULL;
            }
            U128 a = f.to_mont(ra);
            U128 b = f.to_mont(rb);
            U128 c = f.to_mont(rc);

            CHECK(f.mul(f.add(a, b), c).eq(f.add(f.mul(a, c), f.mul(b, c))), "distributivity");
            if (!a.is_zero()) {
                CHECK(f.mul(a, f.inv_mod(a)).eq(f.one), "multiplicative inverse");
            }
            int32_t weights[] = {-5, -2, -1, 0, 1, 2, 7};
            for (int32_t w : weights) {
                CHECK(f.mac_i32(b, w, a).eq(f.add(b, f.mul(a, f.from_i64_mont(w)))),
                      "mac_i32 parity");
            }
        }
    }
    printf("  [ok] field arithmetic (6 primes incl. cp3-240, mnt6-124, mnt4-126, 2^128-159)\n");
}

static void simulate_parallel_gpu_spmv(const MontCtx128& f, const PartitionedCsr& p,
                                       const U128* x, U128* y_out, uint32_t steps_per_thr) {
    std::fill(y_out, y_out + p.nrows, U128::zero());
    for (uint32_t dr = 0; dr < p.num_dense(); ++dr) {
        U128 acc = U128::zero();
        for (uint32_t q = p.dense_row_ptr[dr]; q < p.dense_row_ptr[dr + 1]; ++q) {
            acc = f.mac_i32(acc, p.dense_vals[q], x[p.dense_cols[q]]);
        }
        y_out[p.dense_row_ids[dr]] = acc;
    }
    const uint32_t nsr = p.num_sparse();
    const uint32_t snz = static_cast<uint32_t>(p.sparse_nnz());
    const uint64_t total_work = static_cast<uint64_t>(nsr) + static_cast<uint64_t>(snz);
    if (nsr == 0 || total_work == 0) return;

    const uint64_t nthr = (total_work + steps_per_thr - 1ULL) / steps_per_thr;
    const uint64_t nslots = 2ULL * nthr;
    std::vector<uint32_t> carry_srow(static_cast<size_t>(nslots), nsr);
    std::vector<U128> carry_val(static_cast<size_t>(nslots), U128::zero());
    const uint32_t* row_ends = p.sparse_row_ptr.data() + 1;

    for (uint64_t tid = 0; tid < nthr; ++tid) {
        const uint64_t d_start = tid * steps_per_thr;
        const uint64_t d_end = std::min(total_work, d_start + steps_per_thr);
        const MergeCoord beg = merge_path_search(d_start, row_ends, nsr, snz);
        uint32_t r_cur = beg.row, q_cur = beg.nz;
        const uint32_t start_row = r_cur;
        carry_srow[static_cast<size_t>(2ULL * tid)] = start_row;
        U128 acc = U128::zero();
        bool have_partial = false;
        uint32_t partial_row = r_cur;
        for (uint64_t s = d_start; s < d_end; ++s) {
            if (r_cur < nsr && q_cur == row_ends[r_cur]) {
                if (have_partial) {
                    if (partial_row == start_row && d_start > 0ULL) {
                        carry_srow[static_cast<size_t>(2ULL * tid)] = partial_row;
                        carry_val[static_cast<size_t>(2ULL * tid)] = acc;
                    } else {
                        y_out[p.sparse_row_ids[partial_row]] = acc;
                    }
                    acc = U128::zero();
                    have_partial = false;
                }
                ++r_cur;
            } else if (q_cur < snz) {
                if (!have_partial) {
                    partial_row = r_cur;
                    have_partial = true;
                }
                acc = f.mac_i32(acc, p.sparse_vals[q_cur], x[p.sparse_cols[q_cur]]);
                ++q_cur;
            }
        }
        carry_srow[static_cast<size_t>(2ULL * tid + 1ULL)] = r_cur;
        if (have_partial && !acc.is_zero()) {
            carry_srow[static_cast<size_t>(2ULL * tid + 1ULL)] = partial_row;
            carry_val[static_cast<size_t>(2ULL * tid + 1ULL)] = acc;
        }
    }

    // Verify monotonicity invariant required by parallel k_fixup_carries
    for (uint64_t i = 1; i < nslots; ++i) {
        CHECK(carry_srow[static_cast<size_t>(i)] >= carry_srow[static_cast<size_t>(i - 1)],
              "carry_srow is monotonically non-decreasing");
    }
    for (uint64_t i = 0; i < nslots; ++i) {
        const uint32_t sr = carry_srow[static_cast<size_t>(i)];
        if (sr >= nsr) continue;
        if (i > 0ULL && carry_srow[static_cast<size_t>(i - 1ULL)] == sr) continue;
        U128 sum = carry_val[static_cast<size_t>(i)];
        for (uint64_t j = i + 1ULL; j < nslots && carry_srow[static_cast<size_t>(j)] == sr; ++j) {
            sum = f.add(sum, carry_val[static_cast<size_t>(j)]);
        }
        if (!sum.is_zero()) {
            uint32_t out_r = p.sparse_row_ids[sr];
            y_out[out_r] = f.add(y_out[out_r], sum);
        }
    }
}

static void test_spmv_and_partitioning() {
    const U128 r = U128::from_hex("0x2F785D58139BA7A7DA292704123D69");
    const MontCtx128 f = MontCtx128::make(r);
    std::vector<U128> planted;
    CsrMatrix m = make_nfs_like_singular_matrix(f, 256, 10, 6, 0xCAFEBABEULL, planted);
    PartitionedCsr p = PartitionedCsr::build(m, 24);
    CHECK(p.num_dense() >= 6, "expected ultra-dense rows in dense partition");
    CHECK(p.num_sparse() > 0, "expected sparse rows in sparse partition");

    // 1. Planted kernel check M * planted == 0
    std::vector<U128> y_naive(m.nrows), y_part(m.nrows);
    spmv_naive(f, m, planted.data(), y_naive.data());
    for (uint32_t i = 0; i < m.nrows; ++i) CHECK(y_naive[i].is_zero(), "planted M*k == 0");

    // 2. Random vector parity across worker counts and monotonic 2-slot CUDA carry simulation
    std::mt19937_64 rng(0x11223344ULL);
    std::vector<U128> x(m.ncols);
    for (uint32_t i = 0; i < m.ncols; ++i) {
        x[i] = f.to_mont({rng(), rng() & ((1ULL << 50) - 1ULL)});
    }
    spmv_naive(f, m, x.data(), y_naive.data());
    for (uint32_t nw : {1u, 3u, 7u, 16u, 64u, 256u}) {
        spmv_partitioned(f, p, x.data(), y_part.data(), nw);
        for (uint32_t i = 0; i < m.nrows; ++i) CHECK(y_part[i].eq(y_naive[i]), "partitioned SpMV");
    }
    for (uint32_t steps_per_thr : {3u, 5u, 8u, 16u}) {
        simulate_parallel_gpu_spmv(f, p, x.data(), y_part.data(), steps_per_thr);
        for (uint32_t i = 0; i < m.nrows; ++i) CHECK(y_part[i].eq(y_naive[i]), "parallel GPU sim");
    }

    // 3. Edge-case shapes: zero-nnz, all-dense, all-sparse, single-row, rectangular
    {
        CsrMatrix empty = CsrMatrix::from_rows(4, 5, {{}, {}, {}, {}});
        PartitionedCsr pe = PartitionedCsr::build(empty, 1);
        std::vector<U128> ex(5, f.one), ey(4);
        spmv_partitioned(f, pe, ex.data(), ey.data(), 4);
        for (auto& v : ey) CHECK(v.is_zero(), "empty matrix SpMV == 0");

        CsrMatrix rect = CsrMatrix::from_rows(
            3, 5, {{{0, 1}, {4, -2}}, {{1, 3}}, {{2, 1}, {3, -1}, {4, 1}}});
        PartitionedCsr pr_dense = PartitionedCsr::build(rect, 0);   // all dense
        PartitionedCsr pr_sparse = PartitionedCsr::build(rect, 10); // all sparse
        std::vector<U128> rx(5), ry_ref(3), ry_d(3), ry_s(3);
        for (uint32_t i = 0; i < 5; ++i) rx[i] = f.from_i64_mont(static_cast<int64_t>(i + 1));
        spmv_naive(f, rect, rx.data(), ry_ref.data());
        spmv_partitioned(f, pr_dense, rx.data(), ry_d.data(), 4);
        spmv_partitioned(f, pr_sparse, rx.data(), ry_s.data(), 2);
        for (uint32_t i = 0; i < 3; ++i) {
            CHECK(ry_d[i].eq(ry_ref[i]) && ry_s[i].eq(ry_ref[i]), "rect all-dense/all-sparse");
        }
        // Single-row matrix
        CsrMatrix one_row = CsrMatrix::from_rows(1, 3, {{{0, 2}, {2, -1}}});
        PartitionedCsr p1 = PartitionedCsr::build(one_row, 8);
        std::vector<U128> y1(1), y1_ref(1);
        spmv_naive(f, one_row, rx.data(), y1_ref.data());
        simulate_parallel_gpu_spmv(f, p1, rx.data(), y1.data(), 2);
        CHECK(y1[0].eq(y1_ref[0]), "single-row matrix");

        // avg_nnz_per_row == 0 and n == 0 guards
        std::vector<U128> pk0;
        CsrMatrix zmat = make_nfs_like_singular_matrix(f, 8, 0, 0, 7ULL, pk0);
        CHECK(zmat.nnz() == 0, "avg_nnz=0 produces empty matrix without div-by-zero");
        CsrMatrix n0mat = make_nfs_like_singular_matrix(f, 0, 4, 2, 7ULL, pk0);
        CHECK(n0mat.nrows == 0 && n0mat.ncols == 0 && n0mat.nnz() == 0, "n=0 safe");
    }

    // 4. Transpose identity + Batched AoS W=4 parity
    CsrMatrix mt = m.transpose();
    std::vector<U128> u(m.nrows), mtu(m.ncols);
    for (uint32_t i = 0; i < m.nrows; ++i) {
        u[i] = f.to_mont({rng(), rng() & ((1ULL << 50) - 1ULL)});
    }
    spmv_naive(f, mt, u.data(), mtu.data());
    CHECK(dot_gfr(f, u.data(), y_naive.data(), m.nrows)
              .eq(dot_gfr(f, mtu.data(), x.data(), m.ncols)),
          "transpose identity");

    constexpr uint32_t W = 4;
    std::vector<U128> X(static_cast<size_t>(m.ncols) * W), Y(static_cast<size_t>(m.nrows) * W);
    for (uint32_t c = 0; c < m.ncols; ++c) {
        for (uint32_t w = 0; w < W; ++w) {
            X[static_cast<size_t>(c) * W + w] =
                f.to_mont({rng(), rng() & ((1ULL << 50) - 1ULL)});
        }
    }
    spmv_batch_aos(f, m, X.data(), Y.data(), W);
    for (uint32_t w = 0; w < W; ++w) {
        std::vector<U128> xw(m.ncols), yw(m.nrows);
        for (uint32_t c = 0; c < m.ncols; ++c) xw[c] = X[static_cast<size_t>(c) * W + w];
        spmv_naive(f, m, xw.data(), yw.data());
        for (uint32_t ri = 0; ri < m.nrows; ++ri) {
            CHECK(Y[static_cast<size_t>(ri) * W + w].eq(yw[ri]), "batched AoS W=4 parity");
        }
    }

    // 5. Sparse text round-trip + comments/CRLF/defaults + malformed input rejections
    const std::string tmp =
        (std::filesystem::temp_directory_path() /
         ("bwc_gfr_rt_" + std::to_string(getpid()) + ".txt"))
            .string();
    m.save_sparse_text(tmp);
    CsrMatrix loaded = CsrMatrix::load_sparse_text(tmp);
    CHECK(loaded.nrows == m.nrows && loaded.ncols == m.ncols && loaded.nnz() == m.nnz(),
          "sparse text round-trip dims");
    std::vector<U128> y_loaded(m.nrows);
    spmv_naive(f, loaded, x.data(), y_loaded.data());
    for (uint32_t i = 0; i < m.nrows; ++i) CHECK(y_loaded[i].eq(y_naive[i]), "round-trip vals");

    {
        std::ofstream out(tmp);
        out << "# header comment\r\n  2 3  \r\n\r\n2 0 2:-3\r\n1 1:2\r\n";
        out.close();
        CsrMatrix crlf = CsrMatrix::load_sparse_text(tmp);
        CHECK(crlf.nrows == 2 && crlf.ncols == 3 && crlf.nnz() == 3, "CRLF + comments + default :1");

        std::ofstream bad1(tmp);
        bad1 << "# only comments\n\n";
        bad1.close();
        CHECK(throws_exception([&] { CsrMatrix::load_sparse_text(tmp); }), "missing header throws");

        std::ofstream bad2(tmp);
        bad2 << "1 2\n1 -1:1\n";
        bad2.close();
        CHECK(throws_exception([&] { CsrMatrix::load_sparse_text(tmp); }), "negative col throws");

        std::ofstream bad3(tmp);
        bad3 << "1 2\n1 0 1\n";
        bad3.close();
        CHECK(throws_exception([&] { CsrMatrix::load_sparse_text(tmp); }), "trailing token throws");

        std::ofstream bad4(tmp);
        bad4 << "1 2\n1 0abc:1\n";
        bad4.close();
        CHECK(throws_exception([&] { CsrMatrix::load_sparse_text(tmp); }), "garbage suffix throws");
        CHECK(throws_exception([] { CsrMatrix::parse_u32_strict(" 5", "x"); }), "leading space u32");
        CHECK(throws_exception([] { CsrMatrix::parse_u32_strict("+5", "x"); }), "leading + u32");
        CHECK(throws_exception([] { CsrMatrix::parse_i32_strict(" -1"); }), "leading space i32");
        CHECK(throws_exception([] { CsrMatrix::parse_i32_strict("+1"); }), "leading + i32");
    }
    std::filesystem::remove(tmp);

    printf("  [ok] SpMV density-split + merge-path + parallel-carry + shapes + transpose + batch + I/O\n");
}

static void test_wiedemann_e2e() {
    // 1. Direct Berlekamp-Massey unit test on Fibonacci sequence s_k = F_k (C = [1, -1, -1])
    {
        const MontCtx128 f = MontCtx128::make(U128::from_hex("0x2F785D58139BA7A7DA292704123D69"));
        std::vector<U128> seq = {f.from_i64_mont(0), f.from_i64_mont(1)};
        for (int i = 2; i < 10; ++i) seq.push_back(f.add(seq[i - 1], seq[i - 2]));
        std::vector<U128> C = berlekamp_massey_gfr(f, seq);
        CHECK(C.size() == 3 && C[0].eq(f.one) && C[1].eq(f.from_i64_mont(-1)) &&
                  C[2].eq(f.from_i64_mont(-1)),
              "BM recovers Fibonacci recurrence");
    }

    // 2. Real ecdlp.live primes
    const char* primes[] = {
        "0x2F785D58139BA7A7DA292704123D69",   // cp3-240 (118-bit)
        "0x0E9A93C834234C246E64E13B4E5969B7", // mnt6-124 (124-bit)
        "0x33596BA8606BB01544A140EA0926D901", // mnt4-126 (126-bit)
    };
    const char* names[] = {"cp3-240", "mnt6-124", "mnt4-126"};
    for (int i = 0; i < 3; ++i) {
        const MontCtx128 f = MontCtx128::make(U128::from_hex(primes[i]));
        std::vector<U128> planted;
        CsrMatrix m = make_nfs_like_singular_matrix(
            f, 64, 6, 3, 0x99887766ULL + static_cast<uint64_t>(i), planted);
        PartitionedCsr p = PartitionedCsr::build(m, 16);
        std::vector<U128> sol;
        auto apply_m = [&](const U128* in_x, U128* out_y) {
            spmv_partitioned(f, p, in_x, out_y, 8u);
        };
        bool ok = wiedemann_solve_gfr(f, m, apply_m, sol, 0x12345ULL + static_cast<uint64_t>(i));
        CHECK(ok, "wiedemann_solve_gfr succeeded");
        if (ok) {
            bool nz = false;
            for (const auto& v : sol) if (!v.is_zero()) nz = true;
            CHECK(nz, "returned kernel vector is nonzero");
            std::vector<U128> res(m.nrows);
            spmv_naive(f, m, sol.data(), res.data());
            for (uint32_t r = 0; r < m.nrows; ++r) CHECK(res[r].is_zero(), "M * sol == 0 mod r");
        }
        printf("  [ok] end-to-end Wiedemann nullspace on %s r (n=%u, nnz=%llu)\n",
               names[i], m.nrows, static_cast<unsigned long long>(m.nnz()));
    }

    // 3. Edge cases: invertible (must return false), zero matrix, nilpotent Jordan block (M^2=0)
    {
        const MontCtx128 f = MontCtx128::make(U128::from_hex("0x2F785D58139BA7A7DA292704123D69"));
        // Identity (invertible)
        std::vector<std::vector<CsrEntry>> id_rows(8);
        for (uint32_t i = 0; i < 8; ++i) id_rows[i].push_back({i, 1});
        CsrMatrix id = CsrMatrix::from_rows(8, 8, id_rows);
        std::vector<U128> sol;
        bool ok_id = wiedemann_solve_gfr(
            f, id, [&](const U128* ix, U128* oy) { spmv_naive(f, id, ix, oy); }, sol, 1ULL, 2);
        CHECK(!ok_id, "invertible identity matrix returns false");

        // Zero matrix (trivial kernel)
        CsrMatrix z = CsrMatrix::from_rows(6, 6, {{}, {}, {}, {}, {}, {}});
        bool ok_z = wiedemann_solve_gfr(
            f, z, [&](const U128* ix, U128* oy) { spmv_naive(f, z, ix, oy); }, sol, 3ULL, 2);
        CHECK(ok_z, "zero matrix returns a nonzero kernel vector");
        if (ok_z) {
            bool nz = false;
            for (const auto& v : sol) if (!v.is_zero()) nz = true;
            CHECK(nz, "zero matrix solution nonzero");
        }

        // Nilpotent Jordan block: M^2 == 0, M != 0 (forces d >= 2 stripping)
        std::vector<std::vector<CsrEntry>> nil_rows(6);
        nil_rows[0].push_back({1, 1});
        nil_rows[2].push_back({3, 1});
        CsrMatrix nil = CsrMatrix::from_rows(6, 6, nil_rows);
        bool ok_nil = wiedemann_solve_gfr(
            f, nil, [&](const U128* ix, U128* oy) { spmv_naive(f, nil, ix, oy); }, sol, 2ULL, 4);
        CHECK(ok_nil, "nilpotent rank-deficiency-4 matrix solved");
        if (ok_nil) {
            std::vector<U128> res(6);
            spmv_naive(f, nil, sol.data(), res.data());
            for (const auto& v : res) CHECK(v.is_zero(), "nilpotent M * sol == 0");
        }
        printf("  [ok] BM unit + invertible/nilpotent Wiedemann edge cases\n");
    }
}

static void bench_cpu_spmv() {
    const MontCtx128 f = MontCtx128::make(U128::from_hex("0x2F785D58139BA7A7DA292704123D69"));
    std::vector<U128> x;
    CsrMatrix m = make_nfs_like_singular_matrix(f, 8192, 24, 8, 0x555ULL, x);
    PartitionedCsr p = PartitionedCsr::build(m, 256);
    std::vector<U128> y(m.nrows);
    constexpr int iters = 20;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) spmv_partitioned(f, p, x.data(), y.data(), 16u);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double gnz = (static_cast<double>(m.nnz()) * iters) / sec / 1e9;
    printf("  [bench] CPU 1-thread partitioned SpMV: n=%u nnz=%llu dense=%u sparse=%u -> %.3f Gnz/s\n",
           m.nrows, static_cast<unsigned long long>(m.nnz()), p.num_dense(), p.num_sparse(), gnz);
}

int main() {
    printf("bwc_gfr test suite:\n");
    test_field_arithmetic();
    test_spmv_and_partitioning();
    test_wiedemann_e2e();
    bench_cpu_spmv();
    if (g_failures != 0) {
        fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    printf("ALL CHECKS PASSED\n");
    return 0;
}
