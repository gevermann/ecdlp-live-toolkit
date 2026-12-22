#include "bwc_gfr_cpu.hpp"
#include "gfr_field_n.hpp"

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

static void test_u192_u384_phi6_and_batch() {
    // 1. U192 / MontCtx192 on exact mnt6-159 subgroup order R (158b) AND boundary 2^192 - 237 (bit 191 set!)
    const char* p192_hex[] = {
        "0x248abc9cebcc918727469694bc7f6b835b34c6fd",         // mnt6-159 R (158-bit)
        "0xffffffffffffffffffffffffffffffffffffffffffffff13", // 2^192 - 237 (bit 191 set)
    };
    std::mt19937_64 rng(0x159384ULL);
    for (const char* hex : p192_hex) {
        U192 p = U192::from_hex(hex);
        CHECK(U192::from_hex(p.to_hex()).eq(p), "U192 hex round-trip");
        MontCtx192 f = MontCtx192::make(p);
        CHECK(f.from_mont(f.one).is_one(), "U192 from_mont(one)");
        CHECK(f.add(f.one, f.from_i64_mont(-1)).is_zero(), "U192 1 + (-1) == 0");
        if (p.w[2] >> 63) {
            U192 big = {UINT64_MAX, UINT64_MAX, UINT64_MAX};
            U192 bm = f.to_mont(big);
            CHECK(f.mul(bm, f.inv_mod(bm)).eq(f.one), "U192 2^192-1 to_mont/inv");
        }
        for (int t = 0; t < 100; ++t) {
            U192 a = rand_elem_mont_n(f, rng);
            U192 b = rand_elem_mont_n(f, rng);
            U192 c = rand_elem_mont_n(f, rng);
            CHECK(f.mul(f.add(a, b), c).eq(f.add(f.mul(a, c), f.mul(b, c))), "U192 distributivity");
            if (!a.is_zero()) CHECK(f.mul(a, f.inv_mod(a)).eq(f.one), "U192 inv_mod");
        }
    }

    // 2. U384 / MontCtx384 on exact ss-384 N (382b) AND boundary 2^384 - 317 (bit 383 set!)
    const char* p384_hex[] = {
        "0x2ebb04cb221d0d827fdac7be96f4de978b6c3459a3a78a7472b2a92c36e5518303797299551f811f569f1faedd0c48e3",
        "0xfffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffec3",
    };
    for (const char* hex : p384_hex) {
        U384 p = U384::from_hex(hex);
        CHECK(U384::from_hex(p.to_hex()).eq(p), "U384 hex round-trip");
        MontCtx384 f = MontCtx384::make(p);
        CHECK(f.from_mont(f.one).is_one(), "U384 from_mont(one)");
        CHECK(f.add(f.one, f.from_i64_mont(-1)).is_zero(), "U384 1 + (-1) == 0");
        if (p.w[5] >> 63) {
            U384 big = {UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX};
            U384 bm = f.to_mont(big);
            CHECK(f.mul(bm, f.inv_mod(bm)).eq(f.one), "U384 2^384-1 to_mont/inv");
        }
        for (int t = 0; t < 50; ++t) {
            U384 a = rand_elem_mont_n(f, rng);
            U384 b = rand_elem_mont_n(f, rng);
            U384 c = rand_elem_mont_n(f, rng);
            CHECK(f.mul(f.add(a, b), c).eq(f.add(f.mul(a, c), f.mul(b, c))), "U384 distributivity");
            if (!a.is_zero()) CHECK(f.mul(a, f.inv_mod(a)).eq(f.one), "U384 inv_mod");
        }
    }
    CHECK(throws_exception([] { MontCtx192::make(U192::from_u64(2)); }), "U192 even rejected");
    CHECK(throws_exception([] { MontCtx384::make(U384::from_u64(1)); }), "U384 mod=1 rejected");

    // 3. Zero-mul 2-bucket Phi_6 SpMV on exact mnt6-159 R, M = 2|x|, omega_6 = -M mod R
    const U192 mnt_r = U192::from_hex("0x248abc9cebcc918727469694bc7f6b835b34c6fd");
    const U192 mnt_m = U192::from_hex("0xa7861529d98d1433ef32");
    const U192 mnt_om = U192::from_hex("0x248abc9cebcc91872745ef0ea75591f64700d7cb");
    const MontCtx192 f192 = MontCtx192::make(mnt_r);
    const U192 m_mont = f192.to_mont(mnt_m);
    const U192 om_mont = f192.to_mont(mnt_om);
    CHECK(f192.add(m_mont, om_mont).is_zero(), "mnt6-159 omega_6 == -M mod R");
    CHECK(f192.add(f192.add(f192.mul(m_mont, m_mont), m_mont), f192.one).is_zero(), "M^2+M+1 == 0 mod R");

    U192 w6[6];
    w6[0] = f192.one;
    for (int j = 1; j < 6; ++j) w6[j] = f192.mul(w6[j - 1], om_mont);
    CHECK(w6[0].eq(f192.one) && f192.mul(w6[5], om_mont).eq(f192.one), "omega_6^6 == 1");

    // Build a small random Phi_6 CSR matrix (exact duplicate rows => guaranteed singular!)
    const uint32_t np = 24u;
    Phi6CsrMatrix phi;
    phi.nrows = np;
    phi.ncols = np;
    phi.row_ptr.push_back(0u);
    std::vector<uint32_t> r0_cols;
    std::vector<uint8_t> r0_j;
    std::vector<int32_t> r0_v;
    for (uint32_t r = 0; r < np; ++r) {
        if (r + 1 == np) {
            // Last row = omega_6^2 * row 0 => guarantees singular matrix!
            for (size_t k = 0; k < r0_cols.size(); ++k) {
                phi.cols.push_back(r0_cols[k]);
                phi.j_exp.push_back(static_cast<uint8_t>((r0_j[k] + 2u) % 6u));
                phi.vals.push_back(r0_v[k]);
            }
        } else {
            uint32_t deg = 4u + (static_cast<uint32_t>(rng()) % 4u);
            for (uint32_t k = 0; k < deg; ++k) {
                uint32_t col = static_cast<uint32_t>(rng()) % np;
                uint8_t je = static_cast<uint8_t>(rng() % 6u);
                int32_t val = (rng() & 1u) ? 1 : -1;
                if (r == 0) { r0_cols.push_back(col); r0_j.push_back(je); r0_v.push_back(val); }
                phi.cols.push_back(col);
                phi.j_exp.push_back(je);
                phi.vals.push_back(val);
            }
        }
        phi.row_ptr.push_back(static_cast<uint32_t>(phi.cols.size()));
    }
    auto spmv_phi6_explicit = [&](const U192* ix, U192* oy) {
        for (uint32_t r = 0; r < phi.nrows; ++r) {
            U192 acc = U192::zero();
            for (uint32_t q = phi.row_ptr[r]; q < phi.row_ptr[r + 1]; ++q) {
                U192 term = f192.mul(w6[phi.j_exp[q]], ix[phi.cols[q]]);
                acc = f192.mac_i32(acc, phi.vals[q], term);
            }
            oy[r] = acc;
        }
    };
    std::vector<U192> x192(np), y_2b(np), y_ex(np);
    for (uint32_t i = 0; i < np; ++i) x192[i] = rand_elem_mont_n(f192, rng);
    spmv_phi6_2bucket(f192, phi, m_mont, x192.data(), y_2b.data());
    spmv_phi6_explicit(x192.data(), y_ex.data());
    for (uint32_t i = 0; i < np; ++i) CHECK(y_2b[i].eq(y_ex[i]), "2-bucket Phi_6 == explicit");

    // End-to-end Wiedemann nullspace recovery on Phi_6 matrix over mnt6-159 R
    std::vector<U192> sol192;
    bool ok_p6 = wiedemann_solve_gfr_n(
        f192, np, [&](const U192* ix, U192* oy) { spmv_phi6_2bucket(f192, phi, m_mont, ix, oy); },
        sol192, 0x159ULL);
    CHECK(ok_p6, "Phi_6 U192 Wiedemann nullspace recovered");
    if (ok_p6) {
        spmv_phi6_explicit(sol192.data(), y_ex.data());
        for (uint32_t i = 0; i < np; ++i) CHECK(y_ex[i].is_zero(), "Phi_6 explicit M*x == 0");
    }

    // 4. Batched W=4 AoS Wiedemann on BOTH U192 (mnt6-159 Phi_6) and U384 (ss-384 N)
    constexpr uint32_t W = 4u;
    std::vector<U192> sol192b;
    auto apply_phi6_batch = [&](const U192* ix, U192* oy) {
        for (uint32_t r = 0; r < phi.nrows; ++r) {
            for (uint32_t w = 0; w < W; ++w) {
                U192 a0 = U192::zero(), a1 = U192::zero();
                static constexpr int8_t C0[6] = { 1,  0, -1, -1, 0, 1};
                static constexpr int8_t C1[6] = { 0, -1, -1,  0, 1, 1};
                for (uint32_t q = phi.row_ptr[r]; q < phi.row_ptr[r + 1]; ++q) {
                    const uint8_t je = phi.j_exp[q] % 6u;
                    const int32_t v = phi.vals[q];
                    const U192& xj = ix[static_cast<size_t>(phi.cols[q]) * W + w];
                    if (C0[je] != 0) a0 = mac_signed_i32(f192, a0, C0[je], v, xj);
                    if (C1[je] != 0) a1 = mac_signed_i32(f192, a1, C1[je], v, xj);
                }
                oy[static_cast<size_t>(r) * W + w] = a1.is_zero() ? a0 : f192.add(a0, f192.mul(m_mont, a1));
            }
        }
    };
    bool ok_b192 = wiedemann_solve_batch_gfr_n(f192, np, W, apply_phi6_batch, sol192b, 0xB159ULL);
    CHECK(ok_b192, "batched W=4 U192 Phi_6 Wiedemann solved");
    if (ok_b192) {
        spmv_phi6_explicit(sol192b.data(), y_ex.data());
        for (uint32_t i = 0; i < np; ++i) CHECK(y_ex[i].is_zero(), "batched U192 M*x == 0");
    }

    const MontCtx384 f384 = MontCtx384::make(U384::from_hex(p384_hex[0]));
    const uint32_t n384 = 16u;
    std::vector<std::vector<std::pair<uint32_t, int32_t>>> rows384(n384);
    for (uint32_t r = 0; r + 1 < n384; ++r) {
        for (uint32_t k = 0; k < 4u; ++k) {
            rows384[r].push_back({static_cast<uint32_t>(rng()) % n384, (rng() & 1u) ? 1 : -1});
        }
    }
    rows384[n384 - 1] = rows384[0]; // duplicate row => guaranteed singular over ss-384 N
    auto apply_384_batch = [&](const U384* ix, U384* oy) {
        for (uint32_t r = 0; r < n384; ++r) {
            for (uint32_t w = 0; w < W; ++w) {
                U384 acc = U384::zero();
                for (const auto& [col, val] : rows384[r]) {
                    acc = f384.mac_i32(acc, val, ix[static_cast<size_t>(col) * W + w]);
                }
                oy[static_cast<size_t>(r) * W + w] = acc;
            }
        }
    };
    std::vector<U384> sol384b;
    bool ok_b384 = wiedemann_solve_batch_gfr_n(f384, n384, W, apply_384_batch, sol384b, 0xB384ULL);
    CHECK(ok_b384, "batched W=4 U384 ss-384 Wiedemann solved");
    if (ok_b384) {
        for (uint32_t r = 0; r < n384; ++r) {
            U384 acc = U384::zero();
            for (const auto& [col, val] : rows384[r]) acc = f384.mac_i32(acc, val, sol384b[col]);
            CHECK(acc.is_zero(), "batched U384 M*x == 0");
        }
    }

    // 5. Microbench: branchless 4-bucket Phi_6 SpMV vs branching 2-bucket vs explicit omega_6^j-mul (n=4096, avg_nnz=24)
    const uint32_t nb = 4096u;
    Phi6CsrMatrix pb;
    pb.nrows = nb; pb.ncols = nb; pb.row_ptr.push_back(0u);
    for (uint32_t r = 0; r < nb; ++r) {
        for (uint32_t k = 0; k < 24u; ++k) {
            pb.cols.push_back(static_cast<uint32_t>(rng()) % nb);
            pb.j_exp.push_back(static_cast<uint8_t>(rng() % 6u));
            pb.vals.push_back((k == 0 && (r & 7u) == 0u) ? 3 : ((rng() & 1u) ? 1 : -1)); // exercises overflow list too!
        }
        pb.row_ptr.push_back(static_cast<uint32_t>(pb.cols.size()));
    }
    Phi6BucketCsr pbb = Phi6BucketCsr::from_phi6_csr(pb);
    std::vector<U192> xb(nb), yb1(nb), yb2(nb), yb3(nb);
    for (uint32_t i = 0; i < nb; ++i) xb[i] = rand_elem_mont_n(f192, rng);
    constexpr int iters = 40;
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) spmv_phi6_2bucket(f192, pb, m_mont, xb.data(), yb1.data());
    double s_2b = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto t_b = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) spmv_phi6_branchless(f192, pbb, m_mont, xb.data(), yb3.data());
    double s_4b = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_b).count();
    auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        for (uint32_t r = 0; r < nb; ++r) {
            U192 acc = U192::zero();
            for (uint32_t q = pb.row_ptr[r]; q < pb.row_ptr[r + 1]; ++q) {
                acc = f192.mac_i32(acc, pb.vals[q], f192.mul(w6[pb.j_exp[q]], xb[pb.cols[q]]));
            }
            yb2[r] = acc;
        }
    }
    double s_ex = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    std::vector<U192> xb4(static_cast<size_t>(nb) * 4u), yb4(static_cast<size_t>(nb) * 4u);
    for (uint32_t i = 0; i < nb; ++i) {
        for (uint32_t w = 0; w < 4u; ++w) xb4[static_cast<size_t>(i) * 4u + w] = xb[i];
    }
    constexpr int iters_b4 = 20;
    auto tb4 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters_b4; ++it) {
        spmv_phi6_branchless_batch_sm<3, 4u>(f192, pbb, nullptr, m_mont, xb4.data(), yb4.data());
    }
    double s_b4 = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb4).count();
    double eff_b4 = (s_b4 > 0.0) ? (static_cast<double>(pb.nnz()) * 4.0 * iters_b4) / s_b4 / 1e9 : 0.0;
    for (uint32_t i = 0; i < nb; ++i) {
        CHECK(yb1[i].eq(yb2[i]), "bench 2-bucket == explicit");
        CHECK(yb3[i].eq(yb2[i]), "bench branchless 4-bucket == explicit");
        for (uint32_t w = 0u; w < 4u; ++w) {
            CHECK(yb4[static_cast<size_t>(i) * 4u + w].eq(yb2[i]), "bench batch4 lane == explicit");
        }
    }
    printf("  [bench] Phi_6 U192 batch W=4 (n=%u, eff_nnz=%zu): %.4fs -> %.3f eff-Gnz/s (vs 1-lane %.3f Gnz/s)\n",
           nb, pb.nnz() * 4u, s_b4, eff_b4,
           s_4b > 0.0 ? (static_cast<double>(pb.nnz()) * iters) / s_4b / 1e9 : 0.0);
    // Edge-case coverage: mod.w[0]==1, pow(x,0), to_mont(2^192-1) on mnt6-159 R, mac_i32 INT32_MIN/MAX,
    // and Phi_6 SpMV with v in {0, INT32_MIN} + manual ov_j_exp >= 6.
    {
        MontCtx192 fw1 = MontCtx192::make(U192::from_hex("0x100000000000000000000000000000001"));
        CHECK(fw1.add(fw1.one, fw1.from_i64_mont(-1)).is_zero(), "U192 mod.w[0]==1 1+(-1)");
        U192 two1 = fw1.from_i64_mont(2);
        CHECK(fw1.mul(two1, fw1.inv_mod(two1)).eq(fw1.one), "U192 mod.w[0]==1 inv_mod borrow");
        U192 big192 = {UINT64_MAX, UINT64_MAX, UINT64_MAX};
        U192 bm = f192.to_mont(big192);
        CHECK(f192.pow(bm, U192::zero()).eq(f192.one), "U192 pow(x, 0) == 1");
        CHECK(f192.mul(bm, f192.inv_mod(bm)).eq(f192.one), "U192 to_mont(>=2*mod) inv_mod");
        CHECK(f192.mac_i32(bm, INT32_MIN, f192.one).eq(f192.add(bm, f192.from_i64_mont(INT32_MIN))), "U192 mac INT32_MIN");
        CHECK(f192.mac_i32(bm, INT32_MAX, f192.one).eq(f192.add(bm, f192.from_i64_mont(INT32_MAX))), "U192 mac INT32_MAX");

        Phi6CsrMatrix pe; pe.nrows = 1; pe.ncols = 2; pe.row_ptr = {0, 3};
        pe.cols = {0, 1, 0}; pe.j_exp = {2, 1, 8}; pe.vals = {INT32_MIN, 0, INT32_MIN};
        U192 xe[2] = {f192.one, bm}, ye2b[1], ye4b[1], yeex[1];
        spmv_phi6_2bucket(f192, pe, m_mont, xe, ye2b);
        Phi6BucketCsr peb = Phi6BucketCsr::from_phi6_csr(pe);
        peb.ov_j_exp[1] = 8u; // verify manual ov_j_exp >= 6 normalization
        spmv_phi6_branchless(f192, peb, m_mont, xe, ye4b);
        yeex[0] = f192.add(f192.mac_i32(U192::zero(), INT32_MIN, w6[2]),
                           f192.mac_i32(U192::zero(), INT32_MIN, w6[2]));
        CHECK(ye2b[0].eq(yeex[0]) && ye4b[0].eq(yeex[0]), "Phi_6 INT32_MIN/0/j>=6 exact");

        // Round-trip save_phi6_text / load_phi6_text (matches collect_mnt6_159.py format!)
        std::string p6_tmpl =
            (std::filesystem::temp_directory_path() / "bwc_gfr_test_rt_XXXXXX.phi6").string();
        int p6_fd = mkstemps(p6_tmpl.data(), 5);
        CHECK(p6_fd >= 0, "mkstemps created temp .phi6 file");
        if (p6_fd >= 0) {
            close(p6_fd);
            struct TempFileGuard {
                std::string path;
                ~TempFileGuard() {
                    if (!path.empty()) {
                        std::error_code ec;
                        std::filesystem::remove(path, ec);
                    }
                }
            } p6_guard{p6_tmpl};
            const std::string& p6_tmp = p6_guard.path;
            phi.save_phi6_text(p6_tmp);
            Phi6CsrMatrix phi_rt = Phi6CsrMatrix::load_phi6_text(p6_tmp);
            CHECK(phi_rt.nrows == phi.nrows && phi_rt.ncols == phi.ncols && phi_rt.cols == phi.cols &&
                  phi_rt.j_exp == phi.j_exp && phi_rt.vals == phi.vals && phi_rt.row_ptr == phi.row_ptr,
                  "Phi_6 text round-trip exact");
            // Malformed .phi6 rejection checks (strict parsing, trailing junk, negative col, j>=6, empty row, save invariants)
            auto write_tmp = [&](const char* content) {
                std::ofstream out(p6_tmp, std::ios::trunc);
                out << content;
                out.flush();
                CHECK(out.good(), "write_tmp succeeded");
            };
            write_tmp("# ok with empty row\n2 3 1\n0\n1 2:5:-1\n");
            Phi6CsrMatrix phi_empty_row = Phi6CsrMatrix::load_phi6_text(p6_tmp);
            CHECK(phi_empty_row.nrows == 2 && phi_empty_row.nnz() == 1 && phi_empty_row.row_ptr[1] == 0,
                  "Phi_6 empty row allowed");
            write_tmp("1 2 1\n1 0:1:1abc\n");
            CHECK(throws_exception([&] { Phi6CsrMatrix::load_phi6_text(p6_tmp); }), "Phi_6 trailing suffix rejected");
            write_tmp("1 2 1\n1 -1:1:1\n");
            CHECK(throws_exception([&] { Phi6CsrMatrix::load_phi6_text(p6_tmp); }), "Phi_6 negative col rejected");
            write_tmp("1 2 1\n1 0:6:1\n");
            CHECK(throws_exception([&] { Phi6CsrMatrix::load_phi6_text(p6_tmp); }), "Phi_6 j_exp>=6 rejected");
            write_tmp("1 2 1\n1 0:1:1 extra\n");
            CHECK(throws_exception([&] { Phi6CsrMatrix::load_phi6_text(p6_tmp); }), "Phi_6 trailing token rejected");
            write_tmp("1 2 1 9\n1 0:1:1\n");
            CHECK(throws_exception([&] { Phi6CsrMatrix::load_phi6_text(p6_tmp); }), "Phi_6 bad header rejected");
            write_tmp("0 1 1\n");
            CHECK(throws_exception([&] { Phi6CsrMatrix::load_phi6_text(p6_tmp); }), "Phi_6 zero-dim nonzero nnz rejected");
            // Verify save_phi6_text rejects non-monotonic row_ptr and out-of-range col/j_exp
            Phi6CsrMatrix bad_mono; bad_mono.nrows = 2; bad_mono.ncols = 2; bad_mono.row_ptr = {0, 2, 1};
            bad_mono.cols = {0}; bad_mono.j_exp = {0}; bad_mono.vals = {1};
            CHECK(throws_exception([&] { bad_mono.save_phi6_text(p6_tmp); }), "save_phi6_text non-monotonic rejected");
            Phi6CsrMatrix bad_je; bad_je.nrows = 1; bad_je.ncols = 2; bad_je.row_ptr = {0, 1};
            bad_je.cols = {0}; bad_je.j_exp = {6}; bad_je.vals = {1};
            CHECK(throws_exception([&] { bad_je.save_phi6_text(p6_tmp); }), "save_phi6_text j_exp>=6 rejected");
            // Verify parse_u64_strict_ throws std::runtime_error (not raw std::out_of_range) on huge digits
            write_tmp("99999999999999999999999999999 1 0\n");
            bool caught_rt = false;
            try { (void)Phi6CsrMatrix::load_phi6_text(p6_tmp); }
            catch (const std::runtime_error&) { caught_rt = true; }
            CHECK(caught_rt, "Phi_6 huge integer throws std::runtime_error");

            // DenseSmMatrix<3> round-trip + malformed rejects + fused [Phi_6 | 3-SM] Wiedemann solve
            DenseSmMatrix<3> sm_rt;
            sm_rt.nrows = np; sm_rt.nsm = 3u; sm_rt.mod = mnt_r;
            sm_rt.data.resize(static_cast<size_t>(np) * 3u);
            for (uint32_t r = 0; r < np; ++r) {
                for (uint32_t c = 0; c < 3u; ++c) {
                    sm_rt.data[static_cast<size_t>(r) * 3u + c] =
                        f192.from_mont(rand_elem_mont_n(f192, rng));
                }
            }
            // Save/load exact round-trip using a second temp file guarded by RAII
            std::string sm_tmpl =
                (std::filesystem::temp_directory_path() / "bwc_gfr_test_rt_XXXXXX.sm").string();
            int sm_fd = mkstemps(sm_tmpl.data(), 3);
            CHECK(sm_fd >= 0, "mkstemps created temp .sm file");
            if (sm_fd >= 0) {
                close(sm_fd);
                TempFileGuard sm_guard{sm_tmpl};
                sm_rt.save_sm_text(sm_guard.path);
                DenseSmMatrix<3> sm_ld = DenseSmMatrix<3>::load_sm_text(sm_guard.path);
                CHECK(sm_ld.nrows == sm_rt.nrows && sm_ld.nsm == 3u && sm_ld.mod.eq(mnt_r) &&
                      sm_ld.data.size() == sm_rt.data.size(), "DenseSmMatrix round-trip dims");
                for (size_t i = 0; i < sm_rt.data.size(); ++i) {
                    CHECK(sm_ld.data[i].eq(sm_rt.data[i]), "DenseSmMatrix round-trip val");
                }
                std::ofstream bsm(sm_guard.path, std::ios::trunc);
                bsm << "1 1 0x5\n0x5\n"; bsm.flush();
                CHECK(throws_exception([&] { DenseSmMatrix<3>::load_sm_text(sm_guard.path); }),
                      "load_sm_text entry >= mod rejected");
                std::ofstream bsm2(sm_guard.path, std::ios::trunc);
                bsm2 << "1 1 0x4\n0x1\n"; bsm2.flush();
                CHECK(throws_exception([&] { DenseSmMatrix<3>::load_sm_text(sm_guard.path); }),
                      "load_sm_text even mod rejected");
                std::ofstream bsm3(sm_guard.path, std::ios::trunc);
                bsm3 << "2 2 0x7\n0x1 0x2\n0x3\n"; bsm3.flush();
            CHECK(throws_exception([&] { DenseSmMatrix<3>::load_sm_text(sm_guard.path); }),
                  "load_sm_text truncated row rejected");
            std::ofstream bsm4(sm_guard.path, std::ios::trunc);
            bsm4 << "2 0 0x7\n"; bsm4.flush();
            CHECK(throws_exception([&] { DenseSmMatrix<3>::load_sm_text(sm_guard.path); }),
                  "load_sm_text nsm=0 nrows>0 rejected");
        }
            // Build singular 24x(21+3SM) over mnt6-159 R and solve full right nullspace
            constexpr uint32_t NSM = 3u, NSP = 21u;
            Phi6CsrMatrix psm; psm.nrows = np; psm.ncols = NSP; psm.row_ptr.push_back(0u);
            DenseSmMatrix<3> sm_sq; sm_sq.nrows = np; sm_sq.nsm = NSM; sm_sq.mod = mnt_r;
            sm_sq.data.resize(static_cast<size_t>(np) * NSM);
            for (uint32_t r = 0; r < np; ++r) {
                if (r + 1 == np) {
                    for (uint32_t q = psm.row_ptr[0]; q < psm.row_ptr[1]; ++q) {
                        psm.cols.push_back(psm.cols[q]);
                        psm.j_exp.push_back(static_cast<uint8_t>((psm.j_exp[q] + 2u) % 6u));
                        psm.vals.push_back(psm.vals[q]);
                    }
                    for (uint32_t s = 0; s < NSM; ++s) {
                        sm_sq.data[static_cast<size_t>(r) * NSM + s] =
                            f192.from_mont(f192.mul(w6[2], f192.to_mont(sm_sq.data[s])));
                    }
                } else {
                    for (uint32_t k = 0; k < 5u; ++k) {
                        psm.cols.push_back(static_cast<uint32_t>(rng()) % NSP);
                        psm.j_exp.push_back(static_cast<uint8_t>(rng() % 3u));
                        psm.vals.push_back((k == 0 && (r & 7u) == 0u) ? 3 : ((rng() & 1u) ? 1 : -1));
                    }
                    for (uint32_t s = 0; s < NSM; ++s) {
                        sm_sq.data[static_cast<size_t>(r) * NSM + s] =
                            (r == 1u && s == 1u) ? U192::zero() : f192.from_mont(rand_elem_mont_n(f192, rng));
                    }
                }
                psm.row_ptr.push_back(static_cast<uint32_t>(psm.cols.size()));
            }
            const DenseSmMatrix<3> sm_mont = sm_sq.to_mont_copy(f192);
            const Phi6BucketCsr psm_bkt = Phi6BucketCsr::from_phi6_csr(psm);
            std::vector<U192> xfull(np), y2_sm(np), y4_sm(np), sol_sm;
            for (uint32_t i = 0; i < np; ++i) xfull[i] = rand_elem_mont_n(f192, rng);
            spmv_phi6_2bucket_sm(f192, psm, sm_mont, m_mont, xfull.data(), y2_sm.data());
            spmv_phi6_branchless_sm(f192, psm_bkt, sm_mont, m_mont, xfull.data(), y4_sm.data());
            for (uint32_t i = 0; i < np; ++i) CHECK(y2_sm[i].eq(y4_sm[i]), "2b+SM == 4b+SM");
            // Batched W=4 AoS branchless Phi_6+3SM parity vs 4 independent scalar calls
            std::vector<U192> x4(static_cast<size_t>(np) * 4u), y4b(static_cast<size_t>(np) * 4u);
            for (size_t i = 0; i < x4.size(); ++i) x4[i] = rand_elem_mont_n(f192, rng);
            spmv_phi6_branchless_batch_sm<3, 4u>(f192, psm_bkt, &sm_mont, m_mont, x4.data(), y4b.data());
            for (uint32_t w = 0; w < 4u; ++w) {
                std::vector<U192> xw(np), yw(np);
                for (uint32_t c = 0; c < np; ++c) xw[c] = x4[static_cast<size_t>(c) * 4u + w];
                spmv_phi6_branchless_sm(f192, psm_bkt, sm_mont, m_mont, xw.data(), yw.data());
                for (uint32_t r = 0; r < np; ++r) {
                    CHECK(y4b[static_cast<size_t>(r) * 4u + w].eq(yw[r]), "batched W=4 Phi_6+3SM parity");
                }
            }
            DenseSmMatrix<3> sm_bad; sm_bad.nrows = np + 1u; sm_bad.nsm = 0u; sm_bad.mod = mnt_r;
            CHECK(throws_exception([&] {
                spmv_phi6_branchless_batch_sm<3, 4u>(f192, psm_bkt, &sm_bad, m_mont, x4.data(), y4b.data());
            }), "batch_sm rejects mismatched nrows even with nsm==0");
            bool ok_sm = wiedemann_solve_gfr_n(
                f192, np,
                [&](const U192* ix, U192* oy) {
                    spmv_phi6_branchless_sm(f192, psm_bkt, sm_mont, m_mont, ix, oy);
                },
                sol_sm, 0x15953ULL);
            CHECK(ok_sm, "Phi_6+3SM Wiedemann nullspace solved");
            if (ok_sm) {
                spmv_phi6_2bucket_sm(f192, psm, sm_mont, m_mont, sol_sm.data(), y2_sm.data());
                for (uint32_t i = 0; i < np; ++i) CHECK(y2_sm[i].is_zero(), "Phi_6+3SM M*x == 0");
            }
        }
    }
    printf("  [ok] U192 (mnt6-159 R, 2^192-237), U384 (ss-384 N, 2^384-317), 2b/4b Phi_6, batched W=4\n");
    printf("  [bench] Phi_6 U192 SpMV (n=%u, nnz=%zu): 4b-branchless=%.4fs vs 2b=%.4fs vs explicit=%.4fs (4b=%.2fx vs explicit)\n",
           nb, pb.nnz(), s_4b, s_2b, s_ex, s_4b > 0.0 ? s_ex / s_4b : 0.0);
}

static int verify_phi6_file(const std::string& path, bool has_sm, const std::string& sm_path) {
    try {
        Phi6CsrMatrix m = Phi6CsrMatrix::load_phi6_text(path);
        if (m.nrows == 0 || m.ncols == 0 || m.nnz() == 0) {
            fprintf(stderr, "FAIL: empty .phi6 matrix in %s\n", path.c_str());
            return 1;
        }
        const U192 mnt_r = U192::from_hex("0x248abc9cebcc918727469694bc7f6b835b34c6fd");
        const U192 mnt_m = U192::from_hex("0xa7861529d98d1433ef32");
        const MontCtx192 f = MontCtx192::make(mnt_r);
        const U192 m_mont = f.to_mont(mnt_m);
        const U192 om_mont = f.neg(m_mont);
        U192 w6[6];
        w6[0] = f.one;
        for (int j = 1; j < 6; ++j) w6[j] = f.mul(w6[j - 1], om_mont);
        Phi6BucketCsr b = Phi6BucketCsr::from_phi6_csr(m);
        std::mt19937_64 rng(0x159E2EULL);
        if (has_sm) {
            if (sm_path.empty()) {
                fprintf(stderr, "FAIL: --sm requires a non-empty path\n");
                return 2;
            }
            DenseSmMatrix<3> sm = DenseSmMatrix<3>::load_sm_text(sm_path);
            if (sm.nrows != m.nrows || !sm.mod.eq(mnt_r)) {
                fprintf(stderr, "FAIL: .sm mismatch (nrows=%u/%u or modulus mismatch)\n", sm.nrows, m.nrows);
                return 1;
            }
            DenseSmMatrix<3> sm_mont = sm.to_mont_copy(f);
            const size_t xlen = static_cast<size_t>(m.ncols) + static_cast<size_t>(sm.nsm);
            std::vector<U192> x(xlen), y2(m.nrows), y4(m.nrows);
            for (size_t i = 0; i < xlen; ++i) x[i] = rand_elem_mont_n(f, rng);
            spmv_phi6_2bucket_sm(f, m, sm_mont, m_mont, x.data(), y2.data());
            spmv_phi6_branchless_sm(f, b, sm_mont, m_mont, x.data(), y4.data());
            for (uint32_t i = 0; i < m.nrows; ++i) {
                U192 ref = U192::zero();
                for (uint32_t q = m.row_ptr[i]; q < m.row_ptr[i + 1]; ++q) {
                    ref = f.mac_i32(ref, m.vals[q], f.mul(w6[m.j_exp[q] % 6u], x[m.cols[q]]));
                }
                for (uint32_t s = 0; s < sm.nsm; ++s) {
                    ref = f.add(ref, f.mul(sm_mont.data[static_cast<size_t>(i) * sm.nsm + s], x[m.ncols + s]));
                }
                if (!y2[i].eq(ref) || !y4[i].eq(ref)) {
                    fprintf(stderr, "FAIL: 2b+SM / 4b+SM != explicit at row %u\n", i);
                    return 1;
                }
            }
            printf("[PASS] verified .phi6+.sm %s + %s: %ux(%u+%uSM) (%zu nnz), 2b+SM == 4b+SM == explicit over mnt6-159 R\n",
                   path.c_str(), sm_path.c_str(), m.nrows, m.ncols, sm.nsm, m.nnz());
            return 0;
        }
        std::vector<U192> x(m.ncols), y2(m.nrows), y4(m.nrows);
        for (uint32_t i = 0; i < m.ncols; ++i) x[i] = rand_elem_mont_n(f, rng);
        spmv_phi6_2bucket(f, m, m_mont, x.data(), y2.data());
        spmv_phi6_branchless(f, b, m_mont, x.data(), y4.data());
        for (uint32_t i = 0; i < m.nrows; ++i) {
            if (!y2[i].eq(y4[i])) {
                fprintf(stderr, "FAIL: 2b != 4b mismatch at row %u\n", i);
                return 1;
            }
        }
        printf("[PASS] verified .phi6 %s: %ux%u (%zu nnz), 2b == 4b branchless over mnt6-159 R\n",
               path.c_str(), m.nrows, m.ncols, m.nnz());
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

int main(int argc, char** argv) {
    if (argc > 1) {
        if (std::string(argv[1]) == "--verify-phi6") {
            if (argc == 3) return verify_phi6_file(argv[2], false, "");
            if (argc == 5 && std::string(argv[3]) == "--sm") {
                return verify_phi6_file(argv[2], true, argv[4]);
            }
            fprintf(stderr, "Usage: %s --verify-phi6 <path> [--sm <sm_path>]\n", argv[0]);
            return 2;
        }
        fprintf(stderr, "Unknown argument: %s\nUsage: %s [--verify-phi6 <path> [--sm <sm_path>]]\n", argv[1], argv[0]);
        return 2;
    }
    printf("bwc_gfr test suite:\n");
    test_field_arithmetic();
    test_spmv_and_partitioning();
    test_wiedemann_e2e();
    test_u192_u384_phi6_and_batch();
    bench_cpu_spmv();
    if (g_failures != 0) {
        fprintf(stderr, "FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    printf("ALL CHECKS PASSED\n");
    return 0;
}
