// Zero-dependency C++20 multi-threaded sparse nullspace solver over GF(N) for ss-k2 / Even(4,2).
// Reuses solvers/bwc_gfr/gfr_field_n.hpp (UIntN<NLIMBS>, MontCtxN<NLIMBS>, wiedemann_solve_gfr_n).
//
// Supports modulus bit-lengths up to 384 bits (ss-128 -> 2 limbs, ss-192 -> 3, ss-224/256 -> 4,
// ss-320 -> 5, ss-384 -> 6). Finds a non-trivial right nullspace vector x of [M | SM] mod N,
// verifies all original rows equal 0 mod N, and writes standard-form hex lines.
//
// Usage: solve_mat_gfr --mat <mat_file> --sm <sm_file> --out <sol_file> [--seed <u64>] [--threads <T>]
#include "../bwc_gfr/gfr_field_n.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

// Spin-sense barrier pool (zero mutex/CV/std::function overhead inside tight SpMV loops).
struct PersistentPool {
    uint32_t nworkers = 0;
    std::vector<std::thread> workers;
    alignas(64) std::atomic<uint64_t> gen{0};
    alignas(64) std::atomic<uint32_t> done{0};
    alignas(64) std::atomic<bool> stop{false};
    void (*fn_ptr)(void*, uint32_t, uint32_t) = nullptr;
    void* fn_ctx = nullptr;
    uint32_t total = 0;

    explicit PersistentPool(uint32_t t) : nworkers(t > 1 ? t : 0) {
        for (uint32_t w = 0; w < nworkers; ++w) {
            workers.emplace_back([this, w]() {
                uint64_t seen = 0;
                for (;;) {
                    uint64_t cur_gen = 0;
                    while ((cur_gen = gen.load(std::memory_order_acquire)) == seen) {
                        if (stop.load(std::memory_order_relaxed)) return;
#if defined(__x86_64__) || defined(_M_X64)
                        __builtin_ia32_pause();
#elif defined(__aarch64__)
                        __asm__ volatile("yield");
#endif
                    }
                    seen = cur_gen;
                    if (stop.load(std::memory_order_relaxed)) return;
                    const uint32_t local_total = total;
                    uint32_t lo = static_cast<uint32_t>((static_cast<uint64_t>(local_total) * w) / nworkers);
                    uint32_t hi = static_cast<uint32_t>((static_cast<uint64_t>(local_total) * (w + 1)) / nworkers);
                    if (lo < hi) fn_ptr(fn_ctx, lo, hi);
                    done.fetch_add(1u, std::memory_order_release);
                }
            });
        }
    }
    ~PersistentPool() {
        if (!workers.empty()) {
            stop.store(true, std::memory_order_release);
            gen.fetch_add(1u, std::memory_order_release);
            for (auto& th : workers) th.join();
        }
    }
    template <typename Fn>
    void parallel_for(uint32_t n, Fn&& f) {
        if (nworkers == 0 || n < 512) {
            f(0, n);
            return;
        }
        using FnT = typename std::remove_reference<Fn>::type;
        fn_ctx = static_cast<void*>(&f);
        fn_ptr = [](void* ctx, uint32_t lo, uint32_t hi) {
            (*static_cast<FnT*>(ctx))(lo, hi);
        };
        total = n;
        done.store(0u, std::memory_order_relaxed);
        gen.fetch_add(1u, std::memory_order_release);
        while (done.load(std::memory_order_acquire) < nworkers) {
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#elif defined(__aarch64__)
            __asm__ volatile("yield");
#endif
        }
    }
};

struct SignedCsr {
    uint32_t nrows = 0;
    uint32_t ncols = 0;
    std::vector<uint32_t> row_ptr;
    std::vector<uint32_t> col;
    std::vector<int32_t> val;
};

static uint32_t parse_u32_strict(const std::string& tok, const char* what) {
    if (tok.empty()) throw std::runtime_error(std::string("empty ") + what);
    for (char c : tok) {
        if (c < '0' || c > '9') throw std::runtime_error(std::string("invalid ") + what + ": " + tok);
    }
    size_t pos = 0;
    unsigned long long v = 0ULL;
    try {
        v = std::stoull(tok, &pos, 10);
    } catch (const std::exception&) {
        throw std::runtime_error(std::string("out-of-range ") + what + ": " + tok);
    }
    if (pos != tok.size() || v > static_cast<unsigned long long>(UINT32_MAX)) {
        throw std::runtime_error(std::string("out-of-range ") + what + ": " + tok);
    }
    return static_cast<uint32_t>(v);
}

static int32_t parse_i32_strict(const std::string& tok, const char* what) {
    if (tok.empty()) throw std::runtime_error(std::string("empty ") + what);
    size_t start = (tok[0] == '-' || tok[0] == '+') ? 1u : 0u;
    if (start == tok.size()) throw std::runtime_error(std::string("invalid ") + what + ": " + tok);
    for (size_t i = start; i < tok.size(); ++i) {
        if (tok[i] < '0' || tok[i] > '9') throw std::runtime_error(std::string("invalid ") + what + ": " + tok);
    }
    size_t pos = 0;
    long long v = 0LL;
    try {
        v = std::stoll(tok, &pos, 10);
    } catch (const std::exception&) {
        throw std::runtime_error(std::string("out-of-range ") + what + ": " + tok);
    }
    if (pos != tok.size() || v < static_cast<long long>(INT32_MIN) || v > static_cast<long long>(INT32_MAX)) {
        throw std::runtime_error(std::string("out-of-range ") + what + ": " + tok);
    }
    return static_cast<int32_t>(v);
}

static bool next_non_comment_line(std::ifstream& in, std::string& out) {
    std::string line;
    while (std::getline(in, line)) {
        size_t s = line.find_first_not_of(" \t\r\n");
        if (s == std::string::npos || line[s] == '#') continue;
        out = line.substr(s);
        return true;
    }
    return false;
}

SignedCsr load_signed_mat(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open mat file: " + path);
    SignedCsr m;
    std::string line;
    if (!next_non_comment_line(in, line)) throw std::runtime_error("bad mat header: " + path);
    {
        std::istringstream iss(line);
        std::string t_nr, t_nc, extra;
        if (!(iss >> t_nr >> t_nc) || (iss >> extra)) throw std::runtime_error("bad mat header: " + path);
        m.nrows = parse_u32_strict(t_nr, "nrows");
        m.ncols = parse_u32_strict(t_nc, "ncols");
    }
    m.row_ptr.resize(static_cast<size_t>(m.nrows) + 1, 0);
    for (uint32_t r = 0; r < m.nrows; ++r) {
        if (!next_non_comment_line(in, line)) throw std::runtime_error("truncated mat row " + std::to_string(r));
        std::istringstream iss(line);
        std::string t_k;
        if (!(iss >> t_k)) throw std::runtime_error("truncated mat row " + std::to_string(r));
        const uint32_t k = parse_u32_strict(t_k, "row_len");
        for (uint32_t j = 0; j < k; ++j) {
            std::string tok;
            if (!(iss >> tok)) throw std::runtime_error("truncated mat entry");
            auto sep = tok.find(':');
            uint32_t c = 0;
            int32_t v = 1;
            if (sep == std::string::npos) {
                c = parse_u32_strict(tok, "mat col");
            } else {
                if (tok.find(':', sep + 1) != std::string::npos) throw std::runtime_error("bad mat token: " + tok);
                c = parse_u32_strict(tok.substr(0, sep), "mat col");
                v = parse_i32_strict(tok.substr(sep + 1), "mat val");
            }
            if (c >= m.ncols) throw std::runtime_error("mat col out of range");
            if (v != 0) {
                m.col.push_back(c);
                m.val.push_back(v);
            }
        }
        std::string extra;
        if (iss >> extra) throw std::runtime_error("unexpected trailing mat token at row " + std::to_string(r));
        m.row_ptr[r + 1] = static_cast<uint32_t>(m.col.size());
    }
    return m;
}

template <size_t NLIMBS>
static int solve_for_limbs(
    const SignedCsr& mat,
    const std::string& sm_path,
    const std::string& out_path,
    uint64_t seed,
    uint32_t nthreads)
{
    using Uint = bwc_gfr::UIntN<NLIMBS>;
    using Ctx = bwc_gfr::MontCtxN<NLIMBS>;

    auto t0 = std::chrono::steady_clock::now();
    auto sm = bwc_gfr::DenseSmMatrix<NLIMBS>::load_sm_text(sm_path);
    if (sm.nrows != mat.nrows) {
        throw std::runtime_error("row count mismatch between mat and sm");
    }
    const Ctx ctx = Ctx::make(sm.mod);
    const uint32_t nsm = sm.nsm;
    const uint32_t d = mat.ncols + nsm;
    if (nsm == 0) throw std::runtime_error("sm must have >= 1 column");
    if (mat.nrows < d) {
        throw std::runtime_error("underdetermined matrix: nrows < ncols + nsm");
    }
    // Fold any excess rows r >= d into row (r % d) with weight 1 (preserves every true nullspace vector x).
    // For Wiedemann square nullspace, if the system has >= d independent rows and rank == d - 1,
    // one folded combination gives rank == d - 1 directly!
    // To guarantee nullity == 1 when nrows == d + excess, keep d - 1 distinct rows and sum excess
    // into the last row (leaving 1 zero-sum row or simply keeping d-1 rows + 1 zero row!).
    // Keeping `n_eq = d - 1` rows guarantees dim(ker(M_sq)) >= 1 EVEN when the full matrix is overdetermined!
    const uint32_t n_eq = d - 1;
    if (n_eq == 0) throw std::runtime_error("system must have dim >= 2 (n_eq >= 1)");
    std::fprintf(stderr,
                 "[solve_mat_gfr] limbs=%zu nrows=%u ncols=%u nsm=%u dim=%u nnz=%zu threads=%u\n",
                 NLIMBS, mat.nrows, mat.ncols, nsm, d, mat.col.size(), nthreads);

    auto sm_m = sm.to_mont_copy(ctx);
    // Flatten folded rows into a single contiguous CSR (cancelling duplicate columns)
    // and pre-sum folded SM rows, pre-converting |val| > 2 into Montgomery form once.
    struct FoldedRow {
        std::vector<uint32_t> rp, col;
        std::vector<int32_t> val;
        std::vector<Uint> val_mont;   // valid when |val| > 2 (avoids to_mont inside SpMV)
        std::vector<Uint> sm_sum;     // n_eq * nsm
        std::vector<uint8_t> sm_nz;   // 1 if sm_sum != 0
    };
    FoldedRow fcsr;
    auto rebuild_folded = [&](uint32_t shift) {
        fcsr.rp.assign(static_cast<size_t>(n_eq) + 1u, 0u);
        fcsr.col.clear();
        fcsr.val.clear();
        fcsr.val_mont.clear();
        fcsr.sm_sum.assign(static_cast<size_t>(n_eq) * nsm, Uint::zero());
        fcsr.sm_nz.assign(static_cast<size_t>(n_eq) * nsm, 0u);
        std::vector<std::vector<uint32_t>> fold_rows(n_eq);
        for (uint32_t r = 0; r < mat.nrows; ++r) {
            const uint64_t rr = static_cast<uint64_t>(r) + (r >= n_eq ? static_cast<uint64_t>(shift) : 0ULL);
            fold_rows[static_cast<uint32_t>(rr % n_eq)].push_back(r);
        }
        std::unordered_map<uint32_t, Uint> col_acc;
        std::unordered_map<uint32_t, int64_t> col_i64;
        std::unordered_map<uint32_t, bool> col_exact_i64;
        std::vector<uint32_t> cols_ord;
        for (uint32_t i = 0; i < n_eq; ++i) {
            col_acc.clear(); col_i64.clear(); col_exact_i64.clear(); cols_ord.clear();
            const size_t sbase = static_cast<size_t>(i) * nsm;
            for (uint32_t r : fold_rows[i]) {
                const uint32_t p0 = mat.row_ptr[r];
                const uint32_t p1 = mat.row_ptr[r + 1];
                for (uint32_t p = p0; p < p1; ++p) {
                    uint32_t c = mat.col[p];
                    int32_t v = mat.val[p];
                    auto it = col_i64.find(c);
                    if (it == col_i64.end()) {
                        col_i64.emplace(c, static_cast<int64_t>(v));
                        col_exact_i64.emplace(c, true);
                        col_acc.emplace(c, ctx.from_i64_mont(static_cast<int64_t>(v)));
                        cols_ord.push_back(c);
                    } else {
                        // Overflow-safe exact Montgomery accumulation alongside i64 fast path.
                        col_acc[c] = ctx.add(col_acc[c], ctx.from_i64_mont(static_cast<int64_t>(v)));
                        if (col_exact_i64[c]) {
                            int64_t cur = it->second;
                            int64_t addv = static_cast<int64_t>(v);
                            if ((addv > 0 && cur > INT32_MAX - addv) || (addv < 0 && cur < INT32_MIN - addv)) {
                                col_exact_i64[c] = false;
                            } else {
                                it->second = cur + addv;
                            }
                        }
                    }
                }
                const size_t rbase = static_cast<size_t>(r) * nsm;
                for (uint32_t s = 0; s < nsm; ++s) {
                    fcsr.sm_sum[sbase + s] = ctx.add(fcsr.sm_sum[sbase + s], sm_m.data[rbase + s]);
                }
            }
            std::sort(cols_ord.begin(), cols_ord.end());
            for (uint32_t c : cols_ord) {
                const Uint& vm = col_acc[c];
                if (vm.is_zero()) continue;
                int32_t sv = 0;
                if (col_exact_i64[c]) {
                    int64_t v64 = col_i64[c];
                    if (v64 >= -2 && v64 <= 2) sv = static_cast<int32_t>(v64);
                }
                fcsr.col.push_back(c);
                fcsr.val.push_back(sv);   // 0 denotes general Montgomery constant in val_mont
                fcsr.val_mont.push_back(vm);
            }
            for (uint32_t s = 0; s < nsm; ++s) {
                fcsr.sm_nz[sbase + s] = fcsr.sm_sum[sbase + s].is_zero() ? 0u : 1u;
            }
            fcsr.rp[i + 1u] = static_cast<uint32_t>(fcsr.col.size());
        }
    };
    rebuild_folded(0u);

    PersistentPool pool(nthreads);
    uint64_t spmv_calls = 0;
    auto spmv = [&](const Uint* x, Uint* y) {
        auto worker = [&](uint32_t lo, uint32_t hi) {
            for (uint32_t i = lo; i < hi; ++i) {
                Uint acc = Uint::zero();
                const uint32_t p0 = fcsr.rp[i];
                const uint32_t p1 = fcsr.rp[i + 1u];
                for (uint32_t p = p0; p < p1; ++p) {
                    const Uint& xv = x[fcsr.col[p]];
                    const int32_t v = fcsr.val[p];
                    if (v == 1) acc = ctx.add(acc, xv);
                    else if (v == -1) acc = ctx.sub(acc, xv);
                    else if (v == 2) acc = ctx.add(acc, ctx.add(xv, xv));
                    else if (v == -2) acc = ctx.sub(acc, ctx.add(xv, xv));
                    else acc = ctx.add(acc, ctx.mul(xv, fcsr.val_mont[p]));
                }
                const size_t sbase = static_cast<size_t>(i) * nsm;
                for (uint32_t s = 0; s < nsm; ++s) {
                    if (fcsr.sm_nz[sbase + s]) {
                        acc = ctx.add(acc, ctx.mul(fcsr.sm_sum[sbase + s], x[mat.ncols + s]));
                    }
                }
                y[i] = acc;
            }
        };
        pool.parallel_for(n_eq, worker);
        // Row d-1 is identically zero so M_sq is square (d x d) with guaranteed nullity >= 1.
        y[d - 1] = Uint::zero();
        if ((++spmv_calls % 5000ULL) == 0ULL) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "[solve_mat_gfr] spmv=%llu (%.1fs)\n",
                         static_cast<unsigned long long>(spmv_calls), dt);
        }
    };

    std::vector<Uint> x_full;
    bool ok = false;
    std::mt19937_64 rng(seed);
    for (int attempt = 0; attempt < 4 && !ok; ++attempt) {
        if (attempt > 0) {
            std::fprintf(stderr, "[solve_mat_gfr] retry attempt %d...\n", attempt);
            uint32_t shift = static_cast<uint32_t>(rng() % n_eq);
            rebuild_folded(shift);
        }
        std::vector<Uint> cand;
        if (!bwc_gfr::wiedemann_solve_gfr_n<NLIMBS>(ctx, d, spmv, cand, seed + static_cast<uint64_t>(attempt))) {
            continue;
        }
        // Verify ALL original rows == 0 mod N (rejects accidental rank-drop vectors if excess exists)
        uint32_t bad_rows = 0;
        for (uint32_t r = 0; r < mat.nrows; ++r) {
            Uint acc = Uint::zero();
            for (uint32_t p = mat.row_ptr[r]; p < mat.row_ptr[r + 1]; ++p) {
                acc = ctx.mac_i32(acc, mat.val[p], cand[mat.col[p]]);
            }
            const size_t base = static_cast<size_t>(r) * nsm;
            for (uint32_t s = 0; s < nsm; ++s) {
                acc = ctx.add(acc, ctx.mul(sm_m.data[base + s], cand[mat.ncols + s]));
            }
            if (!acc.is_zero()) {
                ++bad_rows;
            }
        }
        bool nz_sm = false;
        for (uint32_t s = 0; s < nsm; ++s) {
            if (!cand[mat.ncols + s].is_zero()) nz_sm = true;
        }
        if (bad_rows == 0 && nz_sm) {
            x_full = std::move(cand);
            ok = true;
        } else {
            std::fprintf(stderr, "[solve_mat_gfr] attempt %d rejected (bad_rows=%u nz_sm=%d)\n",
                         attempt, bad_rows, nz_sm ? 1 : 0);
        }
    }
    if (!ok) {
        throw std::runtime_error("wiedemann_solve_gfr_n failed to find a verified full-matrix nullspace vector");
    }

    std::ofstream out(out_path);
    if (!out) throw std::runtime_error("cannot write solution: " + out_path);
    for (uint32_t c = 0; c < d; ++c) {
        Uint std_v = ctx.from_mont(x_full[c]);
        out << std_v.to_hex() << "\n";
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[solve_mat_gfr] PASS! Verified %u/%u rows == 0 mod N in %.2fs -> %s\n",
                 mat.nrows, mat.nrows, dt, out_path.c_str());
    return 0;
}

uint32_t peek_mod_bits(const std::string& sm_path) {
    std::ifstream in(sm_path);
    if (!in) throw std::runtime_error("cannot open sm file: " + sm_path);
    std::string line;
    if (!next_non_comment_line(in, line)) throw std::runtime_error("bad sm header");
    std::istringstream iss(line);
    std::string t_nr, t_nsm, mod_hex, extra;
    if (!(iss >> t_nr >> t_nsm >> mod_hex) || (iss >> extra)) throw std::runtime_error("bad sm header");
    (void)parse_u32_strict(t_nr, "sm nrows");
    (void)parse_u32_strict(t_nsm, "sm nsm");
    if (mod_hex.size() >= 2 && mod_hex[0] == '0' && (mod_hex[1] == 'x' || mod_hex[1] == 'X')) {
        mod_hex = mod_hex.substr(2);
    }
    size_t i = 0;
    while (i + 1 < mod_hex.size() && mod_hex[i] == '0') ++i;
    mod_hex = mod_hex.substr(i);
    if (mod_hex.empty()) throw std::runtime_error("empty modulus");
    char hi = mod_hex[0];
    uint32_t d = (hi >= '0' && hi <= '9') ? (hi - '0')
               : (hi >= 'a' && hi <= 'f') ? (10 + hi - 'a')
               : (hi >= 'A' && hi <= 'F') ? (10 + hi - 'A')
               : throw std::runtime_error("invalid hex digit in modulus");
    uint32_t top_bits = 0;
    while (d > 0) { ++top_bits; d >>= 1; }
    return static_cast<uint32_t>((mod_hex.size() - 1) * 4 + top_bits);
}

static int cmd_selftest() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / ("solve_mat_gfr_test_" + std::to_string(static_cast<long>(::getpid())));
    fs::create_directories(tmp_dir);
    struct Cleanup { fs::path p; ~Cleanup() { std::error_code ec; fs::remove_all(p, ec); } } cleanup{tmp_dir};

    // 1. Test # header comments + bare col tokens (without :1) + 6-limb ss-384 solve
    const fs::path mat_p = tmp_dir / "t.mat";
    const fs::path sm_p = tmp_dir / "t.sm";
    const fs::path sol_p = tmp_dir / "t.sol";
    // Planted 4 x (1 + 3SM) consistent system mod ss-384 N with bare token `0` and explicit `0:2`, `0:-1`
    const std::string n_hex = "0x2ebb04cb221d0d827fdac7be96f4de978b6c3459a3a78a7472b2a92c36e5518303797299551f811f569f1faedd0c48e3";
    // Choose x = [10, 1, 2, 3] mod N, so row sum = w*10 + s0*1 + s1*2 + s2*3 == 0 mod N
    // Row 0: bare `0` (w=1), sm=[?, 1, 1] -> s0 = N - (10 + 2 + 3) = N - 15
    // Row 1: `0:-1` (w=-1), sm=[?, 2, 1] -> s0 = 10 - 4 - 3 = 3
    // Row 2: `0:2` (w=2), sm=[?, 1, 2] -> s0 = N - (20 + 2 + 6) = N - 28
    // Row 3: bare `0` (w=1), sm=[?, 0, 1] -> s0 = N - 13
    using U6 = bwc_gfr::UIntN<6>;
    auto sub_from_n = [&](uint64_t k) {
        U6 n = U6::from_hex(n_hex);
        uint64_t bw = k;
        for (size_t i = 0; i < 6; ++i) {
            uint64_t prev = n.w[i];
            n.w[i] -= bw;
            bw = (prev < bw) ? 1ULL : 0ULL;
        }
        return n.to_hex();
    };
    {
        std::ofstream fm(mat_p);
        fm << "# comment header from filter_ss384\n";
        fm << "4 1\n";
        fm << "1 0\n";
        fm << "1 0:-1\n";
        fm << "1 0:2\n";
        fm << "1 0\n";
    }
    {
        std::ofstream fs_(sm_p);
        fs_ << "# SM comment header from filter_ss384\n";
        fs_ << "4 3 " << n_hex << "\n";
        fs_ << sub_from_n(15) << " 0x1 0x1\n";
        fs_ << "0x3 0x2 0x1\n";
        fs_ << sub_from_n(28) << " 0x1 0x2\n";
        fs_ << sub_from_n(13) << " 0x0 0x1\n";
    }
    if (peek_mod_bits(sm_p.string()) != 382u) throw std::runtime_error("selftest: peek_mod_bits != 382");
    auto mat = load_signed_mat(mat_p.string());
    if (mat.nrows != 4u || mat.ncols != 1u || mat.val[0] != 1 || mat.val[1] != -1 || mat.val[2] != 2 || mat.val[3] != 1) {
        throw std::runtime_error("selftest: load_signed_mat failed on bare tokens / comments");
    }
    if (solve_for_limbs<6>(mat, sm_p.string(), sol_p.string(), 0x1234ULL, 2u) != 0) {
        throw std::runtime_error("selftest: solve_for_limbs<6> failed");
    }

    // 2. Regression test: INT32_MIN (-2147483648) coefficient without signed negation UB
    {
        const fs::path min_mat_p = tmp_dir / "int32_min.mat";
        const fs::path min_sm_p = tmp_dir / "int32_min.sm";
        const fs::path min_sol_p = tmp_dir / "int32_min.sol";
        // Choose x = [1, 1, 1, 1] mod N:
        // Row 0: -2147483648 * x0 + s0*1 + 0*1 + 0*1 == 0 => s0 = 2147483648 mod N
        // Rows 1..3: x0 - 1*s1 == 0, etc. (rank 3, solution proportional to [1, 1, 1, 1])
        {
            std::ofstream fm(min_mat_p);
            fm << "4 1\n";
            fm << "1 0:-2147483648\n";
            fm << "1 0\n";
            fm << "1 0:2\n";
            fm << "1 0:-3\n";
        }
        {
            std::ofstream fs_(min_sm_p);
            fs_ << "4 3 " << n_hex << "\n";
            fs_ << "0x80000000 0x0 0x0\n";
            fs_ << sub_from_n(1) << " 0x0 0x0\n";
            fs_ << "0x0 " << sub_from_n(2) << " 0x0\n";
            fs_ << "0x0 0x0 0x3\n";
        }
        auto min_mat = load_signed_mat(min_mat_p.string());
        if (min_mat.val[0] != INT32_MIN) throw std::runtime_error("selftest: INT32_MIN parse mismatch");
        if (solve_for_limbs<6>(min_mat, min_sm_p.string(), min_sol_p.string(), 0x5678ULL, 2u) != 0) {
            throw std::runtime_error("selftest: INT32_MIN solve_for_limbs<6> failed");
        }
    }

    // 3. Reject int32_t overflow/truncation in mat weights
    for (const char* bad_w : {"2147483648", "-2147483649", "4294967296"}) {
        const fs::path bad_p = tmp_dir / "bad.mat";
        {
            std::ofstream fm(bad_p);
            fm << "1 1\n1 0:" << bad_w << "\n";
        }
        bool threw = false;
        try {
            (void)load_signed_mat(bad_p.string());
        } catch (const std::exception&) {
            threw = true;
        }
        if (!threw) throw std::runtime_error(std::string("selftest: failed to reject out-of-range weight ") + bad_w);
    }
    std::fprintf(stderr, "[PASS] solve_mat_gfr selftest: # headers, bare col tokens, INT32_MIN, int32 range guard & 6-limb solve OK!\n");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string mat_path, sm_path, out_path;
        uint64_t seed = 0x5EED1234ULL;
        uint32_t nthreads = std::max(1u, std::thread::hardware_concurrency());
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--selftest" || a == "selftest") return cmd_selftest();
            if (a == "--mat" && i + 1 < argc) mat_path = argv[++i];
            else if (a == "--sm" && i + 1 < argc) sm_path = argv[++i];
            else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
            else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
            else if (a == "--threads" && i + 1 < argc) nthreads = static_cast<uint32_t>(std::stoul(argv[++i]));
            else {
                std::fprintf(stderr, "Usage: %s --mat <m> --sm <s> --out <x> [--seed k] [--threads T]\n", argv[0]);
                return 2;
            }
        }
        if (mat_path.empty() || sm_path.empty() || out_path.empty()) {
            std::fprintf(stderr, "ERROR: --mat, --sm, and --out are required\n");
            return 2;
        }
        uint32_t mbits = peek_mod_bits(sm_path);
        auto mat = load_signed_mat(mat_path);
        if (mbits <= 128) return solve_for_limbs<2>(mat, sm_path, out_path, seed, nthreads);
        if (mbits <= 192) return solve_for_limbs<3>(mat, sm_path, out_path, seed, nthreads);
        if (mbits <= 256) return solve_for_limbs<4>(mat, sm_path, out_path, seed, nthreads);
        if (mbits <= 320) return solve_for_limbs<5>(mat, sm_path, out_path, seed, nthreads);
        if (mbits <= 384) return solve_for_limbs<6>(mat, sm_path, out_path, seed, nthreads);
        throw std::runtime_error("modulus > 384 bits unsupported: " + std::to_string(mbits));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
