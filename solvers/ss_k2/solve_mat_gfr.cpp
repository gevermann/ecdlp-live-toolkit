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
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

struct PersistentPool {
    uint32_t nworkers = 0;
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::function<void(uint32_t, uint32_t)> fn;
    uint32_t total = 0;
    uint64_t gen = 0;
    uint32_t done = 0;
    bool stop = false;

    explicit PersistentPool(uint32_t t) : nworkers(t > 1 ? t : 0) {
        for (uint32_t w = 0; w < nworkers; ++w) {
            workers.emplace_back([this, w]() {
                uint64_t seen = 0;
                for (;;) {
                    std::function<void(uint32_t, uint32_t)> local_fn;
                    uint32_t local_total = 0;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&]() { return stop || gen != seen; });
                        if (stop) return;
                        seen = gen;
                        local_fn = fn;
                        local_total = total;
                    }
                    uint32_t lo = static_cast<uint32_t>((static_cast<uint64_t>(local_total) * w) / nworkers);
                    uint32_t hi = static_cast<uint32_t>((static_cast<uint64_t>(local_total) * (w + 1)) / nworkers);
                    if (lo < hi) local_fn(lo, hi);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (++done == nworkers) cv_done.notify_one();
                    }
                }
            });
        }
    }
    ~PersistentPool() {
        if (!workers.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_work.notify_all();
            for (auto& th : workers) th.join();
        }
    }
    template <typename Fn>
    void parallel_for(uint32_t n, Fn&& f) {
        if (nworkers == 0 || n < 512) {
            f(0, n);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            fn = std::forward<Fn>(f);
            total = n;
            done = 0;
            ++gen;
        }
        cv_work.notify_all();
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return done == nworkers; });
    }
};

struct SignedCsr {
    uint32_t nrows = 0;
    uint32_t ncols = 0;
    std::vector<uint32_t> row_ptr;
    std::vector<uint32_t> col;
    std::vector<int32_t> val;
};

SignedCsr load_signed_mat(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open mat file: " + path);
    SignedCsr m;
    if (!(in >> m.nrows >> m.ncols)) throw std::runtime_error("bad mat header: " + path);
    m.row_ptr.resize(static_cast<size_t>(m.nrows) + 1, 0);
    for (uint32_t r = 0; r < m.nrows; ++r) {
        uint32_t k = 0;
        if (!(in >> k)) throw std::runtime_error("truncated mat row " + std::to_string(r));
        for (uint32_t j = 0; j < k; ++j) {
            std::string tok;
            if (!(in >> tok)) throw std::runtime_error("truncated mat entry");
            auto sep = tok.find(':');
            if (sep == std::string::npos) throw std::runtime_error("bad mat token: " + tok);
            uint32_t c = static_cast<uint32_t>(std::stoul(tok.substr(0, sep)));
            int32_t v = static_cast<int32_t>(std::stol(tok.substr(sep + 1)));
            if (c >= m.ncols) throw std::runtime_error("mat col out of range");
            if (v != 0) {
                m.col.push_back(c);
                m.val.push_back(v);
            }
        }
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
    std::fprintf(stderr,
                 "[solve_mat_gfr] limbs=%zu nrows=%u ncols=%u nsm=%u dim=%u nnz=%zu threads=%u\n",
                 NLIMBS, mat.nrows, mat.ncols, nsm, d, mat.col.size(), nthreads);

    auto sm_m = sm.to_mont_copy(ctx);
    std::vector<std::vector<uint32_t>> fold_rows(n_eq);
    for (uint32_t r = 0; r < mat.nrows; ++r) {
        fold_rows[r % n_eq].push_back(r);
    }

    PersistentPool pool(nthreads);
    uint64_t spmv_calls = 0;
    auto spmv = [&](const Uint* x, Uint* y) {
        auto worker = [&](uint32_t lo, uint32_t hi) {
            for (uint32_t i = lo; i < hi; ++i) {
                Uint acc = Uint::zero();
                for (uint32_t r : fold_rows[i]) {
                    const uint32_t p0 = mat.row_ptr[r];
                    const uint32_t p1 = mat.row_ptr[r + 1];
                    for (uint32_t p = p0; p < p1; ++p) {
                        const int32_t v = mat.val[p];
                        const Uint& xv = x[mat.col[p]];
                        if (v == 1) {
                            acc = ctx.add(acc, xv);
                        } else if (v == -1) {
                            acc = ctx.sub(acc, xv);
                        } else if (v > 0) {
                            acc = bwc_gfr::mac_signed_i32(ctx, acc, 1, v, xv);
                        } else {
                            acc = bwc_gfr::mac_signed_i32(ctx, acc, -1, -v, xv);
                        }
                    }
                    const size_t base = static_cast<size_t>(r) * nsm;
                    for (uint32_t s = 0; s < nsm; ++s) {
                        acc = ctx.add(acc, ctx.mul(sm_m.data[base + s], x[mat.ncols + s]));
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
            for (uint32_t i = 0; i < n_eq; ++i) fold_rows[i].clear();
            for (uint32_t r = 0; r < mat.nrows; ++r) {
                fold_rows[(r + (r >= n_eq ? shift : 0u)) % n_eq].push_back(r);
            }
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
                const int32_t v = mat.val[p];
                const Uint& xv = cand[mat.col[p]];
                if (v == 1) acc = ctx.add(acc, xv);
                else if (v == -1) acc = ctx.sub(acc, xv);
                else if (v > 0) acc = bwc_gfr::mac_signed_i32(ctx, acc, 1, v, xv);
                else acc = bwc_gfr::mac_signed_i32(ctx, acc, -1, -v, xv);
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
    uint32_t nrows = 0, nsm = 0;
    std::string mod_hex;
    if (!(in >> nrows >> nsm >> mod_hex)) throw std::runtime_error("bad sm header");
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
               : (10 + hi - 'A');
    uint32_t top_bits = 0;
    while (d > 0) { ++top_bits; d >>= 1; }
    return static_cast<uint32_t>((mod_hex.size() - 1) * 4 + top_bits);
}

} // namespace

int main(int argc, char** argv) {
    std::string mat_path, sm_path, out_path;
    uint64_t seed = 0x5EED1234ULL;
    uint32_t nthreads = std::max(1u, std::thread::hardware_concurrency());
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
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
}
