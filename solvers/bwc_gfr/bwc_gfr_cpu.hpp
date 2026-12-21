// Clean-room MIT CPU reference for GF(r) SpMV (naive + density-split/merge-path +
// batched AoS multi-column), dot product, Berlekamp-Massey, and end-to-end
// Wiedemann nullspace recovery over odd primes r < 2^128.
#pragma once

#include "bwc_csr.hpp"

#include <cstdint>
#include <functional>
#include <random>
#include <stdexcept>
#include <vector>

namespace bwc_gfr {

inline void spmv_naive(const MontCtx128& f, const CsrMatrix& m,
                       const U128* x, U128* y) {
    for (uint32_t r = 0; r < m.nrows; ++r) {
        U128 acc = U128::zero();
        for (uint32_t p = m.row_ptr[r]; p < m.row_ptr[r + 1]; ++p) {
            acc = f.mac_i32(acc, m.vals[p], x[m.cols[p]]);
        }
        y[r] = acc;
    }
}

// Host mirror of the GPU density-split + merge-path CSR SpMV kernel.
// Exercises identical merge-path boundary logic across `num_workers` slices.
inline void spmv_partitioned(const MontCtx128& f, const PartitionedCsr& p,
                             const U128* x, U128* y, uint32_t num_workers = 16) {
    std::fill(y, y + p.nrows, U128::zero());

    // Dense rows: 1 row per worker slice
    for (uint32_t dr = 0; dr < p.num_dense(); ++dr) {
        U128 acc = U128::zero();
        for (uint32_t q = p.dense_row_ptr[dr]; q < p.dense_row_ptr[dr + 1]; ++q) {
            acc = f.mac_i32(acc, p.dense_vals[q], x[p.dense_cols[q]]);
        }
        y[p.dense_row_ids[dr]] = acc;
    }

    // Sparse rows: exact merge-path partitioning across num_workers slices
    const uint32_t nsr = p.num_sparse();
    const uint32_t snz = static_cast<uint32_t>(p.sparse_nnz());
    const uint64_t total_work = static_cast<uint64_t>(nsr) + static_cast<uint64_t>(snz);
    if (nsr == 0 || total_work == 0) return;
    if (num_workers == 0) num_workers = 1;

    const uint32_t* row_ends = p.sparse_row_ptr.data() + 1;
    const uint64_t chunk = (total_work + num_workers - 1ULL) / num_workers;

    for (uint32_t wid = 0; wid < num_workers; ++wid) {
        const uint64_t d_start = static_cast<uint64_t>(wid) * chunk;
        if (d_start >= total_work) break;
        const uint64_t d_end = std::min(total_work, d_start + chunk);
        const MergeCoord beg = merge_path_search(d_start, row_ends, nsr, snz);

        uint32_t r = beg.row;
        uint32_t q = beg.nz;
        uint64_t steps = d_end - d_start;
        U128 acc = U128::zero();
        bool have_partial = false;
        uint32_t partial_row = r;

        for (uint64_t s = 0; s < steps; ++s) {
            if (r < nsr && q == row_ends[r]) {
                if (have_partial) {
                    uint32_t out_r = p.sparse_row_ids[partial_row];
                    y[out_r] = f.add(y[out_r], acc);
                    acc = U128::zero();
                    have_partial = false;
                }
                ++r;
            } else if (q < snz) {
                if (!have_partial) {
                    partial_row = r;
                    have_partial = true;
                }
                acc = f.mac_i32(acc, p.sparse_vals[q], x[p.sparse_cols[q]]);
                ++q;
            }
        }
        if (have_partial && !acc.is_zero()) {
            uint32_t out_r = p.sparse_row_ids[partial_row];
            y[out_r] = f.add(y[out_r], acc);
        }
    }
}

// Batched multi-column AoS SpMV: Y[r * W + lane] = sum_j M_{r,j} * X[j * W + lane]
// Mirrors CADO-NFS splitwidth=1 block sweeps with coalesced lane loads.
inline void spmv_batch_aos(const MontCtx128& f, const CsrMatrix& m,
                           const U128* x, U128* y, uint32_t W) {
    for (uint32_t r = 0; r < m.nrows; ++r) {
        U128* yr = y + static_cast<size_t>(r) * W;
        for (uint32_t w = 0; w < W; ++w) yr[w] = U128::zero();
        for (uint32_t q = m.row_ptr[r]; q < m.row_ptr[r + 1]; ++q) {
            const U128* xc = x + static_cast<size_t>(m.cols[q]) * W;
            const int32_t val = m.vals[q];
            for (uint32_t w = 0; w < W; ++w) {
                yr[w] = f.mac_i32(yr[w], val, xc[w]);
            }
        }
    }
}

inline U128 dot_gfr(const MontCtx128& f, const U128* a, const U128* b, uint32_t n) {
    U128 acc = U128::zero();
    for (uint32_t i = 0; i < n; ++i) {
        acc = f.add(acc, f.mul(a[i], b[i]));
    }
    return acc;
}

// Berlekamp-Massey over GF(r) (values in Montgomery form).
// Returns C = [1, c_1, ..., c_L] such that sum_{j=0}^{L} C[j] * s[k-j] == 0 for k >= L.
inline std::vector<U128> berlekamp_massey_gfr(const MontCtx128& f,
                                              const std::vector<U128>& s) {
    std::vector<U128> C = {f.one};
    std::vector<U128> B = {f.one};
    U128 b = f.one;
    size_t L = 0;
    size_t m = 1;
    for (size_t n = 0; n < s.size(); ++n) {
        U128 d = s[n];
        for (size_t i = 1; i <= L; ++i) {
            d = f.add(d, f.mul(C[i], s[n - i]));
        }
        if (d.is_zero()) {
            ++m;
        } else {
            std::vector<U128> T = C;
            U128 coef = f.mul(d, f.inv_mod(b));
            if (C.size() < B.size() + m) C.resize(B.size() + m, U128::zero());
            for (size_t i = 0; i < B.size(); ++i) {
                C[i + m] = f.sub(C[i + m], f.mul(coef, B[i]));
            }
            if (2 * L <= n) {
                L = n + 1 - L;
                B = std::move(T);
                b = d;
                m = 1;
            } else {
                ++m;
            }
        }
    }
    C.resize(L + 1);
    return C;
}

// Full Wiedemann right-nullspace solver: finds nonzero x with M * x == 0 mod r.
// Accepts any SpMV callback so host CPU and device-resident GPU Krylov loops share
// the exact same BM + mksol verification driver.
inline bool wiedemann_solve_gfr(
    const MontCtx128& f, const CsrMatrix& m,
    const std::function<void(const U128*, U128*)>& apply_m,
    std::vector<U128>& out_x, uint64_t seed = 0xC0FFEE1234ULL, int max_trials = 8) {
    if (m.nrows != m.ncols || m.nrows == 0) {
        throw std::invalid_argument("wiedemann_solve_gfr: requires non-empty square matrix");
    }
    const uint32_t n = m.nrows;
    std::mt19937_64 rng(seed);
    std::vector<U128> u(n), v(n), cur(n), nxt(n), w(n), seq(2u * static_cast<size_t>(n));

    // Unbiased rejection sampling in [0, mod) using tight bit masks.
    auto mask_for = [](uint64_t hi_word) -> uint64_t {
        if (hi_word == 0ULL) return 0ULL;
        uint64_t m = hi_word;
        m |= m >> 1;
        m |= m >> 2;
        m |= m >> 4;
        m |= m >> 8;
        m |= m >> 16;
        m |= m >> 32;
        return m;
    };
    const uint64_t hi_mask = mask_for(f.mod.hi);
    const uint64_t lo_mask = f.mod.hi ? ~0ULL : mask_for(f.mod.lo);

    auto rand_vec = [&](std::vector<U128>& vec) {
        for (uint32_t i = 0; i < n; ++i) {
            U128 raw;
            do {
                raw.lo = rng() & lo_mask;
                raw.hi = rng() & hi_mask;
            } while (U128::cmp(raw, f.mod) >= 0);
            vec[i] = f.to_mont(raw);
        }
    };

    auto vec_nonzero = [&](const std::vector<U128>& vec) {
        for (uint32_t i = 0; i < n; ++i) {
            if (!vec[i].is_zero()) return true;
        }
        return false;
    };

    for (int trial = 0; trial < max_trials; ++trial) {
        rand_vec(u);
        rand_vec(v);

        // 1. Krylov sequence: seq[k] = u^T * M^k * v
        cur = v;
        for (size_t k = 0; k < seq.size(); ++k) {
            seq[k] = dot_gfr(f, u.data(), cur.data(), n);
            if (k + 1 < seq.size()) {
                apply_m(cur.data(), nxt.data());
                cur.swap(nxt);
            }
        }

        // 2. Minimal polynomial C(z) = 1 + c_1 z + ... + c_L z^L
        std::vector<U128> C = berlekamp_massey_gfr(f, seq);
        const size_t L = C.size() - 1;
        if (L == 0) continue;

        // Reversed polynomial f(X) = sum_{j=0}^L C[L - j] * X^j annihilates M^k v.
        // Factor out leading power X^d where d = min { j : C[L - j] != 0 }.
        size_t d = 0;
        while (d <= L && C[L - d].is_zero()) ++d;
        if (d > L) continue;

        // 3. mksol: w = sum_{j=d}^L C[L - j] * M^(j - d) * v
        std::fill(w.begin(), w.end(), U128::zero());
        cur = v;
        for (size_t j = d; j <= L; ++j) {
            const U128 coef = C[L - j];
            if (!coef.is_zero()) {
                for (uint32_t i = 0; i < n; ++i) {
                    w[i] = f.add(w[i], f.mul(coef, cur[i]));
                }
            }
            if (j < L) {
                apply_m(cur.data(), nxt.data());
                cur.swap(nxt);
            }
        }

        // 4. Strip remaining factors of M until M * w == 0 with w != 0
        if (!vec_nonzero(w)) continue;
        for (size_t step = 0; step <= d; ++step) {
            apply_m(w.data(), nxt.data());
            if (!vec_nonzero(nxt)) {
                out_x = std::move(w);
                return true;
            }
            w.swap(nxt);
        }
    }
    return false;
}

} // namespace bwc_gfr
