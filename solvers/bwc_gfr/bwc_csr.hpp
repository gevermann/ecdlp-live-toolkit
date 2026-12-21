// Clean-room MIT sparse signed-weight CSR matrix representation and
// density-split + merge-path partitioning for GF(r) Block Wiedemann.
//
// Design acknowledgments (no external code copied):
//   - Merge-path nonzero partitioning idea: msieve_nfsathome (Public Domain).
//   - Density-split kernel dispatch idea: CUDA-MPQS (arXiv:2610.07126, LGPL-3.0).
//   - Simultaneous M / M^T CSR residency idea: cado-nfs-modern (LGPL-2.1).
#pragma once

#include "gfr_field.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace bwc_gfr {

struct CsrEntry {
    uint32_t col;
    int32_t val; // signed integer weight (fast-path for +-1, +-2)
};

struct MergeCoord {
    uint32_t row;
    uint32_t nz;
};

struct CsrMatrix {
    uint32_t nrows = 0;
    uint32_t ncols = 0;
    std::vector<uint32_t> row_ptr; // length nrows + 1
    std::vector<uint32_t> cols;    // SoA for coalesced GPU loads
    std::vector<int32_t> vals;     // SoA matching cols

    uint64_t nnz() const { return static_cast<uint64_t>(cols.size()); }

    static CsrMatrix from_rows(uint32_t nrows, uint32_t ncols,
                               const std::vector<std::vector<CsrEntry>>& rows) {
        if (rows.size() != nrows) {
            throw std::invalid_argument("from_rows: row count mismatch");
        }
        CsrMatrix m;
        m.nrows = nrows;
        m.ncols = ncols;
        m.row_ptr.assign(nrows + 1, 0);
        uint64_t total = 0;
        for (uint32_t r = 0; r < nrows; ++r) total += rows[r].size();
        if (total > UINT32_MAX) throw std::overflow_error("from_rows: nnz exceeds uint32");
        m.cols.reserve(static_cast<size_t>(total));
        m.vals.reserve(static_cast<size_t>(total));
        for (uint32_t r = 0; r < nrows; ++r) {
            m.row_ptr[r] = static_cast<uint32_t>(m.cols.size());
            for (const auto& e : rows[r]) {
                if (e.col >= ncols) throw std::out_of_range("from_rows: col out of range");
                if (e.val == 0) continue;
                m.cols.push_back(e.col);
                m.vals.push_back(e.val);
            }
        }
        m.row_ptr[nrows] = static_cast<uint32_t>(m.cols.size());
        return m;
    }

    CsrMatrix transpose() const {
        CsrMatrix t;
        t.nrows = ncols;
        t.ncols = nrows;
        t.row_ptr.assign(ncols + 1, 0);
        for (uint32_t c : cols) t.row_ptr[c + 1]++;
        for (uint32_t c = 0; c < ncols; ++c) t.row_ptr[c + 1] += t.row_ptr[c];
        std::vector<uint32_t> cur(t.row_ptr.begin(), t.row_ptr.end());
        t.cols.resize(cols.size());
        t.vals.resize(vals.size());
        for (uint32_t r = 0; r < nrows; ++r) {
            for (uint32_t p = row_ptr[r]; p < row_ptr[r + 1]; ++p) {
                uint32_t dst = cur[cols[p]]++;
                t.cols[dst] = r;
                t.vals[dst] = vals[p];
            }
        }
        return t;
    }

    static uint32_t parse_u32_strict(const std::string& tok, const char* what) {
        if (tok.empty()) {
            throw std::runtime_error(std::string("load_sparse_text: invalid ") + what);
        }
        for (char c : tok) {
            if (c < '0' || c > '9') {
                throw std::runtime_error(std::string("load_sparse_text: invalid ") + what);
            }
        }
        size_t pos = 0;
        unsigned long long v = std::stoull(tok, &pos, 10);
        if (pos != tok.size() || v > UINT32_MAX) {
            throw std::runtime_error(std::string("load_sparse_text: out-of-range ") + what);
        }
        return static_cast<uint32_t>(v);
    }

    static int32_t parse_i32_strict(const std::string& tok) {
        if (tok.empty()) throw std::runtime_error("load_sparse_text: empty weight");
        size_t start = (tok[0] == '-') ? 1u : 0u;
        if (start == tok.size()) throw std::runtime_error("load_sparse_text: invalid weight");
        for (size_t i = start; i < tok.size(); ++i) {
            if (tok[i] < '0' || tok[i] > '9') {
                throw std::runtime_error("load_sparse_text: invalid weight");
            }
        }
        size_t pos = 0;
        long long v = std::stoll(tok, &pos, 10);
        if (pos != tok.size() || v < INT32_MIN || v > INT32_MAX) {
            throw std::runtime_error("load_sparse_text: out-of-range weight");
        }
        return static_cast<int32_t>(v);
    }

    static void trim_line(std::string& line) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
            line.pop_back();
        }
        size_t lead = 0;
        while (lead < line.size() && (line[lead] == ' ' || line[lead] == '\t')) ++lead;
        if (lead > 0) line.erase(0, lead);
    }

    // CADO-like sparse text matrix loader:
    //   Line 1: <nrows> <ncols>
    //   Next nrows lines: <k> <col_0>[:<val_0>] <col_1>[:<val_1>] ...
    // Default weight when :<val> is omitted is +1. Lines starting with '#' are skipped.
    static CsrMatrix load_sparse_text(const std::string& path) {
        std::ifstream in(path);
        if (!in) throw std::runtime_error("load_sparse_text: cannot open " + path);
        std::string line;
        uint32_t nrows = 0, ncols = 0;
        bool got_header = false;
        while (std::getline(in, line)) {
            trim_line(line);
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            std::string t_rows, t_cols, extra;
            if (!(iss >> t_rows >> t_cols) || (iss >> extra)) {
                throw std::runtime_error("load_sparse_text: bad header line");
            }
            nrows = parse_u32_strict(t_rows, "nrows");
            ncols = parse_u32_strict(t_cols, "ncols");
            got_header = true;
            break;
        }
        if (!got_header) throw std::runtime_error("load_sparse_text: missing header line");
        if (nrows > (1u << 28)) throw std::runtime_error("load_sparse_text: nrows exceeds safety cap");
        std::vector<std::vector<CsrEntry>> rows;
        rows.reserve(nrows);
        while (rows.size() < nrows && std::getline(in, line)) {
            trim_line(line);
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            std::string t_k;
            if (!(iss >> t_k)) throw std::runtime_error("load_sparse_text: bad row count");
            uint32_t k = parse_u32_strict(t_k, "row degree");
            std::vector<CsrEntry> row;
            row.reserve(std::min<uint32_t>(std::min<uint32_t>(k, ncols), 1024u));
            for (uint32_t j = 0; j < k; ++j) {
                std::string tok;
                if (!(iss >> tok)) throw std::runtime_error("load_sparse_text: truncated row");
                size_t colon = tok.find(':');
                uint32_t col = 0;
                int32_t val = 1;
                if (colon == std::string::npos) {
                    col = parse_u32_strict(tok, "col");
                } else {
                    col = parse_u32_strict(tok.substr(0, colon), "col");
                    val = parse_i32_strict(tok.substr(colon + 1));
                }
                row.push_back({col, val});
            }
            std::string extra;
            if (iss >> extra) throw std::runtime_error("load_sparse_text: unexpected trailing token");
            rows.push_back(std::move(row));
        }
        if (rows.size() != nrows) {
            throw std::runtime_error("load_sparse_text: unexpected EOF");
        }
        return from_rows(nrows, ncols, rows);
    }

    void save_sparse_text(const std::string& path) const {
        std::ofstream out(path);
        if (!out) throw std::runtime_error("save_sparse_text: cannot write " + path);
        out << nrows << " " << ncols << "\n";
        for (uint32_t r = 0; r < nrows; ++r) {
            uint32_t b = row_ptr[r], e = row_ptr[r + 1];
            out << (e - b);
            for (uint32_t p = b; p < e; ++p) {
                out << " " << cols[p];
                if (vals[p] != 1) out << ":" << vals[p];
            }
            out << "\n";
        }
        out.flush();
        if (!out.good()) throw std::runtime_error("save_sparse_text: write failed for " + path);
    }
};

// Binary-search merge-path coordinate for diagonal `diag` in [0, num_rows + nnz].
// Uses 64-bit arithmetic so num_rows + nnz > 2^32 never overflows.
BWC_HD MergeCoord merge_path_search(uint64_t diag, const uint32_t* row_end_offsets,
                                    uint32_t num_rows, uint32_t nnz) {
    uint64_t lo = (diag > nnz) ? (diag - nnz) : 0ULL;
    uint64_t hi = (diag < num_rows) ? diag : static_cast<uint64_t>(num_rows);
    while (lo < hi) {
        uint64_t mid = lo + ((hi - lo) >> 1);
        uint64_t nz_idx = diag - mid - 1ULL;
        if (static_cast<uint64_t>(row_end_offsets[mid]) <= nz_idx) {
            lo = mid + 1ULL;
        } else {
            hi = mid;
        }
    }
    MergeCoord out;
    out.row = static_cast<uint32_t>(lo);
    out.nz = static_cast<uint32_t>(diag - lo);
    return out;
}

// Density-split CSR layout:
//   - dense_*:  rows with length > dense_thresh (1 CTA/row on GPU)
//   - sparse_*: rows with length <= dense_thresh (merge-path balanced on GPU)
struct PartitionedCsr {
    uint32_t nrows = 0;
    uint32_t ncols = 0;
    uint32_t dense_thresh = 256;

    // Dense subset (mapped back to original row id via dense_row_ids)
    std::vector<uint32_t> dense_row_ids;
    std::vector<uint32_t> dense_row_ptr;
    std::vector<uint32_t> dense_cols;
    std::vector<int32_t> dense_vals;

    // Sparse subset (mapped back to original row id via sparse_row_ids)
    std::vector<uint32_t> sparse_row_ids;
    std::vector<uint32_t> sparse_row_ptr; // length num_sparse + 1
    std::vector<uint32_t> sparse_cols;
    std::vector<int32_t> sparse_vals;

    uint32_t num_dense() const { return static_cast<uint32_t>(dense_row_ids.size()); }
    uint32_t num_sparse() const { return static_cast<uint32_t>(sparse_row_ids.size()); }
    uint64_t dense_nnz() const { return static_cast<uint64_t>(dense_cols.size()); }
    uint64_t sparse_nnz() const { return static_cast<uint64_t>(sparse_cols.size()); }

    static PartitionedCsr build(const CsrMatrix& m, uint32_t dense_thresh = 256) {
        PartitionedCsr p;
        p.nrows = m.nrows;
        p.ncols = m.ncols;
        p.dense_thresh = dense_thresh;
        p.dense_row_ptr.push_back(0);
        p.sparse_row_ptr.push_back(0);
        for (uint32_t r = 0; r < m.nrows; ++r) {
            uint32_t b = m.row_ptr[r], e = m.row_ptr[r + 1];
            uint32_t len = e - b;
            if (len > dense_thresh) {
                p.dense_row_ids.push_back(r);
                for (uint32_t q = b; q < e; ++q) {
                    p.dense_cols.push_back(m.cols[q]);
                    p.dense_vals.push_back(m.vals[q]);
                }
                p.dense_row_ptr.push_back(static_cast<uint32_t>(p.dense_cols.size()));
            } else {
                p.sparse_row_ids.push_back(r);
                for (uint32_t q = b; q < e; ++q) {
                    p.sparse_cols.push_back(m.cols[q]);
                    p.sparse_vals.push_back(m.vals[q]);
                }
                p.sparse_row_ptr.push_back(static_cast<uint32_t>(p.sparse_cols.size()));
            }
        }
        return p;
    }
};

// Generates a skewed NFS-like square matrix over signed small weights (+-1 dominant,
// occasional +-2/+-3) with a guaranteed non-trivial kernel vector k (M * k == 0 mod r).
// Includes ultra-dense top rows, empty rows, and singleton-like rows to stress partitioning.
inline CsrMatrix make_nfs_like_singular_matrix(const MontCtx128& field, uint32_t n,
                                               uint32_t avg_nnz_per_row, uint32_t num_dense_rows,
                                               uint64_t seed, std::vector<U128>& out_kernel) {
    std::mt19937_64 rng(seed);
    out_kernel.clear();
    if (n == 0u) return CsrMatrix::from_rows(0, 0, {});
    out_kernel.resize(n);

    // Plant an exact small-integer null vector k_int in {-2, -1, 1, 2} so signed
    // integer row weights balance cleanly over any odd prime r.
    std::vector<int32_t> k_int(n);
    for (uint32_t j = 0; j < n; ++j) {
        int32_t pick = static_cast<int32_t>((rng() & 1ULL) ? 1 : 2);
        k_int[j] = (rng() & 1ULL) ? pick : -pick;
    }
    // Guarantee at least one unit-magnitude column for exact integer balancing.
    k_int[0] = 1;
    for (uint32_t j = 0; j < n; ++j) out_kernel[j] = field.from_i64_mont(k_int[j]);

    std::vector<std::vector<CsrEntry>> rows(n);
    std::vector<uint32_t> stamp(n, 0u);
    uint32_t epoch = 0u;
    for (uint32_t r = 0; r < n; ++r) {
        if (avg_nnz_per_row == 0u && r >= num_dense_rows) continue;
        // Leave occasional empty rows to exercise merge-path edge cases
        if (r > num_dense_rows && (rng() % 50ULL) == 0ULL) continue;

        uint64_t k64 = (r < num_dense_rows)
                           ? std::min<uint64_t>(n, std::max<uint64_t>(static_cast<uint64_t>(avg_nnz_per_row) * 6ULL, n / 2u))
                           : std::max<uint64_t>(2ULL, 1ULL + (rng() % (2ULL * static_cast<uint64_t>(avg_nnz_per_row))));
        uint32_t k = static_cast<uint32_t>(std::min<uint64_t>(k64, n));

        // O(k) distinct column sampling via epoch-stamped array
        if (++epoch == 0u) {
            std::fill(stamp.begin(), stamp.end(), 0u);
            epoch = 1u;
        }
        std::vector<uint32_t> picked;
        picked.reserve(k);
        if (static_cast<uint64_t>(k) * 2ULL >= n) {
            // Dense pick: Fisher-Yates style rejection free in O(n)
            for (uint32_t c = 0; c < n; ++c) picked.push_back(c);
            for (uint32_t i = 0; i < k; ++i) {
                uint32_t j = i + static_cast<uint32_t>(rng() % (n - i));
                std::swap(picked[i], picked[j]);
            }
            picked.resize(k);
        } else {
            while (picked.size() < k) {
                uint32_t c = static_cast<uint32_t>(rng() % n);
                if (stamp[c] != epoch) {
                    stamp[c] = epoch;
                    picked.push_back(c);
                }
            }
        }
        if (picked.size() < 2u) continue;
        std::sort(picked.begin(), picked.end());

        // Pick last column with |k_int[c]| == 1 so integer balancing is exact in Z.
        int32_t bal_idx = -1;
        for (int32_t idx = static_cast<int32_t>(picked.size()) - 1; idx >= 0; --idx) {
            if (k_int[picked[idx]] == 1 || k_int[picked[idx]] == -1) {
                bal_idx = idx;
                break;
            }
        }
        if (bal_idx < 0) continue;
        int64_t sum = 0;
        rows[r].reserve(picked.size());
        for (int32_t idx = 0; idx < static_cast<int32_t>(picked.size()); ++idx) {
            if (idx == bal_idx) continue;
            uint32_t c = picked[idx];
            int32_t w = (rng() % 10ULL == 0ULL) ? ((rng() & 1ULL) ? 2 : -2)
                                                : ((rng() & 1ULL) ? 1 : -1);
            sum += static_cast<int64_t>(w) * static_cast<int64_t>(k_int[c]);
            rows[r].push_back({c, w});
        }
        int64_t bal_w = -sum / static_cast<int64_t>(k_int[picked[bal_idx]]);
        if (bal_w != 0 && bal_w > INT32_MIN && bal_w <= INT32_MAX) {
            rows[r].push_back({picked[bal_idx], static_cast<int32_t>(bal_w)});
        } else if (bal_w != 0) {
            rows[r].clear();
        }
        std::sort(rows[r].begin(), rows[r].end(),
                  [](const CsrEntry& a, const CsrEntry& b) { return a.col < b.col; });
    }
    return CsrMatrix::from_rows(n, n, rows);
}

} // namespace bwc_gfr
