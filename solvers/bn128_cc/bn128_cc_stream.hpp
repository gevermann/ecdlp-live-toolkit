// Clean-room MIT Out-of-Core Sharded Phase 1-4 Streaming Engine for bn-128.
//
// Strictly respects single-node local-NVMe budget (Option-A + GCS-87b):
//   - Peak NVMe = 58.0 TB (Consume-and-Replace A_s -> out_s, 7.08 prime files!) + M0 * 7.90 TB
//     * Azure Standard_L160iaos_v5 (138.2 TB): M0 = 9 => 136.6 TB peak (with full 8p headroom)
//     * AWS i7ie.48xlarge          (120.0 TB): M0 = 6 => 112.9 TB peak
//   - Zero O(d) RAM allocations:
//     * Phase 1: row-major sequential packed-50b generation (A generated in exact reverse order!)
//     * Phase 2: stripe-by-stripe column DFT_{n1} with L2-resident zero-heap DFTWorkspace
//     * Phase 3: parallel slot-m length-P cyclic conv (AVX-512 IFMA52) + negacyclic fold + IDFT_{n1}
//     * Phase 4: streamed IDFT12 + Explicit-CRT + zero-sentinel + bucket-sharded GCS-87b two-pointer
//                sorted merge-join (O(N), zero giant hash tables!) + hit-tile recompute + BSGS
//
// Credits:
//   - Cyclic-correlation splitting, Consume-and-Replace Option-A schedule, 50-bit packing,
//     and Zig-Zag P_inf credited to Juho Hanhimaki (MIT License):
//       https://github.com/juho-hanhimaki/cyclic-correlation-gaussian-period-dlp
//       https://github.com/juho-hanhimaki/bls12-184-campaign
#pragma once

#include "bn128_cc_comb.hpp"
#include "bn128_cc_config.hpp"
#include "bn128_cc_engine.hpp"
#include "bn128_cc_field.hpp"
#include "bn128_cc_io.hpp"
#include "bn128_cc_ntt.hpp"
#include "bn128_cc_simd.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace bn128_cc {

// ============================================================================
// Packed 50-bit 2D Row-Major Disk Matrix: [rows][cols] at 6.25 B/elem
// Row byte stride is padded to a multiple of 8 elements (50 B) for exact pack8/unpack8.
// ============================================================================
struct Packed50MatrixSpec {
    uint64_t rows = 0;      // n1 (e.g. 8510 on full, 230 on test)
    uint64_t cols = 0;      // n2 (e.g. 12821227 on full, 37 on test)
    uint64_t cols_n8 = 0;   // ceil(cols / 8) * 8
    uint64_t row_bytes = 0; // (cols_n8 / 8) * 50, optionally rounded up to 4096 B for O_DIRECT

    static Packed50MatrixSpec make(uint64_t r, uint64_t c, bool align_4k = false) noexcept {
        Packed50MatrixSpec s{};
        s.rows = r;
        s.cols = c;
        s.cols_n8 = (c + 7ULL) & ~7ULL;
        const uint64_t raw = (s.cols_n8 / 8ULL) * 50ULL;
        s.row_bytes = align_4k ? ((raw + 4095ULL) & ~4095ULL) : raw;
        return s;
    }
    uint64_t total_bytes() const noexcept { return rows * row_bytes; }
};

inline void pack_row_50(const uint64_t* in, uint64_t cols, uint8_t* out) noexcept {
    uint64_t tmp[8];
    uint64_t i = 0;
    for (; i + 8ULL <= cols; i += 8ULL) {
        pack8_50bit(in + i, out + (i / 8ULL) * 50ULL);
    }
    if (i < cols) {
        uint64_t k = 0;
        for (; i + k < cols; ++k) tmp[k] = in[i + k];
        for (; k < 8ULL; ++k) tmp[k] = 0ULL;
        pack8_50bit(tmp, out + (i / 8ULL) * 50ULL);
    }
}

inline void unpack_row_50(const uint8_t* in, uint64_t cols, uint64_t* out) noexcept {
    uint64_t tmp[8];
    uint64_t i = 0;
    for (; i + 8ULL <= cols; i += 8ULL) {
        unpack8_50bit(in + (i / 8ULL) * 50ULL, out + i);
    }
    if (i < cols) {
        unpack8_50bit(in + (i / 8ULL) * 50ULL, tmp);
        for (uint64_t k = 0; i + k < cols; ++k) out[i + k] = tmp[k];
    }
}

// ============================================================================
// Sharded GCS-87b Disk Tile Format (zero O(d) RAM for full 1.31T-entry tiles!)
//   Each tile lives in <tile_dir>/tile_XXXX/shard_YYYY.gcs87s with a fixed
//   16-byte header + sorted 12-byte Hash87 records (actually Golomb-Rice packed
//   per bucket inside shard_YYYY.g87 using 2^{bkt_bits} buckets across all shards).
// ============================================================================
struct GCS87ShardHeader {
    uint64_t magic = 0x3738534452485331ULL; // "1SHRD87"
    uint32_t tile_idx = 0;
    uint32_t shard_idx = 0;
    uint32_t num_shards = 1;
    uint32_t rice_p = 46;
    uint64_t first_lo = 0;
    uint32_t first_hi = 0;
    uint32_t reserved = 0;
    uint64_t entry_count = 0;
    uint64_t payload_bytes = 0;
    uint64_t checksum = 0;
};
static_assert(sizeof(GCS87ShardHeader) == 64, "GCS87ShardHeader size mismatch");

inline uint32_t h87_shard(const Hash87& h, uint32_t num_shards) noexcept {
    // Top bits of Hash87 give uniform contiguous partitioning across shards!
    // Map upper 23 bits (h.hi) across [0, num_shards).
    if (num_shards <= 1u) return 0u;
    if (num_shards > (1u << 23)) num_shards = (1u << 23);
    return static_cast<uint32_t>((static_cast<uint64_t>(h.hi) * num_shards) >> 23);
}

// Compact 11-byte packed Hash87 for temporary unsort/sort shard staging (87 bits <= 88 bits = 11 B).
struct RawHash87 {
    uint8_t b[11];
};
inline RawHash87 pack_h87_11(const Hash87& h) noexcept {
    RawHash87 r{};
    std::memcpy(r.b, &h.lo, 8);
    r.b[8] = static_cast<uint8_t>(h.hi & 0xffu);
    r.b[9] = static_cast<uint8_t>((h.hi >> 8) & 0xffu);
    r.b[10] = static_cast<uint8_t>((h.hi >> 16) & 0x7fu);
    return r;
}
inline Hash87 unpack_h87_11(const RawHash87& r) noexcept {
    Hash87 h{};
    std::memcpy(&h.lo, r.b, 8);
    h.hi = static_cast<uint32_t>(r.b[8]) |
           (static_cast<uint32_t>(r.b[9]) << 8) |
           (static_cast<uint32_t>(r.b[10] & 0x7fu) << 16);
    return h;
}

// Compress sorted Hash87 slice belonging to one shard into Golomb-Rice delta-coded bytes.
inline double write_gcs87_shard(
    const std::string& path,
    uint32_t tile_idx, uint32_t shard_idx, uint32_t num_shards,
    std::vector<Hash87>& entries)
{
    if (num_shards < 1u || num_shards > (1u << 23)) {
        throw std::invalid_argument("write_gcs87_shard: num_shards out of range [1, 2^23]");
    }
    std::sort(entries.begin(), entries.end());
    const uint64_t n = entries.size();
    // Choose optimal Golomb-Rice parameter for gaps across range [0, 2^87 / num_shards).
    const double range = std::pow(2.0, 87.0) / std::max(1.0, static_cast<double>(num_shards));
    const double step = range / std::max(1.0, static_cast<double>(n));
    uint32_t rice_p = 0;
    if (step > 1.0) {
        const double pf = std::floor(std::log2(step * 0.6931471805599453));
        if (pf > 0.0) rice_p = static_cast<uint32_t>(std::min(pf, 86.0));
    }

    SafeBitWriter bw;
    bw.reserve_bytes(static_cast<size_t>(n * 7ULL + 64ULL));
    uint64_t first_lo = 0;
    uint32_t first_hi = 0;
    if (!entries.empty()) {
        first_lo = entries[0].lo;
        first_hi = entries[0].hi;
        unsigned __int128 prev = (static_cast<unsigned __int128>(first_hi) << 64) | first_lo;
        for (size_t i = 1; i < entries.size(); ++i) {
            const unsigned __int128 cur = (static_cast<unsigned __int128>(entries[i].hi) << 64) | entries[i].lo;
            const unsigned __int128 gap = cur - prev;
            prev = cur;
            const unsigned __int128 q128 = gap >> rice_p;
            if (q128 > (1ULL << 20)) throw std::runtime_error("write_gcs87_shard: unary quotient overflow");
            const uint64_t q = static_cast<uint64_t>(q128);
            const unsigned __int128 rem = gap & ((static_cast<unsigned __int128>(1) << rice_p) - 1);
            for (uint64_t k = 0; k < q; ++k) bw.write_bit(1);
            bw.write_bit(0);
            if (rice_p > 0) bw.write_bits128(rem, rice_p);
        }
    }
    const auto& payload = bw.bytes();
    GCS87ShardHeader hdr{};
    hdr.tile_idx = tile_idx;
    hdr.shard_idx = shard_idx;
    hdr.num_shards = num_shards;
    hdr.rice_p = rice_p;
    hdr.first_lo = first_lo;
    hdr.first_hi = first_hi;
    hdr.entry_count = n;
    hdr.payload_bytes = payload.size();
    hdr.checksum = 0;
    const uint64_t hdr_hash = fnv1a_64(reinterpret_cast<const uint8_t*>(&hdr), sizeof(hdr));
    hdr.checksum = fnv1a_64(payload.data(), payload.size(), hdr_hash);

    DirectStripeFile f;
    if (!f.open_file(path, true, false)) throw std::runtime_error("write_gcs87_shard open failed: " + path);
    if (!f.write_all(0, reinterpret_cast<const uint8_t*>(&hdr), sizeof(hdr))) {
        throw std::runtime_error("write_gcs87_shard hdr failed");
    }
    if (!payload.empty() && !f.write_all(sizeof(hdr), payload.data(), payload.size())) {
        throw std::runtime_error("write_gcs87_shard payload failed");
    }
    f.close();
    return n == 0 ? 0.0 : (static_cast<double>(payload.size()) * 8.0 / static_cast<double>(n));
}

inline std::vector<Hash87> read_gcs87_shard(
    const std::string& path,
    bool check_meta = false,
    uint32_t expected_tile = 0,
    uint32_t expected_shard = 0,
    uint32_t expected_num_shards = 0) {
    DirectStripeFile f;
    if (!f.open_file(path, false, false)) throw std::runtime_error("read_gcs87_shard open failed: " + path);
    GCS87ShardHeader hdr{};
    if (!f.read_all(0, reinterpret_cast<uint8_t*>(&hdr), sizeof(hdr)) ||
        hdr.magic != 0x3738534452485331ULL ||
        hdr.num_shards < 1u || hdr.num_shards > (1u << 23) ||
        hdr.rice_p > 87u) {
        throw std::runtime_error("read_gcs87_shard invalid hdr: " + path);
    }
    if (check_meta && (hdr.tile_idx != expected_tile || hdr.shard_idx != expected_shard ||
                       hdr.num_shards != expected_num_shards)) {
        throw std::runtime_error("read_gcs87_shard header metadata mismatch: " + path);
    }
    std::vector<uint8_t> payload(hdr.payload_bytes);
    if (hdr.payload_bytes > 0 && !f.read_all(sizeof(hdr), payload.data(), payload.size())) {
        throw std::runtime_error("read_gcs87_shard read failed");
    }
    f.close();
    const uint64_t saved_chk = hdr.checksum;
    hdr.checksum = 0;
    const uint64_t hdr_hash = fnv1a_64(reinterpret_cast<const uint8_t*>(&hdr), sizeof(hdr));
    hdr.checksum = saved_chk;
    if (fnv1a_64(payload.data(), payload.size(), hdr_hash) != saved_chk) {
        throw std::runtime_error("read_gcs87_shard checksum mismatch: " + path);
    }
    std::vector<Hash87> out;
    out.reserve(static_cast<size_t>(hdr.entry_count));
    if (hdr.entry_count > 0) {
        unsigned __int128 cur = (static_cast<unsigned __int128>(hdr.first_hi) << 64) | hdr.first_lo;
        out.push_back(Hash87{hdr.first_lo, hdr.first_hi});
        SafeBitReader br(payload.data(), payload.size(), static_cast<uint64_t>(payload.size()) * 8ULL);
        for (uint64_t i = 1; i < hdr.entry_count; ++i) {
            cur += br.read_rice128(hdr.rice_p);
            out.push_back(Hash87{static_cast<uint64_t>(cur), static_cast<uint32_t>(cur >> 64)});
        }
    }
    return out;
}

// Helper: check if raw 10-byte staging is exact (when num_shards is pow2 in [256, 2^23],
// the top 8+ bits of Hash87 are implied by the shard index, leaving <= 79 <= 80 bits!).
inline bool can_use_10b_stage(uint32_t num_shards) noexcept {
    return num_shards >= 256u && num_shards <= (1u << 23) && ((num_shards & (num_shards - 1u)) == 0u);
}

struct RawHash10 {
    uint8_t b[10];
};
inline RawHash10 pack_h87_10(const Hash87& h) noexcept {
    // Low 80 bits (64 lo + low 16 of hi). Top 7 bits of h.hi are reconstructed from shard_idx!
    RawHash10 r{};
    std::memcpy(r.b, &h.lo, 8);
    r.b[8] = static_cast<uint8_t>(h.hi & 0xffu);
    r.b[9] = static_cast<uint8_t>((h.hi >> 8) & 0xffu);
    return r;
}
inline Hash87 unpack_h87_10(const RawHash10& r, uint32_t shard_idx, uint32_t num_shards) {
    if (!can_use_10b_stage(num_shards) || shard_idx >= num_shards) {
        throw std::invalid_argument("unpack_h87_10: invalid shard_idx/num_shards");
    }
    Hash87 h{};
    std::memcpy(&h.lo, r.b, 8);
    const uint32_t lo16 = static_cast<uint32_t>(r.b[8]) | (static_cast<uint32_t>(r.b[9]) << 8);
    // Recover top 7 bits of 23-bit h.hi: h.hi >> 16 == shard_idx >> (log2(num_shards) - 7).
    uint32_t sh_bits = 0;
    while ((1u << sh_bits) < num_shards) ++sh_bits;
    const uint32_t top7 = shard_idx >> (sh_bits - 7u);
    h.hi = (top7 << 16) | lo16;
    return h;
}

// Helper: append bytes to a staging shard without holding 4,096 FDs open simultaneously.
inline void create_empty_stage_file(const std::string& path) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) throw std::runtime_error("create_empty_stage_file failed: " + path);
    ::close(fd);
}

inline void append_stage_file(const std::string& path, const uint8_t* data, size_t bytes) {
    if (bytes == 0) return;
    const int fd = ::open(path.c_str(), O_WRONLY | O_APPEND);
    if (fd < 0) throw std::runtime_error("append_stage_file open failed: " + path);
    size_t done = 0;
    while (done < bytes) {
        const ssize_t w = ::write(fd, data + done, bytes - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            throw std::runtime_error("append_stage_file write failed: " + path);
        }
        if (w == 0) {
            ::close(fd);
            throw std::runtime_error("append_stage_file short write: " + path);
        }
        done += static_cast<size_t>(w);
    }
    ::close(fd);
    global_io_stats().write_bytes.fetch_add(bytes, std::memory_order_relaxed);
}

// ============================================================================
// Streaming Config & Helpers
// ============================================================================
struct StreamConfig {
    std::string work_dir;
    uint32_t nthreads = 1;
    uint32_t num_shards = 16;    // 16 on test; 4096 on full 1.31T campaign (~3.8 GB/shard!)
    uint64_t stripe_cols = 4096; // j columns per fused Phase 1+2 / Phase 4 stripe
    int comb_bits = 10;          // 10 on test; 18-22 on full 1 TiB host
    bool use_direct = true;      // O_DIRECT + 4 KiB-aligned rows in Phase 3 (auto-falls back on tmpfs)
    bool keep_tmp = false;
    bool quiet = false;
};

struct StreamHit {
    uint32_t hit_tile = 0;
    Hash87 hash{};
};

// Path helpers for Option-A / Consume-and-Replace disk files.
inline std::string stream_chan_path(const std::string& dir, const char* tag, size_t s, uint32_t w) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "/%s_p%zu_w%02u.p50", tag, s, w);
    return dir + buf;
}

inline std::string stream_out_path(const std::string& dir, size_t s, uint32_t r0) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "/out_p%zu_r%02u.p50", s, r0);
    return dir + buf;
}

inline std::string gcs_shard_path(const std::string& tile_dir, uint32_t tile_idx, uint32_t shard_idx) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "/tile_%04u/shard_%04u.g87", tile_idx, shard_idx);
    return tile_dir + buf;
}

inline std::string gcs_tile_subdir(const std::string& tile_dir, uint32_t tile_idx) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "/tile_%04u", tile_idx);
    return tile_dir + buf;
}

// ============================================================================
// Phase 2: Out-of-Core Stripe-by-Stripe DFT_{n1} with L2-resident DFTWorkspace
// Transforms a Packed50Matrix [n1][n2] along axis i in-place (or into dst_path).
// Optional twist/untwist multiplies row i by twist_base^i (before fwd / after inv).
// ============================================================================
inline void stream_dft_n1_matrix(
    const PrimeCorrPlan& plan,
    const std::string& src_path,
    const std::string& dst_path,
    bool inverse,
    uint64_t twist_base_before, // 0 => skip twist before DFT
    uint64_t twist_base_after,  // 0 => skip twist after DFT
    const StreamConfig& cfg)
{
    const uint64_t n1 = plan.n1;
    const uint64_t n2 = plan.n2;
    const uint64_t q = plan.q;
    const Packed50MatrixSpec spec = Packed50MatrixSpec::make(n1, n2);
    const uint64_t max_slab_bytes = 32ULL << 30;
    const uint64_t per_col = std::max<uint64_t>(1ULL, 12ULL * n1 * sizeof(uint64_t));
    const uint64_t cap_cols = std::max<uint64_t>(8ULL, (max_slab_bytes / per_col) & ~7ULL);
    const uint64_t blk_cols = std::max<uint64_t>(8ULL, std::min({cfg.stripe_cols, cap_cols, n2}) & ~7ULL);
    const uint64_t step_cols = blk_cols == 0 ? n2 : blk_cols;

    // Precompute row twist factors once.
    std::vector<uint64_t> tw_before(n1, 1ULL), tw_after(n1, 1ULL);
    if (twist_base_before != 0ULL) {
        for (uint64_t i = 1; i < n1; ++i) tw_before[i] = mulmod64(tw_before[i - 1], twist_base_before, q);
    }
    if (twist_base_after != 0ULL) {
        for (uint64_t i = 1; i < n1; ++i) tw_after[i] = mulmod64(tw_after[i - 1], twist_base_after, q);
    }

    DirectStripeFile fsrc, fdst;
    if (!fsrc.open_file(src_path, false, false)) throw std::runtime_error("dft_n1 open src failed: " + src_path);
    const bool inplace = (src_path == dst_path);
    if (!inplace) {
        if (!fdst.open_file(dst_path, true, false)) throw std::runtime_error("dft_n1 open dst failed: " + dst_path);
    }
    DirectStripeFile& outf = inplace ? fsrc : fdst;

    std::vector<uint64_t> slab; // [n1 * cur_cols]
    std::vector<uint8_t> packed_row;

    for (uint64_t j0 = 0; j0 < n2; j0 += step_cols) {
        const uint64_t j1 = std::min(n2, j0 + step_cols);
        const uint64_t cur_cols = j1 - j0;
        const uint64_t cur_n8 = (cur_cols + 7ULL) & ~7ULL;
        const uint64_t slice_bytes = (cur_n8 / 8ULL) * 50ULL;
        const uint64_t byte_off = (j0 / 8ULL) * 50ULL; // j0 is always a multiple of 8!

        slab.resize(static_cast<size_t>(n1 * cur_cols));
        packed_row.resize(static_cast<size_t>(slice_bytes));

        // Read stripe across all n1 rows (sequential contiguous slice per row).
        for (uint64_t i = 0; i < n1; ++i) {
            if (!fsrc.read_all(i * spec.row_bytes + byte_off, packed_row.data(), slice_bytes)) {
                throw std::runtime_error("dft_n1 read slice failed");
            }
            uint64_t* dst_r = slab.data() + static_cast<size_t>(i * cur_cols);
            unpack_row_50(packed_row.data(), cur_cols, dst_r);
            if (twist_base_before != 0ULL) {
                const uint64_t tb = tw_before[i];
                for (uint64_t jj = 0; jj < cur_cols; ++jj) dst_r[jj] = mulmod64(dst_r[jj], tb, q);
            }
        }

        // Parallelize zero-heap DFT_{n1} over jj in [0, cur_cols).
        const uint32_t nt = std::max(1u, std::min<uint32_t>(cfg.nthreads, static_cast<uint32_t>(cur_cols)));
        std::atomic<uint64_t> next_j{0};
        std::atomic<bool> abort_flag{false};
        std::mutex err_mu;
        std::exception_ptr first_err;
        auto worker = [&]() {
            try {
                GenericDFTPlan::Workspace ws;
                ws.init_for(plan.dft_n1);
                std::vector<uint64_t> col_in(n1), col_out(n1);
                while (!abort_flag.load(std::memory_order_relaxed)) {
                    const uint64_t jj = next_j.fetch_add(1ULL);
                    if (jj >= cur_cols) break;
                    for (uint64_t i = 0; i < n1; ++i) col_in[i] = slab[static_cast<size_t>(i * cur_cols + jj)];
                    plan.dft_n1.apply_ws(col_in.data(), col_out.data(), inverse, ws);
                    for (uint64_t i = 0; i < n1; ++i) slab[static_cast<size_t>(i * cur_cols + jj)] = col_out[i];
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!first_err) first_err = std::current_exception();
                abort_flag.store(true, std::memory_order_relaxed);
            }
        };
        if (nt <= 1u) {
            worker();
        } else {
            std::vector<std::thread> pool;
            pool.reserve(nt);
            for (uint32_t t = 0; t < nt; ++t) pool.emplace_back(worker);
            for (auto& tr : pool) tr.join();
        }
        if (first_err) std::rethrow_exception(first_err);

        // Pack and write stripe back.
        for (uint64_t i = 0; i < n1; ++i) {
            uint64_t* src_r = slab.data() + static_cast<size_t>(i * cur_cols);
            if (twist_base_after != 0ULL) {
                const uint64_t ta = tw_after[i];
                for (uint64_t jj = 0; jj < cur_cols; ++jj) src_r[jj] = mulmod64(src_r[jj], ta, q);
            }
            pack_row_50(src_r, cur_cols, packed_row.data());
            if (!outf.write_all(i * spec.row_bytes + byte_off, packed_row.data(), slice_bytes)) {
                throw std::runtime_error("dft_n1 write slice failed");
            }
        }
    }
    fsrc.close();
    if (!inplace) fdst.close();
}

// ============================================================================
// Phase 1 (Single Prime s): Generate all 12 channel files A_s_w (or B_s_w)
// in exact sequential row order (zero random seeks!), packed 50-bit!
//   - For A (is_row=true): writes a_rev[dst] directly with dst = ri*n2 + rj,
//     stepping src = (dst == 0) ? 0 : (n_orb - dst) in reverse!
//   - Applies forward DFT12 (for A) or unscaled inverse DFT12 (for B),
//     gamma_w reversal (for A), and eta_w^ri twist right in RAM before writing!
// ============================================================================
inline void stream_phase1_prime(
    const Fp12Ctx& ctx,
    const Mod128& modr,
    const SignedComb128& comb,
    const PrimeCorrPlan& plan,
    U128 omega,
    U128 coeff,
    bool is_row,
    const std::string& scratch_dir,
    size_t prime_idx,
    const StreamConfig& cfg)
{
    const uint64_t n1 = plan.n1;
    const uint64_t n2 = plan.n2;
    const uint64_t n_orb = plan.n_orb;
    const uint64_t q = plan.q;
    const Packed50MatrixSpec spec = Packed50MatrixSpec::make(n1, n2);
    const char* tag = is_row ? "A" : "B";

    // Precompute gamma_w and eta_w for w = 0..11.
    uint64_t gamma_w[12], eta_w[12], eta_pow[12];
    for (uint32_t w = 0; w < 12u; ++w) {
        const uint64_t wk = (w * plan.kappa_bar) % 12ULL;
        gamma_w[w] = powmod64(plan.zeta_k, (12ULL - wk) % 12ULL, q);
        eta_w[w] = powmod64(plan.psi, (w * plan.kappa_bar) % (12ULL * n1), q);
        eta_pow[w] = 1ULL;
    }

    DirectStripeFile files[12];
    for (uint32_t w = 0; w < 12u; ++w) {
        const std::string p = stream_chan_path(scratch_dir, tag, prime_idx, w);
        if (!files[w].open_file(p, true, false)) throw std::runtime_error("phase1 open failed: " + p);
    }

    const U128 omega_m = modr.to_mont(omega);
    const U128 inv_omega_m = modr.to_mont(modr.inv_std(omega));
    const U128 coeff_m = modr.to_mont(coeff);

    std::vector<std::vector<uint64_t>> row_vals(12, std::vector<uint64_t>(static_cast<size_t>(n2)));
    std::vector<uint8_t> packed_row(static_cast<size_t>(spec.row_bytes));

    const uint32_t nt = std::max(1u, cfg.nthreads);

    for (uint64_t ri = 0; ri < n1; ++ri) {
        // Compute starting omega^src for this row so worker chunks stay parallel & exact.
        const uint64_t row_base_dst = ri * n2;
        std::atomic<uint64_t> next_j{0};
        std::atomic<bool> abort_flag{false};
        std::mutex err_mu;
        std::exception_ptr first_err;
        auto worker = [&]() {
            try {
                GenericDFTPlan::Workspace ws12;
                ws12.init_for(plan.dft12);
                uint64_t tmp12[12], out12[12];
                U128 coords[12];
                while (!abort_flag.load(std::memory_order_relaxed)) {
                    const uint64_t j_start = next_j.fetch_add(64ULL);
                    if (j_start >= n2) break;
                    const uint64_t j_end = std::min<uint64_t>(n2, j_start + 64ULL);

                    // Compute starting wi = omega^src for j_start.
                    uint64_t src0 = row_base_dst + j_start;
                    if (is_row) src0 = (src0 == 0ULL) ? 0ULL : (n_orb - src0);
                    U128 wi = modr.pow_std(omega, U128{src0, 0});

                    for (uint64_t rj = j_start; rj < j_end; ++rj) {
                        const uint64_t dst_idx = row_base_dst + rj;
                        const bool is_zero_dst = (dst_idx == 0ULL);
                        // Handle dst == 0 edge case for row A (src = 0 instead of n_orb - 0).
                        U128 wi_eff = (is_row && is_zero_dst) ? U128{1, 0} : wi;
                        const U128 exp = modr.mul_by_mont(wi_eff, coeff_m);
                        const Fp12 el = comb.eval(ctx, modr, exp);
                        if (is_row) ctx.to_normal12(el, coords, /*keep_mont=*/true);
                        else        ctx.to_dual12(el, coords, /*keep_mont=*/true);

                        for (uint32_t u = 0; u < 12u; ++u) {
                            tmp12[u] = ctx.fp.centered_mod_q(coords[u], q, plan.two64_mod_q);
                        }
                        if (is_row) {
                            plan.dft12.apply_ws(tmp12, out12, false, ws12);
                            for (uint32_t w = 0; w < 12u; ++w) {
                                uint64_t v = out12[w];
                                if (!is_zero_dst) v = mulmod64(v, gamma_w[w], q);
                                row_vals[w][static_cast<size_t>(rj)] = mulmod64(v, eta_pow[w], q);
                            }
                        } else {
                            plan.dft12.apply_ws(tmp12, out12, true, ws12);
                            for (uint32_t w = 0; w < 12u; ++w) {
                                const uint64_t unscaled = mulmod64(out12[w], 12ULL, q);
                                row_vals[w][static_cast<size_t>(rj)] = mulmod64(unscaled, eta_pow[w], q);
                            }
                        }
                        // Step wi sequentially along row!
                        if (is_row) {
                            if (is_zero_dst) wi = modr.pow_std(omega, U128{n_orb - 1ULL, 0});
                            else             wi = modr.mul_by_mont(wi, inv_omega_m);
                        } else {
                            wi = modr.mul_by_mont(wi, omega_m);
                        }
                    }
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!first_err) first_err = std::current_exception();
                abort_flag.store(true, std::memory_order_relaxed);
            }
        };
        if (nt <= 1u) {
            worker();
        } else {
            std::vector<std::thread> pool;
            pool.reserve(nt);
            for (uint32_t t = 0; t < nt; ++t) pool.emplace_back(worker);
            for (auto& tr : pool) tr.join();
        }
        if (first_err) std::rethrow_exception(first_err);

        // Write packed row sequentially to all 12 channel files.
        for (uint32_t w = 0; w < 12u; ++w) {
            pack_row_50(row_vals[w].data(), n2, packed_row.data());
            if (!files[w].write_all(ri * spec.row_bytes, packed_row.data(), spec.row_bytes)) {
                throw std::runtime_error("phase1 write row failed");
            }
            eta_pow[w] = mulmod64(eta_pow[w], eta_w[w], q);
        }
    }
    for (uint32_t w = 0; w < 12u; ++w) files[w].close();
}

// ============================================================================
// Phase 3 (Single Prime s, Channel w):
//   - Parallel over slot m = 0..n1-1:
//     * Read row m of A_hat (80 MB contiguous) and B_hat (80 MB contiguous)
//     * Length-P cyclic convolution (AVX-512 IFMA52!)
//     * Negacyclic fold mod (X^{n2} - root_m), root_m = eta_w * omega_n1^m
//     * Overwrite row m of B_hat in place (zero extra prime buffer!)
//   - Inverse DFT_{n1} + untwist by eta_w^{-i} in place on B_hat -> Schan[s][w]!
// ============================================================================
inline void stream_phase3_channel(
    const PrimeCorrPlan& plan,
    const std::string& path_a_hat,
    const std::string& path_b_hat,
    uint32_t w,
    const StreamConfig& cfg)
{
    const uint64_t n1 = plan.n1;
    const uint64_t n2 = plan.n2;
    const uint64_t P = plan.P;
    const uint64_t q = plan.q;
    const Packed50MatrixSpec spec = Packed50MatrixSpec::make(n1, n2);

    const uint64_t eta_w = powmod64(plan.psi, (w * plan.kappa_bar) % (12ULL * n1), q);
    const uint64_t inv_eta_w = invmod64(eta_w, q);

    DirectStripeFile fa, fb;
    if (!fa.open_file(path_a_hat, false, false)) throw std::runtime_error("phase3 open A failed");
    if (!fb.open_file(path_b_hat, false, false)) throw std::runtime_error("phase3 open B failed");

    // Precompute root_m = eta_w * omega_n1^m for every m.
    std::vector<uint64_t> roots(n1);
    roots[0] = eta_w;
    for (uint64_t m = 1; m < n1; ++m) roots[m] = mulmod64(roots[m - 1], plan.omega_n1, q);

    // Parallelize across slots m while guarding RAM (each thread holds 2*P*8 bytes).
    // For P = 2^25 (256 MiB), 2*P*8 = 512 MiB/thread => safe up to 80+ threads on 1 TiB RAM!
    const uint64_t max_ram_bytes = 64ULL << 30; // cap inner NTT buffers at 64 GiB
    const uint64_t per_thread = std::max<uint64_t>(1ULL, 2ULL * P * sizeof(uint64_t));
    const uint32_t max_nt_ram = static_cast<uint32_t>(std::max<uint64_t>(1ULL, max_ram_bytes / per_thread));
    const uint32_t nt = std::max(1u, std::min({cfg.nthreads, max_nt_ram, static_cast<uint32_t>(n1)}));

    std::atomic<uint64_t> next_m{0};
    std::atomic<bool> abort_flag{false};
    std::mutex io_mu;
    std::mutex err_mu;
    std::exception_ptr first_err;
    auto worker = [&]() {
        try {
            std::vector<uint64_t> pa(P), pb(P);
            std::vector<uint8_t> raw_a(spec.row_bytes), raw_b(spec.row_bytes);
            while (!abort_flag.load(std::memory_order_relaxed)) {
                const uint64_t m = next_m.fetch_add(1ULL);
                if (m >= n1) break;
                {
                    std::lock_guard<std::mutex> lk(io_mu);
                    if (!fa.read_all(m * spec.row_bytes, raw_a.data(), spec.row_bytes) ||
                        !fb.read_all(m * spec.row_bytes, raw_b.data(), spec.row_bytes)) {
                        throw std::runtime_error("phase3 read row failed");
                    }
                }
                std::fill(pa.begin(), pa.end(), 0ULL);
                std::fill(pb.begin(), pb.end(), 0ULL);
                unpack_row_50(raw_a.data(), n2, pa.data());
                unpack_row_50(raw_b.data(), n2, pb.data());
                plan.ntt_P.convolve_inplace(pa.data(), pb.data());
                const uint64_t rm = roots[m];
                for (uint64_t j = 0; j < n2; ++j) {
                    uint64_t v = pa[j];
                    if (j + n2 < P && pa[j + n2] != 0ULL) {
                        v = add_mod_q(v, mulmod64(pa[j + n2], rm, q), q);
                    }
                    pa[j] = v;
                }
                pack_row_50(pa.data(), n2, raw_b.data());
                {
                    std::lock_guard<std::mutex> lk(io_mu);
                    if (!fb.write_all(m * spec.row_bytes, raw_b.data(), spec.row_bytes)) {
                        throw std::runtime_error("phase3 write row failed");
                    }
                }
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (!first_err) first_err = std::current_exception();
            abort_flag.store(true, std::memory_order_relaxed);
        }
    };
    if (nt <= 1u) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nt);
        for (uint32_t t = 0; t < nt; ++t) pool.emplace_back(worker);
        for (auto& tr : pool) tr.join();
    }
    fa.close();
    fb.close();
    if (first_err) std::rethrow_exception(first_err);

    // Inverse DFT_{n1} + untwist by eta_w^{-i} in place on B_hat -> Schan[s][w]!
    stream_dft_n1_matrix(plan, path_b_hat, path_b_hat, /*inverse=*/true, 0ULL, inv_eta_w, cfg);
}

// ============================================================================
// Evaluate ONE complete tile C_{alpha, beta}[0..d-1] mod p completely out-of-core
// using Consume-and-Replace Option-A (peak = 7.08 prime files = 58.0 TB on bn-128!)
//   Writes out_p{s}_r{r0}.p50 for s = 0..t-1, r0 = 0..11 (6 * 8.18 TB = 49.10 TB).
//   Every intermediate A/B channel file is unlinked as soon as consumed!
// ============================================================================
inline void stream_eval_tile_all_primes(
    const Fp12Ctx& ctx,
    const Mod128& modr,
    const SignedComb128& combG,
    const SignedComb128& combZ,
    const std::vector<PrimeCorrPlan>& plans,
    U128 omega,
    U128 alpha,
    U128 beta,
    const std::string& scratch_dir,
    const StreamConfig& cfg)
{
    const size_t t = plans.size();
    const uint64_t n1 = plans[0].n1;
    const uint64_t n2 = plans[0].n2;
    const Packed50MatrixSpec spec = Packed50MatrixSpec::make(n1, n2);

    for (size_t s = 0; s < t; ++s) {
        const PrimeCorrPlan& plan = plans[s];
        // Phase 1: generate A_s (reversed + DFT12 fwd + gamma_w + eta_w) and B_s (DFT12 inv + eta_w)
        stream_phase1_prime(ctx, modr, combG, plan, omega, alpha, /*is_row=*/true, scratch_dir, s, cfg);
        stream_phase1_prime(ctx, modr, combZ, plan, omega, beta,  /*is_row=*/false, scratch_dir, s, cfg);

        // Phase 2 + Phase 3: for each w = 0..11, DFT_{n1} A & B -> P-conv -> IDFT_{n1} -> Schan in B_s_w
        for (uint32_t w = 0; w < 12u; ++w) {
            const std::string pa = stream_chan_path(scratch_dir, "A", s, w);
            const std::string pb = stream_chan_path(scratch_dir, "B", s, w);
            stream_dft_n1_matrix(plan, pa, pa, /*inverse=*/false, 0ULL, 0ULL, cfg);
            stream_dft_n1_matrix(plan, pb, pb, /*inverse=*/false, 0ULL, 0ULL, cfg);
            stream_phase3_channel(plan, pa, pb, w, cfg);
            // Consume-and-Replace: immediately delete A_s_w!
            if (!cfg.keep_tmp) ::unlink(pa.c_str());
        }

        // Streamed IDFT12 across B_s[0..11] -> out_p{s}_r{0..11}.p50, then unlink B_s[0..11]!
        DirectStripeFile fB[12], fO[12];
        for (uint32_t w = 0; w < 12u; ++w) {
            if (!fB[w].open_file(stream_chan_path(scratch_dir, "B", s, w), false, false) ||
                !fO[w].open_file(stream_out_path(scratch_dir, s, w), true, false)) {
                throw std::runtime_error("stream IDFT12 open failed");
            }
        }
        std::vector<std::vector<uint64_t>> rows_in(12, std::vector<uint64_t>(n2));
        std::vector<std::vector<uint64_t>> rows_out(12, std::vector<uint64_t>(n2));
        std::vector<uint8_t> raw(spec.row_bytes);
        GenericDFTPlan::Workspace ws12;
        ws12.init_for(plan.dft12);
        uint64_t tmp12[12], out12[12];

        for (uint64_t i = 0; i < n1; ++i) {
            for (uint32_t w = 0; w < 12u; ++w) {
                if (!fB[w].read_all(i * spec.row_bytes, raw.data(), spec.row_bytes)) {
                    throw std::runtime_error("stream IDFT12 read failed");
                }
                unpack_row_50(raw.data(), n2, rows_in[w].data());
            }
            for (uint64_t j = 0; j < n2; ++j) {
                for (uint32_t w = 0; w < 12u; ++w) tmp12[w] = rows_in[w][j];
                plan.dft12.apply_ws(tmp12, out12, /*inv=*/true, ws12);
                for (uint32_t r0 = 0; r0 < 12u; ++r0) rows_out[r0][j] = out12[r0];
            }
            for (uint32_t r0 = 0; r0 < 12u; ++r0) {
                pack_row_50(rows_out[r0].data(), n2, raw.data());
                if (!fO[r0].write_all(i * spec.row_bytes, raw.data(), spec.row_bytes)) {
                    throw std::runtime_error("stream IDFT12 write failed");
                }
            }
        }
        for (uint32_t w = 0; w < 12u; ++w) {
            fB[w].close();
            fO[w].close();
            if (!cfg.keep_tmp) ::unlink(stream_chan_path(scratch_dir, "B", s, w).c_str());
        }
    }
}

// ============================================================================
// Phase 4: Streamed Explicit-CRT + Zero-Sentinel + Sharded GCS-87b Build
//          & Two-Pointer Sorted Merge-Join Against All Prior Frozen Tiles!
//
// Zero O(d) RAM: stages raw 11-byte Hash87 records into `num_shards` files,
// then sorts/compresses/joins ONE shard at a time in RAM!
// ============================================================================
struct Phase4Result {
    bool hit_zero_sentinel = false;
    U128 secret_a{};
    double avg_bits_per_entry = 0.0;
    std::vector<StreamHit> hits;
};

inline Phase4Result stream_phase4_crt_and_gcs87(
    const Fp12Ctx& ctx,
    const Mod128& modr,
    const ExplicitCRT128& crt,
    const Fp12& g_base,
    const Fp12& z_target,
    U128 omega,
    uint64_t d_ord,
    uint64_t n1,
    uint64_t n2,
    U128 alpha,
    U128 beta,
    uint32_t tile_idx,
    uint32_t prev_tiles_count,
    const std::string& scratch_dir,
    const std::string& tile_dir,
    const StreamConfig& cfg,
    uint64_t kappa = 1ULL)
{
    Phase4Result out{};
    const size_t t = crt.q.size();
    const uint64_t n_orb = n1 * n2;
    const uint64_t kappa_n_orb = (kappa * n_orb) % d_ord;
    const Packed50MatrixSpec spec = Packed50MatrixSpec::make(n1, n2);
    const U128 sentinel = zero_sentinel_fp(ctx.fp, d_ord);

    // Create empty staging shard files (11 B/rec raw) without holding num_shards FDs open.
    const std::string stage_dir = scratch_dir + "/stage";
    ensure_dir(stage_dir);
    std::vector<std::vector<RawHash87>> stage_buf(cfg.num_shards);
    std::vector<std::string> stage_paths(cfg.num_shards);
    std::vector<uint64_t> stage_off(cfg.num_shards, 0);
    for (uint32_t sh = 0; sh < cfg.num_shards; ++sh) {
        char fname[64];
        std::snprintf(fname, sizeof(fname), "/sh_%04u.raw", sh);
        stage_paths[sh] = stage_dir + fname;
        create_empty_stage_file(stage_paths[sh]);
        stage_buf[sh].reserve(4096);
    }
    struct CleanupGuard {
        const std::vector<std::string>& stage_paths;
        const std::string& scratch_dir;
        size_t t;
        bool keep_tmp;
        bool active = true;
        ~CleanupGuard() {
            if (!active) return;
            for (const auto& p : stage_paths) ::unlink(p.c_str());
            if (!keep_tmp) {
                for (uint32_t r0 = 0; r0 < 12u; ++r0) {
                    for (size_t s = 0; s < t; ++s) ::unlink(stream_out_path(scratch_dir, s, r0).c_str());
                }
            }
        }
    } cleanup{stage_paths, scratch_dir, t, cfg.keep_tmp, true};
    auto flush_shard = [&](uint32_t sh) {
        if (stage_buf[sh].empty()) return;
        const size_t bytes = stage_buf[sh].size() * sizeof(RawHash87);
        append_stage_file(stage_paths[sh], reinterpret_cast<const uint8_t*>(stage_buf[sh].data()), bytes);
        stage_off[sh] += bytes;
        stage_buf[sh].clear();
    };

    // Stream r0 = 0..11, i = 0..n1-1 across all t primes simultaneously.
    std::vector<std::vector<uint64_t>> rows(t, std::vector<uint64_t>(n2));
    std::vector<uint8_t> raw(spec.row_bytes);
    uint64_t col[16];

    for (uint32_t r0 = 0; r0 < 12u; ++r0) {
        std::vector<DirectStripeFile> fO(t);
        for (size_t s = 0; s < t; ++s) {
            if (!fO[s].open_file(stream_out_path(scratch_dir, s, r0), false, false)) {
                throw std::runtime_error("phase4 open out failed");
            }
        }
        for (uint64_t i = 0; i < n1; ++i) {
            for (size_t s = 0; s < t; ++s) {
                if (!fO[s].read_all(i * spec.row_bytes, raw.data(), spec.row_bytes)) {
                    throw std::runtime_error("phase4 read out failed");
                }
                unpack_row_50(raw.data(), n2, rows[s].data());
            }
            const uint64_t j0_base = i * n2;
            for (uint64_t j = 0; j < n2; ++j) {
                for (size_t s = 0; s < t; ++s) col[s] = rows[s][j];
                const U128 val = crt.reconstruct(col);
                // Zero-entry sentinel check (O(1) instant solve!)
                if (val == sentinel) {
                    const uint64_t phi_idx = (j0_base + j + (static_cast<uint64_t>(r0) * kappa_n_orb) % d_ord) % d_ord;
                    const U128 den = modr.mul_std(beta, modr.pow_std(omega, U128{phi_idx, 0}));
                    if (!den.is_zero()) {
                        const U128 a_cand = modr.mul_std(modr.neg(alpha), modr.inv_std(den));
                        if (ctx.pow12(g_base, a_cand) == z_target) {
                            out.hit_zero_sentinel = true;
                            out.secret_a = a_cand;
                            for (size_t s = 0; s < t; ++s) {
                                fO[s].close();
                                if (!cfg.keep_tmp) ::unlink(stream_out_path(scratch_dir, s, r0).c_str());
                            }
                            for (uint32_t sh = 0; sh < cfg.num_shards; ++sh) {
                                ::unlink(stage_paths[sh].c_str());
                            }
                            return out;
                        }
                    }
                }
                const Hash87 h = hash_fp128_87(val);
                const uint32_t sh = h87_shard(h, cfg.num_shards);
                stage_buf[sh].push_back(pack_h87_11(h));
                if (stage_buf[sh].size() >= 65536u) flush_shard(sh);
            }
        }
        for (size_t s = 0; s < t; ++s) {
            fO[s].close();
            if (!cfg.keep_tmp) ::unlink(stream_out_path(scratch_dir, s, r0).c_str());
        }
    }
    for (uint32_t sh = 0; sh < cfg.num_shards; ++sh) {
        flush_shard(sh);
    }

    // Create tile subdir and process ONE shard at a time:
    //   sort -> two-pointer merge-join vs every frozen tile's shard -> Golomb-Rice compress!
    ensure_dir(gcs_tile_subdir(tile_dir, tile_idx));
    double total_bits = 0.0;
    uint64_t total_entries = 0;

    for (uint32_t sh = 0; sh < cfg.num_shards; ++sh) {
        const uint64_t bytes = stage_off[sh];
        const size_t n = static_cast<size_t>(bytes / sizeof(RawHash87));
        std::vector<Hash87> entries(n);
        if (n > 0) {
            DirectStripeFile fs;
            if (!fs.open_file(stage_paths[sh], false, false)) throw std::runtime_error("stage reopen failed");
            std::vector<RawHash87> raw_sh(n);
            if (!fs.read_all(0, reinterpret_cast<uint8_t*>(raw_sh.data()), bytes)) {
                throw std::runtime_error("stage read failed");
            }
            fs.close();
            for (size_t k = 0; k < n; ++k) entries[k] = unpack_h87_11(raw_sh[k]);
        }
        ::unlink(stage_paths[sh].c_str());

        // Sort + write compressed GCS-87b shard.
        const std::string out_sp = gcs_shard_path(tile_dir, tile_idx, sh);
        const double bpe = write_gcs87_shard(out_sp, tile_idx, sh, cfg.num_shards, entries);
        total_bits += bpe * static_cast<double>(n);
        total_entries += n;

        // Check within-tile duplicate hashes (self-correlation) once per distinct hash.
        for (size_t k = 1; k < entries.size(); ++k) {
            if (entries[k] == entries[k - 1] && (k == 1 || !(entries[k] == entries[k - 2]))) {
                out.hits.push_back(StreamHit{tile_idx, entries[k]});
            }
        }
        // Two-pointer sorted merge-join against every prior frozen tile's shard `sh`.
        if (!entries.empty()) {
            for (uint32_t prev = 0; prev < prev_tiles_count; ++prev) {
                const std::vector<Hash87> prior = read_gcs87_shard(
                    gcs_shard_path(tile_dir, prev, sh), true, prev, sh, cfg.num_shards);
                size_t ia = 0, ib = 0;
                while (ia < entries.size() && ib < prior.size()) {
                    if (entries[ia] == prior[ib]) {
                        out.hits.push_back(StreamHit{prev, entries[ia]});
                        ++ia; ++ib;
                    } else if (entries[ia] < prior[ib]) {
                        ++ia;
                    } else {
                        ++ib;
                    }
                }
            }
        }
    }
    cleanup.active = false;
    out.avg_bits_per_entry = total_entries == 0 ? 0.0 : (total_bits / static_cast<double>(total_entries));
    return out;
}

// Recompute exact local index j in [0, d_ord) matching target hash `h` for one tile out-of-core.
// Called ONLY on rare GCS-87b hash hits (expected ~1 hit across the entire bn-128 solve!).
inline std::vector<uint64_t> stream_find_indices_for_hash(
    const Fp12Ctx& ctx,
    const Mod128& modr,
    const SignedComb128& combG,
    const SignedComb128& combZ,
    const std::vector<PrimeCorrPlan>& plans,
    const ExplicitCRT128& crt,
    U128 omega,
    U128 alpha,
    U128 beta,
    Hash87 target_h,
    const std::string& scratch_dir,
    const StreamConfig& cfg)
{
    stream_eval_tile_all_primes(ctx, modr, combG, combZ, plans, omega, alpha, beta, scratch_dir, cfg);
    const size_t t = crt.q.size();
    const uint64_t n1 = plans[0].n1;
    const uint64_t n2 = plans[0].n2;
    const uint64_t n_orb = plans[0].n_orb;
    const uint64_t d_ord = plans[0].d_ord;
    const Packed50MatrixSpec spec = Packed50MatrixSpec::make(n1, n2);
    std::vector<uint64_t> found_js;
    std::vector<std::vector<uint64_t>> rows(t, std::vector<uint64_t>(n2));
    std::vector<uint8_t> raw(spec.row_bytes);
    uint64_t col[16];

    for (uint32_t r0 = 0; r0 < 12u; ++r0) {
        std::vector<DirectStripeFile> fO(t);
        for (size_t s = 0; s < t; ++s) {
            if (!fO[s].open_file(stream_out_path(scratch_dir, s, r0), false, false)) {
                throw std::runtime_error("recompute open failed");
            }
        }
        for (uint64_t i = 0; i < n1; ++i) {
            for (size_t s = 0; s < t; ++s) {
                if (!fO[s].read_all(i * spec.row_bytes, raw.data(), spec.row_bytes)) {
                    throw std::runtime_error("recompute read failed");
                }
                unpack_row_50(raw.data(), n2, rows[s].data());
            }
            const uint64_t j0_base = i * n2;
            for (uint64_t j = 0; j < n2; ++j) {
                for (size_t s = 0; s < t; ++s) col[s] = rows[s][j];
                const U128 val = crt.reconstruct(col);
                if (hash_fp128_87(val) == target_h) {
                    const uint64_t kappa_n_orb = (plans[0].kappa * n_orb) % d_ord;
                    const uint64_t phi_idx = (j0_base + j + (static_cast<uint64_t>(r0) * kappa_n_orb) % d_ord) % d_ord;
                    found_js.push_back(phi_idx);
                }
            }
        }
        for (size_t s = 0; s < t; ++s) {
            fO[s].close();
            if (!cfg.keep_tmp) ::unlink(stream_out_path(scratch_dir, s, r0).c_str());
        }
    }
    return found_js;
}

// Forward declarations for fused Phase 1-4 pipeline defined below.
inline std::string stream_slot_path(const std::string& dir, const char* tag, size_t s, uint32_t w);
inline void stream_eval_fused_tile_all_primes(
    const Fp12Ctx&, const Mod128&, const SignedComb128&, const SignedComb128&,
    const std::vector<PrimeCorrPlan>&, U128, U128, U128,
    const std::string&, const StreamConfig&,
    bool reuse_a_hat = false, bool keep_a_hat = false);
inline Phase4Result stream_phase4_fused_idft_crt_gcs87(
    const Fp12Ctx&, const Mod128&, const std::vector<PrimeCorrPlan>&,
    const ExplicitCRT128&, const Fp12&, const Fp12&, U128, U128, U128,
    uint32_t, uint32_t, const std::string&, const std::string&, const StreamConfig&,
    bool persist_tile = true);
inline std::vector<uint64_t> stream_find_indices_for_hash_fused(
    const Fp12Ctx&, const Mod128&, const SignedComb128&, const SignedComb128&,
    const std::vector<PrimeCorrPlan>&, const ExplicitCRT128&, U128, U128, U128,
    Hash87, const std::string&, const StreamConfig&);

// ============================================================================
// Full Out-of-Core Resumable Zig-Zag P_inf + Freeze-and-Stream (M0) Driver
// Works identically for BOTH PRESET_BN128_TEST and PRESET_BN128_FULL (1.31T)!
// ============================================================================
inline SolveCCResult run_streaming_campaign(
    const Fp12Ctx& ctx,
    const Mod128& modr,
    const SplitPreset& preset,
    const std::vector<PrimeSpec>& primes,
    const Fp12& g_base,
    const Fp12& z_target,
    uint32_t m0,
    uint32_t max_tiles,
    bool resume,
    const StreamConfig& cfg)
{
    const std::string tile_dir = cfg.work_dir + "/tiles_gcs87";
    const std::string scratch_dir = cfg.work_dir + "/scratch";
    const std::string state_path = cfg.work_dir + "/campaign_state.json";
    if (m0 < 1u) throw std::invalid_argument("run_streaming_campaign: m0 must be >= 1");
    ensure_dir(cfg.work_dir);
    ensure_dir(tile_dir);
    ensure_dir(scratch_dir);

    auto u128_hex = [](U128 x) -> std::string {
        char buf[40];
        if (x.hi != 0) std::snprintf(buf, sizeof(buf), "0x%llx%016llx",
                                     static_cast<unsigned long long>(x.hi),
                                     static_cast<unsigned long long>(x.lo));
        else           std::snprintf(buf, sizeof(buf), "0x%llx",
                                     static_cast<unsigned long long>(x.lo));
        return std::string(buf);
    };
    auto parse_hex_opt = [](const std::string& s, U128& out) -> bool {
        std::string h = s;
        if (h.size() >= 2 && h[0] == '0' && (h[1] == 'x' || h[1] == 'X')) h = h.substr(2);
        if (h.empty() || h.size() > 32) return false;
        unsigned __int128 v = 0;
        for (char c : h) {
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<unsigned __int128>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<unsigned __int128>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<unsigned __int128>(c - 'A' + 10);
            else return false;
        }
        out = U128{static_cast<uint64_t>(v), static_cast<uint64_t>(v >> 64)};
        return true;
    };

    const uint64_t d_ord = preset.d_ord();
    const U128 omega = find_bn128_omega(modr, d_ord);
    const U128 p_mod_r = modr.reduce(ctx.fp.m);

    SignedComb128 combG, combZ;
    combG.build(ctx, modr, g_base, cfg.comb_bits);
    combZ.build(ctx, modr, z_target, cfg.comb_bits);

    std::vector<PrimeCorrPlan> plans(primes.size());
    std::vector<uint64_t> qv(primes.size());
    for (size_t s = 0; s < primes.size(); ++s) {
        plans[s].init(primes[s], preset);
        qv[s] = primes[s].q;
    }
    ExplicitCRT128 crt;
    crt.init(ctx.fp, qv, /*absorb_r_m_sq=*/true);

    // Deterministic non-zero coefficients (alphas[u], betas[v]) matching Zig-Zag P_inf + Freeze-and-Stream.
    auto derive_coeff = [&](uint64_t tag, uint32_t idx) -> U128 {
        uint64_t h0 = (tag ^ (static_cast<uint64_t>(idx) * 0x9e3779b97f4a7c15ULL)) + 1ULL;
        uint64_t h1 = h0 ^ 0xd1b54a32d192ed03ULL;
        h0 ^= h0 >> 30; h0 *= 0xbf58476d1ce4e5b9ULL; h0 ^= h0 >> 27; h0 *= 0x94d049bb133111ebULL; h0 ^= h0 >> 31;
        h1 ^= h1 >> 30; h1 *= 0xbf58476d1ce4e5b9ULL; h1 ^= h1 >> 27; h1 *= 0x94d049bb133111ebULL; h1 ^= h1 >> 31;
        const U128 c = modr.reduce(U128{h0, h1});
        return c.is_zero() ? U128{1, 0} : c;
    };
    auto tile_uv = [&](uint32_t m, uint32_t& u, uint32_t& v) {
        if (m < m0) {
            // Zig-Zag P_inf: (0,0), (1,0), (1,1), (2,1), ...
            u = (m + 1u) / 2u;
            v = m / 2u;
        } else {
            // Freeze-and-Stream: fresh independent (u, v) against frozen tiles [0, m0)
            u = m0 + (m - m0);
            v = m0 + (m - m0);
        }
    };

    auto compute_target_hash = [&]() -> std::string {
        uint64_t h = 14695981039346656037ULL;
        const char* derive_ver = "bn128_cc_derive_v2";
        h = fnv1a_64(reinterpret_cast<const uint8_t*>(derive_ver), std::strlen(derive_ver), h);
        auto mix_u128 = [&](const U128& v) {
            const U128 s = ctx.fp.from_mont(v);
            h = fnv1a_64(reinterpret_cast<const uint8_t*>(&s.lo), sizeof(s.lo), h);
            h = fnv1a_64(reinterpret_cast<const uint8_t*>(&s.hi), sizeof(s.hi), h);
        };
        for (int k = 0; k < 6; ++k) { mix_u128(g_base.c[k].c0); mix_u128(g_base.c[k].c1); }
        for (int k = 0; k < 6; ++k) { mix_u128(z_target.c[k].c0); mix_u128(z_target.c[k].c1); }
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
        return std::string(buf);
    };
    const std::string target_hash = compute_target_hash();

    CampaignState st{};
    st.mode = "stream-opta-gcs87";
    st.preset = preset.name;
    st.m0 = m0;
    st.num_shards = cfg.num_shards;
    st.target_hash = target_hash;
    uint32_t start_m = 0;
    if (resume && load_campaign_state(state_path, st)) {
        if (st.mode != "stream-opta-gcs87" || st.preset != preset.name || st.m0 != m0) {
            throw std::runtime_error("run_streaming_campaign: checkpoint mismatch (mode/preset/m0)");
        }
        if (st.num_shards != cfg.num_shards) {
            throw std::runtime_error("run_streaming_campaign: checkpoint mismatch (num_shards)");
        }
        if (st.target_hash != target_hash) {
            throw std::runtime_error("run_streaming_campaign: checkpoint mismatch (target_hash)");
        }
        st.num_shards = cfg.num_shards;
        st.target_hash = target_hash;
        if (st.solved) {
            SolveCCResult sres{};
            sres.found = true;
            sres.tiles_evaluated = st.tiles_done;
            (void)parse_hex_opt(st.secret_a_hex, sres.secret_a);
            if (!cfg.quiet) printf("  [stream-resume] Already solved: a=%s\n", st.secret_a_hex.c_str());
            return sres;
        }
        start_m = st.tiles_done;
        if (st.tile_files.size() < std::min<uint32_t>(start_m, m0)) {
            throw std::runtime_error("run_streaming_campaign: checkpoint tile_files truncated");
        }
        if (!cfg.quiet) printf("  [stream-resume] Resuming at tile %u (M0=%u)\n", start_m, m0);
    }

    SolveCCResult res{};
    res.tiles_evaluated = start_m;
    const uint32_t frozen_cap = m0;
    const uint32_t end_m = (max_tiles == 0)
        ? std::numeric_limits<uint32_t>::max()
        : (start_m > std::numeric_limits<uint32_t>::max() - max_tiles
               ? std::numeric_limits<uint32_t>::max()
               : start_m + max_tiles);

    bool ah_cache_valid = false;
    for (uint32_t m = start_m; m < end_m; ++m) {
        uint32_t u = 0, v = 0;
        tile_uv(m, u, v);
        const U128 al = derive_coeff(0xA11CE001ULL, u);
        const U128 be = derive_coeff(0xB0B00002ULL, v);
        const uint32_t compare_count = std::min<uint32_t>(m, frozen_cap);
        const bool persist_tile = (m < frozen_cap);

        uint32_t next_u = u + 1u, next_v = v;
        if (m + 1u < end_m) tile_uv(m + 1u, next_u, next_v);
        const bool keep_a_hat = (m + 1u < end_m && next_u == u && !cfg.keep_tmp);
        bool reuse_a_hat = false;
        if (ah_cache_valid && m > start_m) {
            uint32_t pu = 0, pv = 0;
            tile_uv(m - 1u, pu, pv);
            reuse_a_hat = (pu == u);
        }

        struct AhCleanupGuard {
            const std::string& dir;
            size_t t;
            bool active;
            ~AhCleanupGuard() {
                if (!active) return;
                for (size_t s = 0; s < t; ++s)
                    for (uint32_t w = 0; w < 12u; ++w)
                        ::unlink(stream_slot_path(dir, "AH", s, w).c_str());
            }
        } ah_guard{scratch_dir, plans.size(), !cfg.keep_tmp};

        const auto t0 = std::chrono::steady_clock::now();
        global_io_stats().reset();
        stream_eval_fused_tile_all_primes(
            ctx, modr, combG, combZ, plans, omega, al, be, scratch_dir, cfg,
            reuse_a_hat, keep_a_hat);
        ah_cache_valid = keep_a_hat;
        const Phase4Result p4 = stream_phase4_fused_idft_crt_gcs87(
            ctx, modr, plans, crt, g_base, z_target, omega,
            al, be, m, compare_count, scratch_dir, tile_dir, cfg, persist_tile);
        const double io_mb = static_cast<double>(global_io_stats().total_bytes()) / 1e6;
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        ++res.tiles_evaluated;
        res.avg_bits_per_entry = p4.avg_bits_per_entry;

        if (p4.hit_zero_sentinel) {
            res.found = true;
            res.secret_a = p4.secret_a;
            res.hit_zero_sentinel = true;
            st.solved = true;
            st.tiles_done = m + 1u;
            st.secret_a_hex = u128_hex(p4.secret_a);
            if (!save_campaign_state(state_path, st)) {
                throw std::runtime_error("run_streaming_campaign: failed to save checkpoint");
            }
            return res;
        }

        if (!p4.hits.empty()) {
            // Recompute overwrites AH files, so drop cached AH state before hit verification.
            ah_cache_valid = false;
            if (keep_a_hat) {
                for (size_t s = 0; s < plans.size(); ++s)
                    for (uint32_t w = 0; w < 12u; ++w)
                        ::unlink(stream_slot_path(scratch_dir, "AH", s, w).c_str());
                ah_guard.active = false;
            }
        }
        for (const StreamHit& hit : p4.hits) {
            uint32_t u1 = 0, v1 = 0;
            tile_uv(hit.hit_tile, u1, v1);
            const U128 al1 = derive_coeff(0xA11CE001ULL, u1);
            const U128 be1 = derive_coeff(0xB0B00002ULL, v1);
            const auto j1s = stream_find_indices_for_hash_fused(
                ctx, modr, combG, combZ, plans, crt, omega, al1, be1, hit.hash, scratch_dir, cfg);
            const auto j2s = (hit.hit_tile == m)
                ? j1s
                : stream_find_indices_for_hash_fused(
                      ctx, modr, combG, combZ, plans, crt, omega, al, be, hit.hash, scratch_dir, cfg);
            for (uint64_t j1 : j1s) {
                for (uint64_t j2 : j2s) {
                    if (hit.hit_tile == m && j1 == j2) continue;
                    ++res.bsgs_checks;
                    const BSGSResult128 br = run_comb_frob_bsgs128(
                        ctx, modr, combG, combZ, g_base, z_target, omega, d_ord, p_mod_r,
                        al1, be1, j1, al, be, j2);
                    if (br.found) {
                        res.found = true;
                        res.secret_a = br.secret_a;
                        st.solved = true;
                        st.tiles_done = m + 1u;
                        st.secret_a_hex = u128_hex(br.secret_a);
                        if (!save_campaign_state(state_path, st)) {
                            throw std::runtime_error("run_streaming_campaign: failed to save checkpoint");
                        }
                        return res;
                    }
                    ++res.false_positives;
                }
            }
        }

        if (persist_tile) {
            st.tile_files.push_back(gcs_tile_subdir(tile_dir, m));
        }
        st.tiles_done = m + 1u;
        if (!save_campaign_state(state_path, st)) {
            throw std::runtime_error("run_streaming_campaign: failed to save checkpoint");
        }
        ah_guard.active = false; // Hand off cached AH files to tile m + 1.
        if (!cfg.quiet) {
            printf("  [stream tile %u] u=%u v=%u %.2fs (io=%.1f MB, gcs=%.2f b/e, hits=%zu, %s) -> checkpoint saved\n",
                   m, u, v, sec, io_mb, p4.avg_bits_per_entry, p4.hits.size(),
                   persist_tile ? "frozen" : "streamed");
        }
    }
    return res;
}

// ============================================================================
// FUSED OPTIMIZED PIPELINE (eliminates Phase 2 R+W, IDFT_{n1} R+W, out_s R+W!)
//   - Cuts total disk I/O by >2x (~795 TB/tile -> ~359-402 TB/tile on bn-128!)
//   - Lock-free per-thread O_DIRECT + io_uring in Phase 3 (zero io_mu mutex!)
//   - Optional 10-byte shard staging when num_shards is pow2 >= 256 (-2.6 TB/tile)
//   - Optional paired-edge A_hat vertex reuse across Zig-Zag P_inf edges
// ============================================================================

inline std::string stream_slot_path(const std::string& dir, const char* tag, size_t s, uint32_t w) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "/%s_p%zu_w%02u.f50", tag, s, w);
    return dir + buf;
}

// Fused Phase 1+2 (single prime s):
// Generates A_hat[w][m][j] (is_row=true) or B_hat[w][m][j] (is_row=false) directly
// in ONE j-striped pass — ZERO separate Phase 2 disk reads/writes!
inline void stream_phase12_fused_prime(
    const Fp12Ctx& ctx,
    const Mod128& modr,
    const SignedComb128& comb,
    const PrimeCorrPlan& plan,
    U128 omega,
    U128 coeff,
    bool is_row,
    const std::string& scratch_dir,
    size_t prime_idx,
    const StreamConfig& cfg)
{
    const uint64_t n1 = plan.n1;
    const uint64_t n2 = plan.n2;
    const uint64_t n_orb = plan.n_orb;
    const uint64_t q = plan.q;
    const Packed50MatrixSpec spec = Packed50MatrixSpec::make(n1, n2, cfg.use_direct);
    const char* tag = is_row ? "AH" : "BH";

    uint64_t gamma_w[12], eta_w[12];
    std::vector<std::vector<uint64_t>> eta_pow(12, std::vector<uint64_t>(n1, 1ULL));
    for (uint32_t w = 0; w < 12u; ++w) {
        const uint64_t wk = (w * plan.kappa_bar) % 12ULL;
        gamma_w[w] = powmod64(plan.zeta_k, (12ULL - wk) % 12ULL, q);
        eta_w[w] = powmod64(plan.psi, (w * plan.kappa_bar) % (12ULL * n1), q);
        for (uint64_t ri = 1; ri < n1; ++ri) {
            eta_pow[w][ri] = mulmod64(eta_pow[w][ri - 1], eta_w[w], q);
        }
    }

    DirectStripeFile files[12];
    for (uint32_t w = 0; w < 12u; ++w) {
        const std::string p = stream_slot_path(scratch_dir, tag, prime_idx, w);
        if (!files[w].open_file(p, true, /*use_direct=*/false)) {
            throw std::runtime_error("phase12_fused open failed: " + p);
        }
    }

    const U128 coeff_m = modr.to_mont(coeff);
    const U128 omega_n2 = modr.pow_std(omega, U128{n2, 0});
    const U128 omega_n2_m = modr.to_mont(omega_n2);
    const U128 inv_omega_n2_m = modr.to_mont(modr.inv_std(omega_n2));

    const uint64_t max_slab_bytes = 32ULL << 30;
    const uint64_t per_col = std::max<uint64_t>(1ULL, 12ULL * n1 * sizeof(uint64_t));
    const uint64_t cap_cols = std::max<uint64_t>(8ULL, (max_slab_bytes / per_col) & ~7ULL);
    const uint64_t blk_cols = std::max<uint64_t>(8ULL, std::min({cfg.stripe_cols, cap_cols, n2}) & ~7ULL);
    const uint64_t step_cols = blk_cols == 0 ? n2 : blk_cols;
    const uint32_t nt = std::max(1u, cfg.nthreads);

    std::vector<std::vector<uint64_t>> slab(12);
    std::vector<uint8_t> packed_slice;

    for (uint64_t j0 = 0; j0 < n2; j0 += step_cols) {
        const uint64_t j1 = std::min(n2, j0 + step_cols);
        const uint64_t cur_cols = j1 - j0;
        const uint64_t cur_n8 = (cur_cols + 7ULL) & ~7ULL;
        const uint64_t slice_bytes = (cur_n8 / 8ULL) * 50ULL;
        const uint64_t byte_off = (j0 / 8ULL) * 50ULL;

        for (uint32_t w = 0; w < 12u; ++w) slab[w].resize(static_cast<size_t>(n1 * cur_cols));
        packed_slice.resize(static_cast<size_t>(slice_bytes));

        // 1. Fill all n1 rows x cur_cols columns + DFT12 + gamma_w + eta_w^ri + forward DFT_{n1} IN RAM!
        std::atomic<uint64_t> next_jj{0};
        std::atomic<bool> abort_flag{false};
        std::mutex err_mu;
        std::exception_ptr first_err;
        auto worker = [&]() {
            try {
                GenericDFTPlan::Workspace ws12, ws_n1;
                ws12.init_for(plan.dft12);
                ws_n1.init_for(plan.dft_n1);
                uint64_t tmp12[12], out12[12];
                U128 coords[12];
                std::vector<uint64_t> col_in(n1), col_out(n1);
                while (!abort_flag.load(std::memory_order_relaxed)) {
                    const uint64_t jj = next_jj.fetch_add(1ULL);
                    if (jj >= cur_cols) break;
                    const uint64_t rj = j0 + jj;

                    // Step wi along ri = 0..n1-1 by omega^{+-n2}!
                    U128 wi = modr.pow_std(omega, U128{is_row ? ((rj == 0ULL) ? 0ULL : (n_orb - rj)) : rj, 0});
                    for (uint64_t ri = 0; ri < n1; ++ri) {
                        const uint64_t dst_idx = ri * n2 + rj;
                        const bool is_zero_dst = (dst_idx == 0ULL);
                        const U128 wi_eff = (is_row && is_zero_dst) ? U128{1, 0} : wi;
                        const Fp12 el = comb.eval(ctx, modr, modr.mul_by_mont(wi_eff, coeff_m));
                        if (is_row) ctx.to_normal12(el, coords, /*keep_mont=*/true);
                        else        ctx.to_dual12(el, coords, /*keep_mont=*/true);
                        for (uint32_t u = 0; u < 12u; ++u) {
                            tmp12[u] = ctx.fp.centered_mod_q(coords[u], q, plan.two64_mod_q);
                        }
                        if (is_row) {
                            plan.dft12.apply_ws(tmp12, out12, false, ws12);
                            for (uint32_t w = 0; w < 12u; ++w) {
                                uint64_t v = out12[w];
                                if (!is_zero_dst) v = mulmod64(v, gamma_w[w], q);
                                slab[w][static_cast<size_t>(ri * cur_cols + jj)] = mulmod64(v, eta_pow[w][ri], q);
                            }
                            if (is_zero_dst) wi = modr.pow_std(omega, U128{n_orb - n2, 0});
                            else             wi = modr.mul_by_mont(wi, inv_omega_n2_m);
                        } else {
                            plan.dft12.apply_ws(tmp12, out12, true, ws12);
                            for (uint32_t w = 0; w < 12u; ++w) {
                                const uint64_t unscaled = mulmod64(out12[w], 12ULL, q);
                                slab[w][static_cast<size_t>(ri * cur_cols + jj)] = mulmod64(unscaled, eta_pow[w][ri], q);
                            }
                            wi = modr.mul_by_mont(wi, omega_n2_m);
                        }
                    }
                    // Fused forward DFT_{n1} right in L2/RAM for every channel w!
                    for (uint32_t w = 0; w < 12u; ++w) {
                        for (uint64_t ri = 0; ri < n1; ++ri) col_in[ri] = slab[w][static_cast<size_t>(ri * cur_cols + jj)];
                        plan.dft_n1.apply_ws(col_in.data(), col_out.data(), /*inv=*/false, ws_n1);
                        for (uint64_t m = 0; m < n1; ++m) slab[w][static_cast<size_t>(m * cur_cols + jj)] = col_out[m];
                    }
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!first_err) first_err = std::current_exception();
                abort_flag.store(true, std::memory_order_relaxed);
            }
        };
        if (nt <= 1u) {
            worker();
        } else {
            std::vector<std::thread> pool;
            pool.reserve(nt);
            for (uint32_t th = 0; th < nt; ++th) pool.emplace_back(worker);
            for (auto& tr : pool) tr.join();
        }
        if (first_err) std::rethrow_exception(first_err);

        // 2. Write packed A_hat / B_hat slices straight to disk ONCE (zero Phase 2 pass!).
        for (uint32_t w = 0; w < 12u; ++w) {
            for (uint64_t m = 0; m < n1; ++m) {
                pack_row_50(slab[w].data() + static_cast<size_t>(m * cur_cols), cur_cols, packed_slice.data());
                if (!files[w].write_all(m * spec.row_bytes + byte_off, packed_slice.data(), slice_bytes)) {
                    throw std::runtime_error("phase12_fused write failed");
                }
            }
        }
    }
    // Pad trailing row bytes on final row if 4K alignment was enabled so Phase 3 O_DIRECT never hits short read.
    if (cfg.use_direct && spec.row_bytes > ((spec.cols_n8 / 8ULL) * 50ULL)) {
        const uint64_t pad_len = spec.row_bytes - ((spec.cols_n8 / 8ULL) * 50ULL);
        std::vector<uint8_t> zeros(pad_len, 0);
        for (uint32_t w = 0; w < 12u; ++w) {
            if (!files[w].write_all((n1 - 1ULL) * spec.row_bytes + ((spec.cols_n8 / 8ULL) * 50ULL), zeros.data(), pad_len)) {
                throw std::runtime_error("phase12_fused tail pad write failed");
            }
        }
    }
    for (uint32_t w = 0; w < 12u; ++w) files[w].close();
}

// Fused Phase 1+2 (ALL primes simultaneously):
// Evaluates comb.eval + to_normal12/to_dual12 ONCE per leaf instead of t=6x!
// Generates A_hat[s][w][m][j] (is_row=true) or B_hat[s][w][m][j] (is_row=false) directly
// in j-striped passes — ZERO separate Phase 2 disk reads/writes!
inline void stream_phase12_fused_all_primes(
    const Fp12Ctx& ctx,
    const Mod128& modr,
    const SignedComb128& comb,
    const std::vector<PrimeCorrPlan>& plans,
    U128 omega,
    U128 coeff,
    bool is_row,
    const std::string& scratch_dir,
    const StreamConfig& cfg)
{
    const size_t t = plans.size();
    const uint64_t n1 = plans[0].n1;
    const uint64_t n2 = plans[0].n2;
    const uint64_t n_orb = plans[0].n_orb;
    const Packed50MatrixSpec spec = Packed50MatrixSpec::make(n1, n2, cfg.use_direct);
    const char* tag = is_row ? "AH" : "BH";

    std::vector<std::array<uint64_t, 12>> gamma_w(t);
    std::vector<std::array<std::vector<uint64_t>, 12>> eta_pow(t);
    std::vector<std::array<DirectStripeFile, 12>> files(t);
    for (size_t s = 0; s < t; ++s) {
        const uint64_t q = plans[s].q;
        for (uint32_t w = 0; w < 12u; ++w) {
            const uint64_t wk = (w * plans[s].kappa_bar) % 12ULL;
            gamma_w[s][w] = powmod64(plans[s].zeta_k, (12ULL - wk) % 12ULL, q);
            const uint64_t ew = powmod64(plans[s].psi, (w * plans[s].kappa_bar) % (12ULL * n1), q);
            eta_pow[s][w].assign(n1, 1ULL);
            for (uint64_t ri = 1; ri < n1; ++ri) {
                eta_pow[s][w][ri] = mulmod64(eta_pow[s][w][ri - 1], ew, q);
            }
            const std::string p = stream_slot_path(scratch_dir, tag, s, w);
            if (!files[s][w].open_file(p, true, /*use_direct=*/false)) {
                throw std::runtime_error("phase12_fused_all open failed: " + p);
            }
        }
    }

    const U128 coeff_m = modr.to_mont(coeff);
    const U128 omega_n2 = modr.pow_std(omega, U128{n2, 0});
    const U128 omega_n2_m = modr.to_mont(omega_n2);
    const U128 inv_omega_n2_m = modr.to_mont(modr.inv_std(omega_n2));

    const uint64_t max_slab_bytes = 32ULL << 30;
    const uint64_t per_col = std::max<uint64_t>(1ULL, static_cast<uint64_t>(t) * 12ULL * n1 * sizeof(uint64_t));
    const uint64_t cap_cols = std::max<uint64_t>(8ULL, (max_slab_bytes / per_col) & ~7ULL);
    const uint64_t blk_cols = std::max<uint64_t>(8ULL, std::min({cfg.stripe_cols, cap_cols, n2}) & ~7ULL);
    const uint64_t step_cols = blk_cols == 0 ? n2 : blk_cols;
    const uint32_t nt = std::max(1u, cfg.nthreads);

    std::vector<std::array<std::vector<uint64_t>, 12>> slabs(t);
    std::vector<uint8_t> packed_slice;

    for (uint64_t j0 = 0; j0 < n2; j0 += step_cols) {
        const uint64_t j1 = std::min(n2, j0 + step_cols);
        const uint64_t cur_cols = j1 - j0;
        const uint64_t cur_n8 = (cur_cols + 7ULL) & ~7ULL;
        const uint64_t slice_bytes = (cur_n8 / 8ULL) * 50ULL;
        const uint64_t byte_off = (j0 / 8ULL) * 50ULL;

        for (size_t s = 0; s < t; ++s) {
            for (uint32_t w = 0; w < 12u; ++w) slabs[s][w].resize(static_cast<size_t>(n1 * cur_cols));
        }
        packed_slice.resize(static_cast<size_t>(slice_bytes));

        std::atomic<uint64_t> next_jj{0};
        std::atomic<bool> abort_flag{false};
        std::mutex err_mu;
        std::exception_ptr first_err;
        auto worker = [&]() {
            try {
                std::vector<GenericDFTPlan::Workspace> ws12(t), ws_n1(t);
                for (size_t s = 0; s < t; ++s) {
                    ws12[s].init_for(plans[s].dft12);
                    ws_n1[s].init_for(plans[s].dft_n1);
                }
                uint64_t tmp12[12], out12[12];
                U128 coords[12];
                std::vector<uint64_t> col_in(n1), col_out(n1);
                while (!abort_flag.load(std::memory_order_relaxed)) {
                    const uint64_t jj = next_jj.fetch_add(1ULL);
                    if (jj >= cur_cols) break;
                    const uint64_t rj = j0 + jj;

                    U128 wi = modr.pow_std(omega, U128{is_row ? ((rj == 0ULL) ? 0ULL : (n_orb - rj)) : rj, 0});
                    for (uint64_t ri = 0; ri < n1; ++ri) {
                        const uint64_t dst_idx = ri * n2 + rj;
                        const bool is_zero_dst = (dst_idx == 0ULL);
                        const U128 wi_eff = (is_row && is_zero_dst) ? U128{1, 0} : wi;
                        // Single comb.eval + Kummer conversion shared across ALL t primes!
                        const Fp12 el = comb.eval(ctx, modr, modr.mul_by_mont(wi_eff, coeff_m));
                        if (is_row) ctx.to_normal12(el, coords, /*keep_mont=*/true);
                        else        ctx.to_dual12(el, coords, /*keep_mont=*/true);

                        for (size_t s = 0; s < t; ++s) {
                            const uint64_t q = plans[s].q;
                            for (uint32_t u = 0; u < 12u; ++u) {
                                tmp12[u] = ctx.fp.centered_mod_q(coords[u], q, plans[s].two64_mod_q);
                            }
                            if (is_row) {
                                plans[s].dft12.apply_ws(tmp12, out12, false, ws12[s]);
                                for (uint32_t w = 0; w < 12u; ++w) {
                                    uint64_t v = out12[w];
                                    if (!is_zero_dst) v = mulmod64(v, gamma_w[s][w], q);
                                    slabs[s][w][static_cast<size_t>(ri * cur_cols + jj)] =
                                        mulmod64(v, eta_pow[s][w][ri], q);
                                }
                            } else {
                                plans[s].dft12.apply_ws(tmp12, out12, true, ws12[s]);
                                for (uint32_t w = 0; w < 12u; ++w) {
                                    const uint64_t unscaled = mulmod64(out12[w], 12ULL, q);
                                    slabs[s][w][static_cast<size_t>(ri * cur_cols + jj)] =
                                        mulmod64(unscaled, eta_pow[s][w][ri], q);
                                }
                            }
                        }
                        if (is_row) {
                            if (is_zero_dst) wi = modr.pow_std(omega, U128{n_orb - n2, 0});
                            else             wi = modr.mul_by_mont(wi, inv_omega_n2_m);
                        } else {
                            wi = modr.mul_by_mont(wi, omega_n2_m);
                        }
                    }
                    // Fused forward DFT_{n1} right in L2/RAM for every (s, w)!
                    for (size_t s = 0; s < t; ++s) {
                        for (uint32_t w = 0; w < 12u; ++w) {
                            for (uint64_t ri = 0; ri < n1; ++ri) {
                                col_in[ri] = slabs[s][w][static_cast<size_t>(ri * cur_cols + jj)];
                            }
                            plans[s].dft_n1.apply_ws(col_in.data(), col_out.data(), /*inv=*/false, ws_n1[s]);
                            for (uint64_t m = 0; m < n1; ++m) {
                                slabs[s][w][static_cast<size_t>(m * cur_cols + jj)] = col_out[m];
                            }
                        }
                    }
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!first_err) first_err = std::current_exception();
                abort_flag.store(true, std::memory_order_relaxed);
            }
        };
        if (nt <= 1u) {
            worker();
        } else {
            std::vector<std::thread> pool;
            pool.reserve(nt);
            for (uint32_t th = 0; th < nt; ++th) pool.emplace_back(worker);
            for (auto& tr : pool) tr.join();
        }
        if (first_err) std::rethrow_exception(first_err);

        for (size_t s = 0; s < t; ++s) {
            for (uint32_t w = 0; w < 12u; ++w) {
                for (uint64_t m = 0; m < n1; ++m) {
                    pack_row_50(slabs[s][w].data() + static_cast<size_t>(m * cur_cols), cur_cols, packed_slice.data());
                    if (!files[s][w].write_all(m * spec.row_bytes + byte_off, packed_slice.data(), slice_bytes)) {
                        throw std::runtime_error("phase12_fused_all write failed");
                    }
                }
            }
        }
    }
    if (cfg.use_direct && spec.row_bytes > ((spec.cols_n8 / 8ULL) * 50ULL)) {
        const uint64_t pad_len = spec.row_bytes - ((spec.cols_n8 / 8ULL) * 50ULL);
        std::vector<uint8_t> zeros(pad_len, 0);
        for (size_t s = 0; s < t; ++s) {
            for (uint32_t w = 0; w < 12u; ++w) {
                if (!files[s][w].write_all((n1 - 1ULL) * spec.row_bytes + ((spec.cols_n8 / 8ULL) * 50ULL),
                                           zeros.data(), pad_len)) {
                    throw std::runtime_error("phase12_fused_all tail pad write failed");
                }
            }
        }
    }
    for (size_t s = 0; s < t; ++s) {
        for (uint32_t w = 0; w < 12u; ++w) files[s][w].close();
    }
}

// Lock-free per-thread O_DIRECT + io_uring Phase 3 writing to a SEPARATE inode (`path_out`)
// to avoid the ~29% same-inode O_DIRECT overwrite stall, with tail-only zero fill!
inline void stream_phase3_channel_fast(
    const PrimeCorrPlan& plan,
    const std::string& path_a_hat,
    const std::string& path_b_hat,
    const std::string& path_out,
    uint32_t w,
    const StreamConfig& cfg)
{
    const uint64_t n1 = plan.n1;
    const uint64_t n2 = plan.n2;
    const uint64_t P = plan.P;
    const uint64_t q = plan.q;
    const Packed50MatrixSpec spec = Packed50MatrixSpec::make(n1, n2, cfg.use_direct);

    // Create/truncate output inode once on main thread so workers write disjoint rows lock-free.
    {
        DirectStripeFile fcreate;
        if (!fcreate.open_file(path_out, true, /*use_direct=*/false)) {
            throw std::runtime_error("phase3_fast create out failed: " + path_out);
        }
        fcreate.close();
    }

    const uint64_t eta_w = powmod64(plan.psi, (w * plan.kappa_bar) % (12ULL * n1), q);
    std::vector<uint64_t> roots(n1);
    roots[0] = eta_w;
    for (uint64_t m = 1; m < n1; ++m) roots[m] = mulmod64(roots[m - 1], plan.omega_n1, q);

    const uint64_t max_ram_bytes = 64ULL << 30;
    const uint64_t per_thread = std::max<uint64_t>(1ULL, 2ULL * P * sizeof(uint64_t));
    const uint32_t max_nt_ram = static_cast<uint32_t>(std::max<uint64_t>(1ULL, max_ram_bytes / per_thread));
    const uint32_t nt = std::max(1u, std::min({cfg.nthreads, max_nt_ram, static_cast<uint32_t>(n1)}));

    std::atomic<uint64_t> next_m{0};
    std::atomic<bool> abort_flag{false};
    std::mutex err_mu;
    std::exception_ptr first_err;
    auto worker = [&]() {
        try {
            // Per-thread DirectStripeFile => dedicated io_uring queue + zero mutex contention!
            DirectStripeFile fa, fb, fo;
            if (!fa.open_file(path_a_hat, false, cfg.use_direct, /*enable_uring=*/true)) throw std::runtime_error("phase3_fast open A failed");
            if (!fb.open_file(path_b_hat, false, cfg.use_direct, /*enable_uring=*/true)) throw std::runtime_error("phase3_fast open B failed");
            if (!fo.open_file(path_out, false, cfg.use_direct, /*enable_uring=*/true)) throw std::runtime_error("phase3_fast open out failed");
            AlignedBuffer raw_a(spec.row_bytes), raw_b(spec.row_bytes);
            std::vector<uint64_t> pa(P, 0ULL), pb(P, 0ULL);

            while (!abort_flag.load(std::memory_order_relaxed)) {
                const uint64_t m = next_m.fetch_add(1ULL);
                if (m >= n1) break;
                if (!fa.read_all(m * spec.row_bytes, raw_a.data, spec.row_bytes) ||
                    !fb.read_all(m * spec.row_bytes, raw_b.data, spec.row_bytes)) {
                    throw std::runtime_error("phase3_fast read row failed");
                }
                // Tail-only zero fill: [0, n2) is completely overwritten by unpack_row_50!
                std::fill(pa.begin() + static_cast<std::ptrdiff_t>(n2), pa.end(), 0ULL);
                std::fill(pb.begin() + static_cast<std::ptrdiff_t>(n2), pb.end(), 0ULL);
                unpack_row_50(raw_a.data, n2, pa.data());
                unpack_row_50(raw_b.data, n2, pb.data());
                plan.ntt_P.convolve_inplace(pa.data(), pb.data());
                const uint64_t rm = roots[m];
                for (uint64_t j = 0; j < n2; ++j) {
                    uint64_t v = pa[j];
                    if (j + n2 < P && pa[j + n2] != 0ULL) {
                        v = add_mod_q(v, mulmod64(pa[j + n2], rm, q), q);
                    }
                    pa[j] = v;
                }
                pack_row_50(pa.data(), n2, raw_b.data);
                if (!fo.write_all(m * spec.row_bytes, raw_b.data, spec.row_bytes)) {
                    throw std::runtime_error("phase3_fast write row failed");
                }
            }
            fa.close();
            fb.close();
            fo.close();
        } catch (...) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (!first_err) first_err = std::current_exception();
            abort_flag.store(true, std::memory_order_relaxed);
        }
    };
    if (nt <= 1u) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nt);
        for (uint32_t th = 0; th < nt; ++th) pool.emplace_back(worker);
        for (auto& tr : pool) tr.join();
    }
    if (first_err) std::rethrow_exception(first_err);
}

// Fused Tile Evaluation (all t primes):
//   - Computes comb.eval + Kummer conversion ONCE per vertex across all t primes
//   - Uses separate-inode Phase 3 (`CV_p{s}_w{w}.f50`) + immediate unlink of `BH` (and `AH` unless keep_a_hat)
//   - Renames `CV` -> `BH` so Phase 4 reads the exact same `BH` slot paths
inline void stream_eval_fused_tile_all_primes(
    const Fp12Ctx& ctx,
    const Mod128& modr,
    const SignedComb128& combG,
    const SignedComb128& combZ,
    const std::vector<PrimeCorrPlan>& plans,
    U128 omega,
    U128 alpha,
    U128 beta,
    const std::string& scratch_dir,
    const StreamConfig& cfg,
    bool reuse_a_hat,
    bool keep_a_hat)
{
    const size_t t = plans.size();
    if (!reuse_a_hat) {
        stream_phase12_fused_all_primes(ctx, modr, combG, plans, omega, alpha, /*is_row=*/true, scratch_dir, cfg);
    }
    stream_phase12_fused_all_primes(ctx, modr, combZ, plans, omega, beta, /*is_row=*/false, scratch_dir, cfg);
    for (size_t s = 0; s < t; ++s) {
        const PrimeCorrPlan& plan = plans[s];
        for (uint32_t w = 0; w < 12u; ++w) {
            const std::string pa = stream_slot_path(scratch_dir, "AH", s, w);
            const std::string pb = stream_slot_path(scratch_dir, "BH", s, w);
            const std::string pc = stream_slot_path(scratch_dir, "CV", s, w);
            struct CvGuard {
                std::string path;
                bool active = true;
                ~CvGuard() { if (active) ::unlink(path.c_str()); }
            } cv_guard{pc, true};
            stream_phase3_channel_fast(plan, pa, pb, pc, w, cfg);
            if (!cfg.keep_tmp && !keep_a_hat) ::unlink(pa.c_str());
            if (std::rename(pc.c_str(), pb.c_str()) != 0) {
                throw std::runtime_error("phase3_fast rename CV->BH failed: " + pc);
            }
            cv_guard.active = false;
        }
    }
}

// Fused Phase 4: Reads S_slot (BH_p{s}_w{w}.f50) in j-stripes across ALL t primes & 12 channels,
// runs IDFT_{n1} + untwist + IDFT12 + Explicit-CRT + zero-sentinel + Hash87 ALL IN RAM,
// stages 10B (when num_shards is pow2 >= 256) or 11B records, then sorts/compresses/joins!
inline Phase4Result stream_phase4_fused_idft_crt_gcs87(
    const Fp12Ctx& ctx,
    const Mod128& modr,
    const std::vector<PrimeCorrPlan>& plans,
    const ExplicitCRT128& crt,
    const Fp12& g_base,
    const Fp12& z_target,
    U128 omega,
    U128 alpha,
    U128 beta,
    uint32_t tile_idx,
    uint32_t prev_tiles_count,
    const std::string& scratch_dir,
    const std::string& tile_dir,
    const StreamConfig& cfg,
    bool persist_tile)
{
    Phase4Result out{};
    const size_t t = plans.size();
    const uint64_t n1 = plans[0].n1;
    const uint64_t n2 = plans[0].n2;
    const uint64_t n_orb = plans[0].n_orb;
    const uint64_t d_ord = plans[0].d_ord;
    const Packed50MatrixSpec spec = Packed50MatrixSpec::make(n1, n2, cfg.use_direct);
    const U128 sentinel = zero_sentinel_fp(ctx.fp, d_ord);
    const bool use_10b = can_use_10b_stage(cfg.num_shards);
    const size_t rec_bytes = use_10b ? sizeof(RawHash10) : sizeof(RawHash87);

    // Precompute untwist tables inv_eta_pow[s][w][i].
    std::vector<std::vector<std::vector<uint64_t>>> inv_eta_pow(
        t, std::vector<std::vector<uint64_t>>(12, std::vector<uint64_t>(n1, 1ULL)));
    for (size_t s = 0; s < t; ++s) {
        const uint64_t q = plans[s].q;
        for (uint32_t w = 0; w < 12u; ++w) {
            const uint64_t eta_w = powmod64(plans[s].psi, (w * plans[s].kappa_bar) % (12ULL * n1), q);
            const uint64_t ie = invmod64(eta_w, q);
            for (uint64_t i = 1; i < n1; ++i) inv_eta_pow[s][w][i] = mulmod64(inv_eta_pow[s][w][i - 1], ie, q);
        }
    }

    // Open all t*12 S_slot files once (72 FDs on bn-128).
    std::vector<std::array<DirectStripeFile, 12>> fS(t);
    for (size_t s = 0; s < t; ++s) {
        for (uint32_t w = 0; w < 12u; ++w) {
            const std::string p = stream_slot_path(scratch_dir, "BH", s, w);
            if (!fS[s][w].open_file(p, false, false)) throw std::runtime_error("phase4_fused open S failed: " + p);
        }
    }

    const std::string stage_dir = scratch_dir + "/stage";
    ensure_dir(stage_dir);
    std::vector<std::vector<uint8_t>> stage_buf(cfg.num_shards);
    std::vector<std::string> stage_paths(cfg.num_shards);
    std::vector<uint64_t> stage_off(cfg.num_shards, 0);
    std::vector<std::mutex> shard_mu(cfg.num_shards);
    const size_t flush_threshold = std::max<size_t>(rec_bytes, ((4ULL << 20) / rec_bytes) * rec_bytes);
    for (uint32_t sh = 0; sh < cfg.num_shards; ++sh) {
        char fname[64];
        std::snprintf(fname, sizeof(fname), "/sh_%04u.raw", sh);
        stage_paths[sh] = stage_dir + fname;
        create_empty_stage_file(stage_paths[sh]);
        stage_buf[sh].reserve(4096 * rec_bytes);
    }
    struct FusedCleanupGuard {
        const std::vector<std::string>& stage_paths;
        const std::string& scratch_dir;
        size_t t;
        bool keep_tmp;
        bool active = true;
        ~FusedCleanupGuard() {
            if (!active) return;
            for (const auto& p : stage_paths) ::unlink(p.c_str());
            if (!keep_tmp) {
                for (size_t s = 0; s < t; ++s) {
                    for (uint32_t w = 0; w < 12u; ++w) ::unlink(stream_slot_path(scratch_dir, "BH", s, w).c_str());
                }
            }
        }
    } cleanup{stage_paths, scratch_dir, t, cfg.keep_tmp, true};
    auto flush_shard = [&](uint32_t sh) {
        if (stage_buf[sh].empty()) return;
        append_stage_file(stage_paths[sh], stage_buf[sh].data(), stage_buf[sh].size());
        stage_off[sh] += stage_buf[sh].size();
        stage_buf[sh].clear();
    };

    // Column-stripe size bounded so t*12*n1*cur_cols*8 B stays small in RAM.
    const uint64_t max_slab_bytes = 32ULL << 30;
    const uint64_t per_col = std::max<uint64_t>(1ULL, static_cast<uint64_t>(t) * 12ULL * n1 * sizeof(uint64_t));
    const uint64_t cap_cols = std::max<uint64_t>(8ULL, (max_slab_bytes / per_col) & ~7ULL);
    const uint64_t blk_cols = std::max<uint64_t>(8ULL, std::min({cfg.stripe_cols, cap_cols, n2}) & ~7ULL);
    const uint64_t step_cols = blk_cols == 0 ? n2 : blk_cols;

    std::vector<std::vector<std::vector<uint64_t>>> slabs(t, std::vector<std::vector<uint64_t>>(12));
    std::vector<uint8_t> packed_slice;
    const uint32_t nt = std::max(1u, cfg.nthreads);

    // Per-thread reusable scratch buffers allocated ONCE outside the j0 stripe loop.
    struct P4ThreadScratch {
        std::vector<GenericDFTPlan::Workspace> ws_n1, ws12;
        std::vector<uint64_t> col_in, col_out, schan_col, crt_mat;
        std::vector<std::vector<uint8_t>> local_buf;
    };
    std::vector<P4ThreadScratch> tscratch(nt);
    for (uint32_t th = 0; th < nt; ++th) {
        tscratch[th].ws_n1.resize(t);
        tscratch[th].ws12.resize(t);
        for (size_t s = 0; s < t; ++s) {
            tscratch[th].ws_n1[s].init_for(plans[s].dft_n1);
            tscratch[th].ws12[s].init_for(plans[s].dft12);
        }
        tscratch[th].col_in.resize(n1);
        tscratch[th].col_out.resize(n1);
        tscratch[th].schan_col.resize(t * 12ULL * n1);
        tscratch[th].crt_mat.resize(t * 12ULL);
        tscratch[th].local_buf.resize(cfg.num_shards);
    }

    for (uint64_t j0 = 0; j0 < n2; j0 += step_cols) {
        const uint64_t j1 = std::min(n2, j0 + step_cols);
        const uint64_t cur_cols = j1 - j0;
        const uint64_t cur_n8 = (cur_cols + 7ULL) & ~7ULL;
        const uint64_t slice_bytes = (cur_n8 / 8ULL) * 50ULL;
        const uint64_t byte_off = (j0 / 8ULL) * 50ULL;
        packed_slice.resize(static_cast<size_t>(slice_bytes));

        for (size_t s = 0; s < t; ++s) {
            for (uint32_t w = 0; w < 12u; ++w) {
                slabs[s][w].resize(static_cast<size_t>(n1 * cur_cols));
                for (uint64_t m = 0; m < n1; ++m) {
                    if (!fS[s][w].read_all(m * spec.row_bytes + byte_off, packed_slice.data(), slice_bytes)) {
                        throw std::runtime_error("phase4_fused read slice failed");
                    }
                    unpack_row_50(packed_slice.data(), cur_cols,
                                  slabs[s][w].data() + static_cast<size_t>(m * cur_cols));
                }
            }
        }

        // Parallel fused IDFT_{n1} + untwist + IDFT12 + Explicit-CRT + sentinel + Hash87!
        std::atomic<bool> found_sentinel{false};
        std::atomic<bool> abort_flag{false};
        U128 sentinel_a{};
        std::mutex stage_mu;
        std::mutex err_mu;
        std::exception_ptr first_err;
        std::atomic<uint64_t> next_jj{0};
        const uint64_t kappa_n_orb = (plans[0].kappa * n_orb) % d_ord;
        auto worker = [&](uint32_t th) {
            try {
                auto& ws_n1 = tscratch[th].ws_n1;
                auto& ws12 = tscratch[th].ws12;
                auto& col_in = tscratch[th].col_in;
                auto& col_out = tscratch[th].col_out;
                auto& schan_col = tscratch[th].schan_col;
                auto& crt_mat = tscratch[th].crt_mat;
                auto& local_buf = tscratch[th].local_buf;
                for (uint32_t sh = 0; sh < cfg.num_shards; ++sh) local_buf[sh].clear();
                uint64_t tmp12[12], out12[12], col_crt[16];

                while (!abort_flag.load(std::memory_order_relaxed) &&
                       !found_sentinel.load(std::memory_order_relaxed)) {
                    const uint64_t jj = next_jj.fetch_add(1ULL);
                    if (jj >= cur_cols) break;
                    const uint64_t j_abs = j0 + jj;

                    // 1. Inverse DFT_{n1} + untwist for every (s, w)
                    for (size_t s = 0; s < t; ++s) {
                        const uint64_t q = plans[s].q;
                        for (uint32_t w = 0; w < 12u; ++w) {
                            for (uint64_t m = 0; m < n1; ++m) col_in[m] = slabs[s][w][static_cast<size_t>(m * cur_cols + jj)];
                            plans[s].dft_n1.apply_ws(col_in.data(), col_out.data(), /*inv=*/true, ws_n1[s]);
                            uint64_t* dst = schan_col.data() + (s * 12ULL + w) * n1;
                            for (uint64_t i = 0; i < n1; ++i) dst[i] = mulmod64(col_out[i], inv_eta_pow[s][w][i], q);
                        }
                    }

                    // 2. IDFT12 -> Explicit-CRT -> sentinel -> Hash87
                    for (uint64_t i = 0; i < n1; ++i) {
                        for (size_t s = 0; s < t; ++s) {
                            for (uint32_t w = 0; w < 12u; ++w) tmp12[w] = schan_col[(s * 12ULL + w) * n1 + i];
                            plans[s].dft12.apply_ws(tmp12, out12, /*inv=*/true, ws12[s]);
                            for (uint32_t r0 = 0; r0 < 12u; ++r0) crt_mat[r0 * t + s] = out12[r0];
                        }
                        const uint64_t j0_base = i * n2 + j_abs;
                        for (uint32_t r0 = 0; r0 < 12u; ++r0) {
                            for (size_t s = 0; s < t; ++s) col_crt[s] = crt_mat[r0 * t + s];
                            const U128 val = crt.reconstruct(col_crt);
                            if (val == sentinel) {
                                const uint64_t phi_idx = (j0_base + (static_cast<uint64_t>(r0) * kappa_n_orb) % d_ord) % d_ord;
                                const U128 den = modr.mul_std(beta, modr.pow_std(omega, U128{phi_idx, 0}));
                                if (!den.is_zero()) {
                                    const U128 a_cand = modr.mul_std(modr.neg(alpha), modr.inv_std(den));
                                    if (ctx.pow12(g_base, a_cand) == z_target) {
                                        std::lock_guard<std::mutex> lk(stage_mu);
                                        if (!found_sentinel.load()) {
                                            found_sentinel.store(true);
                                            sentinel_a = a_cand;
                                        }
                                        return;
                                    }
                                }
                            }
                            const Hash87 h = hash_fp128_87(val);
                            const uint32_t sh = h87_shard(h, cfg.num_shards);
                            if (use_10b) {
                                const RawHash10 r10 = pack_h87_10(h);
                                local_buf[sh].insert(local_buf[sh].end(), r10.b, r10.b + sizeof(RawHash10));
                            } else {
                                const RawHash87 r11 = pack_h87_11(h);
                                local_buf[sh].insert(local_buf[sh].end(), r11.b, r11.b + sizeof(RawHash87));
                            }
                        }
                    }
                }
                // Merge local shard buffers under stage_mu; perform disk I/O outside stage_mu!
                std::vector<std::pair<uint32_t, std::vector<uint8_t>>> pending_flushes;
                {
                    std::lock_guard<std::mutex> lk(stage_mu);
                    for (uint32_t sh = 0; sh < cfg.num_shards; ++sh) {
                        if (!local_buf[sh].empty()) {
                            stage_buf[sh].insert(stage_buf[sh].end(), local_buf[sh].begin(), local_buf[sh].end());
                            if (stage_buf[sh].size() >= flush_threshold) {
                                std::vector<uint8_t> chunk;
                                chunk.swap(stage_buf[sh]);
                                pending_flushes.emplace_back(sh, std::move(chunk));
                            }
                        }
                    }
                }
                for (auto& pf : pending_flushes) {
                    const uint32_t sh = pf.first;
                    std::lock_guard<std::mutex> slk(shard_mu[sh]);
                    append_stage_file(stage_paths[sh], pf.second.data(), pf.second.size());
                    stage_off[sh] += pf.second.size();
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!first_err) first_err = std::current_exception();
                abort_flag.store(true, std::memory_order_relaxed);
            }
        };
        if (nt <= 1u) {
            worker(0u);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(nt);
            for (uint32_t th = 0; th < nt; ++th) pool.emplace_back(worker, th);
            for (auto& tr : pool) tr.join();
        }
        if (first_err) std::rethrow_exception(first_err);
        if (found_sentinel.load()) {
            out.hit_zero_sentinel = true;
            out.secret_a = sentinel_a;
            break;
        }
    }

    for (size_t s = 0; s < t; ++s) {
        for (uint32_t w = 0; w < 12u; ++w) {
            fS[s][w].close();
            if (!cfg.keep_tmp) ::unlink(stream_slot_path(scratch_dir, "BH", s, w).c_str());
        }
    }
    if (out.hit_zero_sentinel) {
        for (uint32_t sh = 0; sh < cfg.num_shards; ++sh) {
            ::unlink(stage_paths[sh].c_str());
        }
        return out;
    }

    for (uint32_t sh = 0; sh < cfg.num_shards; ++sh) {
        flush_shard(sh);
    }

    if (persist_tile) ensure_dir(gcs_tile_subdir(tile_dir, tile_idx));
    std::atomic<double> total_bits_a{0.0};
    std::atomic<uint64_t> total_entries_a{0};
    std::atomic<uint32_t> next_sh{0};
    std::atomic<bool> merge_abort{false};
    std::mutex hits_mu, merge_err_mu;
    std::exception_ptr merge_err;

    uint64_t max_shard_bytes = 0ULL;
    for (uint32_t sh = 0; sh < cfg.num_shards; ++sh) {
        if (stage_off[sh] > max_shard_bytes) max_shard_bytes = stage_off[sh];
    }
    const uint64_t max_ram_bytes = 64ULL << 30;
    const uint64_t max_n = max_shard_bytes / rec_bytes;
    const uint64_t per_merge_worker =
        max_n * (2ULL * sizeof(Hash87) + rec_bytes) + (64ULL << 20);
    const uint32_t max_merge_ram = static_cast<uint32_t>(
        std::max<uint64_t>(1ULL, max_ram_bytes / std::max<uint64_t>(1ULL, per_merge_worker)));
    const uint32_t merge_nt = std::max(1u, std::min({cfg.nthreads, cfg.num_shards, max_merge_ram}));
    auto merge_worker = [&]() {
        try {
            while (!merge_abort.load(std::memory_order_relaxed)) {
                const uint32_t sh = next_sh.fetch_add(1u);
                if (sh >= cfg.num_shards) break;
                const uint64_t bytes = stage_off[sh];
                const size_t n = static_cast<size_t>(bytes / rec_bytes);
                std::vector<Hash87> entries(n);
                if (n > 0) {
                    DirectStripeFile fs;
                    if (!fs.open_file(stage_paths[sh], false, false)) throw std::runtime_error("stage reopen failed");
                    std::vector<uint8_t> raw_sh(bytes);
                    if (!fs.read_all(0, raw_sh.data(), bytes)) throw std::runtime_error("stage read failed");
                    fs.close();
                    if (use_10b) {
                        for (size_t k = 0; k < n; ++k) {
                            RawHash10 r10{};
                            std::memcpy(r10.b, raw_sh.data() + k * sizeof(RawHash10), sizeof(RawHash10));
                            entries[k] = unpack_h87_10(r10, sh, cfg.num_shards);
                        }
                    } else {
                        for (size_t k = 0; k < n; ++k) {
                            RawHash87 r11{};
                            std::memcpy(r11.b, raw_sh.data() + k * sizeof(RawHash87), sizeof(RawHash87));
                            entries[k] = unpack_h87_11(r11);
                        }
                    }
                }
                ::unlink(stage_paths[sh].c_str());

                if (persist_tile) {
                    const double bpe = write_gcs87_shard(
                        gcs_shard_path(tile_dir, tile_idx, sh), tile_idx, sh, cfg.num_shards, entries);
                    double old_b = total_bits_a.load(std::memory_order_relaxed);
                    while (!total_bits_a.compare_exchange_weak(
                        old_b, old_b + bpe * static_cast<double>(n), std::memory_order_relaxed)) {}
                } else {
                    std::sort(entries.begin(), entries.end());
                }
                total_entries_a.fetch_add(n, std::memory_order_relaxed);

                std::vector<StreamHit> local_hits;
                for (size_t k = 1; k < entries.size(); ++k) {
                    if (entries[k] == entries[k - 1] && (k == 1 || !(entries[k] == entries[k - 2]))) {
                        local_hits.push_back(StreamHit{tile_idx, entries[k]});
                    }
                }
                if (!entries.empty()) {
                    for (uint32_t prev = 0; prev < prev_tiles_count; ++prev) {
                        const std::vector<Hash87> prior = read_gcs87_shard(
                            gcs_shard_path(tile_dir, prev, sh), true, prev, sh, cfg.num_shards);
                        size_t ia = 0, ib = 0;
                        while (ia < entries.size() && ib < prior.size()) {
                            if (entries[ia] == prior[ib]) {
                                local_hits.push_back(StreamHit{prev, entries[ia]});
                                ++ia; ++ib;
                            } else if (entries[ia] < prior[ib]) {
                                ++ia;
                            } else {
                                ++ib;
                            }
                        }
                    }
                }
                if (!local_hits.empty()) {
                    std::lock_guard<std::mutex> lk(hits_mu);
                    out.hits.insert(out.hits.end(), local_hits.begin(), local_hits.end());
                }
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(merge_err_mu);
            if (!merge_err) merge_err = std::current_exception();
            merge_abort.store(true, std::memory_order_relaxed);
        }
    };
    if (merge_nt <= 1u) {
        merge_worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(merge_nt);
        for (uint32_t th = 0; th < merge_nt; ++th) pool.emplace_back(merge_worker);
        for (auto& tr : pool) tr.join();
    }
    if (merge_err) std::rethrow_exception(merge_err);
    const double total_bits = total_bits_a.load();
    const uint64_t total_entries = total_entries_a.load();
    cleanup.active = false;
    out.avg_bits_per_entry = (!persist_tile || total_entries == 0) ? 0.0 : (total_bits / static_cast<double>(total_entries));
    return out;
}

// Recompute exact local index j in [0, d_ord) matching target hash `h` using the fused pipeline.
inline std::vector<uint64_t> stream_find_indices_for_hash_fused(
    const Fp12Ctx& ctx,
    const Mod128& modr,
    const SignedComb128& combG,
    const SignedComb128& combZ,
    const std::vector<PrimeCorrPlan>& plans,
    const ExplicitCRT128& crt,
    U128 omega,
    U128 alpha,
    U128 beta,
    Hash87 target_h,
    const std::string& scratch_dir,
    const StreamConfig& cfg)
{
    stream_eval_fused_tile_all_primes(ctx, modr, combG, combZ, plans, omega, alpha, beta, scratch_dir, cfg);
    const size_t t = plans.size();
    const uint64_t n1 = plans[0].n1, n2 = plans[0].n2, n_orb = plans[0].n_orb, d_ord = plans[0].d_ord;
    const Packed50MatrixSpec spec = Packed50MatrixSpec::make(n1, n2, cfg.use_direct);
    std::vector<uint64_t> found_js;

    std::vector<std::vector<std::vector<uint64_t>>> inv_eta_pow(
        t, std::vector<std::vector<uint64_t>>(12, std::vector<uint64_t>(n1, 1ULL)));
    std::vector<std::array<DirectStripeFile, 12>> fS(t);
    for (size_t s = 0; s < t; ++s) {
        const uint64_t q = plans[s].q;
        for (uint32_t w = 0; w < 12u; ++w) {
            const uint64_t ie = invmod64(powmod64(plans[s].psi, (w * plans[s].kappa_bar) % (12ULL * n1), q), q);
            for (uint64_t i = 1; i < n1; ++i) inv_eta_pow[s][w][i] = mulmod64(inv_eta_pow[s][w][i - 1], ie, q);
            if (!fS[s][w].open_file(stream_slot_path(scratch_dir, "BH", s, w), false, false)) {
                throw std::runtime_error("recompute_fused open failed");
            }
        }
    }

    const uint64_t max_slab_bytes = 32ULL << 30;
    const uint64_t per_col = std::max<uint64_t>(1ULL, static_cast<uint64_t>(t) * 12ULL * n1 * sizeof(uint64_t));
    const uint64_t cap_cols = std::max<uint64_t>(8ULL, (max_slab_bytes / per_col) & ~7ULL);
    const uint64_t blk_cols = std::max<uint64_t>(8ULL, std::min({cfg.stripe_cols, cap_cols, n2}) & ~7ULL);
    const uint64_t step_cols = blk_cols == 0 ? n2 : blk_cols;
    std::vector<std::vector<std::vector<uint64_t>>> slabs(t, std::vector<std::vector<uint64_t>>(12));
    std::vector<uint8_t> packed_slice;
    const uint32_t nt = std::max(1u, cfg.nthreads);
    const uint64_t kappa_n_orb = (plans[0].kappa * n_orb) % d_ord;

    for (uint64_t j0 = 0; j0 < n2; j0 += step_cols) {
        const uint64_t j1 = std::min(n2, j0 + step_cols);
        const uint64_t cur_cols = j1 - j0;
        const uint64_t slice_bytes = (((cur_cols + 7ULL) & ~7ULL) / 8ULL) * 50ULL;
        const uint64_t byte_off = (j0 / 8ULL) * 50ULL;
        packed_slice.resize(static_cast<size_t>(slice_bytes));
        for (size_t s = 0; s < t; ++s) {
            for (uint32_t w = 0; w < 12u; ++w) {
                slabs[s][w].resize(static_cast<size_t>(n1 * cur_cols));
                for (uint64_t m = 0; m < n1; ++m) {
                    if (!fS[s][w].read_all(m * spec.row_bytes + byte_off, packed_slice.data(), slice_bytes)) {
                        throw std::runtime_error("recompute_fused read failed");
                    }
                    unpack_row_50(packed_slice.data(), cur_cols,
                                  slabs[s][w].data() + static_cast<size_t>(m * cur_cols));
                }
            }
        }
        std::atomic<uint64_t> next_jj{0};
        std::atomic<bool> abort_flag{false};
        std::mutex found_mu, err_mu;
        std::exception_ptr first_err;
        auto worker = [&]() {
            try {
                std::vector<GenericDFTPlan::Workspace> ws_n1(t), ws12(t);
                for (size_t s = 0; s < t; ++s) {
                    ws_n1[s].init_for(plans[s].dft_n1);
                    ws12[s].init_for(plans[s].dft12);
                }
                std::vector<uint64_t> col_in(n1), col_out(n1), schan_col(t * 12ULL * n1), crt_mat(t * 12ULL);
                uint64_t tmp12[12], out12[12], col_crt[16];
                while (!abort_flag.load(std::memory_order_relaxed)) {
                    const uint64_t jj = next_jj.fetch_add(1ULL);
                    if (jj >= cur_cols) break;
                    for (size_t s = 0; s < t; ++s) {
                        const uint64_t q = plans[s].q;
                        for (uint32_t w = 0; w < 12u; ++w) {
                            for (uint64_t m = 0; m < n1; ++m) col_in[m] = slabs[s][w][static_cast<size_t>(m * cur_cols + jj)];
                            plans[s].dft_n1.apply_ws(col_in.data(), col_out.data(), true, ws_n1[s]);
                            uint64_t* dst = schan_col.data() + (s * 12ULL + w) * n1;
                            for (uint64_t i = 0; i < n1; ++i) dst[i] = mulmod64(col_out[i], inv_eta_pow[s][w][i], q);
                        }
                    }
                    for (uint64_t i = 0; i < n1; ++i) {
                        for (size_t s = 0; s < t; ++s) {
                            for (uint32_t w = 0; w < 12u; ++w) tmp12[w] = schan_col[(s * 12ULL + w) * n1 + i];
                            plans[s].dft12.apply_ws(tmp12, out12, true, ws12[s]);
                            for (uint32_t r0 = 0; r0 < 12u; ++r0) crt_mat[r0 * t + s] = out12[r0];
                        }
                        const uint64_t j0_base = i * n2 + (j0 + jj);
                        for (uint32_t r0 = 0; r0 < 12u; ++r0) {
                            for (size_t s = 0; s < t; ++s) col_crt[s] = crt_mat[r0 * t + s];
                            if (hash_fp128_87(crt.reconstruct(col_crt)) == target_h) {
                                std::lock_guard<std::mutex> lk(found_mu);
                                found_js.push_back((j0_base + (static_cast<uint64_t>(r0) * kappa_n_orb) % d_ord) % d_ord);
                            }
                        }
                    }
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!first_err) first_err = std::current_exception();
                abort_flag.store(true, std::memory_order_relaxed);
            }
        };
        if (nt <= 1u) {
            worker();
        } else {
            std::vector<std::thread> pool;
            pool.reserve(nt);
            for (uint32_t th = 0; th < nt; ++th) pool.emplace_back(worker);
            for (auto& tr : pool) tr.join();
        }
        if (first_err) std::rethrow_exception(first_err);
    }
    for (size_t s = 0; s < t; ++s) {
        for (uint32_t w = 0; w < 12u; ++w) {
            fS[s][w].close();
            if (!cfg.keep_tmp) ::unlink(stream_slot_path(scratch_dir, "BH", s, w).c_str());
        }
    }
    return found_js;
}

// ============================================================================
// Optional target loader for real ecdlp.live bn-128 challenge:
// Parses two hex F_{p^12} elements (12 x 128-bit hex limbs each) from a file
// or falls back to standard bn128_gt_generator when omitted.
// ============================================================================
inline bool parse_u128_hex(const std::string& s, U128& out) noexcept {
    std::string h = s;
    if (h.size() >= 2 && h[0] == '0' && (h[1] == 'x' || h[1] == 'X')) h = h.substr(2);
    if (h.empty() || h.size() > 32) return false;
    unsigned __int128 v = 0;
    for (char c : h) {
        v <<= 4;
        if (c >= '0' && c <= '9') v |= static_cast<unsigned __int128>(c - '0');
        else if (c >= 'a' && c <= 'f') v |= static_cast<unsigned __int128>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= static_cast<unsigned __int128>(c - 'A' + 10);
        else return false;
    }
    out = U128{static_cast<uint64_t>(v), static_cast<uint64_t>(v >> 64)};
    return true;
}

inline bool load_fp12_target_file(
    const std::string& path, const Fp12Ctx& ctx, const Mod128& modr, Fp12& g_out, Fp12& z_out)
{
    std::ifstream is(path);
    if (!is) return false;
    std::vector<U128> vals;
    std::string tok;
    while (is >> tok) {
        const size_t cpos = tok.find('#');
        if (cpos != std::string::npos) {
            if (cpos > 0) {
                const std::string head = tok.substr(0, cpos);
                U128 u{};
                if (!parse_u128_hex(head, u) || !(u < ctx.fp.m)) return false;
                vals.push_back(ctx.fp.to_mont(u));
            }
            std::string rest;
            std::getline(is, rest);
            continue;
        }
        U128 u{};
        if (!parse_u128_hex(tok, u) || !(u < ctx.fp.m)) return false;
        vals.push_back(ctx.fp.to_mont(u));
    }
    if (vals.size() != 24u) return false;
    for (int k = 0; k < 6; ++k) {
        g_out.c[k].c0 = vals[2 * k];
        g_out.c[k].c1 = vals[2 * k + 1];
        z_out.c[k].c0 = vals[12 + 2 * k];
        z_out.c[k].c1 = vals[12 + 2 * k + 1];
    }
    // Verify both elements lie in the order-r cyclotomic subgroup G_T with g != 1.
    const Fp12 one = ctx.one12();
    if (g_out == one) return false;
    if (ctx.pow12(g_out, modr.m) != one) return false;
    if (ctx.pow12(z_out, modr.m) != one) return false;
    return true;
}

} // namespace bn128_cc
