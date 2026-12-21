// Clean-room MIT disk-backed streaming GCS-DupSet engine for bn-128 / bls12-184.
//
// Gate 1-2 streaming shard prototype:
//   - Optional t-bit distinguished-output filter (keep iff passes_dp(h)).
//   - Flushes every `shard_limit` sorted hashes to a Golomb-Rice compressed
//     shard file on disk (preserving gap == 0 for duplicates — never writes raw
//     12-16 B/e scratch files).
//   - finalize_pass1() performs a k-way merge across the compressed shards,
//     populating CompactDupSet and tallying the exact global-Shannon compacted
//     GCS byte count (`final_gcs_bytes`).
//   - Production multi-TB note: partition incoming outputs directly into `2^B`
//     append-only bucket files (stripping the B-bit prefix to avoid
//     +log2(shard_count) Pass-1 overhead) and stream each bucket through a
//     bounded-buffer reader rather than loading all shard payloads into RAM.
#pragma once

#include "gcs_dupset.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

namespace bn128 {

// Compact open-addressed uint64_t hash set (linear probing, sentinel ~0ULL + separate flag).
struct CompactDupSet {
    static constexpr uint64_t EMPTY = ~0ULL;
    std::vector<uint64_t> slots;
    size_t mask = 0;
    size_t count = 0;
    bool has_empty_key = false;

    explicit CompactDupSet(size_t capacity_hint = 1024) {
        size_t cap = 64;
        const size_t target = capacity_hint + (capacity_hint >> 1) + 64; // ~0.67 max load
        while (cap < target) cap <<= 1;
        slots.assign(cap, EMPTY);
        mask = cap - 1;
    }

    size_t memory_bytes() const noexcept { return slots.size() * sizeof(uint64_t); }

    void grow() {
        std::vector<uint64_t> old = std::move(slots);
        slots.assign(old.size() * 2, EMPTY);
        mask = slots.size() - 1;
        count = 0;
        for (uint64_t k : old) {
            if (k != EMPTY) insert_internal(k);
        }
    }

    void insert_internal(uint64_t key) noexcept {
        size_t idx = static_cast<size_t>(mix64(key)) & mask;
        while (true) {
            uint64_t cur = slots[idx];
            if (cur == key) return;
            if (cur == EMPTY) {
                slots[idx] = key;
                ++count;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    void insert(uint64_t key) {
        if (key == EMPTY) {
            has_empty_key = true;
            return;
        }
        if ((count + 1) * 3 >= slots.size() * 2) grow();
        insert_internal(key);
    }

    bool contains(uint64_t key) const noexcept {
        if (key == EMPTY) return has_empty_key;
        size_t idx = static_cast<size_t>(mix64(key)) & mask;
        while (true) {
            uint64_t cur = slots[idx];
            if (cur == key) return true;
            if (cur == EMPTY) return false;
            idx = (idx + 1) & mask;
        }
    }

    size_t size() const noexcept { return count + (has_empty_key ? 1 : 0); }
};

struct StreamingGcsStats {
    uint64_t total_seen = 0;
    uint64_t total_kept = 0;
    uint64_t shard_count = 0;
    uint64_t final_gcs_bytes = 0;   // exact compacted global-Shannon GCS size
    uint64_t peak_disk_bytes = 0;   // peak shard disk bytes during Pass 1
    uint64_t dup_keys = 0;
    uint64_t dupset_ram_bytes = 0;
    uint32_t eff_bits = 0;
    uint32_t dp_bits = 0;
    double bits_per_entry = 0.0;    // compacted final bits/entry (vs global Shannon!)
    double shard_bits_per_entry = 0.0; // raw per-shard Pass-1 bits/entry (~+log2(shard_count))
    double shannon_bits = 0.0;
};

class StreamingGcsDupSet {
public:
    StreamingGcsDupSet(const std::filesystem::path& work_dir,
                       uint32_t eff_bits_in,
                       uint32_t dp_bits_in = 0,
                       size_t shard_limit_in = (1u << 20),
                       size_t dup_cap_hint = 4096)
        : dir_(work_dir),
          eff_bits_(eff_bits_in),
          dp_bits_(dp_bits_in),
          shard_limit_(shard_limit_in),
          dup_set_(dup_cap_hint)
    {
        if (eff_bits_ == 0 || eff_bits_ > 64) {
            throw std::invalid_argument("StreamingGcsDupSet: eff_bits must be in [1, 64]");
        }
        if (dp_bits_ > 32) {
            throw std::invalid_argument("StreamingGcsDupSet: dp_bits must be <= 32");
        }
        if (shard_limit_ == 0) {
            throw std::invalid_argument("StreamingGcsDupSet: shard_limit must be > 0");
        }
        eff_mask_ = (eff_bits_ == 64) ? ~0ULL : ((1ULL << eff_bits_) - 1ULL);
        dp_mask_ = (dp_bits_ == 0) ? 0ULL : ((1ULL << dp_bits_) - 1ULL);
        std::filesystem::create_directories(dir_);
        buf_.reserve(shard_limit_);
    }

    ~StreamingGcsDupSet() {
        cleanup_shards();
    }

    StreamingGcsDupSet(const StreamingGcsDupSet&) = delete;
    StreamingGcsDupSet& operator=(const StreamingGcsDupSet&) = delete;
    StreamingGcsDupSet(StreamingGcsDupSet&&) = delete;
    StreamingGcsDupSet& operator=(StreamingGcsDupSet&&) = delete;

    static uint64_t hash_pair(uint64_t lo, uint64_t hi) noexcept {
        return mix64(lo ^ mix64(hi + 0x517cc1b727220a95ULL));
    }

    bool passes_dp(uint64_t full_hash) const noexcept {
        return dp_bits_ == 0 || ((mix64(full_hash ^ 0xd6e8feb86659fd93ULL) & dp_mask_) == 0ULL);
    }

    void pass1_insert(uint64_t full_hash) {
        ++stats_.total_seen;
        if (!passes_dp(full_hash)) return;
        ++stats_.total_kept;
        buf_.push_back(full_hash & eff_mask_);
        if (buf_.size() >= shard_limit_) flush_shard();
    }

    StreamingGcsStats finalize_pass1() {
        if (!buf_.empty()) flush_shard();

        stats_.eff_bits = eff_bits_;
        stats_.dp_bits = dp_bits_;
        stats_.shard_count = static_cast<uint64_t>(shard_paths_.size());

        // K-way merge compressed shards directly into:
        //   (1) CompactDupSet (any value occurring >= 2x), AND
        //   (2) Global Golomb-Rice compacted byte-count (using optimal global rice_p).
        struct Cursor {
            uint64_t count = 0;
            uint64_t pos = 0;
            int rice_p = 0;
            uint64_t cur = 0;
            std::vector<uint8_t> data;
            BitReader br{};

            void load(const std::filesystem::path& path) {
                std::ifstream in(path, std::ios::binary);
                if (!in) throw std::runtime_error("StreamingGcsDupSet: failed to open shard");
                uint32_t rp = 0;
                uint64_t cnt = 0, dlen = 0;
                in.read(reinterpret_cast<char*>(&cnt), sizeof(cnt));
                in.read(reinterpret_cast<char*>(&rp), sizeof(rp));
                in.read(reinterpret_cast<char*>(&dlen), sizeof(dlen));
                if (!in) throw std::runtime_error("StreamingGcsDupSet: truncated shard header");
                if (rp > 63u) throw std::runtime_error("StreamingGcsDupSet: corrupt shard rice_p > 63");
                count = cnt;
                rice_p = static_cast<int>(rp);
                data.resize(static_cast<size_t>(dlen));
                if (dlen > 0) {
                    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(dlen));
                    if (!in) throw std::runtime_error("StreamingGcsDupSet: truncated shard payload");
                }
                br = BitReader{data.data(), data.size(), 0, 0};
                pos = 0;
                cur = 0;
            }

            bool next() {
                if (pos >= count) return false;
                uint64_t q = br.read_unary();
                uint64_t rem = (rice_p > 0) ? br.read_bits(rice_p) : 0ULL;
                cur += (q << rice_p) | rem;
                ++pos;
                return true;
            }
        };

        std::vector<Cursor> cursors(shard_paths_.size());
        struct PQItem {
            uint64_t val;
            size_t shard_idx;
            bool operator>(const PQItem& o) const noexcept { return val > o.val; }
        };
        std::priority_queue<PQItem, std::vector<PQItem>, std::greater<PQItem>> pq;

        for (size_t i = 0; i < shard_paths_.size(); ++i) {
            cursors[i].load(shard_paths_[i]);
            if (cursors[i].next()) pq.push(PQItem{cursors[i].cur, i});
        }

        const int global_rp = optimal_rice_param(eff_bits_, stats_.total_kept);
        uint64_t final_bits = 0;
        bool has_prev = false;
        uint64_t prev = 0;
        bool emitted = false;

        while (!pq.empty()) {
            PQItem top = pq.top();
            pq.pop();
            const uint64_t gap = has_prev ? (top.val - prev) : top.val;
            final_bits += (gap >> global_rp) + 1ULL + static_cast<uint64_t>(global_rp);

            if (has_prev && top.val == prev) {
                if (!emitted) {
                    dup_set_.insert(top.val);
                    emitted = true;
                }
            } else {
                has_prev = true;
                prev = top.val;
                emitted = false;
            }
            if (cursors[top.shard_idx].next()) {
                pq.push(PQItem{cursors[top.shard_idx].cur, top.shard_idx});
            }
        }

        cleanup_shards();

        stats_.final_gcs_bytes = (final_bits + 7ULL) / 8ULL;
        stats_.dup_keys = static_cast<uint64_t>(dup_set_.size());
        stats_.dupset_ram_bytes = static_cast<uint64_t>(dup_set_.memory_bytes());
        stats_.bits_per_entry = stats_.total_kept
                                    ? (8.0 * static_cast<double>(stats_.final_gcs_bytes) /
                                       static_cast<double>(stats_.total_kept))
                                    : 0.0;
        stats_.shard_bits_per_entry = stats_.total_kept
                                          ? (8.0 * static_cast<double>(stats_.peak_disk_bytes) /
                                             static_cast<double>(stats_.total_kept))
                                          : 0.0;
        stats_.shannon_bits = shannon_bits_per_entry(stats_.total_kept, eff_bits_);
        return stats_;
    }

    bool is_candidate(uint64_t full_hash) const noexcept {
        if (!passes_dp(full_hash)) return false;
        return dup_set_.contains(full_hash & eff_mask_);
    }

    const CompactDupSet& dup_set() const noexcept { return dup_set_; }
    const StreamingGcsStats& stats() const noexcept { return stats_; }

    void cleanup_shards() noexcept {
        std::error_code ec;
        for (const auto& p : shard_paths_) std::filesystem::remove(p, ec);
        shard_paths_.clear();
    }

private:
    void flush_shard() {
        std::sort(buf_.begin(), buf_.end());
        GcsBucket bkt;
        bkt.encode_from_sorted(buf_, eff_bits_);
        buf_.clear();

        auto path = dir_ / ("gcs_shard_" + std::to_string(shard_paths_.size()) + ".bin");
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("StreamingGcsDupSet: failed to write shard");
        const uint64_t cnt = bkt.count;
        const uint32_t rp = static_cast<uint32_t>(bkt.rice_p);
        const uint64_t dlen = static_cast<uint64_t>(bkt.data.size());
        out.write(reinterpret_cast<const char*>(&cnt), sizeof(cnt));
        out.write(reinterpret_cast<const char*>(&rp), sizeof(rp));
        out.write(reinterpret_cast<const char*>(&dlen), sizeof(dlen));
        if (dlen > 0) out.write(reinterpret_cast<const char*>(bkt.data.data()), static_cast<std::streamsize>(dlen));
        out.close();
        if (!out) throw std::runtime_error("StreamingGcsDupSet: short write on shard");

        stats_.peak_disk_bytes += sizeof(cnt) + sizeof(rp) + sizeof(dlen) + dlen;
        shard_paths_.push_back(std::move(path));
    }

    std::filesystem::path dir_;
    uint32_t eff_bits_ = 0;
    uint32_t dp_bits_ = 0;
    size_t shard_limit_ = 0;
    uint64_t eff_mask_ = 0;
    uint64_t dp_mask_ = 0;
    std::vector<uint64_t> buf_;
    std::vector<std::filesystem::path> shard_paths_;
    CompactDupSet dup_set_;
    StreamingGcsStats stats_{};
};

} // namespace bn128
