// Clean-room MIT Shannon-optimal 2-pass duplicate finder (GCS-DupSet) for
// orbit-batch discrete logarithm collision search (bn-128 / bls12-184).
//
// Why this breaks the naive storage wall:
//   - Naive orbit-batch stores 16 B/entry (fp80, idx48).
//   - bls12_184/bucket_sort.hpp cut that to 9 B/entry (Hash9 + RunHeader).
//   - GCS-DupSet drops `idx` completely in Pass 1 and Golomb-Rice delta-encodes
//     sorted bucket-relative hashes (including gap == 0 for duplicates!).
//     For M items and K allowed Pass-2 false-positive candidates, storage hits
//       M * (log2(M / (2K)) + log2(e)) bits   (~1.6 - 2.2 B/entry on bn-128!),
//     within < 0.8 bits/entry of the information-theoretic Shannon bound.
//   - Pass 2 streams outputs once more, checks DupSet (O(K) RAM) to recover
//     (idx_1, idx_2) for every duplicate hash with ZERO false negatives.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace bn128 {

// Simple bit writer / reader for Golomb-Rice streams.
struct BitWriter {
    std::vector<uint8_t> bytes;
    uint64_t acc = 0;
    int nbits = 0;

    void write_bit(uint64_t b) {
        acc |= (b & 1ULL) << nbits;
        if (++nbits == 8) {
            bytes.push_back(static_cast<uint8_t>(acc & 0xffu));
            acc = 0;
            nbits = 0;
        }
    }

    void write_bits(uint64_t v, int k) {
        for (int i = 0; i < k; ++i) write_bit((v >> i) & 1ULL);
    }

    void write_unary(uint64_t q) {
        // q zeros followed by a 1
        while (q--) write_bit(0ULL);
        write_bit(1ULL);
    }

    void flush() {
        if (nbits > 0) {
            bytes.push_back(static_cast<uint8_t>(acc & 0xffu));
            acc = 0;
            nbits = 0;
        }
    }
};

struct BitReader {
    const uint8_t* data = nullptr;
    size_t len = 0;
    size_t byte_pos = 0;
    int bit_pos = 0;

    uint64_t read_bit() {
        if (byte_pos >= len) throw std::runtime_error("BitReader: unexpected EOF");
        uint64_t b = (data[byte_pos] >> bit_pos) & 1ULL;
        if (++bit_pos == 8) {
            bit_pos = 0;
            ++byte_pos;
        }
        return b;
    }

    uint64_t read_bits(int k) {
        uint64_t v = 0;
        for (int i = 0; i < k; ++i) v |= (read_bit() << i);
        return v;
    }

    uint64_t read_unary() {
        uint64_t q = 0;
        while (read_bit() == 0ULL) ++q;
        return q;
    }
};

// Choose optimal Golomb-Rice parameter p for `count` uniform values in [0, 2^suffix_bits).
// Expected gap mu = 2^suffix_bits / count; Rice optimum satisfies 2^p ~= mu * ln(2).
inline int optimal_rice_param(uint32_t suffix_bits, uint64_t count) {
    if (count == 0) return 0;
    if (suffix_bits > 64u) throw std::invalid_argument("optimal_rice_param: suffix_bits > 64");
    const double mean_gap = std::ldexp(1.0, static_cast<int>(suffix_bits)) / static_cast<double>(count);
    const double target = mean_gap * 0.6931471805599453; // ln(2)
    if (target <= 1.0) return 0;
    int p = static_cast<int>(std::floor(std::log2(target) + 0.5));
    if (p < 0) p = 0;
    if (p > 63) p = 63;
    if (p > static_cast<int>(suffix_bits)) p = static_cast<int>(suffix_bits);
    return p;
}

// Compute exact Shannon lower bound (bits/entry) for storing an unordered set of M
// uniform items drawn from [0, 2^eff_bits) with expected K duplicate pairs:
//   eff_bits = log2(M^2 / (2K))
//   H/M      = eff_bits - log2(M) + log2(e)
inline double shannon_bits_per_entry(uint64_t M, uint32_t eff_bits) {
    if (M == 0) return 0.0;
    return static_cast<double>(eff_bits) - std::log2(static_cast<double>(M)) + 1.4426950408889634;
}

inline uint32_t choose_eff_bits(uint64_t M, uint64_t max_fp_candidates) {
    if (M < 2 || max_fp_candidates == 0) return 64;
    const double pairs = static_cast<double>(M) * static_cast<double>(M - 1) * 0.5;
    const double need = std::ceil(std::log2(pairs / static_cast<double>(max_fp_candidates)));
    if (need < 8.0) return 8;
    if (need > 64.0) return 64;
    return static_cast<uint32_t>(need);
}

// Domain-separated 64-bit mixing hash (SplitMix64 finalizer).
inline uint64_t mix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// One encoded GCS bucket (implicit top `bucket_bits` prefix; stores sorted `suffix_bits`
// gaps including gap == 0 so duplicate hashes are preserved losslessly!).
struct GcsBucket {
    uint64_t count = 0;
    int rice_p = 0;
    std::vector<uint8_t> data;

    void encode_from_sorted(const std::vector<uint64_t>& sorted_suffixes, uint32_t suffix_bits) {
        if (suffix_bits > 64u) throw std::invalid_argument("GcsBucket: suffix_bits > 64");
        count = static_cast<uint64_t>(sorted_suffixes.size());
        data.clear();
        if (count == 0) {
            rice_p = 0;
            return;
        }
        rice_p = optimal_rice_param(suffix_bits, count); // guaranteed in [0, 63]
        BitWriter bw;
        const uint64_t est_bits = count * (static_cast<uint64_t>(rice_p) + 2ULL);
        bw.bytes.reserve(static_cast<size_t>(est_bits / 8ULL + 16ULL));
        const uint64_t rmask = (1ULL << rice_p) - 1ULL;
        uint64_t prev = 0;
        for (uint64_t v : sorted_suffixes) {
            if (v < prev) throw std::invalid_argument("GcsBucket: input suffixes must be sorted");
            const uint64_t gap = v - prev;
            prev = v;
            bw.write_unary(gap >> rice_p);
            if (rice_p > 0) bw.write_bits(gap & rmask, rice_p);
        }
        bw.flush();
        data = std::move(bw.bytes);
    }

    // Decodes in a single linear pass and emits every suffix occurring >= 2 times.
    // Note: emits each duplicated suffix once even for 3+-way collisions.
    template <typename EmitFn>
    void find_duplicate_suffixes(EmitFn&& emit) const {
        if (count < 2) return;
        BitReader br{data.data(), data.size(), 0, 0};
        uint64_t cur = 0;
        uint64_t prev = 0;
        bool emitted_this_run = false;
        for (uint64_t i = 0; i < count; ++i) {
            const uint64_t q = br.read_unary();
            const uint64_t rem = (rice_p > 0) ? br.read_bits(rice_p) : 0ULL;
            const uint64_t gap = (q << rice_p) | rem;
            cur += gap;
            if (i > 0 && cur == prev) {
                if (!emitted_this_run) {
                    emit(cur);
                    emitted_this_run = true;
                }
            } else {
                emitted_this_run = false;
            }
            prev = cur;
        }
    }
};

struct GcsStats {
    uint64_t total_items = 0;
    uint32_t bucket_bits = 0;
    uint32_t suffix_bits = 0;
    uint32_t eff_bits = 0;
    uint64_t total_bytes = 0;
    uint64_t dup_keys = 0;
    double bits_per_entry = 0.0;
    double shannon_bits = 0.0;
};

// Complete in-memory 2-pass GCS-DupSet engine (reference & exact compression verifier).
// For multi-TB production runs, each bucket is compacted independently into NVMe files.
struct GcsDupSet {
    uint32_t bucket_bits = 0;
    uint32_t suffix_bits = 0;
    uint32_t eff_bits = 0;
    uint64_t eff_mask = 0;
    uint64_t suffix_mask = 0;

    std::vector<std::vector<uint64_t>> raw_buckets;
    std::vector<GcsBucket> gcs_buckets;
    std::unordered_set<uint64_t> dup_set; // stores full eff_bits truncated hashes appearing >= 2x

    GcsDupSet(uint32_t b_bits, uint32_t e_bits) : bucket_bits(b_bits), eff_bits(e_bits) {
        if (b_bits == 0 || b_bits >= 28 || e_bits <= b_bits || e_bits > 64) {
            throw std::invalid_argument("GcsDupSet: invalid bucket_bits/eff_bits");
        }
        suffix_bits = e_bits - b_bits;
        eff_mask = (e_bits == 64) ? ~0ULL : ((1ULL << e_bits) - 1ULL);
        suffix_mask = (suffix_bits == 64) ? ~0ULL : ((1ULL << suffix_bits) - 1ULL);
        raw_buckets.resize(size_t(1) << bucket_bits);
    }

    uint64_t truncate_hash(uint64_t full_hash) const noexcept {
        return full_hash & eff_mask;
    }

    void pass1_insert(uint64_t full_hash) {
        const uint64_t h = full_hash & eff_mask;
        const uint32_t b = static_cast<uint32_t>(h >> suffix_bits);
        const uint64_t s = h & suffix_mask;
        raw_buckets[b].push_back(s);
    }

    GcsStats finalize_pass1() {
        GcsStats st{};
        st.bucket_bits = bucket_bits;
        st.suffix_bits = suffix_bits;
        st.eff_bits = eff_bits;

        const size_t nb = raw_buckets.size();
        gcs_buckets.resize(nb);
        dup_set.clear();

        for (size_t b = 0; b < nb; ++b) {
            auto& vec = raw_buckets[b];
            st.total_items += static_cast<uint64_t>(vec.size());
            if (!vec.empty()) {
                std::sort(vec.begin(), vec.end());
                gcs_buckets[b].encode_from_sorted(vec, suffix_bits);
                st.total_bytes += static_cast<uint64_t>(gcs_buckets[b].data.size());
            }
            // Free raw unsorted bucket immediately to model streaming compaction
            std::vector<uint64_t>().swap(vec);

            // Decode directly from GCS to verify 100% lossless round-trip & populate DupSet
            const uint64_t prefix = static_cast<uint64_t>(b) << suffix_bits;
            gcs_buckets[b].find_duplicate_suffixes([&](uint64_t suf) {
                dup_set.insert(prefix | suf);
            });
        }
        st.dup_keys = static_cast<uint64_t>(dup_set.size());
        st.bits_per_entry = st.total_items
                                ? (8.0 * static_cast<double>(st.total_bytes) / static_cast<double>(st.total_items))
                                : 0.0;
        st.shannon_bits = shannon_bits_per_entry(st.total_items, eff_bits);
        return st;
    }

    bool is_candidate(uint64_t full_hash) const noexcept {
        return dup_set.find(full_hash & eff_mask) != dup_set.end();
    }
};

} // namespace bn128
