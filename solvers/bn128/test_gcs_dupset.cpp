#include "gcs_dupset.hpp"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace bn128;

static int g_fails = 0;
#define CHECK(cond, msg) do {                                                                 \
    if (!(cond)) { fprintf(stderr, "FAIL [%d]: %s\n", __LINE__, msg); ++g_fails; }            \
} while (0)

int main() {
    printf("bn128 GCS-DupSet test suite:\n");

    // 1. Exact duplicate recovery (including 3-way collision, gap==0, bucket-boundary)
    {
        constexpr uint64_t M = 1ULL << 20; // 1,048,576 outputs
        constexpr uint64_t K = 4096ULL;
        const uint32_t eff_bits = choose_eff_bits(M, K);
        const uint32_t b_bits = 10u; // 1,024 buckets (~1,024 items/bucket)
        const uint64_t suf_mask = (1ULL << (eff_bits - b_bits)) - 1ULL;
        GcsDupSet ds(b_bits, eff_bits);

        std::vector<uint64_t> stream(M);
        for (uint64_t i = 0; i < M; ++i) stream[i] = mix64(i);
        // Plant a 2-way collision, a 3-way collision, and bucket-boundary collisions (suffix 0 & max)
        stream[777777] = stream[12345];
        stream[500000] = stream[42];
        stream[999999] = stream[42];
        const uint64_t b0_zero = 0ULL;
        const uint64_t b0_max = suf_mask;
        stream[100] = b0_zero;
        stream[200] = b0_zero;
        stream[300] = b0_max;
        stream[400] = b0_max;

        // Ground-truth duplicate set over eff_bits truncated hashes
        std::unordered_map<uint64_t, uint32_t> counts;
        counts.reserve(M);
        for (uint64_t h : stream) {
            ++counts[ds.truncate_hash(h)];
            ds.pass1_insert(h);
        }
        std::unordered_set<uint64_t> truth;
        for (const auto& kv : counts) {
            if (kv.second >= 2u) truth.insert(kv.first);
        }

        GcsStats st = ds.finalize_pass1();
        CHECK(ds.dup_set == truth, "DupSet matches exact ground truth");

        // Pass 2: verify 100% recall on planted collisions
        size_t hits_pair = 0, hits_triple = 0, hits_zero = 0, hits_max = 0, total_hits = 0;
        for (uint64_t i = 0; i < M; ++i) {
            if (ds.is_candidate(stream[i])) {
                ++total_hits;
                if (stream[i] == stream[12345]) ++hits_pair;
                if (stream[i] == stream[42]) ++hits_triple;
                if (stream[i] == b0_zero) ++hits_zero;
                if (stream[i] == b0_max) ++hits_max;
            }
        }
        CHECK(hits_pair >= 2, "2-way collision recovered with 0 false negatives");
        CHECK(hits_triple >= 3, "3-way collision recovered with 0 false negatives");
        CHECK(hits_zero >= 2, "bucket-boundary suffix==0 collision recovered");
        CHECK(hits_max >= 2, "bucket-boundary suffix==max collision recovered");
        CHECK(st.bits_per_entry < st.shannon_bits + 1.0, "GCS within 1.0 bit/entry of Shannon bound");
        printf("  [ok] M=2^20 K=%llu eff=%ub bkt=%ub: %.2f bits/entry (Shannon %.2f, gap +%.2f b), bytes=%.2f MiB (vs 16B: %.1fx smaller), dup_keys=%llu pass2_hits=%zu\n",
               static_cast<unsigned long long>(K), st.eff_bits, st.bucket_bits,
               st.bits_per_entry, st.shannon_bits, st.bits_per_entry - st.shannon_bits,
               static_cast<double>(st.total_bytes) / (1024.0 * 1024.0),
               16.0 / (st.bits_per_entry / 8.0),
               static_cast<unsigned long long>(st.dup_keys), total_hits);
    }

    // 2. Bigger M = 2^22 with tighter K = 16,384 (mirrors bn-128 ratio!)
    {
        constexpr uint64_t M = 1ULL << 22; // 4,194,304 outputs
        constexpr uint64_t K = 16384ULL;
        const uint32_t eff_bits = choose_eff_bits(M, K);
        const uint32_t b_bits = 12u;
        GcsDupSet ds(b_bits, eff_bits);
        for (uint64_t i = 0; i < M; ++i) {
            uint64_t h = (i == 3141592ULL) ? mix64(271828ULL) : mix64(i);
            ds.pass1_insert(h);
        }
        GcsStats st = ds.finalize_pass1();
        CHECK(ds.is_candidate(mix64(271828ULL)), "M=2^22 planted collision flagged");
        CHECK(st.bits_per_entry < st.shannon_bits + 1.0, "M=2^22 within 1.0 bit of Shannon");
        printf("  [ok] M=2^22 K=%llu eff=%ub bkt=%ub: %.2f bits/entry (Shannon %.2f, gap +%.2f b), vs 16B: %.1fx smaller\n",
               static_cast<unsigned long long>(K), st.eff_bits, st.bucket_bits,
               st.bits_per_entry, st.shannon_bits, st.bits_per_entry - st.shannon_bits,
               16.0 / (st.bits_per_entry / 8.0));
    }

    // 3. Edge cases: eff_bits=64, empty & singleton buckets, rice_p=0, invalid ctor args
    {
        GcsDupSet ds64(4u, 64u);
        ds64.pass1_insert(0ULL);
        ds64.pass1_insert(0ULL);
        ds64.pass1_insert(~0ULL);
        ds64.pass1_insert(~0ULL);
        ds64.pass1_insert(0x123456789abcdef0ULL);
        GcsStats st = ds64.finalize_pass1();
        CHECK(st.dup_keys == 2u, "eff_bits=64 recovers 0 and UINT64_MAX duplicates");
        CHECK(ds64.is_candidate(0ULL) && ds64.is_candidate(~0ULL), "eff_bits=64 hits exact");
        CHECK(!ds64.is_candidate(0x123456789abcdef0ULL), "eff_bits=64 singleton not flagged");

        GcsBucket bkt;
        bkt.encode_from_sorted({}, 8u);
        CHECK(bkt.count == 0 && bkt.data.empty(), "empty bucket encodes to 0 bytes");
        bkt.encode_from_sorted({0, 0, 1, 2, 2, 2, 3}, 2u); // dense -> rice_p == 0
        std::vector<uint64_t> dups;
        bkt.find_duplicate_suffixes([&](uint64_t s) { dups.push_back(s); });
        CHECK(bkt.rice_p == 0 && dups.size() == 2 && dups[0] == 0 && dups[1] == 2,
              "rice_p==0 dense duplicates decoded accurately");

        bool threw = false;
        try { GcsDupSet bad(10u, 65u); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw, "invalid e_bits=65 throws without UB");
        printf("  [ok] edge cases: eff=64b, empty/singleton buckets, rice_p=0, invalid ctor\n");
    }

    if (g_fails != 0) return 1;
    printf("ALL GCS-DUPSET CHECKS PASSED\n");
    return 0;
}
