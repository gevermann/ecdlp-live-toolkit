#include "bucket_sort.hpp"

#include <cassert>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__) || __has_include(<unistd.h>)
#include <unistd.h>
#endif

using namespace bls12_184;

namespace {

Fp make_fp(uint64_t seed) {
    const uint64_t w0 = detail::mix64(seed);
    const uint64_t w1 = detail::mix64(w0 ^ 0x123456789abcdef0ULL);
    const uint64_t w2 = detail::mix64(w1 ^ 0xfedcba9876543210ULL) & 0x00ffffffffffffffULL;
    return Fp{{w0, w1, w2}};
}

std::pair<uint32_t, uint32_t> norm_pair(uint32_t a, uint32_t b) {
    return a <= b ? std::make_pair(a, b) : std::make_pair(b, a);
}

void test_hash9_and_types() {
    static_assert(sizeof(Hash9) == 9);
    static_assert(sizeof(RunHeader) == 8);

    const Hash9 a = Hash9::from_lo_hi(0x0102030405060708ULL, 0x00);
    const Hash9 b = Hash9::from_lo_hi(0x0102030405060709ULL, 0x00);
    const Hash9 c = Hash9::from_lo_hi(0x0000000000000000ULL, 0x01);
    const Hash9 d = Hash9::from_lo_hi(0xffffffffffffffffULL, 0xff);

    assert(a.lo64() == 0x0102030405060708ULL && a.hi8() == 0x00);
    assert(d.lo64() == 0xffffffffffffffffULL && d.hi8() == 0xff);
    assert(a < b && b < c && c < d);
    assert(!(b < a) && !(d < c));
    assert(a == Hash9::from_lo_hi(0x0102030405060708ULL, 0x00));
    std::printf("[PASS] Hash9 9-byte layout, round-trip, and ordering\n");
}

void test_hash_distribution_and_disjointness() {
    constexpr uint32_t B = 8;
    std::vector<uint32_t> hist(1U << B, 0);
    constexpr size_t N = 1U << 15;
    for (size_t i = 0; i < N; ++i) {
        const BucketEntry e = hash_fp_to_bucket(make_fp(i), B);
        assert(e.bucket_id < (1U << B));
        hist[e.bucket_id]++;
    }
    const double mean = double(N) / double(1U << B);
    for (uint32_t cnt : hist) {
        // Expect 128 +/- ~11; fail if wildly skewed (>2.5x or <0.25x mean).
        assert(cnt > mean * 0.25 && cnt < mean * 2.5);
    }
    std::printf("[PASS] hash_fp_to_bucket distribution across 2^%u buckets\n", B);
}

void test_within_and_cross_block_and_replay(const std::filesystem::path& tmp_dir) {
    const auto dir = tmp_dir / "basic";
    std::filesystem::remove_all(dir);

    constexpr uint32_t B = 6;  // 64 buckets
    BucketShardWriter writer(dir, B);

    // Build 4 blocks of 4,096 Fp elements each.
    constexpr size_t blk_size = 4096;
    std::vector<std::vector<Fp>> blocks(4, std::vector<Fp>(blk_size));
    for (uint32_t bid = 0; bid < 4; ++bid) {
        for (size_t i = 0; i < blk_size; ++i) {
            blocks[bid][i] = make_fp(uint64_t(bid) * 100000ULL + i);
        }
    }

    // Plant:
    //  1. Within-block duplicate in block 1: index 17 == index 2003
    blocks[1][2003] = blocks[1][17];
    //  2. Cross-block duplicate: block 0 index 511 == block 2 index 3333
    blocks[2][3333] = blocks[0][511];
    //  3. 3-way collision: block 0 index 99 == block 1 index 888 == block 3 index 1234
    blocks[1][888] = blocks[0][99];
    blocks[3][1234] = blocks[0][99];

    std::vector<CollisionHit> within_hits;
    IngestStats istats{};
    for (uint32_t bid = 0; bid < 4; ++bid) {
        auto h = writer.ingest_block(bid, blocks[bid].data(), blocks[bid].size(), &istats, 4);
        within_hits.insert(within_hits.end(), h.begin(), h.end());
    }
    assert(istats.elements_seen == 4 * blk_size);
    assert(istats.elements_written == 4 * blk_size);
    assert(within_hits.size() == 1);
    assert(within_hits[0].block_id_a == 1 && within_hits[0].block_id_b == 1);

    // Incremental scan across all buckets (no rewrite).
    ScanStats sstats{};
    const auto all_hits = scan_shard_collisions(dir, 0, 1U << B, &sstats, 4);
    assert(sstats.elements_scanned == 4 * blk_size);
    assert(sstats.truncated_runs_ignored == 0);

    // Expect:
    //  - (1, 1) from within-block dup in block 1
    //  - (0, 2) from cross-block dup
    //  - (0, 1), (0, 3), (1, 3) from 3-way collision
    std::set<std::pair<uint32_t, uint32_t>> pairs;
    for (const auto& h : all_hits) {
        pairs.insert(norm_pair(h.block_id_a, h.block_id_b));
    }
    assert(pairs.count({1, 1}) == 1);
    assert(pairs.count({0, 2}) == 1);
    assert(pairs.count({0, 1}) == 1);
    assert(pairs.count({0, 3}) == 1);
    assert(pairs.count({1, 3}) == 1);
    assert(pairs.size() == 5);

    // Verify replay helper recovers exact intra-block indices for the (0, 2) hit.
    bool found_02 = false;
    for (const auto& h : all_hits) {
        if (norm_pair(h.block_id_a, h.block_id_b) == std::make_pair(0u, 2u)) {
            const auto ia = find_indices_for_hash(
                blocks[0].data(), blocks[0].size(), h.bucket_id, h.rem, B);
            const auto ib = find_indices_for_hash(
                blocks[2].data(), blocks[2].size(), h.bucket_id, h.rem, B);
            assert(ia.size() == 1 && ia[0] == 511);
            assert(ib.size() == 1 && ib[0] == 3333);
            assert(fp_eq(blocks[0][ia[0]], blocks[2][ib[0]]));
            found_02 = true;
        }
    }
    assert(found_02);
    std::printf("[PASS] within-block, cross-block, 3-way collision, and replay index recovery\n");
}

void test_sharded_and_truncated_recovery(const std::filesystem::path& tmp_dir) {
    const auto dir0 = tmp_dir / "shard0";
    const auto dir1 = tmp_dir / "shard1";
    std::filesystem::remove_all(dir0);
    std::filesystem::remove_all(dir1);

    constexpr uint32_t B = 6;  // 64 buckets split [0, 32) and [32, 64)
    BucketShardWriter w0(dir0, B, 0, 32);
    BucketShardWriter w1(dir1, B, 32, 64);

    std::vector<Fp> blk0(2048), blk1(2048);
    for (size_t i = 0; i < 2048; ++i) {
        blk0[i] = make_fp(1000000ULL + i);
        blk1[i] = make_fp(2000000ULL + i);
    }
    // Plant collision in whichever shard blk0[77] maps to.
    blk1[999] = blk0[77];
    const BucketEntry planted = hash_fp_to_bucket(blk0[77], B);

    IngestStats st0{}, st1{};
    w0.ingest_block(0, blk0.data(), blk0.size(), &st0, 2);
    w0.ingest_block(1, blk1.data(), blk1.size(), &st1, 2);
    w1.ingest_block(0, blk0.data(), blk0.size(), &st1, 2);
    w1.ingest_block(1, blk1.data(), blk1.size(), &st1, 2);

    // Append truncated garbage tail to the planted bucket file.
    const auto& planted_dir = (planted.bucket_id < 32) ? dir0 : dir1;
    {
        const std::string p = detail::bucket_filename(planted_dir, planted.bucket_id);
        std::ofstream ofs(p, std::ios::binary | std::ios::app);
        const RunHeader bad_hdr{99, 1000};
        ofs.write(reinterpret_cast<const char*>(&bad_hdr), sizeof(bad_hdr));
        const uint8_t partial[5] = {1, 2, 3, 4, 5};
        ofs.write(reinterpret_cast<const char*>(partial), sizeof(partial));
    }

    ScanStats sc0{}, sc1{};
    const auto h0 = scan_shard_collisions(dir0, 0, 32, &sc0, 2);
    const auto h1 = scan_shard_collisions(dir1, 32, 64, &sc1, 2);
    assert(sc0.truncated_runs_ignored + sc1.truncated_runs_ignored == 1);
    assert(h0.size() + h1.size() == 1);
    const auto& hit = !h0.empty() ? h0[0] : h1[0];
    assert(hit.bucket_id == planted.bucket_id);
    assert(hit.rem == planted.rem);
    assert(norm_pair(hit.block_id_a, hit.block_id_b) == std::make_pair(0u, 1u));
    std::printf("[PASS] sharded partitioning and truncated trailing run recovery\n");
}

void bench_local_ingest_and_merge(const std::filesystem::path& tmp_dir) {
    const auto dir = tmp_dir / "bench";
    std::filesystem::remove_all(dir);

    constexpr uint32_t B = 8;  // 256 buckets
    constexpr uint32_t num_blocks = 8;
    constexpr size_t blk_size = 1U << 18;  // 262,144 elems/block -> 2,097,152 total (18.9 MB)
    BucketShardWriter writer(dir, B);

    std::vector<Fp> buf(blk_size);
    IngestStats istats{};
    double ingest_s = 0.0;
    for (uint32_t bid = 0; bid < num_blocks; ++bid) {
        for (size_t i = 0; i < blk_size; ++i) {
            buf[i] = make_fp(uint64_t(bid) * 10000000ULL + i);
        }
        const auto t0 = std::chrono::steady_clock::now();
        auto wh = writer.ingest_block(bid, buf.data(), buf.size(), &istats, 0);
        const auto t1 = std::chrono::steady_clock::now();
        ingest_s += std::chrono::duration<double>(t1 - t0).count();
        assert(wh.empty());
    }

    ScanStats sstats{};
    const auto t0 = std::chrono::steady_clock::now();
    const auto hits = scan_shard_collisions(dir, 0, 1U << B, &sstats, 0);
    const auto t1 = std::chrono::steady_clock::now();
    const double merge_s = std::chrono::duration<double>(t1 - t0).count();

    assert(hits.empty());
    assert(sstats.elements_scanned == uint64_t(num_blocks) * blk_size);
    const double mb = double(istats.bytes_written) / 1e6;
    std::printf(
        "[BENCH] %.1f MB (%u blocks x %zu elems, 9 B/el): ingest=%.3fs (%.1f MB/s) | k-way merge=%.3fs (%.1f MB/s)\n",
        mb, num_blocks, blk_size, ingest_s, mb / ingest_s, merge_s, mb / merge_s);
}

}  // namespace

int main() {
#if defined(__unix__) || defined(__APPLE__) || __has_include(<unistd.h>)
    const unsigned long long pid = static_cast<unsigned long long>(::getpid());
#else
    const unsigned long long pid = 0ULL;
#endif
    const unsigned long long tick = static_cast<unsigned long long>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const auto tmp_dir = std::filesystem::temp_directory_path() /
                         ("bls12_184_phase4_test_" + std::to_string(pid) + "_" + std::to_string(tick));
    struct TmpCleanup {
        std::filesystem::path dir;
        ~TmpCleanup() {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } tmp_cleanup{tmp_dir};

    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    test_hash9_and_types();
    test_hash_distribution_and_disjointness();
    test_within_and_cross_block_and_replay(tmp_dir);
    test_sharded_and_truncated_recovery(tmp_dir);
    bench_local_ingest_and_merge(tmp_dir);

    std::printf("ALL PHASE 4 BUCKET-SORT TESTS PASSED!\n");
    return 0;
}
