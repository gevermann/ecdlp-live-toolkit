#pragma once

#include "fp184.hpp"
#include "ntt62.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <memory>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__unix__) || defined(__APPLE__) || __has_include(<unistd.h>)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace bls12_184 {

// -----------------------------------------------------------------------------
// Compact 9-byte (72-bit) hash remainder for implicit-prefix + implicit-block_id
// bucketed external sort (bls12-184 cold single-list at d = 2^34).
//
// With B = 17 implicit bucket-prefix bits (131,072 buckets):
//   - Total fingerprint hash = 17 + 72 = 89 bits -> E[FP] ~= 1.0 across 2^89 pairs.
//   - Storage per output = 9 bytes (321.4 TB total vs 571.4 TB at 16 B/entry).
//   - block_id is stored once per sorted run in an 8-byte RunHeader rather than
//     per element, eliminating the 46-bit index field completely.
// -----------------------------------------------------------------------------

struct Hash9 {
    uint8_t b[9];

    static Hash9 from_lo_hi(uint64_t lo, uint8_t hi8) noexcept {
        static_assert(std::endian::native == std::endian::little, "Hash9 assumes little-endian");
        Hash9 h{};
        std::memcpy(h.b, &lo, 8);
        h.b[8] = hi8;
        return h;
    }

    uint64_t lo64() const noexcept {
        uint64_t lo = 0;
        std::memcpy(&lo, b, 8);
        return lo;
    }

    uint8_t hi8() const noexcept {
        return b[8];
    }

    bool operator==(const Hash9& other) const noexcept {
        return std::memcmp(b, other.b, 9) == 0;
    }

    bool operator!=(const Hash9& other) const noexcept {
        return !(*this == other);
    }

    bool operator<(const Hash9& other) const noexcept {
        if (b[8] != other.b[8]) return b[8] < other.b[8];
        return lo64() < other.lo64();
    }

    bool operator>(const Hash9& other) const noexcept {
        return other < *this;
    }
};

static_assert(sizeof(Hash9) == 9, "Hash9 must be exactly 9 bytes");
static_assert(alignof(Hash9) == 1, "Hash9 must have 1-byte alignment");

struct RunHeader {
    uint32_t block_id;
    uint32_t count;
};

static_assert(sizeof(RunHeader) == 8, "RunHeader must be exactly 8 bytes");

struct BucketEntry {
    uint32_t bucket_id;
    Hash9 rem;
};

struct CollisionHit {
    uint32_t bucket_id;
    Hash9 rem;
    uint32_t block_id_a;
    uint32_t block_id_b;
};

// -----------------------------------------------------------------------------
// Fast 128-bit domain-separated hash of a canonical 184-bit Fp element.
// Top B bits (B in [1, 30]) select the implicit bucket_id; bottom 72 bits form Hash9.
// Because B <= 30, the bucket prefix (bits 98..127) and Hash9 (bits 0..71) are
// strictly disjoint.
// -----------------------------------------------------------------------------
namespace detail {

inline uint64_t mix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline std::string bucket_filename(const std::filesystem::path& dir, uint32_t bucket_id) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "bkt_%06u.bin", bucket_id);
    return (dir / buf).string();
}

}  // namespace detail

inline BucketEntry hash_fp_to_bucket(
    const Fp& val, uint32_t bucket_bits, uint64_t seed = 0x517cc1b727220a95ULL) {
    if (bucket_bits == 0 || bucket_bits > 30) {
        throw std::invalid_argument("bucket_bits must be in 1..30");
    }
    const uint64_t s0 = detail::mix64(val.v[0] ^ seed);
    const uint64_t s1 = detail::mix64(val.v[1] ^ s0 ^ (seed + 0x9e3779b97f4a7c15ULL));
    const uint64_t s2 = detail::mix64(val.v[2] ^ s1 ^ (seed + 0x3c6ef372fe94f82aULL));
    const uint64_t hi = detail::mix64(s0 ^ s2);
    const uint64_t lo = detail::mix64(s1 ^ (s2 + 0xbf58476d1ce4e5b9ULL));

    const uint32_t bucket_id = static_cast<uint32_t>(hi >> (64U - bucket_bits));
    const uint8_t hi8 = static_cast<uint8_t>(hi & 0xffU);
    return BucketEntry{bucket_id, Hash9::from_lo_hi(lo, hi8)};
}

// -----------------------------------------------------------------------------
// Replay helper: scan a regenerated block's canonical Fp values to recover all
// intra-block indices matching a CollisionHit (bucket_id, rem).
// -----------------------------------------------------------------------------
inline std::vector<size_t> find_indices_for_hash(
    const Fp* values,
    size_t count,
    uint32_t target_bucket,
    const Hash9& target_rem,
    uint32_t bucket_bits,
    uint64_t seed = 0x517cc1b727220a95ULL) {
    std::vector<size_t> hits;
    for (size_t i = 0; i < count; ++i) {
        const BucketEntry e = hash_fp_to_bucket(values[i], bucket_bits, seed);
        if (e.bucket_id == target_bucket && e.rem == target_rem) {
            hits.push_back(i);
        }
    }
    return hits;
}

// -----------------------------------------------------------------------------
// Per-block ingest & shard writer.
// Partitions a block's Fp values into buckets [shard_begin, shard_end), sorts
// each bucket in RAM, reports within-block duplicates immediately, and appends
// each non-empty sorted run with an 8-byte RunHeader to `bkt_XXXXXX.bin`.
// -----------------------------------------------------------------------------
struct IngestStats {
    uint64_t elements_seen = 0;
    uint64_t elements_written = 0;
    uint64_t runs_written = 0;
    uint64_t bytes_written = 0;
};

class BucketShardWriter {
public:
    BucketShardWriter(
        std::filesystem::path dir,
        uint32_t bucket_bits,
        uint32_t shard_begin = 0,
        uint32_t shard_end = 0,
        uint64_t hash_seed = 0x517cc1b727220a95ULL)
        : dir_(std::move(dir)),
          bucket_bits_(bucket_bits),
          shard_begin_(shard_begin),
          shard_end_(shard_end == 0 ? (uint32_t(1) << bucket_bits) : shard_end),
          hash_seed_(hash_seed) {
        if (bucket_bits_ == 0 || bucket_bits_ > 30) {
            throw std::invalid_argument("bucket_bits must be in 1..30");
        }
        const uint32_t total_buckets = uint32_t(1) << bucket_bits_;
        if (shard_begin_ >= shard_end_ || shard_end_ > total_buckets) {
            throw std::invalid_argument("invalid shard range [shard_begin, shard_end)");
        }
        std::filesystem::create_directories(dir_);
    }

    ~BucketShardWriter() {
        flush_fd_cache();
    }

    BucketShardWriter(const BucketShardWriter&) = delete;
    BucketShardWriter& operator=(const BucketShardWriter&) = delete;
    BucketShardWriter(BucketShardWriter&& other) noexcept
        : dir_(std::move(other.dir_)),
          bucket_bits_(other.bucket_bits_),
          shard_begin_(other.shard_begin_),
          shard_end_(other.shard_end_),
          hash_seed_(other.hash_seed_),
          fd_cache_(std::move(other.fd_cache_)),
          fd_order_(std::move(other.fd_order_)) {
        other.fd_cache_.clear();
        other.fd_order_.clear();
    }
    BucketShardWriter& operator=(BucketShardWriter&& other) noexcept {
        if (this != &other) {
            flush_fd_cache();
            dir_ = std::move(other.dir_);
            bucket_bits_ = other.bucket_bits_;
            shard_begin_ = other.shard_begin_;
            shard_end_ = other.shard_end_;
            hash_seed_ = other.hash_seed_;
            fd_cache_ = std::move(other.fd_cache_);
            fd_order_ = std::move(other.fd_order_);
            other.fd_cache_.clear();
            other.fd_order_.clear();
        }
        return *this;
    }

    void flush_fd_cache() noexcept {
#if defined(_POSIX_VERSION)
        for (auto& kv : fd_cache_) {
            if (kv.second >= 0) (void)::close(kv.second);
        }
#endif
        fd_cache_.clear();
        fd_order_.clear();
    }

    // Checked close for callers that want delayed writeback errors (ENOSPC/EIO/EDQUOT).
    void close() {
#if defined(_POSIX_VERSION)
        int first_err = 0;
        uint32_t first_bid = 0;
        for (auto& kv : fd_cache_) {
            if (kv.second >= 0 && ::close(kv.second) != 0 && first_err == 0) {
                first_err = errno;
                first_bid = kv.first;
            }
        }
        fd_cache_.clear();
        fd_order_.clear();
        if (first_err != 0) {
            throw std::runtime_error("failed closing bucket file: " +
                                     detail::bucket_filename(dir_, first_bid) +
                                     " (" + std::strerror(first_err) + ")");
        }
#else
        fd_cache_.clear();
        fd_order_.clear();
#endif
    }

    uint32_t bucket_bits() const noexcept { return bucket_bits_; }
    uint32_t shard_begin() const noexcept { return shard_begin_; }
    uint32_t shard_end() const noexcept { return shard_end_; }
    uint64_t hash_seed() const noexcept { return hash_seed_; }
    const std::filesystem::path& dir() const noexcept { return dir_; }

    // Ingest one block of canonical Fp elements belonging to `block_id`.
    // Returns any within-block collisions detected immediately in RAM.
    std::vector<CollisionHit> ingest_block(
        uint32_t block_id,
        const Fp* values,
        size_t count,
        IngestStats* stats = nullptr,
        unsigned threads = 0) {
        const uint32_t num_local = shard_end_ - shard_begin_;
        std::vector<std::vector<Hash9>> local_buckets(num_local);

        const size_t expected_per_bkt = (count >> bucket_bits_);
        if (expected_per_bkt >= 4) {
            const size_t approx = expected_per_bkt + (expected_per_bkt >> 2) + 8;
            for (auto& vec : local_buckets) {
                vec.reserve(approx);
            }
        }

        for (size_t i = 0; i < count; ++i) {
            const BucketEntry e = hash_fp_to_bucket(values[i], bucket_bits_, hash_seed_);
            if (e.bucket_id >= shard_begin_ && e.bucket_id < shard_end_) {
                local_buckets[e.bucket_id - shard_begin_].push_back(e.rem);
            }
        }

        std::vector<std::vector<CollisionHit>> local_hits(num_local);
        detail::parallel_for(num_local, threads, [&](size_t b_begin, size_t b_end, size_t) {
            for (size_t lb = b_begin; lb < b_end; ++lb) {
                auto& vec = local_buckets[lb];
                if (vec.empty()) continue;
                std::sort(vec.begin(), vec.end());
                const uint32_t bid = shard_begin_ + static_cast<uint32_t>(lb);
                for (size_t i = 1; i < vec.size(); ++i) {
                    if (vec[i] == vec[i - 1]) {
                        local_hits[lb].push_back(CollisionHit{bid, vec[i], block_id, block_id});
                    }
                }
            }
        });

        std::vector<CollisionHit> within_hits;
        uint64_t written_elems = 0;
        uint64_t written_runs = 0;
        uint64_t written_bytes = 0;

        for (uint32_t lb = 0; lb < num_local; ++lb) {
            if (!local_hits[lb].empty()) {
                within_hits.insert(within_hits.end(), local_hits[lb].begin(), local_hits[lb].end());
            }
            const auto& vec = local_buckets[lb];
            if (vec.empty()) continue;
            if (vec.size() > std::numeric_limits<uint32_t>::max()) {
                throw std::overflow_error("bucket run exceeds uint32_t count limit");
            }
            const uint32_t bid = shard_begin_ + lb;
            append_run(bid, block_id, vec);
            written_elems += vec.size();
            written_runs += 1;
            written_bytes += sizeof(RunHeader) + vec.size() * sizeof(Hash9);
        }

        if (stats) {
            stats->elements_seen += count;
            stats->elements_written += written_elems;
            stats->runs_written += written_runs;
            stats->bytes_written += written_bytes;
        }
        return within_hits;
    }

    // Append an already-sorted run directly (useful for receiving remote network shards).
    void append_sorted_run(uint32_t bucket_id, uint32_t block_id, const std::vector<Hash9>& sorted) {
        if (bucket_id < shard_begin_ || bucket_id >= shard_end_) {
            throw std::out_of_range("bucket_id outside shard range");
        }
        if (sorted.empty()) return;
        if (sorted.size() > std::numeric_limits<uint32_t>::max()) {
            throw std::overflow_error("bucket run exceeds uint32_t count limit");
        }
        assert(std::is_sorted(sorted.begin(), sorted.end()));
        append_run(bucket_id, block_id, sorted);
    }

private:
    void append_run(uint32_t bucket_id, uint32_t block_id, const std::vector<Hash9>& sorted) {
        const RunHeader hdr{block_id, static_cast<uint32_t>(sorted.size())};
#if defined(_POSIX_VERSION)
        constexpr size_t kMaxOpenFds = 64;
        const std::string path = detail::bucket_filename(dir_, bucket_id);
        int fd = -1;
        auto it = fd_cache_.find(bucket_id);
        if (it != fd_cache_.end()) {
            fd = it->second;
        } else {
            if (fd_cache_.size() >= kMaxOpenFds) {
                const uint32_t evict_id = fd_order_.front();
                fd_order_.pop_front();
                auto eit = fd_cache_.find(evict_id);
                if (eit != fd_cache_.end()) {
                    const int efd = eit->second;
                    fd_cache_.erase(eit);
                    if (::close(efd) != 0) {
                        throw std::runtime_error("failed closing evicted bucket file: " +
                                                 detail::bucket_filename(dir_, evict_id) +
                                                 " (" + std::strerror(errno) + ")");
                    }
                }
            }
            fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
            if (fd < 0) {
                throw std::runtime_error("failed to open bucket file for append: " + path +
                                         " (" + std::strerror(errno) + ")");
            }
            fd_cache_.emplace(bucket_id, fd);
            fd_order_.push_back(bucket_id);
        }
        auto write_all = [&](const void* ptr, size_t len) {
            const uint8_t* p = static_cast<const uint8_t*>(ptr);
            size_t done = 0;
            while (done < len) {
                const ssize_t w = ::write(fd, p + done, len - done);
                if (w < 0) {
                    if (errno == EINTR) continue;
                    throw std::runtime_error("failed writing run to bucket file: " + path +
                                             " (" + std::strerror(errno) + ")");
                }
                if (w == 0) {
                    throw std::runtime_error("short write to bucket file: " + path);
                }
                done += static_cast<size_t>(w);
            }
        };
        // Combine header + payload in one write when small to avoid extra syscall overhead.
        const size_t data_bytes = sorted.size() * sizeof(Hash9);
        if (data_bytes <= 65536u) {
            thread_local std::vector<uint8_t> staging;
            staging.resize(sizeof(hdr) + data_bytes);
            std::memcpy(staging.data(), &hdr, sizeof(hdr));
            std::memcpy(staging.data() + sizeof(hdr), sorted.data(), data_bytes);
            write_all(staging.data(), staging.size());
        } else {
            write_all(&hdr, sizeof(hdr));
            write_all(sorted.data(), data_bytes);
        }
#else
        const std::string path = detail::bucket_filename(dir_, bucket_id);
        std::FILE* f = std::fopen(path.c_str(), "ab");
        if (!f) {
            throw std::runtime_error("failed to open bucket file for append: " + path);
        }
        const bool ok_hdr = (std::fwrite(&hdr, sizeof(hdr), 1, f) == 1);
        const bool ok_data = ok_hdr &&
                             (std::fwrite(sorted.data(), sizeof(Hash9), sorted.size(), f) == sorted.size());
        const bool ok_close = (std::fclose(f) == 0);
        if (!ok_hdr || !ok_data || !ok_close) {
            throw std::runtime_error("failed writing run to bucket file: " + path);
        }
#endif
    }

    std::filesystem::path dir_;
    uint32_t bucket_bits_;
    uint32_t shard_begin_;
    uint32_t shard_end_;
    uint64_t hash_seed_;
    std::unordered_map<uint32_t, int> fd_cache_;
    std::deque<uint32_t> fd_order_;
};

// -----------------------------------------------------------------------------
// Incremental k-way min-heap merge scanner for a single bucket or shard.
// Streams each pre-sorted run through a bounded read buffer without rewriting
// the bucket file, safely ignoring any truncated trailing run on disk.
// -----------------------------------------------------------------------------
struct ScanStats {
    uint64_t buckets_scanned = 0;
    uint64_t runs_scanned = 0;
    uint64_t truncated_runs_ignored = 0;
    uint64_t elements_scanned = 0;
    uint64_t collisions_found = 0;
};

namespace detail {

struct RunCursor {
#if defined(_POSIX_VERSION)
    int fd = -1;
#else
    std::FILE* fp = nullptr;
#endif
    uint32_t block_id = 0;
    uint64_t offset = 0;
    uint32_t remaining = 0;
    size_t buf_pos = 0;
    size_t buf_len = 0;
    std::vector<Hash9> buf;

    bool next(Hash9& out) {
        if (buf_pos < buf_len) {
            out = buf[buf_pos++];
            return true;
        }
        if (remaining == 0) return false;
        const size_t want = std::min<size_t>(remaining, buf.size());
        const size_t want_bytes = want * sizeof(Hash9);
#if defined(_POSIX_VERSION)
        uint8_t* dst = reinterpret_cast<uint8_t*>(buf.data());
        size_t done = 0;
        while (done < want_bytes) {
            const ssize_t r = ::pread(fd, dst + done, want_bytes - done,
                                      static_cast<off_t>(offset + done));
            if (r < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("pread failed while streaming bucket run (" +
                                         std::string(std::strerror(errno)) + ")");
            }
            if (r == 0) {
                throw std::runtime_error("short pread while streaming bucket run");
            }
            done += static_cast<size_t>(r);
        }
#else
#if defined(_WIN32)
        if (_fseeki64(fp, static_cast<long long>(offset), SEEK_SET) != 0) {
#else
        if (fseeko(fp, static_cast<off_t>(offset), SEEK_SET) != 0) {
#endif
            throw std::runtime_error("fseeko failed while streaming bucket run");
        }
        const size_t got = std::fread(buf.data(), sizeof(Hash9), want, fp);
        if (got != want) {
            throw std::runtime_error("short fread while streaming bucket run");
        }
#endif
        offset += static_cast<uint64_t>(want_bytes);
        remaining -= static_cast<uint32_t>(want);
        buf_pos = 1;
        buf_len = want;
        out = buf[0];
        return true;
    }
};

struct HeapItem {
    Hash9 rem;
    uint32_t block_id;
    size_t run_idx;

    bool operator>(const HeapItem& other) const noexcept {
        if (rem != other.rem) return rem > other.rem;
        return block_id > other.block_id;
    }
};

}  // namespace detail

inline std::vector<CollisionHit> scan_bucket_collisions(
    const std::filesystem::path& dir,
    uint32_t bucket_id,
    ScanStats* stats = nullptr,
    size_t run_buffer_elems = 8192) {
    const std::string path = detail::bucket_filename(dir, bucket_id);
#if defined(_POSIX_VERSION)
    struct FdGuard {
        int fd = -1;
        ~FdGuard() { if (fd >= 0) ::close(fd); }
    } f_guard{::open(path.c_str(), O_RDONLY)};
    if (f_guard.fd < 0) {
        if (errno == ENOENT) {
            return {};
        }
        throw std::runtime_error("failed to open bucket file for read: " + path +
                                 " (" + std::strerror(errno) + ")");
    }
    struct stat st{};
    if (::fstat(f_guard.fd, &st) != 0) {
        throw std::runtime_error("fstat failed on bucket file: " + path +
                                 " (" + std::strerror(errno) + ")");
    }
    if (st.st_size < 0) {
        throw std::runtime_error("invalid bucket file size: " + path);
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    auto pread_exact = [&](uint64_t off, void* dst, size_t len) -> bool {
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < len) {
            const ssize_t r = ::pread(f_guard.fd, p + done, len - done, static_cast<off_t>(off + done));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            done += static_cast<size_t>(r);
        }
        return true;
    };
#else
    struct FileCloser {
        void operator()(std::FILE* fp) const noexcept {
            if (fp) std::fclose(fp);
        }
    };
    std::unique_ptr<std::FILE, FileCloser> f_guard(std::fopen(path.c_str(), "rb"));
    if (!f_guard) {
        if (errno == ENOENT) {
            return {};
        }
        throw std::runtime_error("failed to open bucket file for read: " + path +
                                 " (" + std::strerror(errno) + ")");
    }
    std::FILE* f = f_guard.get();
#if defined(_WIN32)
    if (_fseeki64(f, 0, SEEK_END) != 0) {
        throw std::runtime_error("_fseeki64(SEEK_END) failed on bucket file: " + path);
    }
    const long long fsize_signed = _ftelli64(f);
#else
    if (fseeko(f, 0, SEEK_END) != 0) {
        throw std::runtime_error("fseeko(SEEK_END) failed on bucket file: " + path);
    }
    const long long fsize_signed = static_cast<long long>(ftello(f));
#endif
    if (fsize_signed < 0) {
        throw std::runtime_error("ftello failed on bucket file: " + path);
    }
    const uint64_t file_size = static_cast<uint64_t>(fsize_signed);
#endif

    // Index all complete runs in the bucket file.
    std::vector<detail::RunCursor> runs;
    uint64_t pos = 0;
    uint64_t truncated = 0;
    const size_t safe_buf_elems = std::max<size_t>(1, run_buffer_elems);

    while (pos < file_size) {
        if (file_size - pos < sizeof(RunHeader)) {
            ++truncated;
            break;
        }
        RunHeader hdr{};
#if defined(_POSIX_VERSION)
        if (!pread_exact(pos, &hdr, sizeof(hdr))) {
            ++truncated;
            break;
        }
#else
#if defined(_WIN32)
        if (_fseeki64(f, static_cast<long long>(pos), SEEK_SET) != 0) {
#else
        if (fseeko(f, static_cast<off_t>(pos), SEEK_SET) != 0) {
#endif
            throw std::runtime_error("fseeko failed reading RunHeader: " + path);
        }
        if (std::fread(&hdr, sizeof(hdr), 1, f) != 1) {
            ++truncated;
            break;
        }
#endif
        const uint64_t data_bytes = static_cast<uint64_t>(hdr.count) * sizeof(Hash9);
        const uint64_t data_off = pos + sizeof(RunHeader);
        if (data_bytes > file_size - data_off) {
            ++truncated;
            break;
        }
        if (hdr.count > 0) {
            detail::RunCursor cur;
#if defined(_POSIX_VERSION)
            cur.fd = f_guard.fd;
#else
            cur.fp = f;
#endif
            cur.block_id = hdr.block_id;
            cur.offset = data_off;
            cur.remaining = hdr.count;
            runs.push_back(std::move(cur));
        }
        pos = data_off + data_bytes;
    }

    std::vector<CollisionHit> hits;
    if (runs.empty()) {
        if (stats) {
            stats->buckets_scanned += 1;
            stats->truncated_runs_ignored += truncated;
        }
        return hits;
    }

    // Cap total per-bucket read buffer to 64 MiB even with thousands of runs.
    constexpr size_t kMaxBucketBufElems = (size_t(64) << 20) / sizeof(Hash9);
    const size_t capped_buf_elems = std::min<size_t>(
        safe_buf_elems, std::max<size_t>(1, kMaxBucketBufElems / runs.size()));
    if (capped_buf_elems < 64) {
        std::fprintf(stderr,
                     "[bucket_sort] warning: %zu runs lowers per-run read buffer to %zu elems "
                     "(consider increasing merge passes)\n",
                     runs.size(), capped_buf_elems);
    }
    for (auto& cur : runs) {
        cur.buf.resize(std::min<size_t>(cur.remaining, capped_buf_elems));
    }

    // Seed min-heap with the head element of each run.
    std::priority_queue<detail::HeapItem, std::vector<detail::HeapItem>, std::greater<detail::HeapItem>> pq;
    for (size_t i = 0; i < runs.size(); ++i) {
        Hash9 h{};
        if (runs[i].next(h)) {
            pq.push(detail::HeapItem{h, runs[i].block_id, i});
        }
    }

    uint64_t scanned_elems = 0;
    bool have_prev = false;
    Hash9 prev_rem{};
    // Track all block_ids sharing the current hash value (handles 3+-way collisions cleanly).
    std::vector<uint32_t> group_blocks;

    while (!pq.empty()) {
        const detail::HeapItem item = pq.top();
        pq.pop();
        ++scanned_elems;

        if (have_prev && item.rem == prev_rem) {
            for (uint32_t prev_blk : group_blocks) {
                hits.push_back(CollisionHit{bucket_id, item.rem, prev_blk, item.block_id});
            }
            group_blocks.push_back(item.block_id);
        } else {
            have_prev = true;
            prev_rem = item.rem;
            group_blocks.clear();
            group_blocks.push_back(item.block_id);
        }

        Hash9 next_h{};
        if (runs[item.run_idx].next(next_h)) {
            pq.push(detail::HeapItem{next_h, runs[item.run_idx].block_id, item.run_idx});
        }
    }

    if (stats) {
        stats->buckets_scanned += 1;
        stats->runs_scanned += runs.size();
        stats->truncated_runs_ignored += truncated;
        stats->elements_scanned += scanned_elems;
        stats->collisions_found += hits.size();
    }
    return hits;
}

inline std::vector<CollisionHit> scan_shard_collisions(
    const std::filesystem::path& dir,
    uint32_t shard_begin,
    uint32_t shard_end,
    ScanStats* stats = nullptr,
    unsigned threads = 0,
    size_t run_buffer_elems = 8192) {
    if (shard_begin >= shard_end) {
        return {};
    }
    const uint32_t num_buckets = shard_end - shard_begin;
    std::vector<std::vector<CollisionHit>> per_bkt_hits(num_buckets);
    std::vector<ScanStats> per_bkt_stats(num_buckets);

    detail::parallel_for(num_buckets, threads, [&](size_t begin, size_t end, size_t) {
        for (size_t i = begin; i < end; ++i) {
            const uint32_t bid = shard_begin + static_cast<uint32_t>(i);
            per_bkt_hits[i] = scan_bucket_collisions(dir, bid, &per_bkt_stats[i], run_buffer_elems);
        }
    });

    std::vector<CollisionHit> all_hits;
    for (uint32_t i = 0; i < num_buckets; ++i) {
        if (!per_bkt_hits[i].empty()) {
            all_hits.insert(all_hits.end(), per_bkt_hits[i].begin(), per_bkt_hits[i].end());
        }
        if (stats) {
            stats->buckets_scanned += per_bkt_stats[i].buckets_scanned;
            stats->runs_scanned += per_bkt_stats[i].runs_scanned;
            stats->truncated_runs_ignored += per_bkt_stats[i].truncated_runs_ignored;
            stats->elements_scanned += per_bkt_stats[i].elements_scanned;
            stats->collisions_found += per_bkt_stats[i].collisions_found;
        }
    }
    return all_hits;
}

}  // namespace bls12_184
