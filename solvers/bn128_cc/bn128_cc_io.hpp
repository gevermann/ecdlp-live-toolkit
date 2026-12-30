// Clean-room MIT Direct Async NVMe I/O (io_uring + O_DIRECT with POSIX fallback),
// GCS-87b Golomb-Rice compressed tile codec, FrozenShard10 (10 B/rec) codec,
// and atomic checkpoint state persistence for resumable bn-128 Spot campaigns.
//
// Credits:
//   - Direct io_uring O_DIRECT hugepage stripe pattern & GCS-87b single-pass tile
//     scheduling credited to Juho Hanhimaki (MIT License):
//       https://github.com/juho-hanhimaki/cyclic-correlation-gaussian-period-dlp
//       https://github.com/juho-hanhimaki/bls12-184-campaign
#pragma once

#include "bn128_cc_field.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#if defined(HAS_LIBURING) && defined(__linux__)
#include <liburing.h>
#define BN128_CC_HAS_IO_URING 1
#else
#define BN128_CC_HAS_IO_URING 0
#endif

namespace bn128_cc {

inline const char* io_backend_name() noexcept {
#if BN128_CC_HAS_IO_URING
    return "io_uring + O_DIRECT";
#else
    return "POSIX pread/pwrite fallback";
#endif
}

// Process-wide atomic disk I/O byte telemetry (reset per tile or benchmark).
struct IOStats {
    std::atomic<uint64_t> read_bytes{0};
    std::atomic<uint64_t> write_bytes{0};
    void reset() noexcept { read_bytes.store(0); write_bytes.store(0); }
    uint64_t total_bytes() const noexcept { return read_bytes.load() + write_bytes.load(); }
};
inline IOStats& global_io_stats() noexcept {
    static IOStats st{};
    return st;
}

// 4 KiB-aligned buffer suitable for O_DIRECT NVMe RAID-0 transfers.
// Uses MADV_HUGEPAGE on Linux when available for transparent hugepage backing.
struct AlignedBuffer {
    uint8_t* data = nullptr;
    size_t size = 0;

    AlignedBuffer() = default;
    explicit AlignedBuffer(size_t bytes) { allocate(bytes); }
    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    AlignedBuffer(AlignedBuffer&& o) noexcept : data(o.data), size(o.size) { o.data = nullptr; o.size = 0; }
    AlignedBuffer& operator=(AlignedBuffer&& o) noexcept {
        if (this != &o) { release(); data = o.data; size = o.size; o.data = nullptr; o.size = 0; }
        return *this;
    }
    ~AlignedBuffer() { release(); }

    void allocate(size_t bytes) {
        release();
        const size_t aligned = (bytes + 4095ULL) & ~4095ULL;
        void* p = nullptr;
        if (posix_memalign(&p, 4096ULL, aligned == 0 ? 4096ULL : aligned) != 0 || !p) {
            throw std::bad_alloc();
        }
        data = static_cast<uint8_t*>(p);
        size = aligned;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        (void)madvise(data, size, MADV_HUGEPAGE);
#endif
    }

    void release() noexcept {
        if (data) { std::free(data); data = nullptr; size = 0; }
    }
};

// Free bytes on the filesystem containing path (returns 0 on error).
inline uint64_t query_free_bytes(const std::string& path) noexcept {
    struct statvfs st{};
    if (statvfs(path.c_str(), &st) != 0) return 0;
    return static_cast<uint64_t>(st.f_bavail) * static_cast<uint64_t>(st.f_frsize);
}

inline bool ensure_dir(const std::string& path) {
    if (path.empty()) return false;
    struct stat st{};
    if (stat(path.c_str(), &st) == 0) return S_ISDIR(st.st_mode);
    const size_t slash = path.find_last_of('/');
    if (slash != std::string::npos && slash > 0) {
        if (!ensure_dir(path.substr(0, slash))) return false;
    }
    return mkdir(path.c_str(), 0755) == 0 || errno == EEXIST;
}

// High-throughput striped NVMe file wrapper (4 MiB chunks, QD=32 with io_uring + O_DIRECT).
class DirectStripeFile {
public:
    DirectStripeFile() = default;
    ~DirectStripeFile() { close(); }
    DirectStripeFile(const DirectStripeFile&) = delete;
    DirectStripeFile& operator=(const DirectStripeFile&) = delete;

    // enable_uring should be true only for large striped data files (avoid exhausting
    // RLIMIT_MEMLOCK / FDs with thousands of idle rings on small/staging/metadata files).
    bool open_file(const std::string& path, bool create_trunc,
                   bool use_direct = true, bool enable_uring = false) {
        close();
        path_ = path;
        int flags = O_RDWR;
        if (create_trunc) flags |= O_CREAT | O_TRUNC;
#if defined(__linux__) && defined(O_DIRECT)
        if (use_direct) flags |= O_DIRECT;
#else
        (void)use_direct;
#endif
        fd_ = ::open(path.c_str(), flags, 0644);
#if defined(__linux__) && defined(O_DIRECT)
        if (fd_ < 0 && use_direct && (errno == EINVAL || errno == EOPNOTSUPP)) {
            direct_ = false;
            flags &= ~O_DIRECT;
            fd_ = ::open(path.c_str(), flags, 0644);
        } else if (fd_ >= 0 && use_direct) {
            direct_ = true;
        }
#endif
        if (fd_ < 0) return false;
#if BN128_CC_HAS_IO_URING
        if (enable_uring && io_uring_queue_init(64, &ring_, 0) == 0) {
            ring_ok_ = true;
        }
#else
        (void)enable_uring;
#endif
        return true;
    }

    void close() noexcept {
#if BN128_CC_HAS_IO_URING
        if (ring_ok_) { io_uring_queue_exit(&ring_); ring_ok_ = false; }
#endif
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        direct_ = false;
    }

    bool is_open() const noexcept { return fd_ >= 0; }
    bool is_direct() const noexcept { return direct_; }

    // Write `len` bytes starting at `offset` in chunks of `chunk_bytes` (default 4 MiB).
    // When direct_ == true, `len` and `offset` should be 4 KiB-aligned.
    bool write_all(uint64_t offset, const uint8_t* buf, size_t len,
                   size_t chunk_bytes = (4u << 20), unsigned qd = 32) {
        if (fd_ < 0) return false;
#if BN128_CC_HAS_IO_URING
        if (ring_ok_ && len >= chunk_bytes) {
            return submit_uring(false, offset, const_cast<uint8_t*>(buf), len, chunk_bytes, qd);
        }
#else
        (void)chunk_bytes; (void)qd;
#endif
        size_t done = 0;
        while (done < len) {
            const ssize_t w = ::pwrite(fd_, buf + done, len - done, static_cast<off_t>(offset + done));
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (w == 0) return false;
            done += static_cast<size_t>(w);
        }
        global_io_stats().write_bytes.fetch_add(len, std::memory_order_relaxed);
        return true;
    }

    bool read_all(uint64_t offset, uint8_t* buf, size_t len,
                  size_t chunk_bytes = (4u << 20), unsigned qd = 32) {
        if (fd_ < 0) return false;
#if BN128_CC_HAS_IO_URING
        if (ring_ok_ && len >= chunk_bytes) {
            return submit_uring(true, offset, buf, len, chunk_bytes, qd);
        }
#else
        (void)chunk_bytes; (void)qd;
#endif
        size_t done = 0;
        while (done < len) {
            const ssize_t r = ::pread(fd_, buf + done, len - done, static_cast<off_t>(offset + done));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            done += static_cast<size_t>(r);
        }
        global_io_stats().read_bytes.fetch_add(len, std::memory_order_relaxed);
        return true;
    }

    bool fsync_file() const noexcept {
        return fd_ >= 0 && ::fsync(fd_) == 0;
    }

private:
#if BN128_CC_HAS_IO_URING
    struct UringReq {
        uint64_t off;
        uint8_t* ptr;
        size_t rem;
    };
    bool submit_uring(bool is_read, uint64_t offset, uint8_t* buf, size_t len,
                      size_t chunk_bytes, unsigned qd) {
        if (chunk_bytes == 0) chunk_bytes = (4u << 20);
        if (chunk_bytes > (256u << 20)) chunk_bytes = (256u << 20);
        if (qd == 0) qd = 1;
        if (qd > 32) qd = 32;

        std::vector<UringReq> slots(qd);
        std::vector<unsigned> free_slots(qd);
        for (unsigned i = 0; i < qd; ++i) free_slots[i] = i;

        size_t pos = 0;
        unsigned queued = 0;
        unsigned submitted = 0;
        bool failed = false;

        auto drain_all = [&]() {
            while (submitted > 0) {
                struct io_uring_cqe* cqe = nullptr;
                const int wr = io_uring_wait_cqe(&ring_, &cqe);
                if (wr == -EINTR || wr == -EAGAIN) continue;
                if (wr < 0) break;
                io_uring_cqe_seen(&ring_, cqe);
                --submitted;
            }
            // Tear down the ring so any unsubmitted (queued > 0) SQEs referencing
            // this call's buffer can never be submitted by a later read_all/write_all.
            io_uring_queue_exit(&ring_);
            ring_ok_ = false;
        };

        while (!failed && (pos < len || queued > 0 || submitted > 0)) {
            while (pos < len && !free_slots.empty()) {
                struct io_uring_sqe* sqe = io_uring_get_sqe(&ring_);
                if (!sqe) break;
                const unsigned sid = free_slots.back();
                free_slots.pop_back();
                const size_t n = std::min(chunk_bytes, len - pos);
                slots[sid] = UringReq{offset + pos, buf + pos, n};
                if (is_read) io_uring_prep_read(sqe, fd_, slots[sid].ptr, static_cast<unsigned>(n), slots[sid].off);
                else         io_uring_prep_write(sqe, fd_, slots[sid].ptr, static_cast<unsigned>(n), slots[sid].off);
                io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(sid));
                pos += n;
                ++queued;
            }
            while (queued > 0) {
                const int sr = io_uring_submit(&ring_);
                if (sr == -EINTR || sr == -EAGAIN) continue;
                if (sr < 0) { failed = true; break; }
                if (sr == 0) {
                    if (submitted == 0) { failed = true; break; }
                    break;
                }
                queued -= static_cast<unsigned>(sr);
                submitted += static_cast<unsigned>(sr);
            }
            if (failed) break;
            if (submitted > 0) {
                struct io_uring_cqe* cqe = nullptr;
                const int wr = io_uring_wait_cqe(&ring_, &cqe);
                if (wr == -EINTR || wr == -EAGAIN) continue;
                if (wr < 0) { failed = true; break; }
                const unsigned sid = static_cast<unsigned>(io_uring_cqe_get_data64(cqe));
                const int res = cqe->res;
                io_uring_cqe_seen(&ring_, cqe);
                --submitted;
                if (res == -EINTR || res == -EAGAIN) {
                    struct io_uring_sqe* sqe = io_uring_get_sqe(&ring_);
                    if (!sqe) { failed = true; break; }
                    if (is_read) io_uring_prep_read(sqe, fd_, slots[sid].ptr, static_cast<unsigned>(slots[sid].rem), slots[sid].off);
                    else         io_uring_prep_write(sqe, fd_, slots[sid].ptr, static_cast<unsigned>(slots[sid].rem), slots[sid].off);
                    io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(sid));
                    ++queued;
                } else if (res <= 0) {
                    failed = true;
                } else if (static_cast<size_t>(res) < slots[sid].rem) {
                    const size_t got = static_cast<size_t>(res);
                    slots[sid].off += got;
                    slots[sid].ptr += got;
                    slots[sid].rem -= got;
                    struct io_uring_sqe* sqe = io_uring_get_sqe(&ring_);
                    if (!sqe) { failed = true; break; }
                    if (is_read) io_uring_prep_read(sqe, fd_, slots[sid].ptr, static_cast<unsigned>(slots[sid].rem), slots[sid].off);
                    else         io_uring_prep_write(sqe, fd_, slots[sid].ptr, static_cast<unsigned>(slots[sid].rem), slots[sid].off);
                    io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(sid));
                    ++queued;
                } else {
                    free_slots.push_back(sid);
                }
            }
        }
        if (failed) {
            drain_all();
            return false;
        }
        if (is_read) global_io_stats().read_bytes.fetch_add(len, std::memory_order_relaxed);
        else         global_io_stats().write_bytes.fetch_add(len, std::memory_order_relaxed);
        return true;
    }
    struct io_uring ring_{};
    bool ring_ok_ = false;
#endif
    std::string path_;
    int fd_ = -1;
    bool direct_ = false;
};

// ============================================================================
// Keyed 87-bit Hash (for GCS-87b single-pass tiles: <=1 FP across 15.7T entries)
// ============================================================================
struct Hash87 {
    uint64_t lo = 0;       // low 64 bits
    uint32_t hi = 0;       // upper 23 bits (in [0, 2^23))

    bool operator==(const Hash87& o) const noexcept { return lo == o.lo && hi == o.hi; }
    bool operator<(const Hash87& o) const noexcept {
        return hi != o.hi ? (hi < o.hi) : (lo < o.lo);
    }
};

inline Hash87 hash_fp128_87(U128 val, uint64_t key = 0xB128CC87B2026ULL) noexcept {
    auto mix = [](uint64_t x) noexcept -> uint64_t {
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27; x *= 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    };
    const uint64_t lo = mix(val.lo ^ key ^ 0x9e3779b97f4a7c15ULL);
    const uint64_t hi_full = mix(val.hi ^ lo ^ 0xd1b54a32d192ed03ULL);
    return Hash87{lo, static_cast<uint32_t>(hi_full & ((1ULL << 23) - 1ULL))};
}

// Safe bit writer supporting arbitrary bit offsets cleanly via byte buffer.
class SafeBitWriter {
public:
    void write_bit(uint8_t b) {
        if ((pos_ & 7ULL) == 0ULL) buf_.push_back(0);
        if (b & 1u) buf_.back() |= static_cast<uint8_t>(1u << (pos_ & 7ULL));
        ++pos_;
    }
    void write_bits_fast(uint64_t v, uint32_t n) {
        while (n > 0) {
            const uint32_t boff = static_cast<uint32_t>(pos_ & 7ULL);
            const uint32_t space = 8u - boff;
            const uint32_t take = n < space ? n : space;
            if (boff == 0u) buf_.push_back(0);
            const uint8_t mask = static_cast<uint8_t>((1u << take) - 1u);
            buf_.back() |= static_cast<uint8_t>((v & mask) << boff);
            v >>= take;
            pos_ += take;
            n -= take;
        }
    }
    void write_bits128(unsigned __int128 v, uint32_t n) {
        if (n <= 64u) { write_bits_fast(static_cast<uint64_t>(v), n); return; }
        write_bits_fast(static_cast<uint64_t>(v), 64u);
        write_bits_fast(static_cast<uint64_t>(v >> 64), n - 64u);
    }
    void reserve_bytes(size_t nbytes) { buf_.reserve(nbytes); }
    const std::vector<uint8_t>& bytes() const noexcept { return buf_; }
    uint64_t bit_count() const noexcept { return pos_; }
private:
    std::vector<uint8_t> buf_;
    uint64_t pos_ = 0;
};

class SafeBitReader {
public:
    SafeBitReader(const uint8_t* data, size_t nbytes, uint64_t nbits)
        : data_(data), nbytes_(nbytes), nbits_(nbits) {}
    bool eof() const noexcept { return pos_ >= nbits_; }
    uint8_t read_bit() noexcept {
        if (pos_ >= nbits_ || (pos_ >> 3) >= nbytes_) return 0;
        const uint8_t b = (data_[pos_ >> 3] >> (pos_ & 7ULL)) & 1u;
        ++pos_;
        return b;
    }
    uint64_t read_bits(uint32_t n) noexcept {
        uint64_t out = 0;
        uint32_t shift = 0;
        while (n > 0) {
            const uint32_t boff = static_cast<uint32_t>(pos_ & 7ULL);
            const uint32_t take = std::min(n, 8u - boff);
            const uint8_t mask = static_cast<uint8_t>((1u << take) - 1u);
            const uint8_t byte = ((pos_ >> 3) < nbytes_) ? data_[pos_ >> 3] : 0;
            out |= static_cast<uint64_t>((byte >> boff) & mask) << shift;
            pos_ += take;
            shift += take;
            n -= take;
        }
        return out;
    }
    unsigned __int128 read_bits128(uint32_t n) noexcept {
        if (n <= 64u) return static_cast<unsigned __int128>(read_bits(n));
        const uint64_t lo = read_bits(64u);
        const uint64_t hi = read_bits(n - 64u);
        return (static_cast<unsigned __int128>(hi) << 64) | lo;
    }
    unsigned __int128 read_rice128(uint32_t p) noexcept {
        unsigned __int128 q = 0;
        while (!eof() && read_bit() == 1u) ++q;
        const unsigned __int128 r = p > 0 ? read_bits128(p) : static_cast<unsigned __int128>(0);
        return (q << p) | r;
    }
private:
    const uint8_t* data_;
    size_t nbytes_;
    uint64_t nbits_;
    uint64_t pos_ = 0;
};

// On-disk GCS-87b tile header (64 bytes).
struct GCSTileHeader {
    uint64_t magic = 0x3738534347423231ULL; // "12BGC87"
    uint32_t tile_idx = 0;
    uint32_t u_idx = 0;
    uint32_t v_idx = 0;
    uint32_t bkt_bits = 10;
    uint32_t rice_p = 46;
    uint32_t reserved = 0;
    uint64_t entry_count = 0;
    uint64_t payload_bytes = 0;
    uint64_t checksum = 0;
    uint64_t pad = 0;
};
static_assert(sizeof(GCSTileHeader) == 64, "GCSTileHeader must be 64 bytes");

// Fast word-wide 64-bit integrity hash (8-byte unrolled, ~10x faster than byte-by-byte FNV-1a).
inline uint64_t fnv1a_64(const uint8_t* data, size_t n, uint64_t seed = 0x9e3779b97f4a7c15ULL) noexcept {
    uint64_t h = seed ^ (static_cast<uint64_t>(n) * 0xbf58476d1ce4e5b9ULL);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w = 0;
        std::memcpy(&w, data + i, 8);
        w *= 0x94d049bb133111ebULL;
        h ^= w ^ (w >> 31);
        h = ((h << 27) | (h >> 37)) * 0xbf58476d1ce4e5b9ULL;
    }
    for (; i < n; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 0x100000001b3ULL;
    }
    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27; h *= 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

// Compute optimal Golomb-Rice parameter p for 87-bit hashes split into 2^bkt_bits buckets.
inline uint32_t gcs87_optimal_rice_p(uint64_t entry_count, uint32_t bkt_bits) noexcept {
    const uint32_t rel_bits = 87u - bkt_bits;
    const double avg_occ = std::max(1.0, static_cast<double>(entry_count) / static_cast<double>(1ULL << bkt_bits));
    const double step = std::pow(2.0, static_cast<double>(rel_bits)) / avg_occ;
    if (step <= 1.0) return 0u;
    const double p = std::floor(std::log2(step * 0.6931471805599453));
    if (p < 0.0) return 0u;
    const uint32_t pu = static_cast<uint32_t>(p);
    return pu >= rel_bits ? (rel_bits - 1u) : pu;
}

// Helper: extract bucket & remainder (fits in <= 77 bits for bkt_bits >= 10) from Hash87.
inline uint32_t h87_bucket(const Hash87& h, uint32_t bkt_bits) noexcept {
    const uint32_t rel_bits = 87u - bkt_bits;
    if (rel_bits >= 64u) return h.hi >> (rel_bits - 64u);
    return static_cast<uint32_t>((h.lo >> rel_bits) | (static_cast<uint64_t>(h.hi) << (64u - rel_bits)));
}

inline unsigned __int128 h87_rem(const Hash87& h, uint32_t bkt_bits) noexcept {
    const unsigned __int128 v = (static_cast<unsigned __int128>(h.hi) << 64) | h.lo;
    const uint32_t rel_bits = 87u - bkt_bits;
    return v & ((static_cast<unsigned __int128>(1) << rel_bits) - 1);
}

// Save one full GCS-87b tile (sorted delta-coded per bucket).
// Note: for full 1.31T-entry tiles, bkt_bits = 24 keeps each bucket ~78k entries (streamed shard-by-shard).
inline double save_gcs87_tile(
    const std::string& path,
    uint32_t tile_idx, uint32_t u_idx, uint32_t v_idx,
    const std::vector<Hash87>& hashes, uint32_t bkt_bits)
{
    const uint64_t n = hashes.size();
    const uint32_t num_bkts = 1u << bkt_bits;
    const uint32_t rice_p = gcs87_optimal_rice_p(n, bkt_bits);

    std::vector<std::vector<unsigned __int128>> bkts(num_bkts);
    for (const auto& h : hashes) {
        bkts[h87_bucket(h, bkt_bits)].push_back(h87_rem(h, bkt_bits));
    }

    SafeBitWriter bw;
    bw.reserve_bytes(static_cast<size_t>(n * 7ULL + 64ULL));
    std::vector<uint64_t> bkt_bit_offsets(num_bkts + 1u, 0);
    for (uint32_t b = 0; b < num_bkts; ++b) {
        bkt_bit_offsets[b] = bw.bit_count();
        auto& bk = bkts[b];
        std::sort(bk.begin(), bk.end());
        unsigned __int128 prev = 0;
        for (size_t i = 0; i < bk.size(); ++i) {
            const unsigned __int128 gap = (i == 0) ? bk[i] : (bk[i] - prev);
            prev = bk[i];
            const unsigned __int128 q128 = gap >> rice_p;
            if (q128 > (1ULL << 20)) throw std::runtime_error("save_gcs87_tile: unary quotient overflow");
            const uint64_t q = static_cast<uint64_t>(q128);
            const unsigned __int128 rem = gap & ((static_cast<unsigned __int128>(1) << rice_p) - 1);
            for (uint64_t k = 0; k < q; ++k) bw.write_bit(1);
            bw.write_bit(0);
            if (rice_p > 0) bw.write_bits128(rem, rice_p);
        }
    }
    bkt_bit_offsets[num_bkts] = bw.bit_count();

    const auto& payload = bw.bytes();
    GCSTileHeader hdr{};
    hdr.tile_idx = tile_idx;
    hdr.u_idx = u_idx;
    hdr.v_idx = v_idx;
    hdr.bkt_bits = bkt_bits;
    hdr.rice_p = rice_p;
    hdr.entry_count = n;
    hdr.payload_bytes = payload.size();
    hdr.checksum = 0;
    const uint64_t hdr_hash = fnv1a_64(reinterpret_cast<const uint8_t*>(&hdr), sizeof(hdr));
    hdr.checksum = fnv1a_64(payload.data(), payload.size(), hdr_hash);

    DirectStripeFile f;
    if (!f.open_file(path, true, /*use_direct=*/false)) {
        throw std::runtime_error("save_gcs87_tile: failed to open " + path);
    }
    if (!f.write_all(0, reinterpret_cast<const uint8_t*>(&hdr), sizeof(hdr))) {
        throw std::runtime_error("save_gcs87_tile: header write failed");
    }
    const uint64_t dir_bytes = bkt_bit_offsets.size() * sizeof(uint64_t);
    if (!f.write_all(sizeof(hdr), reinterpret_cast<const uint8_t*>(bkt_bit_offsets.data()), dir_bytes)) {
        throw std::runtime_error("save_gcs87_tile: dir write failed");
    }
    if (!payload.empty() && !f.write_all(sizeof(hdr) + dir_bytes, payload.data(), payload.size())) {
        throw std::runtime_error("save_gcs87_tile: payload write failed");
    }
    f.close();
    return n == 0 ? 0.0 : (static_cast<double>(payload.size()) * 8.0 / static_cast<double>(n));
}

// Load a GCS-87b tile from disk and verify FNV-1a checksum.
inline std::vector<Hash87> load_gcs87_tile(const std::string& path, GCSTileHeader* hdr_out = nullptr) {
    DirectStripeFile f;
    if (!f.open_file(path, false, /*use_direct=*/false)) {
        throw std::runtime_error("load_gcs87_tile: failed to open " + path);
    }
    GCSTileHeader hdr{};
    if (!f.read_all(0, reinterpret_cast<uint8_t*>(&hdr), sizeof(hdr)) ||
        hdr.magic != 0x3738534347423231ULL ||
        hdr.bkt_bits >= 30u || hdr.rice_p > 87u) {
        throw std::runtime_error("load_gcs87_tile: invalid header in " + path);
    }
    const uint32_t num_bkts = 1u << hdr.bkt_bits;
    std::vector<uint64_t> bkt_bit_offsets(num_bkts + 1u);
    const uint64_t dir_bytes = bkt_bit_offsets.size() * sizeof(uint64_t);
    if (!f.read_all(sizeof(hdr), reinterpret_cast<uint8_t*>(bkt_bit_offsets.data()), dir_bytes)) {
        throw std::runtime_error("load_gcs87_tile: dir read failed");
    }
    std::vector<uint8_t> payload(hdr.payload_bytes);
    if (hdr.payload_bytes > 0 &&
        !f.read_all(sizeof(hdr) + dir_bytes, payload.data(), payload.size())) {
        throw std::runtime_error("load_gcs87_tile: payload read failed");
    }
    const uint64_t saved_chk = hdr.checksum;
    hdr.checksum = 0;
    const uint64_t hdr_hash = fnv1a_64(reinterpret_cast<const uint8_t*>(&hdr), sizeof(hdr));
    hdr.checksum = saved_chk;
    if (fnv1a_64(payload.data(), payload.size(), hdr_hash) != saved_chk) {
        throw std::runtime_error("load_gcs87_tile: checksum mismatch in " + path);
    }
    std::vector<Hash87> out;
    out.reserve(static_cast<size_t>(hdr.entry_count));
    const uint32_t rel_bits = 87u - hdr.bkt_bits;
    for (uint32_t b = 0; b < num_bkts; ++b) {
        const uint64_t bit0 = bkt_bit_offsets[b];
        const uint64_t bit1 = bkt_bit_offsets[b + 1u];
        if (bit1 < bit0) throw std::runtime_error("load_gcs87_tile: corrupted bucket offset order");
        const size_t byte0 = static_cast<size_t>(bit0 >> 3);
        const size_t byte1 = static_cast<size_t>((bit1 + 7ULL) >> 3);
        if (byte1 > payload.size()) throw std::runtime_error("load_gcs87_tile: bucket offset OOB");
        const uint64_t span = bit1 - bit0;
        SafeBitReader br(payload.data() + byte0, byte1 - byte0, (bit0 & 7ULL) + span);
        // Skip initial bit offset inside first byte
        const uint32_t lead = static_cast<uint32_t>(bit0 & 7ULL);
        if (lead > 0) (void)br.read_bits(lead);
        unsigned __int128 cur = 0;
        while (!br.eof()) {
            const unsigned __int128 gap = br.read_rice128(hdr.rice_p);
            cur += gap;
            const unsigned __int128 full = (static_cast<unsigned __int128>(b) << rel_bits) | cur;
            out.push_back(Hash87{static_cast<uint64_t>(full), static_cast<uint32_t>(full >> 64)});
        }
    }
    if (hdr_out) *hdr_out = hdr;
    return out;
}

// ============================================================================
// FrozenShard10 (10 B/rec = 39b hash + 41b local index j for d < 2^41)
// ============================================================================
struct FrozenRec10 {
    uint8_t b[10];
};

inline FrozenRec10 pack_frozen10(uint64_t h39, uint64_t j41) noexcept {
    const uint64_t h = h39 & ((1ULL << 39) - 1ULL);
    const uint64_t j = j41 & ((1ULL << 41) - 1ULL);
    const uint64_t w0 = h | (j << 39);
    const uint16_t w1 = static_cast<uint16_t>(j >> 25);
    FrozenRec10 r{};
    std::memcpy(r.b, &w0, 8);
    std::memcpy(r.b + 8, &w1, 2);
    return r;
}

inline void unpack_frozen10(const FrozenRec10& r, uint64_t& h39, uint64_t& j41) noexcept {
    uint64_t w0 = 0;
    uint16_t w1 = 0;
    std::memcpy(&w0, r.b, 8);
    std::memcpy(&w1, r.b + 8, 2);
    h39 = w0 & ((1ULL << 39) - 1ULL);
    j41 = ((w0 >> 39) | (static_cast<uint64_t>(w1) << 25)) & ((1ULL << 41) - 1ULL);
}

// ============================================================================
// FrozenShard10 V2 ('FZ12') with Embedded 32 KiB coarse_sum[4096] Merge Index
// (Hanhimaki bls12-184-campaign crt_bucket.hpp, MIT License):
//   - Allows O(1) seek per 4096-bucket coarse block during single-pass K-tile merge!
// ============================================================================
static constexpr uint32_t FZ12_MAGIC = 0x32315A46U; // 'FZ12'
static constexpr size_t   FZ12_COARSE_SHIFT = 12;
static constexpr size_t   FZ12_N_COARSE = 4096; // 2^24 / 2^12

struct FZ12Header {
    uint32_t magic = FZ12_MAGIC;
    uint32_t pfx_bits = 24;
    uint64_t num_recs = 0;
    uint64_t num_overflow = 0;
    uint64_t reserved = 0;
};
static_assert(sizeof(FZ12Header) == 32, "FZ12Header must be 32 bytes");

struct FZ12Index {
    FZ12Header hdr{};
    std::array<uint64_t, FZ12_N_COARSE> coarse_sum{};

    // Build prefix counts (24-bit top bucket) into coarse_sum[0..4095] (cumulative start offsets).
    static FZ12Index build_from_sorted_h24(const std::vector<uint32_t>& sorted_top24) {
        FZ12Index idx;
        idx.hdr.magic = FZ12_MAGIC;
        idx.hdr.pfx_bits = 24;
        idx.hdr.num_recs = static_cast<uint64_t>(sorted_top24.size());
        std::array<uint64_t, FZ12_N_COARSE> counts{};
        for (uint32_t b : sorted_top24) {
            const uint32_t cb = (b & ((1u << 24) - 1u)) >> FZ12_COARSE_SHIFT;
            counts[cb]++;
        }
        uint64_t run = 0;
        for (size_t i = 0; i < FZ12_N_COARSE; ++i) {
            idx.coarse_sum[i] = run;
            run += counts[i];
        }
        return idx;
    }

    // O(1) lower-bound start offset for any 24-bit prefix bucket.
    inline uint64_t seek_coarse(uint32_t top24) const noexcept {
        return coarse_sum[(top24 & ((1u << 24) - 1u)) >> FZ12_COARSE_SHIFT];
    }

    std::vector<uint8_t> serialize_header_and_coarse() const {
        std::vector<uint8_t> buf(sizeof(FZ12Header) + sizeof(uint64_t) * FZ12_N_COARSE);
        std::memcpy(buf.data(), &hdr, sizeof(FZ12Header));
        std::memcpy(buf.data() + sizeof(FZ12Header), coarse_sum.data(), sizeof(uint64_t) * FZ12_N_COARSE);
        return buf;
    }

    bool deserialize_header_and_coarse(const uint8_t* data, size_t len) noexcept {
        if (len < sizeof(FZ12Header) + sizeof(uint64_t) * FZ12_N_COARSE) return false;
        std::memcpy(&hdr, data, sizeof(FZ12Header));
        if (hdr.magic != FZ12_MAGIC || hdr.pfx_bits != 24) return false;
        std::memcpy(coarse_sum.data(), data + sizeof(FZ12Header), sizeof(uint64_t) * FZ12_N_COARSE);
        return true;
    }
};

// ============================================================================
// Write-Once 43-Bit Index Sidecar (paired with GR78 Golomb-Rice frozen tiles,
// Hanhimaki BN-128 #3829, MIT License):
//   - Never read during Scan (only fetched at exact candidate hit position pos!)
//   - Eliminates replaying entire tiles on false positives / candidate checks.
// ============================================================================
struct WriteOnceIndex43Sidecar {
    std::vector<uint8_t> bytes;
    uint64_t count = 0;

    static constexpr uint64_t MASK43 = (1ULL << 43) - 1ULL;

    void encode(const std::vector<uint64_t>& indices) {
        count = static_cast<uint64_t>(indices.size());
        const uint64_t total_bits = count * 43ULL;
        bytes.assign(static_cast<size_t>((total_bits + 63ULL) / 64ULL) * 8ULL, 0u);
        for (uint64_t i = 0; i < count; ++i) {
            const uint64_t val = indices[static_cast<size_t>(i)] & MASK43;
            const uint64_t bit_off = i * 43ULL;
            const size_t byte_off = static_cast<size_t>(bit_off >> 3);
            const unsigned shift = static_cast<unsigned>(bit_off & 7ULL);
            const unsigned __int128 cur = static_cast<unsigned __int128>(val) << shift;
            for (size_t k = 0; k < 7 && byte_off + k < bytes.size(); ++k) {
                bytes[byte_off + k] |= static_cast<uint8_t>((cur >> (8 * k)) & 0xFFu);
            }
        }
    }

    inline uint64_t get(uint64_t i) const noexcept {
        const uint64_t bit_off = i * 43ULL;
        const size_t byte_off = static_cast<size_t>(bit_off >> 3);
        const unsigned shift = static_cast<unsigned>(bit_off & 7ULL);
        unsigned __int128 cur = 0;
        for (size_t k = 0; k < 7 && byte_off + k < bytes.size(); ++k) {
            cur |= static_cast<unsigned __int128>(bytes[byte_off + k]) << (8 * k);
        }
        return static_cast<uint64_t>(cur >> shift) & MASK43;
    }
};

// ============================================================================
// Atomic Campaign Checkpoint State (JSON, Spot-preemption safe)
// ============================================================================
struct CampaignState {
    std::string mode = "opta-gcs87";
    std::string preset = "full";
    uint32_t m0 = 9;
    uint32_t num_shards = 0;
    uint32_t tiles_done = 0;
    bool solved = false;
    std::string secret_a_hex;
    std::string target_hash;
    std::vector<std::string> tile_files;
};

inline std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (unsigned char c : in) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out += static_cast<char>(c);
    }
    return out;
}

inline std::string json_unescape(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '\\' && i + 1 < in.size()) {
            const char nx = in[++i];
            if (nx == 'n') out += '\n';
            else if (nx == 'r') out += '\r';
            else if (nx == 't') out += '\t';
            else out += nx;
        } else {
            out += in[i];
        }
    }
    return out;
}

inline bool save_campaign_state(const std::string& path, const CampaignState& st) {
    const std::string tmp = path + ".tmp";
    std::string body;
    {
        std::ostringstream os;
        os << "{\n"
           << "  \"mode\": \"" << json_escape(st.mode) << "\",\n"
           << "  \"preset\": \"" << json_escape(st.preset) << "\",\n"
           << "  \"m0\": " << st.m0 << ",\n"
           << "  \"num_shards\": " << st.num_shards << ",\n"
           << "  \"tiles_done\": " << st.tiles_done << ",\n"
           << "  \"solved\": " << (st.solved ? "true" : "false") << ",\n"
           << "  \"secret_a_hex\": \"" << json_escape(st.secret_a_hex) << "\",\n"
           << "  \"target_hash\": \"" << json_escape(st.target_hash) << "\",\n"
           << "  \"tile_files\": [";
        for (size_t i = 0; i < st.tile_files.size(); ++i) {
            if (i > 0) os << ", ";
            os << "\"" << json_escape(st.tile_files[i]) << "\"";
        }
        os << "]\n}\n";
        body = os.str();
    }
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    size_t done = 0;
    while (done < body.size()) {
        const ssize_t w = ::write(fd, body.data() + done, body.size() - done);
        if (w < 0) { if (errno == EINTR) continue; ::close(fd); ::unlink(tmp.c_str()); return false; }
        if (w == 0) { ::close(fd); ::unlink(tmp.c_str()); return false; }
        done += static_cast<size_t>(w);
    }
    if (::fsync(fd) != 0) { ::close(fd); ::unlink(tmp.c_str()); return false; }
    ::close(fd);
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        return false;
    }
    const size_t slash = path.find_last_of('/');
    const std::string pdir = (slash == std::string::npos) ? "." : (slash == 0 ? "/" : path.substr(0, slash));
    const int dfd = ::open(pdir.c_str(), O_RDONLY);
    if (dfd >= 0) { (void)::fsync(dfd); ::close(dfd); }
    return true;
}

inline bool load_campaign_state(const std::string& path, CampaignState& st) {
    std::ifstream is(path);
    if (!is) return false;
    std::stringstream ss;
    ss << is.rdbuf();
    const std::string s = ss.str();
    if (s.find('{') == std::string::npos || s.find('}') == std::string::npos ||
        s.find("\"tiles_done\": ") == std::string::npos || s.find("\"mode\": \"") == std::string::npos) {
        return false;
    }
    auto find_closing_quote = [&](size_t start) -> size_t {
        bool esc = false;
        for (size_t i = start; i < s.size(); ++i) {
            if (esc) { esc = false; continue; }
            if (s[i] == '\\') { esc = true; continue; }
            if (s[i] == '"') return i;
        }
        return std::string::npos;
    };
    auto get_str = [&](const char* key, const std::string& def) -> std::string {
        const std::string pat = std::string("\"") + key + "\": \"";
        const size_t p = s.find(pat);
        if (p == std::string::npos) return def;
        const size_t q = find_closing_quote(p + pat.size());
        return q == std::string::npos ? def : json_unescape(s.substr(p + pat.size(), q - (p + pat.size())));
    };
    auto get_u32 = [&](const char* key, uint32_t def) -> uint32_t {
        const std::string pat = std::string("\"") + key + "\": ";
        const size_t p = s.find(pat);
        if (p == std::string::npos) return def;
        return static_cast<uint32_t>(std::strtoul(s.c_str() + p + pat.size(), nullptr, 10));
    };
    st.mode = get_str("mode", st.mode);
    st.preset = get_str("preset", st.preset);
    st.m0 = get_u32("m0", st.m0);
    st.num_shards = get_u32("num_shards", 0);
    st.tiles_done = get_u32("tiles_done", 0);
    st.solved = (s.find("\"solved\": true") != std::string::npos);
    st.secret_a_hex = get_str("secret_a_hex", "");
    st.target_hash = get_str("target_hash", "");
    st.tile_files.clear();
    const size_t arr = s.find("\"tile_files\": [");
    if (arr != std::string::npos) {
        size_t pos = arr + 15;
        bool expect_elem = false;
        bool closed = false;
        while (pos < s.size()) {
            while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) {
                ++pos;
            }
            if (pos >= s.size()) return false;
            if (!expect_elem && s[pos] == ']') { closed = true; break; }
            if (s[pos] != '"') return false;
            const size_t q2 = find_closing_quote(pos + 1);
            if (q2 == std::string::npos) return false;
            st.tile_files.push_back(json_unescape(s.substr(pos + 1, q2 - pos - 1)));
            pos = q2 + 1;
            while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) {
                ++pos;
            }
            if (pos >= s.size()) return false;
            if (s[pos] == ']') { closed = true; break; }
            if (s[pos] != ',') return false;
            ++pos;
            expect_elem = true;
        }
        if (!closed) return false;
    }
    return true;
}

// Measure sustained NVMe sequential write & read bandwidth (O_DIRECT + io_uring when available).
inline bool run_io_bench(const std::string& work_dir, size_t total_mb = 512, size_t chunk_mb = 4) {
    if (total_mb == 0 || chunk_mb == 0) {
        fprintf(stderr, "io_bench: total_mb and chunk_mb must be > 0\n");
        return false;
    }
    if (!ensure_dir(work_dir)) {
        fprintf(stderr, "io_bench: failed to create %s\n", work_dir.c_str());
        return false;
    }
    const std::string path = work_dir + "/bn128_cc_io_bench.tmp";
    const size_t total_bytes = total_mb * (1ULL << 20);
    const size_t chunk_bytes = chunk_mb * (1ULL << 20);
    AlignedBuffer buf(total_bytes);
    std::memset(buf.data, 0x5a, total_bytes);

    DirectStripeFile f;
    if (!f.open_file(path, true, /*use_direct=*/true, /*enable_uring=*/true)) {
        fprintf(stderr, "io_bench: failed to open %s\n", path.c_str());
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const bool wok = f.write_all(0, buf.data, total_bytes, chunk_bytes, 32) && f.fsync_file();
    const auto t1 = std::chrono::steady_clock::now();
    const bool rok = f.read_all(0, buf.data, total_bytes, chunk_bytes, 32);
    const auto t2 = std::chrono::steady_clock::now();
    f.close();
    ::unlink(path.c_str());

    const double w_s = std::chrono::duration<double>(t1 - t0).count();
    const double r_s = std::chrono::duration<double>(t2 - t1).count();
    const double gb = static_cast<double>(total_bytes) / 1e9;
    printf("NVMe I/O bench (%s, O_DIRECT=%s, %zu MiB, %zu MiB chunks):\n",
           io_backend_name(), f.is_direct() ? "on" : "off", total_mb, chunk_mb);
    printf("  Sequential write: %s  %6.2f GB/s (%.3f s)\n", wok ? "[ok]" : "[ERR]", gb / w_s, w_s);
    printf("  Sequential read:  %s  %6.2f GB/s (%.3f s)\n", rok ? "[ok]" : "[ERR]", gb / r_s, r_s);
    return wok && rok;
}

} // namespace bn128_cc
