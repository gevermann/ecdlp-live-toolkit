// Clean-room MIT production DP sink ABI, deterministic walk start, cycle escape,
// and CRC-32-checked binary record format for curve125 (p = 2^125 - 9, h = 4).
//
// Shared bit-identically between:
//   - solvers/prime_mid/curve125_ws.cu    (CUDA 15+1 WarpSpec DP producer @ 41.71 B/s)
//   - solvers/prime_mid/curve125_replay.cpp (C++20 CPU walk replayer + collision solver)
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace c125_dp {

static constexpr uint32_t C125_MAGIC   = 0x35323143u; // "C125"
static constexpr uint32_t C125_VERSION = 3u;          // v3: random c_j*G table + neg&&nj==j 2-cycle rejection
static constexpr uint32_t C125_TAB_SZ  = 256u;

static constexpr uint32_t FLAG_ESCAPED = 1u << 0; // walk hit & escaped >= 1 cycle

#pragma pack(push, 1)
struct DpFileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t dp_bits;
    uint32_t tab_sz;
    uint64_t count;
};

struct DpRec {
    uint32_t x[4];     // canonical x in [0, p)
    uint32_t y[4];     // canonical even y in [0, p) (2-fold negation map)
    uint64_t seed;     // deterministic walk start seed
    uint32_t step;     // raw walk step index (post-escape counting exact)
    uint32_t flags;    // FLAG_ESCAPED etc.
    uint32_t crc32;    // IEEE CRC-32 over preceding 48 bytes (sealed on host drain from GPU)
    uint32_t pad;
};
#pragma pack(pop)

static_assert(sizeof(DpFileHeader) == 24, "DpFileHeader must be 24 bytes");
static_assert(sizeof(DpRec) == 56, "DpRec must be 56 bytes");

// Compact 64-bit snapshot fingerprint for age-independent 2-cycle / short-cycle detection.
#if defined(__CUDACC__)
__host__ __device__ __forceinline__
#else
inline
#endif
uint64_t cycle_fp(uint32_t x0, uint32_t x1, uint32_t /*branch_j*/) {
    // Full 64 low bits of x (branch_j = x0 & 0xff carries zero extra entropy).
    return (uint64_t(x1) << 32) | uint64_t(x0);
}

#if defined(__CUDACC__)
__host__ __device__ __forceinline__
#else
inline
#endif
uint32_t ieee_crc32(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t crc = 0xffffffffu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= p[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = 0u - (crc & 1u);
            crc = (crc >> 1) ^ (0xedb88320u & mask);
        }
    }
    return ~crc;
}

inline void seal_rec(DpRec& r) {
    r.pad = 0u;
    r.crc32 = ieee_crc32(&r, offsetof(DpRec, crc32));
}

inline bool verify_rec_crc(const DpRec& r) {
    return r.crc32 == ieee_crc32(&r, offsetof(DpRec, crc32));
}

// Deterministic SplitMix64 stream for reproducible walk initialization (a0, b0) from seed.
#if defined(__CUDACC__)
__host__ __device__ __forceinline__
#else
inline
#endif
uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Deterministic 128-bit raw entropy for step-table scalar c_j (caller reduces mod N_ORD, >= 1).
#if defined(__CUDACC__)
__host__ __device__ __forceinline__
#else
inline
#endif
void step_scalar_entropy(uint32_t j, uint64_t& lo, uint64_t& hi) {
    uint64_t s = 0xC12557EF7AB00000ULL ^ (static_cast<uint64_t>(j) * 0x9e3779b97f4a7c15ULL);
    lo = splitmix64(s);
    hi = splitmix64(s);
}

inline void write_dp_file(const std::string& path, uint32_t dp_bits,
                          const std::vector<DpRec>& recs) {
    DpFileHeader h{C125_MAGIC, C125_VERSION, dp_bits, C125_TAB_SZ, uint64_t(recs.size())};
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) throw std::runtime_error("cannot write DP file: " + path);
    if (std::fwrite(&h, sizeof(h), 1, fp) != 1 ||
        (!recs.empty() && std::fwrite(recs.data(), sizeof(DpRec), recs.size(), fp) != recs.size())) {
        std::fclose(fp);
        throw std::runtime_error("failed writing DP file: " + path);
    }
    if (std::fclose(fp) != 0) throw std::runtime_error("failed closing DP file: " + path);
}

inline void read_dp_file(const std::string& path, DpFileHeader& h_out,
                         std::vector<DpRec>& recs_out) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("cannot read DP file: " + path);
    if (std::fread(&h_out, sizeof(h_out), 1, fp) != 1) {
        std::fclose(fp);
        throw std::runtime_error("truncated DP header: " + path);
    }
    if (h_out.magic != C125_MAGIC || h_out.version != C125_VERSION) {
        std::fclose(fp);
        throw std::runtime_error("bad DP magic/version: " + path);
    }
    if (h_out.tab_sz != C125_TAB_SZ || h_out.dp_bits > 125u) {
        std::fclose(fp);
        throw std::runtime_error("bad DP header params (tab_sz/dp_bits): " + path);
    }
    if (::fseeko(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        throw std::runtime_error("fseeko failed on DP file: " + path);
    }
    off_t end_pos = ::ftello(fp);
    if (end_pos < static_cast<off_t>(sizeof(DpFileHeader))) {
        std::fclose(fp);
        throw std::runtime_error("truncated DP file: " + path);
    }
    const uint64_t payload = static_cast<uint64_t>(end_pos) - sizeof(DpFileHeader);
    if (payload % sizeof(DpRec) != 0ULL ||
        h_out.count != payload / sizeof(DpRec) ||
        h_out.count > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(DpRec))) {
        std::fclose(fp);
        throw std::runtime_error("DP file size/count mismatch: " + path);
    }
    if (::fseeko(fp, static_cast<off_t>(sizeof(DpFileHeader)), SEEK_SET) != 0) {
        std::fclose(fp);
        throw std::runtime_error("fseeko failed on DP payload: " + path);
    }
    recs_out.resize(static_cast<size_t>(h_out.count));
    if (!recs_out.empty() &&
        std::fread(recs_out.data(), sizeof(DpRec), recs_out.size(), fp) != recs_out.size()) {
        std::fclose(fp);
        throw std::runtime_error("truncated DP records: " + path);
    }
    if (std::fclose(fp) != 0) {
        throw std::runtime_error("failed closing DP file: " + path);
    }
    for (size_t i = 0; i < recs_out.size(); ++i) {
        if (!verify_rec_crc(recs_out[i])) {
            throw std::runtime_error("CRC-32 mismatch at DP record " + std::to_string(i));
        }
    }
}

static constexpr uint32_t C125_ESC_MAGIC = 0x35323145u; // "E125"

#pragma pack(push, 1)
struct EscFileHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t count;
};

struct EscRec {
    uint64_t seed;       // walk seed that hit a cycle
    uint32_t batch_step; // raw per-bank step count AFTER which extra doubling P -> 2P occurred
    uint32_t pad;
};
#pragma pack(pop)

static_assert(sizeof(EscFileHeader) == 16, "EscFileHeader must be 16 bytes");
static_assert(sizeof(EscRec) == 16, "EscRec must be 16 bytes");

inline void write_esc_file(const std::string& path, const std::vector<EscRec>& recs) {
    EscFileHeader h{C125_ESC_MAGIC, C125_VERSION, uint64_t(recs.size())};
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) throw std::runtime_error("cannot write ESC file: " + path);
    if (std::fwrite(&h, sizeof(h), 1, fp) != 1 ||
        (!recs.empty() && std::fwrite(recs.data(), sizeof(EscRec), recs.size(), fp) != recs.size())) {
        std::fclose(fp);
        throw std::runtime_error("failed writing ESC file: " + path);
    }
    if (std::fclose(fp) != 0) throw std::runtime_error("failed closing ESC file: " + path);
}

inline void read_esc_file(const std::string& path, std::vector<EscRec>& recs_out) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("cannot read ESC file: " + path);
    EscFileHeader h{};
    if (std::fread(&h, sizeof(h), 1, fp) != 1 || h.magic != C125_ESC_MAGIC || h.version != C125_VERSION) {
        std::fclose(fp);
        throw std::runtime_error("bad ESC header: " + path);
    }
    if (::fseeko(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        throw std::runtime_error("fseeko failed on ESC file: " + path);
    }
    off_t end_pos = ::ftello(fp);
    if (end_pos < static_cast<off_t>(sizeof(EscFileHeader))) {
        std::fclose(fp);
        throw std::runtime_error("truncated ESC file: " + path);
    }
    const uint64_t payload = static_cast<uint64_t>(end_pos) - sizeof(EscFileHeader);
    if (payload % sizeof(EscRec) != 0ULL || h.count != payload / sizeof(EscRec) ||
        h.count > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(EscRec))) {
        std::fclose(fp);
        throw std::runtime_error("ESC file size/count mismatch: " + path);
    }
    if (::fseeko(fp, static_cast<off_t>(sizeof(EscFileHeader)), SEEK_SET) != 0) {
        std::fclose(fp);
        throw std::runtime_error("fseeko failed on ESC payload: " + path);
    }
    recs_out.resize(static_cast<size_t>(h.count));
    if (!recs_out.empty() &&
        std::fread(recs_out.data(), sizeof(EscRec), recs_out.size(), fp) != recs_out.size()) {
        std::fclose(fp);
        throw std::runtime_error("truncated ESC records: " + path);
    }
    if (std::fclose(fp) != 0) throw std::runtime_error("failed closing ESC file: " + path);
    for (size_t i = 0; i < recs_out.size(); ++i) {
        if (recs_out[i].pad != 0u || recs_out[i].batch_step == 0u) {
            throw std::runtime_error("invalid ESC record at index " + std::to_string(i));
        }
    }
}

} // namespace c125_dp
