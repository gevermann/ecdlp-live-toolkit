// Clean-room MIT binary candidate-buffer IPC format between:
//   sieve6d_h32_159 (CUDA producer) -> cofac128_159 / cofac_ipc_159 (cofactorizer) -> merge_mnt6_159.py
//
// Little-endian fixed layout, zero external dependencies, safe for mmap or streaming read/write.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace mnt6_ipc {

static constexpr uint32_t MNT6_IPC_MAGIC   = 0x3143364Du; // "M6C1"
static constexpr uint32_t MNT6_IPC_VERSION = 1u;
static constexpr uint32_t MNT6_POLY_PHI8   = 0u;
static constexpr uint32_t MNT6_POLY_MP2D14 = 1u;

#pragma pack(push, 1)
struct CandHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t poly_id;   // MNT6_POLY_PHI8 or MNT6_POLY_MP2D14
    uint32_t flags;     // reserved (0)
    uint64_t q_ell;     // special-Q prime dividing N_g
    uint64_t wq;        // root of K_3 mod q_ell
    uint64_t rq;        // root of Z mod q_ell
    uint64_t count;     // number of CandRec records following header
    int64_t  V[36];     // 6x6 special-Q lattice basis (row-major)
};

struct CandRec {
    int64_t ab[6];      // (a0, a1, a2, b0, b1, b2) in Z^6 with q_ell | N_g(ab)
};
#pragma pack(pop)

static_assert(sizeof(CandHeader) == 336, "CandHeader layout must be 336 bytes");
static_assert(sizeof(CandRec) == 48, "CandRec layout must be 48 bytes");

// Decode a packed H=32 6D lattice index (x0..x4 in [-32, 31], x5 in [0, 31]) into ab[6] = c * V.
inline void decode_h32_ab(uint64_t flat_idx, const int64_t V[36], int64_t ab_out[6]) {
    const int64_t c0 = static_cast<int64_t>(flat_idx & 63ULL) - 32;
    const int64_t c1 = static_cast<int64_t>((flat_idx >> 6) & 63ULL) - 32;
    const int64_t c2 = static_cast<int64_t>((flat_idx >> 12) & 63ULL) - 32;
    const int64_t c3 = static_cast<int64_t>((flat_idx >> 18) & 63ULL) - 32;
    const int64_t c4 = static_cast<int64_t>((flat_idx >> 24) & 63ULL) - 32;
    const int64_t c5 = static_cast<int64_t>((flat_idx >> 30) & 31ULL);
    const int64_t c[6] = {c0, c1, c2, c3, c4, c5};
    for (int j = 0; j < 6; ++j) {
        __int128 s = 0;
        for (int i = 0; i < 6; ++i) {
            s += static_cast<__int128>(c[i]) * static_cast<__int128>(V[i * 6 + j]);
        }
        if (s < static_cast<__int128>(std::numeric_limits<int64_t>::min()) ||
            s > static_cast<__int128>(std::numeric_limits<int64_t>::max())) {
            throw std::overflow_error("decode_h32_ab overflowed int64_t");
        }
        ab_out[j] = static_cast<int64_t>(s);
    }
}

inline void write_cand_file(const std::string& path, const CandHeader& hdr_in,
                            const std::vector<CandRec>& recs) {
    CandHeader hdr = hdr_in;
    hdr.magic = MNT6_IPC_MAGIC;
    hdr.version = MNT6_IPC_VERSION;
    hdr.count = static_cast<uint64_t>(recs.size());
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) throw std::runtime_error("cannot open for write: " + path);
    if (std::fwrite(&hdr, sizeof(hdr), 1, fp) != 1 ||
        (!recs.empty() && std::fwrite(recs.data(), sizeof(CandRec), recs.size(), fp) != recs.size())) {
        std::fclose(fp);
        throw std::runtime_error("failed writing IPC candidate file: " + path);
    }
    if (std::fclose(fp) != 0) throw std::runtime_error("failed closing IPC candidate file: " + path);
}

inline void read_cand_file(const std::string& path, CandHeader& hdr_out,
                           std::vector<CandRec>& recs_out) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("cannot open for read: " + path);
    if (std::fread(&hdr_out, sizeof(hdr_out), 1, fp) != 1) {
        std::fclose(fp);
        throw std::runtime_error("truncated IPC header: " + path);
    }
    if (hdr_out.magic != MNT6_IPC_MAGIC || hdr_out.version != MNT6_IPC_VERSION) {
        std::fclose(fp);
        throw std::runtime_error("bad IPC magic/version in " + path);
    }
    if (hdr_out.poly_id != MNT6_POLY_PHI8 && hdr_out.poly_id != MNT6_POLY_MP2D14) {
        std::fclose(fp);
        throw std::runtime_error("bad IPC poly_id in " + path);
    }
    if (hdr_out.flags != 0u) {
        std::fclose(fp);
        throw std::runtime_error("unsupported IPC flags in " + path);
    }
    if (::fseeko(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        throw std::runtime_error("fseeko failed on IPC file: " + path);
    }
    off_t end_pos = ::ftello(fp);
    if (end_pos < static_cast<off_t>(sizeof(CandHeader))) {
        std::fclose(fp);
        throw std::runtime_error("truncated IPC file: " + path);
    }
    const uint64_t payload = static_cast<uint64_t>(end_pos) - sizeof(CandHeader);
    if (payload % sizeof(CandRec) != 0ULL ||
        hdr_out.count != payload / sizeof(CandRec) ||
        hdr_out.count > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(CandRec))) {
        std::fclose(fp);
        throw std::runtime_error("IPC file size/count mismatch in " + path);
    }
    if (::fseeko(fp, static_cast<off_t>(sizeof(CandHeader)), SEEK_SET) != 0) {
        std::fclose(fp);
        throw std::runtime_error("fseeko failed on IPC payload: " + path);
    }
    recs_out.resize(static_cast<size_t>(hdr_out.count));
    if (!recs_out.empty() &&
        std::fread(recs_out.data(), sizeof(CandRec), recs_out.size(), fp) != recs_out.size()) {
        std::fclose(fp);
        throw std::runtime_error("truncated IPC records: " + path);
    }
    if (std::fclose(fp) != 0) {
        throw std::runtime_error("failed closing IPC candidate file: " + path);
    }
}

} // namespace mnt6_ipc
