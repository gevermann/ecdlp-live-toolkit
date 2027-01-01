// Clean-room MIT Out-of-Core Sharded Phase 1-4 Streaming Engine for bls12-184.
//
// Reuses curve-agnostic 50-bit packing, DFT_{n1}, Phase 3 O_DIRECT/io_uring NTT,
// GCS-87b shard codecs, FZ13 coarse_sum[8192] (zero dropped hash bits @ 4096 shards), and atomic CampaignState from
// solvers/bn128_cc/bn128_cc_stream.hpp & bn128_cc_io.hpp.
//
// Supports both:
//   - opta-gcs87: Option-A Consume-and-Replace + sharded GCS-87b + hit-tile recompute + BSGS
//   - opta-fz10:  Option-A Consume-and-Replace + sharded FrozenShard10 (FZ13, zero tile replay!)
#pragma once

#include "bls12_184_cc.hpp"
#include "bls12_184_cc_comb.hpp"
#include "../bn128_cc/bn128_cc_stream.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace bls12_184_cc {

inline bls12_184::Fp zero_sentinel_fp184(const bls12_184::CurveParams& c, uint64_t d_ord) noexcept {
    return bls12_184::fp_from_mont(c, bls12_184::fp_from_u64(c, d_ord));
}

inline std::string fr_to_hex_184(const bls12_184::Fr& x) {
    return bls12_184::fr_to_hex(x, true);
}

inline bool parse_fr_hex_184(const std::string& s, bls12_184::Fr& out) noexcept {
    try {
        out = bls12_184::fr_from_hex(s);
        return true;
    } catch (...) {
        return false;
    }
}

inline bool parse_fp184_hex(const std::string& s, bls12_184::Fp& out) noexcept {
    try {
        out = bls12_184::fp_from_hex(s);
        return true;
    } catch (...) {
        return false;
    }
}

// ============================================================================
// Sharded FrozenShard10 (FZ13 with 64 KiB coarse_sum[8192]) for opta-fz10
//
// Bit partition for power-of-two num_shards >= 4096 (e.g., 4096 shards):
//   - shard_idx = fz10_shard_64(h64, num_shards) : bits [52..63] (12+ bits)
//   - sub       = fz10_sub_64(h64)               : bits [39..51] (13 bits, indexed by coarse_sum[8192])
//   - h39       = fz10_h39_64(h64)               : bits [0..38]  (39 bits, inside 10-byte FrozenRec10)
// All 64 bits of h64 are preserved with zero dropped bits while keeping 10 B/record on disk.
// When num_shards < 4096 (e.g., 16 in selftest) or non-power-of-two, (sub, h39) still keeps
// the full low 52 bits plus shard range bits; exact 64-bit recovery requires fz10_is_exact_64().
// ============================================================================
static constexpr uint32_t FZ10_SUB_BITS = 13u;
static constexpr size_t   FZ10_N_COARSE = size_t{1} << FZ10_SUB_BITS; // 8192
static constexpr uint32_t FZ10_SUB_MASK = static_cast<uint32_t>(FZ10_N_COARSE - 1u);
static constexpr uint32_t FZ13_MAGIC    = 0x33315A46U; // 'FZ13'

struct FZ13Header {
    uint32_t magic = FZ13_MAGIC;
    uint32_t n_coarse = static_cast<uint32_t>(FZ10_N_COARSE);
    uint64_t num_recs = 0;
    uint32_t num_shards = 0;
    uint32_t shard_idx = 0;
    uint64_t reserved = 0;
};
static_assert(sizeof(FZ13Header) == 32, "FZ13Header must be 32 bytes");
static constexpr size_t kFz13HdrBytes = sizeof(FZ13Header) + sizeof(uint64_t) * FZ10_N_COARSE;

struct FZ13Index {
    FZ13Header hdr{};
    std::array<uint64_t, FZ10_N_COARSE> coarse_sum{};

    std::vector<uint8_t> serialize_header_and_coarse() const {
        std::vector<uint8_t> buf(kFz13HdrBytes);
        std::memcpy(buf.data(), &hdr, sizeof(FZ13Header));
        std::memcpy(buf.data() + sizeof(FZ13Header), coarse_sum.data(), sizeof(uint64_t) * FZ10_N_COARSE);
        return buf;
    }

    bool deserialize_header_and_coarse(const uint8_t* data, size_t len) noexcept {
        if (len < kFz13HdrBytes) return false;
        std::memcpy(&hdr, data, sizeof(FZ13Header));
        if (hdr.magic != FZ13_MAGIC || hdr.n_coarse != static_cast<uint32_t>(FZ10_N_COARSE)) return false;
        std::memcpy(coarse_sum.data(), data + sizeof(FZ13Header), sizeof(uint64_t) * FZ10_N_COARSE);
        if (coarse_sum[0] != 0ULL) return false;
        for (size_t i = 1; i < FZ10_N_COARSE; ++i) {
            if (coarse_sum[i] < coarse_sum[i - 1]) return false;
        }
        return coarse_sum[FZ10_N_COARSE - 1] <= hdr.num_recs;
    }
};

struct Fz10Entry184 {
    uint64_t h39 = 0;
    uint64_t j41 = 0;
    uint16_t sub = 0; // bits [39..51] (13 bits)

    uint64_t key52() const noexcept {
        return (static_cast<uint64_t>(sub & FZ10_SUB_MASK) << 39) | (h39 & ((1ULL << 39) - 1ULL));
    }
    bool operator<(const Fz10Entry184& o) const noexcept {
        const uint64_t ka = key52();
        const uint64_t kb = o.key52();
        return ka != kb ? (ka < kb) : (j41 < o.j41);
    }
};

// 12-byte staging record carrying FrozenRec10 (h39 + j41) plus 13-bit sub-bucket [39..51].
struct Fz10StageRec12 {
    uint8_t b[12];
};
static_assert(sizeof(Fz10StageRec12) == 12, "Fz10StageRec12 must be 12 bytes");

inline uint32_t fz10_shard_64(uint64_t h64, uint32_t num_shards) noexcept {
    if (num_shards <= 1u) return 0u;
    if (num_shards > (1u << 23)) num_shards = (1u << 23);
    return static_cast<uint32_t>(((h64 >> 40) * num_shards) >> 24);
}

inline uint16_t fz10_sub_64(uint64_t h64) noexcept {
    return static_cast<uint16_t>((h64 >> 39) & FZ10_SUB_MASK);
}

inline uint64_t fz10_h39_64(uint64_t h64) noexcept {
    return h64 & ((1ULL << 39) - 1ULL);
}

inline bool fz10_is_exact_64(uint32_t num_shards) noexcept {
    return num_shards >= 4096u && num_shards <= (1u << 23) &&
           ((num_shards & (num_shards - 1u)) == 0u);
}

inline Fz10StageRec12 pack_fz10_stage12(uint64_t h64, uint64_t j41) noexcept {
    Fz10StageRec12 r{};
    const bn128_cc::FrozenRec10 fr = bn128_cc::pack_frozen10(fz10_h39_64(h64), j41);
    std::memcpy(r.b, fr.b, sizeof(bn128_cc::FrozenRec10));
    const uint16_t sub = fz10_sub_64(h64);
    r.b[10] = static_cast<uint8_t>(sub & 0xffu);
    r.b[11] = static_cast<uint8_t>((sub >> 8) & 0x1fu);
    return r;
}

inline Fz10Entry184 unpack_fz10_stage12(const Fz10StageRec12& r) noexcept {
    bn128_cc::FrozenRec10 fr{};
    std::memcpy(fr.b, r.b, sizeof(bn128_cc::FrozenRec10));
    Fz10Entry184 e{};
    bn128_cc::unpack_frozen10(fr, e.h39, e.j41);
    e.sub = static_cast<uint16_t>(r.b[10]) | (static_cast<uint16_t>(r.b[11] & 0x1fu) << 8);
    return e;
}

inline std::string fz10_shard_path(const std::string& tile_dir, uint32_t tile_idx, uint32_t shard_idx) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "/tile_%04u/shard_%04u.fz10", tile_idx, shard_idx);
    return tile_dir + buf;
}

inline void write_fz10_shard_184(
    const std::string& path,
    std::vector<Fz10Entry184>& entries,
    uint32_t num_shards = 0u,
    uint32_t shard_idx = 0u)
{
    std::sort(entries.begin(), entries.end());
    std::array<uint64_t, FZ10_N_COARSE> counts{};
    std::vector<bn128_cc::FrozenRec10> recs(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        const uint16_t sub = static_cast<uint16_t>(entries[i].sub & FZ10_SUB_MASK);
        entries[i].sub = sub;
        ++counts[sub];
        recs[i] = bn128_cc::pack_frozen10(entries[i].h39, entries[i].j41);
    }
    FZ13Index idx{};
    idx.hdr.magic = FZ13_MAGIC;
    idx.hdr.n_coarse = static_cast<uint32_t>(FZ10_N_COARSE);
    idx.hdr.num_recs = static_cast<uint64_t>(entries.size());
    idx.hdr.num_shards = num_shards;
    idx.hdr.shard_idx = shard_idx;
    uint64_t run = 0;
    for (size_t s = 0; s < FZ10_N_COARSE; ++s) {
        idx.coarse_sum[s] = run;
        run += counts[s];
    }
    const std::vector<uint8_t> hdr_bytes = idx.serialize_header_and_coarse();
    bn128_cc::DirectStripeFile f;
    if (!f.open_file(path, true, false)) {
        throw std::runtime_error("write_fz10_shard_184 open failed: " + path);
    }
    if (!f.write_all(0, hdr_bytes.data(), hdr_bytes.size())) {
        throw std::runtime_error("write_fz10_shard_184 header write failed");
    }
    if (!recs.empty() &&
        !f.write_all(hdr_bytes.size(), reinterpret_cast<const uint8_t*>(recs.data()),
                     recs.size() * sizeof(bn128_cc::FrozenRec10))) {
        throw std::runtime_error("write_fz10_shard_184 records write failed");
    }
    f.close();
}

inline std::vector<Fz10Entry184> read_fz10_shard_184(
    const std::string& path,
    bool check_meta = false,
    uint32_t expected_num_shards = 0u,
    uint32_t expected_shard_idx = 0u)
{
    bn128_cc::DirectStripeFile f;
    if (!f.open_file(path, false, false)) {
        throw std::runtime_error("read_fz10_shard_184 open failed: " + path);
    }
    std::vector<uint8_t> hdr_buf(kFz13HdrBytes);
    if (!f.read_all(0, hdr_buf.data(), kFz13HdrBytes)) {
        throw std::runtime_error("read_fz10_shard_184 header read failed: " + path);
    }
    FZ13Index idx;
    if (!idx.deserialize_header_and_coarse(hdr_buf.data(), hdr_buf.size())) {
        throw std::runtime_error("read_fz10_shard_184 invalid FZ13 header: " + path);
    }
    if (check_meta && (idx.hdr.num_shards != expected_num_shards || idx.hdr.shard_idx != expected_shard_idx)) {
        throw std::runtime_error("read_fz10_shard_184 shard metadata mismatch: " + path);
    }
    if (idx.hdr.num_recs > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(bn128_cc::FrozenRec10))) {
        throw std::runtime_error("read_fz10_shard_184 record count overflow: " + path);
    }
    const size_t n = static_cast<size_t>(idx.hdr.num_recs);
    std::vector<Fz10Entry184> out(n);
    if (n > 0) {
        std::vector<bn128_cc::FrozenRec10> recs(n);
        if (!f.read_all(kFz13HdrBytes, reinterpret_cast<uint8_t*>(recs.data()),
                        n * sizeof(bn128_cc::FrozenRec10))) {
            throw std::runtime_error("read_fz10_shard_184 records read failed: " + path);
        }
        for (size_t s = 0; s < FZ10_N_COARSE; ++s) {
            const size_t beg = static_cast<size_t>(idx.coarse_sum[s]);
            const size_t end = (s + 1 < FZ10_N_COARSE) ? static_cast<size_t>(idx.coarse_sum[s + 1]) : n;
            for (size_t i = beg; i < end; ++i) {
                bn128_cc::unpack_frozen10(recs[i], out[i].h39, out[i].j41);
                out[i].sub = static_cast<uint16_t>(s);
            }
        }
    }
    f.close();
    return out;
}

// ============================================================================
// Phase 1 (Single Prime s) for Unfused Path
// ============================================================================
inline void stream_phase1_prime_184(
    const bls12_184::CurveParams& ctx,
    const KummerEigen184& ke,
    const bls12_184::Fp& half_p,
    const SignedComb184& comb,
    const bn128_cc::PrimeCorrPlan& plan,
    const bls12_184::Fr& omega,
    const bls12_184::Fr& coeff,
    bool is_row,
    const std::string& scratch_dir,
    size_t prime_idx,
    const bn128_cc::StreamConfig& cfg)
{
    const uint64_t n1 = plan.n1;
    const uint64_t n2 = plan.n2;
    const uint64_t n_orb = plan.n_orb;
    const uint64_t q = plan.q;
    const bn128_cc::Packed50MatrixSpec spec = bn128_cc::Packed50MatrixSpec::make(n1, n2);
    const char* tag = is_row ? "A" : "B";

    uint64_t gamma_w[12], eta_w[12], eta_pow[12];
    for (uint32_t w = 0; w < 12u; ++w) {
        const uint64_t wk = (w * plan.kappa_bar) % 12ULL;
        gamma_w[w] = bn128_cc::powmod64(plan.zeta_k, (12ULL - wk) % 12ULL, q);
        eta_w[w] = bn128_cc::powmod64(plan.psi, (w * plan.kappa_bar) % (12ULL * n1), q);
        eta_pow[w] = 1ULL;
    }

    bn128_cc::DirectStripeFile files[12];
    for (uint32_t w = 0; w < 12u; ++w) {
        const std::string p = bn128_cc::stream_chan_path(scratch_dir, tag, prime_idx, w);
        if (!files[w].open_file(p, true, false)) {
            throw std::runtime_error("phase1_184 open failed: " + p);
        }
    }

    const bls12_184::Fr inv_omega = fr_inv_std(ctx, omega);
    std::vector<std::vector<uint64_t>> row_vals(12, std::vector<uint64_t>(static_cast<size_t>(n2)));
    std::vector<uint8_t> packed_row(static_cast<size_t>(spec.row_bytes));
    const uint32_t nt = std::max(1u, cfg.nthreads);

    for (uint64_t ri = 0; ri < n1; ++ri) {
        const uint64_t row_base_dst = ri * n2;
        std::atomic<uint64_t> next_j{0};
        std::atomic<bool> abort_flag{false};
        std::mutex err_mu;
        std::exception_ptr first_err;
        auto worker = [&]() {
            try {
                bn128_cc::GenericDFTPlan::Workspace ws12;
                ws12.init_for(plan.dft12);
                uint64_t tmp12[12], out12[12];
                bls12_184::Fp coords[12];
                while (!abort_flag.load(std::memory_order_relaxed)) {
                    const uint64_t j_start = next_j.fetch_add(64ULL);
                    if (j_start >= n2) break;
                    const uint64_t j_end = std::min<uint64_t>(n2, j_start + 64ULL);
                    uint64_t src0 = row_base_dst + j_start;
                    if (is_row) src0 = (src0 == 0ULL) ? 0ULL : (n_orb - src0);
                    bls12_184::Fr wi = fr_pow_u64(ctx, omega, src0);

                    for (uint64_t rj = j_start; rj < j_end; ++rj) {
                        const uint64_t dst_idx = row_base_dst + rj;
                        const bool is_zero_dst = (dst_idx == 0ULL);
                        const bls12_184::Fr wi_eff = (is_row && is_zero_dst)
                            ? bls12_184::fr_one_canon() : wi;
                        const bls12_184::Fr exp = fr_mul_std(ctx, wi_eff, coeff);
                        const bls12_184::Fp12 el = comb.eval(ctx, exp);
                        if (is_row) ke.to_normal12(el, coords, /*keep_mont=*/true);
                        else        ke.to_dual12(el, coords, /*keep_mont=*/true);

                        for (uint32_t u = 0; u < 12u; ++u) {
                            tmp12[u] = fp_centered_mod_q(ctx, coords[u], half_p, q, plan.two64_mod_q);
                        }
                        if (is_row) {
                            plan.dft12.apply_ws(tmp12, out12, false, ws12);
                            for (uint32_t w = 0; w < 12u; ++w) {
                                uint64_t v = out12[w];
                                if (!is_zero_dst) v = bn128_cc::mulmod64(v, gamma_w[w], q);
                                row_vals[w][static_cast<size_t>(rj)] = bn128_cc::mulmod64(v, eta_pow[w], q);
                            }
                        } else {
                            plan.dft12.apply_ws(tmp12, out12, true, ws12);
                            for (uint32_t w = 0; w < 12u; ++w) {
                                const uint64_t unscaled = bn128_cc::mulmod64(out12[w], 12ULL, q);
                                row_vals[w][static_cast<size_t>(rj)] = bn128_cc::mulmod64(unscaled, eta_pow[w], q);
                            }
                        }
                        if (is_row) {
                            if (is_zero_dst) wi = fr_pow_u64(ctx, omega, n_orb - 1ULL);
                            else             wi = fr_mul_std(ctx, wi, inv_omega);
                        } else {
                            wi = fr_mul_std(ctx, wi, omega);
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

        for (uint32_t w = 0; w < 12u; ++w) {
            bn128_cc::pack_row_50(row_vals[w].data(), n2, packed_row.data());
            if (!files[w].write_all(ri * spec.row_bytes, packed_row.data(), spec.row_bytes)) {
                throw std::runtime_error("phase1_184 write row failed");
            }
            eta_pow[w] = bn128_cc::mulmod64(eta_pow[w], eta_w[w], q);
        }
    }
    for (uint32_t w = 0; w < 12u; ++w) files[w].close();
}

// ============================================================================
// Unfused Out-of-Core Tile Eval (for bit-exact verification against in-memory)
// ============================================================================
inline void stream_eval_tile_all_primes_184(
    const bls12_184::CurveParams& ctx,
    const KummerEigen184& ke,
    const SignedComb184& combG,
    const SignedComb184& combZ,
    const std::vector<bn128_cc::PrimeCorrPlan>& plans,
    const bls12_184::Fr& omega,
    const bls12_184::Fr& alpha,
    const bls12_184::Fr& beta,
    const std::string& scratch_dir,
    const bn128_cc::StreamConfig& cfg)
{
    const size_t t = plans.size();
    const uint64_t n1 = plans[0].n1;
    const uint64_t n2 = plans[0].n2;
    const bls12_184::Fp half_p = fp_half_p(ctx);
    const bn128_cc::Packed50MatrixSpec spec = bn128_cc::Packed50MatrixSpec::make(n1, n2);

    for (size_t s = 0; s < t; ++s) {
        const bn128_cc::PrimeCorrPlan& plan = plans[s];
        stream_phase1_prime_184(ctx, ke, half_p, combG, plan, omega, alpha, /*is_row=*/true, scratch_dir, s, cfg);
        stream_phase1_prime_184(ctx, ke, half_p, combZ, plan, omega, beta,  /*is_row=*/false, scratch_dir, s, cfg);

        for (uint32_t w = 0; w < 12u; ++w) {
            const std::string pa = bn128_cc::stream_chan_path(scratch_dir, "A", s, w);
            const std::string pb = bn128_cc::stream_chan_path(scratch_dir, "B", s, w);
            bn128_cc::stream_dft_n1_matrix(plan, pa, pa, /*inverse=*/false, 0ULL, 0ULL, cfg);
            bn128_cc::stream_dft_n1_matrix(plan, pb, pb, /*inverse=*/false, 0ULL, 0ULL, cfg);
            bn128_cc::stream_phase3_channel(plan, pa, pb, w, cfg);
            if (!cfg.keep_tmp) ::unlink(pa.c_str());
        }

        bn128_cc::DirectStripeFile fB[12], fO[12];
        for (uint32_t w = 0; w < 12u; ++w) {
            if (!fB[w].open_file(bn128_cc::stream_chan_path(scratch_dir, "B", s, w), false, false) ||
                !fO[w].open_file(bn128_cc::stream_out_path(scratch_dir, s, w), true, false)) {
                throw std::runtime_error("stream_184 IDFT12 open failed");
            }
        }
        std::vector<std::vector<uint64_t>> rows_in(12, std::vector<uint64_t>(n2));
        std::vector<std::vector<uint64_t>> rows_out(12, std::vector<uint64_t>(n2));
        std::vector<uint8_t> raw(spec.row_bytes);
        bn128_cc::GenericDFTPlan::Workspace ws12;
        ws12.init_for(plan.dft12);
        uint64_t tmp12[12], out12[12];

        for (uint64_t i = 0; i < n1; ++i) {
            for (uint32_t w = 0; w < 12u; ++w) {
                if (!fB[w].read_all(i * spec.row_bytes, raw.data(), spec.row_bytes)) {
                    throw std::runtime_error("stream_184 IDFT12 read failed");
                }
                bn128_cc::unpack_row_50(raw.data(), n2, rows_in[w].data());
            }
            for (uint64_t j = 0; j < n2; ++j) {
                for (uint32_t w = 0; w < 12u; ++w) tmp12[w] = rows_in[w][j];
                plan.dft12.apply_ws(tmp12, out12, /*inv=*/true, ws12);
                for (uint32_t r0 = 0; r0 < 12u; ++r0) rows_out[r0][j] = out12[r0];
            }
            for (uint32_t r0 = 0; r0 < 12u; ++r0) {
                bn128_cc::pack_row_50(rows_out[r0].data(), n2, raw.data());
                if (!fO[r0].write_all(i * spec.row_bytes, raw.data(), spec.row_bytes)) {
                    throw std::runtime_error("stream_184 IDFT12 write failed");
                }
            }
        }
        for (uint32_t w = 0; w < 12u; ++w) {
            fB[w].close();
            fO[w].close();
            if (!cfg.keep_tmp) ::unlink(bn128_cc::stream_chan_path(scratch_dir, "B", s, w).c_str());
        }
    }
}

// ============================================================================
// Fused Phase 1+2 (All Primes Simultaneously)
// ============================================================================
inline void stream_phase12_fused_all_primes_184(
    const bls12_184::CurveParams& ctx,
    const KummerEigen184& ke,
    const SignedComb184& comb,
    const std::vector<bn128_cc::PrimeCorrPlan>& plans,
    const bls12_184::Fr& omega,
    const bls12_184::Fr& coeff,
    bool is_row,
    const std::string& scratch_dir,
    const bn128_cc::StreamConfig& cfg)
{
    const size_t t = plans.size();
    const uint64_t n1 = plans[0].n1;
    const uint64_t n2 = plans[0].n2;
    const uint64_t n_orb = plans[0].n_orb;
    const bls12_184::Fp half_p = fp_half_p(ctx);
    const bn128_cc::Packed50MatrixSpec spec = bn128_cc::Packed50MatrixSpec::make(n1, n2, cfg.use_direct);
    const char* tag = is_row ? "AH" : "BH";

    std::vector<std::array<uint64_t, 12>> gamma_w(t);
    std::vector<std::array<std::vector<uint64_t>, 12>> eta_pow(t);
    std::vector<std::array<bn128_cc::DirectStripeFile, 12>> files(t);
    for (size_t s = 0; s < t; ++s) {
        const uint64_t q = plans[s].q;
        for (uint32_t w = 0; w < 12u; ++w) {
            const uint64_t wk = (w * plans[s].kappa_bar) % 12ULL;
            gamma_w[s][w] = bn128_cc::powmod64(plans[s].zeta_k, (12ULL - wk) % 12ULL, q);
            const uint64_t ew = bn128_cc::powmod64(plans[s].psi, (w * plans[s].kappa_bar) % (12ULL * n1), q);
            eta_pow[s][w].assign(n1, 1ULL);
            for (uint64_t ri = 1; ri < n1; ++ri) {
                eta_pow[s][w][ri] = bn128_cc::mulmod64(eta_pow[s][w][ri - 1], ew, q);
            }
            const std::string p = bn128_cc::stream_slot_path(scratch_dir, tag, s, w);
            if (!files[s][w].open_file(p, true, /*use_direct=*/false)) {
                throw std::runtime_error("phase12_fused_all_184 open failed: " + p);
            }
        }
    }

    const bls12_184::Fr omega_n2 = fr_pow_u64(ctx, omega, n2);
    const bls12_184::Fr inv_omega_n2 = fr_inv_std(ctx, omega_n2);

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
                std::vector<bn128_cc::GenericDFTPlan::Workspace> ws12(t), ws_n1(t);
                for (size_t s = 0; s < t; ++s) {
                    ws12[s].init_for(plans[s].dft12);
                    ws_n1[s].init_for(plans[s].dft_n1);
                }
                uint64_t tmp12[12], out12[12];
                bls12_184::Fp coords[12];
                std::vector<uint64_t> col_in(n1), col_out(n1);
                while (!abort_flag.load(std::memory_order_relaxed)) {
                    const uint64_t jj = next_jj.fetch_add(1ULL);
                    if (jj >= cur_cols) break;
                    const uint64_t rj = j0 + jj;

                    bls12_184::Fr wi = fr_pow_u64(
                        ctx, omega, is_row ? ((rj == 0ULL) ? 0ULL : (n_orb - rj)) : rj);
                    for (uint64_t ri = 0; ri < n1; ++ri) {
                        const uint64_t dst_idx = ri * n2 + rj;
                        const bool is_zero_dst = (dst_idx == 0ULL);
                        const bls12_184::Fr wi_eff = (is_row && is_zero_dst)
                            ? bls12_184::fr_one_canon() : wi;
                        const bls12_184::Fp12 el = comb.eval(ctx, fr_mul_std(ctx, wi_eff, coeff));
                        if (is_row) ke.to_normal12(el, coords, /*keep_mont=*/true);
                        else        ke.to_dual12(el, coords, /*keep_mont=*/true);

                        for (size_t s = 0; s < t; ++s) {
                            const uint64_t q = plans[s].q;
                            for (uint32_t u = 0; u < 12u; ++u) {
                                tmp12[u] = fp_centered_mod_q(ctx, coords[u], half_p, q, plans[s].two64_mod_q);
                            }
                            if (is_row) {
                                plans[s].dft12.apply_ws(tmp12, out12, false, ws12[s]);
                                for (uint32_t w = 0; w < 12u; ++w) {
                                    uint64_t v = out12[w];
                                    if (!is_zero_dst) v = bn128_cc::mulmod64(v, gamma_w[s][w], q);
                                    slabs[s][w][static_cast<size_t>(ri * cur_cols + jj)] =
                                        bn128_cc::mulmod64(v, eta_pow[s][w][ri], q);
                                }
                            } else {
                                plans[s].dft12.apply_ws(tmp12, out12, true, ws12[s]);
                                for (uint32_t w = 0; w < 12u; ++w) {
                                    const uint64_t unscaled = bn128_cc::mulmod64(out12[w], 12ULL, q);
                                    slabs[s][w][static_cast<size_t>(ri * cur_cols + jj)] =
                                        bn128_cc::mulmod64(unscaled, eta_pow[s][w][ri], q);
                                }
                            }
                        }
                        if (is_row) {
                            if (is_zero_dst) wi = fr_pow_u64(ctx, omega, n_orb - n2);
                            else             wi = fr_mul_std(ctx, wi, inv_omega_n2);
                        } else {
                            wi = fr_mul_std(ctx, wi, omega_n2);
                        }
                    }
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
                    bn128_cc::pack_row_50(
                        slabs[s][w].data() + static_cast<size_t>(m * cur_cols), cur_cols, packed_slice.data());
                    if (!files[s][w].write_all(m * spec.row_bytes + byte_off, packed_slice.data(), slice_bytes)) {
                        throw std::runtime_error("phase12_fused_all_184 write failed");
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
                    throw std::runtime_error("phase12_fused_all_184 tail pad write failed");
                }
            }
        }
    }
    for (size_t s = 0; s < t; ++s) {
        for (uint32_t w = 0; w < 12u; ++w) files[s][w].close();
    }
}

// Fused Tile Evaluation (all t primes) using O_DIRECT + io_uring Phase 3
inline void stream_eval_fused_tile_all_primes_184(
    const bls12_184::CurveParams& ctx,
    const KummerEigen184& ke,
    const SignedComb184& combG,
    const SignedComb184& combZ,
    const std::vector<bn128_cc::PrimeCorrPlan>& plans,
    const bls12_184::Fr& omega,
    const bls12_184::Fr& alpha,
    const bls12_184::Fr& beta,
    const std::string& scratch_dir,
    const bn128_cc::StreamConfig& cfg,
    bool reuse_a_hat = false,
    bool keep_a_hat = false)
{
    const size_t t = plans.size();
    if (!reuse_a_hat) {
        stream_phase12_fused_all_primes_184(ctx, ke, combG, plans, omega, alpha, /*is_row=*/true, scratch_dir, cfg);
    }
    stream_phase12_fused_all_primes_184(ctx, ke, combZ, plans, omega, beta, /*is_row=*/false, scratch_dir, cfg);
    for (size_t s = 0; s < t; ++s) {
        const bn128_cc::PrimeCorrPlan& plan = plans[s];
        for (uint32_t w = 0; w < 12u; ++w) {
            const std::string pa = bn128_cc::stream_slot_path(scratch_dir, "AH", s, w);
            const std::string pb = bn128_cc::stream_slot_path(scratch_dir, "BH", s, w);
            const std::string pc = bn128_cc::stream_slot_path(scratch_dir, "CV", s, w);
            struct CvGuard {
                std::string path;
                bool active = true;
                ~CvGuard() { if (active) ::unlink(path.c_str()); }
            } cv_guard{pc, true};
            bn128_cc::stream_phase3_channel_fast(plan, pa, pb, pc, w, cfg);
            if (!cfg.keep_tmp && !keep_a_hat) ::unlink(pa.c_str());
            if (std::rename(pc.c_str(), pb.c_str()) != 0) {
                throw std::runtime_error("phase3_fast_184 rename CV->BH failed: " + pc);
            }
            cv_guard.active = false;
        }
    }
}

struct Phase4Result184 {
    bool hit_zero_sentinel = false;
    bls12_184::Fr secret_a{};
    double avg_bits_per_entry = 0.0;
    std::vector<bn128_cc::StreamHit> hits;
    struct Fz10Hit {
        uint32_t hit_tile = 0;
        uint64_t j1 = 0;
        uint64_t j2 = 0;
    };
    std::vector<Fz10Hit> fz10_hits;
};

inline void merge_join_fz10_sorted_184(
    const std::vector<Fz10Entry184>& cur,
    const std::vector<Fz10Entry184>& prior,
    uint32_t prior_tile,
    std::vector<Phase4Result184::Fz10Hit>& out_hits)
{
    size_t ia = 0, ib = 0;
    while (ia < cur.size() && ib < prior.size()) {
        const uint64_t ka = cur[ia].key52();
        const uint64_t kb = prior[ib].key52();
        if (ka == kb) {
            size_t ia_end = ia + 1, ib_end = ib + 1;
            while (ia_end < cur.size() && cur[ia_end].key52() == ka) ++ia_end;
            while (ib_end < prior.size() && prior[ib_end].key52() == kb) ++ib_end;
            for (size_t pa = ia; pa < ia_end; ++pa) {
                for (size_t pb = ib; pb < ib_end; ++pb) {
                    out_hits.push_back(
                        Phase4Result184::Fz10Hit{prior_tile, prior[pb].j41, cur[pa].j41});
                }
            }
            ia = ia_end;
            ib = ib_end;
        } else if (ka < kb) {
            ++ia;
        } else {
            ++ib;
        }
    }
}

// Fused Phase 4: IDFT_{n1} + untwist + IDFT12 + ExplicitCRT184 + zero-sentinel + sharded GCS-87b or FZ13
inline Phase4Result184 stream_phase4_fused_idft_crt_184(
    const bls12_184::CurveParams& ctx,
    const std::vector<bn128_cc::PrimeCorrPlan>& plans,
    const ExplicitCRT184& crt,
    const bls12_184::Fp12& g_base,
    const bls12_184::Fp12& z_target,
    const bls12_184::Fr& omega,
    const bls12_184::Fr& alpha,
    const bls12_184::Fr& beta,
    uint32_t tile_idx,
    uint32_t prev_tiles_count,
    const std::string& scratch_dir,
    const std::string& tile_dir,
    const bn128_cc::StreamConfig& cfg,
    bool persist_tile = true,
    bool use_fz10 = false)
{
    Phase4Result184 out{};
    const size_t t = plans.size();
    const uint64_t n1 = plans[0].n1;
    const uint64_t n2 = plans[0].n2;
    const uint64_t n_orb = plans[0].n_orb;
    const uint64_t d_ord = plans[0].d_ord;
    const bn128_cc::Packed50MatrixSpec spec = bn128_cc::Packed50MatrixSpec::make(n1, n2, cfg.use_direct);
    const bls12_184::Fp sentinel = zero_sentinel_fp184(ctx, d_ord);
    const bool use_10b = !use_fz10 && bn128_cc::can_use_10b_stage(cfg.num_shards);
    const size_t rec_bytes = use_fz10
        ? sizeof(Fz10StageRec12)
        : (use_10b ? sizeof(bn128_cc::RawHash10) : sizeof(bn128_cc::RawHash87));
    const size_t local_flush_threshold = std::max<size_t>(rec_bytes, ((64ULL << 10) / rec_bytes) * rec_bytes);

    std::vector<std::vector<std::vector<uint64_t>>> inv_eta_pow(
        t, std::vector<std::vector<uint64_t>>(12, std::vector<uint64_t>(n1, 1ULL)));
    for (size_t s = 0; s < t; ++s) {
        const uint64_t q = plans[s].q;
        for (uint32_t w = 0; w < 12u; ++w) {
            const uint64_t eta_w = bn128_cc::powmod64(plans[s].psi, (w * plans[s].kappa_bar) % (12ULL * n1), q);
            const uint64_t ie = bn128_cc::invmod64(eta_w, q);
            for (uint64_t i = 1; i < n1; ++i) {
                inv_eta_pow[s][w][i] = bn128_cc::mulmod64(inv_eta_pow[s][w][i - 1], ie, q);
            }
        }
    }

    std::vector<std::array<bn128_cc::DirectStripeFile, 12>> fS(t);
    for (size_t s = 0; s < t; ++s) {
        for (uint32_t w = 0; w < 12u; ++w) {
            const std::string p = bn128_cc::stream_slot_path(scratch_dir, "BH", s, w);
            if (!fS[s][w].open_file(p, false, false)) {
                throw std::runtime_error("phase4_fused_184 open S failed: " + p);
            }
        }
    }

    const std::string stage_dir = scratch_dir + "/stage";
    bn128_cc::ensure_dir(stage_dir);
    std::vector<std::vector<uint8_t>> stage_buf(cfg.num_shards);
    std::vector<std::string> stage_paths(cfg.num_shards);
    std::vector<uint64_t> stage_off(cfg.num_shards, 0);
    std::vector<std::mutex> shard_mu(cfg.num_shards);
    const size_t flush_threshold = std::max<size_t>(rec_bytes, ((4ULL << 20) / rec_bytes) * rec_bytes);
    for (uint32_t sh = 0; sh < cfg.num_shards; ++sh) {
        char fname[64];
        std::snprintf(fname, sizeof(fname), "/sh_%04u.raw", sh);
        stage_paths[sh] = stage_dir + fname;
        bn128_cc::create_empty_stage_file(stage_paths[sh]);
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
                    for (uint32_t w = 0; w < 12u; ++w) {
                        ::unlink(bn128_cc::stream_slot_path(scratch_dir, "BH", s, w).c_str());
                    }
                }
            }
        }
    } cleanup{stage_paths, scratch_dir, t, cfg.keep_tmp, true};
    auto flush_shard = [&](uint32_t sh) {
        if (stage_buf[sh].empty()) return;
        bn128_cc::append_stage_file(stage_paths[sh], stage_buf[sh].data(), stage_buf[sh].size());
        stage_off[sh] += stage_buf[sh].size();
        stage_buf[sh].clear();
    };

    const uint64_t max_slab_bytes = 32ULL << 30;
    const uint64_t per_col = std::max<uint64_t>(1ULL, static_cast<uint64_t>(t) * 12ULL * n1 * sizeof(uint64_t));
    const uint64_t cap_cols = std::max<uint64_t>(8ULL, (max_slab_bytes / per_col) & ~7ULL);
    const uint64_t blk_cols = std::max<uint64_t>(8ULL, std::min({cfg.stripe_cols, cap_cols, n2}) & ~7ULL);
    const uint64_t step_cols = blk_cols == 0 ? n2 : blk_cols;

    std::vector<std::vector<std::vector<uint64_t>>> slabs(t, std::vector<std::vector<uint64_t>>(12));
    std::vector<uint8_t> packed_slice;
    const uint32_t nt = std::max(1u, cfg.nthreads);

    struct P4ThreadScratch {
        std::vector<bn128_cc::GenericDFTPlan::Workspace> ws_n1, ws12;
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
                        throw std::runtime_error("phase4_fused_184 read slice failed");
                    }
                    bn128_cc::unpack_row_50(
                        packed_slice.data(), cur_cols, slabs[s][w].data() + static_cast<size_t>(m * cur_cols));
                }
            }
        }

        std::atomic<bool> found_sentinel{false};
        std::atomic<bool> abort_flag{false};
        bls12_184::Fr sentinel_a{};
        std::mutex stage_mu;
        std::mutex err_mu;
        std::exception_ptr first_err;
        std::atomic<uint64_t> next_jj{0};
        const uint64_t kappa_n_orb = (plans[0].kappa * n_orb) % d_ord;
        const uint64_t total_local_pairs = std::max<uint64_t>(1ULL, static_cast<uint64_t>(nt) * cfg.num_shards);
        const uint64_t est_bytes_per_pair = (cur_cols * 12ULL * n1 * rec_bytes) / total_local_pairs;
        const size_t budget_reserve = (total_local_pairs <= (4ULL << 30) / std::max<size_t>(1u, local_flush_threshold))
            ? std::min<size_t>(local_flush_threshold, static_cast<size_t>(std::max<uint64_t>(rec_bytes * 64ULL, est_bytes_per_pair)))
            : 0u;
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

                auto flush_local_shard = [&](uint32_t sh) {
                    if (local_buf[sh].empty()) return;
                    std::vector<uint8_t> chunk;
                    {
                        std::lock_guard<std::mutex> lk(stage_mu);
                        stage_buf[sh].insert(stage_buf[sh].end(), local_buf[sh].begin(), local_buf[sh].end());
                        if (stage_buf[sh].size() >= flush_threshold) {
                            chunk.swap(stage_buf[sh]);
                        }
                    }
                    local_buf[sh].clear();
                    if (!chunk.empty()) {
                        std::lock_guard<std::mutex> slk(shard_mu[sh]);
                        bn128_cc::append_stage_file(stage_paths[sh], chunk.data(), chunk.size());
                        stage_off[sh] += chunk.size();
                    }
                };

                while (!abort_flag.load(std::memory_order_relaxed) &&
                       !found_sentinel.load(std::memory_order_acquire)) {
                    const uint64_t jj = next_jj.fetch_add(1ULL);
                    if (jj >= cur_cols) break;
                    const uint64_t j_abs = j0 + jj;

                    for (size_t s = 0; s < t; ++s) {
                        const uint64_t q = plans[s].q;
                        for (uint32_t w = 0; w < 12u; ++w) {
                            for (uint64_t m = 0; m < n1; ++m) {
                                col_in[m] = slabs[s][w][static_cast<size_t>(m * cur_cols + jj)];
                            }
                            plans[s].dft_n1.apply_ws(col_in.data(), col_out.data(), /*inv=*/true, ws_n1[s]);
                            uint64_t* dst = schan_col.data() + (s * 12ULL + w) * n1;
                            for (uint64_t i = 0; i < n1; ++i) {
                                dst[i] = bn128_cc::mulmod64(col_out[i], inv_eta_pow[s][w][i], q);
                            }
                        }
                    }

                    for (uint64_t i = 0; i < n1; ++i) {
                        for (size_t s = 0; s < t; ++s) {
                            for (uint32_t w = 0; w < 12u; ++w) tmp12[w] = schan_col[(s * 12ULL + w) * n1 + i];
                            plans[s].dft12.apply_ws(tmp12, out12, /*inv=*/true, ws12[s]);
                            for (uint32_t r0 = 0; r0 < 12u; ++r0) crt_mat[r0 * t + s] = out12[r0];
                        }
                        const uint64_t j0_base = i * n2 + j_abs;
                        for (uint32_t r0 = 0; r0 < 12u; ++r0) {
                            for (size_t s = 0; s < t; ++s) col_crt[s] = crt_mat[r0 * t + s];
                            const bls12_184::Fp val = crt.reconstruct(col_crt);
                            const uint64_t phi_idx =
                                (j0_base + (static_cast<uint64_t>(r0) * kappa_n_orb) % d_ord) % d_ord;
                            if (bls12_184::fp_eq(val, sentinel)) {
                                const bls12_184::Fr den = fr_mul_std(
                                    ctx, beta, fr_pow_u64(ctx, omega, phi_idx));
                                if (!bls12_184::fr_is_zero(den)) {
                                    const bls12_184::Fr a_cand = fr_mul_std(
                                        ctx, fr_neg_std(ctx, alpha), fr_inv_std(ctx, den));
                                    if (bls12_184::fp12_eq(bls12_184::fp12_pow_fr(ctx, g_base, a_cand), z_target)) {
                                        std::lock_guard<std::mutex> lk(stage_mu);
                                        if (!found_sentinel.load(std::memory_order_relaxed)) {
                                            sentinel_a = a_cand;
                                            found_sentinel.store(true, std::memory_order_release);
                                        }
                                        return;
                                    }
                                }
                            }
                            if (use_fz10) {
                                const uint64_t h64 = hash_fp184_64(val);
                                const uint32_t sh = fz10_shard_64(h64, cfg.num_shards);
                                const Fz10StageRec12 sr = pack_fz10_stage12(h64, phi_idx);
                                if (budget_reserve > 0u && local_buf[sh].empty()) local_buf[sh].reserve(budget_reserve);
                                local_buf[sh].insert(local_buf[sh].end(), sr.b, sr.b + sizeof(Fz10StageRec12));
                                if (local_buf[sh].size() >= local_flush_threshold) {
                                    flush_local_shard(sh);
                                }
                            } else {
                                const bn128_cc::Hash87 h = hash_fp184_87(val);
                                const uint32_t sh = bn128_cc::h87_shard(h, cfg.num_shards);
                                if (budget_reserve > 0u && local_buf[sh].empty()) local_buf[sh].reserve(budget_reserve);
                                if (use_10b) {
                                    const bn128_cc::RawHash10 r10 = bn128_cc::pack_h87_10(h);
                                    local_buf[sh].insert(local_buf[sh].end(), r10.b, r10.b + sizeof(bn128_cc::RawHash10));
                                } else {
                                    const bn128_cc::RawHash87 r11 = bn128_cc::pack_h87_11(h);
                                    local_buf[sh].insert(local_buf[sh].end(), r11.b, r11.b + sizeof(bn128_cc::RawHash87));
                                }
                                if (local_buf[sh].size() >= local_flush_threshold) {
                                    flush_local_shard(sh);
                                }
                            }
                        }
                    }
                }
                std::vector<std::pair<uint32_t, std::vector<uint8_t>>> pending_flushes;
                {
                    std::lock_guard<std::mutex> lk(stage_mu);
                    for (uint32_t sh = 0; sh < cfg.num_shards; ++sh) {
                        if (!local_buf[sh].empty()) {
                            stage_buf[sh].insert(stage_buf[sh].end(), local_buf[sh].begin(), local_buf[sh].end());
                            local_buf[sh].clear();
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
                    bn128_cc::append_stage_file(stage_paths[sh], pf.second.data(), pf.second.size());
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
            if (!cfg.keep_tmp) ::unlink(bn128_cc::stream_slot_path(scratch_dir, "BH", s, w).c_str());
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

    if (persist_tile) bn128_cc::ensure_dir(bn128_cc::gcs_tile_subdir(tile_dir, tile_idx));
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
    const uint64_t entry_bytes = use_fz10 ? sizeof(Fz10Entry184) : sizeof(bn128_cc::Hash87);
    const uint64_t per_merge_worker =
        max_n * (2ULL * entry_bytes + rec_bytes) + (64ULL << 20);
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

                if (use_fz10) {
                    std::vector<Fz10Entry184> entries(n);
                    if (n > 0) {
                        bn128_cc::DirectStripeFile fs;
                        if (!fs.open_file(stage_paths[sh], false, false)) {
                            throw std::runtime_error("fz10 stage reopen failed");
                        }
                        std::vector<Fz10StageRec12> raw_sh(n);
                        if (!fs.read_all(0, reinterpret_cast<uint8_t*>(raw_sh.data()), bytes)) {
                            throw std::runtime_error("fz10 stage read failed");
                        }
                        fs.close();
                        for (size_t k = 0; k < n; ++k) {
                            entries[k] = unpack_fz10_stage12(raw_sh[k]);
                        }
                    }
                    ::unlink(stage_paths[sh].c_str());

                    if (persist_tile) {
                        write_fz10_shard_184(fz10_shard_path(tile_dir, tile_idx, sh), entries, cfg.num_shards, sh);
                        double old_b = total_bits_a.load(std::memory_order_relaxed);
                        while (!total_bits_a.compare_exchange_weak(
                            old_b, old_b + 80.0 * static_cast<double>(n), std::memory_order_relaxed)) {}
                    } else {
                        std::sort(entries.begin(), entries.end());
                    }
                    total_entries_a.fetch_add(n, std::memory_order_relaxed);

                    std::vector<Phase4Result184::Fz10Hit> local_fz_hits;
                    for (size_t k = 0; k < entries.size();) {
                        const uint64_t key = entries[k].key52();
                        size_t k_end = k + 1;
                        while (k_end < entries.size() && entries[k_end].key52() == key) ++k_end;
                        for (size_t a = k; a < k_end; ++a) {
                            for (size_t b = a + 1; b < k_end; ++b) {
                                local_fz_hits.push_back(
                                    Phase4Result184::Fz10Hit{tile_idx, entries[a].j41, entries[b].j41});
                            }
                        }
                        k = k_end;
                    }
                    if (!entries.empty()) {
                        for (uint32_t prev = 0; prev < prev_tiles_count; ++prev) {
                            const std::vector<Fz10Entry184> prior = read_fz10_shard_184(
                                fz10_shard_path(tile_dir, prev, sh), true, cfg.num_shards, sh);
                            merge_join_fz10_sorted_184(entries, prior, prev, local_fz_hits);
                        }
                    }
                    if (!local_fz_hits.empty()) {
                        std::lock_guard<std::mutex> lk(hits_mu);
                        out.fz10_hits.insert(out.fz10_hits.end(), local_fz_hits.begin(), local_fz_hits.end());
                    }
                    continue;
                }

                std::vector<bn128_cc::Hash87> entries(n);
                if (n > 0) {
                    bn128_cc::DirectStripeFile fs;
                    if (!fs.open_file(stage_paths[sh], false, false)) {
                        throw std::runtime_error("stage reopen failed");
                    }
                    std::vector<uint8_t> raw_sh(bytes);
                    if (!fs.read_all(0, raw_sh.data(), bytes)) {
                        throw std::runtime_error("stage read failed");
                    }
                    fs.close();
                    if (use_10b) {
                        for (size_t k = 0; k < n; ++k) {
                            bn128_cc::RawHash10 r10{};
                            std::memcpy(r10.b, raw_sh.data() + k * sizeof(bn128_cc::RawHash10), sizeof(bn128_cc::RawHash10));
                            entries[k] = bn128_cc::unpack_h87_10(r10, sh, cfg.num_shards);
                        }
                    } else {
                        for (size_t k = 0; k < n; ++k) {
                            bn128_cc::RawHash87 r11{};
                            std::memcpy(r11.b, raw_sh.data() + k * sizeof(bn128_cc::RawHash87), sizeof(bn128_cc::RawHash87));
                            entries[k] = bn128_cc::unpack_h87_11(r11);
                        }
                    }
                }
                ::unlink(stage_paths[sh].c_str());

                if (persist_tile) {
                    const double bpe = bn128_cc::write_gcs87_shard(
                        bn128_cc::gcs_shard_path(tile_dir, tile_idx, sh), tile_idx, sh, cfg.num_shards, entries);
                    double old_b = total_bits_a.load(std::memory_order_relaxed);
                    while (!total_bits_a.compare_exchange_weak(
                        old_b, old_b + bpe * static_cast<double>(n), std::memory_order_relaxed)) {}
                } else {
                    std::sort(entries.begin(), entries.end());
                }
                total_entries_a.fetch_add(n, std::memory_order_relaxed);

                std::vector<bn128_cc::StreamHit> local_hits;
                for (size_t k = 1; k < entries.size(); ++k) {
                    if (entries[k] == entries[k - 1] && (k == 1 || !(entries[k] == entries[k - 2]))) {
                        local_hits.push_back(bn128_cc::StreamHit{tile_idx, entries[k]});
                    }
                }
                if (!entries.empty()) {
                    for (uint32_t prev = 0; prev < prev_tiles_count; ++prev) {
                        const std::vector<bn128_cc::Hash87> prior = bn128_cc::read_gcs87_shard(
                            bn128_cc::gcs_shard_path(tile_dir, prev, sh), true, prev, sh, cfg.num_shards);
                        size_t ia = 0, ib = 0;
                        while (ia < entries.size() && ib < prior.size()) {
                            if (entries[ia] == prior[ib]) {
                                local_hits.push_back(bn128_cc::StreamHit{prev, entries[ia]});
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
inline std::vector<uint64_t> stream_find_indices_for_hash_fused_184(
    const bls12_184::CurveParams& ctx,
    const KummerEigen184& ke,
    const SignedComb184& combG,
    const SignedComb184& combZ,
    const std::vector<bn128_cc::PrimeCorrPlan>& plans,
    const ExplicitCRT184& crt,
    const bls12_184::Fr& omega,
    const bls12_184::Fr& alpha,
    const bls12_184::Fr& beta,
    bn128_cc::Hash87 target_h,
    const std::string& scratch_dir,
    const bn128_cc::StreamConfig& cfg)
{
    stream_eval_fused_tile_all_primes_184(ctx, ke, combG, combZ, plans, omega, alpha, beta, scratch_dir, cfg);
    const size_t t = plans.size();
    const uint64_t n1 = plans[0].n1, n2 = plans[0].n2, n_orb = plans[0].n_orb, d_ord = plans[0].d_ord;
    const bn128_cc::Packed50MatrixSpec spec = bn128_cc::Packed50MatrixSpec::make(n1, n2, cfg.use_direct);
    std::vector<uint64_t> found_js;

    std::vector<std::vector<std::vector<uint64_t>>> inv_eta_pow(
        t, std::vector<std::vector<uint64_t>>(12, std::vector<uint64_t>(n1, 1ULL)));
    std::vector<std::array<bn128_cc::DirectStripeFile, 12>> fS(t);
    for (size_t s = 0; s < t; ++s) {
        const uint64_t q = plans[s].q;
        for (uint32_t w = 0; w < 12u; ++w) {
            const uint64_t ie = bn128_cc::invmod64(
                bn128_cc::powmod64(plans[s].psi, (w * plans[s].kappa_bar) % (12ULL * n1), q), q);
            for (uint64_t i = 1; i < n1; ++i) {
                inv_eta_pow[s][w][i] = bn128_cc::mulmod64(inv_eta_pow[s][w][i - 1], ie, q);
            }
            if (!fS[s][w].open_file(bn128_cc::stream_slot_path(scratch_dir, "BH", s, w), false, false)) {
                throw std::runtime_error("recompute_fused_184 open failed");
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
                        throw std::runtime_error("recompute_fused_184 read failed");
                    }
                    bn128_cc::unpack_row_50(
                        packed_slice.data(), cur_cols, slabs[s][w].data() + static_cast<size_t>(m * cur_cols));
                }
            }
        }
        std::atomic<uint64_t> next_jj{0};
        std::atomic<bool> abort_flag{false};
        std::mutex found_mu, err_mu;
        std::exception_ptr first_err;
        auto worker = [&]() {
            try {
                std::vector<bn128_cc::GenericDFTPlan::Workspace> ws_n1(t), ws12(t);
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
                            for (uint64_t m = 0; m < n1; ++m) {
                                col_in[m] = slabs[s][w][static_cast<size_t>(m * cur_cols + jj)];
                            }
                            plans[s].dft_n1.apply_ws(col_in.data(), col_out.data(), true, ws_n1[s]);
                            uint64_t* dst = schan_col.data() + (s * 12ULL + w) * n1;
                            for (uint64_t i = 0; i < n1; ++i) {
                                dst[i] = bn128_cc::mulmod64(col_out[i], inv_eta_pow[s][w][i], q);
                            }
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
                            if (hash_fp184_87(crt.reconstruct(col_crt)) == target_h) {
                                std::lock_guard<std::mutex> lk(found_mu);
                                found_js.push_back(
                                    (j0_base + (static_cast<uint64_t>(r0) * kappa_n_orb) % d_ord) % d_ord);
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
            if (!cfg.keep_tmp) ::unlink(bn128_cc::stream_slot_path(scratch_dir, "BH", s, w).c_str());
        }
    }
    return found_js;
}

// ============================================================================
// Full Out-of-Core Resumable Zig-Zag P_inf + Freeze-and-Stream (M0) Driver
// Works across PRESET_BLS12_184_TEST, PRESET_BLS12_184_FULL, & PRESET_BLS12_184_CAND730B!
// ============================================================================
inline SolveResult184 run_streaming_campaign_184(
    const bls12_184::CurveParams& ctx,
    const KummerEigen184& ke,
    const bn128_cc::SplitPreset& preset,
    const std::vector<bn128_cc::PrimeSpec>& primes,
    const bls12_184::Fp12& g_base,
    const bls12_184::Fp12& z_target,
    uint32_t m0,
    uint32_t max_tiles,
    bool resume,
    const bn128_cc::StreamConfig& cfg,
    bool use_fz10 = false)
{
    const std::string tile_dir = cfg.work_dir + (use_fz10 ? "/tiles_fz10" : "/tiles_gcs87");
    const std::string scratch_dir = cfg.work_dir + "/scratch";
    const std::string state_path = cfg.work_dir + "/campaign_state.json";
    if (m0 < 1u) throw std::invalid_argument("run_streaming_campaign_184: m0 must be >= 1");
    if (cfg.num_shards < 1u || cfg.num_shards > (1u << 23)) {
        throw std::invalid_argument("run_streaming_campaign_184: num_shards must be in [1, 2^23]");
    }
    bn128_cc::ensure_dir(cfg.work_dir);
    bn128_cc::ensure_dir(tile_dir);
    bn128_cc::ensure_dir(scratch_dir);

    const uint64_t d_ord = preset.d_ord();
    const bls12_184::Fr omega = fr_omega_for_d(ctx, d_ord);
    const bls12_184::Fr p_mod_r = ctx.frob_p_mod_r;

    SignedComb184 combG, combZ;
    combG.build(ctx, g_base, cfg.comb_bits);
    combZ.build(ctx, z_target, cfg.comb_bits);

    std::vector<bn128_cc::PrimeCorrPlan> plans(primes.size());
    std::vector<uint64_t> qv(primes.size());
    for (size_t s = 0; s < primes.size(); ++s) {
        plans[s].init(primes[s], preset);
        qv[s] = primes[s].q;
    }
    ExplicitCRT184 crt;
    crt.init(ctx, qv, /*absorb_r_m_sq=*/true);

    auto derive_coeff = [&](uint64_t tag, uint32_t idx) -> bls12_184::Fr {
        uint64_t h0 = (tag ^ (static_cast<uint64_t>(idx) * 0x9e3779b97f4a7c15ULL)) + 1ULL;
        uint64_t h1 = h0 ^ 0xd1b54a32d192ed03ULL;
        h0 ^= h0 >> 30; h0 *= 0xbf58476d1ce4e5b9ULL; h0 ^= h0 >> 27; h0 *= 0x94d049bb133111ebULL; h0 ^= h0 >> 31;
        h1 ^= h1 >> 30; h1 *= 0xbf58476d1ce4e5b9ULL; h1 ^= h1 >> 27; h1 *= 0x94d049bb133111ebULL; h1 ^= h1 >> 31;
        const bls12_184::Fr c = bls12_184::fr_mod_r(ctx.r, bls12_184::Fr{{h0, h1}});
        return bls12_184::fr_is_zero(c) ? bls12_184::fr_one_canon() : c;
    };
    auto tile_uv = [&](uint32_t m, uint32_t& u, uint32_t& v) {
        if (m < m0) {
            u = (m + 1u) / 2u;
            v = m / 2u;
        } else {
            u = m0 + (m - m0);
            v = m0 + (m - m0);
        }
    };

    auto compute_target_hash = [&]() -> std::string {
        uint64_t h = 14695981039346656037ULL;
        const char* derive_ver = "bls12_184_cc_derive_v1";
        h = bn128_cc::fnv1a_64(reinterpret_cast<const uint8_t*>(derive_ver), std::strlen(derive_ver), h);
        auto mix_fp = [&](const bls12_184::Fp& v) {
            const bls12_184::Fp s = bls12_184::fp_from_mont(ctx, v);
            h = bn128_cc::fnv1a_64(reinterpret_cast<const uint8_t*>(s.v), sizeof(s.v), h);
        };
        const auto ga = bls12_184::fp12_to_array(g_base);
        const auto za = bls12_184::fp12_to_array(z_target);
        for (const auto& x : ga) mix_fp(x);
        for (const auto& x : za) mix_fp(x);
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
        return std::string(buf);
    };
    const std::string target_hash = compute_target_hash();
    const std::string mode_str = use_fz10 ? "stream-opta-fz10" : "stream-opta-gcs87";

    bn128_cc::CampaignState st{};
    st.mode = mode_str;
    st.preset = preset.name;
    st.m0 = m0;
    st.num_shards = cfg.num_shards;
    st.target_hash = target_hash;
    uint32_t start_m = 0;
    if (resume && bn128_cc::load_campaign_state(state_path, st)) {
        if (st.mode != mode_str || st.preset != preset.name || st.m0 != m0) {
            throw std::runtime_error("run_streaming_campaign_184: checkpoint mismatch (mode/preset/m0)");
        }
        if (st.num_shards != cfg.num_shards) {
            throw std::runtime_error("run_streaming_campaign_184: checkpoint mismatch (num_shards)");
        }
        if (st.target_hash != target_hash) {
            throw std::runtime_error("run_streaming_campaign_184: checkpoint mismatch (target_hash)");
        }
        if (st.solved) {
            SolveResult184 sres{};
            sres.found = true;
            sres.tiles_evaluated = st.tiles_done;
            (void)parse_fr_hex_184(st.secret_a_hex, sres.secret_a);
            if (!cfg.quiet) printf("  [stream-resume] Already solved: a=%s\n", st.secret_a_hex.c_str());
            return sres;
        }
        start_m = st.tiles_done;
        if (st.tile_files.size() < std::min<uint32_t>(start_m, m0)) {
            throw std::runtime_error("run_streaming_campaign_184: checkpoint tile_files truncated");
        }
        if (!cfg.quiet) printf("  [stream-resume] Resuming at tile %u (M0=%u)\n", start_m, m0);
    }

    SolveResult184 res{};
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
        const bls12_184::Fr al = derive_coeff(0xA11CE001ULL, u);
        const bls12_184::Fr be = derive_coeff(0xB0B00002ULL, v);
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
                for (size_t s = 0; s < t; ++s) {
                    for (uint32_t w = 0; w < 12u; ++w) {
                        ::unlink(bn128_cc::stream_slot_path(dir, "AH", s, w).c_str());
                    }
                }
            }
        } ah_guard{scratch_dir, plans.size(), !cfg.keep_tmp};

        const auto t0 = std::chrono::steady_clock::now();
        bn128_cc::global_io_stats().reset();
        stream_eval_fused_tile_all_primes_184(
            ctx, ke, combG, combZ, plans, omega, al, be, scratch_dir, cfg,
            reuse_a_hat, keep_a_hat);
        ah_cache_valid = keep_a_hat;
        const Phase4Result184 p4 = stream_phase4_fused_idft_crt_184(
            ctx, plans, crt, g_base, z_target, omega,
            al, be, m, compare_count, scratch_dir, tile_dir, cfg, persist_tile, use_fz10);
        const double io_mb = static_cast<double>(bn128_cc::global_io_stats().total_bytes()) / 1e6;
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        ++res.tiles_evaluated;

        if (p4.hit_zero_sentinel) {
            res.found = true;
            res.secret_a = p4.secret_a;
            res.hit_zero_sentinel = true;
            st.solved = true;
            st.tiles_done = m + 1u;
            st.secret_a_hex = fr_to_hex_184(p4.secret_a);
            if (!bn128_cc::save_campaign_state(state_path, st)) {
                throw std::runtime_error("run_streaming_campaign_184: failed to save checkpoint");
            }
            return res;
        }

        if (use_fz10) {
            for (const auto& hit : p4.fz10_hits) {
                if (hit.hit_tile == m && hit.j1 == hit.j2) continue;
                uint32_t u1 = 0, v1 = 0;
                tile_uv(hit.hit_tile, u1, v1);
                const bls12_184::Fr al1 = derive_coeff(0xA11CE001ULL, u1);
                const bls12_184::Fr be1 = derive_coeff(0xB0B00002ULL, v1);
                ++res.bsgs_checks;
                const BSGSResult184 br = run_comb_frob_bsgs184(
                    ctx, combG, combZ, g_base, z_target, omega, d_ord, p_mod_r,
                    al1, be1, hit.j1, al, be, hit.j2);
                if (br.found) {
                    res.found = true;
                    res.secret_a = br.secret_a;
                    st.solved = true;
                    st.tiles_done = m + 1u;
                    st.secret_a_hex = fr_to_hex_184(br.secret_a);
                    if (!bn128_cc::save_campaign_state(state_path, st)) {
                        throw std::runtime_error("run_streaming_campaign_184: failed to save checkpoint");
                    }
                    return res;
                }
                ++res.false_positives;
            }
        } else {
            if (!p4.hits.empty()) {
                ah_cache_valid = false;
                if (keep_a_hat) {
                    for (size_t s = 0; s < plans.size(); ++s) {
                        for (uint32_t w = 0; w < 12u; ++w) {
                            ::unlink(bn128_cc::stream_slot_path(scratch_dir, "AH", s, w).c_str());
                        }
                    }
                    ah_guard.active = false;
                }
            }
            for (const bn128_cc::StreamHit& hit : p4.hits) {
                uint32_t u1 = 0, v1 = 0;
                tile_uv(hit.hit_tile, u1, v1);
                const bls12_184::Fr al1 = derive_coeff(0xA11CE001ULL, u1);
                const bls12_184::Fr be1 = derive_coeff(0xB0B00002ULL, v1);
                const auto j1s = stream_find_indices_for_hash_fused_184(
                    ctx, ke, combG, combZ, plans, crt, omega, al1, be1, hit.hash, scratch_dir, cfg);
                const auto j2s = (hit.hit_tile == m)
                    ? j1s
                    : stream_find_indices_for_hash_fused_184(
                          ctx, ke, combG, combZ, plans, crt, omega, al, be, hit.hash, scratch_dir, cfg);
                for (uint64_t j1 : j1s) {
                    for (uint64_t j2 : j2s) {
                        if (hit.hit_tile == m && j1 == j2) continue;
                        ++res.bsgs_checks;
                        const BSGSResult184 br = run_comb_frob_bsgs184(
                            ctx, combG, combZ, g_base, z_target, omega, d_ord, p_mod_r,
                            al1, be1, j1, al, be, j2);
                        if (br.found) {
                            res.found = true;
                            res.secret_a = br.secret_a;
                            st.solved = true;
                            st.tiles_done = m + 1u;
                            st.secret_a_hex = fr_to_hex_184(br.secret_a);
                            if (!bn128_cc::save_campaign_state(state_path, st)) {
                                throw std::runtime_error("run_streaming_campaign_184: failed to save checkpoint");
                            }
                            return res;
                        }
                        ++res.false_positives;
                    }
                }
            }
        }

        if (persist_tile) {
            st.tile_files.push_back(bn128_cc::gcs_tile_subdir(tile_dir, m));
        }
        st.tiles_done = m + 1u;
        if (!bn128_cc::save_campaign_state(state_path, st)) {
            throw std::runtime_error("run_streaming_campaign_184: failed to save checkpoint");
        }
        ah_guard.active = false;
        if (!cfg.quiet) {
            const size_t nhits = use_fz10 ? p4.fz10_hits.size() : p4.hits.size();
            printf("  [stream tile %u] u=%u v=%u %.2fs (io=%.1f MB, %.2f b/e, hits=%zu, %s) -> checkpoint saved\n",
                   m, u, v, sec, io_mb, p4.avg_bits_per_entry, nhits,
                   persist_tile ? "frozen" : "streamed");
        }
    }
    return res;
}

// Optional target loader for real ecdlp.live bls12-184 challenge:
// Parses two hex F_{p^12} elements (12 x 184-bit hex Fp limbs each) from a file.
inline bool load_fp12_target_file_184(
    const std::string& path,
    const bls12_184::CurveParams& ctx,
    bls12_184::Fp12& g_out,
    bls12_184::Fp12& z_out)
{
    std::ifstream is(path);
    if (!is) return false;
    std::vector<bls12_184::Fp> vals;
    std::string tok;
    while (is >> tok) {
        const size_t cpos = tok.find('#');
        if (cpos != std::string::npos) {
            if (cpos > 0) {
                const std::string head = tok.substr(0, cpos);
                bls12_184::Fp u{};
                if (!parse_fp184_hex(head, u) || !bls12_184::fp_lt(u, ctx.p)) return false;
                vals.push_back(bls12_184::fp_to_mont(ctx, u));
            }
            std::string rest;
            std::getline(is, rest);
            continue;
        }
        bls12_184::Fp u{};
        if (!parse_fp184_hex(tok, u) || !bls12_184::fp_lt(u, ctx.p)) return false;
        vals.push_back(bls12_184::fp_to_mont(ctx, u));
    }
    if (vals.size() != 24u) return false;
    auto build_fp12 = [&](size_t off) -> bls12_184::Fp12 {
        return bls12_184::Fp12{
            bls12_184::Fp6{
                bls12_184::Fp2{vals[off + 0], vals[off + 1]},
                bls12_184::Fp2{vals[off + 2], vals[off + 3]},
                bls12_184::Fp2{vals[off + 4], vals[off + 5]}},
            bls12_184::Fp6{
                bls12_184::Fp2{vals[off + 6], vals[off + 7]},
                bls12_184::Fp2{vals[off + 8], vals[off + 9]},
                bls12_184::Fp2{vals[off + 10], vals[off + 11]}}};
    };
    g_out = build_fp12(0);
    z_out = build_fp12(12);
    if (bls12_184::fp12_is_one(ctx, g_out)) return false;
    if (!bls12_184::fp12_is_one(ctx, bls12_184::fp12_pow_fr(ctx, g_out, ctx.r))) return false;
    if (!bls12_184::fp12_is_one(ctx, bls12_184::fp12_pow_fr(ctx, z_out, ctx.r))) return false;
    return true;
}

} // namespace bls12_184_cc
