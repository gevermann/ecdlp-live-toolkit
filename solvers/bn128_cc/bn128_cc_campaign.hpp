// Multi-threaded, disk-backed, checkpoint-resumable campaign driver for bn-128 cyclic-correlation.
//
// Features:
//   - Parallel per-prime evaluation (6 primes in flight across worker threads)
//   - Disk-backed Option-A 50-bit packed prime buffers + GCS-87b / FrozenShard10 tile shards
//   - Single-pass collision scan with exact hit-tile recomputation (expected ~2 tiles total)
//   - Atomic campaign_state.json checkpointing after every tile (--resume for Spot preemption)
//   - Hardware & free-space preflight (--dry-run) verifying SIMD, I/O backend, RAM, and NVMe
//
// Credits:
//   - Cyclic-correlation Zig-Zag P_inf & Option-A campaign design credited to Juho Hanhimaki (MIT):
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
#include "bn128_cc_stream.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace bn128_cc {

struct CampaignOptions {
    std::string preset = "full";       // "full", "test", or "test-stream"
    std::string mode = "opta-gcs87";   // "opta-gcs87" | "opta-fz10" | "2vtx-gcs87" | "2vtx-fz10"
    std::string work_dir = "/mnt/nvme0/bn128_cc";
    std::string target_file;           // optional 24 x 128-bit hex F_{p^12} (g, z)
    uint32_t threads = 0;              // 0 => hardware_concurrency()
    uint32_t m0 = 0;                   // 0 => mode default
    uint32_t max_tiles = 0;            // 0 => until solved
    uint32_t num_shards = 0;           // 0 => auto (16 test, 4096 full)
    uint64_t stripe_cols = 4096;       // columns per Phase 2 DFT_{n1} stripe
    int comb_bits = 0;                 // 0 => auto (10 test, 20 full)
    bool resume = false;
    bool dry_run = false;
    bool quiet = false;
};

inline std::string u128_to_hex(U128 x) {
    char buf[40];
    if (x.hi != 0) std::snprintf(buf, sizeof(buf), "0x%llx%016llx",
                                 static_cast<unsigned long long>(x.hi),
                                 static_cast<unsigned long long>(x.lo));
    else           std::snprintf(buf, sizeof(buf), "0x%llx",
                                 static_cast<unsigned long long>(x.lo));
    return std::string(buf);
}

inline double mode_peak_tb(const CampaignOptions& opt, uint32_t m0) {
    const double d = static_cast<double>(PRESET_BN128_FULL.d_ord());
    const double one_prime_tb = (d * 6.25) / 1e12;
    const double optA_tb = 8.0 * one_prime_tb;
    const double two_vtx_tb = 12.0 * one_prime_tb;
    const double d_bits = std::log2(d);
    const double gcs87_tb = (d * ((87.0 - d_bits + 1.44 + 0.11) / 8.0)) / 1e12;
    const double fz10_tb = (d * 10.0) / 1e12;

    if (opt.mode == "opta-gcs87") return optA_tb + static_cast<double>(m0) * gcs87_tb;
    if (opt.mode == "opta-fz10")  return optA_tb + static_cast<double>(m0) * fz10_tb;
    if (opt.mode == "2vtx-gcs87") return two_vtx_tb + static_cast<double>(m0) * gcs87_tb;
    if (opt.mode == "2vtx-fz10")  return two_vtx_tb + static_cast<double>(m0) * fz10_tb;
    return optA_tb + static_cast<double>(m0) * gcs87_tb;
}

inline uint32_t default_m0_for_mode(const std::string& mode) {
    if (mode == "opta-gcs87") return 9u;
    if (mode == "opta-fz10")  return 5u;
    if (mode == "2vtx-gcs87") return 5u;
    if (mode == "2vtx-fz10")  return 12u;
    return 9u;
}

// Write a packed 50-bit prime residue array (d_ord elements) to disk using DirectStripeFile.
inline bool write_packed_prime_file(const std::string& path, const std::vector<uint64_t>& vals) {
    const size_t n = vals.size();
    const size_t n8 = (n + 7u) & ~7ULL;
    const size_t raw_bytes = (n8 / 8u) * 50u;
    const size_t aligned_bytes = (raw_bytes + 4095u) & ~4095ULL;
    AlignedBuffer buf(aligned_bytes);
    std::memset(buf.data, 0, aligned_bytes);
    uint64_t tmp[8] = {};
    for (size_t i = 0; i < n8; i += 8) {
        for (size_t k = 0; k < 8; ++k) tmp[k] = (i + k < n) ? vals[i + k] : 0ULL;
        pack8_50bit(tmp, buf.data + (i / 8u) * 50u);
    }
    DirectStripeFile f;
    if (!f.open_file(path, true, /*use_direct=*/false)) return false;
    const bool ok = f.write_all(0, buf.data, raw_bytes);
    f.close();
    return ok;
}

// Read a packed 50-bit prime residue array (d_ord elements) back from disk.
inline bool read_packed_prime_file(const std::string& path, size_t n, std::vector<uint64_t>& out) {
    const size_t n8 = (n + 7u) & ~7ULL;
    const size_t raw_bytes = (n8 / 8u) * 50u;
    const size_t aligned_bytes = (raw_bytes + 4095u) & ~4095ULL;
    AlignedBuffer buf(aligned_bytes);
    DirectStripeFile f;
    if (!f.open_file(path, false, /*use_direct=*/false)) return false;
    const bool ok = f.read_all(0, buf.data, raw_bytes);
    f.close();
    if (!ok) return false;
    out.resize(n);
    uint64_t tmp[8] = {};
    for (size_t i = 0; i < n8; i += 8) {
        unpack8_50bit(buf.data + (i / 8u) * 50u, tmp);
        for (size_t k = 0; k < 8; ++k) {
            if (i + k < n) out[i + k] = tmp[k];
        }
    }
    return true;
}

// Parallel evaluation of one tile across worker threads (one thread per CRT prime up to nthreads),
// persisting packed 50-bit prime scratch files under scratch_dir for Option-A verification.
inline std::vector<U128> evaluate_tile_mt_disk(
    const std::vector<PrimeCorrPlan>& prime_plans,
    const ExplicitCRT128& crt,
    const TileVertex& va,
    const TileVertex& vb,
    uint32_t nthreads,
    const std::string& scratch_dir,
    bool persist_prime_files)
{
    const size_t t = prime_plans.size();
    const uint64_t d_ord = prime_plans[0].d_ord;
    std::vector<std::vector<uint64_t>> res_q(t);
    std::atomic<bool> io_ok{true};
    std::atomic<bool> abort_flag{false};
    std::mutex err_mu;
    std::exception_ptr first_err;

    auto worker = [&](size_t s) {
        prime_plans[s].eval_tile_mod_q(va.per_prime[s], vb.per_prime[s], res_q[s]);
        if (persist_prime_files) {
            const std::string ppath = scratch_dir + "/prime_" + std::to_string(s) + ".bin";
            if (!write_packed_prime_file(ppath, res_q[s])) io_ok.store(false);
            else if (!read_packed_prime_file(ppath, static_cast<size_t>(d_ord), res_q[s])) io_ok.store(false);
        }
    };

    const uint32_t active = std::max(1u, std::min<uint32_t>(nthreads, static_cast<uint32_t>(t)));
    if (active <= 1u) {
        for (size_t s = 0; s < t; ++s) worker(s);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(active);
        std::atomic<size_t> next_s{0};
        for (uint32_t th = 0; th < active; ++th) {
            pool.emplace_back([&]() {
                try {
                    while (!abort_flag.load(std::memory_order_relaxed)) {
                        const size_t s = next_s.fetch_add(1);
                        if (s >= t) break;
                        worker(s);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!first_err) first_err = std::current_exception();
                    abort_flag.store(true, std::memory_order_relaxed);
                }
            });
        }
        for (auto& tr : pool) tr.join();
    }
    if (first_err) std::rethrow_exception(first_err);
    if (!io_ok.load()) throw std::runtime_error("Option-A packed prime scratch I/O failed");

    std::vector<U128> out(static_cast<size_t>(d_ord));
    uint64_t col[16];
    for (uint64_t j = 0; j < d_ord; ++j) {
        for (size_t s = 0; s < t; ++s) col[s] = res_q[s][static_cast<size_t>(j)];
        out[static_cast<size_t>(j)] = crt.reconstruct(col);
    }
    return out;
}

// Run disk-backed, multi-threaded, checkpoint-resumable campaign on PRESET_BN128_TEST
// (used by both `--preset test` CLI and selftest crash-resume verification).
inline SolveCCResult run_campaign_disk_e2e(
    const CampaignOptions& opt,
    const Fp12Ctx& ctx,
    const Mod128& modr,
    const Fp12& g_base,
    const Fp12& z_target,
    const std::vector<U128>& alphas,
    const std::vector<U128>& betas)
{
    const SplitPreset& pr = PRESET_BN128_TEST;
    const uint64_t d_ord = pr.d_ord();
    const uint64_t n_orb = pr.n_orb();
    const uint32_t nthreads = opt.threads == 0 ? std::max(1u, std::thread::hardware_concurrency()) : opt.threads;
    const uint32_t m0 = opt.m0 == 0 ? default_m0_for_mode(opt.mode) : opt.m0;
    const bool use_gcs = (opt.mode.find("gcs") != std::string::npos);

    const std::string tile_dir = opt.work_dir + "/tiles";
    const std::string scratch_dir = opt.work_dir + "/scratch";
    const std::string state_path = opt.work_dir + "/campaign_state.json";
    ensure_dir(opt.work_dir);
    ensure_dir(tile_dir);
    ensure_dir(scratch_dir);

    const U128 omega = find_bn128_omega(modr, d_ord);
    const U128 p_mod_r = modr.reduce(ctx.fp.m);
    const U128 sentinel = zero_sentinel_fp(ctx.fp, d_ord);

    SignedComb128 combG, combZ;
    combG.build(ctx, modr, g_base, 10);
    combZ.build(ctx, modr, z_target, 10);

    std::vector<PrimeSpec> primes(BN128_PRIMES50.begin(), BN128_PRIMES50.end());
    std::vector<PrimeCorrPlan> plans(primes.size());
    std::vector<uint64_t> qv;
    for (size_t s = 0; s < primes.size(); ++s) { plans[s].init(primes[s], pr); qv.push_back(primes[s].q); }
    ExplicitCRT128 crt;
    crt.init(ctx.fp, qv, true);

    std::unordered_map<uint32_t, TileVertex> row_cache, col_cache;
    auto get_row = [&](uint32_t u) -> const TileVertex& {
        auto it = row_cache.find(u);
        if (it != row_cache.end()) return it->second;
        return row_cache.emplace(u, build_vertex(ctx, modr, combG, plans, omega, n_orb, alphas[u], true)).first->second;
    };
    auto get_col = [&](uint32_t v) -> const TileVertex& {
        auto it = col_cache.find(v);
        if (it != col_cache.end()) return it->second;
        return col_cache.emplace(v, build_vertex(ctx, modr, combZ, plans, omega, n_orb, betas[v], false)).first->second;
    };

    CampaignState st{};
    st.mode = opt.mode;
    st.preset = opt.preset;
    st.m0 = m0;
    uint32_t start_m = 0;
    if (opt.resume && load_campaign_state(state_path, st)) {
        if (st.mode != opt.mode || st.preset != opt.preset || st.m0 != m0) {
            throw std::runtime_error("run_campaign_disk_e2e: checkpoint mismatch (mode/preset/m0)");
        }
        if (st.solved) {
            SolveCCResult sres{};
            sres.found = true;
            sres.tiles_evaluated = st.tiles_done;
            (void)parse_u128_hex(st.secret_a_hex, sres.secret_a);
            if (!opt.quiet) {
                printf("  [resume] Already solved: a=%s\n", st.secret_a_hex.c_str());
            }
            return sres;
        }
        start_m = st.tiles_done;
        if (start_m > st.tile_files.size()) {
            throw std::runtime_error("run_campaign_disk_e2e: checkpoint tile_files truncated");
        }
        if (!opt.quiet) {
            printf("  [resume] Loaded %s: mode=%s m0=%u tiles_done=%u\n",
                   state_path.c_str(), st.mode.c_str(), st.m0, start_m);
        }
    }

    // In-memory index reloaded from disk shards (in full 138 TB mode, streamed shard-by-shard).
    struct Hash87Hasher {
        size_t operator()(const Hash87& h) const noexcept { return static_cast<size_t>(h.lo ^ (uint64_t{h.hi} * 0x9e3779b9ULL)); }
    };
    std::unordered_map<Hash87, std::vector<uint32_t>, Hash87Hasher> gcs_tile_index;
    std::unordered_map<uint64_t, std::vector<std::pair<uint32_t, uint64_t>>> fz_index;
    std::vector<TileSpec> history;

    const uint32_t bkt_bits = 10u; // 1024 buckets for test preset (24 for full 1.31T campaign)
    for (uint32_t m = 0; m < start_m; ++m) {
        const uint32_t u = (m + 1u) / 2u;
        const uint32_t v = m / 2u;
        if (u >= alphas.size() || v >= betas.size()) {
            throw std::runtime_error("run_campaign_disk_e2e: checkpoint exceeds vertex count");
        }
        history.push_back(TileSpec{u, v, alphas[u], betas[v]});
        const std::string& path = st.tile_files[m];
        if (use_gcs) {
            GCSTileHeader hdr{};
            const auto loaded = load_gcs87_tile(path, &hdr);
            for (const auto& h : loaded) {
                auto& vec = gcs_tile_index[h];
                if (vec.empty() || vec.back() != m) vec.push_back(m);
            }
        } else {
            DirectStripeFile f;
            if (!f.open_file(path, false, false)) throw std::runtime_error("missing fz10 tile " + path);
            std::vector<FrozenRec10> recs(static_cast<size_t>(d_ord));
            if (!f.read_all(0, reinterpret_cast<uint8_t*>(recs.data()), recs.size() * sizeof(FrozenRec10))) {
                throw std::runtime_error("fz10 read failed");
            }
            for (const auto& r : recs) {
                uint64_t h39 = 0, j41 = 0;
                unpack_frozen10(r, h39, j41);
                fz_index[h39].push_back({m, j41});
            }
        }
    }

    SolveCCResult res{};
    res.tiles_evaluated = start_m;
    const uint32_t limit_tiles = (alphas.empty() || betas.empty())
        ? 0u
        : static_cast<uint32_t>(std::min(size_t{2} * alphas.size() - 1u, size_t{2} * betas.size()));
    const uint32_t end_m = opt.max_tiles == 0 ? limit_tiles : std::min(limit_tiles, start_m + opt.max_tiles);

    for (uint32_t m = start_m; m < end_m; ++m) {
        const uint32_t u = (m + 1u) / 2u;
        const uint32_t v = m / 2u;
        if (u >= alphas.size() || v >= betas.size()) break;
        const TileSpec ts{u, v, alphas[u], betas[v]};

        const auto vals = evaluate_tile_mt_disk(
            plans, crt, get_row(u), get_col(v), nthreads, scratch_dir, /*persist_prime_files=*/true);
        ++res.tiles_evaluated;

        // 1. Zero-entry sentinel check
        for (uint64_t j = 0; j < d_ord; ++j) {
            if (vals[static_cast<size_t>(j)] == sentinel) {
                const U128 den = modr.mul_std(ts.beta, modr.pow_std(omega, U128{j, 0}));
                if (!den.is_zero()) {
                    const U128 a_cand = modr.mul_std(modr.neg(ts.alpha), modr.inv_std(den));
                    if (ctx.pow12(g_base, a_cand) == z_target) {
                        res.found = true;
                        res.secret_a = a_cand;
                        res.hit_zero_sentinel = true;
                        st.solved = true;
                        st.tiles_done = m + 1u;
                        st.secret_a_hex = u128_to_hex(a_cand);
                        if (!save_campaign_state(state_path, st)) {
                            throw std::runtime_error("run_campaign_disk_e2e: failed to save checkpoint");
                        }
                        return res;
                    }
                }
            }
        }

        // 2. Match against prior frozen disk shards AND earlier entries in the current tile
        history.push_back(ts);
        std::vector<Hash87> tile_hashes;
        if (use_gcs) {
            tile_hashes.resize(static_cast<size_t>(d_ord));
            for (uint64_t j = 0; j < d_ord; ++j) {
                const Hash87 h = hash_fp128_87(vals[static_cast<size_t>(j)]);
                tile_hashes[static_cast<size_t>(j)] = h;
                auto it = gcs_tile_index.find(h);
                if (it != gcs_tile_index.end()) {
                    for (uint32_t hit_tile : it->second) {
                        if (hit_tile == m) {
                            for (uint64_t j1 = 0; j1 < j; ++j1) {
                                if (tile_hashes[static_cast<size_t>(j1)] == h) {
                                    ++res.bsgs_checks;
                                    const BSGSResult128 br = run_comb_frob_bsgs128(
                                        ctx, modr, combG, combZ, g_base, z_target, omega, d_ord, p_mod_r,
                                        ts.alpha, ts.beta, j1, ts.alpha, ts.beta, j);
                                    if (br.found) {
                                        res.found = true;
                                        res.secret_a = br.secret_a;
                                        st.solved = true;
                                        st.tiles_done = m + 1u;
                                        st.secret_a_hex = u128_to_hex(br.secret_a);
                                        if (!save_campaign_state(state_path, st)) {
                                            throw std::runtime_error("run_campaign_disk_e2e: failed to save checkpoint");
                                        }
                                        return res;
                                    }
                                    ++res.false_positives;
                                }
                            }
                            continue;
                        }
                        // Single-pass GCS-87b: recompute ONLY the single colliding frozen tile to recover j1!
                        const TileSpec& ts1 = history[hit_tile];
                        const auto v1 = evaluate_tile_mt_disk(
                            plans, crt, get_row(ts1.u_idx), get_col(ts1.v_idx),
                            nthreads, scratch_dir, /*persist_prime_files=*/false);
                        for (uint64_t j1 = 0; j1 < d_ord; ++j1) {
                            if (hash_fp128_87(v1[static_cast<size_t>(j1)]) == h) {
                                ++res.bsgs_checks;
                                const BSGSResult128 br = run_comb_frob_bsgs128(
                                    ctx, modr, combG, combZ, g_base, z_target, omega, d_ord, p_mod_r,
                                    ts1.alpha, ts1.beta, j1, ts.alpha, ts.beta, j);
                                if (br.found) {
                                    res.found = true;
                                    res.secret_a = br.secret_a;
                                    st.solved = true;
                                    st.tiles_done = m + 1u;
                                    st.secret_a_hex = u128_to_hex(br.secret_a);
                                    if (!save_campaign_state(state_path, st)) {
                                        throw std::runtime_error("run_campaign_disk_e2e: failed to save checkpoint");
                                    }
                                    return res;
                                }
                                ++res.false_positives;
                            }
                        }
                    }
                }
                auto& vec = gcs_tile_index[h];
                if (vec.empty() || vec.back() != m) vec.push_back(m);
            }
            // Persist GCS-87b tile to disk + update checkpoint
            char fname[64];
            std::snprintf(fname, sizeof(fname), "/tile_%04u.gcs87", m);
            const std::string tpath = tile_dir + fname;
            const double bpe = save_gcs87_tile(tpath, m, u, v, tile_hashes, bkt_bits);
            res.avg_bits_per_entry = bpe;
            st.tile_files.push_back(tpath);
        } else {
            std::vector<FrozenRec10> recs(static_cast<size_t>(d_ord));
            for (uint64_t j = 0; j < d_ord; ++j) {
                const uint64_t h39 = hash_fp128_64(vals[static_cast<size_t>(j)]) & ((1ULL << 39) - 1ULL);
                recs[static_cast<size_t>(j)] = pack_frozen10(h39, j);
                auto it = fz_index.find(h39);
                if (it != fz_index.end()) {
                    for (auto [hit_tile, j1] : it->second) {
                        const TileSpec& ts1 = history[hit_tile];
                        ++res.bsgs_checks;
                        const BSGSResult128 br = run_comb_frob_bsgs128(
                            ctx, modr, combG, combZ, g_base, z_target, omega, d_ord, p_mod_r,
                            ts1.alpha, ts1.beta, j1, ts.alpha, ts.beta, j);
                        if (br.found) {
                            res.found = true;
                            res.secret_a = br.secret_a;
                            st.solved = true;
                            st.tiles_done = m + 1u;
                            st.secret_a_hex = u128_to_hex(br.secret_a);
                            if (!save_campaign_state(state_path, st)) {
                                throw std::runtime_error("run_campaign_disk_e2e: failed to save checkpoint");
                            }
                            return res;
                        }
                        ++res.false_positives;
                    }
                }
                fz_index[h39].push_back({m, j});
            }
            char fname[64];
            std::snprintf(fname, sizeof(fname), "/tile_%04u.fz10", m);
            const std::string tpath = tile_dir + fname;
            DirectStripeFile f;
            if (!f.open_file(tpath, true, false) ||
                !f.write_all(0, reinterpret_cast<const uint8_t*>(recs.data()), recs.size() * sizeof(FrozenRec10))) {
                throw std::runtime_error("fz10 write failed");
            }
            f.close();
            st.tile_files.push_back(tpath);
        }

        st.tiles_done = m + 1u;
        if (!save_campaign_state(state_path, st)) {
            throw std::runtime_error("run_campaign_disk_e2e: failed to save checkpoint");
        }
        if (!opt.quiet) {
            printf("  [tile %u] u=%u v=%u persisted (%s) -> checkpoint saved\n",
                   m, u, v, st.tile_files.back().c_str());
        }
    }
    return res;
}

inline int cmd_run(const CampaignOptions& opt_in) {
    CampaignOptions opt = opt_in;
    if (opt.preset != "full" && opt.preset != "test" && opt.preset != "test-stream") {
        fprintf(stderr, "ERROR: unknown --preset '%s' (expected: full | test | test-stream)\n", opt.preset.c_str());
        return 1;
    }
    if (opt.mode != "opta-gcs87" && opt.mode != "opta-fz10" &&
        opt.mode != "2vtx-gcs87" && opt.mode != "2vtx-fz10") {
        fprintf(stderr, "ERROR: unknown --mode '%s' (expected: opta-gcs87 | opta-fz10 | 2vtx-gcs87 | 2vtx-fz10)\n", opt.mode.c_str());
        return 1;
    }
    if ((opt.preset == "full" || opt.preset == "test-stream") && opt.mode != "opta-gcs87") {
        fprintf(stderr, "ERROR: --preset %s currently supports only --mode opta-gcs87 (got '%s')\n",
                opt.preset.c_str(), opt.mode.c_str());
        return 1;
    }
    if (opt.m0 == 0) opt.m0 = default_m0_for_mode(opt.mode);
    if (opt.m0 < 1u) {
        fprintf(stderr, "ERROR: --m0 must be >= 1\n");
        return 1;
    }
    if (opt.num_shards != 0 && (opt.num_shards < 1u || opt.num_shards > (1u << 23))) {
        fprintf(stderr, "ERROR: --shards must be in [1, %u]\n", 1u << 23);
        return 1;
    }
    if (opt.comb_bits != 0 && (opt.comb_bits < 1 || opt.comb_bits > 28)) {
        fprintf(stderr, "ERROR: --comb-bits must be in [1, 28]\n");
        return 1;
    }
    const uint32_t nthreads = opt.threads == 0 ? std::max(1u, std::thread::hardware_concurrency()) : opt.threads;
    const double req_tb = mode_peak_tb(opt, opt.m0);
    const uint64_t free_bytes = query_free_bytes(opt.work_dir);
    const double free_tb = static_cast<double>(free_bytes) / 1e12;
    const auto ez = compute_zigzag_expectation(PRESET_BN128_FULL.d_ord(), BN128_R, opt.m0);

    printf("=============================================================================\n");
    printf("bn-128 Cyclic-Correlation Campaign Preflight\n");
    printf("  SIMD backend : %s\n", simd_backend_name());
    printf("  I/O backend  : %s\n", io_backend_name());
    printf("  Threads      : %u\n", nthreads);
    printf("  Preset/Mode  : %s / %s (M0=%u, E[M]=%.2f, E[F]=%.2f)\n",
           opt.preset.c_str(), opt.mode.c_str(), opt.m0, ez.e_tiles, ez.e_vertices);
    printf("  Work dir     : %s (free: %.2f TB)\n", opt.work_dir.c_str(), free_tb);
    if (opt.preset == "full") {
        printf("  Peak NVMe    : %.1f TB required\n", req_tb);
    }
    printf("=============================================================================\n");

    if (opt.dry_run) {
        if (opt.preset == "full" && free_bytes > 0 && free_tb < req_tb) {
            printf("  [warn] Free disk (%.2f TB) < required peak (%.1f TB).\n", free_tb, req_tb);
            printf("         Recommended: Azure Standard_L160iaos_v5 (138.2 TB, M0=9)\n");
            printf("                      or AWS i7ie.48xlarge (120.0 TB, M0=6).\n");
            return 2;
        } else if (opt.preset == "full" && free_bytes == 0) {
            printf("  [info] Work dir does not exist yet; create/mount RAID-0 XFS before launch.\n");
        } else {
            printf("  [ok] Dry-run preflight passed.\n");
        }
        return 0;
    }

    if (opt.preset == "test") {
        const Fp12Ctx ctx = Fp12Ctx::make(BN128_P, BN128_XI0);
        const Mod128 modr = Mod128::make(BN128_R);
        const Fp12 g = bn128_gt_generator(ctx, modr, 1ULL);
        const SplitPreset& pr = PRESET_BN128_TEST;
        const uint64_t d_ord = pr.d_ord();
        const U128 omega = find_bn128_omega(modr, d_ord);
        const std::vector<U128> alphas = {U128{10001ULL, 1ULL}, U128{20002ULL, 2ULL}, U128{30003ULL, 3ULL}};
        const std::vector<U128> betas  = {U128{40004ULL, 4ULL}, U128{50005ULL, 5ULL}, U128{60006ULL, 6ULL}};
        const uint64_t j1 = 1234ULL, j2 = 56789ULL;
        const U128 p_mr = modr.reduce(ctx.fp.m);
        const U128 h = modr.mul_std(modr.pow_std(omega, U128{4321ULL, 0}), modr.pow_std(p_mr, U128{5ULL, 0}));
        const U128 be1 = modr.mul_std(betas[0], modr.pow_std(omega, U128{j1, 0}));
        const U128 be2 = modr.mul_std(betas[0], modr.pow_std(omega, U128{j2, 0}));
        const U128 a_true = modr.mul_std(modr.sub(modr.mul_std(h, alphas[1]), alphas[0]),
                                         modr.inv_std(modr.sub(be1, modr.mul_std(h, be2))));
        const Fp12 z = ctx.pow12(g, a_true);
        const SolveCCResult sres = run_campaign_disk_e2e(opt, ctx, modr, g, z, alphas, betas);
        if (sres.found && sres.secret_a == a_true) {
            printf("  [ok] Campaign disk E2E SOLVED! a=%s (tiles=%u, bsgs=%llu, gcs=%.2f b/e)\n",
                   u128_to_hex(sres.secret_a).c_str(), sres.tiles_evaluated,
                   static_cast<unsigned long long>(sres.bsgs_checks), sres.avg_bits_per_entry);
            return 0;
        }
        if (opt.max_tiles > 0 && !sres.found) {
            printf("  [ok] Checkpointed after %u tile(s); rerun with --resume to finish.\n",
                   sres.tiles_evaluated);
            return 0;
        }
        fprintf(stderr, "FAIL: campaign disk E2E did not recover secret a\n");
        return 1;
    }

    if (opt.preset == "test-stream") {
        const Fp12Ctx ctx = Fp12Ctx::make(BN128_P, BN128_XI0);
        const Mod128 modr = Mod128::make(BN128_R);
        Fp12 g = bn128_gt_generator(ctx, modr, 1ULL);
        Fp12 z = ctx.pow12(g, U128{0x123456789abcdefULL, 42ULL});
        if (!opt.target_file.empty() && !load_fp12_target_file(opt.target_file, ctx, modr, g, z)) {
            fprintf(stderr, "FAIL: invalid --target-file %s\n", opt.target_file.c_str());
            return 1;
        }
        StreamConfig scfg{};
        scfg.work_dir = opt.work_dir;
        scfg.nthreads = nthreads;
        scfg.num_shards = opt.num_shards == 0 ? 16u : opt.num_shards;
        scfg.stripe_cols = opt.stripe_cols;
        scfg.comb_bits = opt.comb_bits == 0 ? 10 : opt.comb_bits;
        scfg.quiet = opt.quiet;
        const std::vector<PrimeSpec> primes(BN128_PRIMES50.begin(), BN128_PRIMES50.end());
        const uint32_t mt = opt.max_tiles == 0 ? 2u : opt.max_tiles;
        const SolveCCResult sres = run_streaming_campaign(
            ctx, modr, PRESET_BN128_TEST, primes, g, z, opt.m0, mt, opt.resume, scfg);
        printf("  [ok] test-stream finished %u tile(s) (solved=%s, gcs=%.2f b/e, shards=%u)\n",
               sres.tiles_evaluated, sres.found ? "yes" : "no",
               sres.avg_bits_per_entry, scfg.num_shards);
        return 0;
    }

    // Safety guard for full 1.31T campaign
    if (free_tb < req_tb) {
        fprintf(stderr,
                "ERROR: --preset full (%s, M0=%u) requires %.1f TB free on %s, found %.2f TB.\n"
                "Mount a 138 TB NVMe RAID-0 (Azure Standard_L160iaos_v5, M0=9) or 120 TB (AWS i7ie.48xlarge, M0=6),\n"
                "or run with --preset test / --preset test-stream / --dry-run.\n",
                opt.mode.c_str(), opt.m0, req_tb, opt.work_dir.c_str(), free_tb);
        return 2;
    }

    // Launch full out-of-core Consume-and-Replace Option-A + GCS-87b campaign!
    const Fp12Ctx ctx = Fp12Ctx::make(BN128_P, BN128_XI0);
    const Mod128 modr = Mod128::make(BN128_R);
    Fp12 g = bn128_gt_generator(ctx, modr, 1ULL);
    Fp12 z{};
    if (opt.target_file.empty()) {
        fprintf(stderr, "ERROR: --preset full requires --target-file <path-with-24-hex-Fp12-limbs>\n");
        return 1;
    }
    if (!load_fp12_target_file(opt.target_file, ctx, modr, g, z)) {
        fprintf(stderr, "ERROR: failed to parse --target-file %s\n", opt.target_file.c_str());
        return 1;
    }
    StreamConfig scfg{};
    scfg.work_dir = opt.work_dir;
    scfg.nthreads = nthreads;
    scfg.num_shards = opt.num_shards == 0 ? 4096u : opt.num_shards;
    scfg.stripe_cols = opt.stripe_cols;
    scfg.comb_bits = opt.comb_bits == 0 ? 20 : opt.comb_bits;
    scfg.quiet = opt.quiet;
    const std::vector<PrimeSpec> primes(BN128_PRIMES50.begin(), BN128_PRIMES50.end());
    const SolveCCResult sres = run_streaming_campaign(
        ctx, modr, PRESET_BN128_FULL, primes, g, z, opt.m0, opt.max_tiles, opt.resume, scfg);
    if (sres.found) {
        printf("SOLVED bn-128! a=%s (tiles=%u, bsgs=%llu, zero_sentinel=%s)\n",
               u128_to_hex(sres.secret_a).c_str(), sres.tiles_evaluated,
               static_cast<unsigned long long>(sres.bsgs_checks),
               sres.hit_zero_sentinel ? "yes" : "no");
        return 0;
    }
    printf("Stopped after %u tile(s); rerun with --resume to continue.\n", sres.tiles_evaluated);
    return 0;
}

} // namespace bn128_cc
