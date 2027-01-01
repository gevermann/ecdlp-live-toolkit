// Multi-threaded, disk-backed, checkpoint-resumable campaign driver for bls12-184 cyclic-correlation.
//
// Features:
//   - Parallel per-prime evaluation (9x50b deterministic or 8x50b CAND_730B_P20 Hoeffding)
//   - Disk-backed Option-A 50-bit packed prime buffers + sharded GCS-87b / FrozenShard10 (FZ12)
//   - Single-pass collision scan with exact hit-tile recompute (GCS-87b) or zero-replay FZ12
//   - Atomic campaign_state.json checkpointing after every tile (--resume for Spot preemption)
//   - Hardware & free-space preflight (--dry-run) verifying SIMD, I/O backend, RAM, and NVMe
#pragma once

#include "bls12_184_cc.hpp"
#include "bls12_184_cc_comb.hpp"
#include "bls12_184_cc_stream.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bls12_184_cc {

struct CampaignOptions184 {
    std::string preset = "cand730";    // "full", "cand730" ("CAND_730B_P20"), "test", or "test-stream"
    std::string mode = "opta-fz10";    // "opta-gcs87" | "opta-fz10" | "2vtx-gcs87" | "2vtx-fz10"
    std::string work_dir = "/mnt/nvme0/bls12_184_cc";
    std::string target_file;           // optional 24 x 184-bit hex F_{p^12} (g, z)
    uint32_t threads = 0;              // 0 => hardware_concurrency()
    uint32_t m0 = 0;                   // 0 => preset/mode default (6 for CAND_730B_P20 opta-fz10 PI6)
    uint32_t max_tiles = 0;            // 0 => until solved
    uint32_t num_shards = 0;           // 0 => auto (16 test, 4096 full/cand730)
    uint64_t stripe_cols = 4096;       // columns per Phase 2 DFT_{n1} stripe
    int comb_bits = 0;                 // 0 => auto (10 test, 20 full/cand730)
    bool resume = false;
    bool dry_run = false;
    bool quiet = false;
};

inline bool is_cand730_preset_name(const std::string& p) {
    return p == "cand730" || p == "CAND_730B_P20";
}

inline bool is_full_preset_name(const std::string& p) {
    return p == "full" || p == "BLS12_184_756G_P24";
}

inline uint32_t default_m0_for_mode_184(const std::string& preset, const std::string& mode) {
    if (is_cand730_preset_name(preset)) {
        if (mode == "opta-fz10")  return 6u; // PI6 Freeze-and-Stream
        if (mode == "2vtx-fz10")  return 8u;
        if (mode == "opta-gcs87") return 9u;
        if (mode == "2vtx-gcs87") return 6u;
        return 6u;
    }
    if (mode == "opta-gcs87") return 9u;
    if (mode == "opta-fz10")  return 5u;
    if (mode == "2vtx-gcs87") return 5u;
    if (mode == "2vtx-fz10")  return 8u;
    return 9u;
}

inline double mode_peak_tb_184(const CampaignOptions184& opt, uint32_t m0) {
    const bool cand730 = is_cand730_preset_name(opt.preset);
    const double d = static_cast<double>(cand730 ? BLS12_184_CAND730_D : BLS12_184_D);
    const double n_primes = cand730 ? 8.0 : 9.0;
    const double one_prime_tb = (d * 6.25) / 1e12;
    // stream_eval_fused_tile_all_primes_184 keeps all n_primes of AH and BH live
    // simultaneously before Phase 3 allocates one CV channel (1/12 of a prime),
    // unlinks AH[s][w], and renames CV -> BH[s][w].
    const double optA_tb = (2.0 * n_primes + 1.0 / 12.0) * one_prime_tb;
    const double two_vtx_tb = 2.0 * n_primes * one_prime_tb;
    const double d_bits = std::log2(d);
    const double gcs87_tb = (d * ((87.0 - d_bits + 1.44 + 0.11) / 8.0)) / 1e12;
    const double fz10_tb = (d * (cand730 ? 10.08 : 10.00)) / 1e12;

    if (opt.mode == "opta-gcs87") return optA_tb + static_cast<double>(m0) * gcs87_tb;
    if (opt.mode == "opta-fz10")  return optA_tb + static_cast<double>(m0) * fz10_tb;
    if (opt.mode == "2vtx-gcs87") return two_vtx_tb + static_cast<double>(m0) * gcs87_tb;
    if (opt.mode == "2vtx-fz10")  return two_vtx_tb + static_cast<double>(m0) * fz10_tb;
    return optA_tb + static_cast<double>(m0) * fz10_tb;
}

// Write a packed 50-bit prime residue array (d_ord elements) to disk.
inline bool write_packed_prime_file_184(const std::string& path, const std::vector<uint64_t>& vals) {
    const size_t n = vals.size();
    const size_t n8 = (n + 7u) & ~7ULL;
    const size_t raw_bytes = (n8 / 8u) * 50u;
    const size_t aligned_bytes = (raw_bytes + 4095u) & ~4095ULL;
    bn128_cc::AlignedBuffer buf(aligned_bytes);
    std::memset(buf.data, 0, aligned_bytes);
    uint64_t tmp[8] = {};
    for (size_t i = 0; i < n8; i += 8) {
        for (size_t k = 0; k < 8; ++k) tmp[k] = (i + k < n) ? vals[i + k] : 0ULL;
        bn128_cc::pack8_50bit(tmp, buf.data + (i / 8u) * 50u);
    }
    bn128_cc::DirectStripeFile f;
    if (!f.open_file(path, true, /*use_direct=*/false)) return false;
    const bool ok = f.write_all(0, buf.data, raw_bytes);
    f.close();
    return ok;
}

inline bool read_packed_prime_file_184(const std::string& path, size_t n, std::vector<uint64_t>& out) {
    const size_t n8 = (n + 7u) & ~7ULL;
    const size_t raw_bytes = (n8 / 8u) * 50u;
    const size_t aligned_bytes = (raw_bytes + 4095u) & ~4095ULL;
    bn128_cc::AlignedBuffer buf(aligned_bytes);
    bn128_cc::DirectStripeFile f;
    if (!f.open_file(path, false, /*use_direct=*/false)) return false;
    const bool ok = f.read_all(0, buf.data, raw_bytes);
    f.close();
    if (!ok) return false;
    out.resize(n);
    uint64_t tmp[8] = {};
    for (size_t i = 0; i < n8; i += 8) {
        bn128_cc::unpack8_50bit(buf.data + (i / 8u) * 50u, tmp);
        for (size_t k = 0; k < 8; ++k) {
            if (i + k < n) out[i + k] = tmp[k];
        }
    }
    return true;
}

// Parallel evaluation of one tile across worker threads (one thread per CRT prime up to nthreads),
// persisting packed 50-bit prime scratch files under scratch_dir for Option-A verification.
inline std::vector<bls12_184::Fp> evaluate_tile_mt_disk_184(
    const std::vector<bn128_cc::PrimeCorrPlan>& prime_plans,
    const ExplicitCRT184& crt,
    const TileVertex184& va,
    const TileVertex184& vb,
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
            if (!write_packed_prime_file_184(ppath, res_q[s])) io_ok.store(false);
            else if (!read_packed_prime_file_184(ppath, static_cast<size_t>(d_ord), res_q[s])) io_ok.store(false);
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

    std::vector<bls12_184::Fp> out(static_cast<size_t>(d_ord));
    uint64_t col[16];
    for (uint64_t j = 0; j < d_ord; ++j) {
        for (size_t s = 0; s < t; ++s) col[s] = res_q[s][static_cast<size_t>(j)];
        out[static_cast<size_t>(j)] = crt.reconstruct(col);
    }
    return out;
}

// Run disk-backed, multi-threaded, checkpoint-resumable campaign on PRESET_BLS12_184_TEST
// (used by both `--preset test` CLI and selftest crash-resume verification).
inline SolveResult184 run_campaign_disk_e2e_184(
    const CampaignOptions184& opt,
    const bls12_184::CurveParams& ctx,
    const KummerEigen184& ke,
    const bls12_184::Fp12& g_base,
    const bls12_184::Fp12& z_target,
    const std::vector<bls12_184::Fr>& alphas,
    const std::vector<bls12_184::Fr>& betas)
{
    const bn128_cc::SplitPreset& pr = PRESET_BLS12_184_TEST;
    const uint64_t d_ord = pr.d_ord();
    const uint64_t n_orb = pr.n_orb();
    const uint32_t nthreads = opt.threads == 0 ? std::max(1u, std::thread::hardware_concurrency()) : opt.threads;
    const uint32_t m0 = opt.m0 == 0 ? default_m0_for_mode_184(opt.preset, opt.mode) : opt.m0;
    const bool use_gcs = (opt.mode.find("gcs") != std::string::npos);

    const std::string tile_dir = opt.work_dir + "/tiles";
    const std::string scratch_dir = opt.work_dir + "/scratch";
    const std::string state_path = opt.work_dir + "/campaign_state.json";
    bn128_cc::ensure_dir(opt.work_dir);
    bn128_cc::ensure_dir(tile_dir);
    bn128_cc::ensure_dir(scratch_dir);

    const bls12_184::Fr omega = fr_omega_for_d(ctx, d_ord);
    const bls12_184::Fr p_mod_r = ctx.frob_p_mod_r;
    const bls12_184::Fp half_p = fp_half_p(ctx);
    const bls12_184::Fp sentinel = zero_sentinel_fp184(ctx, d_ord);

    SignedComb184 combG, combZ;
    combG.build(ctx, g_base, 10);
    combZ.build(ctx, z_target, 10);

    const auto primes = make_cpu_prime_specs();
    std::vector<bn128_cc::PrimeCorrPlan> plans(primes.size());
    std::vector<uint64_t> qv;
    for (size_t s = 0; s < primes.size(); ++s) {
        plans[s].init(primes[s], pr);
        qv.push_back(primes[s].q);
    }
    ExplicitCRT184 crt;
    crt.init(ctx, qv, true);

    std::unordered_map<uint32_t, TileVertex184> row_cache, col_cache;
    auto get_row = [&](uint32_t u) -> const TileVertex184& {
        auto it = row_cache.find(u);
        if (it != row_cache.end()) return it->second;
        return row_cache.emplace(
            u, build_vertex_184_comb(ctx, ke, half_p, plans, combG, omega, n_orb, alphas[u], true)).first->second;
    };
    auto get_col = [&](uint32_t v) -> const TileVertex184& {
        auto it = col_cache.find(v);
        if (it != col_cache.end()) return it->second;
        return col_cache.emplace(
            v, build_vertex_184_comb(ctx, ke, half_p, plans, combZ, omega, n_orb, betas[v], false)).first->second;
    };

    auto compute_target_hash = [&]() -> std::string {
        uint64_t h = 14695981039346656037ULL;
        const char* derive_ver = "bls12_184_cc_disk_e2e_v1";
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
    const uint32_t expected_shards = opt.num_shards == 0u ? 1u : opt.num_shards;

    bn128_cc::CampaignState st{};
    st.mode = opt.mode;
    st.preset = opt.preset;
    st.m0 = m0;
    st.num_shards = expected_shards;
    st.target_hash = target_hash;
    uint32_t start_m = 0;
    if (opt.resume && bn128_cc::load_campaign_state(state_path, st)) {
        if (st.mode != opt.mode || st.preset != opt.preset || st.m0 != m0) {
            throw std::runtime_error("run_campaign_disk_e2e_184: checkpoint mismatch (mode/preset/m0)");
        }
        if (st.num_shards != expected_shards) {
            throw std::runtime_error("run_campaign_disk_e2e_184: checkpoint mismatch (num_shards)");
        }
        if (st.target_hash != target_hash) {
            throw std::runtime_error("run_campaign_disk_e2e_184: checkpoint mismatch (target_hash)");
        }
        if (st.solved) {
            SolveResult184 sres{};
            sres.found = true;
            sres.tiles_evaluated = st.tiles_done;
            (void)parse_fr_hex_184(st.secret_a_hex, sres.secret_a);
            if (!opt.quiet) printf("  [resume] Already solved: a=%s\n", st.secret_a_hex.c_str());
            return sres;
        }
        start_m = st.tiles_done;
        if (start_m > st.tile_files.size()) {
            throw std::runtime_error("run_campaign_disk_e2e_184: checkpoint tile_files truncated");
        }
        if (!opt.quiet) {
            printf("  [resume] Loaded %s: mode=%s m0=%u tiles_done=%u\n",
                   state_path.c_str(), st.mode.c_str(), st.m0, start_m);
        }
    }

    struct Hash87Hasher {
        size_t operator()(const bn128_cc::Hash87& h) const noexcept {
            return static_cast<size_t>(h.lo ^ (uint64_t{h.hi} * 0x9e3779b9ULL));
        }
    };
    struct TileSpec184 {
        uint32_t u_idx;
        uint32_t v_idx;
        bls12_184::Fr alpha;
        bls12_184::Fr beta;
    };
    std::unordered_map<bn128_cc::Hash87, std::vector<uint32_t>, Hash87Hasher> gcs_tile_index;
    std::unordered_map<uint64_t, std::vector<std::pair<uint32_t, uint64_t>>> fz_index;
    std::vector<TileSpec184> history;

    const uint32_t bkt_bits = 10u;
    for (uint32_t m = 0; m < start_m; ++m) {
        const uint32_t u = (m + 1u) / 2u;
        const uint32_t v = m / 2u;
        if (u >= alphas.size() || v >= betas.size()) {
            throw std::runtime_error("run_campaign_disk_e2e_184: checkpoint exceeds vertex count");
        }
        history.push_back(TileSpec184{u, v, alphas[u], betas[v]});
        const std::string& path = st.tile_files[m];
        if (use_gcs) {
            bn128_cc::GCSTileHeader hdr{};
            const auto loaded = bn128_cc::load_gcs87_tile(path, &hdr);
            for (const auto& h : loaded) {
                auto& vec = gcs_tile_index[h];
                if (vec.empty() || vec.back() != m) vec.push_back(m);
            }
        } else {
            bn128_cc::DirectStripeFile f;
            if (!f.open_file(path, false, false)) {
                throw std::runtime_error("missing fz10 tile " + path);
            }
            std::vector<bn128_cc::FrozenRec10> recs(static_cast<size_t>(d_ord));
            if (!f.read_all(0, reinterpret_cast<uint8_t*>(recs.data()),
                            recs.size() * sizeof(bn128_cc::FrozenRec10))) {
                throw std::runtime_error("fz10 read failed");
            }
            for (const auto& r : recs) {
                uint64_t h39 = 0, j41 = 0;
                bn128_cc::unpack_frozen10(r, h39, j41);
                fz_index[h39].push_back({m, j41});
            }
        }
    }

    SolveResult184 res{};
    res.tiles_evaluated = start_m;
    const uint32_t limit_tiles = (alphas.empty() || betas.empty())
        ? 0u
        : static_cast<uint32_t>(std::min(size_t{2} * alphas.size() - 1u, size_t{2} * betas.size()));
    const uint32_t end_m = opt.max_tiles == 0 ? limit_tiles : std::min(limit_tiles, start_m + opt.max_tiles);

    for (uint32_t m = start_m; m < end_m; ++m) {
        const uint32_t u = (m + 1u) / 2u;
        const uint32_t v = m / 2u;
        if (u >= alphas.size() || v >= betas.size()) break;
        const TileSpec184 ts{u, v, alphas[u], betas[v]};

        const auto vals = evaluate_tile_mt_disk_184(
            plans, crt, get_row(u), get_col(v), nthreads, scratch_dir, /*persist_prime_files=*/true);
        ++res.tiles_evaluated;

        for (uint64_t j = 0; j < d_ord; ++j) {
            if (bls12_184::fp_eq(vals[static_cast<size_t>(j)], sentinel)) {
                const bls12_184::Fr den = fr_mul_std(ctx, ts.beta, fr_pow_u64(ctx, omega, j));
                if (!bls12_184::fr_is_zero(den)) {
                    const bls12_184::Fr a_cand = fr_mul_std(
                        ctx, fr_neg_std(ctx, ts.alpha), fr_inv_std(ctx, den));
                    if (bls12_184::fp12_eq(bls12_184::fp12_pow_fr(ctx, g_base, a_cand), z_target)) {
                        res.found = true;
                        res.secret_a = a_cand;
                        res.hit_zero_sentinel = true;
                        st.solved = true;
                        st.tiles_done = m + 1u;
                        st.secret_a_hex = fr_to_hex_184(a_cand);
                        if (!bn128_cc::save_campaign_state(state_path, st)) {
                            throw std::runtime_error("run_campaign_disk_e2e_184: failed to save checkpoint");
                        }
                        return res;
                    }
                }
            }
        }

        history.push_back(ts);
        std::vector<bn128_cc::Hash87> tile_hashes;
        if (use_gcs) {
            tile_hashes.resize(static_cast<size_t>(d_ord));
            for (uint64_t j = 0; j < d_ord; ++j) {
                const bn128_cc::Hash87 h = hash_fp184_87(vals[static_cast<size_t>(j)]);
                tile_hashes[static_cast<size_t>(j)] = h;
                auto it = gcs_tile_index.find(h);
                if (it != gcs_tile_index.end()) {
                    for (uint32_t hit_tile : it->second) {
                        if (hit_tile == m) {
                            for (uint64_t j1 = 0; j1 < j; ++j1) {
                                if (tile_hashes[static_cast<size_t>(j1)] == h) {
                                    ++res.bsgs_checks;
                                    const BSGSResult184 br = run_comb_frob_bsgs184(
                                        ctx, combG, combZ, g_base, z_target, omega, d_ord, p_mod_r,
                                        ts.alpha, ts.beta, j1, ts.alpha, ts.beta, j);
                                    if (br.found) {
                                        res.found = true;
                                        res.secret_a = br.secret_a;
                                        st.solved = true;
                                        st.tiles_done = m + 1u;
                                        st.secret_a_hex = fr_to_hex_184(br.secret_a);
                                        if (!bn128_cc::save_campaign_state(state_path, st)) {
                                            throw std::runtime_error("run_campaign_disk_e2e_184: failed to save checkpoint");
                                        }
                                        return res;
                                    }
                                    ++res.false_positives;
                                }
                            }
                            continue;
                        }
                        const TileSpec184& ts1 = history[hit_tile];
                        const auto v1 = evaluate_tile_mt_disk_184(
                            plans, crt, get_row(ts1.u_idx), get_col(ts1.v_idx),
                            nthreads, scratch_dir, /*persist_prime_files=*/false);
                        for (uint64_t j1 = 0; j1 < d_ord; ++j1) {
                            if (hash_fp184_87(v1[static_cast<size_t>(j1)]) == h) {
                                ++res.bsgs_checks;
                                const BSGSResult184 br = run_comb_frob_bsgs184(
                                    ctx, combG, combZ, g_base, z_target, omega, d_ord, p_mod_r,
                                    ts1.alpha, ts1.beta, j1, ts.alpha, ts.beta, j);
                                if (br.found) {
                                    res.found = true;
                                    res.secret_a = br.secret_a;
                                    st.solved = true;
                                    st.tiles_done = m + 1u;
                                    st.secret_a_hex = fr_to_hex_184(br.secret_a);
                                    if (!bn128_cc::save_campaign_state(state_path, st)) {
                                        throw std::runtime_error("run_campaign_disk_e2e_184: failed to save checkpoint");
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
            char fname[64];
            std::snprintf(fname, sizeof(fname), "/tile_%04u.gcs87", m);
            const std::string tpath = tile_dir + fname;
            (void)bn128_cc::save_gcs87_tile(tpath, m, u, v, tile_hashes, bkt_bits);
            st.tile_files.push_back(tpath);
        } else {
            std::vector<bn128_cc::FrozenRec10> recs(static_cast<size_t>(d_ord));
            for (uint64_t j = 0; j < d_ord; ++j) {
                const uint64_t h39 = hash_fp184_64(vals[static_cast<size_t>(j)]) & ((1ULL << 39) - 1ULL);
                recs[static_cast<size_t>(j)] = bn128_cc::pack_frozen10(h39, j);
                auto it = fz_index.find(h39);
                if (it != fz_index.end()) {
                    for (auto [hit_tile, j1] : it->second) {
                        const TileSpec184& ts1 = history[hit_tile];
                        ++res.bsgs_checks;
                        const BSGSResult184 br = run_comb_frob_bsgs184(
                            ctx, combG, combZ, g_base, z_target, omega, d_ord, p_mod_r,
                            ts1.alpha, ts1.beta, j1, ts.alpha, ts.beta, j);
                        if (br.found) {
                            res.found = true;
                            res.secret_a = br.secret_a;
                            st.solved = true;
                            st.tiles_done = m + 1u;
                            st.secret_a_hex = fr_to_hex_184(br.secret_a);
                            if (!bn128_cc::save_campaign_state(state_path, st)) {
                                throw std::runtime_error("run_campaign_disk_e2e_184: failed to save checkpoint");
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
            bn128_cc::DirectStripeFile f;
            if (!f.open_file(tpath, true, false) ||
                !f.write_all(0, reinterpret_cast<const uint8_t*>(recs.data()),
                             recs.size() * sizeof(bn128_cc::FrozenRec10))) {
                throw std::runtime_error("fz10 write failed");
            }
            f.close();
            st.tile_files.push_back(tpath);
        }

        st.tiles_done = m + 1u;
        if (!bn128_cc::save_campaign_state(state_path, st)) {
            throw std::runtime_error("run_campaign_disk_e2e_184: failed to save checkpoint");
        }
        if (!opt.quiet) {
            printf("  [tile %u] u=%u v=%u persisted (%s) -> checkpoint saved\n",
                   m, u, v, st.tile_files.back().c_str());
        }
    }
    return res;
}

inline int cmd_run_184(const CampaignOptions184& opt_in) {
    CampaignOptions184 opt = opt_in;
    const bool is_cand730 = is_cand730_preset_name(opt.preset);
    const bool is_full = is_full_preset_name(opt.preset);
    if (!is_full && !is_cand730 && opt.preset != "test" && opt.preset != "test-stream") {
        fprintf(stderr, "ERROR: unknown --preset '%s' (expected: cand730 | CAND_730B_P20 | full | BLS12_184_756G_P24 | test | test-stream)\n",
                opt.preset.c_str());
        return 1;
    }
    if (opt.mode != "opta-gcs87" && opt.mode != "opta-fz10" &&
        opt.mode != "2vtx-gcs87" && opt.mode != "2vtx-fz10") {
        fprintf(stderr, "ERROR: unknown --mode '%s' (expected: opta-gcs87 | opta-fz10 | 2vtx-gcs87 | 2vtx-fz10)\n",
                opt.mode.c_str());
        return 1;
    }
    if ((is_full || is_cand730 || opt.preset == "test-stream") &&
        opt.mode != "opta-gcs87" && opt.mode != "opta-fz10") {
        fprintf(stderr, "ERROR: --preset %s streaming supports --mode opta-gcs87 or opta-fz10 (got '%s')\n",
                opt.preset.c_str(), opt.mode.c_str());
        return 1;
    }
    if (opt.m0 == 0) opt.m0 = default_m0_for_mode_184(opt.preset, opt.mode);
    if (opt.m0 < 1u) {
        fprintf(stderr, "ERROR: --m0 must be >= 1\n");
        return 1;
    }
    if (opt.num_shards != 0 && (opt.num_shards < 1u || opt.num_shards > (1u << 23))) {
        fprintf(stderr, "ERROR: --shards must be in [1, %u]\n", 1u << 23);
        return 1;
    }
    if ((is_full || is_cand730) && opt.mode == "opta-fz10" && opt.num_shards != 0 &&
        !fz10_is_exact_64(opt.num_shards)) {
        fprintf(stderr, "ERROR: --preset %s --mode opta-fz10 requires power-of-two --shards >= 4096 (got %u)\n",
                opt.preset.c_str(), opt.num_shards);
        return 1;
    }
    if (opt.stripe_cols == 0) {
        fprintf(stderr, "ERROR: --stripe-cols must be >= 1\n");
        return 1;
    }
    if (opt.comb_bits != 0 && (opt.comb_bits < 1 || opt.comb_bits > 28)) {
        fprintf(stderr, "ERROR: --comb-bits must be in [1, 28]\n");
        return 1;
    }

    const uint32_t nthreads = opt.threads == 0 ? std::max(1u, std::thread::hardware_concurrency()) : opt.threads;
    const bn128_cc::SplitPreset& target_preset =
        is_cand730 ? PRESET_BLS12_184_CAND730B
                   : (is_full ? PRESET_BLS12_184_FULL : PRESET_BLS12_184_TEST);
    const bls12_184::CurveParams& ctx = bls12_184::bls12_184_params();
    const double req_tb = mode_peak_tb_184(opt, opt.m0);
    const uint64_t free_bytes = bn128_cc::query_free_bytes(opt.work_dir);
    const double free_tb = static_cast<double>(free_bytes) / 1e12;
    const auto ez = compute_zigzag_expectation_184(target_preset.d_ord(), ctx.r, opt.m0);

    printf("=============================================================================\n");
    printf("bls12-184 Cyclic-Correlation Campaign Preflight\n");
    printf("  SIMD backend : %s\n", bn128_cc::simd_backend_name());
    printf("  I/O backend  : %s\n", bn128_cc::io_backend_name());
    printf("  Threads      : %u\n", nthreads);
    printf("  Preset/Mode  : %s (%s) / %s (M0=%u, E[M]=%.2f, E[F]=%.2f)\n",
           opt.preset.c_str(), target_preset.name, opt.mode.c_str(),
           opt.m0, ez.e_tiles, ez.e_vertices);
    printf("  Split params : d=%llu (2^%.3f) = 12 * %llu * %llu * %llu, P=2^%d\n",
           static_cast<unsigned long long>(target_preset.d_ord()),
           std::log2(static_cast<double>(target_preset.d_ord())),
           static_cast<unsigned long long>(target_preset.n1a),
           static_cast<unsigned long long>(target_preset.n1b),
           static_cast<unsigned long long>(target_preset.n2),
           is_cand730 ? BLS12_184_CAND730_LOG2_P : (is_full ? BLS12_184_LOG2_P : 8));
    printf("  Work dir     : %s (free: %.2f TB)\n", opt.work_dir.c_str(), free_tb);
    if (is_full || is_cand730) {
        printf("  Peak NVMe    : %.1f TB required\n", req_tb);
    }
    printf("=============================================================================\n");

    if (opt.dry_run) {
        // Verify PrimeCorrPlan + Rader/Cooley-Tukey DFT initialization for the selected preset!
        const auto primes = is_cand730 ? make_cand730_prime_specs() : make_cpu_prime_specs();
        bn128_cc::PrimeCorrPlan pchk;
        pchk.init(primes[0], target_preset);
        const char* dft_kind = pchk.dft_n1.use_bluestein ? "Bluestein"
                              : (pchk.dft_n1.use_ct ? "Cooley-Tukey"
                              : (pchk.dft_n1.use_rader ? "Rader" : "Good-Thomas"));
        printf("  [ok] PrimeCorrPlan verified (%zu primes, n1=%u via %s, P=%u).\n",
               primes.size(), pchk.n1, dft_kind, pchk.P);
        if ((is_full || is_cand730) && free_bytes > 0 && free_tb < req_tb) {
            printf("  [warn] Free disk (%.2f TB) < required peak (%.1f TB).\n", free_tb, req_tb);
            printf("         Recommended: Azure Standard_L160iaos_v5 (138.2 TB) or AWS i7ie.48xlarge (120.0 TB).\n");
            return 2;
        } else if ((is_full || is_cand730) && free_bytes == 0) {
            printf("  [info] Work dir does not exist yet; create/mount RAID-0 XFS before launch.\n");
        } else {
            printf("  [ok] Dry-run preflight passed.\n");
        }
        return 0;
    }

    const KummerEigen184 ke = KummerEigen184::make(ctx);
    const bls12_184::Fp12 g = bls12_184::optimal_ate_pairing(ctx, ctx.G, ctx.Q);

    if (opt.preset == "test") {
        const bn128_cc::SplitPreset& pr = PRESET_BLS12_184_TEST;
        const bls12_184::Fr omega = fr_omega_for_d(ctx, pr.d_ord());
        const bls12_184::Fr a_true{{0x123456789abcdef1ULL, 0x0123456789abULL}};
        const bls12_184::Fp12 z = bls12_184::fp12_pow_fr(ctx, g, a_true);
        const bls12_184::Fr al0{{11ULL, 0ULL}}, be0{{13ULL, 0ULL}}, be1{{23ULL, 0ULL}};
        const uint64_t j0 = 777ULL, j1 = 43210ULL;
        const bls12_184::Fr rhs_lhs = fr_mul_std(
            ctx,
            fr_sub_std(ctx, fr_mul_std(ctx, be0, fr_pow_u64(ctx, omega, j0)),
                       fr_mul_std(ctx, be1, fr_pow_u64(ctx, omega, j1))),
            a_true);
        const bls12_184::Fr al1 = fr_add_std(ctx, al0, rhs_lhs);
        const SolveResult184 sres = run_campaign_disk_e2e_184(
            opt, ctx, ke, g, z, {al0, al1}, {be0, be1});
        if (sres.found && bls12_184::fr_eq(sres.secret_a, a_true)) {
            printf("  [ok] Campaign disk E2E SOLVED! a=%s (tiles=%u, bsgs=%llu)\n",
                   fr_to_hex_184(sres.secret_a).c_str(), sres.tiles_evaluated,
                   static_cast<unsigned long long>(sres.bsgs_checks));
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

    const bool use_fz10 = (opt.mode == "opta-fz10");
    if (opt.preset == "test-stream") {
        bls12_184::Fp12 g_use = g;
        bls12_184::Fp12 z_use = bls12_184::fp12_pow_fr(ctx, g, bls12_184::Fr{{0x123456789abcdefULL, 42ULL}});
        if (!opt.target_file.empty() && !load_fp12_target_file_184(opt.target_file, ctx, g_use, z_use)) {
            fprintf(stderr, "FAIL: invalid --target-file %s\n", opt.target_file.c_str());
            return 1;
        }
        bn128_cc::StreamConfig scfg{};
        scfg.work_dir = opt.work_dir;
        scfg.nthreads = nthreads;
        scfg.num_shards = opt.num_shards == 0 ? 16u : opt.num_shards;
        scfg.stripe_cols = opt.stripe_cols;
        scfg.comb_bits = opt.comb_bits == 0 ? 10 : opt.comb_bits;
        scfg.quiet = opt.quiet;
        const auto primes = make_cpu_prime_specs();
        const uint32_t mt = opt.max_tiles == 0 ? 2u : opt.max_tiles;
        const SolveResult184 sres = run_streaming_campaign_184(
            ctx, ke, PRESET_BLS12_184_TEST, primes, g_use, z_use, opt.m0, mt, opt.resume, scfg, use_fz10);
        printf("  [ok] test-stream (%s) finished %u tile(s) (solved=%s, shards=%u)\n",
               opt.mode.c_str(), sres.tiles_evaluated, sres.found ? "yes" : "no", scfg.num_shards);
        return 0;
    }

    if (free_tb < req_tb) {
        fprintf(stderr,
                "ERROR: --preset %s (%s, M0=%u) requires %.1f TB free on %s, found %.2f TB.\n"
                "Mount a 120-138 TB NVMe RAID-0, or run with --preset test / --preset test-stream / --dry-run.\n",
                opt.preset.c_str(), opt.mode.c_str(), opt.m0, req_tb, opt.work_dir.c_str(), free_tb);
        return 2;
    }

    bls12_184::Fp12 g_use = g;
    bls12_184::Fp12 z_use{};
    if (opt.target_file.empty()) {
        fprintf(stderr, "ERROR: --preset %s requires --target-file <path-with-24-hex-Fp12-limbs>\n",
                opt.preset.c_str());
        return 1;
    }
    if (!load_fp12_target_file_184(opt.target_file, ctx, g_use, z_use)) {
        fprintf(stderr, "ERROR: failed to parse --target-file %s\n", opt.target_file.c_str());
        return 1;
    }
    bn128_cc::StreamConfig scfg{};
    scfg.work_dir = opt.work_dir;
    scfg.nthreads = nthreads;
    scfg.num_shards = opt.num_shards == 0 ? 4096u : opt.num_shards;
    scfg.stripe_cols = opt.stripe_cols;
    scfg.comb_bits = opt.comb_bits == 0 ? 20 : opt.comb_bits;
    scfg.quiet = opt.quiet;
    const auto primes = is_cand730 ? make_cand730_prime_specs() : make_cpu_prime_specs();
    const SolveResult184 sres = run_streaming_campaign_184(
        ctx, ke, target_preset, primes, g_use, z_use, opt.m0, opt.max_tiles, opt.resume, scfg, use_fz10);
    if (sres.found) {
        printf("SOLVED bls12-184! a=%s (tiles=%u, bsgs=%llu, zero_sentinel=%s)\n",
               fr_to_hex_184(sres.secret_a).c_str(), sres.tiles_evaluated,
               static_cast<unsigned long long>(sres.bsgs_checks),
               sres.hit_zero_sentinel ? "yes" : "no");
        return 0;
    }
    printf("Stopped after %u tile(s); rerun with --resume to continue.\n", sres.tiles_evaluated);
    return 0;
}

} // namespace bls12_184_cc
