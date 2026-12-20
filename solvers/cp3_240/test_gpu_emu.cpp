// Host-emulation verification harness for the v3 CUDA GPU pipeline in las_gpu_kernels.h / las_gpu.cu.
// Executes the EXACT v3 pipeline bit-for-bit on CPU under ASan/UBSan:
//   - K0: GPU-side small/medium Tier-1 transform (d_tiny <= 256, d_med <= 32768, sm_horiz, horiz_bkt)
//   - K1+K2: 256-band 2-level coarse->fine bucketing (GPU_BAND_BLOCKS=8)
//   - K3: 39.0 KB (39,936 B) single-buffer SMEM sieve (Tier-1a chunk-owned non-atomic, Tier-1b,
//     Tier-2, GPU_LOG_SCALE=0.75, 4 KB s0_mask, u8 surv_map[32768], Tier-1b + Tier-2 resieve)
//   - K4: 5-stage compacted cofactorizer (K4a TD/PRP filter -> K4b split64 + K4c96 Mont96 P-1/P+1/ECM96
//     + K4c128 fallback -> K4c_reduce -> K4_emit)
// Tested across I=12, I=13 CADO ground truth, I=15, I=16, sqside=0, empty bucket_fb, sat-add,
// forced OV_FINE, and explicit Mont96 / q128 fallback coverage!
#include "las_gpu_kernels.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <vector>

using namespace las;
using namespace las::gpu;

namespace {

static void emu_smem_add_u8_fast(u32 *sbuf32, u32 pos, u8 lp) {
    sbuf32[pos >> 2] += (u32)lp << ((pos & 3u) << 3);
}

static void emu_smem_sat_add_u8(u32 *sbuf32, u32 pos, u8 lp) {
    u32 &word = sbuf32[pos >> 2];
    u32 shift = (pos & 3u) << 3;
    u32 mask = 0xffu << shift;
    u32 cur = (word >> shift) & 0xffu;
    u32 nxt = cur + (u32)lp;
    if (nxt > 255u) nxt = 255u;
    word = (word & ~mask) | (nxt << shift);
}

static std::string find_cp3_poly() {
    if (std::ifstream("cp3_240.poly").good()) return "cp3_240.poly";
    if (std::ifstream("solvers/cp3_240/cp3_240.poly").good()) return "solvers/cp3_240/cp3_240.poly";
    return "";
}

// Run the exact v2 GPU pipeline in CPU host emulation on one special-q!
static std::vector<Relation> run_gpu_pipeline_emu(
    const PolyPair &pp, const SideFB fb[2], u32 td_lim,
    u64 sq_q, u64 sq_rho, int sqside, int logI,
    const u32 lim[2], const int lpb[2], const int mfb[2],
    const double lambda[2], const int ncurves[2],
    u32 stripe_blocks_limit, bool force_sat_add,
    u32 force_fine_cap, u32 cap_J, u64 &out_ov_total)
{
    DevicePoly dpp{};
    dpp.deg[0] = pp.deg[0]; dpp.deg[1] = pp.deg[1]; dpp.skew = pp.skew;
    for (int s = 0; s < 2; s++)
        for (int k = 0; k <= MAX_DEG; k++) { dpp.c[s][k] = pp.c[s][k]; dpp.cd[s][k] = pp.cd[s][k]; }

    const u32 W = 1u << logI;
    const u32 halfW = W >> 1;
    const QBasis qb = reduce_q_lattice(sq_q, sq_rho, pp.skew);
    u32 J = compute_J_safe(qb, logI, pp.skew);
    if (cap_J > 0 && J > cap_J) J = cap_J;
    const u64 total_pts = (u64)W * (u64)J;
    const u32 total_blocks = (u32)((total_pts + GPU_BLK_SIZE - 1u) >> GPU_BLK_BITS);

    std::vector<DeviceBucketFBEntry> d_bfb[2];
    std::vector<DeviceSliceMeta> d_slices[2];
    std::vector<DeviceSmallRawEntry> d_sm_raw[2];
    std::vector<DeviceSmallTDPrime> d_td_p[2];
    std::vector<u32> d_td_r[2];
    u32 fine_cap[2] = {0, 0};

    DeviceSieveParams sp{};
    sp.qb = qb;
    sp.valleys[0] = compute_poly_valleys(pp.cd[0], pp.deg[0], qb);
    sp.valleys[1] = compute_poly_valleys(pp.cd[1], pp.deg[1], qb);
    sp.sq_q = sq_q; sp.sqside = sqside; sp.logI = logI;
    sp.W = W; sp.halfW = halfW; sp.J = J; sp.ecm_b1 = 315u;
    sp.log2_sq = (sq_q > 1) ? fast_log2_pos((double)sq_q) : 0.0;

    for (int side = 0; side < 2; side++) {
        sp.lim[side] = lim[side];
        sp.lpb[side] = lpb[side];
        sp.mfb[side] = mfb[side];
        sp.lambda[side] = lambda[side];
        sp.ncurves[side] = ncurves[side];
        sp.sieve_scale[side] = GPU_LOG_SCALE;
        sp.slack[side] = std::min((double)mfb[side], lambda[side] * (double)lpb[side]) + 2.2;
        double max_ln = max_log2_norm_upper_bound(pp, side, qb, halfW, J);
        sp.fast_add_ok[side] = (!force_sat_add && pp.deg[side] >= 2 && max_ln <= 270.0) ? 1 : 0;
        sp.content_truncated[side] = (fb[side].content_primes.size() > GPU_MAX_CONTENT) ? 1 : 0;
        sp.n_content[side] = (u32)std::min<size_t>(fb[side].content_primes.size(), GPU_MAX_CONTENT);
        for (u32 k = 0; k < sp.n_content[side]; k++) sp.content_primes[side][k] = fb[side].content_primes[k];

        if (force_fine_cap > 0) {
            fine_cap[side] = force_fine_cap;
        } else {
            fine_cap[side] = (u32)std::ceil(fb[side].expected_hits_per_pt * (double)GPU_BLK_SIZE * 1.50) + 4096u;
            fine_cap[side] = (fine_cap[side] + 255u) & ~255u;
        }

        d_slices[side].resize(fb[side].slices.size());
        for (size_t si = 0; si < fb[side].slices.size(); si++) {
            const auto &sl = fb[side].slices[si];
            d_slices[side][si] = {sl.offset, sl.count, sl.logp, {0, 0, 0}};
            for (u32 k = 0; k < sl.count; k++) {
                const auto &e = fb[side].bucket_fb[sl.offset + k];
                d_bfb[side].push_back({e.p, e.r, (~0ULL) / (u64)e.p, (u16)si, (u16)k});
            }
        }
        for (const auto &e : fb[side].small_fb) {
            d_sm_raw[side].push_back({e.p, e.r, (~0ULL) / (u64)e.p, e.logp, 0, (u8)(e.p > td_lim ? 1 : 0), 0});
        }
        for (const auto &e : fb[side].pow_fb) {
            d_sm_raw[side].push_back({e.pk, e.r, (~0ULL) / (u64)e.pk, e.logp, 1, 0, 0});
        }
        size_t i = 0;
        const auto &sfb = fb[side].small_fb;
        while (i < sfb.size() && sfb[i].p <= td_lim) {
            u32 p = sfb[i].p;
            u32 off = (u32)d_td_r[side].size();
            u8 proj = 0;
            while (i < sfb.size() && sfb[i].p == p) {
                if (sfb[i].r == p) proj = 1;
                else d_td_r[side].push_back(sfb[i].r);
                i++;
            }
            d_td_p[side].push_back({p, (~0ULL) / (u64)p, (p & 1u) ? inv_mod_2_64((u64)p) : 0ULL,
                                    off, (u8)(d_td_r[side].size() - off), proj, {0, 0}});
        }
        sp.n_td_primes[side] = (u32)d_td_p[side].size();
    }

    // Kernel 0: Transform small/med primes -> d_tiny, d_med, sm_horiz, horiz_bkt, always_bkt
    std::vector<DeviceSmallLatPrime> d_tiny[2], d_med[2];
    std::vector<DeviceHorizSmallPrime> sm_horiz[2];
    std::vector<u32> horiz_bkt[2], always_bkt[2];
    u32 ov[OV_COUNT] = {};

    for (int side = 0; side < 2; side++) {
        for (const auto &e : d_sm_raw[side]) {
            DeviceSmallLatPrime lat{};
            int rc = gpu_transform_small_entry(e, qb, sq_q, side, sqside, halfW, lat);
            if (rc == 1) {
                if (lat.m <= GPU_TINY_LIM && !lat.need_resieve) d_tiny[side].push_back(lat);
                else d_med[side].push_back(lat);
            } else if (rc == 0) {
                if (e.need_resieve) {
                    if (horiz_bkt[side].size() < GPU_MAX_HORIZ_BKT) horiz_bkt[side].push_back(e.m);
                    else ov[OV_HORIZ_BKT]++;
                } else {
                    if (sm_horiz[side].size() < GPU_MAX_HORIZ_SM) sm_horiz[side].push_back({e.m, e.logp, {0, 0, 0}});
                    else ov[OV_SM_HORIZ]++;
                }
            } else if (rc == 2 && !e.is_pow) {
                if (always_bkt[side].size() < GPU_MAX_ALWAYS_BKT) always_bkt[side].push_back(e.m);
                else ov[OV_ALWAYS_BKT]++;
            }
        }
    }

    double max_hpp = std::max(fb[0].expected_hits_per_pt, fb[1].expected_hits_per_pt);
    u32 coarse_cap = (u32)std::ceil(max_hpp * (double)(GPU_BAND_BLOCKS * GPU_BLK_SIZE) * 1.55) + 32768u;
    coarse_cap = (coarse_cap + 255u) & ~255u;

    const bool single_stripe = (total_blocks <= stripe_blocks_limit);
    u32 blocks_per_row = (W >= GPU_BLK_SIZE) ? (W >> GPU_BLK_BITS) : 1u;
    u32 stripe_blks = single_stripe ? total_blocks : stripe_blocks_limit;
    if (!single_stripe) {
        if (stripe_blks % blocks_per_row != 0) stripe_blks -= (stripe_blks % blocks_per_row);
        if (stripe_blks < blocks_per_row) stripe_blks = blocks_per_row;
    }

    std::vector<DeviceBPState> d_bps[2];
    auto record_deg = [&](int side, int deg_kind, u32 p) {
        if (deg_kind == 1) {
            if (horiz_bkt[side].size() < GPU_MAX_HORIZ_BKT) horiz_bkt[side].push_back(p);
            else ov[OV_HORIZ_BKT]++;
        } else if (deg_kind == 2) {
            if (always_bkt[side].size() < GPU_MAX_ALWAYS_BKT) always_bkt[side].push_back(p);
            else ov[OV_ALWAYS_BKT]++;
        }
    };

    if (!single_stripe) {
        for (int side = 0; side < 2; side++) {
            d_bps[side].resize(d_bfb[side].size());
            for (size_t idx = 0; idx < d_bfb[side].size(); idx++) {
                int deg_kind = 0;
                d_bps[side][idx] = gpu_transform_bucket_entry(d_bfb[side][idx], qb, sq_q, side, sqside, W, halfW, deg_kind);
                record_deg(side, deg_kind, d_bfb[side][idx].p);
            }
        }
    }

    std::vector<Relation> rels;
    auto walk_coarse_emu = [&](DeviceBPState &st, u32 j_lo, u32 j_end, u64 pos_lo,
                               std::vector<u64> &coarse, std::vector<u32> &coarse_cnt) {
        if (st.mode == 0 || st.j >= j_end) return;
        auto push_c = [&](u32 blk, u32 lpos) {
            u32 band = blk >> GPU_BAND_BITS;
            u32 slot = coarse_cnt[band]++;
            if (slot < coarse_cap) {
                coarse[(size_t)band * coarse_cap + slot] = pack_coarse_hit(blk, st.slice_id, st.local_id, lpos);
            } else {
                ov[OV_COARSE]++;
            }
        };
        const int sh_row_to_blk = (int)GPU_BLK_BITS - logI;
        if (st.mode == 1) {
            u32 x = st.x, j = st.j;
            const u32 a = st.fk_a, b = st.fk_b, c = st.fk_c, d = st.fk_d;
            const u32 w_minus_a = W - a;
            const i32 a_minus_c = (i32)a - (i32)c;
            const u32 b_plus_d = b + d;
            if (sh_row_to_blk == 0) {
                while (j < j_end) {
                    push_c(j - j_lo, x);
                    if (x >= c) { x -= c; j += d; }
                    else if (x < w_minus_a) { x += a; j += b; }
                    else { x = (u32)((i32)x + a_minus_c); j += b_plus_d; }
                }
            } else if (sh_row_to_blk > 0) {
                const u32 row_mask = (1u << sh_row_to_blk) - 1u;
                while (j < j_end) {
                    u32 dj = j - j_lo;
                    push_c(dj >> sh_row_to_blk, ((dj & row_mask) << logI) | x);
                    if (x >= c) { x -= c; j += d; }
                    else if (x < w_minus_a) { x += a; j += b; }
                    else { x = (u32)((i32)x + a_minus_c); j += b_plus_d; }
                }
            } else {
                const int sh_blk = logI - (int)GPU_BLK_BITS;
                while (j < j_end) {
                    push_c(((j - j_lo) << sh_blk) | (x >> GPU_BLK_BITS), x & GPU_BLK_MASK);
                    if (x >= c) { x -= c; j += d; }
                    else if (x < w_minus_a) { x += a; j += b; }
                    else { x = (u32)((i32)x + a_minus_c); j += b_plus_d; }
                }
            }
            st.x = x; st.j = j;
        } else if (st.mode == 2) {
            u32 p = st.p, step = st.fk_a, cur = st.x, j = st.j;
            while (j < j_end) {
                u64 row_base = (u64)j << logI;
                for (u32 x = cur; x < W; x += p) {
                    u64 rel = (row_base | (u64)x) - pos_lo;
                    push_c((u32)(rel >> GPU_BLK_BITS), (u32)(rel & GPU_BLK_MASK));
                }
                cur += step;
                if (cur >= p) cur -= p;
                j++;
            }
            st.x = cur; st.j = j;
        } else if (st.mode == 3) {
            u32 j = st.j;
            while (j < j_end) {
                u64 rel = (((u64)j << logI) | (u64)halfW) - pos_lo;
                push_c((u32)(rel >> GPU_BLK_BITS), (u32)(rel & GPU_BLK_MASK));
                j++;
            }
            st.j = j;
        }
    };

    // Emulate exact v3 5-stage compacted K4 pipeline (q64 + q96 Mont96 + q128 fallback)!
    auto flush_k4_emu = [&](const std::vector<DeviceSurvivor> &batch_survs) {
        if (batch_survs.empty()) return;
        bool global_ov = ((ov[OV_COARSE] | ov[OV_FINE] | ov[OV_HORIZ_BKT] |
                           ov[OV_ALWAYS_BKT] | ov[OV_SM_HORIZ]) != 0u);
        std::vector<DeviceCofacTask> tasks;
        std::vector<u32> done_q, q64, q96, q128;

        // K4a: TD + norm + PRP filter
        for (u32 si = 0; si < batch_survs.size(); si++) {
            DeviceCofacTask tk{};
            int rc = gpu_cofac_td_filter_one(
                dpp, sp, batch_survs[si], si,
                d_td_p[0].data(), d_td_r[0].data(), d_td_p[1].data(), d_td_r[1].data(),
                horiz_bkt[0].data(), (u32)horiz_bkt[0].size(),
                horiz_bkt[1].data(), (u32)horiz_bkt[1].size(),
                always_bkt[0].data(), (u32)always_bkt[0].size(),
                always_bkt[1].data(), (u32)always_bkt[1].size(),
                global_ov, tk);
            if (rc == 0) continue;
            u32 tid_slot = (u32)tasks.size();
            tasks.push_back(tk);
            if (rc == 1) done_q.push_back(tid_slot);
            else if (rc == 2) q64.push_back(tid_slot);
            else if (rc == 3) q96.push_back(tid_slot);
            else if (rc == 4) q128.push_back(tid_slot);
        }

        const int max_nc = std::max(ncurves[0], ncurves[1]);
        for (int round = 0; round < 8 && (!q64.empty() || !q96.empty() || !q128.empty()); round++) {
            std::vector<u32> next_q64, next_q96, next_q128, ecm128_q;
            auto route_rc = [&](int rc, u32 tid_slot) {
                if (rc == 1) done_q.push_back(tid_slot);
                else if (rc == 2) next_q64.push_back(tid_slot);
                else if (rc == 3) next_q96.push_back(tid_slot);
                else if (rc == 4) next_q128.push_back(tid_slot);
            };
            // K4b: split64
            for (u32 tid_slot : q64) {
                route_rc(gpu_cofac_split64_one(tasks[tid_slot], sp), tid_slot);
            }
            // K4c96: 3-limb Mont96 P-1/P+1 + 3-wave ECM96 + unified reduce
            if (!q96.empty()) {
                std::vector<u64> fac96(q96.size(), 0ULL);
                for (int method = 0; method < 2; method++) {
                    for (size_t ti = 0; ti < q96.size(); ti++) {
                        if (fac96[ti] != 0ULL) continue;
                        const auto &tk = tasks[q96[ti]];
                        u64 g = gpu_cofac_pm1_pp1_96_one(tk.rem[tk.active_side], method);
                        if (g > 1ULL) fac96[ti] = g;
                    }
                }
                if (max_nc > 0) {
                    const int w_starts[3] = {0, 2, 5};
                    const int w_ends[3]   = {std::min(2, max_nc), std::min(5, max_nc), max_nc};
                    for (int wi = 0; wi < 3; wi++) {
                        for (int ci = w_starts[wi]; ci < w_ends[wi]; ci++) {
                            for (size_t ti = 0; ti < q96.size(); ti++) {
                                if (fac96[ti] != 0ULL) continue;
                                const auto &tk = tasks[q96[ti]];
                                int s = (int)tk.active_side;
                                int mc = gpu_ecm128_ncurves(bitlen128(tk.rem[s]), sp.lpb[s], sp.ncurves[s]);
                                if (ci >= mc) continue;
                                u64 g = gpu_cofac_ecm96_one_curve(tk.rem[s], ci, sp.ecm_b1);
                                if (g > 1ULL) fac96[ti] = g;
                            }
                        }
                    }
                }
                for (size_t ti = 0; ti < q96.size(); ti++) {
                    if (fac96[ti] <= 1ULL) continue;
                    u32 tid_slot = q96[ti];
                    route_rc(gpu_cofac_reduce128_one(tasks[tid_slot], sp, fac96[ti]), tid_slot);
                }
            }
            // K4c128: Rare 97..127-bit fallback
            if (!q128.empty()) {
                for (u32 tid_slot : q128) {
                    int rc = gpu_cofac_pm1_pp1_128_one(tasks[tid_slot], sp);
                    if (rc == 5) ecm128_q.push_back(tid_slot);
                    else route_rc(rc, tid_slot);
                }
                if (!ecm128_q.empty() && max_nc > 0) {
                    std::vector<u64> ecm_fac(ecm128_q.size(), 0ULL);
                    const int w_starts[3] = {0, 2, 5};
                    const int w_ends[3]   = {std::min(2, max_nc), std::min(5, max_nc), max_nc};
                    for (int wi = 0; wi < 3; wi++) {
                        for (int ci = w_starts[wi]; ci < w_ends[wi]; ci++) {
                            for (size_t ti = 0; ti < ecm128_q.size(); ti++) {
                                if (ecm_fac[ti] != 0ULL) continue;
                                const auto &tk = tasks[ecm128_q[ti]];
                                int s = (int)tk.active_side;
                                int mc = gpu_ecm128_ncurves(bitlen128(tk.rem[s]), sp.lpb[s], sp.ncurves[s]);
                                if (ci >= mc) continue;
                                u64 g = gpu_cofac_ecm128_one_curve(tk.rem[s], ci, sp.ecm_b1);
                                if (g > 1ULL) ecm_fac[ti] = g;
                            }
                        }
                    }
                    for (size_t ti = 0; ti < ecm128_q.size(); ti++) {
                        if (ecm_fac[ti] <= 1ULL) continue;
                        u32 tid_slot = ecm128_q[ti];
                        route_rc(gpu_cofac_reduce128_one(tasks[tid_slot], sp, ecm_fac[ti]), tid_slot);
                    }
                }
            }
            q64.swap(next_q64);
            q96.swap(next_q96);
            q128.swap(next_q128);
        }

        // K4_emit
        for (u32 tid_slot : done_q) {
            DeviceRelation dr{};
            if (gpu_emit_relation_one(
                    dpp, sp, tasks[tid_slot], batch_survs[tasks[tid_slot].surv_idx],
                    d_td_p[0].data(), d_td_r[0].data(), d_td_p[1].data(), d_td_r[1].data(),
                    horiz_bkt[0].data(), (u32)horiz_bkt[0].size(),
                    horiz_bkt[1].data(), (u32)horiz_bkt[1].size(),
                    always_bkt[0].data(), (u32)always_bkt[0].size(),
                    always_bkt[1].data(), (u32)always_bkt[1].size(), dr)) {
                Relation rel;
                rel.a = dr.a;
                rel.b = dr.b;
                rel.p0.assign(dr.p0, dr.p0 + dr.n0);
                rel.p1.assign(dr.p1, dr.p1 + dr.n1);
                std::string err;
                if (!verify_relation(pp, rel, lpb[0], lpb[1], &err)) {
                    fprintf(stderr, "FAIL: GPU v3-emu relation failed verify_relation: %s\n", err.c_str());
                    std::exit(1);
                }
                rels.push_back(std::move(rel));
            }
        }
    };

    std::vector<DeviceSurvivor> batch_survs;
    u32 stripes_in_batch = 0;

    for (u32 blk_base = 0; blk_base < total_blocks; blk_base += stripe_blks) {
        u32 n_blks = std::min(stripe_blks, total_blocks - blk_base);
        u32 n_bands = (n_blks + GPU_BAND_BLOCKS - 1u) >> GPU_BAND_BITS;
        u64 pos_lo = (u64)blk_base << GPU_BLK_BITS;
        u64 pos_hi = std::min(total_pts, (u64)(blk_base + n_blks) << GPU_BLK_BITS);
        u32 j_lo = (u32)(pos_lo >> logI);
        u32 j_end = (u32)((pos_hi + W - 1u) >> logI);

        std::vector<u64> coarse((size_t)n_bands * coarse_cap);
        std::vector<u32> coarse_cnt(n_bands, 0u);
        std::vector<u32> fine_arena[2], sends[2];

        for (int side = 0; side < 2; side++) {
            std::fill(coarse_cnt.begin(), coarse_cnt.end(), 0u);
            if (single_stripe) {
                for (size_t idx = 0; idx < d_bfb[side].size(); idx++) {
                    int deg_kind = 0;
                    DeviceBPState st = gpu_transform_bucket_entry(d_bfb[side][idx], qb, sq_q, side, sqside, W, halfW, deg_kind);
                    if (deg_kind != 0) { record_deg(side, deg_kind, st.p); continue; }
                    if (st.mode == 0) continue;
                    walk_coarse_emu(st, 0u, j_end, 0ULL, coarse, coarse_cnt);
                }
            } else {
                for (size_t idx = 0; idx < d_bps[side].size(); idx++) {
                    walk_coarse_emu(d_bps[side][idx], j_lo, j_end, pos_lo, coarse, coarse_cnt);
                }
            }

            u32 n_sl = (u32)d_slices[side].size();
            fine_arena[side].assign((size_t)n_blks * fine_cap[side], 0u);
            sends[side].assign((size_t)n_blks * std::max(1u, n_sl), 0u);
            if (n_sl > 0) {
                std::vector<u32> s_cnt((size_t)GPU_BAND_BLOCKS * n_sl);
                for (u32 band = 0; band < n_bands; band++) {
                    std::fill(s_cnt.begin(), s_cnt.end(), 0u);
                    u32 bcnt = std::min(coarse_cnt[band], coarse_cap);
                    const u64 *bptr = coarse.data() + (size_t)band * coarse_cap;
                    for (u32 i = 0; i < bcnt; i++) {
                        u32 sub_blk = unpack_coarse_blk(bptr[i]) & GPU_BAND_MASK;
                        u32 si = unpack_coarse_slice(bptr[i]);
                        if (si < n_sl) s_cnt[sub_blk * n_sl + si]++;
                    }
                    for (u32 sub = 0; sub < GPU_BAND_BLOCKS; sub++) {
                        u32 blk = (band << GPU_BAND_BITS) + sub;
                        if (blk >= n_blks) break;
                        u32 run = 0;
                        for (u32 si = 0; si < n_sl; si++) {
                            u32 c = s_cnt[sub * n_sl + si];
                            s_cnt[sub * n_sl + si] = run;
                            run += c;
                            sends[side][(size_t)blk * n_sl + si] = std::min(run, fine_cap[side]);
                        }
                        if (run > fine_cap[side]) ov[OV_FINE]++;
                    }
                    for (u32 i = 0; i < bcnt; i++) {
                        u32 blk = unpack_coarse_blk(bptr[i]);
                        u32 sub = blk & GPU_BAND_MASK;
                        u32 si = unpack_coarse_slice(bptr[i]);
                        if (blk < n_blks && si < n_sl) {
                            u32 pos = s_cnt[sub * n_sl + si]++;
                            if (pos < fine_cap[side]) {
                                fine_arena[side][(size_t)blk * fine_cap[side] + pos] = unpack_fine_hit(bptr[i]);
                            }
                        }
                    }
                }
            }
        }

        // Kernel 3: 39.0 KB single-buffer SMEM sieve (Tier-1a chunk + Tier-1b + Tier-2 + s0_mask + batched u8 surv_map)
        alignas(64) u64 smem_raw[K3_SMEM_BYTES / 8];
        u8  *sbuf       = reinterpret_cast<u8 *>(smem_raw);
        u32 *sbuf32     = reinterpret_cast<u32 *>(smem_raw);
        u32 *s0_mask    = reinterpret_cast<u32 *>(sbuf + K3_OFF_S0_MASK);
        u8  *seg_thr    = sbuf + K3_OFF_SEG_THR;
        u16 *s_surv_pos = reinterpret_cast<u16 *>(sbuf + K3_OFF_SURV_POS);

        auto emu_sieve_side = [&](int side, u32 blk, u64 gpos_lo, u32 len, u32 j0_blk, u32 x0_blk, u32 j1_blk, u32 x1_blk) {
            bool fadd = (sp.fast_add_ok[side] != 0);
            // Tier-1a: chunk-owned 128-byte slices
            for (u32 tid = 0; tid < 256u; tid++) {
                u32 chunk_off = tid << 7;
                if (chunk_off >= len) continue;
                u32 chunk_len = std::min(128u, len - chunk_off);
                u64 c_gpos = gpos_lo + chunk_off;
                u32 j_c = (u32)(c_gpos >> logI);
                u32 x_lo = (u32)(c_gpos & (W - 1u));
                u8 *dst = sbuf + chunk_off;
                for (const auto &e : d_tiny[side]) {
                    u32 rx = fast_mod64((u64)e.start0 + (u64)j_c * (u64)e.step, e.m, e.fast_inv);
                    u32 d;
                    if (rx >= x_lo) {
                        d = rx - x_lo;
                    } else {
                        u32 rem = fast_mod64((u64)(x_lo - rx), e.m, e.fast_inv);
                        d = rem ? (e.m - rem) : 0u;
                    }
                    if (fadd) {
                        for (u32 lx = d; lx < chunk_len; lx += e.m) dst[lx] += e.logp;
                    } else {
                        for (u32 lx = d; lx < chunk_len; lx += e.m) {
                            u32 v = (u32)dst[lx] + (u32)e.logp;
                            dst[lx] = (v > 255u) ? 255u : (u8)v;
                        }
                    }
                }
            }
            // Tier-1b: medium primes
            for (const auto &e : d_med[side]) {
                u32 row_x = fast_mod64((u64)e.start0 + (u64)j0_blk * (u64)e.step, e.m, e.fast_inv);
                u32 off = 0;
                for (u32 j = j0_blk; j <= j1_blk; j++) {
                    u32 x_start = (j == j0_blk) ? x0_blk : 0u;
                    u32 x_end = (j == j1_blk) ? (x1_blk + 1u) : W;
                    u32 x;
                    if (row_x >= x_start) {
                        x = row_x;
                    } else {
                        u32 rem = fast_mod64((u64)(x_start - row_x), e.m, e.fast_inv);
                        x = x_start + (rem ? (e.m - rem) : 0u);
                    }
                    u32 row_len = x_end - x_start;
                    u32 lx = x - x_start;
                    if (fadd) {
                        for (; lx < row_len; lx += e.m) emu_smem_add_u8_fast(sbuf32, off + lx, e.logp);
                    } else {
                        for (; lx < row_len; lx += e.m) emu_smem_sat_add_u8(sbuf32, off + lx, e.logp);
                    }
                    off += row_len;
                    row_x += e.step;
                    if (row_x >= e.m) row_x -= e.m;
                }
            }
            // Tier-2: bucket slices
            const u32 *bdata = fine_arena[side].data() + (size_t)blk * fine_cap[side];
            u32 n_sl = (u32)d_slices[side].size();
            const u32 *se = sends[side].data() + (size_t)blk * std::max(1u, n_sl);
            u32 prev = 0;
            for (u32 si = 0; si < n_sl; si++) {
                u32 end = se[si];
                u8 lp = d_slices[side][si].logp;
                if (fadd) {
                    for (u32 k = prev; k < end; k++) emu_smem_add_u8_fast(sbuf32, bdata[k] & GPU_BLK_MASK, lp);
                } else {
                    for (u32 k = prev; k < end; k++) emu_smem_sat_add_u8(sbuf32, bdata[k] & GPU_BLK_MASK, lp);
                }
                prev = end;
            }
        };

        for (u32 blk = 0; blk < n_blks; blk++) {
            u64 gpos_lo = pos_lo + ((u64)blk << GPU_BLK_BITS);
            if (gpos_lo >= pos_hi) continue;
            u32 len = (u32)std::min<u64>(GPU_BLK_SIZE, pos_hi - gpos_lo);
            if (len == 0) continue;

            const u32 n_segs = (len + GPU_SEG_SIZE - 1u) >> GPU_SEG_BITS;
            const u32 j0_blk = (u32)(gpos_lo >> logI);
            const u32 x0_blk = (u32)(gpos_lo & (W - 1u));
            const u64 gpos_last = gpos_lo + (u64)(len - 1u);
            const u32 j1_blk = (u32)(gpos_last >> logI);
            const u32 x1_blk = (u32)(gpos_last & (W - 1u));

            // Pass 0: Side 0
            std::memset(sbuf, 0, GPU_BLK_SIZE);
            for (u32 seg = 0; seg < n_segs; seg++) {
                seg_thr[seg] = gpu_compute_one_segment_thr_side(
                    dpp, sp, 0, gpos_lo, len, seg,
                    sm_horiz[0].data(), (u32)sm_horiz[0].size(),
                    horiz_bkt[0].data(), (u32)horiz_bkt[0].size(),
                    always_bkt[0].data(), (u32)always_bkt[0].size());
            }
            emu_sieve_side(0, blk, gpos_lo, len, j0_blk, x0_blk, j1_blk, x1_blk);

            u32 any_s0 = 0u;
            for (u32 seg = 0; seg < n_segs; seg++) {
                u8 t0 = seg_thr[seg];
                u32 p0 = seg << GPU_SEG_BITS;
                u32 p1 = std::min(len, p0 + GPU_SEG_SIZE);
                u32 mask = 0u;
                for (u32 pos = p0; pos < p1; pos++) {
                    if (sbuf[pos] >= t0 && gpu_check_exact_point_side(
                            dpp, sp, 0, gpos_lo, pos, sbuf[pos],
                            sm_horiz[0].data(), (u32)sm_horiz[0].size(),
                            horiz_bkt[0].data(), (u32)horiz_bkt[0].size(),
                            always_bkt[0].data(), (u32)always_bkt[0].size())) {
                        mask |= (1u << (pos & 31u));
                    }
                }
                s0_mask[seg] = mask;
                any_s0 |= mask;
            }
            if (any_s0 == 0u) continue;

            // Pass 1: Side 1 (reuses sbuf & seg_thr)
            std::memset(sbuf, 0, GPU_BLK_SIZE);
            for (u32 seg = 0; seg < n_segs; seg++) {
                seg_thr[seg] = gpu_compute_one_segment_thr_side(
                    dpp, sp, 1, gpos_lo, len, seg,
                    sm_horiz[1].data(), (u32)sm_horiz[1].size(),
                    horiz_bkt[1].data(), (u32)horiz_bkt[1].size(),
                    always_bkt[1].data(), (u32)always_bkt[1].size());
            }
            emu_sieve_side(1, blk, gpos_lo, len, j0_blk, x0_blk, j1_blk, x1_blk);

            u32 n_surv = 0;
            for (u32 seg = 0; seg < n_segs; seg++) {
                u32 m = s0_mask[seg];
                if (!m) continue;
                u8 t1 = seg_thr[seg];
                u32 base_pos = seg << GPU_SEG_BITS;
                while (m != 0u) {
                    u32 bit = (u32)__builtin_ctz(m);
                    m &= (m - 1u);
                    u32 pos = base_pos | bit;
                    if (sbuf[pos] >= t1 && gpu_check_exact_point_side(
                            dpp, sp, 1, gpos_lo, pos, sbuf[pos],
                            sm_horiz[1].data(), (u32)sm_horiz[1].size(),
                            horiz_bkt[1].data(), (u32)horiz_bkt[1].size(),
                            always_bkt[1].data(), (u32)always_bkt[1].size())) {
                        if (n_surv < GPU_MAX_BLK_SURV) s_surv_pos[n_surv++] = (u16)pos;
                        else ov[OV_BLK_SURV]++;
                    }
                }
            }
            if (n_surv == 0) continue;

            // Pass 2: In-SM resieve (u8 surv_map in batches of 254, reusing sbuf!)
            size_t gbase = batch_survs.size();
            batch_survs.resize(gbase + n_surv);
            for (u32 b0 = 0; b0 < n_surv; b0 += GPU_RESIEVE_BATCH) {
                u32 bn = std::min(GPU_RESIEVE_BATCH, n_surv - b0);
                std::memset(sbuf, 0xff, GPU_BLK_SIZE);
                for (u32 idx = 0; idx < bn; idx++) {
                    sbuf[s_surv_pos[b0 + idx]] = (u8)idx;
                    batch_survs[gbase + b0 + idx].gpos = gpos_lo + s_surv_pos[b0 + idx];
                    batch_survs[gbase + b0 + idx].n_fb[0] = 0;
                    batch_survs[gbase + b0 + idx].n_fb[1] = 0;
                }
                for (int side = 0; side < 2; side++) {
                    const u32 *bdata = fine_arena[side].data() + (size_t)blk * fine_cap[side];
                    u32 n_sl = (u32)d_slices[side].size();
                    const u32 *se = sends[side].data() + (size_t)blk * std::max(1u, n_sl);
                    u32 prev = 0;
                    for (u32 si = 0; si < n_sl; si++) {
                        u32 end = se[si];
                        u32 slice_off = d_slices[side][si].offset;
                        for (u32 k = prev; k < end; k++) {
                            u32 fh = bdata[k];
                            u8 sid = sbuf[fh & GPU_BLK_MASK];
                            if (sid != 0xffu) {
                                u32 p = d_bfb[side][slice_off + (fh >> GPU_BLK_BITS)].p;
                                auto &sv = batch_survs[gbase + b0 + (size_t)sid];
                                u32 slot = sv.n_fb[side]++;
                                if (slot < GPU_MAX_SURV_FB) sv.fb_p[side][slot] = p;
                                else ov[OV_SURV_FB]++;
                            }
                        }
                        prev = end;
                    }
                    for (const auto &e : d_med[side]) {
                        if (!e.need_resieve) continue;
                        for (u32 idx = 0; idx < bn; idx++) {
                            u64 gsp = gpos_lo + s_surv_pos[b0 + idx];
                            u32 js = (u32)(gsp >> logI);
                            u32 xs = (u32)(gsp & (W - 1u));
                            u32 rx = fast_mod64((u64)e.start0 + (u64)js * (u64)e.step, e.m, e.fast_inv);
                            u32 diff = (xs >= rx) ? (xs - rx) : (rx - xs);
                            if (fast_mod64((u64)diff, e.m, e.fast_inv) == 0u) {
                                auto &sv = batch_survs[gbase + b0 + idx];
                                u32 slot = sv.n_fb[side]++;
                                if (slot < GPU_MAX_SURV_FB) sv.fb_p[side][slot] = e.m;
                                else ov[OV_SURV_FB]++;
                            }
                        }
                    }
                }
            }
        }

        stripes_in_batch++;
        bool is_last = (blk_base + stripe_blks >= total_blocks);
        if (stripes_in_batch >= 8u || is_last) {
            flush_k4_emu(batch_survs);
            batch_survs.clear();
            stripes_in_batch = 0;
        }
    }

    for (u32 k = 0; k < OV_COUNT; k++) out_ov_total += ov[k];
    return rels;
}

} // namespace

int main() {
    printf("=== las_gpu v3 Host-Emulation Pipeline Verification ===\n");
    const std::string poly_p = find_cp3_poly();
    if (poly_p.empty()) {
        fprintf(stderr, "FAIL: cp3_240.poly not found\n");
        return 1;
    }
    PolyPair pp = PolyPair::load(poly_p);

    // 1. CoarseHit / FineHit bit-packing boundary test
    {
        const u32 test_blks[4] = {0u, 1u, 2047u, 65535u};
        const u32 test_sls[4]  = {0u, 25u, 255u, 4095u};
        const u32 test_lids[4] = {0u, 1u, 32768u, 65535u};
        const u32 test_pos[4]  = {0u, 1u, 16384u, 32767u};
        for (u32 b : test_blks)
            for (u32 s : test_sls)
                for (u32 l : test_lids)
                    for (u32 p : test_pos) {
                        u64 h = pack_coarse_hit(b, s, l, p);
                        u32 fh = unpack_fine_hit(h);
                        if (unpack_coarse_blk(h) != b || unpack_coarse_slice(h) != s ||
                            unpack_fine_lid(fh) != l || unpack_fine_pos(fh) != p) {
                            fprintf(stderr, "FAIL: CoarseHit packing mismatch!\n");
                            return 1;
                        }
                    }
        printf("[PASS] 1. 64-bit CoarseHit & 32-bit FineHit bit-packing verified across all boundaries!\n");
    }

    // Build moderate FB with GPU v2 parameters (med_lim=32768, GPU_LOG_SCALE=0.75)
    const u32 lim_sm[2] = {2000000u, 4000000u};
    const int lpb[2] = {31, 32};
    const int mfb[2] = {90, 93};
    const double lam[2] = {2.85, 2.90};
    const int nc[2] = {10, 12};
    auto all_p4 = sieve_primes_upto(4000000u);
    SideFB fb_sm[2];
    fb_sm[0] = build_side_fb(pp, 0, lim_sm[0], GPU_MED_LIM_DEFAULT, 4096u, all_p4, 4, GPU_LOG_SCALE);
    fb_sm[1] = build_side_fb(pp, 1, lim_sm[1], GPU_MED_LIM_DEFAULT, 4096u, all_p4, 4, GPU_LOG_SCALE);

    // 2. Single-stripe vs forced multi-stripe (32 blks) vs sat-add parity on CP3-240 I=12
    {
        std::vector<std::pair<u64, u64>> sqs;
        for (u64 q = 21000001ULL; sqs.size() < 8; q += 2) {
            if (!is_prime64(q)) continue;
            auto rs = filter_galois_roots(find_poly_roots_mod(pp, 1, q), q, GaloisMode::AUTOM3_2G);
            for (u64 r : rs) sqs.push_back({q, r});
        }
        std::set<std::string> set_single, set_multi, set_sat;
        u64 ov_s = 0, ov_m = 0, ov_sat = 0;
        for (const auto &sq : sqs) {
            auto r1 = run_gpu_pipeline_emu(pp, fb_sm, GPU_TD_LIM_DEFAULT, sq.first, sq.second, 1, 12, lim_sm, lpb, mfb, lam, nc, 2048u, false, 0, 0, ov_s);
            auto r2 = run_gpu_pipeline_emu(pp, fb_sm, GPU_TD_LIM_DEFAULT, sq.first, sq.second, 1, 12, lim_sm, lpb, mfb, lam, nc, 32u, false, 0, 0, ov_m);
            auto r3 = run_gpu_pipeline_emu(pp, fb_sm, GPU_TD_LIM_DEFAULT, sq.first, sq.second, 1, 12, lim_sm, lpb, mfb, lam, nc, 2048u, true, 0, 0, ov_sat);
            for (const auto &r : r1) set_single.insert(r.to_cado_line());
            for (const auto &r : r2) set_multi.insert(r.to_cado_line());
            for (const auto &r : r3) set_sat.insert(r.to_cado_line());
        }
        if (ov_s != 0 || ov_m != 0 || ov_sat != 0 || set_single.empty() ||
            set_single != set_multi || set_single != set_sat) {
            fprintf(stderr, "FAIL: I=12 parity check (single=%zu multi=%zu sat=%zu ov=%llu,%llu,%llu)\n",
                    set_single.size(), set_multi.size(), set_sat.size(),
                    (unsigned long long)ov_s, (unsigned long long)ov_m, (unsigned long long)ov_sat);
            return 1;
        }
        printf("[PASS] 2. CP3-240 I=12 GPU v3 pipeline (%zu rels): single-stripe == multi-stripe(32) == sat-add, 0 overflows!\n",
               set_single.size());
    }

    // 3. Edge-case coverage: I=15, I=16, sqside=0, empty bucket_fb, forced OV_FINE!
    {
        u64 q_test = 2100001339ULL;
        auto rs1 = filter_galois_roots(find_poly_roots_mod(pp, 1, q_test), q_test, GaloisMode::AUTOM3_2G);
        u64 q0_test = 0;
        std::vector<u64> rs0;
        for (u64 q = 21000001ULL; rs0.empty(); q += 2) {
            if (!is_prime64(q)) continue;
            rs0 = filter_galois_roots(find_poly_roots_mod(pp, 0, q), q, GaloisMode::AUTOM3_2G);
            if (!rs0.empty()) q0_test = q;
        }
        if (rs1.empty() || rs0.empty()) {
            fprintf(stderr, "FAIL: could not find special-q roots for edge-case test\n");
            return 1;
        }
        u64 ov15 = 0, ov16 = 0, ov_s0 = 0, ov_empty = 0, ov_forced = 0, ov_td64 = 0;

        auto r15 = run_gpu_pipeline_emu(pp, fb_sm, GPU_TD_LIM_DEFAULT, q_test, rs1[0], 1, 15, lim_sm, lpb, mfb, lam, nc, 32u, false, 0, 64u, ov15);
        auto r16 = run_gpu_pipeline_emu(pp, fb_sm, GPU_TD_LIM_DEFAULT, q_test, rs1[0], 1, 16, lim_sm, lpb, mfb, lam, nc, 32u, false, 0, 32u, ov16);
        auto r_s0 = run_gpu_pipeline_emu(pp, fb_sm, GPU_TD_LIM_DEFAULT, q0_test, rs0[0], 0, 12, lim_sm, lpb, mfb, lam, nc, 2048u, false, 0, 128u, ov_s0);
        // td_lim = 64 (< GPU_TINY_LIM = 256): verifies primes in (64, 256] route to d_med and are resieved!
        auto r_td64 = run_gpu_pipeline_emu(pp, fb_sm, 64u, q_test, rs1[0], 1, 12, lim_sm, lpb, mfb, lam, nc, 2048u, false, 0, 128u, ov_td64);
        auto r_td2048 = run_gpu_pipeline_emu(pp, fb_sm, GPU_TD_LIM_DEFAULT, q_test, rs1[0], 1, 12, lim_sm, lpb, mfb, lam, nc, 2048u, false, 0, 128u, ov_td64);
        SideFB fb_empty[2];
        const u32 lim_tiny[2] = {2048u, 2048u};
        fb_empty[0] = build_side_fb(pp, 0, 2048u, 2048u, 4096u, all_p4, 2, GPU_LOG_SCALE);
        fb_empty[1] = build_side_fb(pp, 1, 2048u, 2048u, 4096u, all_p4, 2, GPU_LOG_SCALE);
        auto r_emp = run_gpu_pipeline_emu(pp, fb_empty, 2048u, q_test, rs1[0], 1, 12, lim_tiny, lpb, mfb, lam, nc, 2048u, false, 0, 128u, ov_empty);
        auto r_ov = run_gpu_pipeline_emu(pp, fb_sm, GPU_TD_LIM_DEFAULT, q_test, rs1[0], 1, 12, lim_sm, lpb, mfb, lam, nc, 2048u, false, 256u, 256u, ov_forced);

        if (ov15 != 0 || ov16 != 0 || ov_s0 != 0 || ov_empty != 0 || ov_td64 != 0 || ov_forced == 0 ||
            r_td64.size() != r_td2048.size()) {
            fprintf(stderr, "FAIL: edge-case overflow/td64 expectations failed (%llu,%llu,%llu,%llu,%llu,%llu td=%zu/%zu)\n",
                    (unsigned long long)ov15, (unsigned long long)ov16, (unsigned long long)ov_s0,
                    (unsigned long long)ov_empty, (unsigned long long)ov_td64, (unsigned long long)ov_forced,
                    r_td64.size(), r_td2048.size());
            return 1;
        }
        printf("[PASS] 3. Edge-case GPU v3 paths verified (I=15:%zu, I=16:%zu, sqside=0:%zu, td64:%zu, empty-FB:%zu, forced-OV:%zu rels, all 100%% valid)!\n",
               r15.size(), r16.size(), r_s0.size(), r_td64.size(), r_emp.size(), r_ov.size());
    }

    // 4. Exact CADO-NFS I=13 ground-truth parity on q=2100000263 & q=2100001339 (full 10M/16M FB!)
    {
        const u32 lim[2] = {10000000u, 16000000u};
        const double lam13[2] = {2.80, 2.85};
        const int nc13[2] = {10, 10};
        auto all_p = sieve_primes_upto(16000000u);
        SideFB fb[2];
        fb[0] = build_side_fb(pp, 0, lim[0], GPU_MED_LIM_DEFAULT, 4096u, all_p, 8, GPU_LOG_SCALE);
        fb[1] = build_side_fb(pp, 1, lim[1], GPU_MED_LIM_DEFAULT, 4096u, all_p, 8, GPU_LOG_SCALE);

        const u64 test_qs[2] = {2100000263ULL, 2100001339ULL};
        std::set<std::string> found_ab;
        u64 ov = 0;
        for (u64 q : test_qs) {
            auto rs = filter_galois_roots(find_poly_roots_mod(pp, 1, q), q, GaloisMode::AUTOM3_2G);
            for (u64 r : rs) {
                auto rels = run_gpu_pipeline_emu(pp, fb, GPU_TD_LIM_DEFAULT, q, r, 1, 13, lim, lpb, mfb, lam13, nc13, 2048u, false, 0, 0, ov);
                for (const auto &rel : rels) {
                    found_ab.insert(std::to_string(rel.a) + "," + std::to_string(rel.b));
                }
            }
        }
        if (ov != 0 || !found_ab.count("7443659,37569447") || !found_ab.count("13927326,16968565")) {
            fprintf(stderr, "FAIL: I=13 GPU v3-emu CADO parity failed (ov=%llu found=%zu)\n",
                    (unsigned long long)ov, found_ab.size());
            return 1;
        }
        printf("[PASS] 4. CP3-240 I=13 GPU v3 pipeline matched CADO-NFS ground truth (7443659,37569447) & (13927326,16968565) with 0 overflows!\n");
    }

    // 5. Direct Mont96 / ECM96 (sigma clamp + boundary moduli) AND >96-bit q128 fallback test!
    {
        const u128 mods[5] = {
            (((u128)1 << 96) - 1),
            (((u128)1 << 95) + 1),
            (((u128)1 << 64) + 1),
            (u128)3,
            (u128)1000000007ULL * 1000000009ULL * 1000000021ULL
        };
        for (u128 mod : mods) {
            Mont96 M96(u96::from_u128(mod), true);
            Mont128 M128(mod, true);
            u128 a = mod - 1;
            u128 b = (mod > 5) ? (mod - 2) : 1;
            u96 a96 = M96.to_u96(u96::from_u128(a)), b96 = M96.to_u96(u96::from_u128(b));
            u128 a128 = M128.to(a), b128 = M128.to(b);
            if (M96.from(M96.add(a96, b96)).to_u128() != M128.from(M128.add(a128, b128)) ||
                M96.from(M96.sub(a96, b96)).to_u128() != M128.from(M128.sub(a128, b128)) ||
                M96.from(M96.mul(a96, b96)).to_u128() != M128.from(M128.mul(a128, b128)) ||
                M96.from(M96.add(M96.halve(a96), M96.halve(a96))).to_u128() != a) {
                fprintf(stderr, "FAIL: Mont96 vs Mont128 boundary mismatch!\n");
                return 1;
            }
        }
        // Test ECM96 across wide sigma values including out-of-range clamping (0, 5, 150, 300, 9999)
        u128 comp90 = (u128)1000000007ULL * 1000000009ULL * 1000000021ULL;
        Mont96 M90(u96::from_u128(comp90), true);
        const u64 test_sigmas[7] = {0, 5, 6, 11, 150, 300, 9999};
        bool any_split90 = false;
        for (u64 sig : test_sigmas) {
            u64 g = ecm_suyama_curve_96(M90, sig, 210u, 2100u);
            if (g > 1ULL) {
                if (comp90 % (u128)g != 0 || (u128)g >= comp90) {
                    fprintf(stderr, "FAIL: ecm_suyama_curve_96 invalid divisor for sigma=%llu\n", (unsigned long long)sig);
                    return 1;
                }
                any_split90 = true;
            }
        }
        if (!any_split90) {
            for (u64 sig = 7; sig < 30 && !any_split90; sig++) {
                u64 g = ecm_suyama_curve_96(M90, sig, 210u, 2100u);
                if (g > 1ULL && comp90 % (u128)g == 0 && (u128)g < comp90) any_split90 = true;
            }
        }
        if (!any_split90) {
            fprintf(stderr, "FAIL: ecm_suyama_curve_96 failed to split 90-bit 3LP composite!\n");
            return 1;
        }
        // Also verify true 96-bit (bitlen == 96) comp96 splits via ECM96 curves 0..23 & comp_pm splits via P-1 + P+1!
        u128 comp96 = (u128)3800000003ULL * (u128)3800000041ULL * (u128)3800000051ULL;
        u32 ecm96_splits = 0;
        for (int ci = 0; ci < 24; ci++) {
            u64 g = gpu_cofac_ecm96_one_curve(comp96, ci, 315u);
            if (g > 1ULL && comp96 % (u128)g == 0 && (u128)g < comp96) ecm96_splits++;
        }
        u128 comp_pm = (u128)2909907001ULL * (u128)2939006069ULL * (u128)3800000003ULL;
        u64 gpm1 = gpu_cofac_pm1_pp1_96_one(comp_pm, 0);
        u64 gpp1 = gpu_cofac_pm1_pp1_96_one(comp_pm, 1);
        if (bitlen128(comp96) != 96 || ecm96_splits == 0 ||
            gpm1 <= 1ULL || comp_pm % (u128)gpm1 != 0 ||
            gpp1 <= 1ULL || comp_pm % (u128)gpp1 != 0) {
            fprintf(stderr, "FAIL: 96-bit ECM96 (%u) or comp_pm P-1(%llu)/P+1(%llu) check failed!\n",
                    ecm96_splits, (unsigned long long)gpm1, (unsigned long long)gpp1);
            return 1;
        }
        // Test >96-bit q128 routing + fallback pipeline on a 100-bit 3-prime product (34b x 34b x 34b)
        const u64 qA = 10000000019ULL; // 34-bit prime
        const u64 qB = 10000000033ULL; // 34-bit prime
        const u64 qC = 10000000061ULL; // 34-bit prime -> ~100-bit product > 2^96!
        u128 comp100 = (u128)qA * (u128)qB * (u128)qC;
        if (gpu_route_rem(comp100) != 4 || gpu_route_rem(comp90) != 3 || gpu_route_rem((u128)qA * 3) != 2) {
            fprintf(stderr, "FAIL: gpu_route_rem classification mismatch!\n");
            return 1;
        }
        DeviceSieveParams sp128{};
        sp128.lpb[0] = 35; sp128.lpb[1] = 35;
        sp128.mfb[0] = 105; sp128.mfb[1] = 105;
        sp128.ncurves[0] = 24; sp128.ncurves[1] = 24;
        sp128.ecm_b1 = 315u;
        DeviceCofacTask tk128{};
        tk128.rem[0] = 1; tk128.rem[1] = comp100;
        tk128.eff_min_p[0] = 1000; tk128.eff_min_p[1] = 1000;
        tk128.done_mask = 1u; tk128.active_side = 1u;
        int rc = gpu_cofac_pm1_pp1_128_one(tk128, sp128);
        if (rc == 5) {
            u64 g = 0;
            for (int ci = 0; ci < 24 && g == 0; ci++) {
                g = gpu_cofac_ecm128_one_curve(tk128.rem[1], ci, sp128.ecm_b1);
            }
            if (g <= 1ULL) {
                fprintf(stderr, "FAIL: q128 fallback ECM128 failed to split 100-bit 3LP!\n");
                return 1;
            }
            rc = gpu_cofac_reduce128_one(tk128, sp128, g);
        }
        if (rc == 2) rc = gpu_cofac_split64_one(tk128, sp128);
        else if (rc == 3) {
            u64 g2 = 0;
            for (int m = 0; m < 2 && g2 == 0; m++) g2 = gpu_cofac_pm1_pp1_96_one(tk128.rem[1], m);
            for (int ci = 0; ci < 24 && g2 == 0; ci++) g2 = gpu_cofac_ecm96_one_curve(tk128.rem[1], ci, sp128.ecm_b1);
            rc = gpu_cofac_reduce128_one(tk128, sp128, g2);
            if (rc == 2) rc = gpu_cofac_split64_one(tk128, sp128);
        }
        if (rc != 1 || tk128.n_lp[1] != 3) {
            fprintf(stderr, "FAIL: q128 fallback pipeline did not finish 100-bit 3LP (rc=%d n_lp=%u)\n",
                    rc, (unsigned)tk128.n_lp[1]);
            return 1;
        }
        printf("[PASS] 5. Mont96 boundary/ECM96 sigma-clamp AND 100-bit q128->q96/q64 fallback pipeline verified!\n");
    }

    printf("=== ALL GPU v3 HOST-EMULATION TESTS PASSED ===\n");
    return 0;
}
