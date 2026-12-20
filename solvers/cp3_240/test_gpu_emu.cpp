// Host-emulation verification harness for the 4-stage CUDA GPU pipeline in las_gpu_kernels.h / las_gpu.cu.
// Executes the EXACT 2-level coarse->fine bucketing, 32 KB SM-shared-memory block sieve (both fast u32-word
// atomicAdd and saturating byte-CAS paths), in-place surv_map resieve, and DeviceSurvivor->DeviceRelation
// cofactorizer on CPU across I=12, I=13, I=15 (sh_row_to_blk==0), I=16 (W > BLK_SIZE), sqside=0,
// empty bucket_fb, and forced buffer overflow (verifying zero composite corruption under verify_relation!).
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

// Run the exact 4-kernel GPU pipeline in CPU host emulation on one special-q!
static std::vector<Relation> run_gpu_pipeline_emu(
    const PolyPair &pp, const SideFB fb[2],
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
    std::vector<DeviceSmallTDPrime> d_td_p[2];
    std::vector<u32> d_td_r[2];
    std::vector<DeviceSmallLatPrime> d_sm[2];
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
        sp.slack[side] = std::min((double)mfb[side], lambda[side] * (double)lpb[side]) + 1.8;
        double max_ln = max_log2_norm_upper_bound(pp, side, qb, halfW, J);
        sp.fast_add_ok[side] = (!force_sat_add && pp.deg[side] >= 2 && max_ln <= 198.0) ? 1 : 0;
        sp.content_truncated[side] = (fb[side].content_primes.size() > GPU_MAX_CONTENT) ? 1 : 0;
        sp.n_content[side] = (u32)std::min<size_t>(fb[side].content_primes.size(), GPU_MAX_CONTENT);
        for (u32 k = 0; k < sp.n_content[side]; k++) sp.content_primes[side][k] = fb[side].content_primes[k];

        if (force_fine_cap > 0) {
            fine_cap[side] = force_fine_cap;
        } else {
            fine_cap[side] = (u32)std::ceil(fb[side].expected_hits_per_pt * (double)GPU_BLK_SIZE * 1.45) + 4096u;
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
        size_t i = 0;
        const auto &sfb = fb[side].small_fb;
        while (i < sfb.size()) {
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

        u32 n_smh = 0;
        for (const auto &e : fb[side].small_fb) {
            if (side == sqside && (u64)e.p == sq_q) continue;
            u32 r_lat = 0;
            int rc = transform_small_root_mod(e.p, e.r, qb, r_lat);
            if (rc == 1) d_sm[side].push_back({e.p, r_lat, (u32)(halfW % e.p), e.logp, {0, 0, 0}});
            else if (rc == 0 && n_smh < GPU_MAX_HORIZ_SM) sp.sm_horiz[side][n_smh++] = {e.p, e.logp, {0, 0, 0}};
        }
        for (const auto &e : fb[side].pow_fb) {
            if (side == sqside && sq_q <= e.pk && (e.pk % sq_q) == 0) continue;
            u32 r_lat = 0;
            int rc = transform_small_root_mod(e.pk, e.r, qb, r_lat);
            if (rc == 1) d_sm[side].push_back({e.pk, r_lat, (u32)(halfW % e.pk), e.logp, {0, 0, 0}});
            else if (rc == 0 && n_smh < GPU_MAX_HORIZ_SM) sp.sm_horiz[side][n_smh++] = {e.pk, e.logp, {0, 0, 0}};
        }
        sp.n_sm[side] = (u32)d_sm[side].size();
        sp.n_sm_horiz[side] = n_smh;
    }

    double max_hpp = std::max(fb[0].expected_hits_per_pt, fb[1].expected_hits_per_pt);
    u32 coarse_cap = (u32)std::ceil(max_hpp * (double)(GPU_BAND_BLOCKS * GPU_BLK_SIZE) * 1.45) + 65536u;
    coarse_cap = (coarse_cap + 255u) & ~255u;

    const bool single_stripe = (total_blocks <= stripe_blocks_limit);
    u32 blocks_per_row = (W >= GPU_BLK_SIZE) ? (W >> GPU_BLK_BITS) : 1u;
    u32 stripe_blks = single_stripe ? total_blocks : stripe_blocks_limit;
    if (!single_stripe) {
        if (stripe_blks % blocks_per_row != 0) stripe_blks -= (stripe_blks % blocks_per_row);
        if (stripe_blks < blocks_per_row) stripe_blks = blocks_per_row;
    }

    std::vector<DeviceBPState> d_bps[2];
    std::vector<u32> horiz_bkt[2], always_bkt[2];
    u32 ov[OV_COUNT] = {};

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

        // Kernel 3: 32 KB block sieve + segment scan + in-SM surv_map resieve (8-byte aligned u64 backing!)
        std::vector<DeviceSurvivor> stripe_survs;
        alignas(64) u64 smem_raw[K3_SMEM_BYTES / 8];
        u8 *smem = reinterpret_cast<u8 *>(smem_raw);
        for (u32 blk = 0; blk < n_blks; blk++) {
            u64 gpos_lo = pos_lo + ((u64)blk << GPU_BLK_BITS);
            if (gpos_lo >= pos_hi) continue;
            u32 len = (u32)std::min<u64>(GPU_BLK_SIZE, pos_hi - gpos_lo);
            if (len == 0) continue;

            u8 *sbuf0 = smem;
            u8 *sbuf1 = smem + GPU_BLK_SIZE;
            u8 *seg_thr0 = smem + 2u * GPU_BLK_SIZE;
            u8 *seg_thr1 = seg_thr0 + GPU_N_SEGS;
            u16 *s_surv_pos = reinterpret_cast<u16 *>(seg_thr1 + GPU_N_SEGS);

            std::memset(smem_raw, 0, 2u * GPU_BLK_SIZE);
            u32 n_segs = (len + GPU_SEG_SIZE - 1u) >> GPU_SEG_BITS;
            for (u32 seg = 0; seg < n_segs; seg++) {
                gpu_compute_one_segment_thr(dpp, sp, gpos_lo, len, seg,
                                            horiz_bkt[0].data(), (u32)horiz_bkt[0].size(),
                                            horiz_bkt[1].data(), (u32)horiz_bkt[1].size(),
                                            always_bkt[0].data(), (u32)always_bkt[0].size(),
                                            always_bkt[1].data(), (u32)always_bkt[1].size(),
                                            seg_thr0[seg], seg_thr1[seg]);
            }

            u32 j0_blk = (u32)(gpos_lo >> logI);
            u32 x0_blk = (u32)(gpos_lo & (W - 1u));
            u64 gpos_last = gpos_lo + (u64)(len - 1u);
            u32 j1_blk = (u32)(gpos_last >> logI);
            u32 x1_blk = (u32)(gpos_last & (W - 1u));

            for (int side = 0; side < 2; side++) {
                u32 *sbuf32 = reinterpret_cast<u32 *>(side == 0 ? sbuf0 : sbuf1);
                bool fadd = (sp.fast_add_ok[side] != 0);
                for (const auto &p_ent : d_sm[side]) {
                    u32 m = p_ent.m, stp = p_ent.step;
                    u8 lp = p_ent.logp;
                    u32 row_x = (u32)(((u64)p_ent.start0 + (u64)j0_blk * (u64)stp) % (u64)m);
                    u32 off = 0;
                    for (u32 j = j0_blk; j <= j1_blk; j++) {
                        u32 x_start = (j == j0_blk) ? x0_blk : 0u;
                        u32 x_end = (j == j1_blk) ? (x1_blk + 1u) : W;
                        u32 x = (row_x >= x_start) ? row_x : (row_x + ((x_start - row_x + m - 1u) / m) * m);
                        u32 row_len = x_end - x_start;
                        u32 lx = x - x_start;
                        if (fadd) {
                            for (; lx < row_len; lx += m) emu_smem_add_u8_fast(sbuf32, off + lx, lp);
                        } else {
                            for (; lx < row_len; lx += m) emu_smem_sat_add_u8(sbuf32, off + lx, lp);
                        }
                        off += row_len;
                        row_x += stp;
                        if (row_x >= m) row_x -= m;
                    }
                }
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
            }

            u32 n_surv = 0;
            for (u32 pos = 0; pos < len; pos++) {
                u32 seg = pos >> GPU_SEG_BITS;
                if (sbuf0[pos] >= seg_thr0[seg] && sbuf1[pos] >= seg_thr1[seg]) {
                    if (gpu_check_exact_point(dpp, sp, gpos_lo, pos, sbuf0[pos], sbuf1[pos],
                                              horiz_bkt[0].data(), (u32)horiz_bkt[0].size(),
                                              horiz_bkt[1].data(), (u32)horiz_bkt[1].size(),
                                              always_bkt[0].data(), (u32)always_bkt[0].size(),
                                              always_bkt[1].data(), (u32)always_bkt[1].size())) {
                        if (n_surv < GPU_MAX_BLK_SURV) s_surv_pos[n_surv++] = (u16)pos;
                        else ov[OV_BLK_SURV]++;
                    }
                }
            }
            if (n_surv == 0) continue;

            std::memset(smem_raw, 0xff, GPU_BLK_SIZE * 2u);
            i16 *surv_map = reinterpret_cast<i16 *>(smem_raw);
            size_t gbase = stripe_survs.size();
            stripe_survs.resize(gbase + n_surv);
            for (u32 idx = 0; idx < n_surv; idx++) {
                surv_map[s_surv_pos[idx]] = (i16)idx;
                stripe_survs[gbase + idx].gpos = gpos_lo + s_surv_pos[idx];
                stripe_survs[gbase + idx].n_fb[0] = 0;
                stripe_survs[gbase + idx].n_fb[1] = 0;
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
                        i16 sid = surv_map[fh & GPU_BLK_MASK];
                        if (sid >= 0) {
                            u32 p = d_bfb[side][slice_off + (fh >> GPU_BLK_BITS)].p;
                            auto &sv = stripe_survs[gbase + (size_t)sid];
                            u32 slot = sv.n_fb[side]++;
                            if (slot < GPU_MAX_SURV_FB) sv.fb_p[side][slot] = p;
                            else ov[OV_SURV_FB]++;
                        }
                    }
                    prev = end;
                }
            }
        }

        // Kernel 4: Fused GPU Cofactorizer (with safe overflow min_p fallback!)
        bool global_strip_ov = ((ov[OV_COARSE] | ov[OV_FINE] | ov[OV_HORIZ_BKT] | ov[OV_ALWAYS_BKT]) != 0u);
        for (const auto &sv : stripe_survs) {
            DeviceRelation dr{};
            if (gpu_cofac_one_survivor(
                    dpp, sp, sv,
                    d_td_p[0].data(), d_td_r[0].data(), d_td_p[1].data(), d_td_r[1].data(),
                    horiz_bkt[0].data(), (u32)horiz_bkt[0].size(),
                    horiz_bkt[1].data(), (u32)horiz_bkt[1].size(),
                    always_bkt[0].data(), (u32)always_bkt[0].size(),
                    always_bkt[1].data(), (u32)always_bkt[1].size(),
                    global_strip_ov, dr)) {
                Relation rel;
                rel.a = dr.a;
                rel.b = dr.b;
                rel.p0.assign(dr.p0, dr.p0 + dr.n0);
                rel.p1.assign(dr.p1, dr.p1 + dr.n1);
                // Verify DeviceRelation is ALREADY sorted and 100% algebraically exact!
                std::string err;
                if (!verify_relation(pp, rel, lpb[0], lpb[1], &err)) {
                    fprintf(stderr, "FAIL: GPU-emu relation failed verify_relation: %s\n", err.c_str());
                    std::exit(1);
                }
                rels.push_back(std::move(rel));
            }
        }
    }

    for (u32 k = 0; k < OV_COUNT; k++) out_ov_total += ov[k];
    return rels;
}

} // namespace

int main() {
    printf("=== las_gpu Host-Emulation Pipeline Verification ===\n");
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

    // Build moderate FB for fast multi-mode coverage tests
    const u32 lim_sm[2] = {2000000u, 4000000u};
    const int lpb[2] = {31, 32};
    const int mfb[2] = {90, 93};
    const double lam[2] = {2.85, 2.90};
    const int nc[2] = {10, 12};
    auto all_p4 = sieve_primes_upto(4000000u);
    SideFB fb_sm[2];
    fb_sm[0] = build_side_fb(pp, 0, lim_sm[0], 2048u, 4096u, all_p4, 4);
    fb_sm[1] = build_side_fb(pp, 1, lim_sm[1], 2048u, 4096u, all_p4, 4);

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
            auto r1 = run_gpu_pipeline_emu(pp, fb_sm, sq.first, sq.second, 1, 12, lim_sm, lpb, mfb, lam, nc, 2048u, false, 0, 0, ov_s);
            auto r2 = run_gpu_pipeline_emu(pp, fb_sm, sq.first, sq.second, 1, 12, lim_sm, lpb, mfb, lam, nc, 32u, false, 0, 0, ov_m);
            auto r3 = run_gpu_pipeline_emu(pp, fb_sm, sq.first, sq.second, 1, 12, lim_sm, lpb, mfb, lam, nc, 2048u, true, 0, 0, ov_sat);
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
        printf("[PASS] 2. CP3-240 I=12 GPU pipeline (%zu rels): single-stripe == multi-stripe(32) == sat-add, 0 overflows!\n",
               set_single.size());
    }

    // 3. Edge-case coverage: I=15 (sh_row_to_blk==0), I=16 (W > BLK_SIZE), sqside=0, empty bucket_fb, forced OV_FINE!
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
        u64 ov15 = 0, ov16 = 0, ov_s0 = 0, ov_empty = 0, ov_forced = 0;

        // I=15 (W == BLK_SIZE, sh_row_to_blk == 0, multi-stripe 32 blks, capped J=64 rows)
        auto r15 = run_gpu_pipeline_emu(pp, fb_sm, q_test, rs1[0], 1, 15, lim_sm, lpb, mfb, lam, nc, 32u, false, 0, 64u, ov15);
        // I=16 (W == 65536 > BLK_SIZE, sh_row_to_blk == -1, 2 blocks/row, multi-stripe 32 blks, capped J=32 rows)
        auto r16 = run_gpu_pipeline_emu(pp, fb_sm, q_test, rs1[0], 1, 16, lim_sm, lpb, mfb, lam, nc, 32u, false, 0, 32u, ov16);
        // sqside = 0
        auto r_s0 = run_gpu_pipeline_emu(pp, fb_sm, q0_test, rs0[0], 0, 12, lim_sm, lpb, mfb, lam, nc, 2048u, false, 0, 128u, ov_s0);
        // Empty bucket_fb (lim == small_lim == 2048 -> n_slices == 0)
        SideFB fb_empty[2];
        const u32 lim_tiny[2] = {2048u, 2048u};
        fb_empty[0] = build_side_fb(pp, 0, 2048u, 2048u, 4096u, all_p4, 2);
        fb_empty[1] = build_side_fb(pp, 1, 2048u, 2048u, 4096u, all_p4, 2);
        auto r_emp = run_gpu_pipeline_emu(pp, fb_empty, q_test, rs1[0], 1, 12, lim_tiny, lpb, mfb, lam, nc, 2048u, false, 0, 128u, ov_empty);
        // Forced OV_FINE overflow (fine_cap = 512 hits/blk!) -> MUST trigger safe min_p fallback & emit 0 corrupt rels!
        auto r_ov = run_gpu_pipeline_emu(pp, fb_sm, q_test, rs1[0], 1, 12, lim_sm, lpb, mfb, lam, nc, 2048u, false, 512u, 256u, ov_forced);

        if (ov15 != 0 || ov16 != 0 || ov_s0 != 0 || ov_empty != 0 || ov_forced == 0) {
            fprintf(stderr, "FAIL: edge-case overflow expectations failed (%llu,%llu,%llu,%llu,%llu)\n",
                    (unsigned long long)ov15, (unsigned long long)ov16, (unsigned long long)ov_s0,
                    (unsigned long long)ov_empty, (unsigned long long)ov_forced);
            return 1;
        }
        printf("[PASS] 3. Edge-case GPU paths verified (I=15:%zu, I=16:%zu, sqside=0:%zu, empty-FB:%zu, forced-OV:%zu rels, all 100%% valid)!\n",
               r15.size(), r16.size(), r_s0.size(), r_emp.size(), r_ov.size());
    }

    // 4. Exact CADO-NFS I=13 ground-truth parity on q=2100000263 & q=2100001339 (full 10M/16M FB!)
    {
        const u32 lim[2] = {10000000u, 16000000u};
        const double lam13[2] = {2.80, 2.85};
        const int nc13[2] = {10, 10};
        auto all_p = sieve_primes_upto(16000000u);
        SideFB fb[2];
        fb[0] = build_side_fb(pp, 0, lim[0], 2048u, 4096u, all_p, 8);
        fb[1] = build_side_fb(pp, 1, lim[1], 2048u, 4096u, all_p, 8);

        const u64 test_qs[2] = {2100000263ULL, 2100001339ULL};
        std::set<std::string> found_ab;
        u64 ov = 0;
        for (u64 q : test_qs) {
            auto rs = filter_galois_roots(find_poly_roots_mod(pp, 1, q), q, GaloisMode::AUTOM3_2G);
            for (u64 r : rs) {
                auto rels = run_gpu_pipeline_emu(pp, fb, q, r, 1, 13, lim, lpb, mfb, lam13, nc13, 2048u, false, 0, 0, ov);
                for (const auto &rel : rels) {
                    found_ab.insert(std::to_string(rel.a) + "," + std::to_string(rel.b));
                }
            }
        }
        if (ov != 0 || !found_ab.count("7443659,37569447") || !found_ab.count("13927326,16968565")) {
            fprintf(stderr, "FAIL: I=13 GPU-emu CADO parity failed (ov=%llu found=%zu)\n",
                    (unsigned long long)ov, found_ab.size());
            return 1;
        }
        printf("[PASS] 4. CP3-240 I=13 GPU pipeline matched CADO-NFS ground truth (7443659,37569447) & (13927326,16968565) with 0 overflows!\n");
    }

    printf("=== ALL GPU HOST-EMULATION TESTS PASSED ===\n");
    return 0;
}
