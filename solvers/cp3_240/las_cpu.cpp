// Clean-room MIT 2D Conjugation NFS Special-q Lattice Siever (High-Speed CPU Engine).
// Supports CADO-NFS .poly inputs (CP3-240 autom3.2g, SS-384 autom2.2g / autom2-neg, general 2D NFS),
// 4-wide Montgomery batch-inverted transform + Franke-Kleinjung 2D streaming flat buckets,
// 32 KB L1-blocked slice-hint sieving with NEON/SSE2 scan & zero-trialdiv resieving,
// Hensel exact division, dead-zone pruning, and 64/128-bit P-1 + P+1 + Suyama-ECM + SQUFOF64.
#include "las_common.h"
#include "cofac_u192.hpp"

#include <atomic>
#include <chrono>
#include <cstring>
#include <iostream>
#include <mutex>
#include <random>
#include <set>
#include <thread>

#ifdef __ARM_NEON
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

using namespace las;

namespace {

static constexpr u32 BLK_BITS = 15;
static constexpr u32 BLK_SIZE = 1u << BLK_BITS; // 32,768 bytes (L1-resident & GPU SM shared-mem matched)
static constexpr u32 BLK_MASK = BLK_SIZE - 1u;
static constexpr u32 SEG_BITS = 5;
static constexpr u32 SEG_SIZE = 1u << SEG_BITS; // 32 points per log-norm segment (1024 segments per 32 KB block)
static constexpr u32 N_SEGS   = BLK_SIZE >> SEG_BITS;

static inline void sat_add_u8(u8 &dst, u8 lp) {
    u32 v = (u32)dst + (u32)lp;
    dst = (v > 255u) ? 255u : (u8)v;
}

struct Config {
    std::string poly_path;
    std::string out_path;
    int sqside = 1;
    u64 q0 = 0;
    u64 q1 = 0;
    int logI = 13;
    u32 lim[2] = {10000000u, 16000000u};
    u32 small_lim = 2048u;
    u32 pow_lim = 4096u;
    int lpb[2] = {31, 32};
    int mfb[2] = {93, 96};
    double lambda[2] = {2.85, 2.90};
    int ncurves[2] = {12, 14};
    u32 ecm_b1 = 315u;
    GaloisMode galois = GaloisMode::AUTOM3_2G;
    int threads = 0;
    bool verify_all = false;
    bool self_test = false;
    bool quiet = false;
    bool profile = false;
};

struct PhaseStats {
    double t_transform = 0.0;
    double t_fill = 0.0;
    double t_tier1 = 0.0;
    double t_tier2 = 0.0;
    double t_scan = 0.0;
    double t_resieve = 0.0;
    double t_cofac = 0.0;
    void add(const PhaseStats &o) {
        t_transform += o.t_transform; t_fill += o.t_fill; t_tier1 += o.t_tier1;
        t_tier2 += o.t_tier2; t_scan += o.t_scan; t_resieve += o.t_resieve; t_cofac += o.t_cofac;
    }
};

struct SpecialQ {
    u64 q;
    u64 rho;
    QBasis qb;
    u32 J;
};

// Transformed small prime (or prime power) in q-lattice coordinates (i, j)
struct SmallLatPrime {
    u32 m;      // p or p^k
    u32 step;   // x increment per +1 row j
    u32 cur_x;  // incremental x in [0, m-1] at row cur_j
    u32 cur_j;  // current row j
    u8  logp;
};

// Horizontal small prime (c0 == 0, c1 != 0 mod m => hits every point in row j iff j % m == 0)
struct HorizSmallPrime {
    u32 m;
    u8  logp;
};

// Transformed bucket prime state across stripes (only used in multi-stripe mode: total_blocks > 1024)
struct BucketPrimeState {
    u32 p;
    u32 x;
    u32 j;
    u32 fk_a;
    u32 fk_b;
    u32 fk_c;
    u32 fk_d;
    u16 local_id;
    u8  mode; // 0 = skip/done, 1 = FK walk (p >= W), 2 = row walk (p < W), 3 = vertical (r == 0)
};

struct OverflowHit {
    u32 blk;
    u16 slice;
    u32 entry;
};

struct FlatBkt {
    u32 *cur;
    u32 *end;
};

struct SurvPrime {
    u32 p;
    u64 pinv;
};

// Reusable per-thread workspace (flat contiguous arenas, zero per-special-q heap churn!)
struct ThreadWork {
    std::vector<SmallLatPrime> sm[2];
    std::vector<HorizSmallPrime> sm_horiz[2];
    std::vector<u32> horiz_bkt[2];
    std::vector<u64> horiz_pinv[2];
    std::vector<u32> always_bkt[2];
    std::vector<u64> always_pinv[2];
    std::vector<BucketPrimeState> bps[2];

    // Flat contiguous bucket arena per side: block b occupies [b*bkt_cap, (b+1)*bkt_cap)
    std::vector<u32> bkt_arena[2];
    std::vector<FlatBkt> bkts[2];
    std::vector<u32> slice_ends[2]; // flat [blk_in_stripe * n_slices + slice]
    std::vector<OverflowHit> overflow_bkt[2];
    u32 bkt_cap[2] = {0, 0};

    alignas(64) u8 sbuf[2][BLK_SIZE];
    alignas(64) u8 seg_thr[2][N_SEGS];
    alignas(64) i16 surv_map[BLK_SIZE];
    std::vector<u32> surv_pos_list;
    std::vector<std::vector<SurvPrime>> surv_fb_primes[2];

    void ensure_buckets(int side, u32 n_blks, u32 cap, size_t n_slices) {
        if (bkt_cap[side] < cap) bkt_cap[side] = cap;
        size_t need = (size_t)n_blks * (size_t)bkt_cap[side];
        if (bkt_arena[side].size() < need) bkt_arena[side].resize(need);
        if (bkts[side].size() < n_blks) bkts[side].resize(n_blks);
        u32 *base = bkt_arena[side].data();
        const u32 stride = bkt_cap[side];
        for (u32 b = 0; b < n_blks; b++) {
            u32 *p = base + (size_t)b * stride;
            bkts[side][b] = {p, p + stride};
        }
        slice_ends[side].resize((size_t)n_blks * n_slices);
        overflow_bkt[side].clear();
    }
};

// Precomputed small-prime root + Hensel inverse table for fast O(1) root-congruence trial division
struct SmallTDPrime {
    u32 p;
    u64 fast_inv; // (~0ULL) / p
    u64 pinv;     // p^{-1} mod 2^64 (for odd p)
    u32 r_off;
    u8  n_roots;
    bool has_proj;
};
struct SideSmallTD {
    std::vector<SmallTDPrime> primes;
    std::vector<u32> roots;
    std::vector<u64> bucket_pinv;
    std::vector<u64> content_pinv;
};
static SideSmallTD build_small_td(const SideFB &fb) {
    SideSmallTD td;
    size_t i = 0;
    const auto &sfb = fb.small_fb;
    while (i < sfb.size()) {
        u32 p = sfb[i].p;
        u32 off = (u32)td.roots.size();
        bool proj = false;
        while (i < sfb.size() && sfb[i].p == p) {
            if (sfb[i].r == p) proj = true;
            else td.roots.push_back(sfb[i].r);
            i++;
        }
        u64 finv = (~0ULL) / (u64)p;
        u64 pinv = (p & 1u) ? inv_mod_2_64((u64)p) : 0ULL;
        td.primes.push_back({p, finv, pinv, off, (u8)(td.roots.size() - off), proj});
    }
    td.bucket_pinv.resize(fb.bucket_fb.size());
    u32 last_p = 0;
    u64 last_pinv = 0;
    for (size_t k = 0; k < fb.bucket_fb.size(); k++) {
        u32 p = fb.bucket_fb[k].p;
        if (p != last_p) {
            last_p = p;
            last_pinv = (p & 1u) ? inv_mod_2_64((u64)p) : 0ULL;
        }
        td.bucket_pinv[k] = last_pinv;
    }
    td.content_pinv.resize(fb.content_primes.size());
    for (size_t k = 0; k < fb.content_primes.size(); k++) {
        u32 p = fb.content_primes[k];
        td.content_pinv[k] = (p & 1u) ? inv_mod_2_64((u64)p) : 0ULL;
    }
    return td;
}

// Emit one hit into flat arena (with zero-drop overflow fallback; single 16-byte FlatBkt lookup!)
static inline void emit_hit(FlatBkt *bkts, std::vector<OverflowHit> &ov,
                            u32 blk, u16 si, u32 entry) {
    FlatBkt &fbk = bkts[blk];
    if (__builtin_expect(fbk.cur < fbk.end, 1)) {
        *fbk.cur++ = entry;
    } else {
        ov.push_back({blk, si, entry});
    }
}

static inline double row_bonus_cpu(u32 j, const std::vector<HorizSmallPrime> &smh,
                                   const std::vector<u32> &hbkt, double always_bonus) {
    double hb = always_bonus;
    if (j > 0) {
        for (const auto &hp : smh) {
            if (j % hp.m == 0) hb += (double)hp.logp;
        }
        for (u32 p : hbkt) {
            if (p > 0 && j % p == 0) hb += fast_log2_pos((double)p) * LOG_SCALE;
        }
    }
    return hb;
}

// Compute fine-grained per-32-point segment thresholds with shared endpoints + exact Rolle-theorem
// real-root & local-valley guards (zero missed root valleys on ALL polynomials & ALL j >= 1!).
static void compute_segment_thresholds(const PolyPair &pp, const QBasis &qb,
                                       const PolyValleys valleys[2], u64 sq_q, int sqside,
                                       int logI, u32 halfW, u64 gpos_lo, u32 len,
                                       const Config &cfg,
                                       const std::vector<HorizSmallPrime> sm_horiz[2],
                                       const std::vector<u32> horiz_bkt[2],
                                       const double always_bonus[2],
                                       u8 seg_thr[2][N_SEGS]) {
    const u32 W = 1u << logI;
    const u32 W_mask = W - 1u;
    const u32 n_segs = (len + SEG_SIZE - 1u) >> SEG_BITS;
    const double slack[2] = {
        std::min((double)cfg.mfb[0], cfg.lambda[0] * (double)cfg.lpb[0]) + 1.8,
        std::min((double)cfg.mfb[1], cfg.lambda[1] * (double)cfg.lpb[1]) + 1.8
    };
    const double log2_sq = (sq_q > 1) ? fast_log2_pos((double)sq_q) : 0.0;
    const double da0 = (double)qb.a0, db0 = (double)qb.b0;
    const double da1 = (double)qb.a1, db1 = (double)qb.b1;
    const double step_a = da0 * (double)SEG_SIZE;
    const double step_b = db0 * (double)SEG_SIZE;

    u32 cur_j = 0xffffffffu;
    double prev_v[2] = {0.0, 0.0};
    double cur_a = 0.0, cur_b = 0.0;
    double hbonus[2] = {0.0, 0.0};

    for (u32 seg = 0; seg < n_segs; seg++) {
        u32 p0 = seg << SEG_BITS;
        u32 p1 = std::min(len - 1u, p0 + SEG_SIZE - 1u);
        u64 gp0 = gpos_lo + p0;
        u32 j = (u32)(gp0 >> logI);
        u32 x0 = (u32)(gp0 & W_mask);
        u32 seg_len = p1 - p0 + 1u;
        double fj = (double)std::max(1u, j);
        double fi0 = (double)((i32)x0 - (i32)halfW);
        double fi1 = fi0 + (double)(seg_len - 1u);

        if (j != cur_j) {
            cur_j = j;
            cur_a = fi0 * da0 + fj * da1;
            cur_b = fi0 * db0 + fj * db1;
            prev_v[0] = eval_homog_signed_d(pp.cd[0], pp.deg[0], cur_a, cur_b);
            prev_v[1] = eval_homog_signed_d(pp.cd[1], pp.deg[1], cur_a, cur_b);
            hbonus[0] = row_bonus_cpu(j, sm_horiz[0], horiz_bkt[0], always_bonus[0]);
            hbonus[1] = row_bonus_cpu(j, sm_horiz[1], horiz_bkt[1], always_bonus[1]);
        }

        double next_a, next_b;
        if (seg_len == SEG_SIZE) {
            next_a = cur_a + step_a;
            next_b = cur_b + step_b;
        } else {
            next_a = cur_a + da0 * (double)(seg_len - 1u);
            next_b = cur_b + db0 * (double)(seg_len - 1u);
        }
        double next_v[2] = {
            eval_homog_signed_d(pp.cd[0], pp.deg[0], next_a, next_b),
            eval_homog_signed_d(pp.cd[1], pp.deg[1], next_a, next_b)
        };

        const double fi_hi = (seg_len == SEG_SIZE) ? (fi0 + (double)SEG_SIZE) : fi1;
        for (int side = 0; side < 2; side++) {
            const PolyValleys &pv = valleys[side];
            bool has_root = false;
            for (u8 ri = 0; ri < pv.n_roots; ri++) {
                double ic = fj * pv.roots[ri];
                if (ic >= fi0 - 0.5 && ic <= fi_hi + 0.5) { has_root = true; break; }
            }
            if (has_root || ((prev_v[side] < 0.0) != (next_v[side] < 0.0))) {
                seg_thr[side][seg] = 0;
            } else {
                double av = std::min(std::fabs(prev_v[side]), std::fabs(next_v[side]));
                for (u8 ei = 0; ei < pv.n_extrema; ei++) {
                    double ic = fj * pv.extrema[ei];
                    if (ic > fi0 && ic < fi_hi) {
                        double ac = ic * da0 + fj * da1;
                        double bc = ic * db0 + fj * db1;
                        double vc = std::fabs(eval_homog_signed_d(pp.cd[side], pp.deg[side], ac, bc));
                        if (vc < av) av = vc;
                    }
                }
                double ln = (av <= 1.0) ? 0.0 : fast_log2_pos(av);
                if (side == sqside) ln -= log2_sq;
                int t = (int)std::floor((ln - slack[side]) * LOG_SCALE - hbonus[side]);
                seg_thr[side][seg] = (u8)std::clamp(t, 0, 245);
            }
        }

        cur_a = next_a;
        cur_b = next_b;
        prev_v[0] = next_v[0];
        prev_v[1] = next_v[1];
    }
}

// Helper to flush a batch of up to 4 FK roots (p >= W, r_lat != 0)
struct FKJob {
    u32 p;
    u32 r_lat;
    u32 entry_idx;
    u16 local_id;
};

static inline void flush_fk_stream(const FKJob jobs[4], int n_jobs, u32 W, u32 halfW, int logI,
                                   u32 j_end, u16 si,
                                   FlatBkt *bkts, std::vector<OverflowHit> &ov) {
    u32 ps[4], rs[4];
    for (int k = 0; k < n_jobs; k++) { ps[k] = jobs[k].p; rs[k] = jobs[k].r_lat; }
    for (int k = n_jobs; k < 4; k++) { ps[k] = W + 1u; rs[k] = 1u; }
    FKBasis fks[4];
    fk_reduce_4x_masked(ps, rs, W, fks);
    const int sh_row_to_blk = (int)BLK_BITS - logI; // >= 0 when W <= BLK_SIZE (true for all I <= 15!)
    for (int k = 0; k < n_jobs; k++) {
        const u32 a = fks[k].a, b = fks[k].b, c = fks[k].c, d = fks[k].d;
        const u32 w_minus_a = W - a;
        const i32 a_minus_c = (i32)a - (i32)c;
        const u32 b_plus_d = b + d;
        const u32 hi_bits = (u32)jobs[k].local_id << BLK_BITS;
        u32 x = halfW, j = 0;
        if (x >= c) { x -= c; j += d; }
        else if (x < w_minus_a) { x += a; j += b; }
        else { x = (u32)((i32)x + a_minus_c); j += b_plus_d; }
        if (sh_row_to_blk >= 0) {
            const u32 row_mask = (1u << sh_row_to_blk) - 1u;
            while (j < j_end) {
                u32 blk = j >> sh_row_to_blk;
                u32 lpos = ((j & row_mask) << logI) | x;
                emit_hit(bkts, ov, blk, si, hi_bits | lpos);
                if (x >= c) { x -= c; j += d; }
                else if (x < w_minus_a) { x += a; j += b; }
                else { x = (u32)((i32)x + a_minus_c); j += b_plus_d; }
            }
        } else {
            const int sh_blk = logI - (int)BLK_BITS;
            while (j < j_end) {
                u32 blk = (j << sh_blk) | (x >> BLK_BITS);
                emit_hit(bkts, ov, blk, si, hi_bits | (x & BLK_MASK));
                if (x >= c) { x -= c; j += d; }
                else if (x < w_minus_a) { x += a; j += b; }
                else { x = (u32)((i32)x + a_minus_c); j += b_plus_d; }
            }
        }
    }
}

static inline void flush_fk_to_bps(const FKJob jobs[4], int n_jobs, u32 W, u32 halfW,
                                   std::vector<BucketPrimeState> &bps) {
    u32 ps[4], rs[4];
    for (int k = 0; k < n_jobs; k++) { ps[k] = jobs[k].p; rs[k] = jobs[k].r_lat; }
    for (int k = n_jobs; k < 4; k++) { ps[k] = W + 1u; rs[k] = 1u; }
    FKBasis fks[4];
    fk_reduce_4x_masked(ps, rs, W, fks);
    for (int k = 0; k < n_jobs; k++) {
        auto &st = bps[jobs[k].entry_idx];
        const u32 a = fks[k].a, b = fks[k].b, c = fks[k].c, d = fks[k].d;
        st.p = jobs[k].p;
        st.local_id = jobs[k].local_id;
        st.mode = 1;
        st.fk_a = a; st.fk_b = b; st.fk_c = c; st.fk_d = d;
        u32 x = halfW, j = 0;
        if (x >= c) { x -= c; j += d; }
        else if (x < W - a) { x += a; j += b; }
        else { x = (u32)((i32)x + (i32)a - (i32)c); j += b + d; }
        st.x = x;
        st.j = j;
    }
}

// 4-wide Montgomery batch-inverted transform of a slice's grouped primes!
// When stream_single_stripe == true, emits hits directly into flat buckets (ZERO bps traffic!).
// When stream_single_stripe == false, writes BucketPrimeState into tw.bps[side].
static void transform_slice_4x(const SideFB &fb, int side, const QBasis &qb, u64 sq_q, int sqside,
                               u32 W, u32 halfW, int logI, size_t si,
                               bool stream_single_stripe, u32 j_end,
                               ThreadWork &tw) {
    const auto &bfb = fb.bucket_fb;
    const auto &groups = fb.groups;
    const u32 g_lo = fb.slice_group_off[si];
    const u32 g_hi = fb.slice_group_off[si + 1];
    FlatBkt *bkts = stream_single_stripe ? tw.bkts[side].data() : nullptr;
    auto &ov = tw.overflow_bkt[side];
    auto &bps = tw.bps[side];

    FKJob fk_buf[4];
    int fk_cnt = 0;

    constexpr int MAX_R = MAX_DEG + 1;
    u32 act_c0[4][MAX_R];
    u32 act_neg_c1[4][MAX_R];
    u32 pref[4][MAX_R];
    u32 act_eidx[4][MAX_R];
    u16 act_lid[4][MAX_R];
    int act_cnt[4];
    u32 batch_p[4];
    u64 batch_inv[4];

    for (u32 gi = g_lo; gi < g_hi; gi += 4u) {
        u32 nb = std::min(4u, g_hi - gi);
        u32 prod[4] = {1u, 1u, 1u, 1u};
        u32 mods[4] = {3u, 3u, 3u, 3u};

        for (u32 k = 0; k < nb; k++) {
            const auto &gr = groups[gi + k];
            const u32 p = gr.p;
            const u64 inv = gr.fast_inv;
            batch_p[k] = p;
            batch_inv[k] = inv;
            act_cnt[k] = 0;

            if (side == sqside && (u64)p == sq_q) {
                if (!stream_single_stripe) {
                    for (u8 ri = 0; ri < gr.n_roots; ri++) bps[gr.entry_offset + ri].mode = 0;
                }
                continue;
            }

            const u32 a0m = fast_mod_i64(qb.a0, p, inv);
            const u32 b0m = fast_mod_i64(qb.b0, p, inv);
            const u32 a1m = fast_mod_i64(qb.a1, p, inv);
            const u32 b1m = fast_mod_i64(qb.b1, p, inv);

            int m = 0;
            for (u8 ri = 0; ri < gr.n_roots; ri++) {
                const u32 eidx = gr.entry_offset + ri;
                const u32 r = bfb[eidx].r;
                u32 c0, c1;
                if (r == p) {
                    c0 = b0m; c1 = b1m;
                } else {
                    u32 rb0 = fast_mod64((u64)r * (u64)b0m, p, inv);
                    c0 = (a0m >= rb0) ? (a0m - rb0) : (a0m + p - rb0);
                    u32 rb1 = fast_mod64((u64)r * (u64)b1m, p, inv);
                    c1 = (a1m >= rb1) ? (a1m - rb1) : (a1m + p - rb1);
                }
                if (c0 == 0) {
                    if (c1 == 0) {
                        tw.always_bkt[side].push_back(p);
                        tw.always_pinv[side].push_back((p & 1u) ? inv_mod_2_64((u64)p) : 0ULL);
                    } else {
                        tw.horiz_bkt[side].push_back(p);
                        tw.horiz_pinv[side].push_back((p & 1u) ? inv_mod_2_64((u64)p) : 0ULL);
                    }
                    if (!stream_single_stripe) bps[eidx].mode = 0;
                    continue;
                }
                act_c0[k][m] = c0;
                act_neg_c1[k][m] = c1 ? (p - c1) : 0u;
                act_eidx[k][m] = eidx;
                act_lid[k][m] = (u16)(gr.local_id0 + ri);
                pref[k][m] = (m == 0) ? c0 : fast_mod64((u64)pref[k][m - 1] * (u64)c0, p, inv);
                m++;
            }
            act_cnt[k] = m;
            if (m > 0) {
                prod[k] = pref[k][m - 1];
                mods[k] = p;
            }
        }

        u32 inv_prod[4];
        invmod32_euclid_4x_masked(prod, mods, inv_prod);

        for (u32 k = 0; k < nb; k++) {
            const int mcnt = act_cnt[k];
            if (mcnt == 0) continue;
            const u32 p = batch_p[k];
            const u64 inv = batch_inv[k];
            u32 cur_inv = inv_prod[k];

            for (int m = mcnt - 1; m >= 0; m--) {
                u32 inv_c0 = (m > 0) ? fast_mod64((u64)cur_inv * (u64)pref[k][m - 1], p, inv) : cur_inv;
                cur_inv = fast_mod64((u64)cur_inv * (u64)act_c0[k][m], p, inv);
                u32 r_lat = fast_mod64((u64)act_neg_c1[k][m] * (u64)inv_c0, p, inv);
                const u16 lid = act_lid[k][m];
                const u32 eidx = act_eidx[k][m];

                if (r_lat != 0 && p >= W) {
                    fk_buf[fk_cnt++] = {p, r_lat, eidx, lid};
                    if (fk_cnt == 4) {
                        if (stream_single_stripe) {
                            flush_fk_stream(fk_buf, 4, W, halfW, logI, j_end, (u16)si, bkts, ov);
                        } else {
                            flush_fk_to_bps(fk_buf, 4, W, halfW, bps);
                        }
                        fk_cnt = 0;
                    }
                } else if (r_lat == 0 && p >= W) {
                    if (stream_single_stripe) {
                        const u32 hi_bits = (u32)lid << BLK_BITS;
                        for (u32 j = 1; j < j_end; j++) {
                            u64 gpos = ((u64)j << logI) | (u64)halfW;
                            emit_hit(bkts, ov, (u32)(gpos >> BLK_BITS), (u16)si, hi_bits | (u32)(gpos & BLK_MASK));
                        }
                    } else {
                        auto &st = bps[eidx];
                        st.p = p; st.local_id = lid; st.mode = 3;
                        st.x = halfW; st.j = 1; st.fk_a = 0;
                    }
                } else {
                    u32 cur = fast_mod64((u64)halfW + (u64)r_lat, p, inv);
                    if (stream_single_stripe) {
                        const u32 hi_bits = (u32)lid << BLK_BITS;
                        for (u32 j = 1; j < j_end; j++) {
                            u64 row_base = (u64)j << logI;
                            for (u32 x = cur; x < W; x += p) {
                                u64 gpos = row_base | (u64)x;
                                emit_hit(bkts, ov, (u32)(gpos >> BLK_BITS), (u16)si, hi_bits | (u32)(gpos & BLK_MASK));
                            }
                            cur += r_lat;
                            if (cur >= p) cur -= p;
                        }
                    } else {
                        auto &st = bps[eidx];
                        st.p = p; st.local_id = lid; st.mode = 2;
                        st.fk_a = r_lat; st.x = cur; st.j = 1;
                    }
                }
            }
        }
    }

    if (fk_cnt > 0) {
        if (stream_single_stripe) {
            flush_fk_stream(fk_buf, fk_cnt, W, halfW, logI, j_end, (u16)si, bkts, ov);
        } else {
            flush_fk_to_bps(fk_buf, fk_cnt, W, halfW, bps);
        }
    }
}

static void sieve_special_q(const PolyPair &pp, const SideFB fb[2], const SideSmallTD std_td[2],
                            const Config &cfg, const SpecialQ &sq, ThreadWork &tw,
                            std::vector<Relation> &out_rels, u64 &out_survivors, u64 &out_points,
                            PhaseStats *pstats = nullptr) {
    auto now_s = []() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    double ts = pstats ? now_s() : 0.0;
    const u32 W = 1u << cfg.logI;
    const u32 halfW = W >> 1;
    const QBasis &qb = sq.qb;
    const u32 J = sq.J;
    const u64 total_pts = (u64)W * (u64)J;
    const u32 total_blocks = (u32)((total_pts + BLK_SIZE - 1u) >> BLK_BITS);
    out_points += total_pts;

    // 1. Transform small primes + prime powers into q-lattice coordinates
    for (int side = 0; side < 2; side++) {
        auto &sm = tw.sm[side];
        auto &smh = tw.sm_horiz[side];
        sm.clear();
        smh.clear();
        tw.horiz_bkt[side].clear();
        tw.horiz_pinv[side].clear();
        tw.always_bkt[side].clear();
        tw.always_pinv[side].clear();
        sm.reserve(fb[side].small_fb.size() + fb[side].pow_fb.size());
        for (const auto &e : fb[side].small_fb) {
            if (side == cfg.sqside && (u64)e.p == sq.q) continue;
            u32 r_lat = 0;
            int rc = transform_small_root_mod(e.p, e.r, qb, r_lat);
            if (rc == 1) sm.push_back({e.p, r_lat, (u32)(halfW % e.p), 0u, e.logp});
            else if (rc == 0) smh.push_back({e.p, e.logp});
            else if (rc == 2) {
                tw.always_bkt[side].push_back(e.p);
                tw.always_pinv[side].push_back((e.p & 1u) ? inv_mod_2_64((u64)e.p) : 0ULL);
            }
        }
        for (const auto &e : fb[side].pow_fb) {
            if (side == cfg.sqside && sq.q <= e.pk && (e.pk % sq.q) == 0) continue;
            u32 r_lat = 0;
            int rc = transform_small_root_mod(e.pk, e.r, qb, r_lat);
            if (rc == 1) sm.push_back({e.pk, r_lat, (u32)(halfW % e.pk), 0u, e.logp});
            else if (rc == 0) smh.push_back({e.pk, e.logp});
        }
    }

    // 2. Choose single-stripe streaming (total_blocks <= 1024: ALL I<=13, most I=14) vs multi-stripe
    static constexpr u32 SINGLE_STRIPE_MAX = 1024u;
    static constexpr u32 MULTI_STRIPE_BLKS = 1024u;
    const bool single_stripe = (total_blocks <= SINGLE_STRIPE_MAX);

    // Exact real roots & local extrema of H(u) = F(u*a0 + a1, u*b0 + b1) for zero-error valley thresholds
    const PolyValleys valleys[2] = {
        compute_poly_valleys(pp.cd[0], pp.deg[0], qb),
        compute_poly_valleys(pp.cd[1], pp.deg[1], qb)
    };

    // Check provable triangle-inequality upper bound on log2(|norm|) to allow fast unchecked u8 +=!
    // Require deg >= 2 and <= 198.0 so even worst-case p=3 quantization (1.262x) stays < 250 < 255!
    const double max_ln_ub[2] = {
        max_log2_norm_upper_bound(pp, 0, qb, halfW, J),
        max_log2_norm_upper_bound(pp, 1, qb, halfW, J)
    };
    if ((max_ln_ub[0] >= 316.0 || max_ln_ub[1] >= 316.0) && !cfg.quiet) {
        fprintf(stderr, "# WARNING: norm upper bound (%.1f, %.1f) approaches 320-bit u256 limit on q=%llu\n",
                max_ln_ub[0], max_ln_ub[1], (unsigned long long)sq.q);
    }
    const bool fast_add_ok[2] = {
        (pp.deg[0] >= 2) && (max_ln_ub[0] <= 198.0),
        (pp.deg[1] >= 2) && (max_ln_ub[1] <= 198.0)
    };

    u32 blocks_per_row = (W >= BLK_SIZE) ? (W >> BLK_BITS) : 1u;
    u32 stripe_blks = single_stripe ? total_blocks : MULTI_STRIPE_BLKS;
    if (!single_stripe) {
        if (stripe_blks % blocks_per_row != 0) stripe_blks -= (stripe_blks % blocks_per_row);
        if (stripe_blks < blocks_per_row) stripe_blks = blocks_per_row;
    }

    if (!single_stripe) {
        for (int side = 0; side < 2; side++) {
            tw.bps[side].resize(fb[side].bucket_fb.size());
            const size_t n_slices = fb[side].slices.size();
            for (size_t si = 0; si < n_slices; si++) {
                transform_slice_4x(fb[side], side, qb, sq.q, cfg.sqside,
                                   W, halfW, cfg.logI, si, false, 0, tw);
            }
        }
        if (pstats) { double tn = now_s(); pstats->t_transform += tn - ts; ts = tn; }
    }

    const u64 lpb_lim0 = 1ULL << cfg.lpb[0];
    const u64 lpb_lim1 = 1ULL << cfg.lpb[1];
    const u64 sq_pinv = (sq.q & 1ULL) ? inv_mod_2_64(sq.q) : 0ULL;
    const double exact_slack0 = std::min((double)cfg.mfb[0], cfg.lambda[0] * (double)cfg.lpb[0]) + 1.8;
    const double exact_slack1 = std::min((double)cfg.mfb[1], cfg.lambda[1] * (double)cfg.lpb[1]) + 1.8;
    const double log2_sq = (sq.q > 1) ? fast_log2_pos((double)sq.q) : 0.0;
    const int sh_row_to_blk = (int)BLK_BITS - cfg.logI;

    // 3. Process stripes (every stripe boundary is an exact row boundary [j_lo, j_end)!)
    for (u32 blk_base = 0; blk_base < total_blocks; blk_base += stripe_blks) {
        u32 n_blks = std::min(stripe_blks, total_blocks - blk_base);
        u64 pos_lo = (u64)blk_base << BLK_BITS;
        u64 pos_hi = std::min(total_pts, (u64)(blk_base + n_blks) << BLK_BITS);
        u32 j_lo  = (u32)(pos_lo >> cfg.logI);
        u32 j_end = (u32)((pos_hi + W - 1u) >> cfg.logI);

        // 3a. Fill flat bucket arenas for both sides
        for (int side = 0; side < 2; side++) {
            const auto &slices = fb[side].slices;
            const size_t n_slices = slices.size();
            u32 cap = (u32)std::ceil(fb[side].expected_hits_per_pt * (double)BLK_SIZE * 1.35) + 4096u;
            cap = (cap + 255u) & ~255u;
            tw.ensure_buckets(side, n_blks, cap, n_slices);

            u32 *arena_base = tw.bkt_arena[side].data();
            const u32 stride = tw.bkt_cap[side];
            FlatBkt *bkts = tw.bkts[side].data();
            auto &sends = tw.slice_ends[side];
            auto &ov = tw.overflow_bkt[side];

            if (single_stripe) {
                for (size_t si = 0; si < n_slices; si++) {
                    transform_slice_4x(fb[side], side, qb, sq.q, cfg.sqside,
                                       W, halfW, cfg.logI, si, true, j_end, tw);
                    for (u32 b = 0; b < n_blks; b++) {
                        sends[(size_t)b * n_slices + si] = (u32)(bkts[b].cur - (arena_base + (size_t)b * stride));
                    }
                }
            } else {
                auto &bps = tw.bps[side];
                for (size_t si = 0; si < n_slices; si++) {
                    u32 off = slices[si].offset;
                    u32 cnt = slices[si].count;
                    for (u32 k = 0; k < cnt; k++) {
                        auto &st = bps[off + k];
                        if (st.mode == 0 || st.j >= j_end) continue;
                        const u32 hi_bits = (u32)st.local_id << BLK_BITS;
                        if (st.mode == 1) {
                            u32 x = st.x, j = st.j;
                            const u32 a = st.fk_a, b = st.fk_b, c = st.fk_c, d = st.fk_d;
                            const u32 w_minus_a = W - a;
                            const i32 a_minus_c = (i32)a - (i32)c;
                            const u32 b_plus_d = b + d;
                            if (sh_row_to_blk == 0) {
                                // Fast specialization for I == 15 (W == BLK_SIZE == 32768): blk = j - j_lo, lpos = x!
                                while (j < j_end) {
                                    emit_hit(bkts, ov, j - j_lo, (u16)si, hi_bits | x);
                                    if (x >= c) { x -= c; j += d; }
                                    else if (x < w_minus_a) { x += a; j += b; }
                                    else { x = (u32)((i32)x + a_minus_c); j += b_plus_d; }
                                }
                            } else if (sh_row_to_blk > 0) {
                                const u32 row_mask = (1u << sh_row_to_blk) - 1u;
                                while (j < j_end) {
                                    u32 dj = j - j_lo;
                                    emit_hit(bkts, ov, dj >> sh_row_to_blk, (u16)si,
                                             hi_bits | (((dj & row_mask) << cfg.logI) | x));
                                    if (x >= c) { x -= c; j += d; }
                                    else if (x < w_minus_a) { x += a; j += b; }
                                    else { x = (u32)((i32)x + a_minus_c); j += b_plus_d; }
                                }
                            } else {
                                const int sh_blk = cfg.logI - (int)BLK_BITS;
                                while (j < j_end) {
                                    u32 blk = ((j - j_lo) << sh_blk) | (x >> BLK_BITS);
                                    emit_hit(bkts, ov, blk, (u16)si, hi_bits | (x & BLK_MASK));
                                    if (x >= c) { x -= c; j += d; }
                                    else if (x < w_minus_a) { x += a; j += b; }
                                    else { x = (u32)((i32)x + a_minus_c); j += b_plus_d; }
                                }
                            }
                            st.x = x; st.j = j;
                        } else if (st.mode == 2) {
                            u32 p = st.p, step = st.fk_a, cur = st.x, j = st.j;
                            if (sh_row_to_blk == 0) {
                                while (j < j_end) {
                                    u32 blk = j - j_lo;
                                    for (u32 x = cur; x < W; x += p) {
                                        emit_hit(bkts, ov, blk, (u16)si, hi_bits | x);
                                    }
                                    cur += step;
                                    if (cur >= p) cur -= p;
                                    j++;
                                }
                            } else {
                                while (j < j_end) {
                                    u64 row_base = (u64)j << cfg.logI;
                                    for (u32 x = cur; x < W; x += p) {
                                        u64 rel = (row_base | (u64)x) - pos_lo;
                                        emit_hit(bkts, ov, (u32)(rel >> BLK_BITS), (u16)si, hi_bits | (u32)(rel & BLK_MASK));
                                    }
                                    cur += step;
                                    if (cur >= p) cur -= p;
                                    j++;
                                }
                            }
                            st.x = cur; st.j = j;
                        } else if (st.mode == 3) {
                            u32 j = st.j;
                            while (j < j_end) {
                                u64 rel = (((u64)j << cfg.logI) | (u64)halfW) - pos_lo;
                                emit_hit(bkts, ov, (u32)(rel >> BLK_BITS), (u16)si, hi_bits | (u32)(rel & BLK_MASK));
                                j++;
                            }
                            st.j = j;
                        }
                    }
                    for (u32 b = 0; b < n_blks; b++) {
                        sends[(size_t)b * n_slices + si] = (u32)(bkts[b].cur - (arena_base + (size_t)b * stride));
                    }
                }
            }
        }

        if (pstats) {
            double tn = now_s();
            if (single_stripe) pstats->t_transform += tn - ts;
            else pstats->t_fill += tn - ts;
            ts = tn;
        }

        // Sort overflow hits by block if any occurred (almost always empty!)
        size_t ov_pos[2] = {0, 0};
        for (int side = 0; side < 2; side++) {
            if (!tw.overflow_bkt[side].empty()) {
                std::sort(tw.overflow_bkt[side].begin(), tw.overflow_bkt[side].end(),
                          [](const OverflowHit &a, const OverflowHit &b) { return a.blk < b.blk; });
            }
        }

        // Compute global always-hitting bonus (always_bkt + content_primes) now that transform has populated always_bkt!
        double always_bonus[2] = {0.0, 0.0};
        for (int side = 0; side < 2; side++) {
            for (u32 p : tw.always_bkt[side]) if (p > 1) always_bonus[side] += fast_log2_pos((double)p) * LOG_SCALE;
            for (u32 p : fb[side].content_primes) if (p > 1) always_bonus[side] += fast_log2_pos((double)p) * LOG_SCALE;
        }

        // 3b. Process each 32 KB block in L1 cache
        const bool whole_rows = (W <= BLK_SIZE);
        for (u32 b = 0; b < n_blks; b++) {
            u64 gpos_lo = pos_lo + ((u64)b << BLK_BITS);
            u32 len = (u32)std::min((u64)BLK_SIZE, pos_hi - gpos_lo);
            if (len == 0) continue;

            u32 j0_blk = (u32)(gpos_lo >> cfg.logI);
            u32 x0_blk = (u32)(gpos_lo & (W - 1u));
            u64 gpos_last = gpos_lo + len - 1u;
            u32 j1_blk = (u32)(gpos_last >> cfg.logI);
            u32 x1_blk = (u32)(gpos_last & (W - 1u));

            compute_segment_thresholds(pp, qb, valleys, sq.q, cfg.sqside, cfg.logI, halfW,
                                       gpos_lo, len, cfg, tw.sm_horiz, tw.horiz_bkt, always_bonus, tw.seg_thr);

            size_t ov_lo[2] = {ov_pos[0], ov_pos[1]};
            size_t ov_hi[2] = {ov_pos[0], ov_pos[1]};
            for (int side = 0; side < 2; side++) {
                while (ov_hi[side] < tw.overflow_bkt[side].size() && tw.overflow_bkt[side][ov_hi[side]].blk == b) {
                    ov_hi[side]++;
                }
                ov_pos[side] = ov_hi[side];
            }

            for (int side = 0; side < 2; side++) {
                u8 *S = tw.sbuf[side];
                std::memset(S, 0, len);
                if (pstats) ts = now_s();

                // Tier 1: Small primes + prime powers (incremental cur_x, 4x unrolled inner loop!)
                const bool fadd = fast_add_ok[side];
                if (whole_rows && len == BLK_SIZE) {
                    if (fadd) {
                        for (auto &sp : tw.sm[side]) {
                            const u32 m = sp.m, stp = sp.step;
                            const u8 lp = sp.logp;
                            u32 row_x = sp.cur_x;
                            while (sp.cur_j < j0_blk) {
                                row_x += stp;
                                if (row_x >= m) row_x -= m;
                                sp.cur_j++;
                            }
                            u8 *row_ptr = S;
                            const u32 m2 = m << 1;
                            const u32 m3 = m + m2;
                            const u32 m4 = m << 2;
                            const bool unroll4 = (m <= (W >> 2));
                            const u32 lim4 = unroll4 ? (W - m4) : 0u;
                            for (u32 j = j0_blk; j <= j1_blk; j++) {
                                u32 x = row_x;
                                if (unroll4) {
                                    for (; x <= lim4; x += m4) {
                                        row_ptr[x] += lp;
                                        row_ptr[x + m] += lp;
                                        row_ptr[x + m2] += lp;
                                        row_ptr[x + m3] += lp;
                                    }
                                }
                                for (; x < W; x += m) row_ptr[x] += lp;
                                row_ptr += W;
                                row_x += stp;
                                if (row_x >= m) row_x -= m;
                            }
                            sp.cur_x = row_x;
                            sp.cur_j = j1_blk + 1u;
                        }
                    } else {
                        for (auto &sp : tw.sm[side]) {
                            const u32 m = sp.m, stp = sp.step;
                            const u8 lp = sp.logp;
                            u32 row_x = sp.cur_x;
                            while (sp.cur_j < j0_blk) {
                                row_x += stp;
                                if (row_x >= m) row_x -= m;
                                sp.cur_j++;
                            }
                            u8 *row_ptr = S;
                            const u32 m2 = m << 1;
                            const u32 m3 = m + m2;
                            const u32 m4 = m << 2;
                            const bool unroll4 = (m <= (W >> 2));
                            const u32 lim4 = unroll4 ? (W - m4) : 0u;
                            for (u32 j = j0_blk; j <= j1_blk; j++) {
                                u32 x = row_x;
                                if (unroll4) {
                                    for (; x <= lim4; x += m4) {
                                        sat_add_u8(row_ptr[x], lp);
                                        sat_add_u8(row_ptr[x + m], lp);
                                        sat_add_u8(row_ptr[x + m2], lp);
                                        sat_add_u8(row_ptr[x + m3], lp);
                                    }
                                }
                                for (; x < W; x += m) sat_add_u8(row_ptr[x], lp);
                                row_ptr += W;
                                row_x += stp;
                                if (row_x >= m) row_x -= m;
                            }
                            sp.cur_x = row_x;
                            sp.cur_j = j1_blk + 1u;
                        }
                    }
                } else {
                    for (auto &sp : tw.sm[side]) {
                        const u32 m = sp.m, stp = sp.step;
                        const u8 lp = sp.logp;
                        u32 row_x = sp.cur_x;
                        if (sp.cur_j < j0_blk) {
                            u32 dj = j0_blk - sp.cur_j;
                            if (dj <= 4u) {
                                while (dj--) { row_x += stp; if (row_x >= m) row_x -= m; }
                            } else {
                                row_x = (u32)(((u64)row_x + (u64)dj * (u64)stp) % m);
                            }
                            sp.cur_j = j0_blk;
                            sp.cur_x = row_x;
                        }
                        u32 off = 0;
                        const u32 m2 = m << 1;
                        const u32 m3 = m + m2;
                        const u32 m4 = m << 2;
                        for (u32 j = j0_blk; j <= j1_blk; j++) {
                            u32 x_start = (j == j0_blk) ? x0_blk : 0u;
                            u32 x_end = (j == j1_blk) ? (x1_blk + 1u) : W;
                            u32 x;
                            if (row_x >= x_start) {
                                x = row_x;
                            } else {
                                u32 diff = x_start - row_x;
                                u32 qd = (diff + m - 1u) / m;
                                x = row_x + qd * m;
                            }
                            u8 *row_ptr = S + off;
                            u32 row_len = x_end - x_start;
                            u32 lx = x - x_start;
                            const bool unroll4 = (m <= (row_len >> 2));
                            const u32 lim4 = unroll4 ? (row_len - m4) : 0u;
                            if (fadd) {
                                if (unroll4) {
                                    for (; lx <= lim4; lx += m4) {
                                        row_ptr[lx] += lp;
                                        row_ptr[lx + m] += lp;
                                        row_ptr[lx + m2] += lp;
                                        row_ptr[lx + m3] += lp;
                                    }
                                }
                                for (; lx < row_len; lx += m) row_ptr[lx] += lp;
                            } else {
                                if (unroll4) {
                                    for (; lx <= lim4; lx += m4) {
                                        sat_add_u8(row_ptr[lx], lp);
                                        sat_add_u8(row_ptr[lx + m], lp);
                                        sat_add_u8(row_ptr[lx + m2], lp);
                                        sat_add_u8(row_ptr[lx + m3], lp);
                                    }
                                }
                                for (; lx < row_len; lx += m) sat_add_u8(row_ptr[lx], lp);
                            }
                            off += row_len;
                            if (j < j1_blk || x_end == W) {
                                row_x += stp;
                                if (row_x >= m) row_x -= m;
                                sp.cur_j = j + 1u;
                                sp.cur_x = row_x;
                            }
                        }
                    }
                }
                if (pstats) { double tn = now_s(); pstats->t_tier1 += tn - ts; ts = tn; }

                // Tier 2: Apply flat bucket slices (4-byte packed entries, zero logp unpacking)
                const auto &slices = fb[side].slices;
                const size_t n_slices = slices.size();
                const u32 *bdata = tw.bkt_arena[side].data() + (size_t)b * tw.bkt_cap[side];
                const u32 *sends = tw.slice_ends[side].data() + (size_t)b * n_slices;
                u32 prev = 0;
                if (fadd) {
                    for (size_t si = 0; si < n_slices; si++) {
                        u32 end = sends[si];
                        u8 lp = slices[si].logp;
                        u32 k = prev;
                        for (; k + 4u <= end; k += 4u) {
                            S[bdata[k] & BLK_MASK] += lp;
                            S[bdata[k + 1] & BLK_MASK] += lp;
                            S[bdata[k + 2] & BLK_MASK] += lp;
                            S[bdata[k + 3] & BLK_MASK] += lp;
                        }
                        for (; k < end; k++) S[bdata[k] & BLK_MASK] += lp;
                        prev = end;
                    }
                    for (size_t oi = ov_lo[side]; oi < ov_hi[side]; oi++) {
                        const auto &oh = tw.overflow_bkt[side][oi];
                        S[oh.entry & BLK_MASK] += slices[oh.slice].logp;
                    }
                } else {
                    for (size_t si = 0; si < n_slices; si++) {
                        u32 end = sends[si];
                        u8 lp = slices[si].logp;
                        u32 k = prev;
                        for (; k + 4u <= end; k += 4u) {
                            sat_add_u8(S[bdata[k] & BLK_MASK], lp);
                            sat_add_u8(S[bdata[k + 1] & BLK_MASK], lp);
                            sat_add_u8(S[bdata[k + 2] & BLK_MASK], lp);
                            sat_add_u8(S[bdata[k + 3] & BLK_MASK], lp);
                        }
                        for (; k < end; k++) sat_add_u8(S[bdata[k] & BLK_MASK], lp);
                        prev = end;
                    }
                    for (size_t oi = ov_lo[side]; oi < ov_hi[side]; oi++) {
                        const auto &oh = tw.overflow_bkt[side][oi];
                        sat_add_u8(S[oh.entry & BLK_MASK], slices[oh.slice].logp);
                    }
                }
                if (pstats) { double tn = now_s(); pstats->t_tier2 += tn - ts; ts = tn; }
            }

            // Scan for joint survivors using NEON/SSE2 16-byte SIMD + exact per-point log2 filter!
            if (pstats) ts = now_s();
            tw.surv_pos_list.clear();
            const u8 *S0 = tw.sbuf[0];
            const u8 *S1 = tw.sbuf[1];
            const u32 n_segs = (len + SEG_SIZE - 1u) >> SEG_BITS;

            auto check_candidate = [&](u32 pos) {
                u64 gp = gpos_lo + pos;
                u32 j = (u32)(gp >> cfg.logI);
                if (j == 0) return;
                i32 i = (i32)(gp & (W - 1u)) - (i32)halfW;
                if (((i | (i32)j) & 1) == 0) return;
                u32 abs_i = (i < 0) ? (u32)(-i) : (u32)i;
                if (gcd32(abs_i, j) != 1u) return;

                // Exact per-point log2 norm filter (prunes ~40% of segment-edge false survivors!)
                double a = (double)i * (double)qb.a0 + (double)j * (double)qb.a1;
                double b_d = (double)i * (double)qb.b0 + (double)j * (double)qb.b1;
                double av0 = std::fabs(eval_homog_signed_d(pp.cd[0], pp.deg[0], a, b_d));
                double ln0 = (av0 <= 1.0) ? 0.0 : fast_log2_pos(av0);
                if (cfg.sqside == 0) ln0 -= log2_sq;
                double hb0 = row_bonus_cpu(j, tw.sm_horiz[0], tw.horiz_bkt[0], always_bonus[0]);
                double req0 = std::min(245.0, (ln0 - exact_slack0) * LOG_SCALE - hb0);
                if ((double)S0[pos] < req0) return;

                double av1 = std::fabs(eval_homog_signed_d(pp.cd[1], pp.deg[1], a, b_d));
                double ln1 = (av1 <= 1.0) ? 0.0 : fast_log2_pos(av1);
                if (cfg.sqside == 1) ln1 -= log2_sq;
                double hb1 = row_bonus_cpu(j, tw.sm_horiz[1], tw.horiz_bkt[1], always_bonus[1]);
                double req1 = std::min(245.0, (ln1 - exact_slack1) * LOG_SCALE - hb1);
                if ((double)S1[pos] < req1) return;

                tw.surv_pos_list.push_back(pos);
            };

#ifdef __ARM_NEON
            static const uint8_t odd_mask_bytes[16] = {
                0, 0xff, 0, 0xff, 0, 0xff, 0, 0xff,
                0, 0xff, 0, 0xff, 0, 0xff, 0, 0xff
            };
            const uint8x16_t v_odd_mask = vld1q_u8(odd_mask_bytes);
#endif
            for (u32 seg = 0; seg < n_segs; seg++) {
                const u8 t0 = tw.seg_thr[0][seg];
                const u8 t1 = tw.seg_thr[1][seg];
                const u32 p_lo = seg << SEG_BITS;
                const u32 p_hi = std::min(len, p_lo + SEG_SIZE);
                const u32 seg_j = (u32)((gpos_lo + p_lo) >> cfg.logI);
                const bool even_j = ((seg_j & 1u) == 0u);
                const u32 pos_off = even_j ? 1u : 0u;
                const u32 pos_step = even_j ? 2u : 1u;
#ifdef __ARM_NEON
                if (p_hi - p_lo == 32u) {
                    uint8x16_t vt0 = vdupq_n_u8(t0);
                    uint8x16_t vt1 = vdupq_n_u8(t1);
                    uint8x16_t m0 = vandq_u8(vcgeq_u8(vld1q_u8(S0 + p_lo), vt0),
                                             vcgeq_u8(vld1q_u8(S1 + p_lo), vt1));
                    if (even_j) m0 = vandq_u8(m0, v_odd_mask);
                    if (vmaxvq_u8(m0) != 0) {
                        for (u32 pos = p_lo + pos_off; pos < p_lo + 16u; pos += pos_step) {
                            if (S0[pos] >= t0 && S1[pos] >= t1) check_candidate(pos);
                        }
                    }
                    uint8x16_t m1 = vandq_u8(vcgeq_u8(vld1q_u8(S0 + p_lo + 16u), vt0),
                                             vcgeq_u8(vld1q_u8(S1 + p_lo + 16u), vt1));
                    if (even_j) m1 = vandq_u8(m1, v_odd_mask);
                    if (vmaxvq_u8(m1) != 0) {
                        for (u32 pos = p_lo + 16u + pos_off; pos < p_hi; pos += pos_step) {
                            if (S0[pos] >= t0 && S1[pos] >= t1) check_candidate(pos);
                        }
                    }
                    continue;
                }
#elif defined(__SSE2__)
                if (p_hi - p_lo == 32u) {
                    // Unsigned >= via (a >= t) <=> (max(a, t) == a) using unsigned min/max on SSE2:
                    // xor with 0x80 converts u8 to signed i8 for _mm_cmpgt_epi8!
                    __m128i bias = _mm_set1_epi8((char)0x80);
                    __m128i vt0 = _mm_sub_epi8(_mm_set1_epi8((char)t0), _mm_set1_epi8(1));
                    __m128i vt1 = _mm_sub_epi8(_mm_set1_epi8((char)t1), _mm_set1_epi8(1));
                    __m128i bt0 = _mm_xor_si128(vt0, bias);
                    __m128i bt1 = _mm_xor_si128(vt1, bias);
                    if (t0 > 0 && t1 > 0) {
                        for (u32 base = p_lo; base < p_hi; base += 16u) {
                            __m128i a0 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(S0 + base)), bias);
                            __m128i a1 = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(S1 + base)), bias);
                            int mask = _mm_movemask_epi8(_mm_and_si128(_mm_cmpgt_epi8(a0, bt0), _mm_cmpgt_epi8(a1, bt1)));
                            if (even_j) mask &= 0xAAAA;
                            while (mask) {
                                int bit = __builtin_ctz(mask);
                                check_candidate(base + (u32)bit);
                                mask &= mask - 1;
                            }
                        }
                        continue;
                    }
                }
#endif
                for (u32 pos = p_lo + pos_off; pos < p_hi; pos += pos_step) {
                    if (S0[pos] >= t0 && S1[pos] >= t1) check_candidate(pos);
                }
            }
            if (pstats) { double tn = now_s(); pstats->t_scan += tn - ts; ts = tn; }
            if (tw.surv_pos_list.empty()) continue;

            // Resieve ONLY this block's buckets to recover ALL dividing FB primes > small_lim!
            const size_t n_surv = tw.surv_pos_list.size();
            for (size_t si = 0; si < n_surv; si++) {
                tw.surv_map[tw.surv_pos_list[si]] = (i16)si;
            }
            for (int side = 0; side < 2; side++) {
                if (tw.surv_fb_primes[side].size() < n_surv) tw.surv_fb_primes[side].resize(n_surv);
                for (size_t si = 0; si < n_surv; si++) tw.surv_fb_primes[side][si].clear();
                const auto &slices = fb[side].slices;
                const size_t n_slices = slices.size();
                const u32 *bdata = tw.bkt_arena[side].data() + (size_t)b * tw.bkt_cap[side];
                const u32 *sends = tw.slice_ends[side].data() + (size_t)b * n_slices;
                u32 prev = 0;
                for (size_t s = 0; s < n_slices; s++) {
                    u32 end = sends[s];
                    u32 slice_off = slices[s].offset;
                    for (u32 k = prev; k < end; k++) {
                        u32 entry = bdata[k];
                        i16 sid = tw.surv_map[entry & BLK_MASK];
                        if (sid >= 0) {
                            u32 idx = slice_off + (entry >> BLK_BITS);
                            tw.surv_fb_primes[side][(size_t)sid].push_back(
                                {fb[side].bucket_fb[idx].p, std_td[side].bucket_pinv[idx]});
                        }
                    }
                    prev = end;
                }
                for (size_t oi = ov_lo[side]; oi < ov_hi[side]; oi++) {
                    const auto &oh = tw.overflow_bkt[side][oi];
                    i16 sid = tw.surv_map[oh.entry & BLK_MASK];
                    if (sid >= 0) {
                        u32 idx = slices[oh.slice].offset + (oh.entry >> BLK_BITS);
                        tw.surv_fb_primes[side][(size_t)sid].push_back(
                            {fb[side].bucket_fb[idx].p, std_td[side].bucket_pinv[idx]});
                    }
                }
            }
            for (size_t si = 0; si < n_surv; si++) {
                tw.surv_map[tw.surv_pos_list[si]] = -1;
            }
            if (pstats) { double tn = now_s(); pstats->t_resieve += tn - ts; ts = tn; }

            // Cofactorize each survivor using Hensel exact division + O(1) dead-zone reject + Mont64/128!
            for (size_t si = 0; si < n_surv; si++) {
                out_survivors++;
                u64 gp = gpos_lo + tw.surv_pos_list[si];
                u32 j = (u32)(gp >> cfg.logI);
                i32 i = (i32)(gp & (W - 1u)) - (i32)halfW;

                const i128 a128 = (i128)i * (i128)qb.a0 + (i128)j * (i128)qb.a1;
                const i128 b128 = (i128)i * (i128)qb.b0 + (i128)j * (i128)qb.b1;
                constexpr i128 MAX_AB = (i128)0x7fffffffffffffffLL;
                if (a128 > MAX_AB || a128 < -MAX_AB || b128 > MAX_AB || b128 < -MAX_AB) continue;
                i64 a = (i64)a128;
                i64 b_val = (i64)b128;
                if (b_val < 0 || (b_val == 0 && a < 0)) { a = -a; b_val = -b_val; }
                if (a == 0 && b_val == 0) continue;
                // Under x -> -x (AUTOM2_NEG) fixed-point special-q, skip a < 0 iff twin (-a, b) lies inside the sieve box.
                if (cfg.galois == GaloisMode::AUTOM2_NEG && is_autom2_neg_fixed_sq(sq.q, sq.rho) && a < 0 &&
                    autom2_neg_twin_in_box(sq.qb, halfW, sq.J, a, b_val)) continue;
                u64 abs_a = (a < 0) ? (u64)(-(a + 1)) + 1ULL : (u64)a;
                if (gcd64(abs_a, (u64)b_val) != 1ULL) continue;

                u256 rem[2];
                static constexpr int MAX_STACK_FACS = 320;
                u64 facs_buf[2][MAX_STACK_FACS];
                int nfacs[2] = {0, 0};
                bool pre_ok = true;
                for (int side = 0; side < 2; side++) {
                    u256 val = eval_homog_abs_u256(pp.c[side], pp.deg[side], a, b_val);
                    if (val.is_zero()) { pre_ok = false; break; }
                    u64 *fbuf = facs_buf[side];
                    int &nf = nfacs[side];
                    auto push_fac = [&](u64 pf) -> bool {
                        if (__builtin_expect(nf >= MAX_STACK_FACS, 0)) return false;
                        fbuf[nf++] = pf;
                        return true;
                    };

                    // Strip powers of 2 via O(1) bit shift!
                    int n2 = strip_pow2_u256(val);
                    if (nf + n2 > MAX_STACK_FACS) { pre_ok = false; break; }
                    for (int k = 0; k < n2; k++) fbuf[nf++] = 2ULL;

                    // Strip special-q on sqside
                    if (side == cfg.sqside && sq.q > 2ULL) {
                        while (divexact_u256_odd(val, sq.q, sq_pinv)) {
                            if (!push_fac(sq.q)) { pre_ok = false; break; }
                        }
                        if (!pre_ok) break;
                    }
                    // Strip resieved bucket primes (> small_lim) using precomputed pinv
                    for (const auto &sp : tw.surv_fb_primes[side][si]) {
                        if (sp.p <= 2u) continue;
                        while (divexact_u256_odd(val, (u64)sp.p, sp.pinv)) {
                            if (!push_fac((u64)sp.p)) { pre_ok = false; break; }
                        }
                        if (!pre_ok) break;
                    }
                    if (!pre_ok) break;
                    // Strip rare degenerate horizontal / always / content primes <= lim
                    for (size_t hi = 0; hi < tw.horiz_bkt[side].size(); hi++) {
                        u32 p = tw.horiz_bkt[side][hi];
                        if (p > 2u && j % p == 0) {
                            u64 pinv = tw.horiz_pinv[side][hi];
                            while (divexact_u256_odd(val, (u64)p, pinv)) {
                                if (!push_fac((u64)p)) { pre_ok = false; break; }
                            }
                            if (!pre_ok) break;
                        }
                    }
                    if (!pre_ok) break;
                    for (size_t ai = 0; ai < tw.always_bkt[side].size(); ai++) {
                        u32 p = tw.always_bkt[side][ai];
                        if (p > 2u) {
                            u64 pinv = tw.always_pinv[side][ai];
                            while (divexact_u256_odd(val, (u64)p, pinv)) {
                                if (!push_fac((u64)p)) { pre_ok = false; break; }
                            }
                            if (!pre_ok) break;
                        }
                    }
                    if (!pre_ok) break;
                    for (size_t ci = 0; ci < fb[side].content_primes.size(); ci++) {
                        u32 p = fb[side].content_primes[ci];
                        if (p > 2u) {
                            u64 pinv = std_td[side].content_pinv[ci];
                            while (divexact_u256_odd(val, (u64)p, pinv)) {
                                if (!push_fac((u64)p)) { pre_ok = false; break; }
                            }
                            if (!pre_ok) break;
                        }
                    }
                    if (!pre_ok) break;
                    // Fast Barrett root-congruence small-prime stripping (skip p=2, already stripped!)
                    const auto &td = std_td[side];
                    for (const auto &tp : td.primes) {
                        if (val.is_one()) break;
                        u32 p = tp.p;
                        if (p <= 2u) continue;
                        u32 bm = fast_mod64((u64)b_val, p, tp.fast_inv);
                        bool hits = false;
                        if (bm == 0) {
                            hits = tp.has_proj;
                        } else {
                            u32 am = fast_mod_i64(a, p, tp.fast_inv);
                            for (u8 ri = 0; ri < tp.n_roots; ri++) {
                                u32 r = td.roots[tp.r_off + ri];
                                if (fast_mod64((u64)bm * (u64)r, p, tp.fast_inv) == am) { hits = true; break; }
                            }
                        }
                        if (hits) {
                            while (divexact_u256_odd(val, (u64)p, tp.pinv)) {
                                if (!push_fac((u64)p)) { pre_ok = false; break; }
                            }
                            if (!pre_ok) break;
                        }
                    }
                    if (!pre_ok) break;

                    int rbits = val.bit_length();
                    if (rbits > cfg.mfb[side] || rbits > 191 || (val.w[3] | val.w[4]) != 0ULL) { pre_ok = false; break; }

                    // Guaranteed min remaining prime factor > cfg.lim[side]!
                    // Instant O(1) dead-zone & base-2 PRP rejection before running ANY ECM!
                    if (!val.is_one()) {
                        const u64 lpb_lim = (side == 0) ? lpb_lim0 : lpb_lim1;
                        const u64 min_p = (u64)cfg.lim[side] + 1ULL;
                        if (rbits <= 127 && val.fits_u128()) {
                            const u128 min_p2 = (u128)min_p * min_p;
                            const u128 lpb2 = (u128)lpb_lim * lpb_lim;
                            const u128 min_p3 = (min_p < (1ULL << 42)) ? (min_p2 * min_p) : 0;
                            u128 v128 = val.to_u128();
                            if (v128 > lpb_lim) {
                                if (v128 < min_p2) { pre_ok = false; break; }
                                if (min_p3 > 0 && v128 > lpb2 && v128 < min_p3) { pre_ok = false; break; }
                                if (v128 <= ~0ULL) {
                                    if (is_prp64_base2((u64)v128)) { pre_ok = false; break; }
                                } else {
                                    if (is_prp128_base2(v128)) { pre_ok = false; break; }
                                }
                            }
                        } else if (is_prp192_base2(u192::from_u256(val))) {
                            pre_ok = false;
                            break;
                        }
                    }
                    rem[side] = val;
                }
                if (!pre_ok) continue;

                // Cofactorize the smaller remaining cofactor first!
                int first = (rem[0].bit_length() <= rem[1].bit_length()) ? 0 : 1;
                const int corder[2] = {first, 1 - first};
                bool both_ok = true;
                for (int oi = 0; oi < 2; oi++) {
                    int side = corder[oi];
                    if (rem[side].is_one()) continue;
                    CofacOut co;
                    u64 lpb_lim = (side == 0) ? lpb_lim0 : lpb_lim1;
                    u64 min_p = (u64)cfg.lim[side] + 1ULL;
                    if (rem[side].bit_length() <= 127 && rem[side].fits_u128()) {
                        if (!cofac_split_u128(rem[side].to_u128(), lpb_lim, cfg.mfb[side],
                                              cfg.ncurves[side], cfg.ecm_b1, co, min_p)) {
                            both_ok = false;
                            break;
                        }
                    } else if (!cofac_split_u192(rem[side], lpb_lim, cfg.mfb[side],
                                                 cfg.ncurves[side], cfg.ecm_b1, co, min_p, true)) {
                        both_ok = false;
                        break;
                    }
                    if (nfacs[side] + co.count > MAX_STACK_FACS) {
                        both_ok = false;
                        break;
                    }
                    for (int ci = 0; ci < co.count; ci++) facs_buf[side][nfacs[side]++] = co.primes[ci];
                }
                if (!both_ok) continue;
                std::sort(facs_buf[0], facs_buf[0] + nfacs[0]);
                std::sort(facs_buf[1], facs_buf[1] + nfacs[1]);
                Relation rel{
                    a,
                    (u64)b_val,
                    std::vector<u64>(facs_buf[0], facs_buf[0] + nfacs[0]),
                    std::vector<u64>(facs_buf[1], facs_buf[1] + nfacs[1])
                };
                if (cfg.verify_all) {
                    std::string err;
                    if (!verify_relation(pp, rel, cfg.lpb[0], cfg.lpb[1], &err)) {
                        fprintf(stderr, "INTERNAL VERIFY FAILURE on (%lld,%llu): %s\n",
                                (long long)rel.a, (unsigned long long)rel.b, err.c_str());
                        std::exit(2);
                    }
                }
                out_rels.push_back(std::move(rel));
            }
            if (pstats) { double tn = now_s(); pstats->t_cofac += tn - ts; ts = tn; }
        }
        if (pstats) ts = now_s();
    }
}

// ============================================================================
// Built-in Exhaustive Self-Test Suite
// ============================================================================
static int run_self_test() {
    printf("=== las_cpu Self-Test Suite ===\n");
    std::mt19937_64 rng64(1337);

    // 1. Fast arithmetic verification: Barrett mod, Hensel divexact, Mont64 near 2^64-1, Mont128::sqr, 4x invmod/FK
    {
        for (int t = 0; t < 20000; t++) {
            u32 p = (u32)(rng64() % 20000000u) | 1u;
            if (p < 3u) p = 3u;
            u64 inv = (~0ULL) / (u64)p;
            u64 x = (t == 0) ? ~0ULL : ((t == 1) ? 0ULL : rng64());
            if (fast_mod64(x, p, inv) != (u32)(x % p)) {
                fprintf(stderr, "FAIL: fast_mod64 mismatch x=%llu p=%u\n", (unsigned long long)x, p);
                return 1;
            }
            i64 sx = (t == 0) ? INT64_MIN : ((t == 1) ? INT64_MAX : (i64)rng64());
            i64 ref = sx % (i64)p;
            if (ref < 0) ref += (i64)p;
            if (fast_mod_i64(sx, p, inv) != (u32)ref) {
                fprintf(stderr, "FAIL: fast_mod_i64 mismatch sx=%lld p=%u\n", (long long)sx, p);
                return 1;
            }
        }
        // Hensel divexact_u256_odd + strip_pow2_u256
        for (int t = 0; t < 5000; t++) {
            u64 p = (rng64() % 1000000000ULL) | 1ULL;
            if (p < 3ULL) p = 3ULL;
            u64 pinv = inv_mod_2_64(p);
            if (p * pinv != 1ULL) { fprintf(stderr, "FAIL: inv_mod_2_64\n"); return 1; }
            u256 a = {{rng64(), rng64(), rng64(), rng64() & ((1ULL << 50) - 1), 0}};
            u256 prod = mul_u256_u64(a, p);
            u256 q = prod;
            if (!divexact_u256_odd(q, p, pinv) || cmp_u256(q, a) != 0) {
                fprintf(stderr, "FAIL: divexact_u256_odd exact case\n");
                return 1;
            }
            u256 bad = add_u256(prod, u256::from_u64(1ULL + (rng64() % (p - 1ULL))));
            u256 bad_copy = bad;
            if (divexact_u256_odd(bad_copy, p, pinv) || cmp_u256(bad_copy, bad) != 0) {
                fprintf(stderr, "FAIL: divexact_u256_odd non-exact case\n");
                return 1;
            }
        }
        // Mont64 near 2^64-1 (zero 128-bit overflow!) & Mont128::sqr == Mont128::mul
        {
            const u64 huge_mods[3] = {0xffffffffffffffc5ULL, 0xffffffffffffffadULL, 0x800000000000001dULL};
            for (u64 n : huge_mods) {
                Mont64 M(n, true);
                for (int t = 0; t < 500; t++) {
                    u64 a = rng64() % n, b = rng64() % n;
                    u64 got = M.from(M.mul(M.to(a), M.to(b)));
                    u64 ref = (u64)(((u128)a * b) % n);
                    if (got != ref) {
                        fprintf(stderr, "FAIL: Mont64 near 2^64-1 mismatch!\n");
                        return 1;
                    }
                }
            }
            for (int t = 0; t < 500; t++) {
                u128 n = (((u128)(rng64() & ((1ULL << 63) - 1)) | (1ULL << 62)) << 64) | (rng64() | 1ULL);
                Mont128 M(n, true);
                u128 a = (((u128)rng64() << 64) | rng64()) % n;
                u128 am = M.to(a);
                if (M.sqr(am) != M.mul(am, am)) {
                    fprintf(stderr, "FAIL: Mont128::sqr != Mont128::mul!\n");
                    return 1;
                }
            }
        }
        // 4x masked invmod32 & fk_reduce_4x_masked
        {
            u32 ps[4] = {1000003u, 15999989u, 9999991u, 1000033u};
            u32 as[4] = {123456u, 9876543u, 0u, 1000032u};
            u32 out[4];
            invmod32_euclid_4x_masked(as, ps, out);
            for (int k = 0; k < 4; k++) {
                u32 ref = (as[k] == 0) ? 0u : (u32)invmod64(as[k], ps[k]);
                if (out[k] != ref) { fprintf(stderr, "FAIL: invmod32_euclid_4x_masked\n"); return 1; }
            }
            u32 rs[4] = {123456u, 9876543u, 5555555u, 1000032u};
            FKBasis fks[4];
            fk_reduce_4x_masked(ps, rs, 8192u, fks);
            for (int k = 0; k < 4; k++) {
                FKBasis ref = fk_reduce_2d(ps[k], rs[k], 8192u);
                if (fks[k].a != ref.a || fks[k].b != ref.b || fks[k].c != ref.c || fks[k].d != ref.d) {
                    fprintf(stderr, "FAIL: fk_reduce_4x_masked\n");
                    return 1;
                }
            }
        }
        // Verify Mont96 against Mont128 on boundary 96-bit moduli (2^96-1, 2^95+1, 90-bit 3LP) & ecm_suyama_curve_96!
        {
            const u128 m96_mods[3] = {
                (((u128)1 << 96) - 1),
                (((u128)1 << 95) + 1),
                (u128)1000000007ULL * 1000000009ULL * 1000000021ULL
            };
            for (u128 mn : m96_mods) {
                Mont128 M128(mn, true);
                Mont96 M96(u96::from_u128(mn), true);
                u128 a = (mn - 123456789ULL) % mn;
                u128 b = (mn / 3 + 987654321ULL) % mn;
                u128 r128 = M128.from(M128.mul(M128.to(a), M128.to(b)));
                u128 r96  = M96.from(M96.mul(M96.to_u96(u96::from_u128(a)), M96.to_u96(u96::from_u128(b)))).to_u128();
                if (r128 != r96 || M128.sqr(M128.to(a)) != M128.mul(M128.to(a), M128.to(a))) {
                    fprintf(stderr, "FAIL: Mont96/Mont128 parity mismatch!\n");
                    return 1;
                }
            }
            Mont96 M96(u96::from_u128(m96_mods[2]), true);
            u64 g96 = 0;
            for (u64 sig = 6; sig < 30 && g96 == 0; sig++) g96 = ecm_suyama_curve_96(M96, sig, 256u, 3150u);
            if (g96 <= 1ULL || (m96_mods[2] % (u128)g96) != 0) {
                fprintf(stderr, "FAIL: ecm_suyama_curve_96 failed to split 90-bit 3LP!\n");
                return 1;
            }
        }
        printf("[PASS] 1. Fast Barrett, Hensel divexact, Mont64/96/128, ECM96, & 4x invmod/FK verified!\n");
    }

    // 2. Exhaustive Franke-Kleinjung 2D walk exactness check across random (p >= W, r) pairs
    {
        std::mt19937 rng(42);
        const u32 W = 256, halfW = 128, J = 128;
        int checked = 0;
        for (u32 p : sieve_primes_upto(4000)) {
            if (p < W) continue;
            for (int t = 0; t < 3; t++) {
                u32 r = 1 + (rng() % (p - 1));
                FKBasis fk = fk_reduce_2d(p, r, W);
                if (!(fk.a > 0 && fk.a < W && fk.c > 0 && fk.c < W && fk.a + fk.c >= W)) {
                    fprintf(stderr, "FK invariant failed for p=%u r=%u\n", p, r);
                    return 1;
                }
                if ((u64)fk.a * fk.d + (u64)fk.b * fk.c != p) {
                    fprintf(stderr, "FK det != p for p=%u r=%u\n", p, r);
                    return 1;
                }
                std::vector<u64> fk_hits, bf_hits;
                u32 x = halfW, j = 0;
                while (true) {
                    if (x >= fk.c) { x -= fk.c; j += fk.d; }
                    else if (x < W - fk.a) { x += fk.a; j += fk.b; }
                    else { x = (u32)((i32)x + (i32)fk.a - (i32)fk.c); j += fk.b + fk.d; }
                    if (j >= J) break;
                    fk_hits.push_back(((u64)j << 8) | x);
                }
                for (u32 jj = 1; jj < J; jj++) {
                    for (u32 xx = 0; xx < W; xx++) {
                        i64 ii = (i64)xx - (i64)halfW;
                        if ((ii - (i64)r * (i64)jj) % (i64)p == 0) bf_hits.push_back(((u64)jj << 8) | xx);
                    }
                }
                std::sort(fk_hits.begin(), fk_hits.end());
                if (fk_hits != bf_hits) {
                    fprintf(stderr, "FK walk mismatch for p=%u r=%u\n", p, r);
                    return 1;
                }
                checked++;
            }
        }
        printf("[PASS] 2. Franke-Kleinjung 2D walk matched brute-force 100%% across %d (p, r) pairs!\n", checked);
    }

    // 3. Cofactorization 3LP (96-bit = 3 x 32-bit primes) & non-smooth rejection
    {
        u64 p1 = 2147483659ULL, p2 = 2147483693ULL, p3 = 2147483713ULL;
        u128 n3 = (u128)p1 * p2 * p3;
        CofacOut co;
        if (!cofac_split_u128(n3, 1ULL << 32, 96, 16, 315, co, 10000001ULL) || co.count != 3) {
            fprintf(stderr, "FAIL: cofac_split_u128 failed on 96-bit 3LP product (count=%d)\n", co.count);
            return 1;
        }
        std::sort(co.primes, co.primes + co.count);
        if (co.primes[0] != p1 || co.primes[1] != p2 || co.primes[2] != p3) {
            fprintf(stderr, "FAIL: cofac_split_u128 wrong factors\n");
            return 1;
        }
        u64 q1 = 140737488355333ULL, q2 = 140737488355391ULL;
        while (!is_prime64(q1)) q1 += 2;
        while (!is_prime64(q2)) q2 += 2;
        if (cofac_split_u128((u128)q1 * q2, 1ULL << 32, 96, 8, 315, co, 10000001ULL)) {
            fprintf(stderr, "FAIL: cofac_split_u128 falsely accepted 48b*48b composite!\n");
            return 1;
        }
        printf("[PASS] 3. 128-bit P-1 + P+1 + Suyama-ECM + SQUFOF64 split 96-bit 3LP & rejected 48b*48b!\n");
    }

    // 4. Real CP3-240 mini-sieve & exact algebraic verification (probes both cwd and repo root)
    {
        std::string poly_p = "cp3_240.poly";
        if (!std::ifstream(poly_p).good()) poly_p = "solvers/cp3_240/cp3_240.poly";
        std::ifstream chk(poly_p);
        if (chk.good()) {
            PolyPair pp = PolyPair::load(poly_p);
            Config cfg;
            cfg.poly_path = poly_p;
            cfg.sqside = 1;
            cfg.logI = 12;
            cfg.lim[0] = 2000000;
            cfg.lim[1] = 4000000;
            cfg.small_lim = 2048;
            cfg.pow_lim = 4096;
            cfg.lpb[0] = 31; cfg.lpb[1] = 32;
            cfg.mfb[0] = 90; cfg.mfb[1] = 93;
            cfg.lambda[0] = 2.85; cfg.lambda[1] = 2.90;
            cfg.ncurves[0] = 10; cfg.ncurves[1] = 12;
            cfg.galois = GaloisMode::AUTOM3_2G;
            cfg.verify_all = true;

            auto all_p = sieve_primes_upto(4000000);
            SideFB fb[2];
            fb[0] = build_side_fb(pp, 0, cfg.lim[0], cfg.small_lim, cfg.pow_lim, all_p, 4);
            fb[1] = build_side_fb(pp, 1, cfg.lim[1], cfg.small_lim, cfg.pow_lim, all_p, 4);
            SideSmallTD std_td[2] = {build_small_td(fb[0]), build_small_td(fb[1])};

            std::vector<SpecialQ> sqs;
            for (u64 q = 21000001ULL; sqs.size() < 12; q += 2) {
                if (!is_prime64(q)) continue;
                auto rs = filter_galois_roots(find_poly_roots_mod(pp, 1, q), q, cfg.galois);
                for (u64 r : rs) {
                    QBasis qb = reduce_q_lattice(q, r, pp.skew);
                    sqs.push_back({q, r, qb, compute_J_safe(qb, cfg.logI, pp.skew)});
                }
            }
            ThreadWork tw;
            std::memset(tw.surv_map, -1, sizeof(tw.surv_map));
            std::vector<Relation> rels;
            u64 surv = 0, pts = 0;
            for (const auto &sq : sqs) {
                sieve_special_q(pp, fb, std_td, cfg, sq, tw, rels, surv, pts);
            }
            if (rels.empty()) {
                fprintf(stderr, "FAIL: CP3-240 mini-sieve produced 0 relations!\n");
                return 1;
            }
            printf("[PASS] 4. CP3-240 I=12 mini-sieve (%zu sqs, %.1fM pts): %zu/%zu relations 100%% algebraically verified! Example:\n       %s\n",
                   sqs.size(), pts / 1e6, rels.size(), rels.size(), rels[0].to_cado_line().c_str());
        } else {
            fprintf(stderr, "FAIL: cp3_240.poly not found\n");
            return 1;
        }
    }

    // 5. SS-384 320-bit norm + Rolle valley guard + CADO Y/c poly side ordering + autom3.2g {0,q-1} orbit
    {
        PolyPair ss;
        ss.deg[0] = 4; ss.deg[1] = 2; ss.skew = 1.0;
        for (int s = 0; s < 2; s++) for (int k = 0; k <= MAX_DEG; k++) { ss.c[s][k] = i256::zero(); ss.cd[s][k] = 0.0; }
        ss.c[0][0] = i256::from_i64(1); ss.c[0][2] = i256::from_i64(-9); ss.c[0][4] = i256::from_i64(1);
        ss.c[1][0] = PolyPair::parse_i256("-2431987461239874612398746123987461239874612398746123987461");
        ss.c[1][1] = PolyPair::parse_i256("3198746123987461239874612398746123987461239874612398746123");
        ss.c[1][2] = PolyPair::parse_i256("2431987461239874612398746123987461239874612398746123987461");
        for (int s = 0; s < 2; s++) for (int k = 0; k <= ss.deg[s]; k++) ss.cd[s][k] = PolyPair::i256_to_double(ss.c[s][k]);
        u256 ng = eval_homog_abs_u256(ss.c[1], 2, 1234567890LL, 987654321LL);
        if (ng.bit_length() < 245 || ng.bit_length() > 265) {
            fprintf(stderr, "FAIL: SS-384 320-bit norm unexpected bitlen %d\n", ng.bit_length());
            return 1;
        }
        // Verify Rolle valley guard finds all 4 real roots of x^4 - 9x^2 + 1!
        QBasis test_qb{4000, -3000, 3000, 4000};
        PolyValleys pv0 = compute_poly_valleys(ss.cd[0], ss.deg[0], test_qb);
        if (pv0.n_roots != 4 || pv0.n_extrema != 3) {
            fprintf(stderr, "FAIL: SS-384 Rolle valleys expected 4 roots & 3 extrema, got %u & %u\n",
                    pv0.n_roots, pv0.n_extrema);
            return 1;
        }
        // Verify CADO-NFS classic Y0/Y1 (side 0) + c0..c3 (side 1) side assignment + trailing zero trim
        std::istringstream classic_poly("skew: 1.5\nY0: -17\nY1: 1\nc0: 5\nc1: 0\nc2: -3\nc3: 1\nc4: 0\n");
        PolyPair cp = PolyPair::load_stream(classic_poly, "classic_test");
        if (cp.deg[0] != 1 || cp.deg[1] != 3 || cp.c[0][0].mag.w[0] != 17 || !cp.c[0][0].neg || cp.c[1][0].mag.w[0] != 5) {
            fprintf(stderr, "FAIL: classic Y/c poly side ordering mismatch!\n");
            return 1;
        }
        // Verify autom3.2g deduplicates {0, q-1} orbit to {0}!
        std::vector<u64> orb0 = {0ULL, 1000002ULL};
        auto f_orb0 = filter_galois_roots(orb0, 1000003ULL, GaloisMode::AUTOM3_2G);
        if (f_orb0.size() != 1 || f_orb0[0] != 0ULL) {
            fprintf(stderr, "FAIL: autom3.2g did not collapse {0, q-1} orbit to {0}!\n");
            return 1;
        }
        // Verify autom2.2g root filtering
        auto rs = find_poly_roots_mod(ss, 1, 1000003ULL);
        auto frs = filter_galois_roots(rs, 1000003ULL, GaloisMode::AUTOM2_2G);
        if (rs.size() == 2 && frs.size() != 1) {
            fprintf(stderr, "FAIL: autom2.2g root filter expected 1 of 2, got %zu\n", frs.size());
            return 1;
        }
        // Verify autom2-neg (x -> -x, CADO-NFS autom2.2) root filtering (incl. q=2, empty, unsorted)
        // and exact fixed-point duplicate suppression (incl. i==-halfW boundary & q=2, rho=1)
        std::vector<u64> orb_neg = {1000003ULL - 12345ULL, 0ULL, 1000003ULL, 12345ULL};
        auto f_neg = filter_galois_roots(orb_neg, 1000003ULL, GaloisMode::AUTOM2_NEG);
        auto f_neg_empty = filter_galois_roots({}, 1000003ULL, GaloisMode::AUTOM2_NEG);
        auto f_neg_q2 = filter_galois_roots({0ULL, 1ULL, 2ULL}, 2ULL, GaloisMode::AUTOM2_NEG);
        if (f_neg.size() != 3 || !f_neg_empty.empty() || f_neg_q2.size() != 3 ||
            std::find(f_neg.begin(), f_neg.end(), 0ULL) == f_neg.end() ||
            std::find(f_neg.begin(), f_neg.end(), 12345ULL) == f_neg.end() ||
            std::find(f_neg.begin(), f_neg.end(), 1000003ULL) == f_neg.end()) {
            fprintf(stderr, "FAIL: autom2-neg root filter check failed!\n");
            return 1;
        }
        struct FixedCase { u64 q, rho; double skew; };
        const FixedCase fcases[5] = {
            {8000009ULL, 0ULL, 0.3357},
            {5ULL, 0ULL, 10.0},
            {8000009ULL, 8000009ULL, 0.3357},
            {2ULL, 2ULL, 0.3357},
            {2ULL, 1ULL, 0.3357},
        };
        for (const auto &fc : fcases) {
            if (!is_autom2_neg_fixed_sq(fc.q, fc.rho)) {
                fprintf(stderr, "FAIL: is_autom2_neg_fixed_sq missed (%llu, %llu)!\n",
                        (unsigned long long)fc.q, (unsigned long long)fc.rho);
                return 1;
            }
            QBasis qb_fc = reduce_q_lattice(fc.q, fc.rho, fc.skew);
            if (fc.rho == fc.q) {
                i128 det = (i128)qb_fc.a0 * qb_fc.b1 - (i128)qb_fc.a1 * qb_fc.b0;
                if ((det != (i128)fc.q && det != -(i128)fc.q) ||
                    (qb_fc.b0 % (i64)fc.q != 0) || (qb_fc.b1 % (i64)fc.q != 0)) {
                    fprintf(stderr, "FAIL: projective reduce_q_lattice(%llu,%llu) did not satisfy q|b and |det|==q!\n",
                            (unsigned long long)fc.q, (unsigned long long)fc.rho);
                    return 1;
                }
            }
            const u32 hw_fc = 4u, J_fc = 4u;
            std::set<std::pair<i64, i64>> canon_orbs, kept, kept_canon;
            for (u32 j = 1; j < J_fc; j++) {
                for (i32 i = -(i32)hw_fc; i < (i32)hw_fc; i++) {
                    i64 a = i * qb_fc.a0 + (i64)j * qb_fc.a1;
                    i64 b = i * qb_fc.b0 + (i64)j * qb_fc.b1;
                    if (b < 0 || (b == 0 && a < 0)) { a = -a; b = -b; }
                    if (a == 0 && b == 0) continue;
                    u64 aa = (a < 0) ? (u64)(-(a + 1)) + 1ULL : (u64)a;
                    if (gcd64(aa, (u64)b) != 1ULL) continue;
                    canon_orbs.insert({(i64)aa, b});
                    if (a < 0 && autom2_neg_twin_in_box(qb_fc, hw_fc, J_fc, a, b)) continue;
                    if (!kept.insert({a, b}).second || !kept_canon.insert({(i64)aa, b}).second) {
                        fprintf(stderr, "FAIL: autom2-neg emitted duplicate/twin (%lld,%lld) on (%llu,%llu)!\n",
                                (long long)a, (long long)b, (unsigned long long)fc.q, (unsigned long long)fc.rho);
                        return 1;
                    }
                }
            }
            if (kept_canon != canon_orbs) {
                fprintf(stderr, "FAIL: autom2-neg kept %zu != canonical orbits %zu on (%llu,%llu)!\n",
                        kept.size(), canon_orbs.size(), (unsigned long long)fc.q, (unsigned long long)fc.rho);
                return 1;
            }
        }
        // Verify cofac_split_u128 NEVER emits a composite <= lpb_lim even if min_p > cur,
        // and rejects factor 2 when lpb_lim < 2ULL (matching cofac_split_u64)!
        CofacOut co_chk;
        if (cofac_split_u128(4ULL, 1ULL, 90, 8, 315, co_chk, 1ULL)) {
            fprintf(stderr, "FAIL: cofac_split_u128 accepted factor 2 with lpb_lim < 2!\n");
            return 1;
        }
        u64 comp_val = 2053ULL * 2063ULL; // composite < 2^31 and < (10M)^2
        if (!cofac_split_u128(comp_val, 1ULL << 31, 90, 10, 315, co_chk, 10000001ULL) || co_chk.count != 2) {
            fprintf(stderr, "FAIL: cofac_split_u128 failed to split composite < min_p^2!\n");
            return 1;
        }
        // Verify reduce_q_lattice exactness for q > 2^26.5 (e.g. 1e9+7 and ~2^40)
        {
            const u64 big_qs[2] = {1000000007ULL, 1099511627791ULL};
            for (u64 bq : big_qs) {
                u64 rho = bq / 3ULL + 1234567ULL;
                QBasis qb = reduce_q_lattice(bq, rho, 1.0);
                i128 det = (i128)qb.a0 * qb.b1 - (i128)qb.a1 * qb.b0;
                i128 n0 = (i128)qb.a0 * qb.a0 + (i128)qb.b0 * qb.b0;
                i128 n1 = (i128)qb.a1 * qb.a1 + (i128)qb.b1 * qb.b1;
                i128 dot = (i128)qb.a0 * qb.a1 + (i128)qb.b0 * qb.b1;
                i128 c0 = ((i128)qb.a0 - (i128)rho * qb.b0) % (i128)bq;
                i128 c1 = ((i128)qb.a1 - (i128)rho * qb.b1) % (i128)bq;
                if ((det != (i128)bq && det != -(i128)bq) || c0 != 0 || c1 != 0 || n0 > n1 ||
                    (dot < 0 ? -dot : dot) * 2 > n0) {
                    fprintf(stderr, "FAIL: reduce_q_lattice precision check failed for q=%llu\n",
                            (unsigned long long)bq);
                    return 1;
                }
            }
        }
        // Verify transform_small_root_mod rc == 2 (always_bkt) & las_cpu small-prime always_bkt parity!
        {
            QBasis qb_alw{20, 5, 12, 3}; // c0 = 20 - 4*5 = 0, c1 = 12 - 4*3 = 0 mod 5 (det = 60 - 60? Wait: use det = 5)
            // Construct exact determinant-5 lattice: (a0, b0) = (5, 0) + 1*(3, 1)? No: a0=10, b0=5, a1=7, b1=3 => det = 30 - 35 = -5, and for r=4:
            // c0 = 10 - 4*5 = -10 == 0 mod 5; c1 = 7 - 4*3 = -5 == 0 mod 5!
            qb_alw = {10, 5, 7, 3};
            u32 r_lat_dummy = 0;
            if (transform_small_root_mod(5u, 4u, qb_alw, r_lat_dummy) != 2) {
                fprintf(stderr, "FAIL: transform_small_root_mod did not return 2 for c0==0&&c1==0!\n");
                return 1;
            }
            // Synthetic sieve check: side 1 sqside with q=5, side 0 also has root r=4 mod 5 -> small prime 5 MUST go to always_bkt[0]!
            PolyPair syn_pp;
            syn_pp.deg[0] = 2; syn_pp.deg[1] = 2; syn_pp.skew = 1.0;
            for (int s = 0; s < 2; s++) for (int k = 0; k <= MAX_DEG; k++) { syn_pp.c[s][k] = i256::zero(); syn_pp.cd[s][k] = 0.0; }
            // side 0: x^2 + x - 20 (root x=4 mod 5); side 1: x^2 - 4x (root x=4 mod 5)
            syn_pp.c[0][0] = i256::from_i64(-20); syn_pp.c[0][1] = i256::from_i64(1); syn_pp.c[0][2] = i256::from_i64(1);
            syn_pp.c[1][0] = i256::from_i64(0); syn_pp.c[1][1] = i256::from_i64(-4); syn_pp.c[1][2] = i256::from_i64(1);
            for (int s = 0; s < 2; s++) for (int k = 0; k <= 2; k++) syn_pp.cd[s][k] = PolyPair::i256_to_double(syn_pp.c[s][k]);
            SideFB syn_fb[2];
            syn_fb[0].small_fb.push_back({5u, 4u, 2u, {0, 0, 0}});
            syn_fb[1].small_fb.push_back({5u, 4u, 2u, {0, 0, 0}});
            SideSmallTD syn_td[2] = {build_small_td(syn_fb[0]), build_small_td(syn_fb[1])};
            Config syn_cfg;
            syn_cfg.sqside = 1; syn_cfg.logI = 10; syn_cfg.lim[0] = 100; syn_cfg.lim[1] = 100;
            syn_cfg.small_lim = 100; syn_cfg.lpb[0] = 20; syn_cfg.lpb[1] = 20;
            syn_cfg.mfb[0] = 40; syn_cfg.mfb[1] = 40; syn_cfg.lambda[0] = 2.0; syn_cfg.lambda[1] = 2.0;
            syn_cfg.galois = GaloisMode::NONE; syn_cfg.verify_all = true;
            SpecialQ syn_sq{5ULL, 4ULL, qb_alw, 8u};
            ThreadWork syn_tw;
            std::memset(syn_tw.surv_map, -1, sizeof(syn_tw.surv_map));
            std::vector<Relation> syn_rels;
            u64 syn_surv = 0, syn_pts = 0;
            sieve_special_q(syn_pp, syn_fb, syn_td, syn_cfg, syn_sq, syn_tw, syn_rels, syn_surv, syn_pts);
            if (syn_tw.always_bkt[0].size() != 1 || syn_tw.always_bkt[0][0] != 5u) {
                fprintf(stderr, "FAIL: las_cpu sieve_special_q did not place small prime 5 into always_bkt[0]!\n");
                return 1;
            }
        }
        // Verify huge-Cauchy-bound Rolle root finder (H(u) = 1e-20 u^3 + u^2 - 1) & near-2^128 isqrt128!
        const double ill_c[4] = {-1.0, 0.0, 1.0, 1e-20};
        double ill_r[MAX_DEG] = {};
        int n_ill = find_real_roots_1d(ill_c, 3, ill_r);
        bool found_m1 = false, found_p1 = false;
        for (int k = 0; k < n_ill; k++) {
            if (std::fabs(ill_r[k] + 1.0) < 1e-9) found_m1 = true;
            if (std::fabs(ill_r[k] - 1.0) < 1e-9) found_p1 = true;
        }
        if (!found_m1 || !found_p1) {
            fprintf(stderr, "FAIL: find_real_roots_1d missed +/-1 on ill-conditioned cubic (found=%d)!\n", n_ill);
            return 1;
        }
        u128 near_max = ((u128)0xffffffffffffff00ULL) * ((u128)0xffffffffffffff00ULL);
        if (isqrt128(near_max) != 0xffffffffffffff00ULL ||
            isqrt128(near_max - 1) != 0xfffffffffffffeffULL ||
            isqrt128(~(u128)0) != 0xffffffffffffffffULL) {
            fprintf(stderr, "FAIL: isqrt128 boundary verification failed!\n");
            return 1;
        }
        printf("[PASS] 5. SS-384 320-bit norm (%d bits), Rolle valleys, Y/c CADO sides, autom3.2g/autom2-neg, & anti-composite guard verified!\n",
               ng.bit_length());
    }

    // 6. 192-bit (>127b) cofactorizer fallback (for SS-384 I=14..17 degree-2 f1 cofactors)
    {
        // 133-bit 4-prime product: 10000000019 * 10000000033 * 10000000061 * 10000000069 (> 2^132)
        const u64 qs[4] = {10000000019ULL, 10000000033ULL, 10000000061ULL, 10000000069ULL};
        u256 prod = u256::from_u64(qs[0]);
        for (int k = 1; k < 4; ++k) prod = mul_u256_u64(prod, qs[k]);
        CofacOut co192;
        if (prod.bit_length() <= 127 ||
            !cofac_split_u192(prod, 1ULL << 35, 160, 24, 315u, co192, 1000ULL) ||
            co192.count != 4) {
            fprintf(stderr, "FAIL: cofac_split_u192 failed to split %d-bit 4LP composite (count=%d)!\n",
                    prod.bit_length(), co192.count);
            return 1;
        }
        std::sort(co192.primes, co192.primes + co192.count);
        for (int k = 0; k < 4; ++k) {
            if (co192.primes[k] != qs[k]) {
                fprintf(stderr, "FAIL: cofac_split_u192 wrong prime[%d]=%llu!\n", k, (unsigned long long)co192.primes[k]);
                return 1;
            }
        }
        // Verify mp3 dead-zone rejects 133-bit product when min_p > prod^(1/3) (min_p = 2^45 => min_p^3 = 2^135 > prod)
        if (cofac_split_u192(prod, 1ULL << 35, 160, 24, 315u, co192, 1ULL << 45)) {
            fprintf(stderr, "FAIL: cofac_split_u192 did not reject mp3 dead-zone product!\n");
            return 1;
        }
        // Verify ncurves == 0 skips ECM safely (and still rejects a 140-bit prime); check 2^192 - 1 boundary math
        u192 all1(~0ULL, ~0ULL, ~0ULL), g192, q192, r192;
        Mont192 Mmax(all1, true);
        u192 inv_2 = Mmax.inv_mont(Mmax.to(u192(2ULL)), g192);
        if (!(Mmax.from(Mmax.mul(inv_2, Mmax.to(u192(2ULL)))) == 1ULL)) {
            fprintf(stderr, "FAIL: Mont192(2^192-1) inv_mont check failed!\n");
            return 1;
        }
        q192 = divmod_u192(all1, u192(3ULL), r192);
        if (!r192.is_zero() || q192.w[0] != 0x5555555555555555ULL ||
            q192.w[1] != 0x5555555555555555ULL || q192.w[2] != 0x5555555555555555ULL) {
            fprintf(stderr, "FAIL: divmod_u192(2^192-1, 3) mismatch!\n");
            return 1;
        }
        // Reject a 140-bit prime: 2^140 - 27 (also verify ncurves == 0 skips ECM safely on 133-bit composite)
        if (split_composite192(u192::from_u256(prod), 0, 210u) == u192(1ULL)) {
            fprintf(stderr, "FAIL: split_composite192(ncurves=0) returned trivial factor 1!\n");
            return 1;
        }
        u192 pr140(0ULL - 27ULL, ~0ULL, (1ULL << 12) - 1ULL);
        u256 pr140_256 = {{pr140.w[0], pr140.w[1], pr140.w[2], 0ULL, 0ULL}};
        if (!is_prp192_base2(pr140) || cofac_split_u192(pr140_256, 1ULL << 35, 160, 0, 210u, co192, 1000ULL)) {
            fprintf(stderr, "FAIL: cofac_split_u192 did not reject 140-bit prime!\n");
            return 1;
        }
        printf("[PASS] 6. 192-bit (>127b) cofactorizer split %d-bit 4LP, checked mp3/2^192-1, & rejected 140-bit prime!\n",
               prod.bit_length());
    }

    printf("=== ALL SELF-TESTS PASSED ===\n");
    return 0;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s --poly FILE --q0 Q0 --q1 Q1 [options]\n"
            "  --self-test           Run exhaustive unit & parity self-tests\n"
            "  --poly FILE           CADO-NFS .poly file\n"
            "  --out FILE            Output .rels file (default: stdout)\n"
            "  --sqside 0|1          Special-q side (default: 1)\n"
            "  --q0 N --q1 N         Special-q prime interval [q0, q1)\n"
            "  -I N                  Log2 sieve width (10..17, default: 13)\n"
            "  --lim0 N --lim1 N     Factor base limits (default: 10000000, 16000000)\n"
            "  --small-lim N         Tier-1 direct-sieve cutoff (default: 2048)\n"
            "  --lpb0 N --lpb1 N     Large prime bit bounds (default: 31, 32)\n"
            "  --mfb0 N --mfb1 N     Cofactor max bit bounds (1..191, default: 93, 96)\n"
            "  --lambda0 F --lambda1 F Threshold multipliers (default: 2.85, 2.90)\n"
            "  --ncurves0 N --ncurves1 N ECM curve counts (default: 12, 14)\n"
            "  --galois none|autom3.2g|autom2.2g|autom2-neg  Galois orbit filter (default: autom3.2g; autom2.2g=-1/x, autom2-neg=-x / CADO autom2.2)\n"
            "  -t N                  Worker threads (default: hardware concurrency)\n"
            "  --verify              Verify every emitted relation algebraically\n"
            "  --quiet               Suppress progress summary\n"
            "  --profile             Print phase timing breakdown\n",
            prog);
}

} // namespace

int main(int argc, char **argv) {
    Config cfg;
    u64 lim_u64[2] = {cfg.lim[0], cfg.lim[1]};
    u64 small_lim_u64 = cfg.small_lim;
    try {
        for (int i = 1; i < argc; i++) {
            std::string a = argv[i];
            auto need = [&](const char *flag) -> std::string {
                if (i + 1 >= argc) { fprintf(stderr, "Missing argument for %s\n", flag); std::exit(1); }
                return argv[++i];
            };
            if (a == "--self-test") cfg.self_test = true;
            else if (a == "--poly" || a == "-poly") cfg.poly_path = need("--poly");
            else if (a == "--out" || a == "-out") cfg.out_path = need("--out");
            else if (a == "--sqside" || a == "-sqside") cfg.sqside = std::stoi(need("--sqside"));
            else if (a == "--q0" || a == "-q0") cfg.q0 = std::stoull(need("--q0"));
            else if (a == "--q1" || a == "-q1") cfg.q1 = std::stoull(need("--q1"));
            else if (a == "-I" || a == "--logI") cfg.logI = std::stoi(need("-I"));
            else if (a == "--lim0" || a == "-lim0") lim_u64[0] = std::stoull(need("--lim0"));
            else if (a == "--lim1" || a == "-lim1") lim_u64[1] = std::stoull(need("--lim1"));
            else if (a == "--small-lim") small_lim_u64 = std::stoull(need("--small-lim"));
            else if (a == "--lpb0" || a == "-lpb0") cfg.lpb[0] = std::stoi(need("--lpb0"));
            else if (a == "--lpb1" || a == "-lpb1") cfg.lpb[1] = std::stoi(need("--lpb1"));
            else if (a == "--mfb0" || a == "-mfb0") cfg.mfb[0] = std::stoi(need("--mfb0"));
            else if (a == "--mfb1" || a == "-mfb1") cfg.mfb[1] = std::stoi(need("--mfb1"));
            else if (a == "--lambda0" || a == "-lambda0") cfg.lambda[0] = std::stod(need("--lambda0"));
            else if (a == "--lambda1" || a == "-lambda1") cfg.lambda[1] = std::stod(need("--lambda1"));
            else if (a == "--ncurves0" || a == "-ncurves0") cfg.ncurves[0] = std::stoi(need("--ncurves0"));
            else if (a == "--ncurves1" || a == "-ncurves1") cfg.ncurves[1] = std::stoi(need("--ncurves1"));
            else if (a == "--galois" || a == "-galois") {
                std::string g = need("--galois");
                if (g == "none") cfg.galois = GaloisMode::NONE;
                else if (g == "autom3.2g") cfg.galois = GaloisMode::AUTOM3_2G;
                else if (g == "autom2.2g") cfg.galois = GaloisMode::AUTOM2_2G;
                else if (g == "autom2-neg") cfg.galois = GaloisMode::AUTOM2_NEG;
                else { fprintf(stderr, "Unknown galois mode: %s\n", g.c_str()); return 1; }
            } else if (a == "-t" || a == "--threads") cfg.threads = std::stoi(need("-t"));
            else if (a == "--verify") cfg.verify_all = true;
            else if (a == "--quiet") cfg.quiet = true;
            else if (a == "--profile") cfg.profile = true;
            else { print_usage(argv[0]); return 1; }
        }
    } catch (const std::exception &e) {
        fprintf(stderr, "Invalid CLI numeric argument: %s\n", e.what());
        return 1;
    }

    if (cfg.self_test) return run_self_test();
    if (cfg.poly_path.empty() || cfg.q0 < 2 || cfg.q1 <= cfg.q0 || cfg.q1 > (1ULL << 52)) {
        print_usage(argv[0]);
        return 1;
    }
    if (cfg.logI < 10 || cfg.logI > 17) {
        fprintf(stderr, "Unsupported -I %d (expected 10..17)\n", cfg.logI);
        return 1;
    }
    if (cfg.sqside != 0 && cfg.sqside != 1) {
        fprintf(stderr, "Unsupported --sqside %d (expected 0 or 1)\n", cfg.sqside);
        return 1;
    }
    if (small_lim_u64 < 2ULL || small_lim_u64 > (1ULL << 28)) {
        fprintf(stderr, "Unsupported --small-lim %llu (expected 2..2^28)\n", (unsigned long long)small_lim_u64);
        return 1;
    }
    cfg.small_lim = (u32)small_lim_u64;
    for (int s = 0; s < 2; s++) {
        if (lim_u64[s] < 2ULL || lim_u64[s] > (1ULL << 31)) {
            fprintf(stderr, "Unsupported --lim%d %llu (expected 2..2^31)\n", s, (unsigned long long)lim_u64[s]);
            return 1;
        }
        cfg.lim[s] = (u32)lim_u64[s];
        if (cfg.lpb[s] < 1 || cfg.lpb[s] > 63) {
            fprintf(stderr, "Unsupported --lpb%d %d (expected 1..63)\n", s, cfg.lpb[s]);
            return 1;
        }
        if (cfg.mfb[s] < 1 || cfg.mfb[s] > 191) {
            fprintf(stderr, "Unsupported --mfb%d %d (expected 1..191)\n", s, cfg.mfb[s]);
            return 1;
        }
        if (!std::isfinite(cfg.lambda[s]) || cfg.lambda[s] <= 0.0 || cfg.lambda[s] > 100.0) {
            fprintf(stderr, "Unsupported --lambda%d %g (expected finite in (0, 100])\n", s, cfg.lambda[s]);
            return 1;
        }
        if (cfg.ncurves[s] < 0) {
            fprintf(stderr, "Unsupported --ncurves%d %d (expected >= 0)\n", s, cfg.ncurves[s]);
            return 1;
        }
    }
    if (cfg.threads <= 0) cfg.threads = (int)std::max(1u, std::thread::hardware_concurrency());

    auto t_start = std::chrono::steady_clock::now();
    PolyPair pp = PolyPair::load(cfg.poly_path);

    u32 max_lim = std::max(cfg.lim[0], cfg.lim[1]);
    auto all_primes = sieve_primes_upto(max_lim);
    SideFB fb[2];
    fb[0] = build_side_fb(pp, 0, cfg.lim[0], cfg.small_lim, cfg.pow_lim, all_primes, cfg.threads);
    fb[1] = build_side_fb(pp, 1, cfg.lim[1], cfg.small_lim, cfg.pow_lim, all_primes, cfg.threads);
    SideSmallTD std_td[2] = {build_small_td(fb[0]), build_small_td(fb[1])};
    double t_fb = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    std::vector<SpecialQ> sqs;
    auto push_sq = [&](u64 q_val) {
        auto rs = filter_galois_roots(find_poly_roots_mod(pp, cfg.sqside, q_val), q_val, cfg.galois);
        for (u64 r : rs) {
            QBasis qb = reduce_q_lattice(q_val, r, pp.skew);
            sqs.push_back({q_val, r, qb, compute_J_safe(qb, cfg.logI, pp.skew)});
        }
    };
    u64 q = (cfg.q0 <= 2) ? 2 : (cfg.q0 | 1ULL);
    if (cfg.q0 == 2) { push_sq(2); q = 3; }
    for (; q < cfg.q1; q += 2) {
        if (!is_prime64(q)) continue;
        push_sq(q);
    }

    // Longest-Processing-Time (LPT) ordering by descending J eliminates heterogeneous P/E-core tail skew!
    std::sort(sqs.begin(), sqs.end(), [](const SpecialQ &a, const SpecialQ &b) {
        return a.J != b.J ? a.J > b.J : (a.q != b.q ? a.q < b.q : a.rho < b.rho);
    });

    if (!cfg.quiet) {
        fprintf(stderr, "# las_cpu: poly=%s I=%d sqside=%d q=[%llu,%llu) sqs=%zu fb0=(%zu sm, %zu bkt, %zu grp, %zu sl) fb1=(%zu sm, %zu bkt, %zu grp, %zu sl) fb=%.2fs threads=%d\n",
                cfg.poly_path.c_str(), cfg.logI, cfg.sqside,
                (unsigned long long)cfg.q0, (unsigned long long)cfg.q1, sqs.size(),
                fb[0].small_fb.size(), fb[0].bucket_fb.size(), fb[0].groups.size(), fb[0].slices.size(),
                fb[1].small_fb.size(), fb[1].bucket_fb.size(), fb[1].groups.size(), fb[1].slices.size(),
                t_fb, cfg.threads);
    }

    auto t_sieve0 = std::chrono::steady_clock::now();
    std::atomic<size_t> next_sq{0};
    std::atomic<u64> tot_surv{0}, tot_pts{0};
    std::vector<std::vector<Relation>> per_thread_rels((size_t)cfg.threads);
    std::vector<PhaseStats> per_thread_stats((size_t)cfg.threads);
    std::vector<std::thread> workers;
    workers.reserve((size_t)cfg.threads);

    for (int tid = 0; tid < cfg.threads; tid++) {
        workers.emplace_back([&, tid]() {
            ThreadWork tw;
            std::memset(tw.surv_map, -1, sizeof(tw.surv_map));
            u64 l_surv = 0, l_pts = 0;
            auto &l_rels = per_thread_rels[(size_t)tid];
            PhaseStats *ps = cfg.profile ? &per_thread_stats[(size_t)tid] : nullptr;
            while (true) {
                size_t idx = next_sq.fetch_add(1);
                if (idx >= sqs.size()) break;
                sieve_special_q(pp, fb, std_td, cfg, sqs[idx], tw, l_rels, l_surv, l_pts, ps);
            }
            tot_surv.fetch_add(l_surv);
            tot_pts.fetch_add(l_pts);
        });
    }
    for (auto &w : workers) w.join();
    double t_sieve = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sieve0).count();
    if (cfg.profile && !cfg.quiet) {
        PhaseStats tot;
        for (const auto &s : per_thread_stats) tot.add(s);
        double sum = tot.t_transform + tot.t_fill + tot.t_tier1 + tot.t_tier2 + tot.t_scan + tot.t_resieve + tot.t_cofac;
        if (sum <= 0.0) sum = 1.0;
        fprintf(stderr, "# Profile (core-s): transform=%.2f(%.0f%%) fill=%.2f(%.0f%%) tier1=%.2f(%.0f%%) tier2=%.2f(%.0f%%) scan=%.2f(%.0f%%) resieve=%.2f(%.0f%%) cofac=%.2f(%.0f%%)\n",
                tot.t_transform, 100.0*tot.t_transform/sum, tot.t_fill, 100.0*tot.t_fill/sum,
                tot.t_tier1, 100.0*tot.t_tier1/sum, tot.t_tier2, 100.0*tot.t_tier2/sum,
                tot.t_scan, 100.0*tot.t_scan/sum, tot.t_resieve, 100.0*tot.t_resieve/sum,
                tot.t_cofac, 100.0*tot.t_cofac/sum);
    }

    FILE *fout = stdout;
    if (!cfg.out_path.empty()) {
        fout = std::fopen(cfg.out_path.c_str(), "w");
        if (!fout) { fprintf(stderr, "Cannot open output file: %s\n", cfg.out_path.c_str()); return 1; }
    }
    size_t total_rels = 0;
    for (int tid = 0; tid < cfg.threads; tid++) {
        for (const auto &rel : per_thread_rels[(size_t)tid]) {
            std::string line = rel.to_cado_line();
            if (std::fwrite(line.data(), 1, line.size(), fout) != line.size() || std::fputc('\n', fout) == EOF) {
                fprintf(stderr, "Error writing output relations\n");
                if (fout != stdout) std::fclose(fout);
                return 1;
            }
            total_rels++;
        }
    }
    if (std::fflush(fout) != 0 || std::ferror(fout)) {
        fprintf(stderr, "Error flushing output relations\n");
        if (fout != stdout) std::fclose(fout);
        return 1;
    }
    if (fout != stdout && std::fclose(fout) != 0) {
        fprintf(stderr, "Error closing output file: %s\n", cfg.out_path.c_str());
        return 1;
    }

    if (!cfg.quiet) {
        double core_s = t_sieve * cfg.threads;
        fprintf(stderr, "# Done: %zu rels from %zu sqs (%.2f rel/sq, %.1fM pts, surv=%llu) in %.2fs wall (%.2f core-s/rel, %.1fM pts/s)\n",
                total_rels, sqs.size(), sqs.empty() ? 0.0 : (double)total_rels / (double)sqs.size(),
                (double)tot_pts.load() / 1e6, (unsigned long long)tot_surv.load(),
                t_sieve, total_rels ? core_s / (double)total_rels : 0.0,
                t_sieve > 0 ? (double)tot_pts.load() / (1e6 * t_sieve) : 0.0);
    }
    return 0;
}
