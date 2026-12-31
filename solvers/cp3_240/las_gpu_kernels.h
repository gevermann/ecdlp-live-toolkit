// Clean-room MIT shared GPU v4 + host-emulation kernel logic for 2D Conjugation NFS sieving.
// v4 Architecture:
//   - Direct 1-level per-slice K1 -> d_fine (deletes K2 & d_coarse, 5x less bucket DRAM traffic!)
//     with split 16B read-only DeviceBPConst + 8B DeviceBPCur (early-exit when cur.j >= j_end).
//   - 40.0 KB single-buffer SMEM K3 (2 blocks/SM occupancy): pure-FP32 normalized segment thresholds,
//     hoisted single-row row_bonus & Tier-1a rx, SWAR 4-byte sbuf Pass-0 scan, walk-based surv_map
//     Tier-1b resieve, and transposed coalesced d_sends[si * n_blks + blk].
//   - 5-stage compacted K4 cofactorizer with 3-limb inline-PTX Mont96 P-1/P+1 + zero-invmod
//     Suyama-12 ECM96 for ALL <=96-bit cofactors (+ 128-bit fallback for 97..127-bit).
#pragma once

#include "las_common.h"

namespace las {
namespace gpu {

static constexpr u32 GPU_BLK_BITS         = 15;
static constexpr u32 GPU_BLK_SIZE         = 1u << GPU_BLK_BITS; // 32,768 bytes
static constexpr u32 GPU_BLK_MASK         = GPU_BLK_SIZE - 1u;
static constexpr u32 GPU_SEG_BITS         = 5;
static constexpr u32 GPU_SEG_SIZE         = 1u << GPU_SEG_BITS; // 32 pts/segment
static constexpr u32 GPU_N_SEGS           = GPU_BLK_SIZE >> GPU_SEG_BITS; // 1024 segments/block

// 256 coarse bands per 2048-block stripe (8 fine blocks/band -> saturates all 170 RTX 5090 SMs in K2,
// 4x less L2 atomic contention in K1, only 1.25 KB SMEM in K2!)
static constexpr u32 GPU_BAND_BITS        = 3;
static constexpr u32 GPU_BAND_BLOCKS      = 1u << GPU_BAND_BITS; // 8 fine blocks per coarse band
static constexpr u32 GPU_BAND_MASK        = GPU_BAND_BLOCKS - 1u;
static constexpr u32 GPU_STRIPE_BLOCKS    = 2048u; // 64M pts/stripe, 256 coarse bands

// Proven overflow-free log scale on GPU: for all primes p >= 3, round(0.75*log2(p))/log2(p) <= 0.8672,
// so max_ln <= 270 bits gives u8 sum <= 236 < 255 -> 100% plain 1-instruction atomicAdd on BOTH sides!
static constexpr double GPU_LOG_SCALE     = 0.75;
static constexpr u32 GPU_TINY_LIM         = 256u;   // Tier-1a: chunk-owned, 0-atomic in K3
static constexpr u32 GPU_TD_LIM_DEFAULT   = 2048u;  // Small TD primes stripped in K4a
static constexpr u32 GPU_MED_LIM_DEFAULT  = 32768u; // Tier-1b: direct-sieve & resieve in K3

// K3 single-buffer SMEM layout (39,936 B = 39.0 KB -> under 48 KB default, 2 blocks/SM occupancy!):
//   [0,     32768): sbuf[32768] (reused sequentially for Side 0, Side 1, and u8 surv_map in batches of 254!)
//   [32768, 36864): s0_mask[1024] (1 bit per point passing Side 0 exact check!)
//   [36864, 37888): seg_thr[1024] (reused sequentially for Side 0 then Side 1)
//   [37888, 39936): s_surv_pos[1024] (u16 positions of block survivors, max 1024)
static constexpr u32 GPU_MAX_BLK_SURV     = 1024u;
static constexpr u32 GPU_RESIEVE_BATCH    = 254u;  // 0..253 fit in u8 surv_map (0xff = empty)
static constexpr u32 GPU_S0_MASK_WORDS    = GPU_BLK_SIZE >> 5; // 1024 u32 words = 4096 B
static constexpr u32 K3_OFF_S0_MASK       = GPU_BLK_SIZE;
static constexpr u32 K3_OFF_SEG_THR       = K3_OFF_S0_MASK + GPU_S0_MASK_WORDS * sizeof(u32);
static constexpr u32 K3_OFF_SURV_POS      = K3_OFF_SEG_THR + GPU_N_SEGS;
static constexpr u32 K3_SMEM_BYTES        = K3_OFF_SURV_POS + GPU_MAX_BLK_SURV * sizeof(u16); // 39,936 B (39.0 KB)
static_assert(K3_SMEM_BYTES == 39936u && (K3_SMEM_BYTES % 8 == 0), "K3_SMEM_BYTES must be 39936 and 8-byte aligned");

static constexpr u32 GPU_MAX_SURV_FB      = 32u;
static constexpr u32 GPU_MAX_REL_FACS     = 80u;
static constexpr u32 GPU_MAX_TASK_LP      = 12u; // after K4a strips all p<=2048, 2053^12 > 2^132 > 2^127!
static constexpr u32 GPU_MAX_HORIZ_SM     = 128u;
static constexpr u32 GPU_MAX_HORIZ_BKT    = 256u;
static constexpr u32 GPU_MAX_ALWAYS_BKT   = 32u;
static constexpr u32 GPU_MAX_CONTENT      = 32u;

// Overflow flag indices (checked in K4a for min_p safety AND on host after every special-q!)
enum OverflowKind : u32 {
    OV_COARSE      = 0,
    OV_FINE        = 1,
    OV_BLK_SURV    = 2,
    OV_BATCH_SURV  = 3,
    OV_SURV_FB     = 4,
    OV_REL_OUT     = 5,
    OV_HORIZ_BKT   = 6,
    OV_ALWAYS_BKT  = 7,
    OV_SM_HORIZ    = 8,
    OV_TASKS       = 9,
    OV_COUNT       = 10
};

// 32-bit FineHit layout (31 bits used):
//   bits  0..14 (15b): local_pos in [0, 32767]
//   bits 15..30 (16b): local_id inside slice in [0, 65534]
LAS_HD u32 pack_fine_hit(u32 local_id, u32 local_pos) {
    return ((local_id & 0xffffu) << GPU_BLK_BITS) | (local_pos & GPU_BLK_MASK);
}
LAS_HD u32 unpack_fine_pos(u32 fh) { return fh & GPU_BLK_MASK; }
LAS_HD u32 unpack_fine_lid(u32 fh) { return fh >> GPU_BLK_BITS; }

// Exact branchless 4-byte unsigned comparison: bit 7 of byte k is 1 iff byte k >= t0 (all t0 in 0..255)
LAS_HD u32 swar_ge_u8x4(u32 w, u8 t0) {
    u32 hi = w & 0x80808080u;
    if (t0 < 128u) {
        u32 bias = (128u - (u32)t0) * 0x01010101u;
        return hi | (((w & 0x7f7f7f7fu) + bias) & 0x80808080u);
    } else {
        u32 bias = (256u - (u32)t0) * 0x01010101u;
        return hi & (((w & 0x7f7f7f7fu) + bias) & 0x80808080u);
    }
}

struct DevicePoly {
    int deg[2];
    i256 c[2][MAX_DEG + 1];
    double cd[2][MAX_DEG + 1];
    float cf[2][MAX_DEG + 1]; // normalized cd[s][k] / max_k |cd[s][k]| in [-1, +1]
    float c_log2_scale[2];    // log2(max_k |cd[s][k]|)
    double skew;
};

inline DevicePoly make_device_poly(const PolyPair &pp) {
    DevicePoly dpp{};
    dpp.deg[0] = pp.deg[0];
    dpp.deg[1] = pp.deg[1];
    dpp.skew = pp.skew;
    for (int s = 0; s < 2; s++) {
        double max_c = 0.0;
        for (int k = 0; k <= MAX_DEG; k++) {
            dpp.c[s][k] = pp.c[s][k];
            dpp.cd[s][k] = pp.cd[s][k];
            if (k <= pp.deg[s]) {
                double ac = (pp.cd[s][k] < 0.0) ? -pp.cd[s][k] : pp.cd[s][k];
                if (ac > max_c) max_c = ac;
            }
        }
        if (max_c <= 0.0) max_c = 1.0;
        dpp.c_log2_scale[s] = (float)std::log2(max_c);
        for (int k = 0; k <= pp.deg[s]; k++) {
            dpp.cf[s][k] = (float)(pp.cd[s][k] / max_c);
        }
    }
    return dpp;
}

struct DeviceBucketFBEntry {
    u32 p;
    u32 r;
    u64 fast_inv;
    u16 slice_id;
    u16 local_id;
};

struct DeviceSliceMeta {
    u32 offset;
    u32 count;
    u8  logp;
    u8  pad[3];
};

// Uploaded ONCE at startup; transformed per special-q on GPU by k_transform_small!
struct DeviceSmallRawEntry {
    u32 m;
    u32 r;
    u64 fast_inv;
    u8  logp;
    u8  is_pow;
    u8  need_resieve; // 1 for primes in (td_lim, med_lim], 0 for p <= td_lim or prime powers
    u8  pad;
};

struct DeviceSmallLatPrime {
    u32 m;
    u32 step;
    u32 start0;
    u64 fast_inv;
    u8  logp;
    u8  need_resieve;
    u8  pad[2];
};

struct DeviceHorizSmallPrime {
    u32 m;
    u8  logp;
    u8  pad[3];
};

struct DeviceSmallTDPrime {
    u32 p;
    u64 fast_inv;
    u64 pinv;
    u32 r_off;
    u8  n_roots;
    u8  has_proj;
    u8  pad[2];
};

// Split bucket-prime lattice state for 128-bit RO + 64-bit RW coalesced loads:
//   DeviceBPConst (16 B, read-only across stripes):
//     w0 bits 30..31 = mode (0=skip, 1=FK p>=W, 2=row-walk p<W, 3=vertical r_lat==0)
//     mode 1: w0[29:0]=fk_a (<W<=2^17), w1=fk_b, w2=fk_c (<=W<=2^17), w3=fk_d
//     mode 2: w0[29:0]=step (<p<W<=2^17), w1=p, w2=0, w3=0
//     mode 3: w0=(3u<<30), w1=w2=w3=0
//   DeviceBPCur (8 B, read/write only when cur.j < j_end; mode 0 sets j = 0xffffffffu!)
struct alignas(16) DeviceBPConst {
    u32 w0;
    u32 w1;
    u32 w2;
    u32 w3;
};

struct alignas(8) DeviceBPCur {
    u32 x;
    u32 j;
};

// Compact (~620 B) per-special-q sieve params (sm_horiz lives in device arrays filled by k_transform_small!)
struct DeviceSieveParams {
    QBasis qb;
    PolyValleys valleys[2];
    u64 sq_q;
    int sqside;
    int logI;
    u32 W;
    u32 halfW;
    u32 J;
    u32 lim[2];
    int lpb[2];
    int mfb[2];
    double lambda[2];
    int ncurves[2];
    u32 ecm_b1;
    double slack[2];
    double sieve_scale[2];
    double log2_sq;
    u8 fast_add_ok[2];
    u8 content_truncated[2];
    u8 fixed_neg_sq;
    u32 n_content[2];
    u32 n_td_primes[2];
    u32 content_primes[2][GPU_MAX_CONTENT];
};

struct DeviceSurvivor {
    u64 gpos;
    u32 fb_p[2][GPU_MAX_SURV_FB];
    u32 n_fb[2];
};

// Compact task produced by K4a (TD + norm + PRP filter) for the ~5-8% survivors that need cofac/emit
struct DeviceCofacTask {
    u64  gpos;
    i64  a;
    u64  b;
    u128 rem[2];
    u64  eff_min_p[2];
    u32  surv_idx;
    u8   eff_mfb[2];
    u8   active_side;
    u8   done_mask; // bit 0 = side 0 done, bit 1 = side 1 done
    u64  lp[2][GPU_MAX_TASK_LP];
    u8   n_lp[2];
    u8   pad[6];
};

struct DeviceRelation {
    i64 a;
    u64 b;
    u64 p0[GPU_MAX_REL_FACS]; // sorted ascending!
    u64 p1[GPU_MAX_REL_FACS]; // sorted ascending!
    u16 n0;
    u16 n1;
};

// Fast 32-bit Euclidean modular inverse mod m (works for BOTH primes and prime powers; 0 if gcd != 1)
LAS_HD u32 invmod32_prime(u32 a, u32 m) {
    u32 r0 = m, r1 = a;
    i64 t0 = 0, t1 = 1;
    while (r1 != 0) {
        u32 q = r0 / r1;
        u32 nr = r0 - q * r1;
        i64 nt = t0 - (i64)q * t1;
        r0 = r1; r1 = nr;
        t0 = t1; t1 = nt;
    }
    if (r0 != 1) return 0;
    return (u32)(t0 < 0 ? t0 + (i64)m : t0);
}

// Transform ONE small/medium Tier-1 entry (prime or prime power) into lattice coords.
// Returns: 1 = normal (out_lat filled), 0 = horizontal (c0==0,c1!=0), 2 = always (c0==0,c1==0), 3 = skip.
LAS_HD int gpu_transform_small_entry(const DeviceSmallRawEntry &e, const QBasis &qb,
                                     u64 sq_q, int side, int sqside, u32 halfW,
                                     DeviceSmallLatPrime &out_lat) {
    if (side == sqside && sq_q <= (u64)e.m && ((u64)e.m % sq_q) == 0ULL) return 3;
    const u32 m = e.m;
    const u64 inv = e.fast_inv;
    const u32 b0m = fast_mod_i64(qb.b0, m, inv);
    const u32 b1m = fast_mod_i64(qb.b1, m, inv);
    u32 c0, c1;
    if (e.r == m) {
        c0 = b0m; c1 = b1m;
    } else {
        const u32 a0m = fast_mod_i64(qb.a0, m, inv);
        const u32 a1m = fast_mod_i64(qb.a1, m, inv);
        u32 rb0 = fast_mod64((u64)e.r * (u64)b0m, m, inv);
        c0 = (a0m >= rb0) ? (a0m - rb0) : (a0m + (m - rb0));
        u32 rb1 = fast_mod64((u64)e.r * (u64)b1m, m, inv);
        c1 = (a1m >= rb1) ? (a1m - rb1) : (a1m + (m - rb1));
    }
    if (c0 == 0) return (c1 != 0) ? 0 : 2;
    u32 inv_c0 = invmod32_prime(c0, m);
    if (inv_c0 == 0) return 3;
    u32 neg_c1 = c1 ? (m - c1) : 0u;
    u32 r_lat = fast_mod64((u64)neg_c1 * (u64)inv_c0, m, inv);
    out_lat.m = m;
    out_lat.step = r_lat;
    out_lat.start0 = fast_mod64((u64)halfW, m, inv);
    out_lat.fast_inv = inv;
    out_lat.logp = e.logp;
    out_lat.need_resieve = e.need_resieve;
    out_lat.pad[0] = 0; out_lat.pad[1] = 0;
    return 1;
}

// Transform ONE bucket FB entry (p, r) into split (DeviceBPConst, DeviceBPCur).
// Sets out_deg = 0 (normal), 1 (horiz: c0==0,c1!=0), 2 (always: c0==0,c1==0), 3 (skip: p==sq.q).
LAS_HD void gpu_transform_bucket_entry(const DeviceBucketFBEntry &e, const QBasis &qb,
                                       u64 sq_q, int side, int sqside,
                                       u32 W, u32 halfW,
                                       DeviceBPConst &out_c, DeviceBPCur &out_cur, int &out_deg) {
    out_c = {0u, 0u, 0u, 0u};
    out_cur = {0u, 0xffffffffu};
    out_deg = 0;

    if (side == sqside && (u64)e.p == sq_q) { out_deg = 3; return; }

    const u32 p = e.p;
    const u64 inv = e.fast_inv;
    const u32 b0m = fast_mod_i64(qb.b0, p, inv);
    const u32 b1m = fast_mod_i64(qb.b1, p, inv);
    u32 c0, c1;
    if (e.r == p) {
        c0 = b0m; c1 = b1m;
    } else {
        const u32 a0m = fast_mod_i64(qb.a0, p, inv);
        const u32 a1m = fast_mod_i64(qb.a1, p, inv);
        u32 rb0 = fast_mod64((u64)e.r * (u64)b0m, p, inv);
        c0 = (a0m >= rb0) ? (a0m - rb0) : (a0m + (p - rb0));
        u32 rb1 = fast_mod64((u64)e.r * (u64)b1m, p, inv);
        c1 = (a1m >= rb1) ? (a1m - rb1) : (a1m + (p - rb1));
    }
    if (c0 == 0) {
        out_deg = (c1 == 0) ? 2 : 1;
        return;
    }
    u32 inv_c0 = invmod32_prime(c0, p);
    if (inv_c0 == 0) { out_deg = 3; return; }
    u32 neg_c1 = c1 ? (p - c1) : 0u;
    u32 r_lat = fast_mod64((u64)neg_c1 * (u64)inv_c0, p, inv);

    if (r_lat == 0 && p >= W) {
        out_c = {(3u << 30), 0u, 0u, 0u};
        out_cur = {halfW, 1u};
    } else if (p >= W) {
        FKBasis fk = fk_reduce_2d(p, r_lat, W);
        out_c = {(1u << 30) | (fk.a & 0x3fffffffu), fk.b, fk.c, fk.d};
        u32 x = halfW, j = 0;
        if (x >= fk.c) { x -= fk.c; j += fk.d; }
        else if (x < W - fk.a) { x += fk.a; j += fk.b; }
        else { x = (u32)((i32)x + (i32)fk.a - (i32)fk.c); j += fk.b + fk.d; }
        out_cur = {x, j};
    } else {
        out_c = {(2u << 30) | (r_lat & 0x3fffffffu), p, 0u, 0u};
        out_cur = {fast_mod64((u64)halfW + (u64)r_lat, p, inv), 1u};
    }
}

// Compute scaled row bonus for ONE side from horizontal small primes, horizontal med/bucket primes,
// always-hitting primes, and content primes!
LAS_HD double gpu_row_bonus_side(const DeviceSieveParams &sp, int side, u32 j,
                                 const DeviceHorizSmallPrime *sm_horiz, u32 n_sm_horiz,
                                 const u32 *horiz_bkt, u32 n_horiz_bkt,
                                 const u32 *always_bkt, u32 n_always_bkt) {
    const double sc = sp.sieve_scale[side];
    double hb = 0.0;
    if (j > 0) {
        for (u32 hi = 0; hi < n_sm_horiz; hi++) {
            if (j % sm_horiz[hi].m == 0) hb += (double)sm_horiz[hi].logp;
        }
        for (u32 hi = 0; hi < n_horiz_bkt; hi++) {
            u32 p = horiz_bkt[hi];
            if (p > 0 && j % p == 0) hb += fast_log2_pos((double)p) * sc;
        }
    }
    for (u32 ai = 0; ai < n_always_bkt; ai++) {
        u32 p = always_bkt[ai];
        if (p > 1) hb += fast_log2_pos((double)p) * sc;
    }
    for (u32 ci = 0; ci < sp.n_content[side]; ci++) {
        u32 p = sp.content_primes[side][ci];
        if (p > 1) hb += fast_log2_pos((double)p) * sc;
    }
    return hb;
}

// Overflow-free pure-FP32 normalized homogeneous log2(|F(a, b)|) (zero FP64 on GeForce!)
// Tracks Higham Horner forward error bound s = sum_k |cf[k]| |an|^k |bn|^{deg-k} so that
// av_lo = |v| - 2e-5f * s is a strictly conservative lower bound even under --use_fast_math!
// Returns conservative log2 lower bound >= 0 and sets out_val with sign of F(fa, fb).
LAS_HD float eval_homog_log2_f(const float *cf, int deg, float fa, float fb,
                               float c_log2_scale, float &out_val) {
    float af = fabsf(fa), bf = fabsf(fb);
    float m = (af > bf) ? af : bf;
    if (m <= 0.0f) { out_val = 0.0f; return 0.0f; }
    float inv_m = 1.0f / m;
    float an = fa * inv_m;
    float bn = fb * inv_m;
    float aan = fabsf(an), abn = fabsf(bn);
    float v = cf[deg];
    float s = fabsf(v);
    float bp = 1.0f, abp = 1.0f;
    for (int k = deg - 1; k >= 0; k--) {
        bp *= bn;
        abp *= abn;
        v = v * an + cf[k] * bp;
        s = s * aan + fabsf(cf[k]) * abp;
    }
    out_val = v;
    float av_lo = fabsf(v) - 2e-5f * s;
    if (av_lo <= 1e-30f) return 0.0f;
#ifdef __CUDA_ARCH__
    float ln = (float)deg * __log2f(m) + c_log2_scale + __log2f(av_lo);
#else
    float ln = (float)deg * log2f(m) + c_log2_scale + log2f(av_lo);
#endif
    return (ln > 0.0f) ? ln : 0.0f;
}

// Compute conservative FP32 lower-bound threshold for ONE 32-point segment `seg` on ONE `side`!
// Exact i128 endpoint coordinates + Higham Horner error bound + -0.05f margin guarantees
// seg_thr_fp32 <= floor(min_i req_fp64) so exact FP64 gpu_check_exact_point_side never drops a survivor!
LAS_HD u8 gpu_compute_one_segment_thr_side(const DevicePoly &pp, const DeviceSieveParams &sp, int side,
                                           u64 gpos_lo, u32 len, u32 seg,
                                           const DeviceHorizSmallPrime *sm_horiz, u32 n_sm_horiz,
                                           const u32 *horiz_bkt, u32 n_horiz_bkt,
                                           const u32 *always_bkt, u32 n_always_bkt,
                                           bool use_cached_hb = false, double cached_hb = 0.0) {
    u32 p0 = seg << GPU_SEG_BITS;
    if (p0 >= len) return 255;
    u32 p1 = p0 + GPU_SEG_SIZE - 1u;
    if (p1 >= len) p1 = len - 1u;
    u64 gp0 = gpos_lo + p0;
    u32 j = (u32)(gp0 >> sp.logI);
    u32 x0 = (u32)(gp0 & (sp.W - 1u));
    u32 x1 = x0 + (p1 - p0);
    u32 j_eff = (j > 0 ? j : 1u);
    i32 i0 = (i32)x0 - (i32)sp.halfW;
    i32 i1 = (i32)x1 - (i32)sp.halfW;
    double fj_d = (double)j_eff;
    double fi0_d = (double)i0;
    double fi1_d = (double)i1;

    const PolyValleys &pv = sp.valleys[side];
    for (u8 ri = 0; ri < pv.n_roots; ri++) {
        double ic = fj_d * pv.roots[ri];
        if (ic >= fi0_d - 0.5 && ic <= fi1_d + 0.5) return 0;
    }

    // Exact integer endpoint evaluation (prevents 24-bit truncation on large/unbalanced bases!)
    float fa0 = (float)((i128)i0 * (i128)sp.qb.a0 + (i128)j_eff * (i128)sp.qb.a1);
    float fb0 = (float)((i128)i0 * (i128)sp.qb.b0 + (i128)j_eff * (i128)sp.qb.b1);
    float fa1 = (float)((i128)i1 * (i128)sp.qb.a0 + (i128)j_eff * (i128)sp.qb.a1);
    float fb1 = (float)((i128)i1 * (i128)sp.qb.b0 + (i128)j_eff * (i128)sp.qb.b1);

    const float *cf = pp.cf[side];
    const int deg = pp.deg[side];
    const float c_l2 = pp.c_log2_scale[side];

    float v0 = 0.0f, v1 = 0.0f;
    float ln0 = eval_homog_log2_f(cf, deg, fa0, fb0, c_l2, v0);
    float ln1 = eval_homog_log2_f(cf, deg, fa1, fb1, c_l2, v1);
    if ((v0 < 0.0f) != (v1 < 0.0f)) return 0;
    float ln = (ln0 < ln1) ? ln0 : ln1;

    for (u8 ei = 0; ei < pv.n_extrema; ei++) {
        double ext = pv.extrema[ei];
        double ic = fj_d * ext;
        if (ic > fi0_d && ic < fi1_d) {
            float fae = (float)(fj_d * (ext * (double)sp.qb.a0 + (double)sp.qb.a1));
            float fbe = (float)(fj_d * (ext * (double)sp.qb.b0 + (double)sp.qb.b1));
            float vc = 0.0f;
            float lnc = eval_homog_log2_f(cf, deg, fae, fbe, c_l2, vc);
            if (lnc < ln) ln = lnc;
        }
    }
    if (side == sp.sqside) ln -= (float)sp.log2_sq;
    float hb = use_cached_hb ? (float)cached_hb
                             : (float)gpu_row_bonus_side(sp, side, j, sm_horiz, n_sm_horiz,
                                                         horiz_bkt, n_horiz_bkt, always_bkt, n_always_bkt);
    int t = (int)floorf((ln - (float)sp.slack[side] - 0.05f) * (float)sp.sieve_scale[side] - hb);
    if (t < 0) t = 0;
    if (t > 245) t = 245;
    return (u8)t;
}

// Exact per-point log2 check for ONE side (side==0 also checks j > 0 && gcd(|i|, j) == 1)
LAS_HD bool gpu_check_exact_point_side(const DevicePoly &pp, const DeviceSieveParams &sp, int side,
                                       u64 gpos_lo, u32 pos, u8 s_val,
                                       const DeviceHorizSmallPrime *sm_horiz, u32 n_sm_horiz,
                                       const u32 *horiz_bkt, u32 n_horiz_bkt,
                                       const u32 *always_bkt, u32 n_always_bkt,
                                       bool use_cached_hb = false, double cached_hb = 0.0) {
    u64 gp = gpos_lo + pos;
    u32 j = (u32)(gp >> sp.logI);
    if (j == 0) return false;
    i32 i = (i32)(gp & (sp.W - 1u)) - (i32)sp.halfW;
    if (side == 0) {
        u32 abs_i = (i < 0) ? (u32)(-i) : (u32)i;
        if (gcd32(abs_i, j) != 1u) return false;
    }

    double a = (double)i * (double)sp.qb.a0 + (double)j * (double)sp.qb.a1;
    double b = (double)i * (double)sp.qb.b0 + (double)j * (double)sp.qb.b1;
    double v = eval_homog_signed_d(pp.cd[side], pp.deg[side], a, b);
    double av = (v < 0.0) ? -v : v;
    double ln = (av <= 1.0) ? 0.0 : fast_log2_pos(av);
    if (side == sp.sqside) ln -= sp.log2_sq;
    double hb = use_cached_hb ? cached_hb
                              : gpu_row_bonus_side(sp, side, j, sm_horiz, n_sm_horiz,
                                                   horiz_bkt, n_horiz_bkt, always_bkt, n_always_bkt);
    double req = (ln - sp.slack[side]) * sp.sieve_scale[side] - hb;
    if (req > 245.0) req = 245.0;
    return ((double)s_val >= req);
}

// Tiny LAS_HD insertion sort for small prime lists (n <= GPU_MAX_REL_FACS)
LAS_HD void sort_u64_small(u64 *arr, u16 n) {
    for (u16 i = 1; i < n; i++) {
        u64 key = arr[i];
        int j = (int)i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
}

// ============================================================================
// Split-Queue GPU Cofactorization Logic (K4a / K4b / K4c_pm1 / K4c_ecm / K4c_reduce / K4_emit)
// ============================================================================

// Shared helper: strip all known primes on ONE side; optionally record them into flist (if flist != nullptr).
// Returns false if norm is 0 or flist overflows GPU_MAX_REL_FACS.
LAS_HD bool gpu_strip_known_side(const DevicePoly &pp, const DeviceSieveParams &sp, int side,
                                 const DeviceSurvivor &sv, i64 a, i64 b_val, u32 j,
                                 const DeviceSmallTDPrime *td_p, const u32 *td_r,
                                 const u32 *horiz_bkt, u32 n_horiz,
                                 const u32 *always_bkt, u32 n_always,
                                 u256 &out_val, u64 *flist, u16 &nf) {
    u256 val = eval_homog_abs_u256(pp.c[side], pp.deg[side], a, b_val);
    if (val.is_zero()) return false;

    int n2 = strip_pow2_u256(val);
    if (flist) {
        if ((u32)nf + (u32)n2 > GPU_MAX_REL_FACS) return false;
        for (int k = 0; k < n2; k++) flist[nf++] = 2ULL;
    }

    if (side == sp.sqside && sp.sq_q > 2ULL) {
        const u64 sq_pinv = inv_mod_2_64(sp.sq_q);
        while (divexact_u256_odd(val, sp.sq_q, sq_pinv)) {
            if (flist) {
                if (nf >= GPU_MAX_REL_FACS) return false;
                flist[nf++] = sp.sq_q;
            }
        }
    }

    u32 n_fb = (sv.n_fb[side] > GPU_MAX_SURV_FB) ? GPU_MAX_SURV_FB : sv.n_fb[side];
    for (u32 k = 0; k < n_fb; k++) {
        u32 p = sv.fb_p[side][k];
        if (p <= 2u) continue;
        u64 pinv = inv_mod_2_64((u64)p);
        while (divexact_u256_odd(val, (u64)p, pinv)) {
            if (flist) {
                if (nf >= GPU_MAX_REL_FACS) return false;
                flist[nf++] = (u64)p;
            }
        }
    }

    for (u32 k = 0; k < n_horiz; k++) {
        u32 p = horiz_bkt[k];
        if (p > 2u && (j % p) == 0) {
            u64 pinv = inv_mod_2_64((u64)p);
            while (divexact_u256_odd(val, (u64)p, pinv)) {
                if (flist) {
                    if (nf >= GPU_MAX_REL_FACS) return false;
                    flist[nf++] = (u64)p;
                }
            }
        }
    }

    for (u32 k = 0; k < n_always; k++) {
        u32 p = always_bkt[k];
        if (p > 2u) {
            u64 pinv = inv_mod_2_64((u64)p);
            while (divexact_u256_odd(val, (u64)p, pinv)) {
                if (flist) {
                    if (nf >= GPU_MAX_REL_FACS) return false;
                    flist[nf++] = (u64)p;
                }
            }
        }
    }

    for (u32 k = 0; k < sp.n_content[side]; k++) {
        u32 p = sp.content_primes[side][k];
        if (p > 2u) {
            u64 pinv = inv_mod_2_64((u64)p);
            while (divexact_u256_odd(val, (u64)p, pinv)) {
                if (flist) {
                    if (nf >= GPU_MAX_REL_FACS) return false;
                    flist[nf++] = (u64)p;
                }
            }
        }
    }

    const u32 n_td = sp.n_td_primes[side];
    for (u32 ti = 0; ti < n_td; ti++) {
        if (val.is_one()) break;
        const DeviceSmallTDPrime tp = td_p[ti];
        u32 p = tp.p;
        if (p <= 2u) continue;
        u32 bm = fast_mod64((u64)b_val, p, tp.fast_inv);
        bool hits = false;
        if (bm == 0) {
            hits = (tp.has_proj != 0);
        } else {
            u32 am = fast_mod_i64(a, p, tp.fast_inv);
            for (u8 ri = 0; ri < tp.n_roots; ri++) {
                u32 r = td_r[tp.r_off + ri];
                if (fast_mod64((u64)bm * (u64)r, p, tp.fast_inv) == am) { hits = true; break; }
            }
        }
        if (hits) {
            while (divexact_u256_odd(val, (u64)p, tp.pinv)) {
                if (flist) {
                    if (nf >= GPU_MAX_REL_FACS) return false;
                    flist[nf++] = (u64)p;
                }
            }
        }
    }

    out_val = val;
    return true;
}

// Route remaining cofactor into queue: 2 = q64 (<=64b), 3 = q96 (<=96b Mont96 PTX), 4 = q128 (97..127b).
// When ncurves > 0, route <=64b directly to lockstep Mont96 (benchmarked 2-4x faster than divergent
// thread-local squfof64/brent_rho64 on RTX 5090; q64 runs only when ncurves == 0).
LAS_HD int gpu_route_rem(u128 v, int ncurves = 0) {
    if ((v >> 96) == 0) {
        if (ncurves == 0 && v <= ~0ULL) return 2;
        return 3;
    }
    return 4;
}

// K4a: Ultra-lightweight TD + norm + dead-zone + PRP filter (ZERO ECM/SQUFOF/DeviceRelation on stack!).
// Rejects ~93% of survivors immediately.
// Returns: 0 = reject, 1 = done (0LP/1LP smooth!), 2 = q64, 3 = q96 (<=96b), 4 = q128 (>96b).
LAS_HD int gpu_cofac_td_filter_one(const DevicePoly &pp, const DeviceSieveParams &sp,
                                   const DeviceSurvivor &sv, u32 surv_idx,
                                   const DeviceSmallTDPrime *td_p0, const u32 *td_r0,
                                   const DeviceSmallTDPrime *td_p1, const u32 *td_r1,
                                   const u32 *horiz_bkt0, u32 n_horiz0,
                                   const u32 *horiz_bkt1, u32 n_horiz1,
                                   const u32 *always_bkt0, u32 n_always0,
                                   const u32 *always_bkt1, u32 n_always1,
                                   bool global_strip_overflow,
                                   DeviceCofacTask &out_tk) {
    u64 gp = sv.gpos;
    u32 j = (u32)(gp >> sp.logI);
    i32 i = (i32)(gp & (sp.W - 1u)) - (i32)sp.halfW;
    const i128 a128 = (i128)i * (i128)sp.qb.a0 + (i128)j * (i128)sp.qb.a1;
    const i128 b128 = (i128)i * (i128)sp.qb.b0 + (i128)j * (i128)sp.qb.b1;
    constexpr i128 MAX_AB = (i128)0x7fffffffffffffffLL;
    if (a128 > MAX_AB || a128 < -MAX_AB || b128 > MAX_AB || b128 < -MAX_AB) return 0;
    i64 a = (i64)a128;
    i64 b_val = (i64)b128;
    if (b_val < 0 || (b_val == 0 && a < 0)) { a = -a; b_val = -b_val; }
    if (a == 0 && b_val == 0) return 0;
    // Under x -> -x (AUTOM2_NEG) fixed-point special-q, skip a < 0 iff twin (-a, b) lies inside the sieve box.
    if (sp.fixed_neg_sq && a < 0 && autom2_neg_twin_in_box(sp.qb, sp.halfW, sp.J, a, b_val)) return 0;
    u64 abs_a = (a < 0) ? (u64)(-(a + 1)) + 1ULL : (u64)a;
    if (gcd64(abs_a, (u64)b_val) != 1ULL) return 0;

    u128 rem128[2] = {1, 1};
    u64 eff_min_p[2] = {1ULL, 1ULL};
    u8 eff_mfb[2] = {0, 0};
    u8 done_mask = 0;
    u64 single_lp[2] = {0, 0};

    for (int side = 0; side < 2; side++) {
        u256 val;
        u16 dummy_nf = 0;
        if (!gpu_strip_known_side(pp, sp, side, sv, a, b_val, j,
                                  side == 0 ? td_p0 : td_p1, side == 0 ? td_r0 : td_r1,
                                  side == 0 ? horiz_bkt0 : horiz_bkt1, side == 0 ? n_horiz0 : n_horiz1,
                                  side == 0 ? always_bkt0 : always_bkt1, side == 0 ? n_always0 : n_always1,
                                  val, nullptr, dummy_nf)) {
            return 0;
        }
        const bool incomplete = global_strip_overflow || (sv.n_fb[side] > GPU_MAX_SURV_FB) || (sp.content_truncated[side] != 0);
        const u64 min_p = incomplete ? 1ULL : ((u64)sp.lim[side] + 1ULL);
        const int max_rbits = incomplete ? 127 : ((sp.mfb[side] < 127) ? sp.mfb[side] : 127);
        int rbits = val.bit_length();
        if (rbits > max_rbits || !val.fits_u128()) return 0;

        eff_min_p[side] = min_p;
        eff_mfb[side] = (u8)max_rbits;
        u128 v128 = val.to_u128();
        const u64 lpb_lim = 1ULL << sp.lpb[side];

        if (v128 == 1) {
            done_mask |= (u8)(1u << side);
            rem128[side] = 1;
        } else if (v128 <= lpb_lim && is_prime64((u64)v128)) {
            done_mask |= (u8)(1u << side);
            single_lp[side] = (u64)v128;
            rem128[side] = 1;
        } else {
            if (v128 > lpb_lim) {
                const u128 min_p2 = (min_p > 1ULL) ? ((u128)min_p * min_p) : 0;
                const u128 lpb2 = (u128)lpb_lim * lpb_lim;
                const u128 min_p3 = (min_p > 1ULL && min_p < (1ULL << 42)) ? (min_p2 * min_p) : 0;
                if (min_p2 > 0 && v128 < min_p2) return 0;
                if (min_p3 > 0 && v128 > lpb2 && v128 < min_p3) return 0;
                if (v128 <= ~0ULL) {
                    if (is_prp64_base2((u64)v128)) return 0;
                } else {
                    if (is_prp128_base2(v128)) return 0;
                }
            }
            rem128[side] = v128;
        }
    }

    out_tk.gpos = gp;
    out_tk.a = a;
    out_tk.b = (u64)b_val;
    out_tk.rem[0] = rem128[0];
    out_tk.rem[1] = rem128[1];
    out_tk.eff_min_p[0] = eff_min_p[0];
    out_tk.eff_min_p[1] = eff_min_p[1];
    out_tk.surv_idx = surv_idx;
    out_tk.eff_mfb[0] = eff_mfb[0];
    out_tk.eff_mfb[1] = eff_mfb[1];
    out_tk.done_mask = done_mask;
    out_tk.n_lp[0] = 0;
    out_tk.n_lp[1] = 0;
    for (int s = 0; s < 2; s++) {
        if (single_lp[s] > 1ULL) out_tk.lp[s][out_tk.n_lp[s]++] = single_lp[s];
    }

    if (done_mask == 3u) {
        out_tk.active_side = 0;
        return 1;
    }
    u8 act = 0;
    if (done_mask == 1u) act = 1;
    else if (done_mask == 2u) act = 0;
    else act = (bitlen128(rem128[0]) <= bitlen128(rem128[1])) ? 0 : 1;
    out_tk.active_side = act;
    return gpu_route_rem(rem128[act], sp.ncurves[act]);
}

// Helper: advance task state when active_side was split into fac_a * fac_b (1 < fac_a <= fac_b).
// Returns: 0 = reject, 1 = done (both sides smooth), 2 = q64, 3 = q96, 4 = q128.
LAS_HD int gpu_task_advance_split(DeviceCofacTask &tk, const DeviceSieveParams &sp,
                                  u128 fac_a, u128 fac_b) {
    const int s = (int)tk.active_side;
    const u64 lpb_lim = 1ULL << sp.lpb[s];
    const u64 min_p = tk.eff_min_p[s];
    const u128 min_p2 = (min_p > 1ULL) ? ((u128)min_p * min_p) : 0;
    const u128 lpb2   = (u128)lpb_lim * lpb_lim;
    const u128 min_p3 = (min_p > 1ULL && min_p < (1ULL << 42)) ? (min_p2 * min_p) : 0;

    if (fac_b > lpb_lim) {
        if (min_p2 > 0 && fac_b < min_p2) return 0;
        if (min_p3 > 0 && fac_b > lpb2 && fac_b < min_p3) return 0;
        bool bp = (fac_b <= ~0ULL) ? is_prp64_base2((u64)fac_b) : is_prp128_base2(fac_b);
        if (bp) return 0;
    }
    if (fac_a > lpb_lim) {
        if (min_p2 > 0 && fac_a < min_p2) return 0;
        if (min_p3 > 0 && fac_a > lpb2 && fac_a < min_p3) return 0;
        bool ap = (fac_a <= ~0ULL) ? is_prp64_base2((u64)fac_a) : is_prp128_base2(fac_a);
        if (ap) return 0;
    }

    bool a_done = false, b_done = false;
    if (fac_a <= lpb_lim && is_prime64((u64)fac_a)) {
        if (tk.n_lp[s] >= GPU_MAX_TASK_LP) return 0;
        tk.lp[s][tk.n_lp[s]++] = (u64)fac_a;
        a_done = true;
    }
    if (fac_b <= lpb_lim && is_prime64((u64)fac_b)) {
        if (tk.n_lp[s] >= GPU_MAX_TASK_LP) return 0;
        tk.lp[s][tk.n_lp[s]++] = (u64)fac_b;
        b_done = true;
    }

    if (a_done && b_done) {
        tk.rem[s] = 1;
        tk.done_mask |= (u8)(1u << s);
        if (tk.done_mask == 3u) return 1;
        u8 other = (u8)(1 - s);
        tk.active_side = other;
        return gpu_route_rem(tk.rem[other], sp.ncurves[other]);
    }
    if (!a_done && !b_done) {
        // Since fac_a <= fac_b and fac_a * fac_b < 2^128, fac_a ALWAYS fits in u64!
        if (!cofac_split_u64((u64)fac_a, lpb_lim, min_p, tk.lp[s], tk.n_lp[s], GPU_MAX_TASK_LP)) {
            return 0;
        }
        tk.rem[s] = fac_b;
        return gpu_route_rem(fac_b, sp.ncurves[s]);
    }
    u128 rem_c = a_done ? fac_b : fac_a;
    tk.rem[s] = rem_c;
    return gpu_route_rem(rem_c, sp.ncurves[s]);
}

// K4b: 64-bit-only cofactorizer (ZERO Mont96/Mont128 registers!).
// On a rare split_composite64 miss with sp.ncurves[s] > 0, folds unfactored stack back and hands off to q96.
// Returns: 0 = reject, 1 = done, 2 = q64, 3 = q96, 4 = q128.
LAS_HD int gpu_cofac_split64_one(DeviceCofacTask &tk, const DeviceSieveParams &sp) {
    const int s = (int)tk.active_side;
    const u64 lpb_lim = 1ULL << sp.lpb[s];
    u64 n = (u64)tk.rem[s];
    if (n == 0ULL) return 0;
    while ((n & 1ULL) == 0ULL) {
        if (lpb_lim < 2ULL || tk.n_lp[s] >= GPU_MAX_TASK_LP) return 0;
        tk.lp[s][tk.n_lp[s]++] = 2ULL;
        n >>= 1;
    }
    if (n > 1ULL) {
        const u64 min_p = tk.eff_min_p[s];
        const u128 min_p2 = (min_p > 1ULL) ? ((u128)min_p * min_p) : 0;
        const u128 lpb2   = (u128)lpb_lim * lpb_lim;
        const u128 min_p3 = (min_p > 1ULL && min_p < (1ULL << 42)) ? (min_p2 * min_p) : 0;
        u64 stack[12];
        int stk = 0;
        stack[stk++] = n;
        while (stk > 0) {
            u64 cur = stack[--stk];
            if (cur == 1ULL) continue;
            if (cur <= lpb_lim) {
                if (is_prime64(cur)) {
                    if (tk.n_lp[s] >= GPU_MAX_TASK_LP) return 0;
                    tk.lp[s][tk.n_lp[s]++] = cur;
                    continue;
                }
            } else {
                if (min_p2 > 0 && (u128)cur < min_p2) return 0;
                if (min_p3 > 0 && (u128)cur > lpb2 && (u128)cur < min_p3) return 0;
                if (is_prp64_base2(cur)) return 0;
            }
            u64 d = split_composite64(cur);
            if (d <= 1ULL || d >= cur) {
                // Rare 64-bit split miss: multiply remaining stack factors back into rem before q96 handoff.
                if (sp.ncurves[s] > 0) {
                    u64 rem = cur;
                    while (stk > 0) rem *= stack[--stk];
                    tk.rem[s] = (u128)rem;
                    return 3;
                }
                return 0;
            }
            u64 q = cur / d;
            u64 a = (d <= q) ? d : q;
            u64 b = (d <= q) ? q : d;
            if (b > lpb_lim) {
                if (min_p2 > 0 && (u128)b < min_p2) return 0;
                if (min_p3 > 0 && (u128)b > lpb2 && (u128)b < min_p3) return 0;
                if (is_prp64_base2(b)) return 0;
            }
            if (a > lpb_lim) {
                if (min_p2 > 0 && (u128)a < min_p2) return 0;
                if (min_p3 > 0 && (u128)a > lpb2 && (u128)a < min_p3) return 0;
                if (is_prp64_base2(a)) return 0;
            }
            bool b_done = false, a_done = false;
            if (b <= lpb_lim && is_prime64(b)) {
                if (tk.n_lp[s] >= GPU_MAX_TASK_LP) return 0;
                tk.lp[s][tk.n_lp[s]++] = b;
                b_done = true;
            }
            if (a <= lpb_lim && is_prime64(a)) {
                if (tk.n_lp[s] >= GPU_MAX_TASK_LP) return 0;
                tk.lp[s][tk.n_lp[s]++] = a;
                a_done = true;
            }
            if (!b_done) { if (stk >= 12) return 0; stack[stk++] = b; }
            if (!a_done) { if (stk >= 12) return 0; stack[stk++] = a; }
        }
    }
    tk.rem[s] = 1;
    tk.done_mask |= (u8)(1u << s);
    if (tk.done_mask == 3u) return 1;
    u8 other = (u8)(1 - s);
    tk.active_side = other;
    return gpu_route_rem(tk.rem[other], sp.ncurves[other]);
}

// K4c96_pm1: Run EITHER P-1 (method==0) OR Williams P+1 (method==1) on 3-limb Mont96!
// Returns smaller nontrivial factor g_small (< 2^48 <= u64), or 0 if not split.
LAS_HD u64 gpu_cofac_pm1_pp1_96_one(u128 cur, int method) {
    if ((cur & 1) == 0 || cur < 3 || (cur >> 96) != 0) return 0ULL;
    if (method == 0 && cur <= ~0ULL) {
        u64 sq = isqrt64((u64)cur);
        if (sq > 1ULL && sq * sq == (u64)cur) return sq;
    }
    Mont96 M(u96::from_u128(cur), true);
    u96 d = (method == 0) ? pm1_stage12(M, 210u, 2100u) : pp1_stage12(M, 6ULL, 210u, 2100u);
    u128 d128 = d.to_u128();
    if (d128 <= 1 || d128 >= cur) return 0ULL;
    u128 q = cur / d128;
    return (u64)((d128 <= q) ? d128 : q);
}

// K4c_pm1 (97..127-bit fallback): 128-bit P-1 + Williams P+1!
// Returns: 0 = reject, 1 = done, 2 = q64, 3 = q96, 4 = q128, 5 = needs ECM128!
LAS_HD int gpu_cofac_pm1_pp1_128_one(DeviceCofacTask &tk, const DeviceSieveParams &sp) {
    const int s = (int)tk.active_side;
    const u128 cur = tk.rem[s];
    if (cur <= ~0ULL) return gpu_route_rem(cur, sp.ncurves[s]);
    if ((cur >> 96) == 0) return 3;
    Mont128 M(cur, true);
    u128 d = pm1_stage12(M, 210u, 2100u);
    if (d == 0) d = pp1_stage12(M, 6ULL, 210u, 2100u);
    if (d == 0 || d == cur) return 5;
    u128 q = cur / d;
    u128 fa = (d <= q) ? d : q;
    u128 fb = (d <= q) ? q : d;
    return gpu_task_advance_split(tk, sp, fa, fb);
}

// Curve count & (sigma, B1, B2) schedule matching split_composite128 bit-for-bit!
LAS_HD int gpu_ecm128_ncurves(int bits, int lpb, int ncurves) {
    int max_c = ncurves;
    if (bits > 2 * lpb) {
        if (bits <= 76) { if (max_c > 4) max_c = 4; }
        else if (bits <= 84) { if (max_c > 6) max_c = 6; }
    }
    return max_c;
}

LAS_HD void gpu_ecm128_curve_params(int ci, u32 ecm_b1, u64 &sigma, u32 &b1, u32 &b2) {
    const u64 SIGMAS[24] = {
        11, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17,
        18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29
    };
    u32 hi_b1 = (ecm_b1 < 105u) ? 105u : ((ecm_b1 > 509u) ? 509u : ecm_b1);
    sigma = (ci < 24) ? SIGMAS[ci] : (u64)(ci + 6);
    if (ci < 2)      { b1 = 105u; b2 = 1260u; }
    else if (ci < 5) { b1 = (hi_b1 < 160u) ? hi_b1 : 160u; b2 = 2100u; }
    else             { b1 = (hi_b1 < 256u) ? hi_b1 : 256u; b2 = 3150u; }
}

// K4c96_ecm: Run ONE zero-invmod Suyama Torsion-12 curve ci on 3-limb Mont96 (<= 96-bit)!
// Returns smaller factor g_small = min(d, cur/d) (< 2^48 <= u64!), or 0 if not split.
LAS_HD u64 gpu_cofac_ecm96_one_curve(u128 cur, int ci, u32 ecm_b1) {
    if ((cur & 1) == 0 || cur < 3 || (cur >> 96) != 0) return 0ULL;
    u64 sigma = 11;
    u32 b1 = 105u, b2 = 1260u;
    gpu_ecm128_curve_params(ci, ecm_b1, sigma, b1, b2);
    Mont96 M(u96::from_u128(cur), true);
    return ecm_suyama_curve_96(M, sigma, b1, b2);
}

// K4c_ecm (97..127-bit fallback): Run ONE Suyama Torsion-12 curve ci on cur (100% lockstep across warps!).
// Returns smaller factor g_small = min(d, cur/d) (guaranteed < 2^64!), or 0 if not split.
LAS_HD u64 gpu_cofac_ecm128_one_curve(u128 cur, int ci, u32 ecm_b1) {
    u64 sigma = 11;
    u32 b1 = 105u, b2 = 1260u;
    gpu_ecm128_curve_params(ci, ecm_b1, sigma, b1, b2);
    Mont128 M(cur, true);
    u128 d = ecm_suyama_curve(M, sigma, b1, b2);
    if (d <= 1 || d >= cur) return 0ULL;
    u128 q = cur / d;
    u128 sm = (d <= q) ? d : q;
    return (u64)sm;
}

// K4c_reduce: Advance task after K4c_ecm found smaller factor g_small (or reject if g_small == 0).
LAS_HD int gpu_cofac_reduce128_one(DeviceCofacTask &tk, const DeviceSieveParams &sp, u64 g_small) {
    if (g_small <= 1ULL) return 0;
    const int s = (int)tk.active_side;
    const u128 cur = tk.rem[s];
    if (cur % (u128)g_small != 0) return 0;
    u128 q = cur / (u128)g_small;
    u128 fa = ((u128)g_small <= q) ? (u128)g_small : q;
    u128 fb = ((u128)g_small <= q) ? q : (u128)g_small;
    return gpu_task_advance_split(tk, sp, fa, fb);
}

// K4_emit: Re-strip known primes for ONE smooth relation (only ~10-150 threads total!),
// divide out tk.lp[side] to cross-check exactness (val == 1), sort p0/p1, and emit DeviceRelation!
LAS_HD bool gpu_emit_relation_one(const DevicePoly &pp, const DeviceSieveParams &sp,
                                  const DeviceCofacTask &tk, const DeviceSurvivor &sv,
                                  const DeviceSmallTDPrime *td_p0, const u32 *td_r0,
                                  const DeviceSmallTDPrime *td_p1, const u32 *td_r1,
                                  const u32 *horiz_bkt0, u32 n_horiz0,
                                  const u32 *horiz_bkt1, u32 n_horiz1,
                                  const u32 *always_bkt0, u32 n_always0,
                                  const u32 *always_bkt1, u32 n_always1,
                                  DeviceRelation &out_rel) {
    u32 j = (u32)(tk.gpos >> sp.logI);
    u16 nf[2] = {0, 0};
    for (int side = 0; side < 2; side++) {
        u64 *flist = (side == 0) ? out_rel.p0 : out_rel.p1;
        u256 val;
        if (!gpu_strip_known_side(pp, sp, side, sv, tk.a, (i64)tk.b, j,
                                  side == 0 ? td_p0 : td_p1, side == 0 ? td_r0 : td_r1,
                                  side == 0 ? horiz_bkt0 : horiz_bkt1, side == 0 ? n_horiz0 : n_horiz1,
                                  side == 0 ? always_bkt0 : always_bkt1, side == 0 ? n_always0 : n_always1,
                                  val, flist, nf[side])) {
            return false;
        }
        for (u8 k = 0; k < tk.n_lp[side]; k++) {
            u64 lp = tk.lp[side][k];
            if (lp <= 1ULL) return false;
            if (lp == 2ULL) {
                if ((val.w[0] & 1ULL) != 0ULL) return false;
                for (int wi = 0; wi < 4; wi++) val.w[wi] = (val.w[wi] >> 1) | (val.w[wi + 1] << 63);
                val.w[4] >>= 1;
            } else {
                if (!divexact_u256_odd(val, lp, inv_mod_2_64(lp))) return false;
            }
            if (nf[side] >= GPU_MAX_REL_FACS) return false;
            flist[nf[side]++] = lp;
        }
        if (!val.is_one()) return false;
        sort_u64_small(flist, nf[side]);
    }
    out_rel.a = tk.a;
    out_rel.b = tk.b;
    out_rel.n0 = nf[0];
    out_rel.n1 = nf[1];
    return true;
}

} // namespace gpu
} // namespace las
