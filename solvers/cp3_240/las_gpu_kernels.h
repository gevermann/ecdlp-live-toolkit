// Clean-room MIT shared GPU + host-emulation kernel logic for 2D Conjugation NFS sieving.
// Every core GPU data structure, 2-level coarse-to-fine bucket packing, 32 KB block threshold/scan
// (with exact Rolle-theorem real-root & valley guards), resieve lookup, and survivor cofactorization
// function lives here as LAS_HD so both CUDA (las_gpu.cu) and CPU host-emulation tests
// (test_gpu_emu.cpp under ASan/UBSan) execute the exact same algorithmic logic bit-for-bit.
#pragma once

#include "las_common.h"

namespace las {
namespace gpu {

static constexpr u32 GPU_BLK_BITS        = 15;
static constexpr u32 GPU_BLK_SIZE        = 1u << GPU_BLK_BITS; // 32,768 bytes (matches SM shared mem)
static constexpr u32 GPU_BLK_MASK        = GPU_BLK_SIZE - 1u;
static constexpr u32 GPU_SEG_BITS        = 5;
static constexpr u32 GPU_SEG_SIZE        = 1u << GPU_SEG_BITS; // 32 pts/segment
static constexpr u32 GPU_N_SEGS          = GPU_BLK_SIZE >> GPU_SEG_BITS; // 1024 segments/block

static constexpr u32 GPU_BAND_BITS       = 5;
static constexpr u32 GPU_BAND_BLOCKS     = 1u << GPU_BAND_BITS; // 32 fine blocks per coarse band
static constexpr u32 GPU_BAND_MASK       = GPU_BAND_BLOCKS - 1u;
static constexpr u32 GPU_STRIPE_BLOCKS   = 2048u; // 64M pts/stripe, 64 coarse bands, ~1.3 GB VRAM/stream

static constexpr u32 GPU_MAX_BLK_SURV    = 1024u;
static constexpr u32 K3_SMEM_BYTES       = 2u * GPU_BLK_SIZE + 2u * GPU_N_SEGS + GPU_MAX_BLK_SURV * sizeof(u16); // 69,632 B (68 KB)
static_assert(K3_SMEM_BYTES % 8 == 0, "K3_SMEM_BYTES must be 8-byte aligned");

static constexpr u32 GPU_MAX_SURV_FB     = 32u;
static constexpr u32 GPU_MAX_REL_FACS    = 80u;
static constexpr u32 GPU_MAX_HORIZ_SM    = 64u;
static constexpr u32 GPU_MAX_HORIZ_BKT   = 256u;
static constexpr u32 GPU_MAX_ALWAYS_BKT  = 16u;
static constexpr u32 GPU_MAX_CONTENT     = 32u;

// Overflow flag indices (checked on GPU in Kernel 4 for min_p safety AND on host after every special-q!)
enum OverflowKind : u32 {
    OV_COARSE      = 0,
    OV_FINE        = 1,
    OV_BLK_SURV    = 2,
    OV_STRIPE_SURV = 3,
    OV_SURV_FB     = 4,
    OV_REL_OUT     = 5,
    OV_HORIZ_BKT   = 6,
    OV_ALWAYS_BKT  = 7,
    OV_COUNT       = 8
};

// 64-bit CoarseHit layout (59 bits used):
//   bits  0..14 (15b): local_pos in [0, 32767]
//   bits 15..30 (16b): local_id inside slice in [0, 65534]
//   bits 31..42 (12b): slice_id in [0, 4095]
//   bits 43..58 (16b): blk_in_stripe in [0, 65535]
LAS_HD u64 pack_coarse_hit(u32 blk_in_stripe, u32 slice_id, u32 local_id, u32 local_pos) {
    return ((u64)blk_in_stripe << 43) | ((u64)(slice_id & 0xfffu) << 31) |
           ((u64)(local_id & 0xffffu) << 15) | (u64)(local_pos & GPU_BLK_MASK);
}
LAS_HD u32 unpack_coarse_blk(u64 h)   { return (u32)(h >> 43); }
LAS_HD u32 unpack_coarse_slice(u64 h) { return (u32)((h >> 31) & 0xfffu); }
LAS_HD u32 unpack_fine_hit(u64 h)     { return (u32)(h & 0x7fffffffULL); }
LAS_HD u32 unpack_fine_pos(u32 fh)    { return fh & GPU_BLK_MASK; }
LAS_HD u32 unpack_fine_lid(u32 fh)    { return fh >> GPU_BLK_BITS; }

struct DevicePoly {
    int deg[2];
    i256 c[2][MAX_DEG + 1];
    double cd[2][MAX_DEG + 1];
    double skew;
};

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

struct DeviceSmallLatPrime {
    u32 m;
    u32 step;
    u32 start0;
    u8  logp;
    u8  pad[3];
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

struct DeviceBPState {
    u32 p;
    u32 x;
    u32 j;
    u32 fk_a;
    u32 fk_b;
    u32 fk_c;
    u32 fk_d;
    u16 slice_id;
    u16 local_id;
    u8  mode;
    u8  pad[3];
};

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
    double log2_sq;
    u8 fast_add_ok[2];
    u8 content_truncated[2];
    u32 n_sm[2];
    u32 n_sm_horiz[2];
    u32 n_content[2];
    u32 n_td_primes[2];
    DeviceHorizSmallPrime sm_horiz[2][GPU_MAX_HORIZ_SM];
    u32 content_primes[2][GPU_MAX_CONTENT];
};

struct DeviceSurvivor {
    u64 gpos;
    u32 fb_p[2][GPU_MAX_SURV_FB];
    u32 n_fb[2];
};

struct DeviceRelation {
    i64 a;
    u64 b;
    u64 p0[GPU_MAX_REL_FACS]; // sorted ascending!
    u64 p1[GPU_MAX_REL_FACS]; // sorted ascending!
    u16 n0;
    u16 n1;
};

// Fast 32-bit Euclidean modular inverse mod prime p (device + host)
LAS_HD u32 invmod32_prime(u32 a, u32 p) {
    u32 r0 = p, r1 = a;
    i64 t0 = 0, t1 = 1;
    while (r1 != 0) {
        u32 q = r0 / r1;
        u32 nr = r0 - q * r1;
        i64 nt = t0 - (i64)q * t1;
        r0 = r1; r1 = nr;
        t0 = t1; t1 = nt;
    }
    if (r0 != 1) return 0;
    return (u32)(t0 < 0 ? t0 + (i64)p : t0);
}

// Transform ONE bucket FB entry (p, r) into DeviceBPState.
// Sets out_deg = 0 (normal), 1 (horiz: c0==0,c1!=0), 2 (always: c0==0,c1==0), 3 (skip: p==sq.q).
LAS_HD DeviceBPState gpu_transform_bucket_entry(const DeviceBucketFBEntry &e, const QBasis &qb,
                                                u64 sq_q, int side, int sqside,
                                                u32 W, u32 halfW, int &out_deg) {
    DeviceBPState st;
    st.p = e.p;
    st.slice_id = e.slice_id;
    st.local_id = e.local_id;
    st.mode = 0;
    st.x = 0; st.j = 0; st.fk_a = 0; st.fk_b = 0; st.fk_c = 0; st.fk_d = 0;
    out_deg = 0;

    if (side == sqside && (u64)e.p == sq_q) { out_deg = 3; return st; }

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
        c0 = (a0m >= rb0) ? (a0m - rb0) : (a0m + p - rb0);
        u32 rb1 = fast_mod64((u64)e.r * (u64)b1m, p, inv);
        c1 = (a1m >= rb1) ? (a1m - rb1) : (a1m + p - rb1);
    }
    if (c0 == 0) {
        out_deg = (c1 == 0) ? 2 : 1;
        return st;
    }
    u32 inv_c0 = invmod32_prime(c0, p);
    if (inv_c0 == 0) { out_deg = 3; return st; }
    u32 neg_c1 = c1 ? (p - c1) : 0u;
    u32 r_lat = fast_mod64((u64)neg_c1 * (u64)inv_c0, p, inv);

    if (r_lat == 0 && p >= W) {
        st.mode = 3;
        st.x = halfW;
        st.j = 1;
    } else if (p >= W) {
        FKBasis fk = fk_reduce_2d(p, r_lat, W);
        st.mode = 1;
        st.fk_a = fk.a; st.fk_b = fk.b; st.fk_c = fk.c; st.fk_d = fk.d;
        u32 x = halfW, j = 0;
        if (x >= fk.c) { x -= fk.c; j += fk.d; }
        else if (x < W - fk.a) { x += fk.a; j += fk.b; }
        else { x = (u32)((i32)x + (i32)fk.a - (i32)fk.c); j += fk.b + fk.d; }
        st.x = x; st.j = j;
    } else {
        st.mode = 2;
        st.fk_a = r_lat;
        st.x = fast_mod64((u64)halfW + (u64)r_lat, p, inv);
        st.j = 1;
    }
    return st;
}

// Compute row bonus from horizontal small primes, horizontal bucket primes, and always-hitting bucket primes
LAS_HD double gpu_row_bonus(const DeviceSieveParams &sp, int side, u32 j,
                            const u32 *horiz_bkt, u32 n_horiz_bkt,
                            const u32 *always_bkt, u32 n_always_bkt) {
    double hb = 0.0;
    if (j > 0) {
        for (u32 hi = 0; hi < sp.n_sm_horiz[side]; hi++) {
            if (j % sp.sm_horiz[side][hi].m == 0) hb += (double)sp.sm_horiz[side][hi].logp;
        }
        for (u32 hi = 0; hi < n_horiz_bkt; hi++) {
            u32 p = horiz_bkt[hi];
            if (p > 0 && j % p == 0) hb += fast_log2_pos((double)p) * LOG_SCALE;
        }
    }
    for (u32 ai = 0; ai < n_always_bkt; ai++) {
        u32 p = always_bkt[ai];
        if (p > 1) hb += fast_log2_pos((double)p) * LOG_SCALE;
    }
    for (u32 ci = 0; ci < sp.n_content[side]; ci++) {
        u32 p = sp.content_primes[side][ci];
        if (p > 1) hb += fast_log2_pos((double)p) * LOG_SCALE;
    }
    return hb;
}

// Compute EXACT threshold for ONE 32-point segment `seg` inside a 32 KB block using precomputed
// real roots & local extrema of H(u) = F(u*a0 + a1, u*b0 + b1) (0.00-bit error on ALL root valleys!).
LAS_HD void gpu_compute_one_segment_thr(const DevicePoly &pp, const DeviceSieveParams &sp,
                                        u64 gpos_lo, u32 len, u32 seg,
                                        const u32 *horiz_bkt0, u32 n_horiz0,
                                        const u32 *horiz_bkt1, u32 n_horiz1,
                                        const u32 *always_bkt0, u32 n_always0,
                                        const u32 *always_bkt1, u32 n_always1,
                                        u8 &thr0, u8 &thr1) {
    u32 p0 = seg << GPU_SEG_BITS;
    if (p0 >= len) { thr0 = 255; thr1 = 255; return; }
    u32 p1 = p0 + GPU_SEG_SIZE - 1u;
    if (p1 >= len) p1 = len - 1u;
    u64 gp0 = gpos_lo + p0;
    u32 j = (u32)(gp0 >> sp.logI);
    u32 x0 = (u32)(gp0 & (sp.W - 1u));
    u32 x1 = x0 + (p1 - p0);
    double fj = (double)(j > 0 ? j : 1u);
    double fi0 = (double)((i32)x0 - (i32)sp.halfW);
    double fi1 = (double)((i32)x1 - (i32)sp.halfW);

    double a0 = fi0 * (double)sp.qb.a0 + fj * (double)sp.qb.a1;
    double b0 = fi0 * (double)sp.qb.b0 + fj * (double)sp.qb.b1;
    double a1 = fi1 * (double)sp.qb.a0 + fj * (double)sp.qb.a1;
    double b1 = fi1 * (double)sp.qb.b0 + fj * (double)sp.qb.b1;

    u8 out_t[2] = {0, 0};
    for (int side = 0; side < 2; side++) {
        // Exact real-root containment check (catches odd AND even-count root pairs for ALL j >= 1!)
        bool has_root = false;
        const PolyValleys &pv = sp.valleys[side];
        for (u8 ri = 0; ri < pv.n_roots; ri++) {
            double ic = fj * pv.roots[ri];
            if (ic >= fi0 - 0.5 && ic <= fi1 + 0.5) { has_root = true; break; }
        }
        if (has_root) { out_t[side] = 0; continue; }

        double v0 = eval_homog_signed_d(pp.cd[side], pp.deg[side], a0, b0);
        double v1 = eval_homog_signed_d(pp.cd[side], pp.deg[side], a1, b1);
        if ((v0 < 0.0) != (v1 < 0.0)) { out_t[side] = 0; continue; }

        double av0 = (v0 < 0.0) ? -v0 : v0;
        double av1 = (v1 < 0.0) ? -v1 : v1;
        double av = (av0 < av1) ? av0 : av1;

        // Exact local-valley check at every real critical point of H'(v) = 0 inside [fi0, fi1]
        for (u8 ei = 0; ei < pv.n_extrema; ei++) {
            double ic = fj * pv.extrema[ei];
            if (ic > fi0 && ic < fi1) {
                double ac = ic * (double)sp.qb.a0 + fj * (double)sp.qb.a1;
                double bc = ic * (double)sp.qb.b0 + fj * (double)sp.qb.b1;
                double vc = eval_homog_signed_d(pp.cd[side], pp.deg[side], ac, bc);
                double avc = (vc < 0.0) ? -vc : vc;
                if (avc < av) av = avc;
            }
        }
        double ln = (av <= 1.0) ? 0.0 : fast_log2_pos(av);
        if (side == sp.sqside) ln -= sp.log2_sq;
        double hb = gpu_row_bonus(sp, side, j,
                                  side == 0 ? horiz_bkt0 : horiz_bkt1, side == 0 ? n_horiz0 : n_horiz1,
                                  side == 0 ? always_bkt0 : always_bkt1, side == 0 ? n_always0 : n_always1);
        int t = (int)floor((ln - sp.slack[side]) * LOG_SCALE - hb);
        if (t < 0) t = 0;
        if (t > 245) t = 245;
        out_t[side] = (u8)t;
    }
    thr0 = out_t[0];
    thr1 = out_t[1];
}

// Exact per-point log2 check for candidate position `pos` inside block `gpos_lo`
LAS_HD bool gpu_check_exact_point(const DevicePoly &pp, const DeviceSieveParams &sp,
                                  u64 gpos_lo, u32 pos, u8 s0_val, u8 s1_val,
                                  const u32 *horiz_bkt0, u32 n_horiz0,
                                  const u32 *horiz_bkt1, u32 n_horiz1,
                                  const u32 *always_bkt0, u32 n_always0,
                                  const u32 *always_bkt1, u32 n_always1) {
    u64 gp = gpos_lo + pos;
    u32 j = (u32)(gp >> sp.logI);
    if (j == 0) return false;
    i32 i = (i32)(gp & (sp.W - 1u)) - (i32)sp.halfW;
    u32 abs_i = (i < 0) ? (u32)(-i) : (u32)i;
    if (gcd32(abs_i, j) != 1u) return false;

    double a = (double)i * (double)sp.qb.a0 + (double)j * (double)sp.qb.a1;
    double b = (double)i * (double)sp.qb.b0 + (double)j * (double)sp.qb.b1;
    for (int side = 0; side < 2; side++) {
        double v = eval_homog_signed_d(pp.cd[side], pp.deg[side], a, b);
        double av = (v < 0.0) ? -v : v;
        double ln = (av <= 1.0) ? 0.0 : fast_log2_pos(av);
        if (side == sp.sqside) ln -= sp.log2_sq;
        double hb = gpu_row_bonus(sp, side, j,
                                  side == 0 ? horiz_bkt0 : horiz_bkt1, side == 0 ? n_horiz0 : n_horiz1,
                                  side == 0 ? always_bkt0 : always_bkt1, side == 0 ? n_always0 : n_always1);
        double req = (ln - sp.slack[side]) * LOG_SCALE - hb;
        if (req > 245.0) req = 245.0; // match u8 saturation cap!
        double sval = (double)(side == 0 ? s0_val : s1_val);
        if (sval < req) return false;
    }
    return true;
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

// Complete GPU + CPU-emulated survivor cofactorization (1 thread per survivor, zero heap allocation!).
// `strip_incomplete[side]`: set true whenever ANY bucket/resieve/horiz/always/content overflow occurred;
// disables min_p = lim + 1 dead-zone shortcuts so unstripped primes <= lim are always split cleanly!
// Always emits sorted prime lists in out_rel.p0 / out_rel.p1.
LAS_HD bool gpu_cofac_one_survivor(const DevicePoly &pp, const DeviceSieveParams &sp,
                                   const DeviceSurvivor &sv,
                                   const DeviceSmallTDPrime *td_p0, const u32 *td_r0,
                                   const DeviceSmallTDPrime *td_p1, const u32 *td_r1,
                                   const u32 *horiz_bkt0, u32 n_horiz0,
                                   const u32 *horiz_bkt1, u32 n_horiz1,
                                   const u32 *always_bkt0, u32 n_always0,
                                   const u32 *always_bkt1, u32 n_always1,
                                   bool global_strip_overflow,
                                   DeviceRelation &out_rel) {
    u64 gp = sv.gpos;
    u32 j = (u32)(gp >> sp.logI);
    i32 i = (i32)(gp & (sp.W - 1u)) - (i32)sp.halfW;
    const i128 a128 = (i128)i * (i128)sp.qb.a0 + (i128)j * (i128)sp.qb.a1;
    const i128 b128 = (i128)i * (i128)sp.qb.b0 + (i128)j * (i128)sp.qb.b1;
    constexpr i128 MAX_AB = (i128)0x7fffffffffffffffLL;
    if (a128 > MAX_AB || a128 < -MAX_AB || b128 > MAX_AB || b128 < -MAX_AB) return false;
    i64 a = (i64)a128;
    i64 b_val = (i64)b128;
    if (b_val < 0 || (b_val == 0 && a < 0)) { a = -a; b_val = -b_val; }
    if (a == 0 && b_val == 0) return false;
    u64 abs_a = (a < 0) ? (u64)(-(a + 1)) + 1ULL : (u64)a;
    if (gcd64(abs_a, (u64)b_val) != 1ULL) return false;

    const u64 lpb_lim[2] = {1ULL << sp.lpb[0], 1ULL << sp.lpb[1]};
    const u64 sq_pinv = (sp.sq_q & 1ULL) ? inv_mod_2_64(sp.sq_q) : 0ULL;

    u256 rem[2];
    u16 nf[2] = {0, 0};
    u64 eff_min_p[2] = {1ULL, 1ULL};

    for (int side = 0; side < 2; side++) {
        u64 *flist = (side == 0) ? out_rel.p0 : out_rel.p1;
        u256 val = eval_homog_abs_u256(pp.c[side], pp.deg[side], a, b_val);
        if (val.is_zero()) return false;

        int n2 = strip_pow2_u256(val);
        if ((u32)nf[side] + (u32)n2 > GPU_MAX_REL_FACS) return false;
        for (int k = 0; k < n2; k++) flist[nf[side]++] = 2ULL;

        if (side == sp.sqside && sp.sq_q > 2ULL) {
            while (divexact_u256_odd(val, sp.sq_q, sq_pinv)) {
                if (nf[side] >= GPU_MAX_REL_FACS) return false;
                flist[nf[side]++] = sp.sq_q;
            }
        }
        bool fb_truncated = (sv.n_fb[side] > GPU_MAX_SURV_FB);
        u32 n_fb = fb_truncated ? GPU_MAX_SURV_FB : sv.n_fb[side];
        for (u32 k = 0; k < n_fb; k++) {
            u32 p = sv.fb_p[side][k];
            if (p <= 2u) continue;
            u64 pinv = inv_mod_2_64((u64)p);
            while (divexact_u256_odd(val, (u64)p, pinv)) {
                if (nf[side] >= GPU_MAX_REL_FACS) return false;
                flist[nf[side]++] = (u64)p;
            }
        }
        const u32 *hb = (side == 0) ? horiz_bkt0 : horiz_bkt1;
        u32 nhb = (side == 0) ? n_horiz0 : n_horiz1;
        for (u32 k = 0; k < nhb; k++) {
            u32 p = hb[k];
            if (p > 2u && (j % p) == 0) {
                u64 pinv = inv_mod_2_64((u64)p);
                while (divexact_u256_odd(val, (u64)p, pinv)) {
                    if (nf[side] >= GPU_MAX_REL_FACS) return false;
                    flist[nf[side]++] = (u64)p;
                }
            }
        }
        const u32 *ab = (side == 0) ? always_bkt0 : always_bkt1;
        u32 nab = (side == 0) ? n_always0 : n_always1;
        for (u32 k = 0; k < nab; k++) {
            u32 p = ab[k];
            if (p > 2u) {
                u64 pinv = inv_mod_2_64((u64)p);
                while (divexact_u256_odd(val, (u64)p, pinv)) {
                    if (nf[side] >= GPU_MAX_REL_FACS) return false;
                    flist[nf[side]++] = (u64)p;
                }
            }
        }
        for (u32 k = 0; k < sp.n_content[side]; k++) {
            u32 p = sp.content_primes[side][k];
            if (p > 2u) {
                u64 pinv = inv_mod_2_64((u64)p);
                while (divexact_u256_odd(val, (u64)p, pinv)) {
                    if (nf[side] >= GPU_MAX_REL_FACS) return false;
                    flist[nf[side]++] = (u64)p;
                }
            }
        }
        const DeviceSmallTDPrime *td_p = (side == 0) ? td_p0 : td_p1;
        const u32 *td_r = (side == 0) ? td_r0 : td_r1;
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
                    if (nf[side] >= GPU_MAX_REL_FACS) return false;
                    flist[nf[side]++] = (u64)p;
                }
            }
        }

        const bool incomplete = global_strip_overflow || fb_truncated || (sp.content_truncated[side] != 0);
        eff_min_p[side] = incomplete ? 1ULL : ((u64)sp.lim[side] + 1ULL);

        int rbits = val.bit_length();
        // If stripping was incomplete (buffer overflow), allow up to 127 bits so missed FB primes can still split!
        int max_rbits = incomplete ? 127 : ((sp.mfb[side] < 127) ? sp.mfb[side] : 127);
        if (rbits > max_rbits || !val.fits_u128()) return false;

        if (!val.is_one()) {
            const u64 min_p = eff_min_p[side];
            const u128 min_p2 = (min_p > 1ULL) ? ((u128)min_p * min_p) : 0;
            const u128 lpb2 = (u128)lpb_lim[side] * lpb_lim[side];
            const u128 min_p3 = (min_p > 1ULL && min_p < (1ULL << 42)) ? (min_p2 * min_p) : 0;
            u128 v128 = val.to_u128();
            if (v128 > lpb_lim[side]) {
                if (min_p2 > 0 && v128 < min_p2) return false;
                if (min_p3 > 0 && v128 > lpb2 && v128 < min_p3) return false;
                if (v128 <= ~0ULL) {
                    if (is_prp64_base2((u64)v128)) return false;
                } else {
                    if (is_prp128_base2(v128)) return false;
                }
            }
        }
        rem[side] = val;
    }

    int first = (rem[0].bit_length() <= rem[1].bit_length()) ? 0 : 1;
    const int corder[2] = {first, 1 - first};
    for (int oi = 0; oi < 2; oi++) {
        int side = corder[oi];
        if (rem[side].is_one()) continue;
        CofacOut co;
        int eff_mfb = (eff_min_p[side] == 1ULL) ? 127 : sp.mfb[side];
        if (!cofac_split_u128(rem[side].to_u128(), lpb_lim[side], eff_mfb,
                              sp.ncurves[side], sp.ecm_b1, co, eff_min_p[side])) {
            return false;
        }
        u64 *flist = (side == 0) ? out_rel.p0 : out_rel.p1;
        if ((u32)nf[side] + (u32)co.count > GPU_MAX_REL_FACS) return false;
        for (int ci = 0; ci < co.count; ci++) flist[nf[side]++] = co.primes[ci];
    }

    sort_u64_small(out_rel.p0, nf[0]);
    sort_u64_small(out_rel.p1, nf[1]);
    out_rel.a = a;
    out_rel.b = (u64)b_val;
    out_rel.n0 = nf[0];
    out_rel.n1 = nf[1];
    return true;
}

} // namespace gpu
} // namespace las
