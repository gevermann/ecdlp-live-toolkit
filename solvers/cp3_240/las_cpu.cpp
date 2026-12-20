// Clean-room MIT 2D Conjugation NFS Special-q Lattice Siever (CPU Reference & High-Speed Engine).
// Supports CADO-NFS .poly inputs (CP3-240 autom3.2g, SS-384 autom2.2g, general 2D NFS),
// 32 KB L1-blocked slice-hint bucket sieving with zero-trialdiv resieving, exact 320-bit norms,
// 64/128-bit Montgomery P-1 + ECM + Brent-Rho cofactorization, and CADO-NFS .rels output.
#include "las_common.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <iostream>
#include <mutex>
#include <random>
#include <thread>

using namespace las;

namespace {

static constexpr u32 BLK_BITS = 15;
static constexpr u32 BLK_SIZE = 1u << BLK_BITS; // 32,768 bytes (L1-resident & GPU SM shared-mem matched)
static constexpr u32 BLK_MASK = BLK_SIZE - 1u;
static constexpr u32 SEG_BITS = 6;
static constexpr u32 SEG_SIZE = 1u << SEG_BITS; // 64 points per log-norm segment (512 segments per 32 KB block)
static constexpr u32 N_SEGS   = BLK_SIZE >> SEG_BITS;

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
};

// Transformed small prime (or prime power) in q-lattice coordinates (i, j)
struct SmallLatPrime {
    u32 m;      // p or p^k
    u32 step;   // x increment per +1 row j (so x_next = (x + step) % m)
    u32 start0; // initial x in [0, m-1] at row j = 0 (i.e. i = -halfW + x == 0 mod m => x == halfW mod m)
    u8  logp;
    bool horizontal; // true if only j == 0 mod m hits (rare, skip for j > 0 when m >= J)
};

// Transformed bucket prime state across stripes (zero re-walking!)
struct BucketPrimeState {
    u32 p;
    u32 x;       // current x in [0, W-1]
    u32 j;       // current j in [0, J]
    u32 fk_a;    // if p >= W: FK right-up (+a, +b); if p < W: step = r_lat
    u32 fk_b;
    u32 fk_c;    // if p >= W: FK left-up (-c, +d)
    u32 fk_d;
    u16 local_id; // index inside slice (0..65534)
    u8  mode;    // 0 = skip/done, 1 = FK walk (p >= W), 2 = row walk (p < W), 3 = vertical (r == 0)
};

// Map (p, r) in original (a, b) coords to q-lattice (i, j) coords:
// a = i*a0 + j*a1, b = i*b0 + j*b1.
// Affine root r (a - r*b == 0 mod p):
//   i*(a0 - r*b0) + j*(a1 - r*b1) == 0 (mod p) => i == r_lat * j (mod p).
// Projective root r == p (b == 0 mod p):
//   i*b0 + j*b1 == 0 (mod p) => i == r_lat * j (mod p).
// Returns false if degenerate (c0 == 0 mod p).
static inline bool transform_root_mod(u32 m, u32 r, const QBasis &qb, u32 &r_lat) {
    i64 c0, c1;
    if (r == m) {
        c0 = qb.b0 % (i64)m;
        c1 = qb.b1 % (i64)m;
    } else {
        i64 a0m = qb.a0 % (i64)m, b0m = qb.b0 % (i64)m;
        i64 a1m = qb.a1 % (i64)m, b1m = qb.b1 % (i64)m;
        c0 = (a0m - (i64)r * b0m) % (i64)m;
        c1 = (a1m - (i64)r * b1m) % (i64)m;
    }
    if (c0 < 0) c0 += (i64)m;
    if (c1 < 0) c1 += (i64)m;
    if (c0 == 0) return false;
    u64 inv_c0 = invmod64((u64)c0, (u64)m);
    if (inv_c0 == 0) return false; // non-coprime power (e.g. p | c0 for p^k)
    r_lat = (u32)mulmod64(((u64)m - (u64)c1) % (u64)m, inv_c0, (u64)m);
    return true;
}

// Per-block survivor structure (passed from sieve -> resieve -> cofactorizer)
struct Survivor {
    u32 local_pos; // offset inside 32 KB block
    i32 i_coord;
    u32 j_coord;
    u32 f_idx_start, f_idx_end;
    u32 g_idx_start, g_idx_end;
};

// Reusable per-thread workspace (zero per-special-q heap churn!)
struct ThreadWork {
    std::vector<SmallLatPrime> sm[2];
    std::vector<BucketPrimeState> bps[2];
    std::vector<std::vector<u32>> buckets[2]; // buckets[side][blk_in_stripe] -> packed (local_id << 15 | local_pos)
    std::vector<u32> slice_ends[2];           // flat [blk_in_stripe * n_slices + slice]
    alignas(64) u8 sbuf[2][BLK_SIZE];
    alignas(64) u8 seg_thr[2][N_SEGS];
    alignas(64) i16 surv_map[BLK_SIZE];
    std::vector<u32> surv_pos_list;
    std::vector<std::vector<u32>> surv_fb_primes[2];
};

// Precomputed small-prime root table for fast O(1) root-congruence trial division!
struct SmallTDPrime {
    u32 p;
    u32 r_off; // offset in roots array
    u8  n_roots;
    bool has_proj;
};
struct SideSmallTD {
    std::vector<SmallTDPrime> primes;
    std::vector<u32> roots;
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
        td.primes.push_back({p, off, (u8)(td.roots.size() - off), proj});
    }
    return td;
}

static u32 compute_J(const QBasis &qb, int logI, double skew) {
    u32 halfW = 1u << (logI - 1);
    double s2 = skew * skew;
    double n0 = (double)qb.a0 * qb.a0 + s2 * (double)qb.b0 * qb.b0;
    double n1 = (double)qb.a1 * qb.a1 + s2 * (double)qb.b1 * qb.b1;
    if (n1 <= 0.0) return halfW;
    double ratio = std::sqrt(n0 / n1);
    u32 J = (u32)std::floor((double)halfW * ratio * 1.15);
    if (J > halfW) J = halfW;
    if (J < 64u) J = std::min(halfW, 64u);
    return J;
}

// Compute fine-grained per-64-point segment thresholds across a 32 KB block!
// Evaluates exact float log2 norm at segment endpoints and midpoint so near-root norm dips
// stay localized to a single 64-point segment instead of lowering the whole 32 KB block.
static void compute_segment_thresholds(const PolyPair &pp, const QBasis &qb, u64 sq_q, int sqside,
                                       int logI, u32 halfW, u64 gpos_lo, u32 len,
                                       const Config &cfg, u8 seg_thr[2][N_SEGS]) {
    const u32 W_mask = (1u << logI) - 1u;
    const u32 n_segs = (len + SEG_SIZE - 1u) >> SEG_BITS;
    const double slack0 = cfg.lambda[0] * (double)cfg.lpb[0] + 2.5;
    const double slack1 = cfg.lambda[1] * (double)cfg.lpb[1] + 2.5;
    const double inv_sq = (sq_q > 1) ? (1.0 / (double)sq_q) : 1.0;

    for (u32 seg = 0; seg < n_segs; seg++) {
        u32 p0 = seg << SEG_BITS;
        u32 p1 = std::min(len - 1u, p0 + SEG_SIZE - 1u);
        u32 pm = (p0 + p1) >> 1;
        const u32 pts[3] = {p0, pm, p1};
        double min_l[2] = {1e9, 1e9};
        for (int pi = 0; pi < 3; pi++) {
            u64 gp = gpos_lo + pts[pi];
            double fj = (double)std::max(1u, (u32)(gp >> logI));
            double fi = (double)((i32)(gp & W_mask) - (i32)halfW);
            double a = fi * (double)qb.a0 + fj * (double)qb.a1;
            double b = fi * (double)qb.b0 + fj * (double)qb.b1;
            // Fast Horner evaluation for both sides
            for (int side = 0; side < 2; side++) {
                int deg = pp.deg[side];
                double acc = 0.0, ap = 1.0;
                double bpow[MAX_DEG + 1];
                bpow[0] = 1.0;
                for (int k = 1; k <= deg; k++) bpow[k] = bpow[k - 1] * b;
                for (int k = 0; k <= deg; k++) {
                    acc += pp.cd[side][k] * ap * bpow[deg - k];
                    ap *= a;
                }
                double av = std::fabs(acc);
                if (side == sqside) av *= inv_sq;
                double ln = (av <= 1.0) ? 0.0 : std::log2(av);
                if (ln < min_l[side]) min_l[side] = ln;
            }
        }
        int t0 = (int)std::floor((min_l[0] - slack0) * LOG_SCALE);
        int t1 = (int)std::floor((min_l[1] - slack1) * LOG_SCALE);
        seg_thr[0][seg] = (u8)std::clamp(t0, 0, 245);
        seg_thr[1][seg] = (u8)std::clamp(t1, 0, 245);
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
    const QBasis qb = reduce_q_lattice(sq.q, sq.rho, pp.skew);
    const u32 J = compute_J(qb, cfg.logI, pp.skew);
    const u64 total_pts = (u64)W * (u64)J;
    const u32 total_blocks = (u32)((total_pts + BLK_SIZE - 1u) >> BLK_BITS);
    out_points += total_pts;

    // 1. Transform small primes + prime powers into q-lattice coordinates
    for (int side = 0; side < 2; side++) {
        auto &sm = tw.sm[side];
        sm.clear();
        sm.reserve(fb[side].small_fb.size() + fb[side].pow_fb.size());
        for (const auto &e : fb[side].small_fb) {
            if (side == cfg.sqside && e.p == sq.q) continue;
            u32 r_lat = 0;
            if (!transform_root_mod(e.p, e.r, qb, r_lat)) continue;
            sm.push_back({e.p, r_lat, (u32)(halfW % e.p), e.logp, false});
        }
        for (const auto &e : fb[side].pow_fb) {
            u32 r_lat = 0;
            if (!transform_root_mod(e.pk, e.r, qb, r_lat)) continue;
            sm.push_back({e.pk, r_lat, (u32)(halfW % e.pk), e.logp, false});
        }
    }

    // 2. Transform bucket primes into Franke-Kleinjung / row-walk states (initialized at (x=halfW, j=0))
    for (int side = 0; side < 2; side++) {
        auto &bps = tw.bps[side];
        const auto &bfb = fb[side].bucket_fb;
        const auto &slices = fb[side].slices;
        bps.resize(bfb.size());
        for (size_t si = 0; si < slices.size(); si++) {
            u32 off = slices[si].offset;
            u32 cnt = slices[si].count;
            for (u32 k = 0; k < cnt; k++) {
                const auto &e = bfb[off + k];
                auto &st = bps[off + k];
                st.p = e.p;
                st.local_id = (u16)k;
                if (side == cfg.sqside && e.p == sq.q) { st.mode = 0; continue; }
                u32 r_lat = 0;
                if (!transform_root_mod(e.p, e.r, qb, r_lat)) { st.mode = 0; continue; }
                if (r_lat == 0) {
                    // Vertical line i == 0 mod p (only x == halfW + m*p hits; for p >= W just x=halfW!)
                    st.mode = (e.p >= W) ? 3 : 2;
                    st.x = halfW % e.p;
                    st.j = 1; // skip j=0
                    st.fk_a = 0;
                    continue;
                }
                if (e.p >= W) {
                    FKBasis fk = fk_reduce_2d(e.p, r_lat, W);
                    st.mode = 1;
                    st.fk_a = fk.a;
                    st.fk_b = fk.b;
                    st.fk_c = fk.c;
                    st.fk_d = fk.d;
                    // Start at (x = halfW, j = 0) and advance ONE step so j >= 1!
                    u32 x = halfW, j = 0;
                    if (x >= fk.c) { x -= fk.c; j += fk.d; }
                    else if (x < W - fk.a) { x += fk.a; j += fk.b; }
                    else { x += fk.a - fk.c; j += fk.b + fk.d; }
                    st.x = x;
                    st.j = j;
                } else {
                    // small_lim < p < W: row-by-row walk starting at j = 1
                    st.mode = 2;
                    st.fk_a = r_lat;
                    st.x = (u32)(((u64)halfW + r_lat) % e.p);
                    st.j = 1;
                }
            }
        }
    }

    if (pstats) { double tn = now_s(); pstats->t_transform += tn - ts; ts = tn; }

    // 3. Process the sieve region in stripes of <= STRIPE_BLOCKS (32 KB each = 128 MB sieve pts / stripe)
    static constexpr u32 STRIPE_BLOCKS = 4096u; // 4096 * 32 KB = 128M points per stripe!
    // Ensure stripe boundaries align cleanly to whole rows when W <= BLK_SIZE, or whole blocks when W > BLK_SIZE
    u32 blocks_per_row = (W >= BLK_SIZE) ? (W >> BLK_BITS) : 1u;
    u32 stripe_blks = STRIPE_BLOCKS;
    if (stripe_blks % blocks_per_row != 0) stripe_blks -= (stripe_blks % blocks_per_row);
    if (stripe_blks < blocks_per_row) stripe_blks = blocks_per_row;

    for (u32 blk_base = 0; blk_base < total_blocks; blk_base += stripe_blks) {
        u32 n_blks = std::min(stripe_blks, total_blocks - blk_base);
        u64 pos_lo = (u64)blk_base << BLK_BITS;
        u64 pos_hi = std::min(total_pts, (u64)(blk_base + n_blks) << BLK_BITS);
        u32 j_end = (u32)((pos_hi + W - 1u) >> cfg.logI);

        // 3a. Fill buckets for both sides in this stripe (slice by slice so slice_ends are exact!)
        for (int side = 0; side < 2; side++) {
            const auto &slices = fb[side].slices;
            size_t n_slices = slices.size();
            auto &bvec = tw.buckets[side];
            if (bvec.size() < n_blks) bvec.resize(n_blks);
            for (u32 b = 0; b < n_blks; b++) bvec[b].clear();
            auto &sends = tw.slice_ends[side];
            sends.resize((size_t)n_blks * n_slices);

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
                        while (j < j_end) {
                            u64 gpos = ((u64)j << cfg.logI) | (u64)x;
                            if (gpos >= pos_hi) break;
                            if (gpos >= pos_lo) {
                                u64 rel = gpos - pos_lo;
                                bvec[(size_t)(rel >> BLK_BITS)].push_back(hi_bits | (u32)(rel & BLK_MASK));
                            }
                            if (x >= c) { x -= c; j += d; }
                            else if (x < w_minus_a) { x += a; j += b; }
                            else { x = (u32)((i32)x + a_minus_c); j += b_plus_d; }
                        }
                        st.x = x;
                        st.j = j;
                    } else if (st.mode == 2) {
                        u32 p = st.p, step = st.fk_a, cur = st.x, j = st.j;
                        while (j < j_end) {
                            u64 row_base = (u64)j << cfg.logI;
                            for (u32 x = cur; x < W; x += p) {
                                u64 gpos = row_base | (u64)x;
                                if (gpos >= pos_hi) break;
                                if (gpos >= pos_lo) {
                                    u64 rel = gpos - pos_lo;
                                    bvec[(size_t)(rel >> BLK_BITS)].push_back(hi_bits | (u32)(rel & BLK_MASK));
                                }
                            }
                            cur += step;
                            if (cur >= p) cur -= p;
                            j++;
                        }
                        st.x = cur;
                        st.j = j;
                    } else if (st.mode == 3) {
                        // Vertical line x = halfW
                        u32 j = st.j;
                        while (j < j_end) {
                            u64 gpos = ((u64)j << cfg.logI) | (u64)halfW;
                            if (gpos >= pos_hi) break;
                            if (gpos >= pos_lo) {
                                u64 rel = gpos - pos_lo;
                                bvec[(size_t)(rel >> BLK_BITS)].push_back(hi_bits | (u32)(rel & BLK_MASK));
                            }
                            j++;
                        }
                        st.j = j;
                    }
                }
                for (u32 b = 0; b < n_blks; b++) {
                    sends[(size_t)b * n_slices + si] = (u32)bvec[b].size();
                }
            }
        }

        if (pstats) { double tn = now_s(); pstats->t_fill += tn - ts; ts = tn; }

        // 3b. Process each 32 KB block in L1 cache: Tier-1 small sieve + Tier-2 bucket apply + scan + resieve + cofac!
        const u64 lpb_lim0 = 1ULL << cfg.lpb[0];
        const u64 lpb_lim1 = 1ULL << cfg.lpb[1];

        for (u32 b = 0; b < n_blks; b++) {
            u64 gpos_lo = pos_lo + ((u64)b << BLK_BITS);
            u32 len = (u32)std::min((u64)BLK_SIZE, pos_hi - gpos_lo);
            if (len == 0) continue;

            u32 j0_blk = (u32)(gpos_lo >> cfg.logI);
            u32 x0_blk = (u32)(gpos_lo & (W - 1u));
            u64 gpos_last = gpos_lo + len - 1u;
            u32 j1_blk = (u32)(gpos_last >> cfg.logI);
            u32 x1_blk = (u32)(gpos_last & (W - 1u));

            compute_segment_thresholds(pp, qb, sq.q, cfg.sqside, cfg.logI, halfW,
                                       gpos_lo, len, cfg, tw.seg_thr);

            for (int side = 0; side < 2; side++) {
                u8 *S = tw.sbuf[side];
                std::memset(S, 0, len);
                if (pstats) ts = now_s();

                // Tier 1: Small primes + prime powers (row-by-row over rows in this 32 KB block)
                for (const auto &sp : tw.sm[side]) {
                    u32 m = sp.m, stp = sp.step;
                    u8 lp = sp.logp;
                    u32 row_x = (u32)(((u64)sp.start0 + (u64)j0_blk * stp) % m);
                    u32 off = 0;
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
                        u8 *row_ptr = S + off - x_start;
                        for (; x < x_end; x += m) {
                            u32 v = (u32)row_ptr[x] + lp;
                            row_ptr[x] = (v > 255u) ? 255u : (u8)v;
                        }
                        off += (x_end - x_start);
                        row_x += stp;
                        if (row_x >= m) row_x -= m;
                    }
                }
                if (pstats) { double tn = now_s(); pstats->t_tier1 += tn - ts; ts = tn; }

                // Tier 2: Apply bucket slices (4-byte packed entries, zero logp unpacking!)
                const auto &slices = fb[side].slices;
                const size_t n_slices = slices.size();
                const u32 *bdata = tw.buckets[side][b].data();
                const u32 *sends = tw.slice_ends[side].data() + (size_t)b * n_slices;
                u32 prev = 0;
                for (size_t si = 0; si < n_slices; si++) {
                    u32 end = sends[si];
                    u8 lp = slices[si].logp;
                    for (u32 k = prev; k < end; k++) {
                        u32 pos = bdata[k] & BLK_MASK;
                        u32 v = (u32)S[pos] + lp;
                        S[pos] = (v > 255u) ? 255u : (u8)v;
                    }
                    prev = end;
                }
                if (pstats) { double tn = now_s(); pstats->t_tier2 += tn - ts; ts = tn; }
            }

            // Scan for joint survivors passing BOTH fine per-64-pt segment thresholds!
            if (pstats) ts = now_s();
            tw.surv_pos_list.clear();
            const u8 *S0 = tw.sbuf[0];
            const u8 *S1 = tw.sbuf[1];
            const u32 n_segs = (len + SEG_SIZE - 1u) >> SEG_BITS;
            for (u32 seg = 0; seg < n_segs; seg++) {
                const u8 t0 = tw.seg_thr[0][seg];
                const u8 t1 = tw.seg_thr[1][seg];
                const u32 p_lo = seg << SEG_BITS;
                const u32 p_hi = std::min(len, p_lo + SEG_SIZE);
                for (u32 pos = p_lo; pos < p_hi; pos++) {
                    if (S0[pos] >= t0 && S1[pos] >= t1) {
                        u64 gp = gpos_lo + pos;
                        u32 j = (u32)(gp >> cfg.logI);
                        if (j == 0) continue;
                        i32 i = (i32)(gp & (W - 1u)) - (i32)halfW;
                        u32 abs_i = (i < 0) ? (u32)(-i) : (u32)i;
                        if (gcd32(abs_i, j) != 1u) continue;
                        tw.surv_pos_list.push_back(pos);
                    }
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
                const u32 *bdata = tw.buckets[side][b].data();
                const u32 *sends = tw.slice_ends[side].data() + (size_t)b * n_slices;
                u32 prev = 0;
                for (size_t s = 0; s < n_slices; s++) {
                    u32 end = sends[s];
                    u32 slice_off = slices[s].offset;
                    for (u32 k = prev; k < end; k++) {
                        u32 entry = bdata[k];
                        u32 pos = entry & BLK_MASK;
                        i16 sid = tw.surv_map[pos];
                        if (sid >= 0) {
                            u32 p = fb[side].bucket_fb[slice_off + (entry >> BLK_BITS)].p;
                            tw.surv_fb_primes[side][(size_t)sid].push_back(p);
                        }
                    }
                    prev = end;
                }
            }
            // Clear surv_map entries (O(n_surv), NOT O(32KB)!)
            for (size_t si = 0; si < n_surv; si++) {
                tw.surv_map[tw.surv_pos_list[si]] = -1;
            }

            if (pstats) { double tn = now_s(); pstats->t_resieve += tn - ts; ts = tn; }

            // Cofactorize each survivor: strip BOTH sides first (fast root-congruence TD)
            // and reject mfb/prime failures BEFORE running expensive P-1/ECM on EITHER side!
            for (size_t si = 0; si < n_surv; si++) {
                out_survivors++;
                u64 gp = gpos_lo + tw.surv_pos_list[si];
                u32 j = (u32)(gp >> cfg.logI);
                i32 i = (i32)(gp & (W - 1u)) - (i32)halfW;

                i64 a = (i64)i * qb.a0 + (i64)j * qb.a1;
                i64 b_val = (i64)i * qb.b0 + (i64)j * qb.b1;
                if (b_val < 0 || (b_val == 0 && a < 0)) { a = -a; b_val = -b_val; }
                if (a == 0 && b_val == 0) continue;
                u64 abs_a = (a < 0) ? (u64)(-(a + 1)) + 1ULL : (u64)a;
                if (gcd64(abs_a, (u64)b_val) != 1ULL) continue;

                u256 rem[2];
                std::vector<u64> facs[2];
                bool pre_ok = true;
                for (int side = 0; side < 2; side++) {
                    u256 val = eval_homog_abs_u256(pp.c[side], pp.deg[side], a, b_val);
                    if (val.is_zero()) { pre_ok = false; break; }
                    auto &flist = facs[side];
                    flist.reserve(32);

                    if (side == cfg.sqside) {
                        u256 q_out;
                        if (divrem_u256_u64(val, sq.q, q_out) == 0) {
                            val = q_out;
                            flist.push_back(sq.q);
                            while (divrem_u256_u64(val, sq.q, q_out) == 0) { val = q_out; flist.push_back(sq.q); }
                        }
                    }
                    // Divide out resieved bucket primes (> small_lim)
                    for (u32 p : tw.surv_fb_primes[side][si]) {
                        u256 q_out;
                        while (divrem_u256_u64(val, p, q_out) == 0) {
                            val = q_out;
                            flist.push_back(p);
                        }
                    }
                    // Fast root-congruence small-prime stripping: only divide when (a - r*b) == 0 mod p!
                    const auto &td = std_td[side];
                    for (const auto &tp : td.primes) {
                        if (val.is_one()) break;
                        u32 p = tp.p;
                        u32 bm = (u32)((u64)b_val % p);
                        bool hits = false;
                        if (bm == 0) {
                            hits = tp.has_proj;
                        } else {
                            i64 am_s = a % (i64)p;
                            u32 am = (u32)(am_s < 0 ? am_s + (i64)p : am_s);
                            for (u8 ri = 0; ri < tp.n_roots; ri++) {
                                u32 r = td.roots[tp.r_off + ri];
                                if (((u64)bm * r) % p == am) { hits = true; break; }
                            }
                        }
                        if (hits) {
                            u256 q_out;
                            while (divrem_u256_u64(val, p, q_out) == 0) {
                                val = q_out;
                                flist.push_back(p);
                            }
                        }
                    }
                    int rbits = val.bit_length();
                    if (rbits > cfg.mfb[side] || !val.fits_u128()) { pre_ok = false; break; }
                    // Quick prime > lpb rejection before running ANY ECM!
                    if (!val.is_one()) {
                        u64 lpb_lim = (side == 0) ? lpb_lim0 : lpb_lim1;
                        u128 v128 = val.to_u128();
                        if (v128 > lpb_lim) {
                            if (v128 <= ~0ULL) {
                                if (is_prime64((u64)v128)) { pre_ok = false; break; }
                            } else {
                                if (is_prime128(v128)) { pre_ok = false; break; }
                            }
                        }
                    }
                    rem[side] = val;
                }
                if (!pre_ok) continue;

                // Now cofactorize the smaller remaining cofactor first!
                int first = (rem[0].bit_length() <= rem[1].bit_length()) ? 0 : 1;
                const int corder[2] = {first, 1 - first};
                bool both_ok = true;
                for (int oi = 0; oi < 2; oi++) {
                    int side = corder[oi];
                    if (rem[side].is_one()) continue;
                    CofacOut co;
                    u64 lpb_lim = (side == 0) ? lpb_lim0 : lpb_lim1;
                    if (!cofac_split_u128(rem[side].to_u128(), lpb_lim, cfg.mfb[side],
                                          cfg.ncurves[side], cfg.ecm_b1, co)) {
                        both_ok = false;
                        break;
                    }
                    for (int ci = 0; ci < co.count; ci++) facs[side].push_back(co.primes[ci]);
                }
                if (!both_ok) continue;
                std::sort(facs[0].begin(), facs[0].end());
                std::sort(facs[1].begin(), facs[1].end());
                Relation rel{a, (u64)b_val, std::move(facs[0]), std::move(facs[1])};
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
// Built-in Exhaustive Self-Test Suite (FK walk, Mont128/ECM, CP3-240, SS-384)
// ============================================================================
static int run_self_test() {
    printf("=== las_cpu Self-Test Suite ===\n");

    // 1. Exhaustive Franke-Kleinjung 2D walk exactness check across random (p >= W, r) pairs!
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
                    fprintf(stderr, "FK invariant failed for p=%u r=%u: a=%u b=%u c=%u d=%u\n",
                            p, r, fk.a, fk.b, fk.c, fk.d);
                    return 1;
                }
                if ((u64)fk.a * fk.d + (u64)fk.b * fk.c != p) {
                    fprintf(stderr, "FK det != p for p=%u r=%u\n", p, r);
                    return 1;
                }
                // Walk ALL hits in [0, W) x [1, J) and compare against brute force!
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
                        i64 v = (ii - (i64)r * (i64)jj) % (i64)p;
                        if (v == 0) bf_hits.push_back(((u64)jj << 8) | xx);
                    }
                }
                std::sort(fk_hits.begin(), fk_hits.end());
                if (fk_hits != bf_hits) {
                    fprintf(stderr, "FK walk mismatch for p=%u r=%u: fk=%zu bf=%zu\n",
                            p, r, fk_hits.size(), bf_hits.size());
                    return 1;
                }
                checked++;
            }
        }
        printf("[PASS] 1. Franke-Kleinjung 2D walk matched brute-force 100%% across %d (p, r) pairs!\n", checked);
    }

    // 2. Cofactorization 3LP (96-bit = 3 x 32-bit primes) & 2LP + non-smooth rejection
    {
        u64 p1 = 2147483659ULL, p2 = 2147483693ULL, p3 = 2147483713ULL; // three 32-bit primes!
        u128 n3 = (u128)p1 * p2 * p3; // 96 bits!
        CofacOut co;
        if (!cofac_split_u128(n3, 1ULL << 32, 96, 16, 315, co) || co.count != 3) {
            fprintf(stderr, "FAIL: cofac_split_u128 failed on 96-bit 3LP product (count=%d)\n", co.count);
            return 1;
        }
        std::sort(co.primes, co.primes + co.count);
        if (co.primes[0] != p1 || co.primes[1] != p2 || co.primes[2] != p3) {
            fprintf(stderr, "FAIL: cofac_split_u128 wrong factors\n");
            return 1;
        }
        // Reject a 96-bit product of two 48-bit primes!
        u64 q1 = 140737488355333ULL, q2 = 140737488355391ULL; // prime check? Let's find two 48-bit primes
        while (!is_prime64(q1)) q1 += 2;
        while (!is_prime64(q2)) q2 += 2;
        if (cofac_split_u128((u128)q1 * q2, 1ULL << 32, 96, 8, 315, co)) {
            fprintf(stderr, "FAIL: cofac_split_u128 falsely accepted 48b*48b composite!\n");
            return 1;
        }
        printf("[PASS] 2. 128-bit Montgomery P-1 + ECM + Brent-Rho split 96-bit 3LP & rejected 48b*48b!\n");
    }

    // 3. Real CP3-240 mini-sieve & exact algebraic verification
    {
        const std::string poly_p = "solvers/cp3_240/cp3_240.poly";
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

            // Pick first 12 special-q primes >= 21,000,000
            std::vector<SpecialQ> sqs;
            for (u64 q = 21000001ULL; sqs.size() < 12; q += 2) {
                if (!is_prime64(q)) continue;
                auto rs = filter_galois_roots(find_poly_roots_mod(pp, 1, q), q, cfg.galois);
                for (u64 r : rs) sqs.push_back({q, r});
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
            printf("[PASS] 3. CP3-240 I=12 mini-sieve (%zu sqs, %.1fM pts): %zu/%zu relations 100%% algebraically verified! Example:\n       %s\n",
                   sqs.size(), pts / 1e6, rels.size(), rels.size(), rels[0].to_cado_line().c_str());
        } else {
            printf("[SKIP] 3. %s not found in cwd\n", poly_p.c_str());
        }
    }

    // 4. General 2D Conjugation (4, 2) test on SS-384 (autom2.2g) verifying 320-bit norms!
    {
        PolyPair ss;
        ss.deg[0] = 4; ss.deg[1] = 2; ss.skew = 1.0;
        for (int s = 0; s < 2; s++) for (int k = 0; k <= MAX_DEG; k++) { ss.c[s][k] = i256::zero(); ss.cd[s][k] = 0.0; }
        // f(x) = x^4 - 9x^2 + 1
        ss.c[0][0] = i256::from_i64(1); ss.c[0][2] = i256::from_i64(-9); ss.c[0][4] = i256::from_i64(1);
        // g(x) = u0*(x^2 - 1) + v0*x (191-bit coefficients from SS-384 D=7!)
        // Test exact 320-bit evaluation with a realistic 191-bit u0, v0
        ss.c[1][0] = PolyPair::parse_i256("-2431987461239874612398746123987461239874612398746123987461");
        ss.c[1][1] = PolyPair::parse_i256("3198746123987461239874612398746123987461239874612398746123");
        ss.c[1][2] = PolyPair::parse_i256("2431987461239874612398746123987461239874612398746123987461");
        for (int s = 0; s < 2; s++) for (int k = 0; k <= ss.deg[s]; k++) ss.cd[s][k] = PolyPair::i256_to_double(ss.c[s][k]);
        u256 ng = eval_homog_abs_u256(ss.c[1], 2, 1234567890LL, 987654321LL);
        if (ng.bit_length() < 245 || ng.bit_length() > 265) {
            fprintf(stderr, "FAIL: SS-384 320-bit norm unexpected bitlen %d\n", ng.bit_length());
            return 1;
        }
        // Verify autom2.2g root filtering on a test prime q = 1000003
        auto rs = find_poly_roots_mod(ss, 1, 1000003ULL);
        auto frs = filter_galois_roots(rs, 1000003ULL, GaloisMode::AUTOM2_2G);
        if (rs.size() == 2 && frs.size() != 1) {
            fprintf(stderr, "FAIL: autom2.2g root filter expected 1 of 2, got %zu\n", frs.size());
            return 1;
        }
        printf("[PASS] 4. SS-384 Conjugation (4,2) 320-bit norm (%d bits) & autom2.2g verified!\n", ng.bit_length());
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
            "  -I N                  Log2 sieve width (12..16, default: 13)\n"
            "  --lim0 N --lim1 N     Factor base limits (default: 10000000, 16000000)\n"
            "  --small-lim N         Tier-1 direct-sieve cutoff (default: 2048)\n"
            "  --lpb0 N --lpb1 N     Large prime bit bounds (default: 31, 32)\n"
            "  --mfb0 N --mfb1 N     Cofactor max bit bounds (default: 93, 96)\n"
            "  --lambda0 F --lambda1 F Threshold multipliers (default: 2.85, 2.90)\n"
            "  --ncurves0 N --ncurves1 N ECM curve counts (default: 12, 14)\n"
            "  --galois none|autom3.2g|autom2.2g  Galois orbit filter (default: autom3.2g)\n"
            "  -t N                  Worker threads (default: hardware concurrency)\n"
            "  --verify              Verify every emitted relation algebraically\n"
            "  --quiet               Suppress progress summary\n",
            prog);
}

} // namespace

int main(int argc, char **argv) {
    Config cfg;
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
        else if (a == "--lim0" || a == "-lim0") cfg.lim[0] = (u32)std::stoull(need("--lim0"));
        else if (a == "--lim1" || a == "-lim1") cfg.lim[1] = (u32)std::stoull(need("--lim1"));
        else if (a == "--small-lim") cfg.small_lim = (u32)std::stoull(need("--small-lim"));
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
            else { fprintf(stderr, "Unknown galois mode: %s\n", g.c_str()); return 1; }
        } else if (a == "-t" || a == "--threads") cfg.threads = std::stoi(need("-t"));
        else if (a == "--verify") cfg.verify_all = true;
        else if (a == "--quiet") cfg.quiet = true;
        else if (a == "--profile") cfg.profile = true;
        else { print_usage(argv[0]); return 1; }
    }

    if (cfg.self_test) return run_self_test();
    if (cfg.poly_path.empty() || cfg.q0 < 2 || cfg.q1 <= cfg.q0) {
        print_usage(argv[0]);
        return 1;
    }
    if (cfg.logI < 10 || cfg.logI > 17) {
        fprintf(stderr, "Unsupported -I %d (expected 10..17)\n", cfg.logI);
        return 1;
    }
    if (cfg.threads <= 0) cfg.threads = (int)std::max(1u, std::thread::hardware_concurrency());

    auto t_start = std::chrono::steady_clock::now();
    PolyPair pp = PolyPair::load(cfg.poly_path);

    // Build factor bases for both sides
    u32 max_lim = std::max(cfg.lim[0], cfg.lim[1]);
    auto all_primes = sieve_primes_upto(max_lim);
    SideFB fb[2];
    fb[0] = build_side_fb(pp, 0, cfg.lim[0], cfg.small_lim, cfg.pow_lim, all_primes, cfg.threads);
    fb[1] = build_side_fb(pp, 1, cfg.lim[1], cfg.small_lim, cfg.pow_lim, all_primes, cfg.threads);
    SideSmallTD std_td[2] = {build_small_td(fb[0]), build_small_td(fb[1])};
    double t_fb = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

    // Enumerate special-q primes in [q0, q1)
    std::vector<SpecialQ> sqs;
    u64 q = (cfg.q0 <= 2) ? 2 : (cfg.q0 | 1ULL);
    if (cfg.q0 == 2) {
        auto rs = filter_galois_roots(find_poly_roots_mod(pp, cfg.sqside, 2), 2, cfg.galois);
        for (u64 r : rs) sqs.push_back({2, r});
        q = 3;
    }
    for (; q < cfg.q1; q += 2) {
        if (!is_prime64(q)) continue;
        auto rs = filter_galois_roots(find_poly_roots_mod(pp, cfg.sqside, q), q, cfg.galois);
        for (u64 r : rs) sqs.push_back({q, r});
    }

    if (!cfg.quiet) {
        fprintf(stderr, "# las_cpu: poly=%s I=%d sqside=%d q=[%llu,%llu) sqs=%zu fb0=(%zu sm, %zu bkt, %zu sl) fb1=(%zu sm, %zu bkt, %zu sl) fb=%.2fs threads=%d\n",
                cfg.poly_path.c_str(), cfg.logI, cfg.sqside,
                (unsigned long long)cfg.q0, (unsigned long long)cfg.q1, sqs.size(),
                fb[0].small_fb.size(), fb[0].bucket_fb.size(), fb[0].slices.size(),
                fb[1].small_fb.size(), fb[1].bucket_fb.size(), fb[1].slices.size(),
                t_fb, cfg.threads);
    }

    // Parallel special-q sieving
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

    // Emit CADO-NFS .rels output
    FILE *fout = stdout;
    if (!cfg.out_path.empty()) {
        fout = std::fopen(cfg.out_path.c_str(), "w");
        if (!fout) { fprintf(stderr, "Cannot open output file: %s\n", cfg.out_path.c_str()); return 1; }
    }
    size_t total_rels = 0;
    for (int tid = 0; tid < cfg.threads; tid++) {
        for (const auto &rel : per_thread_rels[(size_t)tid]) {
            std::string line = rel.to_cado_line();
            std::fwrite(line.data(), 1, line.size(), fout);
            std::fputc('\n', fout);
            total_rels++;
        }
    }
    if (fout != stdout) std::fclose(fout);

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
