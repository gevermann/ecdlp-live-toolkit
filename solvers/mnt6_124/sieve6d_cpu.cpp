// Clean-room MIT MNT6-124 SexTNFS 6D relation collector (CPU GMP Bernstein + fused CUDA rho128).
// Tower: K_3 = Q[w]/(w^3+w^2-2w-1), g(X) = X^2 - 2x, f(X) = X^4 + 1 (C_6 = C_3 x C_2).
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#ifdef USE_GMP
#include <gmp.h>
#endif

#include "sieve6d_common.h"

using u128 = unsigned __int128;
using i128 = __int128;

static constexpr u64 X_PARAM = 2202941387848489593ULL;
static constexpr u64 U_PARAM = 2ULL * X_PARAM; // 4405882775696979186ULL
[[maybe_unused]] static constexpr int COF_G_LIM_BITS = 126; // max g-side cofactor bitlength sent to 128-bit rho

static inline u64 mulmod64(u64 a, u64 b, u64 m) {
    return (u64)(((u128)a * b) % m);
}
static inline u64 powmod64(u64 a, u64 e, u64 m) {
    u64 r = 1 % m;
    a %= m;
    while (e) {
        if (e & 1) r = mulmod64(r, a, m);
        a = mulmod64(a, a, m);
        e >>= 1;
    }
    return r;
}

static bool is_prime64(u64 n) {
    if (n < 2) return false;
    static constexpr u64 sp[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (u64 p : sp) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    u64 d = n - 1;
    int s = __builtin_ctzll(d);
    d >>= s;
    for (u64 a : {2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL}) {
        if (a % n == 0) continue;
        u64 x = powmod64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (int r = 1; r < s; r++) {
            x = mulmod64(x, x, n);
            if (x == n - 1) { comp = false; break; }
        }
        if (comp) return false;
    }
    return true;
}

static i64 sqrt_mod64(u64 a, u64 p) {
    a %= p;
    if (a == 0) return 0;
    if (p == 2) return (i64)a;
    if (powmod64(a, (p - 1) >> 1, p) != 1) return -1;
    if ((p & 3) == 3) return (i64)powmod64(a, (p + 1) >> 2, p);
    u64 q = p - 1;
    int s = __builtin_ctzll(q);
    q >>= s;
    u64 z = 2;
    while (powmod64(z, (p - 1) >> 1, p) != p - 1) z++;
    u64 c = powmod64(z, q, p);
    u64 x = powmod64(a, (q + 1) >> 1, p);
    u64 t = powmod64(a, q, p);
    int m = s;
    while (t != 1) {
        int i = 1;
        u64 tt = mulmod64(t, t, p);
        while (tt != 1) { tt = mulmod64(tt, tt, p); i++; }
        u64 b = powmod64(c, 1ULL << (m - i - 1), p);
        x = mulmod64(x, b, p);
        c = mulmod64(b, b, p);
        t = mulmod64(t, c, p);
        m = i;
    }
    return (i64)x;
}

// Find all 3 roots of w^3 + w^2 - 2w - 1 == 0 mod p (exists iff p == +/-1 mod 7)
static int roots_k3(u64 p, u64 out[3]) {
    if (p % 7 != 1 && p % 7 != 6) return 0;
    if (p % 7 == 1) {
        u64 g = 2;
        while (powmod64(g, (p - 1) / 7, p) == 1) g++;
        u64 z = powmod64(g, (p - 1) / 7, p);
        u64 z2 = mulmod64(z, z, p), z3 = mulmod64(z2, z, p);
        u64 z4 = mulmod64(z3, z, p), z5 = mulmod64(z4, z, p), z6 = mulmod64(z5, z, p);
        out[0] = (z + z6) % p;
        out[1] = (z2 + z5) % p;
        out[2] = (z3 + z4) % p;
        return 3;
    }
    // p == 6 mod 7: brute-force for small sieve primes (ell <= 8192)
    int cnt = 0;
    for (u64 w = 0; w < p && cnt < 3; w++) {
        u64 w2 = mulmod64(w, w, p);
        u64 v = (mulmod64(w2, w, p) + w2 + p - (2 * w) % p + p - 1) % p;
        if (v == 0) out[cnt++] = w;
    }
    return cnt;
}

#if defined(USE_GMP) && defined(USE_CUDA)
static inline bool is_g6_split(u64 p) {
    if (p % 7 != 1 && p % 7 != 6) return false;
    return powmod64(U_PARAM % p, (p - 1) >> 1, p) == 1;
}
static inline bool is_f6_split(u64 p) {
    return (p % 7 == 1 || p % 7 == 6) && (p % 8 == 1);
}
#endif

namespace {
std::once_flag g_s6_init_once;
std::vector<Ideal6D> g_ig, g_if;

[[maybe_unused]] void init_ideals_6d() {
    std::call_once(g_s6_init_once, []() {
        constexpr u32 LIM_G = 32768, LIM_F = 8192;
        for (u32 p = 11; p <= LIM_G; p += 2) {
            if (!is_prime64(p)) continue;
            if (p % 7 != 1 && p % 7 != 6) continue;
            u64 ws[3];
            if (roots_k3(p, ws) != 3) continue;
            u32 lw = (u32)std::lround(std::log2((double)p) * 2.0);
            i64 rg = sqrt_mod64(U_PARAM % p, p);
            if (rg > 0) {
                u32 r0 = (u32)rg, r1 = p - r0;
                for (int i = 0; i < 3; i++) {
                    u32 w = (u32)ws[i], w2 = (u32)mulmod64(w, w, p);
                    g_ig.push_back({p, w, w2, r0, lw});
                    g_ig.push_back({p, w, w2, r1, lw});
                }
            }
            if (p <= LIM_F && (p % 8 == 1)) {
                // 4 roots of X^4 + 1 == 0 mod p: primitive 8th roots of unity
                u64 gen = 2;
                while (powmod64(gen, (p - 1) >> 1, p) == 1) gen++;
                u64 z8 = powmod64(gen, (p - 1) / 8, p);
                u64 z8_2 = mulmod64(z8, z8, p);
                u32 rs[4] = {
                    (u32)z8,
                    (u32)mulmod64(z8, z8_2, p),
                    (u32)(p - z8),
                    (u32)(p - mulmod64(z8, z8_2, p))
                };
                for (int i = 0; i < 3; i++) {
                    u32 w = (u32)ws[i], w2 = (u32)mulmod64(w, w, p);
                    for (int j = 0; j < 4; j++) g_if.push_back({p, w, w2, rs[j], lw});
                }
            }
        }
    });
}

#if defined(USE_GMP) && defined(USE_CUDA)
static constexpr u64 PB6_LIM = 1048576ULL;
std::once_flag g_pb6_once;
mpz_t g_pb_g6, g_pb_f6;

void build_prod_tree(const std::vector<u32> &primes, mpz_t out) {
    std::vector<mpz_t*> lvl;
    lvl.reserve(primes.size());
    for (u32 p : primes) {
        mpz_t *z = new mpz_t[1];
        mpz_init_set_ui(*z, p);
        lvl.push_back(z);
    }
    while (lvl.size() > 1) {
        std::vector<mpz_t*> nxt;
        nxt.reserve((lvl.size() + 1) / 2);
        for (size_t i = 0; i < lvl.size(); i += 2) {
            mpz_t *z = new mpz_t[1];
            mpz_init(*z);
            if (i + 1 < lvl.size()) mpz_mul(*z, *lvl[i], *lvl[i + 1]);
            else mpz_set(*z, *lvl[i]);
            nxt.push_back(z);
        }
        for (auto *z : lvl) { mpz_clear(*z); delete[] z; }
        lvl.swap(nxt);
    }
    mpz_init_set(out, *lvl[0]);
    mpz_clear(*lvl[0]);
    delete[] lvl[0];
}

void init_pb6() {
    std::call_once(g_pb6_once, []() {
        std::vector<u8> is_p(PB6_LIM + 1, 1);
        is_p[0] = is_p[1] = 0;
        for (u32 i = 2; i * i <= PB6_LIM; i++)
            if (is_p[i]) for (u32 j = i * i; j <= PB6_LIM; j += i) is_p[j] = 0;
        std::vector<u32> pg, pf;
        for (u32 p = 2; p <= PB6_LIM; p++) {
            if (!is_p[p]) continue;
            if (p <= 16384) { pg.push_back(p); pf.push_back(p); }
            else {
                if (is_g6_split(p)) pg.push_back(p);
                if (is_f6_split(p)) pf.push_back(p);
            }
        }
        build_prod_tree(pg, g_pb_g6);
        build_prod_tree(pf, g_pb_f6);
    });
}

struct MpzBox { mpz_t z; MpzBox() { mpz_init(z); } ~MpzBox() { mpz_clear(z); } MpzBox(const MpzBox&) = delete; };

struct Pool6 {
    size_t cap = 0;
    std::unique_ptr<MpzBox[]> tree, ra, rb;
    mpz_t x, g;
    Pool6() { mpz_inits(x, g, NULL); }
    ~Pool6() { mpz_clears(x, g, NULL); }
    void ensure(size_t m) {
        if (m <= cap) return;
        cap = m;
        tree = std::make_unique<MpzBox[]>(2 * m + 16);
        ra = std::make_unique<MpzBox[]>(m + 4);
        rb = std::make_unique<MpzBox[]>(m + 4);
    }
};

void strip_pb_mpz(std::vector<MpzBox> &vals, size_t m, const mpz_t pb, Pool6 &pool) {
    if (m == 0) return;
    pool.ensure(m);
    auto *tree = pool.tree.get();
    std::vector<size_t> lo, ll;
    lo.push_back(0); ll.push_back(m);
    for (size_t i = 0; i < m; i++) {
        if (mpz_cmp_ui(vals[i].z, 2) < 0) mpz_set_ui(tree[i].z, 1);
        else mpz_set(tree[i].z, vals[i].z);
    }
    size_t pos = m;
    while (ll.back() > 1) {
        size_t po = lo.back(), pn = ll.back(), nn = (pn + 1) >> 1;
        lo.push_back(pos); ll.push_back(nn);
        for (size_t i = 0; i < pn; i += 2) {
            if (i + 1 < pn) mpz_mul(tree[pos + (i >> 1)].z, tree[po + i].z, tree[po + i + 1].z);
            else mpz_set(tree[pos + (i >> 1)].z, tree[po + i].z);
        }
        pos += nn;
    }
    auto *cr = pool.ra.get(), *nr = pool.rb.get();
    mpz_mod(cr[0].z, pb, tree[lo.back()].z);
    for (int lvl = (int)lo.size() - 2; lvl >= 0; lvl--) {
        size_t off = lo[lvl], len = ll[lvl];
        for (size_t i = 0; i < len; i++) mpz_mod(nr[i].z, cr[i >> 1].z, tree[off + i].z);
        std::swap(cr, nr);
    }
    for (size_t i = 0; i < m; i++) {
        mpz_set(pool.x, tree[i].z);
        if (mpz_cmp_ui(pool.x, 1) > 0) {
            mpz_gcd(pool.g, pool.x, cr[i].z);
            while (mpz_cmp_ui(pool.g, 1) > 0) {
                mpz_divexact(pool.x, pool.x, pool.g);
                mpz_gcd(pool.g, pool.x, pool.g);
            }
        }
        mpz_set(vals[i].z, pool.x);
    }
}

void k3_mul_i128(const i128 a[3], const i128 b[3], i128 r[3]) {
    i128 c0 = a[0]*b[0];
    i128 c1 = a[0]*b[1] + a[1]*b[0];
    i128 c2 = a[0]*b[2] + a[1]*b[1] + a[2]*b[0];
    i128 c3 = a[1]*b[2] + a[2]*b[1];
    i128 c4 = a[2]*b[2];
    r[0] = c0 + c3 - c4;
    r[1] = c1 + 2*c3 - c4;
    r[2] = c2 - c3 + 3*c4;
}

void mpz_set_i128(mpz_t out, i128 v) {
    bool neg = (v < 0);
    u128 uv = neg ? (u128)(-v) : (u128)v;
    u64 limbs[2] = {(u64)uv, (u64)(uv >> 64)};
    mpz_import(out, 2, -1, sizeof(u64), 0, 0, limbs);
    if (neg) mpz_neg(out, out);
}

void eval_k3_norm_mpz(const i128 v[3], mpz_t out) {
    mpz_t r[3][3], t1, t2, t3, det;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) mpz_init(r[i][j]);
    mpz_inits(t1, t2, t3, det, NULL);
    mpz_set_i128(r[0][0], v[0]); mpz_set_i128(r[0][1], v[1]); mpz_set_i128(r[0][2], v[2]);
    mpz_set_i128(r[1][0], v[2]); mpz_set_i128(r[1][1], v[0] + 2*v[2]); mpz_set_i128(r[1][2], v[1] - v[2]);
    mpz_set_i128(r[2][0], v[1] - v[2]); mpz_set_i128(r[2][1], 2*v[1] - v[2]); mpz_set_i128(r[2][2], v[0] - v[1] + 3*v[2]);
    mpz_mul(t1, r[1][1], r[2][2]); mpz_submul(t1, r[1][2], r[2][1]); mpz_mul(det, r[0][0], t1);
    mpz_mul(t2, r[1][0], r[2][2]); mpz_submul(t2, r[1][2], r[2][0]); mpz_submul(det, r[0][1], t2);
    mpz_mul(t3, r[1][0], r[2][1]); mpz_submul(t3, r[1][1], r[2][0]); mpz_addmul(det, r[0][2], t3);
    mpz_abs(out, det);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) mpz_clear(r[i][j]);
    mpz_clears(t1, t2, t3, det, NULL);
}

void eval_norms_6d_mpz(const i32 c[6], mpz_t ng_out, mpz_t nf_out) {
    i128 a[3] = {c[0], c[1], c[2]};
    i128 b[3] = {c[3], c[4], c[5]};
    i128 a2[3], b2[3], a4[3], b4[3], gv[3], fv[3];
    k3_mul_i128(a, a, a2);
    k3_mul_i128(b, b, b2);
    for (int i = 0; i < 3; i++) gv[i] = a2[i] - (i128)U_PARAM * b2[i];
    k3_mul_i128(a2, a2, a4);
    k3_mul_i128(b2, b2, b4);
    for (int i = 0; i < 3; i++) fv[i] = a4[i] + b4[i];
    eval_k3_norm_mpz(gv, ng_out);
    eval_k3_norm_mpz(fv, nf_out);
}
static u64 rho64(u64 n) {
    if ((n & 1ULL) == 0) return 2ULL;
    for (u64 c = 1; c < 16; c++) {
        u64 x = 2, y = 2, d = 1;
        for (int step = 0; step < 8192 && d == 1; step++) {
            x = (mulmod64(x, x, n) + c) % n;
            y = (mulmod64(y, y, n) + c) % n;
            y = (mulmod64(y, y, n) + c) % n;
            u64 diff = x > y ? x - y : y - x;
            // Euclidean gcd
            u64 a = diff, b = n;
            while (b) { u64 t = a % b; a = b; b = t; }
            d = a;
        }
        if (d > 1 && d < n) return d;
    }
    return 0;
}

// Check if n <= 2^64 is smooth wrt (fb, lpb) with at most max_lp primes in (fb, lpb].
static bool is_smooth64(u64 n, u64 fb, u64 lpb, int &lp_used, int max_lp) {
    if (n <= 1) return true;
    if (n <= fb) return true;
    if (is_prime64(n)) {
        if (n <= lpb && lp_used < max_lp) { lp_used++; return true; }
        return false;
    }
    u64 d = rho64(n);
    if (d <= 1 || d >= n) return false;
    return is_smooth64(d, fb, lpb, lp_used, max_lp) && is_smooth64(n / d, fb, lpb, lp_used, max_lp);
}

// Currently accepts <= 64-bit factors only; >64-bit cofactors are deferred to a future recursive 3-factor pass.
static bool is_smooth128(u128 n, u64 fb, u64 lpb, int &lp_used, int max_lp) {
    if (n <= (u128)UINT64_MAX) return is_smooth64((u64)n, fb, lpb, lp_used, max_lp);
    return false;
}
#endif
} // namespace

// Returns norm-smooth candidate tuples (a0,a1,a2,b0,b1,b2) for canonical half-space b slices.
// NOTE: Norms are checked for smoothness over rational primes; exact degree-1 ideal valuation
// filtering against the factor base must be applied in the relation serializer before linear algebra.
extern "C" int mnt6_sieve6d_slice(
    const i32 *bs_flat, int n_b, int Ha,
    int thresh_g, int thresh_f,
    u64 fb_g, u64 lpb_g, u64 fb_f, u64 lpb_f,
    int nthreads, int max_raw, int max_out,
    i32 *out_coords, int *out_raw_cnt
) {
#if defined(USE_GMP) && defined(USE_CUDA)
    if (mnt6_cuda_sieve6d_available() != 1) return SIEVE6D_ERR_NO_CUDA;
    init_ideals_6d();
    init_pb6();
    if (nthreads <= 0) nthreads = (int)std::max(1u, std::thread::hardware_concurrency());

    // Canonicalize b to positive lexicographic half-space (b2 > 0, or b2==0 && b1 > 0, or b2==b1==0 && b0 > 0)
    // and deduplicate so {-1} x C_2 duplicates ((-a,b), (a,-b), (-a,-b)) are never emitted.
    // Note: the remaining 3x C_3 (sigma) orbit redundancy is deferred to canonical-orbit dedup in the serializer.
    std::vector<SliceB> bs;
    bs.reserve(n_b);
    for (int i = 0; i < n_b; i++) {
        i32 b0 = bs_flat[i*3], b1 = bs_flat[i*3+1], b2 = bs_flat[i*3+2];
        if (b0 == 0 && b1 == 0 && b2 == 0) continue;
        if (b2 < 0 || (b2 == 0 && (b1 < 0 || (b1 == 0 && b0 < 0)))) {
            b0 = -b0; b1 = -b1; b2 = -b2;
        }
        bs.push_back({b0, b1, b2});
    }
    std::sort(bs.begin(), bs.end(), [](const SliceB &x, const SliceB &y) {
        if (x.b2 != y.b2) return x.b2 < y.b2;
        if (x.b1 != y.b1) return x.b1 < y.b1;
        return x.b0 < y.b0;
    });
    bs.erase(std::unique(bs.begin(), bs.end(), [](const SliceB &x, const SliceB &y) {
        return x.b0 == y.b0 && x.b1 == y.b1 && x.b2 == y.b2;
    }), bs.end());
    if (bs.empty()) return 0;

    std::vector<i32> raw((size_t)max_raw * 6);
    u32 total_raw = 0;
    int nc = mnt6_cuda_sieve6d_plain(
        g_ig.data(), (int)g_ig.size(),
        g_if.data(), (int)g_if.size(),
        bs.data(), (int)bs.size(), Ha, thresh_g, thresh_f, max_raw, raw.data(), &total_raw
    );
    if (out_raw_cnt) *out_raw_cnt = (int)total_raw;
    if (nc < 0) return nc;
    if (nc == 0) return 0;

    int cof_g_lim = COF_G_LIM_BITS;
    struct Surv6 { int idx; u64 ng_lo, ng_hi; };
    std::vector<std::vector<int>> per_done(nthreads);
    std::vector<std::vector<Surv6>> per_surv(nthreads);
    std::atomic<int> next_i{0};

    auto pre_worker = [&](int tid) {
        constexpr int CHUNK = 256;
        Pool6 pool;
        pool.ensure(CHUNK);
        std::vector<MpzBox> fvals(CHUNK), gvals(CHUNK);
        std::vector<int> idx_map(CHUNK), g_map(CHUNK);
        auto &done = per_done[tid];
        auto &surv = per_surv[tid];
        while (true) {
            int base = next_i.fetch_add(CHUNK, std::memory_order_relaxed);
            if (base >= nc) break;
            int m = std::min(CHUNK, nc - base);
            for (int i = 0; i < m; i++) {
                eval_norms_6d_mpz(raw.data() + (size_t)(base + i) * 6, gvals[i].z, fvals[i].z);
                idx_map[i] = base + i;
            }
            // Strip f-side first (N_f ~ 45..65 bits -> fast smoothness check)
            strip_pb_mpz(fvals, m, g_pb_f6, pool);
            int gm = 0;
            for (int i = 0; i < m; i++) {
                if (mpz_cmp_ui(fvals[i].z, 1) > 0) {
                    size_t blf = mpz_sizeinbase(fvals[i].z, 2);
                    if (blf > 64) continue;
                    u64 fv = mpz_get_ui(fvals[i].z);
                    int lpf = 0;
                    if (!is_smooth64(fv, fb_f, lpb_f, lpf, 1)) continue;
                }
                mpz_set(gvals[gm].z, gvals[i].z);
                g_map[gm] = idx_map[i];
                gm++;
            }
            if (gm == 0) continue;
            strip_pb_mpz(gvals, gm, g_pb_g6, pool);
            for (int i = 0; i < gm; i++) {
                if (mpz_cmp_ui(gvals[i].z, 1) <= 0) {
                    done.push_back(g_map[i]);
                    continue;
                }
                size_t blg = mpz_sizeinbase(gvals[i].z, 2);
                if ((int)blg > cof_g_lim) continue;
                if (blg <= 64) {
                    u64 gv = mpz_get_ui(gvals[i].z);
                    if (gv <= lpb_g && is_prime64(gv)) {
                        done.push_back(g_map[i]);
                        continue;
                    }
                    if (is_prime64(gv)) continue; // prime > lpb_g
                    surv.push_back({g_map[i], gv, 0ULL});
                } else {
                    if (mpz_probab_prime_p(gvals[i].z, 5) > 0) continue; // >64b prime > lpb_g
                    u64 limbs[2] = {0, 0};
                    size_t cnt = 0;
                    mpz_export(limbs, &cnt, -1, sizeof(u64), 0, 0, gvals[i].z);
                    surv.push_back({g_map[i], limbs[0], limbs[1]});
                }
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; t++) ths.emplace_back(pre_worker, t);
    for (auto &t : ths) t.join();

    std::vector<int> out_idx;
    for (const auto &v : per_done) out_idx.insert(out_idx.end(), v.begin(), v.end());
    std::vector<Surv6> all_surv;
    for (const auto &v : per_surv) all_surv.insert(all_surv.end(), v.begin(), v.end());

    if (!all_surv.empty() && mnt4_cuda_rho128_available() == 1) {
        int gn = (int)all_surv.size();
        std::vector<u64> n_lo(gn), n_hi(gn), f_lo(gn), f_hi(gn);
        std::vector<u8> ok(gn, 0);
        for (int i = 0; i < gn; i++) { n_lo[i] = all_surv[i].ng_lo; n_hi[i] = all_surv[i].ng_hi; }
        int rc = mnt4_cuda_rho128_batch(n_lo.data(), n_hi.data(), gn, 24000u, f_lo.data(), f_hi.data(), ok.data());
        if (rc == gn) {
            // Second pass for any cofactor whose quotient/factor is still > 64 bits
            std::vector<int> pass2_idx;
            std::vector<u64> p2_lo, p2_hi, p2_other_lo, p2_other_hi;
            for (int i = 0; i < gn; i++) {
                if (!ok[i]) continue;
                u128 nv = (u128)all_surv[i].ng_lo | ((u128)all_surv[i].ng_hi << 64);
                u128 fv = (u128)f_lo[i] | ((u128)f_hi[i] << 64);
                if (fv <= 1 || fv >= nv || (nv % fv) != 0) continue;
                u128 qv = nv / fv;
                if (fv <= (u128)UINT64_MAX && qv <= (u128)UINT64_MAX) {
                    int lpg = 0;
                    if (is_smooth64((u64)fv, fb_g, lpb_g, lpg, 2) && is_smooth64((u64)qv, fb_g, lpb_g, lpg, 2)) {
                        out_idx.push_back(all_surv[i].idx);
                    }
                } else if (fv <= (u128)UINT64_MAX) {
                    int lpg = 0;
                    if (is_smooth64((u64)fv, fb_g, lpb_g, lpg, 2)) {
                        pass2_idx.push_back(all_surv[i].idx);
                        p2_lo.push_back((u64)qv); p2_hi.push_back((u64)(qv >> 64));
                        p2_other_lo.push_back((u64)lpg); p2_other_hi.push_back(0);
                    }
                } else if (qv <= (u128)UINT64_MAX) {
                    int lpg = 0;
                    if (is_smooth64((u64)qv, fb_g, lpb_g, lpg, 2)) {
                        pass2_idx.push_back(all_surv[i].idx);
                        p2_lo.push_back((u64)fv); p2_hi.push_back((u64)(fv >> 64));
                        p2_other_lo.push_back((u64)lpg); p2_other_hi.push_back(0);
                    }
                }
                // Note: if both fv > 2^64 and qv > 2^64 (4+ large factors), intentionally skipped until recursive pass.
            }
            if (!pass2_idx.empty()) {
                int gn2 = (int)pass2_idx.size();
                std::vector<u64> f2_lo(gn2), f2_hi(gn2);
                std::vector<u8> ok2(gn2, 0);
                if (mnt4_cuda_rho128_batch(p2_lo.data(), p2_hi.data(), gn2, 24000u, f2_lo.data(), f2_hi.data(), ok2.data()) == gn2) {
                    for (int i = 0; i < gn2; i++) {
                        if (!ok2[i]) continue;
                        u128 nv = (u128)p2_lo[i] | ((u128)p2_hi[i] << 64);
                        u128 fv = (u128)f2_lo[i] | ((u128)f2_hi[i] << 64);
                        if (fv <= 1 || fv >= nv || (nv % fv) != 0) continue;
                        u128 qv = nv / fv;
                        int lpg = (int)p2_other_lo[i];
                        if (is_smooth128(fv, fb_g, lpb_g, lpg, 2) && is_smooth128(qv, fb_g, lpb_g, lpg, 2)) {
                            out_idx.push_back(pass2_idx[i]);
                        }
                    }
                }
            }
        }
    }

    int out_n = std::min<int>((int)out_idx.size(), max_out);
    for (int i = 0; i < out_n; i++) {
        std::memcpy(out_coords + (size_t)i * 6, raw.data() + (size_t)out_idx[i] * 6, 6 * sizeof(i32));
    }
    return out_n;
#else
    (void)bs_flat; (void)n_b; (void)Ha; (void)thresh_g; (void)thresh_f;
    (void)fb_g; (void)lpb_g; (void)fb_f; (void)lpb_f; (void)nthreads;
    (void)max_raw; (void)max_out; (void)out_coords; (void)out_raw_cnt;
    std::fprintf(stderr, "[sieve6d] mnt6_sieve6d_slice requires a USE_GMP + USE_CUDA build\n");
    return SIEVE6D_ERR_NO_CUDA;
#endif
}
