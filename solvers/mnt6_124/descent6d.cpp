// Clean-room MIT C++20 MNT6-124 SexTNFS Descent Engine:
//   1. Fast C6-folded 24.62M virtual-log table index (vlogs.bin + col_map.bin)
//   2. Multi-threaded Stage-5A: 12D Minkowski-embedded LLL torus-compressed f-side smoothing
//   3. Multi-threaded Stage-5B: 6D weighted special-q lattice sieve & cofactorization
//
// Tower (matching Raullen Chai / MachineFi Labs published table):
//   K_3 = Q[a]/(a^3 + a^2 - 2a - 1), g(Z) = Z^2 - M, f(Z) = Z^4 - 8Z^2 + 17
//   M = 4 - 2*x = 4405882775696979190, p = 4x^2 + 1 (124-bit), R = N (124-bit)
//
// Build (macOS / Apple Silicon):
//   clang++ -O3 -std=c++20 -mcpu=native -I/opt/homebrew/include -L/opt/homebrew/lib \
//     -shared -fPIC descent6d.cpp -lgmp -lpthread -o libdescent_mnt6.dylib
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gmp.h>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include "mnt6_cuda.h"

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using i32 = int32_t;
using u64 = uint64_t;
using i64 = int64_t;
using u128 = unsigned __int128;
using i128 = __int128;

// MNT6-124 constants: P = 0x0E9A93C834234C2431400A30C6EB34C5, R = 0x0E9A93C834234C246E64E13B4E5969B7
static constexpr u128 P_EXACT = ((u128)0x0E9A93C834234C24ULL << 64) | 0x31400A30C6EB34C5ULL;
static constexpr u128 R_EXACT = ((u128)0x0E9A93C834234C24ULL << 64) | 0x6E64E13B4E5969B7ULL;
static constexpr u64  P_N0INV = 0xEAF91B1A3BD1D5F3ULL;
static constexpr u128 P_R1    = ((u128)0x07BC2FB489A7F198ULL << 64) | 0xBABF52C2CA617EEBULL;
static constexpr u128 P_R2    = ((u128)0x0064411D20150114ULL << 64) | 0xACF69FB31A77B50BULL;
static constexpr u64 M_PARAM = 4405882775696979190ULL;
static constexpr u32 MAGIC_VLOGS = 0x564C4F47U;
static constexpr u32 MAGIC_COLMAP = 0x434D4150U;

// ---------------- 124-bit modular arithmetic ----------------
static inline u128 mod_add(u128 a, u128 b, u128 m) {
    if (a >= m) a %= m;
    if (b >= m) b %= m;
    const u128 rem = m - a;
    return b >= rem ? (b - rem) : (a + b);
}
static inline u128 mod_sub(u128 a, u128 b, u128 m) { return a >= b ? a - b : a + m - b; }
static inline u128 mod_neg(u128 a, u128 m) { return a ? m - a : 0; }

// Overflow-proof 2-limb CIOS Montgomery multiplication (a * b * 2^-128) mod odd m < 2^128.
// Algorithms: Peter L. Montgomery (1985); CIOS schedule per Koc, Acar & Kaliski (1996).
static inline u64 inv64_mod2_64_d6(u64 a) {
    u64 x = a;
    for (int i = 0; i < 5; i++) x *= (2ULL - a * x);
    return x;
}

static inline u128 mmul128_cios(u128 a, u128 b, u128 m, u64 mi) {
    const u64 a0 = (u64)a, a1 = (u64)(a >> 64);
    const u64 b0 = (u64)b, b1 = (u64)(b >> 64);
    const u64 m0 = (u64)m, m1 = (u64)(m >> 64);
    u128 p = (u128)a0 * b0;
    u64 t0 = (u64)p;
    p = (u128)a0 * b1 + (u64)(p >> 64);
    u64 t1 = (u64)p;
    u64 t2 = (u64)(p >> 64);
    u64 q = t0 * mi;
    p = (u128)q * m0 + t0;
    u64 c = (u64)(p >> 64);
    p = (u128)q * m1 + t1 + c;
    t0 = (u64)p;
    p = (u128)t2 + (u64)(p >> 64);
    t1 = (u64)p;
    t2 = (u64)(p >> 64);
    p = (u128)a1 * b0 + t0;
    t0 = (u64)p;
    p = (u128)a1 * b1 + t1 + (u64)(p >> 64);
    t1 = (u64)p;
    u128 t2p = (u128)t2 + (u64)(p >> 64);
    t2 = (u64)t2p;
    u64 t3 = (u64)(t2p >> 64);
    q = t0 * mi;
    p = (u128)q * m0 + t0;
    c = (u64)(p >> 64);
    p = (u128)q * m1 + t1 + c;
    t0 = (u64)p;
    p = (u128)t2 + (u64)(p >> 64);
    t1 = (u64)p;
    t3 += (u64)(p >> 64);
    u128 r = ((u128)t1 << 64) | t0;
    if (t3 || r >= m) r -= m;
    return r;
}

static inline u128 mont_one128_d6(u128 m) {
    u64 hi = (u64)(m >> 64);
    int lz = hi ? __builtin_clzll(hi) : (64 + __builtin_clzll((u64)m));
    if (lz == 0) return (u128)0 - m;
    int b = 128 - lz;
    u128 one = ((u128)1 << b) - m;
    for (int i = 0; i < lz; i++) one = mod_add(one, one, m);
    return one;
}

static inline u128 mod_mul(u128 a, u128 b, u128 m) {
    if (m <= 0xFFFFFFFFFFFFFFFFULL) {
        return (u128)(((u128)(a % m) * (b % m)) % m);
    }
    if (m == P_EXACT) {
        if (a >= P_EXACT) a %= P_EXACT;
        if (b >= P_EXACT) b %= P_EXACT;
        u128 t = mmul128_cios(a, b, P_EXACT, P_N0INV);
        return mmul128_cios(t, P_R2, P_EXACT, P_N0INV);
    }
    if (a >= m) a %= m;
    if (b >= m) b %= m;
    if (m & 1u) {
        u64 mi = 0ULL - inv64_mod2_64_d6((u64)m);
        u128 r1 = mont_one128_d6(m);
        u128 r2 = r1;
        for (int i = 0; i < 128; i++) r2 = mod_add(r2, r2, m);
        u128 t = mmul128_cios(a, b, m, mi);
        return mmul128_cios(t, r2, m, mi);
    }
    u64 a0 = (u64)a, a1 = (u64)(a >> 64);
    u64 b0 = (u64)b, b1 = (u64)(b >> 64);
    u128 p0 = (u128)a0 * b0;
    u128 p1 = (u128)a0 * b1;
    u128 p2 = (u128)a1 * b0;
    u128 p3 = (u128)a1 * b1;
    u128 mid = (p0 >> 64) + (u64)p1 + (u64)p2;
    u128 lo = (u64)p0 | (mid << 64);
    u128 hi = p3 + (p1 >> 64) + (p2 >> 64) + (mid >> 64);
    u128 rem = hi % m;
    for (int i = 127; i >= 0; i--) {
        rem <<= 1;
        if ((lo >> i) & 1u) rem |= 1u;
        if (rem >= m) rem -= m;
    }
    return rem;
}

static inline u128 fp_add(u128 a, u128 b) { return mod_add(a, b, P_EXACT); }
static inline u128 fp_sub(u128 a, u128 b) { return mod_sub(a, b, P_EXACT); }
static inline u128 fp_neg(u128 a) { return mod_neg(a, P_EXACT); }
// Precondition: canonical operands 0 <= a, b < P_EXACT.
static inline u128 fp_mul(u128 a, u128 b) {
    u128 t = mmul128_cios(a, b, P_EXACT, P_N0INV);
    return mmul128_cios(t, P_R2, P_EXACT, P_N0INV);
}

static u128 fp_pow(u128 a, u128 e) {
    u128 r = P_R1;
    u128 b = mmul128_cios(a >= P_EXACT ? (a % P_EXACT) : a, P_R2, P_EXACT, P_N0INV);
    while (e) {
        if (e & 1u) r = mmul128_cios(r, b, P_EXACT, P_N0INV);
        e >>= 1;
        if (e) b = mmul128_cios(b, b, P_EXACT, P_N0INV);
    }
    return mmul128_cios(r, 1, P_EXACT, P_N0INV);
}
static inline u128 fp_inv(u128 a) { return fp_pow(a, P_EXACT - 2); }

// F_{p^3} = F_p[w]/(w^3 + w^2 - 2w - 1)
struct Fp3 { u128 c0, c1, c2; };
static inline Fp3 fp3_add(const Fp3 &a, const Fp3 &b) {
    return {fp_add(a.c0, b.c0), fp_add(a.c1, b.c1), fp_add(a.c2, b.c2)};
}
static inline Fp3 fp3_neg(const Fp3 &a) {
    return {fp_neg(a.c0), fp_neg(a.c1), fp_neg(a.c2)};
}
static inline Fp3 fp3_scale(const Fp3 &a, u128 s) {
    return {fp_mul(a.c0, s), fp_mul(a.c1, s), fp_mul(a.c2, s)};
}
static inline Fp3 fp3_mul(const Fp3 &a, const Fp3 &b) {
    u128 c0 = fp_mul(a.c0, b.c0);
    u128 c1 = fp_add(fp_mul(a.c0, b.c1), fp_mul(a.c1, b.c0));
    u128 c2 = fp_add(fp_add(fp_mul(a.c0, b.c2), fp_mul(a.c1, b.c1)), fp_mul(a.c2, b.c0));
    u128 c3 = fp_add(fp_mul(a.c1, b.c2), fp_mul(a.c2, b.c1));
    u128 c4 = fp_mul(a.c2, b.c2);
    u128 c3_2 = fp_add(c3, c3);
    u128 c4_3 = fp_add(fp_add(c4, c4), c4);
    return {
        fp_sub(fp_add(c0, c3), c4),
        fp_sub(fp_add(c1, c3_2), c4),
        fp_add(fp_sub(c2, c3), c4_3)
    };
}
// fp3_inv replaced by MB=64 Montgomery batch inversion in Stage-5A

// F_{p^6} = F_{p^3}[Z]/(Z^2 - M)
struct Fp6 { Fp3 u0, u1; };
static inline Fp6 fp6_mul(const Fp6 &x, const Fp6 &y) {
    return {
        fp3_add(fp3_mul(x.u0, y.u0), fp3_scale(fp3_mul(x.u1, y.u1), (u128)M_PARAM)),
        fp3_add(fp3_mul(x.u0, y.u1), fp3_mul(x.u1, y.u0))
    };
}
static Fp6 fp6_pow(Fp6 b, u128 e) {
    Fp6 r = {{1, 0, 0}, {0, 0, 0}};
    while (e) {
        if (e & 1u) r = fp6_mul(r, b);
        b = fp6_mul(b, b);
        e >>= 1;
    }
    return r;
}

// ---------------- Fast C6-folded Virtual-Log Table ----------------
#pragma pack(push, 1)
struct ColMapEntry {
    u32 p;
    u32 rep_ra;
    u32 rep_rz;
    u8 side;
    u8 orbit_bits;
    u8 in_2core;
    u8 pad;
};
#pragma pack(pop)
static_assert(sizeof(ColMapEntry) == 16, "ColMapEntry must be 16 bytes");

struct VlogTable {
    u32 tot_cols = 0;
    u32 n_known = 0;
    u64 sm_lo[3] = {0, 0, 0};
    u64 sm_hi[3] = {0, 0, 0};
    std::vector<ColMapEntry> cols;
    std::vector<u64> vlogs; // 2 * tot_cols (lo, hi)
    std::vector<u8> known;
    std::vector<u32> htab;  // open-addressing hash table storing col_idx (0xFFFFFFFF = empty)
    u32 hmask = 0;
    bool loaded = false;
};

static VlogTable g_tbl;

// Lock-free atomic flat open-addressed hash table of known (side, ell) orbit counts from g_tbl
// (1 expected on g-side, 2 expected on f-side due to 4+i vs 4-i) plus runtime-memoized ideals.
static std::unique_ptr<std::atomic<u64>[]> g_known_ell_ht;
static std::atomic<u64> g_known_ell_mask{0};
static std::mutex g_known_ell_mtx;

static std::unique_ptr<std::atomic<u64>[]> g_added_ell_ht;
static std::atomic<u64> g_added_ell_mask{0};
static std::mutex g_added_ell_mtx;

static inline u64 hash_sell_u64(u64 key) {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    key *= 0xc4ceb9fe1a85ec53ULL;
    key ^= key >> 33;
    return key;
}

static inline int known_ell_count(u8 side, u64 ell) {
    u64 mask = g_known_ell_mask.load(std::memory_order_acquire);
    if (mask == 0 || ell == 0 || ell > 0xFFFFFFFFULL) return 0;
    const std::atomic<u64> *ht = g_known_ell_ht.get();
    if (!ht) return 0;
    u64 key33 = (((u64)(side & 1) + 1ULL) << 32) | ell;
    u64 pos = hash_sell_u64(key33) & mask;
    while (true) {
        u64 cur = ht[pos].load(std::memory_order_relaxed);
        if (cur == 0ULL) return 0;
        if ((cur >> 8) == key33) return (int)(cur & 0xFFULL);
        pos = (pos + 1ULL) & mask;
    }
}

static inline bool added_ell_contains(u8 side, u64 ell) {
    u64 mask = g_added_ell_mask.load(std::memory_order_acquire);
    if (mask == 0 || ell == 0 || ell > 0xFFFFFFFFULL) return false;
    const std::atomic<u64> *ht = g_added_ell_ht.get();
    if (!ht) return false;
    u64 key33 = (((u64)(side & 1) + 1ULL) << 32) | ell;
    u64 pos = hash_sell_u64(key33) & mask;
    for (u64 step = 0; step < 128ULL; step++) {
        u64 cur = ht[pos].load(std::memory_order_relaxed);
        if (cur == 0ULL) return false;
        if (cur == key33) return true;
        pos = (pos + 1ULL) & mask;
    }
    return false;
}

static void build_known_ell_from_table() {
    std::lock_guard<std::mutex> lk(g_known_ell_mtx);
    u64 cap = 1ULL << 16;
    u64 target = std::max<u64>(1024ULL, (u64)g_tbl.n_known * 2ULL);
    while (cap < target && cap < (1ULL << 26)) cap <<= 1;
    auto ht = std::make_unique<std::atomic<u64>[]>(cap);
    for (u64 i = 0; i < cap; i++) ht[i].store(0ULL, std::memory_order_relaxed);
    u64 mask = cap - 1ULL;
    for (u32 i = 0; i < g_tbl.tot_cols; i++) {
        if (!g_tbl.known[i]) continue;
        const ColMapEntry &e = g_tbl.cols[i];
        if (e.p == 0) continue;
        u64 key33 = (((u64)(e.side & 1) + 1ULL) << 32) | (u64)e.p;
        u64 pos = hash_sell_u64(key33) & mask;
        while (true) {
            u64 cur = ht[pos].load(std::memory_order_relaxed);
            if (cur == 0ULL) {
                ht[pos].store((key33 << 8) | 1ULL, std::memory_order_relaxed);
                break;
            }
            if ((cur >> 8) == key33) {
                u64 cnt = std::min<u64>(255ULL, (cur & 0xFFULL) + 1ULL);
                ht[pos].store((key33 << 8) | cnt, std::memory_order_relaxed);
                break;
            }
            pos = (pos + 1ULL) & mask;
        }
    }
    g_known_ell_mask.store(0, std::memory_order_release);
    g_known_ell_ht = std::move(ht);
    g_known_ell_mask.store(mask, std::memory_order_release);
}

extern "C" void mnt6_table_add_known_prime(u8 side, u32 ell) {
    if (ell == 0u) return;
    std::lock_guard<std::mutex> lk(g_added_ell_mtx);
    u64 mask = g_added_ell_mask.load(std::memory_order_acquire);
    if (mask == 0 || !g_added_ell_ht) {
        u64 cap = 1ULL << 18;
        auto ht = std::make_unique<std::atomic<u64>[]>(cap);
        for (u64 i = 0; i < cap; i++) ht[i].store(0ULL, std::memory_order_relaxed);
        g_added_ell_ht = std::move(ht);
        mask = cap - 1ULL;
        g_added_ell_mask.store(mask, std::memory_order_release);
    }
    std::atomic<u64> *ht = g_added_ell_ht.get();
    u64 key33 = (((u64)(side & 1) + 1ULL) << 32) | (u64)ell;
    u64 pos = hash_sell_u64(key33) & mask;
    for (u64 step = 0; step < 128ULL; step++) {
        u64 cur = ht[pos].load(std::memory_order_relaxed);
        if (cur == 0ULL || cur == key33) {
            ht[pos].store(key33, std::memory_order_relaxed);
            return;
        }
        pos = (pos + 1ULL) & mask;
    }
}

static inline u64 hash_ideal(u8 side, u32 p, u32 ra, u32 rz) {
    u64 k = ((u64)p << 32) ^ ((u64)ra << 1) ^ ((u64)rz * 0x9E3779B97F4A7C15ULL) ^ ((u64)side * 0xBF58476D1CE4E5B9ULL);
    k ^= k >> 30;
    k *= 0xBF58476D1CE4E5B9ULL;
    k ^= k >> 27;
    k *= 0x94D049BB133111EBULL;
    k ^= k >> 31;
    return k;
}

static inline void canon_c6_u32(u32 ell, u32 wl, u32 rl, u32 &rep_w, u32 &rep_r, int &k_out) {
    u32 cw = wl % ell;
    u32 cr = rl % ell;
    rep_w = cw;
    rep_r = cr;
    k_out = 0;
    for (int j = 1; j < 6; j++) {
        // step_inv: cw -> (cw^2 - 2) mod ell, cr -> -cr mod ell
        u64 sq = ((u64)cw * cw) % ell;
        cw = (u32)((sq + ell - (2 % ell)) % ell);
        cr = cr ? (ell - cr) : 0;
        if (cw < rep_w || (cw == rep_w && cr < rep_r)) {
            rep_w = cw;
            rep_r = cr;
            k_out = j;
        }
    }
}

static inline bool tbl_lookup_canon(u8 side, u32 p, u32 rep_ra, u32 rep_rz, u64 &lo, u64 &hi) {
    if (!g_tbl.loaded) return false;
    u32 slot = (u32)(hash_ideal(side, p, rep_ra, rep_rz) & g_tbl.hmask);
    while (true) {
        u32 idx = g_tbl.htab[slot];
        if (idx == 0xFFFFFFFFU) return false;
        const ColMapEntry &e = g_tbl.cols[idx];
        if (e.p == p && e.side == side && e.rep_ra == rep_ra && e.rep_rz == rep_rz) {
            lo = g_tbl.vlogs[2ULL * idx];
            hi = g_tbl.vlogs[2ULL * idx + 1];
            return true;
        }
        slot = (slot + 1) & g_tbl.hmask;
    }
}

extern "C" int mnt6_table_load(const char *table_dir) {
    if (g_tbl.loaded) return (int)g_tbl.n_known;
    std::string dir(table_dir);
    std::string vpath = dir + "/vlogs.bin";
    std::string cpath = dir + "/col_map.bin";

    FILE *fv = std::fopen(vpath.c_str(), "rb");
    if (!fv) { std::fprintf(stderr, "[mnt6] cannot open %s\n", vpath.c_str()); return -1; }
    FILE *fc = std::fopen(cpath.c_str(), "rb");
    if (!fc) { std::fclose(fv); std::fprintf(stderr, "[mnt6] cannot open %s\n", cpath.c_str()); return -1; }

    u32 hdr_v[4], hdr_c[4];
    if (std::fread(hdr_v, 4, 4, fv) != 4 || std::fread(hdr_c, 4, 4, fc) != 4) {
        std::fclose(fv); std::fclose(fc); return -2;
    }
    if (hdr_v[0] != MAGIC_VLOGS || hdr_c[0] != MAGIC_COLMAP ||
        hdr_v[1] != hdr_c[1] || hdr_v[2] != 3 || hdr_c[2] != 3) {
        std::fclose(fv); std::fclose(fc); return -3;
    }
    u32 tot_cols = hdr_v[1];
    u32 n_known = hdr_v[3];
    for (int i = 0; i < 3; i++) {
        u64 pair[2];
        if (std::fread(pair, 8, 2, fv) != 2) { std::fclose(fv); std::fclose(fc); return -4; }
        g_tbl.sm_lo[i] = pair[0];
        g_tbl.sm_hi[i] = pair[1];
    }
    g_tbl.tot_cols = tot_cols;
    g_tbl.n_known = n_known;
    g_tbl.known.resize(tot_cols);
    g_tbl.vlogs.resize(2ULL * tot_cols);
    g_tbl.cols.resize(tot_cols);

    if (std::fread(g_tbl.known.data(), 1, tot_cols, fv) != tot_cols ||
        std::fread(g_tbl.vlogs.data(), 8, 2ULL * tot_cols, fv) != 2ULL * tot_cols ||
        std::fread(g_tbl.cols.data(), sizeof(ColMapEntry), tot_cols, fc) != tot_cols) {
        std::fclose(fv); std::fclose(fc); return -5;
    }
    std::fclose(fv);
    std::fclose(fc);

    // Build 64M-slot hash table (load factor ~0.37) for all known ideals
    u32 hsize = 1U << 26;
    while (hsize < n_known * 2U) hsize <<= 1;
    g_tbl.htab.assign(hsize, 0xFFFFFFFFU);
    g_tbl.hmask = hsize - 1;
    u32 inserted = 0;
    for (u32 i = 0; i < tot_cols; i++) {
        if (!g_tbl.known[i]) continue;
        const ColMapEntry &e = g_tbl.cols[i];
        u32 slot = (u32)(hash_ideal(e.side, e.p, e.rep_ra, e.rep_rz) & g_tbl.hmask);
        while (g_tbl.htab[slot] != 0xFFFFFFFFU) slot = (slot + 1) & g_tbl.hmask;
        g_tbl.htab[slot] = i;
        inserted++;
    }
    g_tbl.n_known = inserted;
    g_tbl.loaded = true;
    build_known_ell_from_table();
    g_tbl.known.clear();
    g_tbl.known.shrink_to_fit();
    return (int)inserted;
}

extern "C" int mnt6_table_lookup(u8 side, u32 p, u32 ra, u32 rz, u64 *lo_out, u64 *hi_out, int *k_out) {
    u32 rw, rr;
    int k;
    canon_c6_u32(p, ra, rz, rw, rr, k);
    u64 lo = 0, hi = 0;
    if (!tbl_lookup_canon(side, p, rw, rr, lo, hi)) return 0;
    *lo_out = lo;
    *hi_out = hi;
    *k_out = k;
    return 1;
}

extern "C" void mnt6_table_get_sm(int idx, u64 *lo_out, u64 *hi_out) {
    if (idx < 0 || idx >= 3) { *lo_out = 0; *hi_out = 0; return; }
    *lo_out = g_tbl.sm_lo[idx];
    *hi_out = g_tbl.sm_hi[idx];
}

// ---------------- 64-bit / 128-bit Primality & Factoring Helpers ----------------
static inline u64 mulmod64(u64 a, u64 b, u64 m) {
    return (u64)(((u128)a * b) % m);
}
static u64 powmod64(u64 a, u64 e, u64 m) {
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
    int s = 0;
    while ((d & 1) == 0) { d >>= 1; s++; }
    for (u64 a : sp) {
        if (a >= n) break;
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
static u64 gcd64(u64 a, u64 b) {
    while (b) { u64 t = a % b; a = b; b = t; }
    return a;
}
static u64 rho64(u64 n) {
    if ((n & 1) == 0) return 2;
    for (u64 c = 1; c < 64; c++) {
        u64 x = 2, y = 2, d = 1;
        auto f = [&](u64 v) { return (mulmod64(v, v, n) + c) % n; };
        u64 q = 1;
        int iter = 0;
        while (d == 1 && iter < 40000) {
            u64 xs = x, ys = y;
            for (int i = 0; i < 64; i++) {
                x = f(x);
                y = f(f(y));
                u64 diff = x > y ? x - y : y - x;
                q = mulmod64(q, diff ? diff : 1, n);
            }
            d = gcd64(q, n);
            if (d == n) {
                x = xs; y = ys; d = 1;
                while (d == 1) {
                    x = f(x);
                    y = f(f(y));
                    u64 diff = x > y ? x - y : y - x;
                    d = gcd64(diff, n);
                }
            }
            iter += 64;
        }
        if (d > 1 && d < n) return d;
    }
    return 0;
}

static void factor64(u64 n, std::vector<u64> &out) {
    if (n <= 1) return;
    if (is_prime64(n)) { out.push_back(n); return; }
    u64 d = rho64(n);
    if (d == 0 || d == n) { out.push_back(n); return; }
    factor64(d, out);
    factor64(n / d, out);
}

// Small primes & primorials for fast early-abort smoothness testing
static std::vector<u32> g_small_primes;
static mpz_t g_prim_1; // primes 3..257
static mpz_t g_prim_2; // primes 263..4093
static mpz_t g_prim_3; // primes 4099..32749
static std::once_flag g_prims_once;

static void init_small_primes(u32 limit = 32768) {
    std::call_once(g_prims_once, [limit]() {
        std::vector<u8> is_comp(limit + 1, 0);
        for (u32 i = 2; i <= limit; i++) {
            if (!is_comp[i]) {
                g_small_primes.push_back(i);
                if ((u64)i * i <= limit) {
                    for (u32 j = i * i; j <= limit; j += i) is_comp[j] = 1;
                }
            }
        }
        mpz_init_set_ui(g_prim_1, 1);
        mpz_init_set_ui(g_prim_2, 1);
        mpz_init_set_ui(g_prim_3, 1);
        for (u32 p : g_small_primes) {
            if (p == 2) continue;
            if (p <= 257) mpz_mul_ui(g_prim_1, g_prim_1, p);
            else if (p <= 4093) mpz_mul_ui(g_prim_2, g_prim_2, p);
            else mpz_mul_ui(g_prim_3, g_prim_3, p);
        }
    });
}

// Fast GMP Brent Pollard-rho with step cap (returns 1 if split found, 0 otherwise)
static int gmp_rho_split(const mpz_t n, mpz_t factor, int max_iters, int max_c = 1) {
    if (mpz_even_p(n)) { mpz_set_ui(factor, 2); return 1; }
    mpz_t x, y, ys, q, g, diff;
    mpz_inits(x, y, ys, q, g, diff, nullptr);
    int found = 0;
    for (int c = 1; c <= max_c && !found; c++) {
        mpz_set_ui(y, 2);
        mpz_set_ui(q, 1);
        mpz_set_ui(g, 1);
        int r = 1, m = 64, total = 0;
        while (mpz_cmp_ui(g, 1) == 0 && total < max_iters) {
            mpz_set(x, y);
            for (int i = 0; i < r; i++) {
                mpz_mul(y, y, y);
                mpz_add_ui(y, y, (unsigned long)c);
                mpz_mod(y, y, n);
            }
            int k = 0;
            while (k < r && mpz_cmp_ui(g, 1) == 0 && total < max_iters) {
                mpz_set(ys, y);
                int lim = std::min(m, r - k);
                for (int i = 0; i < lim; i++) {
                    mpz_mul(y, y, y);
                    mpz_add_ui(y, y, (unsigned long)c);
                    mpz_mod(y, y, n);
                    mpz_sub(diff, x, y);
                    mpz_abs(diff, diff);
                    mpz_mul(q, q, diff);
                    mpz_mod(q, q, n);
                }
                mpz_gcd(g, q, n);
                k += lim;
                total += lim;
            }
            r <<= 1;
        }
        if (mpz_cmp(g, n) == 0) {
            int back = 0;
            do {
                mpz_mul(ys, ys, ys);
                mpz_add_ui(ys, ys, (unsigned long)c);
                mpz_mod(ys, ys, n);
                mpz_sub(diff, x, ys);
                mpz_abs(diff, diff);
                mpz_gcd(g, diff, n);
                back++;
            } while (mpz_cmp_ui(g, 1) == 0 && back < 128);
        }
        if (mpz_cmp_ui(g, 1) > 0 && mpz_cmp(g, n) < 0) {
            mpz_set(factor, g);
            found = 1;
        }
    }
    mpz_clears(x, y, ys, q, g, diff, nullptr);
    return found;
}

// Stage-1 Montgomery ECM with Suyama parametrization (finds 25-55 bit factors)
static std::vector<u64> g_ecm_stage1_powers;
static std::once_flag g_ecm_once;
static void init_ecm_powers(u32 B1 = 10000) {
    std::call_once(g_ecm_once, [B1]() {
        init_small_primes(32768);
        for (u32 p : g_small_primes) {
            if (p > B1) break;
            u64 pe = p;
            while (pe <= B1 / p) pe *= p;
            g_ecm_stage1_powers.push_back(pe);
        }
    });
}

static int gmp_ecm_split(const mpz_t n, mpz_t factor, int n_curves = 4, u32 B1_limit = 2000) {
    if (mpz_cmp_ui(n, 3) <= 0 || B1_limit < 2u || n_curves <= 0) return 0;
    if (mpz_even_p(n)) { mpz_set_ui(factor, 2u); return 1; }
    init_small_primes(32768);
    init_ecm_powers(10000);
    // Build exact prime-power list p^e <= B1_limit for every p <= B1_limit (do not skip p when 10000-capped p^e > B1_limit).
    std::vector<u64> stage1_powers;
    if (B1_limit <= 32768u) {
        stage1_powers.reserve(std::min<size_t>(g_small_primes.size(), (size_t)B1_limit));
        for (u32 p : g_small_primes) {
            if (p > B1_limit) break;
            u64 pe = p;
            while (pe <= (u64)B1_limit / p) pe *= p;
            stage1_powers.push_back(pe);
        }
    } else {
        std::vector<u8> is_comp((size_t)B1_limit + 1u, 0);
        for (u32 p = 2; p <= B1_limit; p++) {
            if (!is_comp[p]) {
                if ((u64)p * p <= B1_limit) {
                    for (u32 j = p * p; j <= B1_limit; j += p) is_comp[j] = 1;
                }
                u64 pe = p;
                while (pe <= (u64)B1_limit / p) pe *= p;
                stage1_powers.push_back(pe);
            }
        }
    }
    mpz_t u, v, d, t1, t2, t3, t4, a24, x1, z1, x2, z2, rx, rz, sx, sz;
    mpz_inits(u, v, d, t1, t2, t3, t4, a24, x1, z1, x2, z2, rx, rz, sx, sz, nullptr);

    auto xdbl = [&](mpz_t ox, mpz_t oz, const mpz_t px, const mpz_t pz) {
        mpz_add(t1, px, pz); mpz_mul(t1, t1, t1); mpz_mod(t1, t1, n); // (X+Z)^2
        mpz_sub(t2, px, pz); mpz_mul(t2, t2, t2); mpz_mod(t2, t2, n); // (X-Z)^2
        mpz_sub(t3, t1, t2); if (mpz_sgn(t3) < 0) mpz_add(t3, t3, n); // 4XZ
        mpz_mul(ox, t1, t2); mpz_mod(ox, ox, n);
        mpz_mul(t4, a24, t3); mpz_add(t4, t4, t2); mpz_mul(oz, t3, t4); mpz_mod(oz, oz, n);
    };
    auto xadd = [&](mpz_t ox, mpz_t oz, const mpz_t px, const mpz_t pz,
                    const mpz_t qx, const mpz_t qz, const mpz_t dx, const mpz_t dz) {
        mpz_add(t1, px, pz); mpz_sub(t2, qx, qz); mpz_mul(t1, t1, t2); // (Xp+Zp)(Xq-Zq)
        mpz_sub(t2, px, pz); mpz_add(t3, qx, qz); mpz_mul(t2, t2, t3); // (Xp-Zp)(Xq+Zq)
        mpz_add(t3, t1, t2); mpz_mul(t3, t3, t3); mpz_mod(t3, t3, n);
        mpz_sub(t4, t1, t2); mpz_mul(t4, t4, t4); mpz_mod(t4, t4, n);
        mpz_mul(ox, dz, t3); mpz_mod(ox, ox, n);
        mpz_mul(oz, dx, t4); mpz_mod(oz, oz, n);
    };

    int found = 0;
    for (int ci = 0; ci < n_curves && !found; ci++) {
        unsigned long sigma = 6 + (unsigned long)ci * 7 + (unsigned long)(mpz_get_ui(n) & 31);
        // u = sigma^2 - 5, v = 4*sigma
        mpz_set_ui(u, sigma); mpz_mul_ui(u, u, sigma); mpz_sub_ui(u, u, 5); mpz_mod(u, u, n);
        mpz_set_ui(v, 4 * sigma); mpz_mod(v, v, n);
        // x1 = u^3, z1 = v^3
        mpz_mul(t1, u, u); mpz_mod(t1, t1, n); mpz_mul(x1, t1, u); mpz_mod(x1, x1, n);
        mpz_mul(t2, v, v); mpz_mod(t2, t2, n); mpz_mul(z1, t2, v); mpz_mod(z1, z1, n);
        // denom = 16 * x1 * v
        mpz_mul(t3, x1, v); mpz_mul_ui(t3, t3, 16); mpz_mod(t3, t3, n);
        if (mpz_invert(t4, t3, n) == 0) {
            mpz_gcd(d, t3, n);
            if (mpz_cmp_ui(d, 1) > 0 && mpz_cmp(d, n) < 0) { mpz_set(factor, d); found = 1; }
            continue;
        }
        // num = (v - u)^3 * (3*u + v)
        mpz_sub(t1, v, u); mpz_mod(t1, t1, n);
        mpz_mul(t2, t1, t1); mpz_mod(t2, t2, n); mpz_mul(t1, t2, t1); mpz_mod(t1, t1, n);
        mpz_mul_ui(t2, u, 3); mpz_add(t2, t2, v); mpz_mul(t1, t1, t2); mpz_mod(t1, t1, n);
        mpz_mul(a24, t1, t4); mpz_mod(a24, a24, n);

        int step = 0;
        for (u64 pe : stage1_powers) {
            // Montgomery ladder: (x1, z1) <- pe * (x1, z1)
            mpz_set(rx, x1); mpz_set(rz, z1);
            xdbl(sx, sz, x1, z1);
            int top = 63 - __builtin_clzll(pe);
            for (int bit = top - 1; bit >= 0; bit--) {
                if ((pe >> bit) & 1ULL) {
                    xadd(rx, rz, rx, rz, sx, sz, x1, z1);
                    xdbl(sx, sz, sx, sz);
                } else {
                    xadd(sx, sz, rx, rz, sx, sz, x1, z1);
                    xdbl(rx, rz, rx, rz);
                }
            }
            mpz_set(x1, rx); mpz_set(z1, rz);
            if ((++step & 31) == 0) {
                mpz_gcd(d, z1, n);
                if (mpz_cmp_ui(d, 1) > 0) {
                    if (mpz_cmp(d, n) < 0) { mpz_set(factor, d); found = 1; }
                    break;
                }
            }
        }
        if (!found) {
            mpz_gcd(d, z1, n);
            if (mpz_cmp_ui(d, 1) > 0 && mpz_cmp(d, n) < 0) { mpz_set(factor, d); found = 1; }
        }
    }
    mpz_clears(u, v, d, t1, t2, t3, t4, a24, x1, z1, x2, z2, rx, rz, sx, sz, nullptr);
    return found;
}

static u128 mpz_to_u128(const mpz_t x) {
    u64 lo = (u64)mpz_get_ui(x);
    mpz_t tmp;
    mpz_init(tmp);
    mpz_tdiv_q_2exp(tmp, x, 64);
    u64 hi = (u64)mpz_get_ui(tmp);
    mpz_clear(tmp);
    return ((u128)hi << 64) | lo;
}

static void u128_to_mpz(mpz_t out, u128 v) {
    mpz_set_ui(out, (unsigned long)(v >> 64));
    mpz_mul_2exp(out, out, 64);
    mpz_add_ui(out, out, (unsigned long)(u64)v);
}

static u128 powmod128(u128 a, u128 e, u128 m) {
    if (m <= 1) return 0;
    a %= m;
    if (m & 1u) {
        const u64 mi = (m == P_EXACT) ? P_N0INV : (0ULL - inv64_mod2_64_d6((u64)m));
        const u128 r1 = (m == P_EXACT) ? P_R1 : mont_one128_d6(m);
        u128 r2 = P_R2;
        if (m != P_EXACT) {
            r2 = r1;
            for (int i = 0; i < 128; i++) r2 = mod_add(r2, r2, m);
        }
        u128 r = r1;
        u128 b = mmul128_cios(a, r2, m, mi);
        while (e) {
            if (e & 1u) r = mmul128_cios(r, b, m, mi);
            e >>= 1;
            if (e) b = mmul128_cios(b, b, m, mi);
        }
        return mmul128_cios(r, 1, m, mi);
    }
    u128 r = 1;
    while (e) {
        if (e & 1u) r = mod_mul(r, a, m);
        e >>= 1;
        if (e) a = mod_mul(a, a, m);
    }
    return r;
}

// Check if mpz_t N is smooth with all prime factors <= 2^max_bits (supports up to 120-bit primes).
// Uses fast primorial GCD + early-abort cofactor gate + tiered Pollard-rho + Stage-1 ECM.
static std::atomic<int> g_5a_pass_gate{0};
static bool check_smooth_gmp(const mpz_t N_in, int max_bits, int base_rho_iters, std::vector<u128> &primes_out, int max_rem_bits = 0, int ecm_curves = 0) {
    primes_out.clear();
    if (mpz_sgn(N_in) == 0) return false;
    mpz_t rem, g, tmp;
    mpz_inits(rem, g, tmp, nullptr);
    mpz_abs(rem, N_in);

    // Strip 2
    unsigned long tz = mpz_scan1(rem, 0);
    if (tz > 0) { mpz_tdiv_q_2exp(rem, rem, tz); primes_out.push_back(2); }

    // Fast primorial GCD stripping (primes <= 257, then 263..4093)
    auto strip_prim = [&](const mpz_t prim, u32 p_lo, u32 p_hi) {
        if (mpz_cmp_ui(rem, 1) <= 0) return;
        mpz_mod(tmp, prim, rem);
        mpz_gcd(g, rem, tmp);
        if (mpz_cmp_ui(g, 1) <= 0) return;
        for (u32 p : g_small_primes) {
            if (p < p_lo) continue;
            if (p > p_hi) break;
            if (mpz_divisible_ui_p(g, p)) {
                primes_out.push_back(p);
                do { mpz_divexact_ui(rem, rem, p); } while (mpz_divisible_ui_p(rem, p));
                mpz_divexact_ui(g, g, p);
                if (mpz_cmp_ui(g, 1) == 0) break;
            }
        }
    };
    strip_prim(g_prim_1, 3, 257);
    strip_prim(g_prim_2, 263, 4093);

    size_t rem_bits = mpz_sizeinbase(rem, 2);
    if (max_rem_bits > 0) {
        if ((int)rem_bits > max_rem_bits) {
            mpz_clears(rem, g, tmp, nullptr);
            return false;
        }
        g_5a_pass_gate.fetch_add(1, std::memory_order_relaxed);
    }

    // Recursive stack factorization of remaining cofactor with tiered rho + ECM
    std::vector<mpz_t*> stack;
    auto push_mpz = [&](const mpz_t v) {
        mpz_t *p = new mpz_t[1];
        mpz_init_set(*p, v);
        stack.push_back(p);
    };
    bool ok = true;
    if (mpz_cmp_ui(rem, 1) > 0) push_mpz(rem);
    mpz_t f, q;
    mpz_inits(f, q, nullptr);
    while (!stack.empty() && ok) {
        mpz_t *cur = stack.back();
        stack.pop_back();
        size_t bits = mpz_sizeinbase(*cur, 2);
        if (bits <= 63) {
            u64 v = mpz_get_ui(*cur);
            std::vector<u64> facs;
            factor64(v, facs);
            for (u64 pf : facs) {
                if ((int)(64 - __builtin_clzll(pf)) > max_bits) { ok = false; break; }
                primes_out.push_back(pf);
            }
        } else if (mpz_probab_prime_p(*cur, 3) > 0) {
            if ((int)bits > max_bits) {
                ok = false;
            } else {
                primes_out.push_back(mpz_to_u128(*cur));
            }
        } else {
            int iters = base_rho_iters;
            int max_c = 1;
            if (bits > 220) { iters = std::min(base_rho_iters, 1500); max_c = 1; }
            else if (bits > 150) { iters = std::min(base_rho_iters, 3000); max_c = 2; }
            else if (bits > 100) { iters = base_rho_iters; max_c = 2; }
            else { iters = base_rho_iters * 2; max_c = 3; }

            if (gmp_rho_split(*cur, f, iters, max_c)) {
                mpz_divexact(q, *cur, f);
                push_mpz(f);
                push_mpz(q);
            } else if (ecm_curves > 0 && bits <= (size_t)(max_bits * 6)) {
                int nc = ecm_curves;
                u32 b1 = 1500;
                if (bits <= 150) { nc = std::max(ecm_curves * 3, 10); b1 = 8000; }
                else if (bits <= 220) { nc = std::max(ecm_curves * 2, 5); b1 = 3500; }
                if (gmp_ecm_split(*cur, f, nc, b1)) {
                    mpz_divexact(q, *cur, f);
                    push_mpz(f);
                    push_mpz(q);
                } else {
                    ok = false;
                }
            } else {
                ok = false;
            }
        }
        mpz_clear(*cur);
        delete[] cur;
    }
    while (!stack.empty()) {
        mpz_clear(*stack.back());
        delete[] stack.back();
        stack.pop_back();
    }
    mpz_clears(rem, g, tmp, f, q, nullptr);
    return ok;
}

// ---------------- Exact K_3 / K_g / K_f GMP Norm Evaluators ----------------
struct K3Gmp {
    mpz_t c[3];
    K3Gmp() { mpz_inits(c[0], c[1], c[2], nullptr); }
    ~K3Gmp() { mpz_clears(c[0], c[1], c[2], nullptr); }
};

static void k3_mul_gmp(K3Gmp &out, const K3Gmp &a, const K3Gmp &b, mpz_t t[5]) {
    // t0 = a0*b0, t1 = a0*b1 + a1*b0, t2 = a0*b2 + a1*b1 + a2*b0, t3 = a1*b2 + a2*b1, t4 = a2*b2
    mpz_mul(t[0], a.c[0], b.c[0]);
    mpz_mul(t[1], a.c[0], b.c[1]); mpz_addmul(t[1], a.c[1], b.c[0]);
    mpz_mul(t[2], a.c[0], b.c[2]); mpz_addmul(t[2], a.c[1], b.c[1]); mpz_addmul(t[2], a.c[2], b.c[0]);
    mpz_mul(t[3], a.c[1], b.c[2]); mpz_addmul(t[3], a.c[2], b.c[1]);
    mpz_mul(t[4], a.c[2], b.c[2]);
    // out0 = t0 + t3 - t4
    mpz_add(out.c[0], t[0], t[3]); mpz_sub(out.c[0], out.c[0], t[4]);
    // out1 = t1 + 2*t3 - t4
    mpz_add(out.c[1], t[1], t[3]); mpz_add(out.c[1], out.c[1], t[3]); mpz_sub(out.c[1], out.c[1], t[4]);
    // out2 = t2 - t3 + 3*t4
    mpz_sub(out.c[2], t[2], t[3]); mpz_addmul_ui(out.c[2], t[4], 3);
}

static void k3_norm_gmp(mpz_t out, const K3Gmp &a) {
    mpz_t r10, r11, r12, r20, r21, r22, m0, m1, m2, tmp;
    mpz_inits(r10, r11, r12, r20, r21, r22, m0, m1, m2, tmp, nullptr);
    mpz_set(r10, a.c[2]);
    mpz_mul_ui(r11, a.c[2], 2); mpz_add(r11, r11, a.c[0]);
    mpz_sub(r12, a.c[1], a.c[2]);
    mpz_set(r20, r12);
    mpz_mul_ui(r21, a.c[1], 2); mpz_sub(r21, r21, a.c[2]);
    mpz_sub(r22, a.c[0], a.c[1]); mpz_addmul_ui(r22, a.c[2], 3);
    // m0 = r11*r22 - r12*r21
    mpz_mul(m0, r11, r22); mpz_submul(m0, r12, r21);
    // m1 = r10*r22 - r12*r20
    mpz_mul(m1, r10, r22); mpz_submul(m1, r12, r20);
    // m2 = r10*r21 - r11*r20
    mpz_mul(m2, r10, r21); mpz_submul(m2, r11, r20);
    mpz_mul(out, a.c[0], m0);
    mpz_submul(out, a.c[1], m1);
    mpz_addmul(out, a.c[2], m2);
    mpz_abs(out, out);
    mpz_clears(r10, r11, r12, r20, r21, r22, m0, m1, m2, tmp, nullptr);
}

static void eval_norms_deg1_gmp(const i64 a_in[3], const i64 b_in[3], mpz_t ng_out, mpz_t nf_out) {
    K3Gmp a, b, a2, b2, g, a4, b4, a2b2, f;
    mpz_t t[5];
    for (int i = 0; i < 5; i++) mpz_init(t[i]);
    for (int i = 0; i < 3; i++) {
        mpz_set_si(a.c[i], a_in[i]);
        mpz_set_si(b.c[i], b_in[i]);
    }
    k3_mul_gmp(a2, a, a, t);
    k3_mul_gmp(b2, b, b, t);
    for (int i = 0; i < 3; i++) {
        mpz_set(g.c[i], a2.c[i]);
        mpz_submul_ui(g.c[i], b2.c[i], M_PARAM);
    }
    k3_norm_gmp(ng_out, g);
    k3_mul_gmp(a4, a2, a2, t);
    k3_mul_gmp(b4, b2, b2, t);
    k3_mul_gmp(a2b2, a2, b2, t);
    for (int i = 0; i < 3; i++) {
        mpz_set(f.c[i], a4.c[i]);
        mpz_submul_ui(f.c[i], a2b2.c[i], 8);
        mpz_addmul_ui(f.c[i], b4.c[i], 17);
    }
    k3_norm_gmp(nf_out, f);
    for (int i = 0; i < 5; i++) mpz_clear(t[i]);
}

static void eval_norm_f_deg3_gmp(const i64 c_in[12], mpz_t nf_out) {
    K3Gmp c0, c1, c2, c3, c00, c22, c02, c11, c33, c13, a0, a1, b0, b1, u0, u1, u00, u01, u11, res;
    mpz_t t[5];
    for (int i = 0; i < 5; i++) mpz_init(t[i]);
    for (int i = 0; i < 3; i++) {
        mpz_set_si(c0.c[i], c_in[i]);
        mpz_set_si(c1.c[i], c_in[3 + i]);
        mpz_set_si(c2.c[i], c_in[6 + i]);
        mpz_set_si(c3.c[i], c_in[9 + i]);
    }
    k3_mul_gmp(c00, c0, c0, t); k3_mul_gmp(c22, c2, c2, t); k3_mul_gmp(c02, c0, c2, t);
    k3_mul_gmp(c11, c1, c1, t); k3_mul_gmp(c33, c3, c3, t); k3_mul_gmp(c13, c1, c3, t);
    for (int i = 0; i < 3; i++) {
        mpz_set(a0.c[i], c00.c[i]); mpz_submul_ui(a0.c[i], c22.c[i], 17);
        mpz_mul_ui(a1.c[i], c02.c[i], 2); mpz_addmul_ui(a1.c[i], c22.c[i], 8);
        mpz_set(b0.c[i], c11.c[i]); mpz_submul_ui(b0.c[i], c33.c[i], 17);
        mpz_mul_ui(b1.c[i], c13.c[i], 2); mpz_addmul_ui(b1.c[i], c33.c[i], 8);
        // u0 = a0 + 17*b1, u1 = a1 - (b0 + 8*b1)
        mpz_set(u0.c[i], a0.c[i]); mpz_addmul_ui(u0.c[i], b1.c[i], 17);
        mpz_sub(u1.c[i], a1.c[i], b0.c[i]); mpz_submul_ui(u1.c[i], b1.c[i], 8);
    }
    k3_mul_gmp(u00, u0, u0, t);
    k3_mul_gmp(u01, u0, u1, t);
    k3_mul_gmp(u11, u1, u1, t);
    for (int i = 0; i < 3; i++) {
        mpz_set(res.c[i], u00.c[i]);
        mpz_addmul_ui(res.c[i], u01.c[i], 8);
        mpz_addmul_ui(res.c[i], u11.c[i], 17);
    }
    k3_norm_gmp(nf_out, res);
    for (int i = 0; i < 5; i++) mpz_clear(t[i]);
}

// ---------------- Stage 5A: 12D Minkowski-Embedded LLL Torus-Compressed f-side Smoothing ----------------
alignas(64) static double g_emb12[12][12];
static std::once_flag g_emb12_once;

static void init_minkowski_12d() {
    std::call_once(g_emb12_once, []() {
        // K_3 real roots: alpha_k = 2*cos(2*pi*k/7) for k=1,2,3
        const double PI = 3.14159265358979323846;
        double alphas[3] = {
            2.0 * std::cos(2.0 * PI / 7.0),
            2.0 * std::cos(4.0 * PI / 7.0),
            2.0 * std::cos(6.0 * PI / 7.0)
        };
        // Roots of Z^4 - 8Z^2 + 17 = 0: Z^2 = 4 +/- i -> two non-conjugate roots r1 = sqrt(4+i), r2 = -sqrt(4+i)
        double mod4i = std::sqrt(17.0);
        double r1_re = std::sqrt(0.5 * (mod4i + 4.0));
        double r1_im = std::sqrt(0.5 * (mod4i - 4.0));
        double zr[2] = {r1_re, -r1_re};
        double zi[2] = {r1_im, -r1_im};
        int row = 0;
        for (int k = 0; k < 3; k++) {
            double a = alphas[k];
            double ap[3] = {1.0, a, a * a};
            for (int s = 0; s < 2; s++) {
                double pr = 1.0, pi = 0.0;
                for (int d = 0; d < 4; d++) {
                    for (int j = 0; j < 3; j++) {
                        g_emb12[row][3 * d + j] = pr * ap[j];
                        g_emb12[row + 1][3 * d + j] = pi * ap[j];
                    }
                    double npr = pr * zr[s] - pi * zi[s];
                    double npi = pr * zi[s] + pi * zr[s];
                    pr = npr; pi = npi;
                }
                row += 2;
            }
        }
    });
}

static void lll_12d_minkowski(i128 B[12][12]) {
    alignas(64) double E[12][12];
    alignas(64) double Bo[12][12];
    alignas(64) double mu[12][12];
    alignas(64) double Bn[12];
    auto emb_row = [&](int i) {
        alignas(64) double v[12];
        for (int c = 0; c < 12; c++) v[c] = (double)B[i][c];
        for (int r = 0; r < 12; r++) {
            double s = 0.0;
            for (int c = 0; c < 12; c++) s += g_emb12[r][c] * v[c];
            E[i][r] = s;
        }
    };
    auto gs_one = [&](int i) {
        alignas(64) double v[12];
        for (int t = 0; t < 12; t++) v[t] = E[i][t];
        for (int j = 0; j < i; j++) {
            double dp = 0.0;
            for (int t = 0; t < 12; t++) dp += v[t] * Bo[j][t];
            double m = dp / Bn[j];
            mu[i][j] = m;
            for (int t = 0; t < 12; t++) v[t] -= m * Bo[j][t];
        }
        double nrm = 1e-30;
        for (int t = 0; t < 12; t++) { Bo[i][t] = v[t]; nrm += v[t] * v[t]; }
        Bn[i] = nrm;
    };
    for (int pass = 0; pass < 4; pass++) {
        for (int i = 0; i < 12; i++) emb_row(i);
        gs_one(0);
        int gs_valid = 0;
        int k = 1, iter = 0, changes = 0;
        while (k < 12 && iter < 2500) {
            iter++;
            while (gs_valid < k) { gs_valid++; gs_one(gs_valid); }
            for (int j = k - 1; j >= 0; j--) {
                if (std::fabs(mu[k][j]) > 0.501) {
                    double m = mu[k][j];
                    if (m > 1e28) m = 1e28; else if (m < -1e28) m = -1e28;
                    i128 qr = (i128)std::nearbyint(m);
                    if (qr != 0) {
                        double qd = (double)qr;
                        for (int c = 0; c < 12; c++) B[k][c] -= qr * B[j][c];
                        if (pass <= 1 || std::fabs(qd) > 1e3) {
                            emb_row(k);
                            gs_one(k);
                        } else {
                            for (int t = 0; t < 12; t++) E[k][t] -= qd * E[j][t];
                            mu[k][j] -= qd;
                            for (int i = 0; i < j; i++) mu[k][i] -= qd * mu[j][i];
                        }
                        changes++;
                    }
                }
            }
            if (Bn[k] >= (0.95 - mu[k][k - 1] * mu[k][k - 1]) * Bn[k - 1]) {
                k++;
            } else {
                for (int c = 0; c < 12; c++) { std::swap(B[k][c], B[k - 1][c]); std::swap(E[k][c], E[k - 1][c]); }
                gs_valid = k - 2;
                if (gs_valid < 0) { gs_one(0); gs_valid = 0; }
                k = std::max(k - 1, 1);
                changes++;
            }
        }
        if (changes == 0) break;
    }
}

// Check if all split primes ell | N_f(C) (ell % 7 in {1, 6}) have no non-free degree-2 ideals.
// In f(Z) = (Z^2 - 4)^2 + 1:
//   - ell % 4 == 1: any quadratic factor (Z^2 - r) is fixed by Z -> -Z (free!), and linear factors are degree-1.
//   - ell % 4 == 3: if 17 is a non-square mod ell, f is irreducible (degree-4, fixed by Z -> -Z, free!).
//     Only if ell % 4 == 3 AND Legendre(17, ell) == 1 does f split into conjugate quadratics (Z^2 +/- aZ + b)
//     which are NOT fixed by Z -> -Z; we reject those.
static int bitlen128(u128 v) {
    if (v == 0) return 0;
    u64 hi = (u64)(v >> 64);
    if (hi) return 64 + (64 - __builtin_clzll(hi));
    return 64 - __builtin_clzll((u64)v);
}

static bool check_deg3_f_ideals_valid(const std::vector<u128> &primes, int max_bits) {
    std::vector<u128> uniq = primes;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    for (u128 ell : uniq) {
        if (ell == 2 || ell == 7 || ell == 17) continue;
        u64 r7 = (u64)(ell % 7);
        if (r7 != 1 && r7 != 6) continue; // inert in K_3 -> free
        if (bitlen128(ell) > max_bits) return false;
        if ((ell & 3) == 3) {
            if (ell >> 64) {
                if (powmod128(17 % ell, (ell - 1) >> 1, ell) == 1) return false;
            } else {
                u64 e64 = (u64)ell;
                if (powmod64(17 % e64, (e64 - 1) >> 1, e64) == 1) return false;
            }
        }
    }
    return true;
}

extern "C" int mnt6_ecm_split_str(const char *dec_str, int n_curves, u32 B1_limit, char *out_buf, int out_cap) {
    if (!dec_str || !out_buf || out_cap <= 1) return -1;
    mpz_t n, fac;
    mpz_init(fac);
    if (mpz_init_set_str(n, dec_str, 10) != 0) { mpz_clears(n, fac, nullptr); return -1; }
    int ok = gmp_ecm_split(n, fac, n_curves, B1_limit);
    if (ok) {
        size_t need = mpz_sizeinbase(fac, 10) + 2;
        if ((int)need > out_cap) { mpz_clears(n, fac, nullptr); return -2; }
        mpz_get_str(out_buf, 10, fac);
    }
    mpz_clears(n, fac, nullptr);
    return ok;
}

extern "C" int mnt6_factor_str(const char *dec_str, int max_bits, u64 *lo_out, u64 *hi_out, int max_out) {
    init_small_primes(32768);
    init_ecm_powers(10000);
    mpz_t n;
    if (mpz_init_set_str(n, dec_str, 10) != 0) { mpz_clear(n); return -1; }
    std::vector<u128> primes;
    bool ok = check_smooth_gmp(n, max_bits, 8000, primes, 0, 8);
    mpz_clear(n);
    if (!ok) return -2;
    int cnt = std::min((int)primes.size(), max_out);
    for (int i = 0; i < cnt; i++) {
        lo_out[i] = (u64)primes[i];
        hi_out[i] = (u64)(primes[i] >> 64);
    }
    return cnt;
}

static i64 tonelli64(u64 n, u64 p) {
    n %= p;
    if (n == 0) return 0;
    if (p == 2) return (i64)n;
    if (powmod64(n, (p - 1) >> 1, p) != 1) return -1;
    if ((p & 3) == 3) return (i64)powmod64(n, (p + 1) >> 2, p);
    u64 q = p - 1, s = 0;
    while ((q & 1) == 0) { q >>= 1; s++; }
    u64 z = 2;
    while (powmod64(z, (p - 1) >> 1, p) != p - 1) z++;
    u64 m = s, c = powmod64(z, q, p), t = powmod64(n, q, p), r = powmod64(n, (q + 1) >> 1, p);
    while (t != 1) {
        u64 i = 1, tt = mulmod64(t, t, p);
        while (tt != 1) { tt = mulmod64(tt, tt, p); i++; }
        u64 b = powmod64(c, 1ULL << (m - i - 1), p);
        m = i;
        c = mulmod64(b, b, p);
        t = mulmod64(t, c, p);
        r = mulmod64(r, b, p);
    }
    return (i64)r;
}

static inline bool is_f_deg1_split_u64(u64 p) {
    if (p <= 17) return false;
    u64 r7 = p % 7;
    if (r7 != 1 && r7 != 6) return false;
    if ((p & 3) != 1) return false;
    i64 im = tonelli64(p - 1, p);
    if (im <= 0) return false;
    u64 c1 = (4 + (u64)im) % p;
    u64 c2 = (4 + p - (u64)im) % p;
    return powmod64(c1, (p - 1) >> 1, p) == 1 || powmod64(c2, (p - 1) >> 1, p) == 1;
}

static inline bool is_g_deg1_split_u64(u64 p) {
    if (p <= 7 || (M_PARAM % p) == 0) return false;
    u64 r7 = p % 7;
    if (r7 != 1 && r7 != 6) return false;
    return powmod64(M_PARAM % p, (p - 1) >> 1, p) == 1;
}

// ---------------- GMP Bernstein P_{1M} Product Trees (Stage-5A + Stage-5B) ----------------
static constexpr u64 PB_1M_LIM = 1048576ULL;
static mpz_t g_pb_f_1m, g_pb_g_1m;
static std::once_flag g_pb_1m_once;

static void build_prod_tree_u32(const std::vector<u32> &ps, mpz_t out) {
    if (ps.empty()) { mpz_init_set_ui(out, 1); return; }
    std::vector<mpz_t*> lvl;
    lvl.reserve((ps.size() + 1) / 2);
    for (size_t i = 0; i < ps.size(); i += 2) {
        mpz_t *z = new mpz_t[1];
        mpz_init_set_ui(*z, ps[i]);
        if (i + 1 < ps.size()) mpz_mul_ui(*z, *z, ps[i + 1]);
        lvl.push_back(z);
    }
    while (lvl.size() > 1) {
        std::vector<mpz_t*> nxt;
        nxt.reserve((lvl.size() + 1) / 2);
        for (size_t i = 0; i < lvl.size(); i += 2) {
            if (i + 1 < lvl.size()) {
                mpz_mul(*lvl[i], *lvl[i], *lvl[i + 1]);
                mpz_clear(*lvl[i + 1]);
                delete[] lvl[i + 1];
            }
            nxt.push_back(lvl[i]);
        }
        lvl.swap(nxt);
    }
    mpz_init_set(out, *lvl[0]);
    mpz_clear(*lvl[0]);
    delete[] lvl[0];
}

static void init_pb_1m() {
    std::call_once(g_pb_1m_once, []() {
        const u32 LIM = (u32)PB_1M_LIM;
        std::vector<u8> is_comp(LIM + 1, 0);
        for (u32 i = 2; (u64)i * i <= LIM; i++) {
            if (!is_comp[i]) {
                for (u32 j = i * i; j <= LIM; j += i) is_comp[j] = 1;
            }
        }
        std::vector<u32> pf, pg;
        pf.reserve(25000);
        pg.reserve(25000);
        for (u32 p = 2; p <= LIM; p++) {
            if (is_comp[p]) continue;
            // g-side: {2, 7, 11467 (ramified factor of M)}, inert primes <= 4096, and split g-primes <= 1M
            if (p <= 4096 || p == 11467u || is_g_deg1_split_u64(p)) {
                pg.push_back(p);
            }
            // f-side: {2, 7, 17}, free primes <= 4096 (excluding non-free deg-2 primes p%4==3 && (17|p)==1),
            // and valid deg-1 split f-primes <= 1M
            if (p == 2 || p == 7 || p == 17) {
                pf.push_back(p);
            } else {
                u32 r7 = p % 7;
                if (r7 != 1 && r7 != 6) {
                    if (p <= 4096) pf.push_back(p);
                } else if ((p & 3) == 3) {
                    if (p <= 4096 && powmod64(17 % p, (p - 1) >> 1, p) != 1) pf.push_back(p);
                } else if (is_f_deg1_split_u64(p)) {
                    pf.push_back(p);
                }
            }
        }
        build_prod_tree_u32(pf, g_pb_f_1m);
        build_prod_tree_u32(pg, g_pb_g_1m);
    });
}

struct MpzBox {
    mpz_t z;
    MpzBox() { mpz_init(z); }
    ~MpzBox() { mpz_clear(z); }
    MpzBox(const MpzBox &) = delete;
    MpzBox &operator=(const MpzBox &) = delete;
};

struct BernsteinPool {
    size_t cap = 0;
    std::unique_ptr<MpzBox[]> tree, ra, rb;
    mpz_t g;
    BernsteinPool() { mpz_init(g); }
    ~BernsteinPool() { mpz_clear(g); }
    void ensure(size_t m) {
        if (m <= cap) return;
        cap = m;
        tree = std::make_unique<MpzBox[]>(2 * m + 16);
        ra = std::make_unique<MpzBox[]>(m + 4);
        rb = std::make_unique<MpzBox[]>(m + 4);
    }
};

[[maybe_unused]] static void bernstein_strip_mpz(std::vector<std::unique_ptr<MpzBox>> &vals, const mpz_t pb, BernsteinPool &pool) {
    size_t m = vals.size();
    if (m == 0) return;
    pool.ensure(m);
    auto *tree = pool.tree.get();
    std::vector<size_t> lo, ll;
    lo.reserve(20); ll.reserve(20);
    lo.push_back(0); ll.push_back(m);
    for (size_t i = 0; i < m; i++) {
        if (mpz_cmp_ui(vals[i]->z, 2) >= 0) mpz_set(tree[i].z, vals[i]->z);
        else mpz_set_ui(tree[i].z, 1);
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
        if (mpz_cmp_ui(vals[i]->z, 1) <= 0) continue;
        mpz_gcd(pool.g, vals[i]->z, cr[i].z);
        while (mpz_cmp_ui(pool.g, 1) > 0) {
            mpz_divexact(vals[i]->z, vals[i]->z, pool.g);
            mpz_gcd(pool.g, vals[i]->z, pool.g);
        }
    }
}

extern "C" int mnt6_cuda_5a_available_host() {
#ifdef USE_CUDA
    return mnt6_cuda_5a_available();
#else
    return 0;
#endif
}

extern "C" int mnt6_cuda_sieve6d_sq_available_host() {
#ifdef USE_CUDA
    return mnt6_cuda_sieve6d_sq_available();
#else
    return 0;
#endif
}

extern "C" int mnt6_cuda_cofac_available_host() {
#ifdef USE_CUDA
    return mnt6_cuda_cofac_available();
#else
    return 0;
#endif
}

static void init_sieve_ideals(u32 limit = 32768);

extern "C" void mnt6_cuda_warmup() {
    init_small_primes(32768);
    init_ecm_powers(10000);
    init_minkowski_12d();
    init_sieve_ideals(32768);
    init_pb_1m();
#ifdef USE_CUDA
    (void)mnt6_cuda_5a_available();
    (void)mnt6_cuda_sieve6d_sq_available();
    if (mnt4_cuda_rho128_available() == 1) {
        u64 nlo = 15ULL, nhi = 0ULL, flo = 0ULL, fhi = 0ULL;
        u8 ok = 0;
        for (int i = 0; i < 4; i++) {
            (void)mnt4_cuda_rho128_batch(&nlo, &nhi, 1, 64u, &flo, &fhi, &ok);
        }
    }
    if (mnt6_cuda_cofac_available() == 1) {
        u64 in4[4] = {15ULL, 0ULL, 0ULL, 0ULL}, fac4[4] = {0};
        u64 in6[6] = {15ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL}, fac6[6] = {0};
        u8 ok = 0;
        (void)mnt6_cuda_cofac_batch(in4, 1, 4, 64u, 200u, 1, fac4, &ok);
        (void)mnt6_cuda_cofac_batch(in6, 1, 6, 64u, 200u, 1, fac6, &ok);
    }
#endif
}

// ---------------- Shared Multi-Limb CUDA + Fallback Cofactorization ----------------
struct CofTask {
    std::vector<std::unique_ptr<MpzBox>> stk;
    std::vector<u128> primes;
    int max_bits = 64;
    bool alive = true;
};

[[maybe_unused]] static void cuda_factor_cofactors(std::vector<CofTask> &tasks, int n_threads, bool for_5a) {
    if (tasks.empty()) return;
    if (n_threads <= 0) n_threads = (int)std::max(1u, std::thread::hardware_concurrency());
#ifdef USE_CUDA
    const bool has_rho128 = (mnt4_cuda_rho128_available() == 1);
    const bool has_cofac = (mnt6_cuda_cofac_available() == 1);
#else
    const bool has_rho128 = false;
    const bool has_cofac = false;
#endif

    struct BatchItem { size_t tidx; std::unique_ptr<MpzBox> val; size_t bits; };
    for (int round = 0; round < 12; round++) {
        std::vector<BatchItem> b_rho, b_c4, b_c6, b_cpu;
        for (size_t ti = 0; ti < tasks.size(); ti++) {
            CofTask &t = tasks[ti];
            if (!t.alive) continue;
            while (!t.stk.empty() && t.alive) {
                auto cur = std::move(t.stk.back());
                t.stk.pop_back();
                unsigned long tz = mpz_scan1(cur->z, 0);
                if (tz > 0) {
                    mpz_tdiv_q_2exp(cur->z, cur->z, tz);
                    t.primes.push_back(2);
                }
                if (mpz_cmp_ui(cur->z, 1) <= 0) continue;
                size_t bl = mpz_sizeinbase(cur->z, 2);
                // Mandatory primality + max_bits pre-check BEFORE dispatching to CUDA
                if (bl <= 64) {
                    u64 v64 = (u64)mpz_get_ui(cur->z);
                    if (is_prime64(v64)) {
                        if ((int)bl > t.max_bits) { t.alive = false; break; }
                        t.primes.push_back((u128)v64);
                        continue;
                    }
                } else if (mpz_probab_prime_p(cur->z, 15) > 0) {
                    if ((int)bl > t.max_bits) { t.alive = false; break; }
                    if (bl <= 128) t.primes.push_back(mpz_to_u128(cur->z));
                    else { t.alive = false; break; }
                    continue;
                }
                if (has_rho128 && bl <= 126) {
                    b_rho.push_back({ti, std::move(cur), bl});
                } else if (has_cofac && bl <= 254) {
                    b_c4.push_back({ti, std::move(cur), bl});
                } else if (has_cofac && bl <= 382) {
                    b_c6.push_back({ti, std::move(cur), bl});
                } else {
                    b_cpu.push_back({ti, std::move(cur), bl});
                }
            }
        }
        if (b_rho.empty() && b_c4.empty() && b_c6.empty() && b_cpu.empty()) break;

#ifdef USE_CUDA
        auto export_limbs = [](const mpz_t z, u64 *dst, int nlimbs) {
            for (int i = 0; i < nlimbs; i++) dst[i] = 0ULL;
            size_t cnt = 0;
            mpz_export(dst, &cnt, -1, sizeof(u64), 0, 0, z);
        };
        if (!b_rho.empty()) {
            int gn = (int)b_rho.size();
            std::vector<u64> n_lo(gn, 0), n_hi(gn, 0), f_lo(gn, 0), f_hi(gn, 0);
            std::vector<u8> ok(gn, 0);
            for (int i = 0; i < gn; i++) {
                u64 tmp[2] = {0, 0};
                export_limbs(b_rho[i].val->z, tmp, 2);
                n_lo[i] = tmp[0]; n_hi[i] = tmp[1];
            }
            u32 rsteps = for_5a ? 65536u : 40000u;
            int rc = mnt4_cuda_rho128_batch(n_lo.data(), n_hi.data(), gn, rsteps, f_lo.data(), f_hi.data(), ok.data());
            mpz_t f, q; mpz_inits(f, q, nullptr);
            for (int i = 0; i < gn; i++) {
                CofTask &t = tasks[b_rho[i].tidx];
                if (!t.alive) continue;
                bool split_ok = false;
                if (rc == gn && ok[i]) {
                    u64 fl[2] = {f_lo[i], f_hi[i]};
                    mpz_import(f, 2, -1, sizeof(u64), 0, 0, fl);
                    if (mpz_cmp_ui(f, 1) > 0 && mpz_cmp(f, b_rho[i].val->z) < 0 && mpz_divisible_p(b_rho[i].val->z, f)) {
                        mpz_divexact(q, b_rho[i].val->z, f);
                        auto fb = std::make_unique<MpzBox>(); mpz_set(fb->z, f);
                        auto qb = std::make_unique<MpzBox>(); mpz_set(qb->z, q);
                        t.stk.push_back(std::move(fb));
                        t.stk.push_back(std::move(qb));
                        split_ok = true;
                    }
                }
                if (!split_ok) b_cpu.push_back(std::move(b_rho[i]));
            }
            mpz_clears(f, q, nullptr);
        }
        auto run_cofac_limbs = [&](std::vector<BatchItem> &items, int max_limbs, u32 rho_s, u32 b1, int curves) {
            if (items.empty()) return;
            int gn = (int)items.size();
            std::vector<u64> limbs_in((size_t)gn * max_limbs, 0), fac_out((size_t)gn * max_limbs, 0);
            std::vector<u8> ok(gn, 0);
            for (int i = 0; i < gn; i++) {
                export_limbs(items[i].val->z, &limbs_in[(size_t)i * max_limbs], max_limbs);
            }
            int rc = mnt6_cuda_cofac_batch(limbs_in.data(), gn, max_limbs, rho_s, b1, curves, fac_out.data(), ok.data());
            mpz_t f, q; mpz_inits(f, q, nullptr);
            for (int i = 0; i < gn; i++) {
                CofTask &t = tasks[items[i].tidx];
                if (!t.alive) continue;
                bool split_ok = false;
                if (rc == gn && ok[i]) {
                    mpz_import(f, (size_t)max_limbs, -1, sizeof(u64), 0, 0, &fac_out[(size_t)i * max_limbs]);
                    if (mpz_cmp_ui(f, 1) > 0 && mpz_cmp(f, items[i].val->z) < 0 && mpz_divisible_p(items[i].val->z, f)) {
                        mpz_divexact(q, items[i].val->z, f);
                        auto fb = std::make_unique<MpzBox>(); mpz_set(fb->z, f);
                        auto qb = std::make_unique<MpzBox>(); mpz_set(qb->z, q);
                        t.stk.push_back(std::move(fb));
                        t.stk.push_back(std::move(qb));
                        split_ok = true;
                    }
                }
                if (!split_ok) {
                    if (round > 0 || items[i].bits <= 180) b_cpu.push_back(std::move(items[i]));
                    else t.alive = false;
                }
            }
            mpz_clears(f, q, nullptr);
        };
        run_cofac_limbs(b_c4, 4, for_5a ? 32768u : 16384u, for_5a ? 4000u : 2500u, for_5a ? 8 : 4);
        run_cofac_limbs(b_c6, 6, for_5a ? 16384u : 8192u,  for_5a ? 2500u : 1500u, for_5a ? 6 : 3);
#endif

        if (!b_cpu.empty()) {
            int nt = std::min<int>(n_threads, (int)b_cpu.size());
            std::atomic<size_t> nxt{0};
            std::vector<std::vector<u128>> sub_primes(b_cpu.size());
            std::vector<u8> sub_ok(b_cpu.size(), 0);
            auto fb_worker = [&]() {
                while (true) {
                    size_t i = nxt.fetch_add(1, std::memory_order_relaxed);
                    if (i >= b_cpu.size()) break;
                    const CofTask &t = tasks[b_cpu[i].tidx];
                    if (!t.alive) continue;
                    int ecm_c = for_5a ? 3 : ((b_cpu[i].bits <= 160) ? 3 : 1);
                    if (check_smooth_gmp(b_cpu[i].val->z, t.max_bits, 3000, sub_primes[i], 0, ecm_c)) {
                        sub_ok[i] = 1;
                    }
                }
            };
            if (nt <= 1) {
                fb_worker();
            } else {
                std::vector<std::thread> ths;
                for (int k = 0; k < nt; k++) ths.emplace_back(fb_worker);
                for (auto &th : ths) th.join();
            }
            for (size_t i = 0; i < b_cpu.size(); i++) {
                CofTask &t = tasks[b_cpu[i].tidx];
                if (!t.alive) continue;
                if (sub_ok[i]) {
                    t.primes.insert(t.primes.end(), sub_primes[i].begin(), sub_primes[i].end());
                } else {
                    t.alive = false;
                }
            }
        }
    }
    for (auto &t : tasks) {
        if (!t.stk.empty()) t.alive = false;
    }
}

static void build_12d_basis(const Fp3 &c, i128 B[12][12]) {
    Fp3 cM = fp3_scale(c, (u128)M_PARAM);
    auto mul_rows = [](const Fp3 &v, u128 out[3][3]) {
        Fp3 e0 = v;
        Fp3 e1 = fp3_mul({0, 1, 0}, v);
        Fp3 e2 = fp3_mul({0, 0, 1}, v);
        out[0][0] = e0.c0; out[0][1] = e0.c1; out[0][2] = e0.c2;
        out[1][0] = e1.c0; out[1][1] = e1.c1; out[1][2] = e1.c2;
        out[2][0] = e2.c0; out[2][1] = e2.c1; out[2][2] = e2.c2;
    };
    u128 Mc[3][3], McM[3][3];
    mul_rows(c, Mc);
    mul_rows(cM, McM);
    const u128 HALF_P = P_EXACT >> 1;
    auto center_p = [&](u128 x) -> i128 {
        return (x > HALF_P) ? ((i128)x - (i128)P_EXACT) : (i128)x;
    };
    std::memset(B, 0, 12 * 12 * sizeof(i128));
    for (int i = 0; i < 3; i++) B[i][i] = (i128)P_EXACT;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) B[3 + i][j] = center_p(Mc[i][j]);
        B[3 + i][3 + i] = 1;
    }
    for (int i = 0; i < 3; i++) {
        B[6 + i][i] = -(i128)M_PARAM;
        B[6 + i][6 + i] = 1;
    }
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) B[9 + i][j] = center_p(McM[i][j]);
        B[9 + i][9 + i] = 1;
    }
    lll_12d_minkowski(B);
}

static bool verify_5a_fp6_eq(const i64 cand[12], const Fp6 &cur) {
    bool odd_nz = false;
    for (int i = 3; i < 6; i++) if (cand[i] != 0) odd_nz = true;
    for (int i = 9; i < 12; i++) if (cand[i] != 0) odd_nz = true;
    if (!odd_nz) return false;
    auto to_fp3 = [&](int off) -> Fp3 {
        auto m = [&](i64 v) -> u128 {
            i128 r = (i128)v % (i128)P_EXACT;
            return (u128)(r < 0 ? r + (i128)P_EXACT : r);
        };
        return {m(cand[off]), m(cand[off + 1]), m(cand[off + 2])};
    };
    Fp3 A3 = fp3_add(to_fp3(0), fp3_scale(to_fp3(6), (u128)M_PARAM));
    Fp3 B3 = fp3_add(to_fp3(3), fp3_scale(to_fp3(9), (u128)M_PARAM));
    Fp6 lhs = fp6_mul({A3, fp3_neg(B3)}, cur);
    return lhs.u0.c0 == A3.c0 && lhs.u0.c1 == A3.c1 && lhs.u0.c2 == A3.c2 &&
           lhs.u1.c0 == B3.c0 && lhs.u1.c1 == B3.c1 && lhs.u1.c2 == B3.c2;
}

extern "C" int mnt6_stage5a_search(
    const u64 z_in[12],      // z = (z0[0..2], z1[0..2]) as 6 pairs of (lo, hi)
    const u64 g_in[12],      // g_T = (g0[0..2], g1[0..2]) as 6 pairs of (lo, hi)
    int max_bits,            // e.g. 58 or 60
    int n_threads,
    int max_trials,
    u64 seed,
    u64 *k_lo_out,
    u64 *k_hi_out,
    i64 c_out[12],
    int *trials_done_out
) {
    init_small_primes(32768);
    init_ecm_powers(10000);
    init_minkowski_12d();
    init_pb_1m();
    if (n_threads <= 0) n_threads = (int)std::max(1u, std::thread::hardware_concurrency());

    auto unpack_fp6 = [](const u64 in[12]) -> Fp6 {
        auto u = [&](int idx) -> u128 { return ((u128)in[2 * idx + 1] << 64) | in[2 * idx]; };
        return {{u(0), u(1), u(2)}, {u(3), u(4), u(5)}};
    };
    Fp6 z_base = unpack_fp6(z_in);
    Fp6 g_base = unpack_fp6(g_in);

    std::atomic<bool> found{false};
    std::atomic<int> trials_done{0};
    std::atomic<int> vecs_tested{0}, vecs_gated{0};
    std::mutex out_mtx;
    u128 best_k = 0;
    i64 best_c[12] = {0};

#ifdef USE_CUDA
    if (mnt6_cuda_5a_available() == 1 && max_trials > 0) {
        constexpr int MB = 64;
        struct ThrState {
            u128 k = 1;
            Fp6 cur{};
            std::vector<i64> bases;
            std::vector<u128> ks;
            std::vector<Fp6> curs;
        };
        std::vector<ThrState> tstates(n_threads);
        for (int tid = 0; tid < n_threads; tid++) {
            u64 rng = seed ^ (0x9E3779B97F4A7C15ULL * (u64)(tid + 1));
            auto next_u64 = [&]() {
                rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                return rng * 0x2545F4914F6CDD1DULL;
            };
            tstates[tid].k = (((u128)next_u64() << 64) | next_u64()) % (R_EXACT - 2) + 1;
            tstates[tid].cur = fp6_mul(z_base, fp6_pow(g_base, tstates[tid].k));
        }

        const int gate = (max_bits <= 84) ? 342 : 382;
        float max_rem = (max_bits <= 84) ? 338.0f : 400.0f;
        if (const char *env_rem = std::getenv("MNT6_5A_MAX_REM")) {
            float v = std::strtof(env_rem, nullptr);
            if (v > 50.0f && v < 450.0f) max_rem = v;
        }
        const int max_gpu_out = 65536;
        std::vector<i64> out_vecs((size_t)max_gpu_out * 13);

        while (!found.load(std::memory_order_relaxed)) {
            int done_now = trials_done.load(std::memory_order_relaxed);
            if (done_now >= max_trials) break;
            int wave_target = std::min(max_trials - done_now, std::max(1024, std::min(4096, n_threads * 128)));
            int per_thr_steps = std::max(1, (wave_target + n_threads - 1) / n_threads);

            auto gen_worker = [&](int tid) {
                ThrState &st = tstates[tid];
                st.bases.clear();
                st.ks.clear();
                st.curs.clear();
                Fp6 cur = st.cur;
                u128 k = st.k;
                Fp6 curs[MB];
                u128 ks[MB], dets[MB], pref[MB], inv_dets[MB];
                Fp3 adj[MB];

                for (int base = 0; base < per_thr_steps; base += MB) {
                    int nb = std::min(MB, per_thr_steps - base);
                    u128 acc = 1;
                    for (int q = 0; q < nb; q++) {
                        int t = trials_done.fetch_add(1, std::memory_order_relaxed);
                        if (t >= max_trials) { nb = q; break; }
                        curs[q] = cur;
                        ks[q] = k;
                        cur = fp6_mul(cur, g_base);
                        k++;
                        if (k >= R_EXACT) k -= R_EXACT;
                        const Fp3 &a = curs[q].u1;
                        u128 m00 = a.c0, m01 = a.c1, m02 = a.c2;
                        u128 m10 = a.c2, m11 = fp_add(a.c0, fp_add(a.c2, a.c2)), m12 = fp_sub(a.c1, a.c2);
                        u128 m20 = m12, m21 = fp_sub(fp_add(a.c1, a.c1), a.c2);
                        u128 m22 = fp_add(fp_sub(a.c0, a.c1), fp_add(fp_add(a.c2, a.c2), a.c2));
                        u128 r0 = fp_sub(fp_mul(m11, m22), fp_mul(m12, m21));
                        u128 r1 = fp_sub(fp_mul(m02, m21), fp_mul(m01, m22));
                        u128 r2 = fp_sub(fp_mul(m01, m12), fp_mul(m02, m11));
                        u128 det = fp_add(fp_add(fp_mul(m00, r0), fp_mul(m10, r1)), fp_mul(m20, r2));
                        adj[q] = {r0, r1, r2};
                        dets[q] = det;
                        pref[q] = acc;
                        if (det != 0) acc = fp_mul(acc, det);
                    }
                    if (nb == 0) break;
                    u128 inv_acc = (acc != 0) ? fp_inv(acc) : 0;
                    for (int q = nb - 1; q >= 0; q--) {
                        if (dets[q] != 0) {
                            inv_dets[q] = fp_mul(inv_acc, pref[q]);
                            inv_acc = fp_mul(inv_acc, dets[q]);
                        } else {
                            inv_dets[q] = 0;
                        }
                    }
                    for (int q = 0; q < nb; q++) {
                        if (dets[q] == 0) continue;
                        Fp3 u1_inv = {
                            fp_mul(adj[q].c0, inv_dets[q]),
                            fp_mul(adj[q].c1, inv_dets[q]),
                            fp_mul(adj[q].c2, inv_dets[q])
                        };
                        Fp3 c = fp3_mul(fp3_add(curs[q].u0, {1, 0, 0}), u1_inv);
                        alignas(64) i128 B[12][12];
                        build_12d_basis(c, B);
                        i64 packed[145];
                        packed[0] = (i64)st.ks.size();
                        bool ok64 = true;
                        for (int r = 0; r < 12 && ok64; r++) {
                            for (int j = 0; j < 12; j++) {
                                if (B[r][j] > (i128)1000000000000LL || B[r][j] < (i128)-1000000000000LL) {
                                    ok64 = false; break;
                                }
                                packed[1 + r * 12 + j] = (i64)B[r][j];
                            }
                        }
                        if (!ok64) continue;
                        st.bases.insert(st.bases.end(), packed, packed + 145);
                        st.ks.push_back(ks[q]);
                        st.curs.push_back(curs[q]);
                    }
                }
                st.cur = cur;
                st.k = k;
            };

            std::vector<std::thread> gths;
            for (int t = 0; t < n_threads; t++) gths.emplace_back(gen_worker, t);
            for (auto &th : gths) th.join();

            std::vector<i64> bases_in;
            std::vector<u128> wave_ks;
            std::vector<Fp6> wave_curs;
            for (int t = 0; t < n_threads; t++) {
                i64 base_off = (i64)wave_ks.size();
                size_t nb_t = tstates[t].ks.size();
                for (size_t i = 0; i < nb_t; i++) {
                    tstates[t].bases[i * 145] += base_off;
                }
                bases_in.insert(bases_in.end(), tstates[t].bases.begin(), tstates[t].bases.end());
                wave_ks.insert(wave_ks.end(), tstates[t].ks.begin(), tstates[t].ks.end());
                wave_curs.insert(wave_curs.end(), tstates[t].curs.begin(), tstates[t].curs.end());
            }
            int n_bases = (int)wave_ks.size();
            if (n_bases <= 0) continue;

            int n_gpu = mnt6_cuda_5a_enum_score(bases_in.data(), n_bases, 400.0f, max_rem, max_gpu_out, out_vecs.data());
            if (n_gpu < 0) break; // CUDA failure -> fall back to CPU loop for remaining trials
            if (n_gpu == 0) continue;

            // Evaluate exact GMP norms on GPU survivors and deduplicate identical norms
            std::vector<std::unique_ptr<MpzBox>> surv_nf(n_gpu);
            std::vector<u64> surv_hash(n_gpu, 0);
            std::vector<u8> surv_ok(n_gpu, 0);
            {
                std::atomic<int> nxt{0};
                auto norm_worker = [&]() {
                    while (true) {
                        int i = nxt.fetch_add(1, std::memory_order_relaxed);
                        if (i >= n_gpu) break;
                        const i64 *v = &out_vecs[(size_t)i * 13 + 1];
                        i64 tid_v = out_vecs[(size_t)i * 13];
                        if (tid_v < 0 || tid_v >= n_bases) continue;
                        bool odd_nz = false;
                        for (int j = 3; j < 6; j++) if (v[j] != 0) odd_nz = true;
                        for (int j = 9; j < 12; j++) if (v[j] != 0) odd_nz = true;
                        if (!odd_nz) continue;
                        auto nb_box = std::make_unique<MpzBox>();
                        eval_norm_f_deg3_gmp(v, nb_box->z);
                        if (mpz_cmp_ui(nb_box->z, 2) < 0 || mpz_sizeinbase(nb_box->z, 2) > 400) continue;
                        size_t sz = mpz_size(nb_box->z);
                        u64 h = (u64)sz * 0x9E3779B97F4A7C15ULL;
                        for (size_t k = 0; k < sz; k++) {
                            h ^= (u64)mpz_getlimbn(nb_box->z, (mp_size_t)k) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
                        }
                        surv_hash[i] = h;
                        surv_nf[i] = std::move(nb_box);
                        surv_ok[i] = 1;
                    }
                };
                std::vector<std::thread> nths;
                for (int t = 0; t < n_threads; t++) nths.emplace_back(norm_worker);
                for (auto &th : nths) th.join();
            }

            std::vector<int> valid_idx;
            valid_idx.reserve(n_gpu);
            for (int i = 0; i < n_gpu; i++) if (surv_ok[i]) valid_idx.push_back(i);
            std::sort(valid_idx.begin(), valid_idx.end(), [&](int a, int b) {
                if (surv_hash[a] != surv_hash[b]) return surv_hash[a] < surv_hash[b];
                int c = mpz_cmp(surv_nf[a]->z, surv_nf[b]->z);
                if (c != 0) return c < 0;
                return a < b;
            });
            std::vector<int> uniq_idx;
            uniq_idx.reserve(valid_idx.size());
            for (size_t i = 0; i < valid_idx.size(); i++) {
                int idx = valid_idx[i];
                if (i == 0 || surv_hash[idx] != surv_hash[valid_idx[i - 1]] ||
                    mpz_cmp(surv_nf[idx]->z, surv_nf[valid_idx[i - 1]]->z) != 0) {
                    uniq_idx.push_back(idx);
                }
            }
            vecs_tested.fetch_add((int)uniq_idx.size(), std::memory_order_relaxed);
            if (uniq_idx.empty()) continue;

            // Bernstein P_{1M} strip in parallel chunks, then gate + CUDA cofac
            struct GatedItem { int surv_i; std::unique_ptr<MpzBox> cof; };
            std::vector<std::vector<GatedItem>> per_gated(n_threads);
            if (max_bits >= 20) {
                std::atomic<size_t> next_b{0};
                auto strip_worker = [&](int tid) {
                    constexpr size_t CHUNK = 512;
                    BernsteinPool bpool;
                    bpool.ensure(CHUNK);
                    std::vector<std::unique_ptr<MpzBox>> chunk_vals;
                    std::vector<int> chunk_sidx;
                    chunk_vals.reserve(CHUNK);
                    chunk_sidx.reserve(CHUNK);
                    auto &loc = per_gated[tid];
                    while (true) {
                        size_t b0 = next_b.fetch_add(CHUNK, std::memory_order_relaxed);
                        if (b0 >= uniq_idx.size()) break;
                        size_t b1 = std::min(b0 + CHUNK, uniq_idx.size());
                        chunk_vals.clear();
                        chunk_sidx.clear();
                        for (size_t j = b0; j < b1; j++) {
                            int sidx = uniq_idx[j];
                            auto b = std::make_unique<MpzBox>();
                            mpz_set(b->z, surv_nf[sidx]->z);
                            chunk_vals.push_back(std::move(b));
                            chunk_sidx.push_back(sidx);
                        }
                        bernstein_strip_mpz(chunk_vals, g_pb_f_1m, bpool);
                        for (size_t j = 0; j < chunk_vals.size(); j++) {
                            if ((int)mpz_sizeinbase(chunk_vals[j]->z, 2) <= gate) {
                                g_5a_pass_gate.fetch_add(1, std::memory_order_relaxed);
                                loc.push_back({chunk_sidx[j], std::move(chunk_vals[j])});
                            }
                        }
                    }
                };
                std::vector<std::thread> sths;
                for (int t = 0; t < n_threads; t++) sths.emplace_back(strip_worker, t);
                for (auto &th : sths) th.join();
            } else {
                for (int sidx : uniq_idx) {
                    auto b = std::make_unique<MpzBox>();
                    mpz_set(b->z, surv_nf[sidx]->z);
                    per_gated[0].push_back({sidx, std::move(b)});
                }
            }

            std::vector<GatedItem> gated;
            for (auto &v : per_gated) {
                for (auto &it : v) gated.push_back(std::move(it));
            }
            if (gated.empty()) continue;

            std::vector<CofTask> tasks(gated.size());
            for (size_t i = 0; i < gated.size(); i++) {
                tasks[i].max_bits = max_bits;
                if (mpz_cmp_ui(gated[i].cof->z, 1) > 0) {
                    tasks[i].stk.push_back(std::move(gated[i].cof));
                }
            }
            cuda_factor_cofactors(tasks, n_threads, true);

            for (size_t i = 0; i < tasks.size(); i++) {
                if (!tasks[i].alive) continue;
                vecs_gated.fetch_add(1, std::memory_order_relaxed);
                int sidx = gated[i].surv_i;
                const i64 *v = &out_vecs[(size_t)sidx * 13 + 1];
                int tid_v = (int)out_vecs[(size_t)sidx * 13];
                if (!check_deg3_f_ideals_valid(tasks[i].primes, max_bits)) continue;
                if (max_bits < 20) {
                    std::vector<u128> full_p;
                    if (!check_smooth_gmp(surv_nf[sidx]->z, max_bits, 3000, full_p, 0, 3)) continue;
                    if (!check_deg3_f_ideals_valid(full_p, max_bits)) continue;
                }
                if (!verify_5a_fp6_eq(v, wave_curs[tid_v])) continue;
                best_k = wave_ks[tid_v];
                for (int j = 0; j < 12; j++) best_c[j] = v[j];
                found.store(true);
                break;
            }
        }
        if (found.load() || trials_done.load() >= max_trials) {
            *trials_done_out = std::min(trials_done.load(), max_trials);
            if (std::getenv("MNT6_DEBUG")) {
                std::fprintf(stderr, "[5a-cuda-diag] trials=%d vecs_tested=%d pass_gate=%d vecs_smooth=%d\n",
                             *trials_done_out, vecs_tested.load(), g_5a_pass_gate.load(), vecs_gated.load());
            }
            if (found.load()) {
                *k_lo_out = (u64)best_k;
                *k_hi_out = (u64)(best_k >> 64);
                for (int i = 0; i < 12; i++) c_out[i] = best_c[i];
                return 1;
            }
            return 0;
        }
    }
#endif

    // CPU fallback path with MB=64 Montgomery batch inversion
    auto worker = [&](int tid) {
        u64 rng = seed ^ (0x9E3779B97F4A7C15ULL * (u64)(tid + 1));
        auto next_u64 = [&]() {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            return rng * 0x2545F4914F6CDD1DULL;
        };
        mpz_t nf;
        mpz_init(nf);
        std::vector<u128> primes;
        primes.reserve(64);

        u128 k = (((u128)next_u64() << 64) | next_u64()) % (R_EXACT - 2) + 1;
        Fp6 cur = fp6_mul(z_base, fp6_pow(g_base, k));

        constexpr int MB = 64;
        Fp6 curs[MB];
        u128 ks[MB], dets[MB], pref[MB], inv_dets[MB];
        Fp3 adj[MB];

        while (!found.load(std::memory_order_relaxed)) {
            int nb = 0;
            u128 acc = 1;
            for (int q = 0; q < MB; q++) {
                int t = trials_done.fetch_add(1, std::memory_order_relaxed);
                if (t >= max_trials) break;
                nb = q + 1;
                curs[q] = cur;
                ks[q] = k;
                cur = fp6_mul(cur, g_base);
                k++;
                if (k >= R_EXACT) k -= R_EXACT;
                const Fp3 &a = curs[q].u1;
                u128 m00 = a.c0, m01 = a.c1, m02 = a.c2;
                u128 m10 = a.c2, m11 = fp_add(a.c0, fp_add(a.c2, a.c2)), m12 = fp_sub(a.c1, a.c2);
                u128 m20 = m12, m21 = fp_sub(fp_add(a.c1, a.c1), a.c2);
                u128 m22 = fp_add(fp_sub(a.c0, a.c1), fp_add(fp_add(a.c2, a.c2), a.c2));
                u128 r0 = fp_sub(fp_mul(m11, m22), fp_mul(m12, m21));
                u128 r1 = fp_sub(fp_mul(m02, m21), fp_mul(m01, m22));
                u128 r2 = fp_sub(fp_mul(m01, m12), fp_mul(m02, m11));
                u128 det = fp_add(fp_add(fp_mul(m00, r0), fp_mul(m10, r1)), fp_mul(m20, r2));
                adj[q] = {r0, r1, r2};
                dets[q] = det;
                pref[q] = acc;
                if (det != 0) acc = fp_mul(acc, det);
            }
            if (nb == 0) break;
            u128 inv_acc = (acc != 0) ? fp_inv(acc) : 0;
            for (int q = nb - 1; q >= 0; q--) {
                if (dets[q] != 0) {
                    inv_dets[q] = fp_mul(inv_acc, pref[q]);
                    inv_acc = fp_mul(inv_acc, dets[q]);
                } else {
                    inv_dets[q] = 0;
                }
            }

            for (int q = 0; q < nb && !found.load(std::memory_order_relaxed); q++) {
                if (dets[q] == 0) continue;
                Fp3 u1_inv = {
                    fp_mul(adj[q].c0, inv_dets[q]),
                    fp_mul(adj[q].c1, inv_dets[q]),
                    fp_mul(adj[q].c2, inv_dets[q])
                };
                Fp3 c = fp3_mul(fp3_add(curs[q].u0, {1, 0, 0}), u1_inv);
                alignas(64) i128 B[12][12];
                build_12d_basis(c, B);

                auto test_vec = [&](const i64 cand[12]) -> bool {
                    bool odd_nz = false;
                    for (int i = 3; i < 6; i++) if (cand[i] != 0) odd_nz = true;
                    for (int i = 9; i < 12; i++) if (cand[i] != 0) odd_nz = true;
                    if (!odd_nz) return false;
                    eval_norm_f_deg3_gmp(cand, nf);
                    if (mpz_sizeinbase(nf, 2) > 400) return false;
                    vecs_tested.fetch_add(1, std::memory_order_relaxed);
                    int gate = (max_bits <= 84) ? 342 : 0;
                    if (!check_smooth_gmp(nf, max_bits, 3000, primes, gate, 3)) return false;
                    vecs_gated.fetch_add(1, std::memory_order_relaxed);
                    if (!check_deg3_f_ideals_valid(primes, max_bits)) return false;
                    if (!verify_5a_fp6_eq(cand, curs[q])) return false;
                    std::lock_guard<std::mutex> lk(out_mtx);
                    if (!found.load()) {
                        best_k = ks[q];
                        for (int i = 0; i < 12; i++) best_c[i] = cand[i];
                        found.store(true);
                    }
                    return true;
                };

                i64 v_i64[12][12];
                bool ok_row[12];
                for (int r = 0; r < 12; r++) {
                    ok_row[r] = true;
                    for (int j = 0; j < 12; j++) {
                        if (B[r][j] > (i128)1000000000000LL || B[r][j] < (i128)-1000000000000LL) {
                            ok_row[r] = false; break;
                        }
                        v_i64[r][j] = (i64)B[r][j];
                    }
                    if (ok_row[r] && test_vec(v_i64[r])) break;
                }
                if (!found.load(std::memory_order_relaxed)) {
                    for (int i = 0; i < 12 && !found.load(std::memory_order_relaxed); i++) {
                        if (!ok_row[i]) continue;
                        for (int j = i + 1; j < 12 && !found.load(std::memory_order_relaxed); j++) {
                            if (!ok_row[j]) continue;
                            i64 comb[12];
                            for (int s = 0; s < 12; s++) comb[s] = v_i64[i][s] + v_i64[j][s];
                            if (test_vec(comb)) break;
                            for (int s = 0; s < 12; s++) comb[s] = v_i64[i][s] - v_i64[j][s];
                            if (test_vec(comb)) break;
                        }
                    }
                }
            }
        }
        mpz_clear(nf);
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; t++) ths.emplace_back(worker, t);
    for (auto &th : ths) th.join();

    *trials_done_out = std::min(trials_done.load(), max_trials);
    if (std::getenv("MNT6_DEBUG")) {
        std::fprintf(stderr, "[5a-diag] trials=%d vecs_tested=%d pass_gate=%d vecs_smooth=%d\n",
                     *trials_done_out, vecs_tested.load(), g_5a_pass_gate.load(), vecs_gated.load());
    }
    if (found.load()) {
        *k_lo_out = (u64)best_k;
        *k_hi_out = (u64)(best_k >> 64);
        for (int i = 0; i < 12; i++) c_out[i] = best_c[i];
        return 1;
    }
    return 0;
}

// ---------------- Stage 5B: 6D Weighted Special-q Lattice LLL & Multi-Threaded Search ----------------
static void lll_6d_weighted(i128 B[6][6], double w_b) {
    alignas(64) double E[6][6];
    alignas(64) double Bo[6][6];
    alignas(64) double mu[6][6];
    alignas(64) double Bn[6];
    auto emb_row = [&](int i) {
        for (int c = 0; c < 3; c++) E[i][c] = (double)B[i][c];
        for (int c = 3; c < 6; c++) E[i][c] = (double)B[i][c] * w_b;
    };
    auto gs_one = [&](int i) {
        alignas(64) double v[6];
        for (int t = 0; t < 6; t++) v[t] = E[i][t];
        for (int j = 0; j < i; j++) {
            double dp = 0.0;
            for (int t = 0; t < 6; t++) dp += v[t] * Bo[j][t];
            double m = dp / Bn[j];
            mu[i][j] = m;
            for (int t = 0; t < 6; t++) v[t] -= m * Bo[j][t];
        }
        double nrm = 1e-30;
        for (int t = 0; t < 6; t++) { Bo[i][t] = v[t]; nrm += v[t] * v[t]; }
        Bn[i] = nrm;
    };
    for (int pass = 0; pass < 4; pass++) {
        for (int i = 0; i < 6; i++) emb_row(i);
        gs_one(0);
        int gs_valid = 0;
        int k = 1, iter = 0, changes = 0;
        while (k < 6 && iter < 1500) {
            iter++;
            while (gs_valid < k) { gs_valid++; gs_one(gs_valid); }
            for (int j = k - 1; j >= 0; j--) {
                if (std::fabs(mu[k][j]) > 0.501) {
                    double m = mu[k][j];
                    if (m > 1e28) m = 1e28; else if (m < -1e28) m = -1e28;
                    i128 qr = (i128)std::nearbyint(m);
                    if (qr != 0) {
                        for (int c = 0; c < 6; c++) B[k][c] -= qr * B[j][c];
                        emb_row(k);
                        gs_one(k);
                        changes++;
                    }
                }
            }
            if (Bn[k] >= (0.98 - mu[k][k - 1] * mu[k][k - 1]) * Bn[k - 1]) {
                k++;
            } else {
                for (int c = 0; c < 6; c++) { std::swap(B[k][c], B[k - 1][c]); std::swap(E[k][c], E[k - 1][c]); }
                gs_valid = k - 2;
                if (gs_valid < 0) { gs_one(0); gs_valid = 0; }
                k = std::max(k - 1, 1);
                changes++;
            }
        }
        if (changes == 0) break;
    }
}

// check_side_primes_for_descent replaced by orbit-verified eval_side_table_membership

// ---------------- Stage 5B: Precomputed Small Split Ideals for 6D Line Sieve ----------------
struct SieveIdeal6D {
    u32 ell, wl, rz;
    u8 lg;
};
struct ProjIdeal6D {
    u32 ell;
    u32 s[5]; // (-A[1..5] * A[0]^{-1}) mod ell
    u8 lg;
};

static std::vector<SieveIdeal6D> g_sieve_g, g_sieve_f;
static std::once_flag g_sieve_once;

static u32 mod_pos_i64(i64 v, u32 m) {
    i64 r = v % (i64)m;
    return (u32)(r < 0 ? r + (i64)m : r);
}

static u32 modinv32(u32 a, u32 m) {
    return (u32)powmod64(a, m - 2, m);
}

static u64 modinv64(u64 a, u64 m) {
    i64 t = 0, nt = 1, r = (i64)m, nr = (i64)(a % m);
    while (nr != 0) {
        i64 q = r / nr;
        i64 tmp = t - q * nt; t = nt; nt = tmp;
        tmp = r - q * nr; r = nr; nr = tmp;
    }
    return (u64)(t < 0 ? t + (i64)m : t);
}

static i64 tonelli32(u64 n, u32 p) {
    return tonelli64(n, p);
}

static void init_sieve_ideals(u32 limit) {
    std::call_once(g_sieve_once, [limit]() {
        init_small_primes(32768);
        std::vector<u8> comp(limit + 1, 0);
        for (u32 ell = 2; ell <= limit; ell++) {
            if (comp[ell]) continue;
            if ((u64)ell * ell <= limit)
                for (u32 j = ell * ell; j <= limit; j += ell) comp[j] = 1;
            if (ell < 13) continue;
            u32 r7 = ell % 7;
            if (r7 != 1 && r7 != 6) continue;
            // Find all 3 roots of w^3 + w^2 - 2w - 1 == 0 mod ell
            u32 ws[3]; int nw = 0;
            for (u32 w = 0; w < ell && nw < 3; w++) {
                u64 w2 = ((u64)w * w) % ell;
                u64 val = (w2 * w + w2 + ell - (2 * w) % ell + ell - 1) % ell;
                if (val == 0) ws[nw++] = w;
            }
            if (nw != 3) continue;
            u8 lg = (u8)std::max(1, (int)std::round(std::log2((double)ell)));
            // g-side: Z^2 = M_PARAM mod ell
            i64 rg = tonelli32(M_PARAM % ell, ell);
            if (rg > 0) {
                for (int wi = 0; wi < 3; wi++) {
                    g_sieve_g.push_back({ell, ws[wi], (u32)rg, lg});
                    g_sieve_g.push_back({ell, ws[wi], ell - (u32)rg, lg});
                }
            }
            // f-side: (Z^2 - 4)^2 + 1 == 0 mod ell
            if ((ell & 3) == 1) {
                i64 im = tonelli32(ell - 1, ell);
                if (im > 0) {
                    u32 cands[2] = {(u32)((4 + im) % ell), (u32)((4 + ell - im) % ell)};
                    for (u32 c : cands) {
                        i64 rf = tonelli32(c, ell);
                        if (rf > 0) {
                            for (int wi = 0; wi < 3; wi++) {
                                g_sieve_f.push_back({ell, ws[wi], (u32)rf, lg});
                                g_sieve_f.push_back({ell, ws[wi], ell - (u32)rf, lg});
                            }
                        }
                    }
                }
            }
        }
    });
}

// Cantor-Zassenhaus over F_p[x] for w^3 + w^2 - 2w - 1 == 0 (mod p), p % 7 in {1, 6}
static std::vector<u64> poly_mod_u64(std::vector<u64> a, const std::vector<u64> &m, u64 p) {
    while (!a.empty() && a.back() == 0) a.pop_back();
    if (m.empty()) return a;
    u64 inv_lead = modinv64(m.back(), p);
    while (a.size() >= m.size()) {
        if (a.back() != 0) {
            u64 fac = mulmod64(a.back(), inv_lead, p);
            size_t off = a.size() - m.size();
            for (size_t i = 0; i < m.size(); i++) {
                u64 sub = mulmod64(fac, m[i], p);
                a[off + i] = (a[off + i] >= sub) ? (a[off + i] - sub) : (a[off + i] + p - sub);
            }
        }
        a.pop_back();
    }
    while (!a.empty() && a.back() == 0) a.pop_back();
    return a;
}

static std::vector<u64> poly_mul_u64(const std::vector<u64> &a, const std::vector<u64> &b, u64 p) {
    if (a.empty() || b.empty()) return {};
    std::vector<u64> res(a.size() + b.size() - 1, 0);
    for (size_t i = 0; i < a.size(); i++) {
        if (!a[i]) continue;
        for (size_t j = 0; j < b.size(); j++) {
            res[i + j] = (res[i + j] + mulmod64(a[i], b[j], p)) % p;
        }
    }
    while (!res.empty() && res.back() == 0) res.pop_back();
    return res;
}

static std::vector<u64> poly_gcd_u64(std::vector<u64> a, std::vector<u64> b, u64 p) {
    while (!a.empty() && a.back() == 0) a.pop_back();
    while (!b.empty() && b.back() == 0) b.pop_back();
    while (!b.empty()) {
        auto r = poly_mod_u64(std::move(a), b, p);
        a = std::move(b);
        b = std::move(r);
    }
    if (!a.empty()) {
        u64 inv = modinv64(a.back(), p);
        for (auto &x : a) x = mulmod64(x, inv, p);
    }
    return a;
}

static std::vector<u64> poly_powmod_u64(std::vector<u64> base, u64 e, const std::vector<u64> &m, u64 p) {
    std::vector<u64> res = {1};
    base = poly_mod_u64(std::move(base), m, p);
    while (e) {
        if (e & 1) res = poly_mod_u64(poly_mul_u64(res, base, p), m, p);
        base = poly_mod_u64(poly_mul_u64(base, base, p), m, p);
        e >>= 1;
    }
    return res;
}

static int cubic_roots_k3_u64(u64 p, u64 out_roots[3]) {
    u64 r7 = p % 7;
    if (r7 != 1 && r7 != 6) return 0;
    std::vector<u64> f = {p - 1, p - 2, 1, 1};
    int n_roots = 0;
    auto split = [&](auto &self, std::vector<u64> poly) -> void {
        while (!poly.empty() && poly.back() == 0) poly.pop_back();
        int deg = (int)poly.size() - 1;
        if (deg <= 0 || n_roots >= 3) return;
        if (deg == 1) {
            u64 r = mulmod64((p - poly[0]) % p, modinv64(poly[1], p), p);
            out_roots[n_roots++] = r;
            return;
        }
        for (u64 a = 1; a < 200; a++) {
            auto pw = poly_powmod_u64({a % p, 1}, (p - 1) >> 1, poly, p);
            if (pw.empty()) pw = {p - 1};
            else pw[0] = (pw[0] + p - 1) % p;
            auto g = poly_gcd_u64(poly, std::move(pw), p);
            int gd = (int)g.size() - 1;
            if (gd >= 1 && gd < deg) {
                // Divide poly by g
                std::vector<u64> rem = poly;
                std::vector<u64> qpoly(deg - gd + 1, 0);
                u64 inv_l = modinv64(g.back(), p);
                for (int i = deg - gd; i >= 0; i--) {
                    u64 c = mulmod64(rem[i + gd], inv_l, p);
                    qpoly[i] = c;
                    for (int j = 0; j <= gd; j++) {
                        u64 sub = mulmod64(c, g[j], p);
                        rem[i + j] = (rem[i + j] >= sub) ? (rem[i + j] - sub) : (rem[i + j] + p - sub);
                    }
                }
                self(self, std::move(g));
                self(self, std::move(qpoly));
                return;
            }
        }
    };
    split(split, std::move(f));
    std::sort(out_roots, out_roots + n_roots);
    return n_roots;
}

static int poly_roots_z_u64(u8 side, u64 p, u64 out_roots[4]) {
    if (side == 0) {
        i64 r = tonelli64(M_PARAM % p, p);
        if (r <= 0) return 0;
        out_roots[0] = (u64)r;
        out_roots[1] = p - (u64)r;
        return 2;
    } else {
        if ((p & 3) != 1) return 0;
        i64 im = tonelli64(p - 1, p);
        if (im <= 0) return 0;
        int n = 0;
        u64 cands[2] = {(4 + (u64)im) % p, (4 + p - (u64)im) % p};
        for (u64 c : cands) {
            i64 r = tonelli64(c, p);
            if (r > 0) {
                u64 r1 = (u64)r, r2 = p - (u64)r;
                bool d1 = false, d2 = false;
                for (int k = 0; k < n; k++) {
                    if (out_roots[k] == r1) d1 = true;
                    if (out_roots[k] == r2) d2 = true;
                }
                if (!d1 && n < 4) out_roots[n++] = r1;
                if (!d2 && r2 != r1 && n < 4) out_roots[n++] = r2;
            }
        }
        return n;
    }
}

// Evaluate Stage-5B orbit-verified table membership for one side on smooth (a, b).
// Uses g_known_ell as a fast pre-screen and verifies exact tbl_lookup_canon(side, ell, wl, rl).
static bool eval_side_table_membership(
    u8 side, const i64 a[3], const i64 b[3],
    const std::vector<u128> &primes,
    u128 q_self, u8 q_side, u128 max_child,
    int &n_outside, u128 &max_outside_p, int max_outside
) {
    u128 tbl_lim = (side == 0) ? 3037000000ULL : 2147483647ULL;
    std::vector<u128> uniq = primes;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());

    for (u128 ell : uniq) {
        if (ell == 2 || ell == 7) continue;
        u64 r7 = (u64)(ell % 7);
        if (r7 != 1 && r7 != 6) continue;
        if (side == 0 && (ell <= (u128)M_PARAM) && (M_PARAM % (u64)ell == 0)) continue;
        if (side == 1 && ell == 17) continue;
        if (side == q_side && ell == q_self) continue;

        if (ell > 0xFFFFFFFFULL || ell > tbl_lim) {
            if (added_ell_contains(side, (u64)ell) && (side == 0 || (ell < max_child && ell < q_self))) continue;
            if (ell >= max_child || ell >= q_self) return false;
            n_outside++;
            if (n_outside > max_outside) return false;
            if (ell > max_outside_p) max_outside_p = ell;
            continue;
        }

        u64 e64 = (u64)ell;
        if (!g_tbl.loaded) {
            if ((side == 0 && e64 <= 86000000ULL) || (side == 1 && e64 <= 40000000ULL)) continue;
            if (added_ell_contains(side, e64) && (side == 0 || (ell < max_child && ell < q_self))) continue;
            n_outside++;
            if (n_outside > max_outside) return false;
            if (ell > max_outside_p) max_outside_p = ell;
            continue;
        }

        int kcnt = known_ell_count(side, e64);
        if (kcnt == 0) {
            if (added_ell_contains(side, e64) && (side == 0 || (ell < max_child && ell < q_self))) continue;
            if (ell >= max_child || ell >= q_self) return false;
            n_outside++;
            if (n_outside > max_outside) return false;
            if (ell > max_outside_p) max_outside_p = ell;
            continue;
        }

        // Fast exact ideal check + tbl_lookup_canon verification
        u64 ws[3]; int nw = cubic_roots_k3_u64(e64, ws);
        u64 rs[4]; int nr = poly_roots_z_u64(side, e64, rs);
        if (nr == 0 || nw == 0) continue; // free
        u64 a0 = (u64)(((i128)a[0] % (i128)e64 + (i128)e64) % (i128)e64);
        u64 a1 = (u64)(((i128)a[1] % (i128)e64 + (i128)e64) % (i128)e64);
        u64 a2 = (u64)(((i128)a[2] % (i128)e64 + (i128)e64) % (i128)e64);
        u64 b0 = (u64)(((i128)b[0] % (i128)e64 + (i128)e64) % (i128)e64);
        u64 b1 = (u64)(((i128)b[1] % (i128)e64 + (i128)e64) % (i128)e64);
        u64 b2 = (u64)(((i128)b[2] % (i128)e64 + (i128)e64) % (i128)e64);

        std::pair<u32, u32> seen_reps[12];
        int n_reps = 0;
        for (int wi = 0; wi < nw; wi++) {
            u64 w1 = ws[wi], w2 = mulmod64(w1, w1, e64);
            u64 av = (a0 + mulmod64(a1, w1, e64) + mulmod64(a2, w2, e64)) % e64;
            u64 bv = (b0 + mulmod64(b1, w1, e64) + mulmod64(b2, w2, e64)) % e64;
            if (av == 0 && bv == 0) continue; // free K_3 ideal
            for (int ri = 0; ri < nr; ri++) {
                if ((av + mulmod64(bv, rs[ri], e64)) % e64 == 0) {
                    u32 rw, rr; int k_out;
                    canon_c6_u32((u32)e64, (u32)w1, (u32)rs[ri], rw, rr, k_out);
                    bool dup = false;
                    for (int s = 0; s < n_reps; s++) {
                        if (seen_reps[s].first == rw && seen_reps[s].second == rr) { dup = true; break; }
                    }
                    if (dup) continue;
                    if (n_reps < 12) seen_reps[n_reps++] = {rw, rr};
                    u64 lo = 0, hi = 0;
                    if (tbl_lookup_canon(side, (u32)e64, rw, rr, lo, hi)) continue;
                    if (added_ell_contains(side, e64) && (side == 0 || (ell < max_child && ell < q_self))) continue;
                    if (ell >= max_child || ell >= q_self) return false;
                    n_outside++;
                    if (n_outside > max_outside) return false;
                    if (ell > max_outside_p) max_outside_p = ell;
                }
            }
        }
    }
    return true;
}

static std::vector<ProjIdeal6D> project_ideals_6d(const std::vector<SieveIdeal6D> &src, const i64 V[6][6]) {
    std::vector<ProjIdeal6D> out;
    out.reserve(src.size());
    for (const auto &id : src) {
        u32 ell = id.ell;
        u64 w1 = id.wl, w2 = (w1 * w1) % ell, rz = id.rz;
        u32 A[6];
        for (int k = 0; k < 6; k++) {
            u64 av = (mod_pos_i64(V[k][0], ell) + mod_pos_i64(V[k][1], ell) * w1 + mod_pos_i64(V[k][2], ell) * w2) % ell;
            u64 bv = (mod_pos_i64(V[k][3], ell) + mod_pos_i64(V[k][4], ell) * w1 + mod_pos_i64(V[k][5], ell) * w2) % ell;
            A[k] = (u32)((av + bv * rz) % ell);
        }
        if (A[0] == 0) continue;
        u32 inv0 = modinv32(A[0], ell);
        ProjIdeal6D p;
        p.ell = ell;
        p.lg = id.lg;
        for (int k = 0; k < 5; k++) {
            p.s[k] = (u32)(((u64)(ell - A[k + 1]) * inv0) % ell);
        }
        out.push_back(p);
    }
    return out;
}

[[maybe_unused]] static std::vector<ProjIdeal6D_CUDA> project_ideals_6d_cuda(
    const std::vector<SieveIdeal6D> &src, const i64 V[6][6], size_t cap
) {
    std::vector<ProjIdeal6D_CUDA> out;
    out.reserve(std::min(src.size(), cap));
    for (const auto &id : src) {
        if (out.size() >= cap) break;
        u32 ell = id.ell;
        if (ell >= 65536u) continue;
        u64 w1 = id.wl, w2 = (w1 * w1) % ell, rz = id.rz;
        u32 A[6];
        for (int k = 0; k < 6; k++) {
            u64 av = (mod_pos_i64(V[k][0], ell) + mod_pos_i64(V[k][1], ell) * w1 + mod_pos_i64(V[k][2], ell) * w2) % ell;
            u64 bv = (mod_pos_i64(V[k][3], ell) + mod_pos_i64(V[k][4], ell) * w1 + mod_pos_i64(V[k][5], ell) * w2) % ell;
            A[k] = (u32)((av + bv * rz) % ell);
        }
        if (A[0] == 0) continue;
        u32 inv0 = modinv32(A[0], ell);
        ProjIdeal6D_CUDA p;
        p.ell = ell;
        p.lg = (u32)id.lg;
        for (int k = 0; k < 5; k++) {
            p.s[k] = (u32)(((u64)(ell - A[k + 1]) * inv0) % ell);
        }
        out.push_back(p);
    }
    return out;
}

extern "C" int mnt6_stage5b_search_u128(
    u8 q_side,
    u64 q_lo, u64 q_hi,
    u64 rq_a_lo, u64 rq_a_hi,
    u64 rq_z_lo, u64 rq_z_hi,
    double skew_b,
    u64 max_child_lo, u64 max_child_hi,
    int max_outside,
    int box_r,
    int n_threads,
    i64 a_out[3],
    i64 b_out[3],
    int *tested_out
) {
    init_sieve_ideals(32768);
    init_ecm_powers(10000);
    init_pb_1m();
    if (n_threads <= 0) n_threads = (int)std::max(1u, std::thread::hardware_concurrency());

    u128 q = ((u128)q_hi << 64) | q_lo;
    u128 w1 = (((u128)rq_a_hi << 64) | rq_a_lo) % q;
    u128 w2 = mod_mul(w1, w1, q);
    u128 r1 = (((u128)rq_z_hi << 64) | rq_z_lo) % q;
    u128 wr = mod_mul(w1, r1, q);
    u128 w2r = mod_mul(w2, r1, q);
    u128 max_child = ((u128)max_child_hi << 64) | max_child_lo;
    auto neg_q = [&](u128 v) -> i128 { return v ? (i128)(q - v) : 0; };

    alignas(64) i128 B[6][6] = {
        {(i128)q, 0, 0, 0, 0, 0},
        {neg_q(w1), 1, 0, 0, 0, 0},
        {neg_q(w2), 0, 1, 0, 0, 0},
        {neg_q(r1), 0, 0, 1, 0, 0},
        {neg_q(wr), 0, 0, 0, 1, 0},
        {neg_q(w2r), 0, 0, 0, 0, 1},
    };
    lll_6d_weighted(B, skew_b);

    i64 V[6][6];
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 6; j++) {
            if (B[i][j] > (i128)1000000000000LL || B[i][j] < (i128)-1000000000000LL) {
                *tested_out = 0;
                return 0;
            }
            V[i][j] = (i64)B[i][j];
        }
    }

    mpz_t tmp_ng, tmp_nf, q_mpz;
    mpz_inits(tmp_ng, tmp_nf, q_mpz, nullptr);
    u128_to_mpz(q_mpz, q);
    i64 sample_a[3], sample_b[3];
    for (int j = 0; j < 3; j++) {
        sample_a[j] = 8 * V[0][j] + V[1][j];
        sample_b[j] = 8 * V[0][3 + j] + V[1][3 + j];
    }
    eval_norms_deg1_gmp(sample_a, sample_b, tmp_ng, tmp_nf);
    int q_bits = bitlen128(q);
    int bits_g = (int)mpz_sizeinbase(tmp_ng, 2) - (q_side == 0 ? q_bits : 0);
    int bits_f = (int)mpz_sizeinbase(tmp_nf, 2) - (q_side == 1 ? q_bits : 0);
    mpz_clears(tmp_ng, tmp_nf, nullptr);

    int max_bits = std::max(32, bitlen128(std::min(max_child, q)));
    int thresh_g = std::max(0, bits_g - std::max(max_bits * 3, 130));
    int thresh_f = std::max(0, bits_f - std::max(max_bits * 3, 110));
    thresh_g = std::min(thresh_g, 42);
    thresh_f = std::min(thresh_f, 34);
    if (std::getenv("MNT6_DEBUG")) {
        std::fprintf(stderr, "[5b-diag] q_side=%d q_bits=%d bits_g=%d bits_f=%d thresh=(%d,%d) max_bits=%d V0=(%lld,%lld,%lld|%lld,%lld,%lld)\n",
                     (int)q_side, q_bits, bits_g, bits_f, thresh_g, thresh_f, max_bits,
                     (long long)V[0][0], (long long)V[0][1], (long long)V[0][2],
                     (long long)V[0][3], (long long)V[0][4], (long long)V[0][5]);
    }

#ifdef USE_CUDA
    if (mnt6_cuda_sieve6d_sq_available() == 1) {
        auto pg_cuda = project_ideals_6d_cuda(g_sieve_g, V, 6144);
        auto pf_cuda = project_ideals_6d_cuda(g_sieve_f, V, 4096);

        struct SliceSort { Slice4_CUDA s; int n2; };
        std::vector<SliceSort> s_list;
        int r2_lim = std::max(4, box_r - 1);
        int R2 = r2_lim * r2_lim + 4;
        for (int c5 = 0; c5 <= r2_lim; c5++)
        for (int c4 = -r2_lim; c4 <= r2_lim; c4++)
        for (int c3 = -r2_lim; c3 <= r2_lim; c3++)
        for (int c2 = -r2_lim; c2 <= r2_lim; c2++) {
            if (!((c5 > 0) || (c5 == 0 && c4 > 0) || (c5 == 0 && c4 == 0 && c3 > 0) || (c5 == 0 && c4 == 0 && c3 == 0 && c2 >= 0)))
                continue;
            int n2 = c2*c2 + c3*c3 + c4*c4 + c5*c5;
            if (n2 > R2) continue;
            s_list.push_back({{(int16_t)c2, (int16_t)c3, (int16_t)c4, (int16_t)c5}, n2});
        }
        std::sort(s_list.begin(), s_list.end(), [](const SliceSort &x, const SliceSort &y) {
            return x.n2 < y.n2;
        });
        if (s_list.size() > 24000) s_list.resize(24000);
        std::vector<Slice4_CUDA> slices(s_list.size());
        for (size_t i = 0; i < s_list.size(); i++) slices[i] = s_list[i].s;

        int H0 = std::min(256, std::max(64, box_r * 16));
        int H1 = std::max(16, box_r * 3);
        int max_out = 16384;
        i64 V_flat[36];
        for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) V_flat[i * 6 + j] = V[i][j];
        std::vector<i64> out_ab((size_t)max_out * 6);

        int n_gpu = mnt6_cuda_sieve6d_sq(
            V_flat,
            pg_cuda.data(), (int)pg_cuda.size(),
            pf_cuda.data(), (int)pf_cuda.size(),
            slices.data(), (int)slices.size(),
            H0, H1, thresh_g, thresh_f, max_out, out_ab.data()
        );
        if (n_gpu == 0 && (thresh_g > 0 || thresh_f > 0)) {
            n_gpu = mnt6_cuda_sieve6d_sq(
                V_flat,
                pg_cuda.data(), (int)pg_cuda.size(),
                pf_cuda.data(), (int)pf_cuda.size(),
                slices.data(), (int)slices.size(),
                H0, H1, std::max(0, thresh_g - 8), std::max(0, thresh_f - 6), max_out, out_ab.data()
            );
        }
        if (n_gpu >= 0) {
            const bool use_pb = (!g_tbl.loaded || g_tbl.n_known >= 1000000u);
            const int max_bits_g = std::max(32, max_bits);
            const int max_bits_f = std::max(31, max_bits);
            const int cof_gate = (max_bits > 36) ? std::min(254, max_bits * 4 + 12) : 136;

            struct CandSurv5B {
                i64 a[3], b[3];
                int max_norm_bits;
                std::unique_ptr<MpzBox> cof_g, cof_f;
                int fg_idx = -1;
            };
            std::vector<std::vector<CandSurv5B>> per_surv(n_threads);
            std::atomic<int> nxt_c{0};
            std::atomic<int> tested_cnt{0};

            auto pre_worker = [&](int tid) {
                constexpr int CHUNK = 256;
                BernsteinPool bpool;
                bpool.ensure(CHUNK);
                auto &loc = per_surv[tid];
                mpz_t ng, nf;
                mpz_inits(ng, nf, nullptr);
                std::vector<std::unique_ptr<MpzBox>> c_ng, c_nf;
                std::vector<int> c_idx, c_nbits;
                c_ng.reserve(CHUNK); c_nf.reserve(CHUNK); c_idx.reserve(CHUNK); c_nbits.reserve(CHUNK);

                while (true) {
                    int b0 = nxt_c.fetch_add(CHUNK, std::memory_order_relaxed);
                    if (b0 >= n_gpu) break;
                    int b1 = std::min(b0 + CHUNK, n_gpu);
                    c_ng.clear(); c_nf.clear(); c_idx.clear(); c_nbits.clear();

                    for (int i = b0; i < b1; i++) {
                        const i64 *ab = &out_ab[(size_t)i * 6];
                        if ((ab[0] == 0 && ab[1] == 0 && ab[2] == 0) || (ab[3] == 0 && ab[4] == 0 && ab[5] == 0)) continue;
                        eval_norms_deg1_gmp(ab, ab + 3, ng, nf);
                        tested_cnt.fetch_add(1, std::memory_order_relaxed);
                        if (q_side == 0) {
                            if (!mpz_divisible_p(ng, q_mpz)) continue;
                            mpz_divexact(ng, ng, q_mpz);
                            if (mpz_divisible_p(ng, q_mpz)) continue;
                        } else {
                            if (!mpz_divisible_p(nf, q_mpz)) continue;
                            mpz_divexact(nf, nf, q_mpz);
                            if (mpz_divisible_p(nf, q_mpz)) continue;
                        }
                        if (mpz_cmp_ui(ng, 1) < 0 || mpz_cmp_ui(nf, 1) < 0) continue;
                        int mnb = (int)std::max(mpz_sizeinbase(ng, 2), mpz_sizeinbase(nf, 2));
                        auto bg = std::make_unique<MpzBox>(); mpz_set(bg->z, ng);
                        auto bf = std::make_unique<MpzBox>(); mpz_set(bf->z, nf);
                        c_ng.push_back(std::move(bg));
                        c_nf.push_back(std::move(bf));
                        c_idx.push_back(i);
                        c_nbits.push_back(mnb);
                    }
                    if (c_idx.empty()) continue;
                    if (use_pb) {
                        bernstein_strip_mpz(c_nf, g_pb_f_1m, bpool);
                        bernstein_strip_mpz(c_ng, g_pb_g_1m, bpool);
                    }
                    for (size_t j = 0; j < c_idx.size(); j++) {
                        int bf_bits = (int)mpz_sizeinbase(c_nf[j]->z, 2);
                        int bg_bits = (int)mpz_sizeinbase(c_ng[j]->z, 2);
                        if (bf_bits > cof_gate || bg_bits > cof_gate) continue;
                        const i64 *ab = &out_ab[(size_t)c_idx[j] * 6];
                        CandSurv5B cs;
                        for (int k = 0; k < 3; k++) { cs.a[k] = ab[k]; cs.b[k] = ab[3 + k]; }
                        cs.max_norm_bits = c_nbits[j];
                        cs.cof_g = std::move(c_ng[j]);
                        cs.cof_f = std::move(c_nf[j]);
                        loc.push_back(std::move(cs));
                    }
                }
                mpz_clears(ng, nf, nullptr);
            };
            std::vector<std::thread> pths;
            for (int t = 0; t < n_threads; t++) pths.emplace_back(pre_worker, t);
            for (auto &th : pths) th.join();

            std::vector<CandSurv5B> survs;
            for (auto &v : per_surv) {
                for (auto &s : v) survs.push_back(std::move(s));
            }
            if (!survs.empty()) {
                std::vector<CofTask> tasks;
                tasks.reserve(survs.size() * 2);
                std::vector<int> g_task(survs.size(), -1), f_task(survs.size(), -1);
                for (size_t i = 0; i < survs.size(); i++) {
                    if (mpz_cmp_ui(survs[i].cof_g->z, 1) > 0) {
                        g_task[i] = (int)tasks.size();
                        CofTask tg;
                        tg.max_bits = max_bits_g;
                        tg.stk.push_back(std::move(survs[i].cof_g));
                        tasks.push_back(std::move(tg));
                    }
                    if (mpz_cmp_ui(survs[i].cof_f->z, 1) > 0) {
                        f_task[i] = (int)tasks.size();
                        CofTask tf;
                        tf.max_bits = max_bits_f;
                        tf.stk.push_back(std::move(survs[i].cof_f));
                        tasks.push_back(std::move(tf));
                    }
                }
                cuda_factor_cofactors(tasks, n_threads, false);

                struct Ranked5B {
                    int n_out;
                    u128 max_out_p;
                    int max_norm_bits;
                    size_t surv_i;
                };
                std::vector<Ranked5B> ranked;
                for (size_t i = 0; i < survs.size(); i++) {
                    if (g_task[i] >= 0 && !tasks[g_task[i]].alive) continue;
                    if (f_task[i] >= 0 && !tasks[f_task[i]].alive) continue;
                    const std::vector<u128> empty_p;
                    const auto &pg_primes = (g_task[i] >= 0) ? tasks[g_task[i]].primes : empty_p;
                    const auto &pf_primes = (f_task[i] >= 0) ? tasks[f_task[i]].primes : empty_p;

                    // Early pre-screen using g_known_ell before Cantor-Zassenhaus + tbl_lookup_canon
                    if (g_tbl.loaded) {
                        int min_miss = 0;
                        auto prescreen = [&](u8 side, const std::vector<u128> &ps) {
                            u128 tbl_lim = (side == 0) ? 3037000000ULL : 2147483647ULL;
                            for (u128 ell : ps) {
                                if (ell == 2 || ell == 7 || (side == 1 && ell == 17)) continue;
                                u64 r7 = (u64)(ell % 7);
                                if (r7 != 1 && r7 != 6) continue;
                                if (side == 0 && ell <= (u128)M_PARAM && (M_PARAM % (u64)ell == 0)) continue;
                                if (side == q_side && ell == q) continue;
                                if (ell > tbl_lim || known_ell_count(side, (u64)ell) == 0) {
                                    if (!added_ell_contains(side, (u64)ell)) min_miss++;
                                }
                            }
                        };
                        prescreen(0, pg_primes);
                        prescreen(1, pf_primes);
                        if (min_miss > max_outside) continue;
                    }

                    int n_out = 0;
                    u128 max_op = 0;
                    if (!eval_side_table_membership(0, survs[i].a, survs[i].b, pg_primes, q, q_side, max_child, n_out, max_op, max_outside)) continue;
                    if (!eval_side_table_membership(1, survs[i].a, survs[i].b, pf_primes, q, q_side, max_child, n_out, max_op, max_outside)) continue;
                    ranked.push_back({n_out, max_op, survs[i].max_norm_bits, i});
                }
                if (!ranked.empty()) {
                    std::sort(ranked.begin(), ranked.end(), [](const Ranked5B &x, const Ranked5B &y) {
                        if (x.n_out != y.n_out) return x.n_out < y.n_out;
                        if (x.max_out_p != y.max_out_p) return x.max_out_p < y.max_out_p;
                        return x.max_norm_bits < y.max_norm_bits;
                    });
                    const auto &best = survs[ranked[0].surv_i];
                    for (int j = 0; j < 3; j++) { a_out[j] = best.a[j]; b_out[j] = best.b[j]; }
                    *tested_out = tested_cnt.load();
                    mpz_clear(q_mpz);
                    return 1;
                }
            }
            *tested_out = tested_cnt.load();
            mpz_clear(q_mpz);
            return 0;
        }
    }
#endif

    // CPU fallback path (filters projected ideals to ell <= 16384 for fast line-sieving)
    std::vector<SieveIdeal6D> sg_cpu, sf_cpu;
    for (const auto &id : g_sieve_g) if (id.ell <= 16384u) sg_cpu.push_back(id);
    for (const auto &id : g_sieve_f) if (id.ell <= 16384u) sf_cpu.push_back(id);
    auto pg_proj = project_ideals_6d(sg_cpu, V);
    auto pf_proj = project_ideals_6d(sf_cpu, V);

    static constexpr int H0 = 32;
    static constexpr int L0 = 2 * H0;

    struct Outer5 { int c[5]; int norm2; };
    std::vector<Outer5> outers;
    int r1_lim = std::max(box_r, 6);
    int r2_lim = std::max(box_r - 2, 3);
    for (int c1 = -r1_lim; c1 <= r1_lim; c1++)
    for (int c2 = -r2_lim; c2 <= r2_lim; c2++)
    for (int c3 = -r2_lim; c3 <= r2_lim; c3++)
    for (int c4 = -r2_lim; c4 <= r2_lim; c4++)
    for (int c5 = 0; c5 <= r2_lim; c5++) {
        int n2 = c1*c1 + c2*c2 + c3*c3 + c4*c4 + c5*c5;
        if (n2 > r1_lim * r1_lim + 12) continue;
        outers.push_back({{c1, c2, c3, c4, c5}, n2});
    }
    std::sort(outers.begin(), outers.end(), [](const Outer5 &x, const Outer5 &y) {
        return x.norm2 < y.norm2;
    });

    std::atomic<bool> found{false};
    std::atomic<size_t> next_idx{0};
    std::atomic<int> survivors_tested{0};
    std::mutex out_mtx;
    i64 best_a[3] = {0}, best_b[3] = {0};

    auto worker = [&]() {
        std::vector<u8> sg(L0), sf(L0);
        mpz_t ng, nf;
        mpz_inits(ng, nf, nullptr);
        std::vector<u128> pg, pf;
        pg.reserve(32); pf.reserve(32);

        while (!found.load(std::memory_order_relaxed)) {
            size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= outers.size()) break;
            const Outer5 &o = outers[idx];

            std::memset(sg.data(), 0, L0);
            std::memset(sf.data(), 0, L0);

            for (const auto &id : pg_proj) {
                u32 ell = id.ell;
                i64 r = 0;
                for (int k = 0; k < 5; k++) r += (i64)o.c[k] * (i64)id.s[k];
                u32 start = mod_pos_i64(r + H0, ell);
                u8 lg = id.lg;
                for (u32 pos = start; pos < (u32)L0; pos += ell) sg[pos] += lg;
            }
            for (const auto &id : pf_proj) {
                u32 ell = id.ell;
                i64 r = 0;
                for (int k = 0; k < 5; k++) r += (i64)o.c[k] * (i64)id.s[k];
                u32 start = mod_pos_i64(r + H0, ell);
                u8 lg = id.lg;
                for (u32 pos = start; pos < (u32)L0; pos += ell) sf[pos] += lg;
            }

            i64 base[6] = {0, 0, 0, 0, 0, 0};
            for (int k = 0; k < 5; k++)
                for (int j = 0; j < 6; j++)
                    base[j] += (i64)o.c[k] * V[k + 1][j];

            for (int pos = 0; pos < L0 && !found.load(std::memory_order_relaxed); pos++) {
                if (sg[pos] < thresh_g || sf[pos] < thresh_f) continue;
                int c0 = pos - H0;
                if (o.norm2 == 0 && c0 <= 0) continue;
                i64 a[3], b[3];
                for (int j = 0; j < 3; j++) {
                    a[j] = base[j] + (i64)c0 * V[0][j];
                    b[j] = base[3 + j] + (i64)c0 * V[0][3 + j];
                }
                if ((b[0] == 0 && b[1] == 0 && b[2] == 0) || (a[0] == 0 && a[1] == 0 && a[2] == 0)) continue;
                survivors_tested.fetch_add(1, std::memory_order_relaxed);

                eval_norms_deg1_gmp(a, b, ng, nf);
                if (q_side == 0) {
                    if (!mpz_divisible_p(ng, q_mpz)) continue;
                    mpz_divexact(ng, ng, q_mpz);
                    if (mpz_divisible_p(ng, q_mpz)) continue;
                } else {
                    if (!mpz_divisible_p(nf, q_mpz)) continue;
                    mpz_divexact(nf, nf, q_mpz);
                    if (mpz_divisible_p(nf, q_mpz)) continue;
                }

                bool f_first = mpz_sizeinbase(nf, 2) <= mpz_sizeinbase(ng, 2);
                int n_out = 0;
                u128 max_op = 0;
                int ecm_c = (max_bits > 34) ? 3 : 1;
                const int max_bits_g = std::max(32, max_bits);
                const int max_bits_f = std::max(31, max_bits);
                if (f_first) {
                    if (!check_smooth_gmp(nf, max_bits_f, 3000, pf, 0, ecm_c)) continue;
                    if (!eval_side_table_membership(1, a, b, pf, q, q_side, max_child, n_out, max_op, max_outside)) continue;
                    if (!check_smooth_gmp(ng, max_bits_g, 3000, pg, 0, ecm_c)) continue;
                    if (!eval_side_table_membership(0, a, b, pg, q, q_side, max_child, n_out, max_op, max_outside)) continue;
                } else {
                    if (!check_smooth_gmp(ng, max_bits_g, 3000, pg, 0, ecm_c)) continue;
                    if (!eval_side_table_membership(0, a, b, pg, q, q_side, max_child, n_out, max_op, max_outside)) continue;
                    if (!check_smooth_gmp(nf, max_bits_f, 3000, pf, 0, ecm_c)) continue;
                    if (!eval_side_table_membership(1, a, b, pf, q, q_side, max_child, n_out, max_op, max_outside)) continue;
                }
                std::lock_guard<std::mutex> lk(out_mtx);
                if (!found.load()) {
                    for (int j = 0; j < 3; j++) { best_a[j] = a[j]; best_b[j] = b[j]; }
                    found.store(true);
                }
                break;
            }
        }
        mpz_clears(ng, nf, nullptr);
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; t++) ths.emplace_back(worker);
    for (auto &th : ths) th.join();
    mpz_clear(q_mpz);

    *tested_out = survivors_tested.load();
    if (found.load()) {
        for (int j = 0; j < 3; j++) { a_out[j] = best_a[j]; b_out[j] = best_b[j]; }
        return 1;
    }
    return 0;
}

extern "C" int mnt6_stage5b_search(
    u8 q_side, u64 q, u64 rq_a, u64 rq_z,
    double skew_b, u64 max_child, int max_outside, int box_r, int n_threads,
    i64 a_out[3], i64 b_out[3], int *tested_out
) {
    return mnt6_stage5b_search_u128(
        q_side, q, 0, rq_a, 0, rq_z, 0,
        skew_b, max_child, 0, max_outside, box_r, n_threads,
        a_out, b_out, tested_out
    );
}
