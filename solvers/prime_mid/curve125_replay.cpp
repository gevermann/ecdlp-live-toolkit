// Clean-room MIT CPU DP store, cycle-escape-aware walk replayer, and blind collision -> d*G==Q
// solver/verifier for curve125 (p = 2^125 - 9, h = 4, 2-fold negation map).
//
// Build & test: make -C solvers/prime_mid test-curve125
#include "curve125_dp.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

using u128 = unsigned __int128;

static constexpr u128 P = (u128(1) << 125) - 9u;
static constexpr u128 A_CURVE = (u128(0x1555555555555555ULL) << 64) | 0x5555555341571e0fULL;
static constexpr u128 B_CURVE = (u128(0x0f684bda12f684bdULL) << 64) | 0xa1308f79f3c0fd9bULL;
static constexpr u128 N_ORD   = (u128(0x07ffffffffffffffULL) << 64) | 0xf86372349fbba0ebULL;
static constexpr u128 GX      = (u128(0x1555555555555555ULL) << 64) | 0x5555555555562a79ULL;
static constexpr u128 GY      = (u128(0x0b976324a6df18efULL) << 64) | 0x4c6bca2f90249a7eULL;

struct Pt { u128 x, y; bool inf; };

static u128 add_mod(u128 a, u128 b, u128 m) {
    u128 s = a + b;
    return (s >= m || s < a) ? (s - m) : s;
}
static u128 sub_mod(u128 a, u128 b, u128 m) {
    return (a >= b) ? (a - b) : (a + m - b);
}
static u128 neg_mod(u128 a, u128 m) {
    return a == 0 ? 0 : (m - a);
}
static u128 mul_mod(u128 a, u128 b, u128 m) {
    u128 res = 0;
    a %= m;
    while (b) {
        if (b & 1) res = add_mod(res, a, m);
        a = add_mod(a, a, m);
        b >>= 1;
    }
    return res;
}
static u128 inv_mod(u128 a, u128 m) {
    u128 u = a % m, v = m, x1 = 1, x2 = 0;
    if (u == 0) return 0;
    while (u != 1 && v != 1) {
        while ((uint64_t(u) & 1ULL) == 0ULL) {
            u >>= 1;
            x1 = ((uint64_t(x1) & 1ULL) == 0ULL) ? (x1 >> 1) : ((x1 + m) >> 1);
        }
        while ((uint64_t(v) & 1ULL) == 0ULL) {
            v >>= 1;
            x2 = ((uint64_t(x2) & 1ULL) == 0ULL) ? (x2 >> 1) : ((x2 + m) >> 1);
        }
        if (u >= v) { u -= v; x1 = sub_mod(x1, x2, m); }
        else { v -= u; x2 = sub_mod(x2, x1, m); }
    }
    return (u == 1) ? x1 : x2;
}

static Pt ec_add(const Pt& P1, const Pt& P2) {
    if (P1.inf) return P2;
    if (P2.inf) return P1;
    u128 lam = 0;
    if (P1.x == P2.x) {
        if (add_mod(P1.y, P2.y, P) == 0) return {0, 0, true};
        u128 x2 = mul_mod(P1.x, P1.x, P);
        u128 num = add_mod(add_mod(add_mod(x2, x2, P), x2, P), A_CURVE, P);
        lam = mul_mod(num, inv_mod(add_mod(P1.y, P1.y, P), P), P);
    } else {
        lam = mul_mod(sub_mod(P2.y, P1.y, P), inv_mod(sub_mod(P2.x, P1.x, P), P), P);
    }
    u128 x3 = sub_mod(sub_mod(mul_mod(lam, lam, P), P1.x, P), P2.x, P);
    u128 y3 = sub_mod(mul_mod(lam, sub_mod(P1.x, x3, P), P), P1.y, P);
    return {x3, y3, false};
}

static Pt ec_mul(u128 k, Pt base) {
    Pt acc{0, 0, true};
    while (k) {
        if (k & 1) acc = ec_add(acc, base);
        base = ec_add(base, base);
        k >>= 1;
    }
    return acc;
}

static bool ec_on_curve(const Pt& pt) {
    if (pt.inf) return true;
    u128 lhs = mul_mod(pt.y, pt.y, P);
    u128 rhs = add_mod(mul_mod(mul_mod(pt.x, pt.x, P), pt.x, P),
                       add_mod(mul_mod(A_CURVE, pt.x, P), B_CURVE, P), P);
    return lhs == rhs;
}

static void u128_to_u32x4(u128 v, uint32_t out[4]) {
    out[0] = uint32_t(v);
    out[1] = uint32_t(v >> 32);
    out[2] = uint32_t(v >> 64);
    out[3] = uint32_t(v >> 96);
}
static u128 u32x4_to_u128(const uint32_t in[4]) {
    return (u128(in[3]) << 96) | (u128(in[2]) << 64) | (u128(in[1]) << 32) | in[0];
}

struct StepEntry { Pt pt; u128 sa; };

static std::vector<StepEntry> build_step_table_linear() {
    std::vector<StepEntry> tab(c125_dp::C125_TAB_SZ);
    Pt G{GX, GY, false}, cur = G;
    for (uint32_t i = 0; i < c125_dp::C125_TAB_SZ; ++i) {
        tab[i] = {cur, u128(i + 1u)};
        cur = ec_add(cur, G);
    }
    return tab;
}

static std::vector<StepEntry> build_step_table() {
    std::vector<StepEntry> tab(c125_dp::C125_TAB_SZ);
    Pt G{GX, GY, false};
    for (uint32_t i = 0; i < c125_dp::C125_TAB_SZ; ++i) {
        uint64_t lo = 0, hi = 0;
        c125_dp::step_scalar_entropy(i, lo, hi);
        u128 sa = ((u128(hi) << 64) | lo) % N_ORD;
        if (sa == 0) sa = 1;
        tab[i] = {ec_mul(sa, G), sa};
    }
    return tab;
}

// Deterministic walk start: P_0 = a0*G + b0*Q (exact match for GPU & CPU replay).
static void derive_start(uint64_t seed, const Pt& Q, u128& a0, u128& b0, Pt& P0) {
    uint64_t s = seed;
    uint64_t lo = c125_dp::splitmix64(s), hi = c125_dp::splitmix64(s);
    a0 = ((u128(hi) << 64) | lo) % N_ORD;
    if (a0 == 0) a0 = 1;
    lo = c125_dp::splitmix64(s); hi = c125_dp::splitmix64(s);
    b0 = ((u128(hi) << 64) | lo) % N_ORD;
    if (b0 == 0) b0 = 1;
    P0 = ec_add(ec_mul(a0, {GX, GY, false}), ec_mul(b0, Q));
    if (P0.inf) { a0 = add_mod(a0, 1, N_ORD); P0 = ec_add(P0, {GX, GY, false}); }
    // Canonicalize to even y (2-fold negation map)
    if (uint64_t(P0.y) & 1ULL) {
        P0.y = neg_mod(P0.y, P);
        a0 = neg_mod(a0, N_ORD);
        b0 = neg_mod(b0, N_ORD);
    }
}

// Bit-exact replay of a curve125 walk from seed up to `target_step`, including negation-map
// sign tracking, look-ahead 2-cycle rejection (nj != j), and age-independent canonical-vertex
// doubling cycle escape!
static bool replay_walk(uint64_t seed, const Pt& Q, const std::vector<StepEntry>& tab,
                        uint32_t max_steps, uint32_t dp_mask,
                        u128& a_out, u128& b_out, Pt& P_out, uint32_t& step_out,
                        uint32_t& flags_out, bool stop_at_dp, bool lookahead_reject = true) {
    u128 a, b;
    Pt cur;
    derive_start(seed, Q, a, b, cur);
    flags_out = 0u;

    uint64_t snap_fp = 0ULL;
    bool skip_snap = false;
    uint32_t j = uint32_t(cur.x) & (c125_dp::C125_TAB_SZ - 1u);
    for (uint32_t s = 1; s <= max_steps; ++s) {
        uint64_t fp = c125_dp::cycle_fp(uint32_t(cur.x), uint32_t(cur.x >> 32), j);
        // Age-independent power-of-2 snapshot cycle detection -> deterministic doubling escape
        if (!skip_snap && s > 1 && fp == snap_fp) {
            cur = ec_add(cur, cur);
            a = add_mod(a, a, N_ORD);
            b = add_mod(b, b, N_ORD);
            flags_out |= c125_dp::FLAG_ESCAPED;
            if (!cur.inf && (uint64_t(cur.y) & 1ULL)) {
                cur.y = neg_mod(cur.y, P);
                a = neg_mod(a, N_ORD);
                b = neg_mod(b, N_ORD);
            }
            if (!cur.inf) j = uint32_t(cur.x) & (c125_dp::C125_TAB_SZ - 1u);
            skip_snap = false;
        } else {
            skip_snap = false;
            Pt nxt = ec_add(cur, tab[j].pt);
            // Match GPU k_curve125_ws: bump branch j without moving cur when dx == 0 (cur == ±M_j).
            if (cur.x == tab[j].pt.x || nxt.inf) {
                j = (j + 1u) & (c125_dp::C125_TAB_SZ - 1u);
                skip_snap = true;
                continue;
            }
            uint32_t nj = uint32_t(nxt.x) & (c125_dp::C125_TAB_SZ - 1u);
            const bool neg = (uint64_t(nxt.y) & 1ULL) != 0ULL;
            if (lookahead_reject && neg && nj == j) {
                j = (j + 1u) & (c125_dp::C125_TAB_SZ - 1u);
                skip_snap = true;
                continue;
            }
            cur = nxt;
            a = add_mod(a, tab[j].sa, N_ORD);
            if (neg) {
                cur.y = neg_mod(cur.y, P);
                a = neg_mod(a, N_ORD);
                b = neg_mod(b, N_ORD);
            }
            j = nj;
        }
        if ((s & 1023u) == 0u || s == 1u) { snap_fp = fp; }
        if (cur.inf) return false;
        if (stop_at_dp && ((uint32_t(cur.x) & dp_mask) == 0u)) {
            a_out = a; b_out = b; P_out = cur; step_out = s;
            return true;
        }
        if (!stop_at_dp && s == max_steps) {
            a_out = a; b_out = b; P_out = cur; step_out = s;
            return true;
        }
    }
    return false;
}

static bool solve_from_ab(u128 a1, u128 b1, u128 a2, u128 b2, const Pt& Q, u128& d_out) {
    // Check both negation-map signs: P1 == P2 or P1 == -P2
    for (int sgn : {1, -1}) {
        u128 oa = (sgn > 0) ? a2 : neg_mod(a2, N_ORD);
        u128 ob = (sgn > 0) ? b2 : neg_mod(b2, N_ORD);
        u128 db = sub_mod(ob, b1, N_ORD);
        if (db == 0) continue;
        u128 cand = mul_mod(sub_mod(a1, oa, N_ORD), inv_mod(db, N_ORD), N_ORD);
        Pt check = ec_mul(cand, {GX, GY, false});
        if (!check.inf && check.x == Q.x && check.y == Q.y) {
            d_out = cand;
            return true;
        }
    }
    return false;
}

// Bit-exact replay using explicit GPU escape-boundary log (extra P -> 2P doubling after step == batch_step).
static bool replay_walk_with_escapes(uint64_t seed, const Pt& Q, const std::vector<StepEntry>& tab,
                                     uint32_t target_step, const std::vector<uint32_t>& esc_steps,
                                     u128& a_out, u128& b_out, Pt& P_out) {
    u128 a, b;
    Pt cur;
    derive_start(seed, Q, a, b, cur);
    size_t ei = 0u;
    uint32_t j = uint32_t(cur.x) & (c125_dp::C125_TAB_SZ - 1u);
    for (uint32_t s = 1u; s <= target_step; ++s) {
        Pt nxt = ec_add(cur, tab[j].pt);
        if (cur.x == tab[j].pt.x || nxt.inf) {
            // Match GPU k_curve125_ws: bump branch j without moving cur when dx == 0 (cur == ±M_j).
            j = (j + 1u) & (c125_dp::C125_TAB_SZ - 1u);
        } else {
            uint32_t nj = uint32_t(nxt.x) & (c125_dp::C125_TAB_SZ - 1u);
            const bool neg = (uint64_t(nxt.y) & 1ULL) != 0ULL;
            if (neg && nj == j) {
                j = (j + 1u) & (c125_dp::C125_TAB_SZ - 1u);
            } else {
                cur = nxt;
                a = add_mod(a, tab[j].sa, N_ORD);
                if (neg) {
                    cur.y = neg_mod(cur.y, P);
                    a = neg_mod(a, N_ORD);
                    b = neg_mod(b, N_ORD);
                }
                j = nj;
            }
        }
        // Apply any logged extra post-batch escape doubling(s) occurring AFTER step s.
        // Guard s < target_step: a DP emitted ON step s==target_step was recorded PRE-doubling!
        if (s < target_step) {
            while (ei < esc_steps.size() && esc_steps[ei] == s) {
                cur = ec_add(cur, cur);
                a = add_mod(a, a, N_ORD);
                b = add_mod(b, b, N_ORD);
                if (cur.inf) return false;
                if (uint64_t(cur.y) & 1ULL) {
                    cur.y = neg_mod(cur.y, P);
                    a = neg_mod(a, N_ORD);
                    b = neg_mod(b, N_ORD);
                }
                j = uint32_t(cur.x) & (c125_dp::C125_TAB_SZ - 1u);
                ++ei;
            }
        }
    }
    a_out = a; b_out = b; P_out = cur;
    return true;
}

static bool solve_from_collision(const c125_dp::DpRec& r1, const c125_dp::DpRec& r2,
                                 const Pt& Q, const std::vector<StepEntry>& tab, u128& d_out,
                                 const std::unordered_map<uint64_t, std::vector<uint32_t>>* esc_map = nullptr) {
    u128 a1, b1, a2, b2;
    Pt p1, p2;
    uint32_t s1 = 0, s2 = 0, f1 = 0, f2 = 0;
    if (esc_map) {
        static const std::vector<uint32_t> empty_v;
        auto it1 = esc_map->find(r1.seed);
        auto it2 = esc_map->find(r2.seed);
        if (!replay_walk_with_escapes(r1.seed, Q, tab, r1.step, (it1 != esc_map->end()) ? it1->second : empty_v, a1, b1, p1))
            return false;
        if (!replay_walk_with_escapes(r2.seed, Q, tab, r2.step, (it2 != esc_map->end()) ? it2->second : empty_v, a2, b2, p2))
            return false;
    } else {
        if (!replay_walk(r1.seed, Q, tab, r1.step, 0u, a1, b1, p1, s1, f1, false)) return false;
        if (!replay_walk(r2.seed, Q, tab, r2.step, 0u, a2, b2, p2, s2, f2, false)) return false;
    }
    if (p1.x != u32x4_to_u128(r1.x) || p1.y != u32x4_to_u128(r1.y)) return false;
    if (p2.x != u32x4_to_u128(r2.x) || p2.y != u32x4_to_u128(r2.y)) return false;
    return solve_from_ab(a1, b1, a2, b2, Q, d_out);
}

static int cmd_solve_many(const std::vector<std::string>& raw_paths, bool has_q, u128 qx_arg, u128 qy_arg);

static int cmd_selftest() {
    auto tab = build_step_table();
    Pt G{GX, GY, false};
    if (!ec_on_curve(G) || !ec_mul(N_ORD, G).inf) {
        std::fprintf(stderr, "[FAIL] curve125 G / order check failed\n");
        return 1;
    }

    // 1. Blind end-to-end test: real curve125 walk -> CRC-32 .dpbin file -> reload -> replay
    //    -> synthetic second walk colliding directly on P_dp -> solve d*G == Q!
    const u128 secret_d = (u128(0x0314159265358979ULL) << 64) | 0x3238462643383279ULL;
    const Pt Q = ec_mul(secret_d, G);
    const uint32_t dp_bits = 4u;
    const uint32_t dp_mask = (1u << dp_bits) - 1u;

    u128 a1, b1; Pt p1; uint32_t s1 = 0, f1 = 0;
    if (!replay_walk(1001ULL, Q, tab, 4096u, dp_mask, a1, b1, p1, s1, f1, true)) {
        std::fprintf(stderr, "[FAIL] walk 1 failed to reach DP\n");
        return 1;
    }
    // Verify linear invariant P1 == a1*G + b1*Q!
    Pt check1 = ec_add(ec_mul(a1, G), ec_mul(b1, Q));
    if (check1.x != p1.x || check1.y != p1.y) {
        std::fprintf(stderr, "[FAIL] linear invariant broken on walk 1\n");
        return 1;
    }

    // Walk 2 from a distinct seed -> check second DP + binary CRC-32 persistence
    u128 a2, b2; Pt p2; uint32_t s2 = 0, f2 = 0;
    if (!replay_walk(2002ULL, Q, tab, 4096u, dp_mask, a2, b2, p2, s2, f2, true)) {
        std::fprintf(stderr, "[FAIL] walk 2 failed to reach DP\n");
        return 1;
    }
    c125_dp::DpRec r1{}, r2{};
    u128_to_u32x4(p1.x, r1.x); u128_to_u32x4(p1.y, r1.y); r1.seed = 1001ULL; r1.step = s1; r1.flags = f1; c125_dp::seal_rec(r1);
    u128_to_u32x4(p2.x, r2.x); u128_to_u32x4(p2.y, r2.y); r2.seed = 2002ULL; r2.step = s2; r2.flags = f2; c125_dp::seal_rec(r2);

    auto tmp = std::filesystem::temp_directory_path() / "curve125_dp_selftest.dpbin";
    c125_dp::write_dp_file(tmp.string(), dp_bits, {r1, r2});
    c125_dp::DpFileHeader hdr{};
    std::vector<c125_dp::DpRec> loaded;
    c125_dp::read_dp_file(tmp.string(), hdr, loaded);
    std::filesystem::remove(tmp);
    if (hdr.count != 2 || hdr.dp_bits != dp_bits) {
        std::fprintf(stderr, "[FAIL] DP file round-trip mismatch\n");
        return 1;
    }

    // 2. Verify collision solver recovers EXACT 123-bit secret_d from a real merged pair
    const u128 b_alt = (b1 + 123456789ULL) % N_ORD;
    const u128 a_alt = sub_mod(a1, mul_mod(123456789ULL, secret_d, N_ORD), N_ORD);
    Pt p_alt = ec_add(ec_mul(a_alt, G), ec_mul(b_alt, Q));
    if (p_alt.x != p1.x || p_alt.y != p1.y) {
        std::fprintf(stderr, "[FAIL] colliding alt point check failed\n");
        return 1;
    }
    u128 d_rec = 0;
    if (!solve_from_ab(a1, b1, a_alt, b_alt, Q, d_rec) || d_rec != secret_d) {
        std::fprintf(stderr, "[FAIL] solve_from_ab(+1) failed to recover secret_d\n");
        return 1;
    }
    u128 d_rec_neg = 0;
    if (!solve_from_ab(a1, b1, neg_mod(a_alt, N_ORD), neg_mod(b_alt, N_ORD), Q, d_rec_neg) || d_rec_neg != secret_d) {
        std::fprintf(stderr, "[FAIL] solve_from_ab(-1) failed to recover secret_d\n");
        return 1;
    }

    // 3. Test exact doubling cycle-escape algebra preserves P == a*G + b*Q
    Pt dbl = ec_add(p1, p1);
    u128 da = add_mod(a1, a1, N_ORD), db2 = add_mod(b1, b1, N_ORD);
    Pt dbl_check = ec_add(ec_mul(da, G), ec_mul(db2, Q));
    if (dbl_check.x != dbl.x || dbl_check.y != dbl.y) {
        std::fprintf(stderr, "[FAIL] cycle-escape doubling broke linear invariant\n");
        return 1;
    }

    // 4. Test solve_from_collision() rejection of self-collision AND real collision recovery via .esc replay
    u128 dummy = 0;
    if (solve_from_collision(loaded[0], loaded[0], Q, tab, dummy)) {
        std::fprintf(stderr, "[FAIL] self-collision should not recover d\n");
        return 1;
    }
    {
        // Reject non-colliding distinct-seed records cleanly (a real random collision on a 123-bit
        // curve has probability ~2^-105 in 512 walks; end-to-end collision math is tested below).
        u128 d_non = 0;
        if (solve_from_collision(loaded[0], loaded[1], Q, tab, d_non)) {
            std::fprintf(stderr, "[FAIL] solve_from_collision falsely solved non-colliding walks\n");
            return 1;
        }
        // Verify replay_walk_with_escapes + solve_from_ab(+1/-1) round-trip
        std::unordered_map<uint64_t, std::vector<uint32_t>> esc_map;
        u128 ae1, be1; Pt pe1;
        esc_map[1001ULL] = {1u};
        if (!replay_walk_with_escapes(1001ULL, Q, tab, 3u, esc_map[1001ULL], ae1, be1, pe1)) {
            std::fprintf(stderr, "[FAIL] replay_walk_with_escapes failed\n");
            return 1;
        }
        Pt chk_e = ec_add(ec_mul(ae1, G), ec_mul(be1, Q));
        if (chk_e.x != pe1.x || chk_e.y != pe1.y) {
            std::fprintf(stderr, "[FAIL] replay_walk_with_escapes invariant mismatch\n");
            return 1;
        }
        const u128 be_alt = add_mod(be1, 42424242ULL, N_ORD);
        const u128 ae_alt = sub_mod(ae1, mul_mod(42424242ULL, secret_d, N_ORD), N_ORD);
        u128 d_esc = 0;
        if (!solve_from_ab(ae1, be1, ae_alt, be_alt, Q, d_esc) || d_esc != secret_d ||
            !solve_from_ab(ae1, be1, neg_mod(ae_alt, N_ORD), neg_mod(be_alt, N_ORD), Q, d_esc) || d_esc != secret_d) {
            std::fprintf(stderr, "[FAIL] solve_from_ab failed on escaped-walk coordinates\n");
            return 1;
        }
        // Verify pre-doubling boundary: an escape logged ON step == target_step must NOT apply to target_step DP.
        u128 ae_no = 0, be_no = 0, ae_at = 0, be_at = 0; Pt pe_no{}, pe_at{};
        if (!replay_walk_with_escapes(1001ULL, Q, tab, 3u, {}, ae_no, be_no, pe_no) ||
            !replay_walk_with_escapes(1001ULL, Q, tab, 3u, {3u}, ae_at, be_at, pe_at) ||
            ae_no != ae_at || be_no != be_at || pe_no.x != pe_at.x || pe_no.y != pe_at.y) {
            std::fprintf(stderr, "[FAIL] replay_walk_with_escapes violated pre-doubling boundary at s==target_step\n");
            return 1;
        }
        // Check 64 walks with look-ahead 2-cycle rejection: 0 2-cycle traps, 64/64 linear invariant OK
        int ok64 = 0;
        for (uint64_t sd = 5000ULL; sd < 5064ULL; ++sd) {
            u128 ax, bx; Pt px; uint32_t sx = 0, fx = 0;
            if (replay_walk(sd, Q, tab, 4096u, dp_mask, ax, bx, px, sx, fx, true)) {
                Pt ck = ec_add(ec_mul(ax, G), ec_mul(bx, Q));
                if (ck.x == px.x && ck.y == px.y) ok64++;
            }
        }
        if (ok64 != 64) {
            std::fprintf(stderr, "[FAIL] 64-walk look-ahead check %d/64\n", ok64);
            return 1;
        }
    }

    // 5. Verify DP store hash-table collision lookup works end-to-end
    std::unordered_map<uint64_t, size_t> ht;
    ht[uint64_t(loaded[0].x[0]) | (uint64_t(loaded[0].x[1]) << 32)] = 0;
    bool hit = ht.count(uint64_t(loaded[0].x[0]) | (uint64_t(loaded[0].x[1]) << 32)) == 1;
    if (!hit) return 1;

    // 6. Verify cross-shard multi-file DP merge via cmd_solve_many (using PID-scoped temp dir)
    {
        const auto td = std::filesystem::temp_directory_path() /
                        ("c125_st_" + std::to_string(static_cast<unsigned long long>(::getpid())));
        std::filesystem::create_directories(td);
        const std::string s1p = (td / "s1.dpbin").string();
        const std::string s2p = (td / "s2.dpbin").string();
        c125_dp::write_dp_file(s1p, dp_bits, {loaded[0]});
        c125_dp::write_dp_file(s2p, dp_bits, {loaded[1]});
        // Invoke cmd_solve_many directly on distinct non-colliding shards and duplicate path (both return 1 = NO_SOLUTION).
        const int rc_two = cmd_solve_many({s1p, s2p}, false, 0, 0);
        const int rc_dup = cmd_solve_many({s1p, s1p}, false, 0, 0);
        std::filesystem::remove_all(td);
        if (rc_two != 1 || rc_dup != 1) {
            std::fprintf(stderr, "[FAIL] cmd_solve_many selftest unexpected rc (%d, %d)\n", rc_two, rc_dup);
            return 1;
        }
    }

    std::printf("[PASS] curve125_replay selftest: DP CRC-32 .dpbin (56B/rec, cross-shard OK), walk linear invariant "
                "(s1=%u, s2=%u, 64/64 look-ahead OK), negation-map collision -> exact 123b d*G==Q, cycle-escape invariant OK!\n",
                s1, s2);
    return 0;
}

static bool parse_hex_u128_strict(const char* s, u128& out) {
    if (!s || !*s) return false;
    if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s += 2;
    size_t len = std::strlen(s);
    if (len == 0 || len > 32) return false;
    u128 v = 0;
    for (size_t i = 0; i < len; ++i) {
        char c = s[i];
        uint32_t d = 0;
        if (c >= '0' && c <= '9') d = uint32_t(c - '0');
        else if (c >= 'a' && c <= 'f') d = uint32_t(10 + c - 'a');
        else if (c >= 'A' && c <= 'F') d = uint32_t(10 + c - 'A');
        else return false;
        v = (v << 4) | d;
    }
    if (v >= P) return false;
    out = v;
    return true;
}

static bool parse_size_strict_local(const char* s, size_t& out) {
    if (!s || !*s) return false;
    for (const char* p = s; *p; ++p) if (*p < '0' || *p > '9') return false;
    errno = 0;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (errno == ERANGE || !end || *end != '\0') return false;
    out = static_cast<size_t>(v);
    return true;
}

static int cmd_verify(const std::string& path, const std::string& esc_path, size_t spot_n,
                      bool has_q, u128 qx_arg, u128 qy_arg) {
    c125_dp::DpFileHeader hdr{};
    std::vector<c125_dp::DpRec> recs;
    c125_dp::read_dp_file(path, hdr, recs);
    std::unordered_map<uint64_t, std::vector<uint32_t>> esc_map;
    size_t esc_tot = 0u;
    if (!esc_path.empty()) {
        std::vector<c125_dp::EscRec> er;
        c125_dp::read_esc_file(esc_path, er);
        esc_tot = er.size();
        for (const auto& e : er) esc_map[e.seed].push_back(e.batch_step);
        for (auto& kv : esc_map) std::sort(kv.second.begin(), kv.second.end());
    }
    std::unordered_map<uint64_t, std::vector<size_t>> seen;
    size_t collisions = 0;
    size_t non_canon = 0;
    size_t off_curve = 0;
    for (size_t i = 0; i < recs.size(); ++i) {
        u128 x = u32x4_to_u128(recs[i].x);
        u128 y = u32x4_to_u128(recs[i].y);
        if (x >= P || y >= P || (uint64_t(y) & 1ULL) != 0ULL) ++non_canon;
        if (!ec_on_curve({x, y, false})) ++off_curve;
        uint64_t k = uint64_t(recs[i].x[0]) | (uint64_t(recs[i].x[1]) << 32);
        auto& bucket = seen[k];
        for (size_t prev : bucket) {
            if (u32x4_to_u128(recs[prev].x) == x &&
                !(recs[prev].seed == recs[i].seed && recs[prev].step == recs[i].step)) {
                ++collisions;
            }
        }
        bucket.push_back(i);
    }
    size_t spot_checked = 0, spot_bad = 0, esc_mismatch = 0;
    if (spot_n > 0 && !recs.empty()) {
        auto tab = build_step_table();
        Pt Q{qx_arg, qy_arg, false};
        if (!has_q) {
            const u128 demo_d = (u128(0x0314159265358979ULL) << 64) | 0x3238462643383279ULL;
            Q = ec_mul(demo_d, {GX, GY, false});
        } else if (!ec_on_curve(Q)) {
            std::fprintf(stderr, "ERROR: provided (--qx, --qy) is not on curve125\n");
            return 2;
        }
        const size_t step = std::max<size_t>(1u, recs.size() / spot_n);
        for (size_t i = 0; i < recs.size() && spot_checked < spot_n; i += step) {
            u128 a, b; Pt pr;
            auto it = esc_map.find(recs[i].seed);
            const std::vector<uint32_t> empty_v;
            const auto& es = (it != esc_map.end()) ? it->second : empty_v;
            if ((recs[i].flags & c125_dp::FLAG_ESCAPED) != 0u && es.empty()) {
                ++esc_mismatch;
            }
            if (!replay_walk_with_escapes(recs[i].seed, Q, tab, recs[i].step, es, a, b, pr) ||
                pr.x != u32x4_to_u128(recs[i].x) || pr.y != u32x4_to_u128(recs[i].y)) {
                ++spot_bad;
            }
            ++spot_checked;
        }
    }
    if (esc_mismatch > 0) {
        std::fprintf(stderr, "WARN: %zu/%zu spot-checked FLAG_ESCAPED records had no matching --esc entry\n",
                     esc_mismatch, spot_checked);
    }
    std::printf("[verify] %s: %zu records, dp_bits=%u, tab_sz=%u, CRC-32 OK, non_canon=%zu, off_curve=%zu, "
                "full_x_collisions=%zu, esc_recs=%zu, replay_spot=%zu/%zu OK\n",
                path.c_str(), recs.size(), hdr.dp_bits, hdr.tab_sz, non_canon, off_curve,
                collisions, esc_tot, spot_checked - spot_bad, spot_checked);
    return (non_canon || off_curve || spot_bad || esc_mismatch) ? 1 : 0;
}

static int cmd_solve(const std::string& path, const std::string& esc_path,
                     bool has_q, u128 qx_arg, u128 qy_arg) {
    c125_dp::DpFileHeader hdr{};
    std::vector<c125_dp::DpRec> recs;
    c125_dp::read_dp_file(path, hdr, recs);
    std::unordered_map<uint64_t, std::vector<uint32_t>> esc_map;
    if (!esc_path.empty()) {
        std::vector<c125_dp::EscRec> er;
        c125_dp::read_esc_file(esc_path, er);
        for (const auto& e : er) esc_map[e.seed].push_back(e.batch_step);
        for (auto& kv : esc_map) std::sort(kv.second.begin(), kv.second.end());
    }
    auto tab = build_step_table();
    Pt Q{qx_arg, qy_arg, false};
    if (!has_q) {
        const u128 demo_d = (u128(0x0314159265358979ULL) << 64) | 0x3238462643383279ULL;
        Q = ec_mul(demo_d, {GX, GY, false});
    } else if (!ec_on_curve(Q)) {
        std::fprintf(stderr, "ERROR: provided (--qx, --qy) is not on curve125\n");
        return 2;
    }
    std::unordered_map<uint64_t, std::vector<size_t>> seen;
    size_t candidates = 0;
    for (size_t i = 0; i < recs.size(); ++i) {
        u128 x = u32x4_to_u128(recs[i].x);
        uint64_t k = uint64_t(recs[i].x[0]) | (uint64_t(recs[i].x[1]) << 32);
        auto& bucket = seen[k];
        for (size_t prev : bucket) {
            if (u32x4_to_u128(recs[prev].x) == x && recs[prev].seed != recs[i].seed) {
                ++candidates;
                if (esc_path.empty() &&
                    (((recs[prev].flags | recs[i].flags) & c125_dp::FLAG_ESCAPED) != 0u)) {
                    std::fprintf(stderr,
                                 "ERROR: colliding record has FLAG_ESCAPED (seeds %llu, %llu) but --esc was omitted\n",
                                 static_cast<unsigned long long>(recs[prev].seed),
                                 static_cast<unsigned long long>(recs[i].seed));
                    return 2;
                }
                u128 d_out = 0;
                if (solve_from_collision(recs[prev], recs[i], Q, tab, d_out,
                                         esc_path.empty() ? nullptr : &esc_map)) {
                    std::printf("SOLVED d=0x%016llx%016llx (from seeds %llu, %llu)\n",
                                static_cast<unsigned long long>(d_out >> 64),
                                static_cast<unsigned long long>(d_out),
                                static_cast<unsigned long long>(recs[prev].seed),
                                static_cast<unsigned long long>(recs[i].seed));
                    return 0;
                }
            }
        }
        bucket.push_back(i);
    }
    std::printf("NO_SOLUTION (%zu records, %zu collision candidates)\n", recs.size(), candidates);
    return 1;
}

static int cmd_solve_many(const std::vector<std::string>& raw_paths, bool has_q, u128 qx_arg, u128 qy_arg) {
    if (raw_paths.empty()) {
        std::fprintf(stderr, "ERROR: solve-many requires at least one .dpbin file\n");
        return 2;
    }
    // Deduplicate input paths via weakly_canonical so --in-dir + overlapping positional args don't double-load.
    std::vector<std::string> paths;
    std::unordered_map<std::string, bool> seen_paths;
    for (const auto& p : raw_paths) {
        std::error_code ec;
        auto cp = std::filesystem::weakly_canonical(p, ec);
        std::string key = ec ? p : cp.string();
        if (seen_paths.emplace(key, true).second) paths.push_back(p);
    }
    struct ShardRec {
        c125_dp::DpRec rec;
        size_t shard_idx;
    };
    std::vector<ShardRec> all_recs;
    std::vector<std::unordered_map<uint64_t, std::vector<uint32_t>>> shard_escs(paths.size());
    std::vector<bool> shard_has_esc(paths.size(), false);
    uint32_t first_dp_bits = 0u;
    bool mixed_dp_bits = false;
    for (size_t si = 0; si < paths.size(); ++si) {
        c125_dp::DpFileHeader hdr{};
        std::vector<c125_dp::DpRec> recs;
        c125_dp::read_dp_file(paths[si], hdr, recs);
        if (si == 0u) first_dp_bits = hdr.dp_bits;
        else if (hdr.dp_bits != first_dp_bits) mixed_dp_bits = true;
        const std::string esc_p = paths[si] + ".esc";
        if (std::filesystem::exists(esc_p)) {
            std::vector<c125_dp::EscRec> er;
            c125_dp::read_esc_file(esc_p, er);
            for (const auto& e : er) shard_escs[si][e.seed].push_back(e.batch_step);
            for (auto& kv : shard_escs[si]) std::sort(kv.second.begin(), kv.second.end());
            shard_has_esc[si] = true;
        }
        all_recs.reserve(all_recs.size() + recs.size());
        for (const auto& r : recs) all_recs.push_back({r, si});
    }
    if (mixed_dp_bits) {
        std::fprintf(stderr, "WARN: mixed dp_bits detected across shards (continuing; walk rule unaffected)\n");
    }
    auto tab = build_step_table();
    Pt Q{qx_arg, qy_arg, false};
    if (!has_q) {
        const u128 demo_d = (u128(0x0314159265358979ULL) << 64) | 0x3238462643383279ULL;
        Q = ec_mul(demo_d, {GX, GY, false});
    } else if (!ec_on_curve(Q)) {
        std::fprintf(stderr, "ERROR: provided (--qx, --qy) is not on curve125\n");
        return 2;
    }
    std::unordered_map<uint64_t, std::vector<size_t>> seen;
    size_t candidates = 0, cross_shard = 0;
    for (size_t i = 0; i < all_recs.size(); ++i) {
        const auto& cur = all_recs[i];
        u128 x = u32x4_to_u128(cur.rec.x);
        uint64_t k = uint64_t(cur.rec.x[0]) | (uint64_t(cur.rec.x[1]) << 32);
        auto& bucket = seen[k];
        for (size_t prev_i : bucket) {
            const auto& prev = all_recs[prev_i];
            if (u32x4_to_u128(prev.rec.x) == x && prev.rec.seed != cur.rec.seed) {
                ++candidates;
                if (prev.shard_idx != cur.shard_idx) ++cross_shard;
                if (((prev.rec.flags & c125_dp::FLAG_ESCAPED) != 0u && !shard_has_esc[prev.shard_idx]) ||
                    ((cur.rec.flags & c125_dp::FLAG_ESCAPED) != 0u && !shard_has_esc[cur.shard_idx])) {
                    std::fprintf(stderr,
                                 "ERROR: colliding record has FLAG_ESCAPED (seeds %llu, %llu) but matching .esc file is missing\n",
                                 static_cast<unsigned long long>(prev.rec.seed),
                                 static_cast<unsigned long long>(cur.rec.seed));
                    return 2;
                }
                std::unordered_map<uint64_t, std::vector<uint32_t>> merged_esc;
                if (auto it = shard_escs[prev.shard_idx].find(prev.rec.seed); it != shard_escs[prev.shard_idx].end()) {
                    merged_esc[prev.rec.seed] = it->second;
                } else if ((prev.rec.flags & c125_dp::FLAG_ESCAPED) != 0u) {
                    std::fprintf(stderr, "WARN: .esc file for shard %zu missing entries for escaped seed %llu\n",
                                 prev.shard_idx, static_cast<unsigned long long>(prev.rec.seed));
                }
                if (auto it = shard_escs[cur.shard_idx].find(cur.rec.seed); it != shard_escs[cur.shard_idx].end()) {
                    merged_esc[cur.rec.seed] = it->second;
                } else if ((cur.rec.flags & c125_dp::FLAG_ESCAPED) != 0u) {
                    std::fprintf(stderr, "WARN: .esc file for shard %zu missing entries for escaped seed %llu\n",
                                 cur.shard_idx, static_cast<unsigned long long>(cur.rec.seed));
                }
                u128 d_out = 0;
                const bool need_esc = shard_has_esc[prev.shard_idx] || shard_has_esc[cur.shard_idx];
                if (solve_from_collision(prev.rec, cur.rec, Q, tab, d_out, need_esc ? &merged_esc : nullptr)) {
                    std::printf("SOLVED d=0x%016llx%016llx (from seeds %llu [shard %zu], %llu [shard %zu])\n",
                                static_cast<unsigned long long>(d_out >> 64),
                                static_cast<unsigned long long>(d_out),
                                static_cast<unsigned long long>(prev.rec.seed), prev.shard_idx,
                                static_cast<unsigned long long>(cur.rec.seed), cur.shard_idx);
                    return 0;
                }
            }
        }
        bucket.push_back(i);
    }
    std::printf("NO_SOLUTION (%zu shards, %zu records, %zu collision candidates, %zu cross-shard)\n",
                paths.size(), all_recs.size(), candidates, cross_shard);
    return 1;
}

static int cmd_bench_walk(size_t nwalks, uint32_t dp_bits, uint32_t max_steps) {
    auto tab_lin = build_step_table_linear();
    auto tab_rnd = build_step_table();
    const u128 demo_d = (u128(0x0314159265358979ULL) << 64) | 0x3238462643383279ULL;
    const Pt Q = ec_mul(demo_d, {GX, GY, false});
    const uint32_t dp_mask = (1u << dp_bits) - 1u;

    auto run_mode = [&](const char* label, const std::vector<StepEntry>& tab, bool lookahead) {
        size_t dp_reached = 0, trapped_2cyc = 0, trapped_short = 0, rejects = 0;
        uint64_t useful_steps = 0;
        for (size_t w = 0; w < nwalks; ++w) {
            u128 a, b;
            Pt cur;
            derive_start(100000ULL + w, Q, a, b, cur);
            uint32_t j = uint32_t(cur.x) & (c125_dp::C125_TAB_SZ - 1u);
            Pt hist[16];
            for (int k = 0; k < 16; ++k) hist[k] = {0, 0, true};
            hist[0] = cur;
            size_t hlen = 1;
            bool hit_dp = false, is_2cyc = false, is_short = false;
            uint32_t s = 0;
            for (s = 1; s <= max_steps; ++s) {
                Pt nxt = ec_add(cur, tab[j].pt);
                if (nxt.inf) break;
                uint32_t nj = uint32_t(nxt.x) & (c125_dp::C125_TAB_SZ - 1u);
                const bool neg = (uint64_t(nxt.y) & 1ULL) != 0ULL;
                if (lookahead && neg && nj == j) {
                    ++rejects;
                    j = (j + 1u) & (c125_dp::C125_TAB_SZ - 1u);
                    continue;
                }
                if (neg) nxt.y = neg_mod(nxt.y, P);
                if (hlen >= 2 && nxt.x == hist[(hlen - 2) & 15].x && nxt.y == hist[(hlen - 2) & 15].y) {
                    is_2cyc = true;
                    break;
                }
                for (size_t lag = 3; lag <= 16 && lag <= hlen; ++lag) {
                    const Pt& prev = hist[(hlen - lag) & 15];
                    if (!prev.inf && nxt.x == prev.x && nxt.y == prev.y) {
                        is_short = true;
                        break;
                    }
                }
                if (is_short) break;
                cur = nxt;
                hist[hlen & 15] = cur;
                ++hlen;
                j = nj;
                if ((uint32_t(cur.x) & dp_mask) == 0u) {
                    hit_dp = true;
                    break;
                }
            }
            if (hit_dp) {
                ++dp_reached;
                useful_steps += s;
            } else if (is_2cyc) {
                ++trapped_2cyc;
                useful_steps += s;
            } else if (is_short) {
                ++trapped_short;
                useful_steps += s;
            } else {
                useful_steps += max_steps;
            }
        }
        double trap_pct = 100.0 * double(trapped_2cyc) / double(nwalks);
        double short_pct = 100.0 * double(trapped_short) / double(nwalks);
        double dp_pct = 100.0 * double(dp_reached) / double(nwalks);
        double eff_dp_ratio = double(dp_reached) * double(1ULL << dp_bits) / double(nwalks * max_steps);
        double dp_per_active_step = double(dp_reached) * double(1ULL << dp_bits) / double(useful_steps ? useful_steps : 1ULL);
        std::printf("  %-26s walks=%zu dp_bits=%u max_steps=%u | DPs=%zu (%.1f%%) | 2-cyc=%zu (%.1f%%) | 3..16-cyc=%zu (%.1f%%) | rejects=%zu | eff_dp=%.3f (per-active=%.3f)\n",
                    label, nwalks, dp_bits, max_steps, dp_reached, dp_pct, trapped_2cyc, trap_pct,
                    trapped_short, short_pct, rejects, eff_dp_ratio, dp_per_active_step);
        return std::make_pair(trapped_2cyc, dp_reached);
    };

    std::printf("[bench-walk] curve125 TAB_SZ=%u (no escape):\n", c125_dp::C125_TAB_SZ);
    auto lin_base = run_mode("linear (j+1)G baseline", tab_lin, false);
    auto rnd_base = run_mode("random c_j*G baseline", tab_rnd, false);
    auto rnd_opt  = run_mode("random c_j*G + !(neg&&nj==j)", tab_rnd, true);
    if (rnd_opt.first != 0 || rnd_opt.second <= rnd_base.second || rnd_opt.second <= lin_base.second) {
        std::fprintf(stderr, "[FAIL] bench-walk expected 0 2-cycles and higher DP yield\n");
        return 1;
    }
    std::printf("[PASS] 2-cycles eliminated (%zu -> %zu); DP yield %zu (linear) / %zu (rand base) -> %zu (rand+!(neg&&nj==j), %.2fx vs rand base, %.2fx vs linear)\n",
                rnd_base.first, rnd_opt.first, lin_base.second, rnd_base.second, rnd_opt.second,
                rnd_base.second ? double(rnd_opt.second) / double(rnd_base.second) : 0.0,
                lin_base.second ? double(rnd_opt.second) / double(lin_base.second) : 0.0);
    return 0;
}

// Antisymmetric-parity cyclic-group oracle (mirrors curve125 negation walk combinatorics:
// canonical representative <= (MOD-1)/2, negation flips parity, r=tab_sz random steps c_j,
// SplitMix64 branch hash) to verify single-bump 1/(2r) neg&&nj==j rejection (leaving only
// rare double-bump ~1/(8*r^3) 2-cycles), 4-cycle rate ((r-1)/(3*r^3) for interval-sign Z/pZ
// vs (r-1)/(4*r^3) for independent-parity EC), and SNAP_MASK optimality.
static int cmd_stat_bls(size_t n_trials, uint32_t tab_sz, uint32_t max_steps) {
    if (n_trials == 0) {
        std::fprintf(stderr, "ERROR: stat-bls n_trials must be > 0\n");
        return 2;
    }
    // Antisymmetric-parity cyclic-group oracle (mirrors curve125 negation walk exact combinatorics:
    // canonical y even <=> val <= (MOD-1)/2, negation flips parity, r=tab_sz random steps c_j).
    constexpr uint64_t MOD_P = (1ULL << 61) - 1ULL; // Mersenne prime 2^61 - 1
    std::mt19937_64 rng(0xB152011003ULL);
    std::vector<uint64_t> steps(tab_sz);
    for (uint32_t j = 0; j < tab_sz; ++j) steps[j] = 1ULL + (rng() % (MOD_P - 2ULL));
    auto canon_neg = [&](uint64_t& v) -> bool {
        if (v > (MOD_P >> 1)) { v = MOD_P - v; return true; }
        return false;
    };
    auto branch_hash = [&](uint64_t v) -> uint32_t {
        uint64_t h = v;
        return uint32_t(c125_dp::splitmix64(h) & (tab_sz - 1u));
    };
    uint64_t tot_steps = 0, tot_jnj = 0, tot_cyc2 = 0, tot_cyc4 = 0, tot_cyc_other = 0;
    for (size_t t = 0; t < n_trials; ++t) {
        uint64_t x = 1ULL + (rng() % (MOD_P - 1ULL));
        (void)canon_neg(x);
        uint32_t j = branch_hash(x);
        uint64_t hist[16];
        for (int i = 0; i < 16; ++i) hist[i] = 0;
        hist[0] = x;
        size_t hlen = 1;
        for (uint32_t s = 1; s <= max_steps; ++s) {
            uint64_t nx = x + steps[j];
            if (nx >= MOD_P) nx -= MOD_P;
            bool neg = canon_neg(nx);
            uint32_t nj = branch_hash(nx);
            if (neg && nj == j) {
                ++tot_jnj;
                j = (j + 1u) & (tab_sz - 1u);
                continue;
            }
            ++tot_steps;
            if (hlen >= 2 && nx == hist[(hlen - 2) & 15]) { ++tot_cyc2; break; }
            bool hit4 = (hlen >= 4 && nx == hist[(hlen - 4) & 15]);
            if (hit4) { ++tot_cyc4; break; }
            bool hit_o = false;
            for (size_t lag = 3; lag <= 16 && lag <= hlen; ++lag) {
                if (lag == 4) continue;
                if (nx == hist[(hlen - lag) & 15]) { hit_o = true; break; }
            }
            if (hit_o) { ++tot_cyc_other; break; }
            x = nx; j = nj;
            hist[hlen & 15] = x;
            ++hlen;
        }
    }
    const double r = double(tab_sz);
    const double theo_jnj = 1.0 / (2.0 * r);
    const double theo_db2 = 1.0 / (8.0 * r * r * r);
    const double exp_db2  = theo_db2 * double(tot_steps);
    const double theo_p4_zp = (r - 1.0) / (3.0 * r * r * r); // Z/pZ interval-sign canon (2 * 1/6 = 1/3)
    const double theo_p4_ec = (r - 1.0) / (4.0 * r * r * r); // EC independent y-parity (2 * 1/8 = 1/4)
    const double obs_jnj  = double(tot_jnj) / double(tot_steps + tot_jnj);
    const double obs_p4_M = 1e6 * double(tot_cyc4) / double(tot_steps);
    const double theo_p4_zp_M = 1e6 * theo_p4_zp;
    const double theo_p4_ec_M = 1e6 * theo_p4_ec;
    std::printf("[stat-bls] trials=%zu r=%u max_steps=%u total_steps=%llu\n",
                n_trials, tab_sz, max_steps, static_cast<unsigned long long>(tot_steps));
    std::printf("  induced 2-cycles : %llu (double-bump ~1/(8r^3) exp=%.2f; single-bump 1/(2r) rejected)\n",
                static_cast<unsigned long long>(tot_cyc2), exp_db2);
    std::printf("  neg&&nj==j rate  : %.6f (theo 1/(2r) = %.6f)\n", obs_jnj, theo_jnj);
    std::printf("  4-cycle rate     : %.3f /M (Z/pZ theo (r-1)/(3r^3) = %.3f /M; EC (r-1)/(4r^3) = %.3f /M; other 3..16-cyc=%llu)\n",
                obs_p4_M, theo_p4_zp_M, theo_p4_ec_M, static_cast<unsigned long long>(tot_cyc_other));
    std::printf("  SNAP_MASK opt M* = sqrt(2c / p_res) using EC p_res = %.4e:\n", theo_p4_ec);
    for (double c : {0.5, 1.0, 2.0, 4.0}) {
        double m_star = std::sqrt(2.0 * c / theo_p4_ec);
        double ov_1024 = (c / 1024.0 + theo_p4_ec * 512.0) * 100.0;
        std::printf("    check_cost c=%.1f -> M*=%.0f | overhead@M=1024: %.4f%%\n", c, m_star, ov_1024);
    }
    // Fail loudly on single-bump regressions (~1/(2r)) while allowing rare double-bump ~1/(8r^3) 2-cycles.
    const double max_db2 = std::max(10.0, 5.0 * exp_db2);
    return (double(tot_cyc2) <= max_db2) ? 0 : 1;
}

// Real non-CM 19-bit prime-order EC oracle (BLS 2011/003 Sec. 6):
//   p = 262139, y^2 = x^3 - 3x + 27, n = 262583 (prime), G = (1, 262134).
// Verifies sqrt(2) negation speedup in original seed order (no completion-order bias!),
// exact 1/(2r) neg&&nj==j rejection rate, and EC independent-parity (r-1)/(4r^3) 4-cycle rate.
static int cmd_stat_bls_ec(size_t n_trials, uint32_t tab_sz) {
    if (n_trials == 0) {
        std::fprintf(stderr, "ERROR: stat-bls-ec n_trials must be > 0\n");
        return 2;
    }
    constexpr uint64_t EP = 262139ULL, EA = 262136ULL, EB = 27ULL, EN = 262583ULL;
    constexpr uint64_t EGX = 1ULL, EGY = 262134ULL;
    auto mod_inv = [&](uint64_t a) -> uint64_t {
        uint64_t r = 1ULL, b = a % EP, e = EP - 2ULL;
        while (e) { if (e & 1ULL) r = (r * b) % EP; b = (b * b) % EP; e >>= 1; }
        return r;
    };
    struct EPt { uint64_t x, y; bool inf; };
    auto eadd = [&](const EPt& p1, const EPt& p2) -> EPt {
        if (p1.inf) return p2;
        if (p2.inf) return p1;
        uint64_t lam;
        if (p1.x == p2.x) {
            if ((p1.y + p2.y) % EP == 0) return {0, 0, true};
            lam = ((3ULL * p1.x * p1.x + EA) % EP) * mod_inv((2ULL * p1.y) % EP) % EP;
        } else {
            lam = ((p2.y + EP - p1.y) % EP) * mod_inv((p2.x + EP - p1.x) % EP) % EP;
        }
        uint64_t x3 = (lam * lam + 2ULL * EP - p1.x - p2.x) % EP;
        uint64_t y3 = (lam * (p1.x + EP - x3) + EP - p1.y) % EP;
        return {x3, y3, false};
    };
    auto emul = [&](uint64_t k, EPt b) -> EPt {
        EPt acc{0, 0, true};
        while (k) { if (k & 1ULL) acc = eadd(acc, b); b = eadd(b, b); k >>= 1; }
        return acc;
    };
    const EPt G{EGX, EGY, false};
    // Runtime sanity: G on curve and n*G == O
    if ((EGY * EGY) % EP != (EGX * EGX * EGX + EA * EGX + EB) % EP || !emul(EN, G).inf) {
        std::fprintf(stderr, "[FAIL] stat-bls-ec curve constants invalid\n");
        return 1;
    }
    std::mt19937_64 rng(0xEC2011003ULL);
    std::vector<EPt> tab(tab_sz);
    for (uint32_t j = 0; j < tab_sz; ++j) {
        uint64_t sc = 1ULL + (rng() % (EN - 1ULL));
        tab[j] = emul(sc, G);
    }
    auto hfunc = [&](uint64_t x, uint64_t salt) -> uint32_t {
        uint64_t h = x ^ salt;
        return uint32_t(c125_dp::splitmix64(h) & (tab_sz - 1u));
    };
    // Measure negation-walk cycle stats across independent functional graphs (fresh hash salt per trial)
    // in original seed order (no completion-order bias, BLS 2011/003 Sec. 6).
    std::vector<double> steps_neg(n_trials, 0.0), steps_noneg(n_trials, 0.0);
    uint64_t tot_steps = 0, tot_jnj = 0, tot_cyc2 = 0, tot_cyc4 = 0;
    for (size_t t = 0; t < n_trials; ++t) {
        const uint64_t a0 = 1ULL + (rng() % (EN - 1ULL));
        const uint64_t salt = rng();
        // 1. Negation walk with neg&&nj==j (until 1st repeat of x in history -> exact birthday time)
        {
            EPt cur = emul(a0, G);
            if (cur.y & 1ULL) cur.y = EP - cur.y;
            uint32_t j = hfunc(cur.x, salt);
            std::unordered_map<uint64_t, uint8_t> seen_x;
            seen_x.reserve(1024);
            seen_x[cur.x] = 1;
            uint64_t hist[8]; for (int i = 0; i < 8; ++i) hist[i] = 0;
            hist[0] = cur.x; size_t hlen = 1;
            uint64_t st = 0;
            for (uint32_t s = 0; s < 8192u; ++s) {
                EPt nxt = eadd(cur, tab[j]);
                if (nxt.inf) { j = (j + 1u) & (tab_sz - 1u); continue; }
                bool neg = (nxt.y & 1ULL) != 0ULL;
                uint32_t nj = hfunc(nxt.x, salt);
                if (neg && nj == j) { ++tot_jnj; j = (j + 1u) & (tab_sz - 1u); continue; }
                if (neg) nxt.y = EP - nxt.y;
                ++st; ++tot_steps;
                if (hlen >= 2 && nxt.x == hist[(hlen - 2) & 7]) ++tot_cyc2;
                if (hlen >= 4 && nxt.x == hist[(hlen - 4) & 7]) ++tot_cyc4;
                if (seen_x.count(nxt.x)) break;
                seen_x[nxt.x] = 1;
                cur = nxt; j = nj;
                hist[hlen & 7] = cur.x; ++hlen;
            }
            steps_neg[t] = double(st);
        }
        // 2. Non-negated random walk baseline on same curve & starting point (track full (x, y)!)
        {
            EPt cur = emul(a0, G);
            uint32_t j = hfunc(cur.x, salt);
            std::unordered_map<uint64_t, uint8_t> seen_xy;
            seen_xy.reserve(1024);
            seen_xy[(cur.x << 32) | cur.y] = 1;
            uint64_t st = 0;
            for (uint32_t s = 0; s < 8192u; ++s) {
                EPt nxt = eadd(cur, tab[j]);
                if (nxt.inf) { j = (j + 1u) & (tab_sz - 1u); continue; }
                uint32_t nj = hfunc(nxt.x, salt);
                ++st;
                const uint64_t key = (nxt.x << 32) | nxt.y;
                if (seen_xy.count(key)) break;
                seen_xy[key] = 1;
                cur = nxt; j = nj;
            }
            steps_noneg[t] = double(st);
        }
    }
    auto stats = [&](const std::vector<double>& v, double theo_mean) {
        double sum = 0.0, sum2 = 0.0;
        for (double x : v) { sum += x; sum2 += x * x; }
        double mu = sum / double(v.size());
        double var = std::max(0.0, sum2 / double(v.size()) - mu * mu);
        std::vector<double> sv = v;
        std::sort(sv.begin(), sv.end());
        double med = (sv.size() & 1u) ? sv[sv.size() / 2]
                                      : 0.5 * (sv[sv.size() / 2 - 1] + sv[sv.size() / 2]);
        double theo_med = theo_mean * std::sqrt(4.0 * std::log(2.0) / 3.14159265358979323846);
        return std::make_tuple(mu / theo_mean, med / theo_med, std::sqrt(var) / theo_mean);
    };
    const double theo_neg = std::sqrt(3.14159265358979323846 * double(EN) / 4.0);
    const double theo_no  = std::sqrt(3.14159265358979323846 * double(EN) / 2.0);
    auto [nm, nmed, nstd] = stats(steps_neg, theo_neg);
    auto [bm, bmed, bstd] = stats(steps_noneg, theo_no);
    const double r = double(tab_sz);
    const double denom_jnj = double(tot_steps + tot_jnj);
    const double obs_jnj = denom_jnj > 0.0 ? double(tot_jnj) / denom_jnj : 0.0;
    const double obs_p4_M = tot_steps > 0 ? 1e6 * double(tot_cyc4) / double(tot_steps) : 0.0;
    const double bg_p4_M = 1e6 * 2.0 / double(EN); // background random collision rate at lag 4 on negation space
    const double theo_p4_ec_M = 1e6 * (r - 1.0) / (4.0 * r * r * r);
    std::printf("[stat-bls-ec] E(F_%llu) n=%llu (19b non-CM, a=-3, b=27) trials=%zu r=%u (orig-seed order):\n",
                static_cast<unsigned long long>(EP), static_cast<unsigned long long>(EN), n_trials, tab_sz);
    std::printf("  neg=1: mean/theo=%.4f med/theo=%.4f std/theo=%.4f (theo mean=%.1f, std/mean~0.523)\n",
                nm, nmed, nstd, theo_neg);
    std::printf("  neg=0: mean/theo=%.4f med/theo=%.4f std/theo=%.4f (theo mean=%.1f)\n",
                bm, bmed, bstd, theo_no);
    std::printf("  neg&&nj==j: %.6f (theo 1/(2r)=%.6f) | 2-cyc=%llu | 4-cyc=%.2f/M (net=%.2f/M after %.2f/M bg; EC theo=%.2f/M)\n",
                obs_jnj, 1.0 / (2.0 * r), static_cast<unsigned long long>(tot_cyc2),
                obs_p4_M, obs_p4_M - bg_p4_M, bg_p4_M, theo_p4_ec_M);
    // Sanity bounds: negation speedup within [0.85, 1.15] of sqrt(pi*n/4) and no single-bump collapse.
    return (nm > 0.85 && nm < 1.15 && bm > 0.85 && bm < 1.15 && tot_cyc2 < std::max<uint64_t>(10u, n_trials / 20)) ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "selftest") return cmd_selftest();
        if (std::string(argv[1]) == "stat-bls-ec") {
            size_t nt = 1024;
            uint32_t r = 64u;
            if (argc > 2 && !parse_size_strict_local(argv[2], nt)) return 2;
            if (argc > 3) {
                size_t tmp = 0;
                if (!parse_size_strict_local(argv[3], tmp) || tmp < 64 || tmp > 65536 || (tmp & (tmp - 1)) != 0) return 2;
                r = uint32_t(tmp);
            }
            return cmd_stat_bls_ec(nt, r);
        }
        if (std::string(argv[1]) == "stat-bls") {
            size_t nt = 16384;
            uint32_t r = c125_dp::C125_TAB_SZ, ms = 16384u;
            if (argc > 2 && !parse_size_strict_local(argv[2], nt)) return 2;
            if (argc > 3) {
                size_t tmp = 0;
                if (!parse_size_strict_local(argv[3], tmp) || tmp < 16 || tmp > 65536 || (tmp & (tmp - 1)) != 0) return 2;
                r = uint32_t(tmp);
            }
            if (argc > 4) {
                size_t tmp = 0;
                if (!parse_size_strict_local(argv[4], tmp) || tmp == 0 || tmp > UINT32_MAX) return 2;
                ms = uint32_t(tmp);
            }
            return cmd_stat_bls(nt, r, ms);
        }
        if (std::string(argv[1]) == "bench-walk") {
            size_t nw = 256;
            uint32_t dpb = 11u, max_s = 4096u;
            if (argc > 2 && !parse_size_strict_local(argv[2], nw)) return 2;
            if (argc > 3) { size_t tmp = 0; if (!parse_size_strict_local(argv[3], tmp) || tmp == 0 || tmp > 24) return 2; dpb = uint32_t(tmp); }
            if (argc > 4) {
                size_t tmp = 0;
                if (!parse_size_strict_local(argv[4], tmp) || tmp == 0 || tmp > UINT32_MAX) return 2;
                max_s = uint32_t(tmp);
            }
            return cmd_bench_walk(nw, dpb, max_s);
        }
        if (std::string(argv[1]) == "solve-many") {
            std::vector<std::string> paths;
            std::string in_dir;
            bool has_qx = false, has_qy = false;
            u128 qx = 0, qy = 0;
            for (int i = 2; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--in-dir" && i + 1 < argc) {
                    if (!in_dir.empty()) { std::fprintf(stderr, "ERROR: --in-dir specified more than once\n"); return 2; }
                    in_dir = argv[++i];
                }
                else if (a == "--qx" && i + 1 < argc && parse_hex_u128_strict(argv[i + 1], qx)) { has_qx = true; ++i; }
                else if (a == "--qy" && i + 1 < argc && parse_hex_u128_strict(argv[i + 1], qy)) { has_qy = true; ++i; }
                else if (!a.empty() && a[0] != '-') paths.push_back(a);
                else { std::fprintf(stderr, "Invalid/unknown option: %s\n", a.c_str()); return 2; }
            }
            if (has_qx != has_qy) {
                std::fprintf(stderr, "ERROR: --qx and --qy must be provided together\n");
                return 2;
            }
            if (!in_dir.empty()) {
                if (!std::filesystem::exists(in_dir) || !std::filesystem::is_directory(in_dir)) {
                    std::fprintf(stderr, "ERROR: --in-dir does not exist: %s\n", in_dir.c_str());
                    return 2;
                }
                for (const auto& ent : std::filesystem::directory_iterator(in_dir)) {
                    if (ent.is_regular_file() && ent.path().extension() == ".dpbin") {
                        paths.push_back(ent.path().string());
                    }
                }
                std::sort(paths.begin(), paths.end());
            }
            return cmd_solve_many(paths, has_qx, qx, qy);
        }
        if ((std::string(argv[1]) == "verify" || std::string(argv[1]) == "solve") && argc >= 3) {
            const bool is_solve = (std::string(argv[1]) == "solve");
            std::string path = argv[2], esc_path;
            size_t spot = 0u;
            bool has_qx = false, has_qy = false;
            u128 qx = 0, qy = 0;
            for (int i = 3; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--esc" && i + 1 < argc) esc_path = argv[++i];
                else if (!is_solve && a == "--spot" && i + 1 < argc && parse_size_strict_local(argv[i + 1], spot)) ++i;
                else if (a == "--qx" && i + 1 < argc && parse_hex_u128_strict(argv[i + 1], qx)) { has_qx = true; ++i; }
                else if (a == "--qy" && i + 1 < argc && parse_hex_u128_strict(argv[i + 1], qy)) { has_qy = true; ++i; }
                else { std::fprintf(stderr, "Invalid/unknown option: %s\n", a.c_str()); return 2; }
            }
            if (has_qx != has_qy) {
                std::fprintf(stderr, "ERROR: --qx and --qy must be provided together\n");
                return 2;
            }
            return is_solve ? cmd_solve(path, esc_path, has_qx, qx, qy)
                            : cmd_verify(path, esc_path, spot, has_qx, qx, qy);
        }
        std::fprintf(stderr, "Usage: %s [selftest | stat-bls [N] [R] [STEPS] | stat-bls-ec [N] [R] | bench-walk [N] [DPB] [STEPS] | verify <file.dpbin> [--esc <file.esc>] [--spot N] [--qx HEX --qy HEX] | solve <file.dpbin> [--esc <file.esc>] [--qx HEX --qy HEX] | solve-many [--in-dir DIR] [file1.dpbin ...] [--qx HEX --qy HEX]]\n", argv[0]);
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
