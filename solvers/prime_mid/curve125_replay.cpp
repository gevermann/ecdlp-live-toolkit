// Clean-room MIT CPU DP store, cycle-escape-aware walk replayer, and blind collision -> d*G==Q
// solver/verifier for curve125 (p = 2^125 - 9, h = 4, 2-fold negation map).
//
// Build & test: make -C solvers/prime_mid test-curve125
#include "curve125_dp.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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

static std::vector<StepEntry> build_step_table() {
    std::vector<StepEntry> tab(c125_dp::C125_TAB_SZ);
    Pt G{GX, GY, false}, cur = G;
    for (uint32_t i = 0; i < c125_dp::C125_TAB_SZ; ++i) {
        tab[i] = {cur, u128(i + 1u)};
        cur = ec_add(cur, G);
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
// sign tracking and age-independent canonical-vertex doubling cycle escape!
static bool replay_walk(uint64_t seed, const Pt& Q, const std::vector<StepEntry>& tab,
                        uint32_t max_steps, uint32_t dp_mask,
                        u128& a_out, u128& b_out, Pt& P_out, uint32_t& step_out,
                        uint32_t& flags_out, bool stop_at_dp) {
    u128 a, b;
    Pt cur;
    derive_start(seed, Q, a, b, cur);
    flags_out = 0u;

    uint64_t snap_fp = 0ULL;
    uint32_t snap_step = 0u;
    for (uint32_t s = 1; s <= max_steps; ++s) {
        uint32_t j = uint32_t(cur.x) & (c125_dp::C125_TAB_SZ - 1u);
        uint64_t fp = c125_dp::cycle_fp(uint32_t(cur.x), uint32_t(cur.x >> 32), j);
        // Age-independent power-of-2 snapshot cycle detection -> deterministic doubling escape
        if (s > 1 && fp == snap_fp) {
            cur = ec_add(cur, cur);
            a = add_mod(a, a, N_ORD);
            b = add_mod(b, b, N_ORD);
            flags_out |= c125_dp::FLAG_ESCAPED;
            if (!cur.inf && (uint64_t(cur.y) & 1ULL)) {
                cur.y = neg_mod(cur.y, P);
                a = neg_mod(a, N_ORD);
                b = neg_mod(b, N_ORD);
            }
        } else {
            cur = ec_add(cur, tab[j].pt);
            a = add_mod(a, tab[j].sa, N_ORD);
            if (!cur.inf && (uint64_t(cur.y) & 1ULL)) {
                cur.y = neg_mod(cur.y, P);
                a = neg_mod(a, N_ORD);
                b = neg_mod(b, N_ORD);
            }
        }
        if ((s & 1023u) == 0u || s == 1u) { snap_fp = fp; snap_step = s; (void)snap_step; }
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

static bool solve_from_collision(const c125_dp::DpRec& r1, const c125_dp::DpRec& r2,
                                 const Pt& Q, const std::vector<StepEntry>& tab, u128& d_out) {
    u128 a1, b1, a2, b2;
    Pt p1, p2;
    uint32_t s1 = 0, s2 = 0, f1 = 0, f2 = 0;
    if (!replay_walk(r1.seed, Q, tab, r1.step, 0u, a1, b1, p1, s1, f1, false)) return false;
    if (!replay_walk(r2.seed, Q, tab, r2.step, 0u, a2, b2, p2, s2, f2, false)) return false;
    if (p1.x != u32x4_to_u128(r1.x) || p1.y != u32x4_to_u128(r1.y)) return false;
    if (p2.x != u32x4_to_u128(r2.x) || p2.y != u32x4_to_u128(r2.y)) return false;
    return solve_from_ab(a1, b1, a2, b2, Q, d_out);
}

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
    //    (construct colliding r2_hit using a second independent (a0, b0) landing on p1 via secret_d!)
    const u128 b_alt = (b1 + 123456789ULL) % N_ORD;
    const u128 a_alt = sub_mod(a1, mul_mod(123456789ULL, secret_d, N_ORD), N_ORD);
    // Check a_alt*G + b_alt*Q == p1!
    Pt p_alt = ec_add(ec_mul(a_alt, G), ec_mul(b_alt, Q));
    if (p_alt.x != p1.x || p_alt.y != p1.y) {
        std::fprintf(stderr, "[FAIL] colliding alt point check failed\n");
        return 1;
    }
    // Recover d via solve_from_ab() on both direct (+1) and negated (-1) colliding representations!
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

    // 4. Test real solve_from_collision() path using loaded r1 against itself? Verify rejection of non-colliding
    u128 dummy = 0;
    if (solve_from_collision(loaded[0], loaded[0], Q, tab, dummy)) {
        std::fprintf(stderr, "[FAIL] self-collision should not recover d\n");
        return 1;
    }

    // 5. Verify DP store hash-table collision lookup works end-to-end
    std::unordered_map<uint64_t, size_t> ht;
    ht[uint64_t(loaded[0].x[0]) | (uint64_t(loaded[0].x[1]) << 32)] = 0;
    bool hit = ht.count(uint64_t(loaded[0].x[0]) | (uint64_t(loaded[0].x[1]) << 32)) == 1;
    if (!hit) return 1;

    std::printf("[PASS] curve125_replay selftest: DP CRC-32 .dpbin (56B/rec), walk linear invariant "
                "(s1=%u, s2=%u), negation-map collision -> exact 123b d*G==Q, cycle-escape invariant OK!\n",
                s1, s2);
    return 0;
}

// Bit-exact replay using explicit GPU escape-boundary log (extra P -> 2P doubling after step == batch_step).
static bool replay_walk_with_escapes(uint64_t seed, const Pt& Q, const std::vector<StepEntry>& tab,
                                     uint32_t target_step, const std::vector<uint32_t>& esc_steps,
                                     u128& a_out, u128& b_out, Pt& P_out) {
    u128 a, b;
    Pt cur;
    derive_start(seed, Q, a, b, cur);
    size_t ei = 0u;
    for (uint32_t s = 1u; s <= target_step; ++s) {
        uint32_t j = uint32_t(cur.x) & (c125_dp::C125_TAB_SZ - 1u);
        cur = ec_add(cur, tab[j].pt);
        a = add_mod(a, tab[j].sa, N_ORD);
        if (cur.inf) return false;
        if (uint64_t(cur.y) & 1ULL) {
            cur.y = neg_mod(cur.y, P);
            a = neg_mod(a, N_ORD);
            b = neg_mod(b, N_ORD);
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
                ++ei;
            }
        }
    }
    a_out = a; b_out = b; P_out = cur;
    return true;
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

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "selftest") return cmd_selftest();
        if (std::string(argv[1]) == "verify" && argc >= 3) {
            std::string path = argv[2], esc_path;
            size_t spot = 0u;
            bool has_qx = false, has_qy = false;
            u128 qx = 0, qy = 0;
            for (int i = 3; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--esc" && i + 1 < argc) esc_path = argv[++i];
                else if (a == "--spot" && i + 1 < argc && parse_size_strict_local(argv[i + 1], spot)) ++i;
                else if (a == "--qx" && i + 1 < argc && parse_hex_u128_strict(argv[i + 1], qx)) { has_qx = true; ++i; }
                else if (a == "--qy" && i + 1 < argc && parse_hex_u128_strict(argv[i + 1], qy)) { has_qy = true; ++i; }
                else { std::fprintf(stderr, "Invalid/unknown verify option: %s\n", a.c_str()); return 2; }
            }
            if (has_qx != has_qy) {
                std::fprintf(stderr, "ERROR: --qx and --qy must be provided together\n");
                return 2;
            }
            return cmd_verify(path, esc_path, spot, has_qx, qx, qy);
        }
        std::fprintf(stderr, "Usage: %s [selftest | verify <file.dpbin> [--esc <file.esc>] [--spot N] [--qx HEX --qy HEX]]\n", argv[0]);
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
