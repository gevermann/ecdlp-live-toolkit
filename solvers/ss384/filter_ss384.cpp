// Clean-room MIT fast C++20/GMP C_2-signed filter, 3-odd-SM builder, and bwc_u384 exporter
// for ss-384 (ss384_conj42_even.poly, Even(4,2): side 0 = Y2*x^2 + Y0, side 1 = 3*x^4 + 3*x^2 + 16,
// autom2-neg: x -> -x, subgroup order N = (P + 1) / 4, 382-bit prime).
//
// Matches solvers/ss384/filter_ss384.py bit-for-bit on C_2 folding, odd SMs, purge, merge,
// safe square trimming, and .mat / .sm output formats, with multi-threaded GMP SM computation.
// Note: transparently reads both plain .rels and gzip-compressed .rels.gz shards (via gzip -dc).
//
// Build: make -C solvers/ss384
#include <gmp.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

static constexpr const char* SS384_N_HEX =
    "2ebb04cb221d0d827fdac7be96f4de978b6c3459a3a78a7472b2a92c36e5518303797299551f811f569f1faedd0c48e3";
static constexpr const char* SS384_Y0_DEC =
    "-654186965204556628964285059254531840974561214475253470011";
static constexpr const char* SS384_Y2_DEC =
    "1250783127088666825473880430451367428548030294473957568704";
static constexpr uint64_t SS384_C0 = 16ULL;
static constexpr uint64_t SS384_C2 = 3ULL;
static constexpr uint64_t SS384_C4 = 3ULL;
static constexpr int SS384_NSM = 3;

struct Mpz {
    mpz_t v;
    Mpz() { mpz_init(v); }
    explicit Mpz(int64_t x) {
        mpz_init(v);
        set_i64(x);
    }
    Mpz(const Mpz& o) { mpz_init_set(v, o.v); }
    Mpz& operator=(const Mpz& o) { if (this != &o) mpz_set(v, o.v); return *this; }
    Mpz(Mpz&& o) noexcept { mpz_init(v); mpz_swap(v, o.v); }
    Mpz& operator=(Mpz&& o) noexcept { if (this != &o) mpz_swap(v, o.v); return *this; }
    ~Mpz() { mpz_clear(v); }

    void set_i64(int64_t x) {
        if (x >= 0) {
            mpz_import(v, 1, -1, sizeof(uint64_t), 0, 0, &x);
        } else {
            uint64_t mag = 0ULL - static_cast<uint64_t>(x);
            mpz_import(v, 1, -1, sizeof(uint64_t), 0, 0, &mag);
            mpz_neg(v, v);
        }
    }

    std::string to_hex_prefixed() const {
        char* buf = mpz_get_str(nullptr, 16, v);
        std::string s = std::string("0x") + buf;
        void (*freefunc)(void*, size_t);
        mp_get_memory_functions(nullptr, nullptr, &freefunc);
        freefunc(buf, std::strlen(buf) + 1);
        return s;
    }
};

struct SmCtx {
    Mpz N, N2, exp_n2m1;
    Mpz f0_c0;       // (Y0 * Y2^-1) mod N^2
    Mpz f1_c0, f1_c2; // (16/3, 1) mod N^2

    SmCtx() {
        mpz_set_str(N.v, SS384_N_HEX, 16);
        mpz_mul(N2.v, N.v, N.v);
        mpz_sub_ui(exp_n2m1.v, N2.v, 1u);

        Mpz y0, y2, inv_y2, inv3;
        mpz_set_str(y0.v, SS384_Y0_DEC, 10);
        mpz_set_str(y2.v, SS384_Y2_DEC, 10);
        if (!mpz_invert(inv_y2.v, y2.v, N2.v)) throw std::runtime_error("SmCtx: Y2 not invertible mod N^2");
        mpz_mul(f0_c0.v, y0.v, inv_y2.v);
        mpz_mod(f0_c0.v, f0_c0.v, N2.v);

        Mpz c4;
        mpz_set_ui(c4.v, static_cast<unsigned long>(SS384_C4));
        if (!mpz_invert(inv3.v, c4.v, N2.v)) throw std::runtime_error("SmCtx: C4 not invertible mod N^2");
        mpz_mul_ui(f1_c0.v, inv3.v, static_cast<unsigned long>(SS384_C0));
        mpz_mod(f1_c0.v, f1_c0.v, N2.v);
        mpz_mul_ui(f1_c2.v, inv3.v, static_cast<unsigned long>(SS384_C2));
        mpz_mod(f1_c2.v, f1_c2.v, N2.v);
    }
};

// Exact monic deg-2 multiplication mod (N^2, x^2 + f0_c0)
static void poly2_mul(const mpz_t a0, const mpz_t a1, const mpz_t b0, const mpz_t b1,
                      mpz_t r0, mpz_t r1, const mpz_t f0_c0, const mpz_t N2,
                      mpz_t t0, mpz_t t1, mpz_t t2) {
    mpz_mul(t0, a0, b0);
    mpz_mul(t1, a0, b1); mpz_addmul(t1, a1, b0);
    mpz_mul(t2, a1, b1);
    mpz_submul(t0, t2, f0_c0);
    mpz_mod(r0, t0, N2);
    mpz_mod(r1, t1, N2);
}

// Exact monic deg-4 multiplication mod (N^2, x^4 + f1_c2*x^2 + f1_c0)
static void poly4_mul(const mpz_t a[4], const mpz_t b[4], mpz_t out[4],
                      const mpz_t f1_c0, const mpz_t f1_c2, const mpz_t N2,
                      mpz_t p[7]) {
    for (int i = 0; i < 7; ++i) mpz_set_ui(p[i], 0u);
    for (int i = 0; i < 4; ++i) {
        if (mpz_sgn(a[i]) == 0) continue;
        for (int j = 0; j < 4; ++j) mpz_addmul(p[i + j], a[i], b[j]);
    }
    for (int k = 6; k >= 4; --k) {
        if (mpz_sgn(p[k]) == 0) continue;
        mpz_submul(p[k - 2], p[k], f1_c2);
        mpz_submul(p[k - 4], p[k], f1_c0);
    }
    for (int i = 0; i < 4; ++i) mpz_mod(out[i], p[i], N2);
}

struct SmScratch {
    mpz_t am, nbm, t0, t1, t2;
    mpz_t r0, r1, b0, b1, nr0, nr1;
    mpz_t q[4], qb[4], nq[4], p[7];
    mpz_t rem;
    SmScratch() {
        mpz_inits(am, nbm, t0, t1, t2, r0, r1, b0, b1, nr0, nr1, rem, nullptr);
        for (int i = 0; i < 4; ++i) mpz_inits(q[i], qb[i], nq[i], nullptr);
        for (int i = 0; i < 7; ++i) mpz_init(p[i]);
    }
    SmScratch(const SmScratch&) = delete;
    SmScratch& operator=(const SmScratch&) = delete;
    ~SmScratch() {
        mpz_clears(am, nbm, t0, t1, t2, r0, r1, b0, b1, nr0, nr1, rem, nullptr);
        for (int i = 0; i < 4; ++i) mpz_clears(q[i], qb[i], nq[i], nullptr);
        for (int i = 0; i < 7; ++i) mpz_clear(p[i]);
    }
};

struct SmVec {
    Mpz v[SS384_NSM];
};

static void compute_sm_odd(const SmCtx& ctx, int64_t a, int64_t b, SmVec& out, SmScratch& sc) {
    Mpz ma(a), mb(b);
    mpz_mod(sc.am, ma.v, ctx.N2.v);
    mpz_neg(sc.nbm, mb.v);
    mpz_mod(sc.nbm, sc.nbm, ctx.N2.v);

    const mp_bitcnt_t nbits = mpz_sizeinbase(ctx.exp_n2m1.v, 2);

    // Side 0: (a - b*x)^{N^2 - 1} mod (N^2, x^2 + f0_c0)
    mpz_set_ui(sc.r0, 1u); mpz_set_ui(sc.r1, 0u);
    mpz_set(sc.b0, sc.am); mpz_set(sc.b1, sc.nbm);
    for (mp_bitcnt_t bit = 0; bit < nbits; ++bit) {
        if (mpz_tstbit(ctx.exp_n2m1.v, bit)) {
            poly2_mul(sc.r0, sc.r1, sc.b0, sc.b1, sc.nr0, sc.nr1, ctx.f0_c0.v, ctx.N2.v, sc.t0, sc.t1, sc.t2);
            mpz_swap(sc.r0, sc.nr0); mpz_swap(sc.r1, sc.nr1);
        }
        if (bit + 1 < nbits) {
            poly2_mul(sc.b0, sc.b1, sc.b0, sc.b1, sc.nr0, sc.nr1, ctx.f0_c0.v, ctx.N2.v, sc.t0, sc.t1, sc.t2);
            mpz_swap(sc.b0, sc.nr0); mpz_swap(sc.b1, sc.nr1);
        }
    }
    mpz_sub_ui(sc.t0, sc.r0, 1u);
    mpz_mod(sc.rem, sc.t0, ctx.N.v);
    if (mpz_sgn(sc.rem) != 0) throw std::runtime_error("compute_sm_odd: side 0 not invertible mod N");
    mpz_mod(sc.rem, sc.r1, ctx.N.v);
    if (mpz_sgn(sc.rem) != 0) throw std::runtime_error("compute_sm_odd: side 0 not invertible mod N");
    mpz_fdiv_q(out.v[0].v, sc.r1, ctx.N.v);
    mpz_mod(out.v[0].v, out.v[0].v, ctx.N.v);

    // Side 1: (a - b*x)^{N^2 - 1} mod (N^2, x^4 + f1_c2*x^2 + f1_c0)
    mpz_set_ui(sc.q[0], 1u);
    for (int i = 1; i < 4; ++i) mpz_set_ui(sc.q[i], 0u);
    mpz_set(sc.qb[0], sc.am); mpz_set(sc.qb[1], sc.nbm);
    mpz_set_ui(sc.qb[2], 0u); mpz_set_ui(sc.qb[3], 0u);
    for (mp_bitcnt_t bit = 0; bit < nbits; ++bit) {
        if (mpz_tstbit(ctx.exp_n2m1.v, bit)) {
            poly4_mul(sc.q, sc.qb, sc.nq, ctx.f1_c0.v, ctx.f1_c2.v, ctx.N2.v, sc.p);
            for (int i = 0; i < 4; ++i) mpz_swap(sc.q[i], sc.nq[i]);
        }
        if (bit + 1 < nbits) {
            poly4_mul(sc.qb, sc.qb, sc.nq, ctx.f1_c0.v, ctx.f1_c2.v, ctx.N2.v, sc.p);
            for (int i = 0; i < 4; ++i) mpz_swap(sc.qb[i], sc.nq[i]);
        }
    }
    mpz_sub_ui(sc.t0, sc.q[0], 1u);
    mpz_mod(sc.rem, sc.t0, ctx.N.v);
    if (mpz_sgn(sc.rem) != 0) throw std::runtime_error("compute_sm_odd: side 1 not invertible mod N");
    for (int i = 1; i < 4; ++i) {
        mpz_mod(sc.rem, sc.q[i], ctx.N.v);
        if (mpz_sgn(sc.rem) != 0) throw std::runtime_error("compute_sm_odd: side 1 not invertible mod N");
    }
    mpz_fdiv_q(out.v[1].v, sc.q[1], ctx.N.v);
    mpz_mod(out.v[1].v, out.v[1].v, ctx.N.v);
    mpz_fdiv_q(out.v[2].v, sc.q[3], ctx.N.v);
    mpz_mod(out.v[2].v, out.v[2].v, ctx.N.v);
}

struct ColKey {
    uint64_t p;
    uint64_t r;
    uint8_t  side;
    bool operator==(const ColKey& o) const { return side == o.side && p == o.p && r == o.r; }
    bool operator<(const ColKey& o) const {
        if (side != o.side) return side < o.side;
        if (p != o.p) return p < o.p;
        return r < o.r;
    }
};

struct ColKeyHash {
    size_t operator()(const ColKey& k) const noexcept {
        uint64_t x = k.p * 0x9e3779b97f4a7c15ULL ^ (k.r + 0xbf58476d1ce4e5b9ULL);
        x ^= static_cast<uint64_t>(k.side) * 0x94d049bb133111ebULL;
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL; x ^= x >> 27; x *= 0x94d049bb133111ebULL; x ^= x >> 31;
        return static_cast<size_t>(x);
    }
};

struct PairKey {
    uint64_t a, b;
    bool operator==(const PairKey& o) const { return a == o.a && b == o.b; }
};

struct PairKeyHash {
    size_t operator()(const PairKey& k) const noexcept {
        uint64_t x = k.a * 0x9e3779b97f4a7c15ULL ^ (k.b + 0x517cc1b727220a95ULL);
        x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL; x ^= x >> 27; x *= 0x94d049bb133111ebULL; x ^= x >> 31;
        return static_cast<size_t>(x);
    }
};

static uint64_t mulmod_u64(uint64_t a, uint64_t b, uint64_t m) {
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) % m);
}

static uint64_t invmod_u64(uint64_t a, uint64_t m) {
    if (m <= 1ULL) throw std::runtime_error("invmod_u64: modulus must be >= 2");
    if (m > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        throw std::runtime_error("invmod_u64: modulus exceeds int64_t max");
    }
    __int128 t = 0, nt = 1;
    __int128 r = static_cast<__int128>(m), nr = static_cast<__int128>(a % m);
    while (nr != 0) {
        __int128 q = r / nr;
        __int128 tmp = r - q * nr; r = nr; nr = tmp;
        tmp = t - q * nt; t = nt; nt = tmp;
    }
    if (r != 1) throw std::runtime_error("invmod_u64: non-invertible residue");
    if (t < 0) t += static_cast<__int128>(m);
    return static_cast<uint64_t>(t);
}

static uint64_t abs_i64(int64_t x) {
    return (x >= 0) ? static_cast<uint64_t>(x) : (0ULL - static_cast<uint64_t>(x));
}

static uint64_t mod_i64(int64_t x, uint64_t m) {
    if (x >= 0) return static_cast<uint64_t>(x) % m;
    uint64_t r = (0ULL - static_cast<uint64_t>(x)) % m;
    return (r == 0ULL) ? 0ULL : (m - r);
}

struct SparseEntry {
    uint32_t col;
    int32_t  val;
};

struct Side0OkCtx {
    Mpz y2, s0_scale, d0, d0_c;
    bool d0_splits_2 = false;
    unsigned v2_y2 = 0;
    unsigned v2_s0 = 0;

    Side0OkCtx() {
        Mpz y0;
        mpz_set_str(y0.v, SS384_Y0_DEC, 10);
        mpz_set_str(y2.v, SS384_Y2_DEC, 10);
        mpz_neg(d0.v, y0.v);
        mpz_mul(d0.v, d0.v, y2.v);
        s0_scale.set_i64(1);
        static constexpr unsigned small_ps[] = {
            2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43,
            47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97
        };
        Mpz q2;
        for (unsigned q : small_ps) {
            mpz_set_ui(q2.v, static_cast<unsigned long>(q) * static_cast<unsigned long>(q));
            while (mpz_divisible_p(d0.v, q2.v)) {
                mpz_divexact(d0.v, d0.v, q2.v);
                mpz_mul_ui(s0_scale.v, s0_scale.v, q);
            }
        }
        Mpz rem8;
        mpz_mod_ui(rem8.v, d0.v, 8u);
        d0_splits_2 = (mpz_cmp_ui(rem8.v, 1u) == 0);
        // d0_c = (1 - d0) / 4
        mpz_ui_sub(d0_c.v, 1u, d0.v);
        mpz_fdiv_q_2exp(d0_c.v, d0_c.v, 2);
        v2_y2 = (mpz_sgn(y2.v) != 0) ? static_cast<unsigned>(mpz_scan1(y2.v, 0)) : 0u;
        v2_s0 = (mpz_sgn(s0_scale.v) != 0) ? static_cast<unsigned>(mpz_scan1(s0_scale.v, 0)) : 0u;
    }
};

struct Side0Scratch {
    mpz_t u, v, c0, c1, g, norm_ok, t;
    Side0Scratch() { mpz_inits(u, v, c0, c1, g, norm_ok, t, nullptr); }
    Side0Scratch(const Side0Scratch&) = delete;
    Side0Scratch& operator=(const Side0Scratch&) = delete;
    ~Side0Scratch() { mpz_clears(u, v, c0, c1, g, norm_ok, t, nullptr); }
};

static int32_t fold_side0_p2_weight(const Side0OkCtx& ctx, int64_t a, int64_t b, Side0Scratch& sc) {
    if (!ctx.d0_splits_2 || a == 0 || b == 0) return 0;
    const uint64_t ua = abs_i64(a);
    const uint64_t ub = abs_i64(b);
    const unsigned v2_a = static_cast<unsigned>(__builtin_ctzll(ua));
    const unsigned v2_b = static_cast<unsigned>(__builtin_ctzll(ub));
    if (ctx.v2_y2 + v2_a != ctx.v2_s0 + v2_b) return 0;

    // u = Y2 * a, v = -b * s0_scale; c0 = u - v, c1 = 2 * v
    if (a >= 0) mpz_mul_ui(sc.u, ctx.y2.v, static_cast<unsigned long>(ua));
    else { mpz_mul_ui(sc.u, ctx.y2.v, static_cast<unsigned long>(ua)); mpz_neg(sc.u, sc.u); }
    if (b >= 0) { mpz_mul_ui(sc.v, ctx.s0_scale.v, static_cast<unsigned long>(ub)); mpz_neg(sc.v, sc.v); }
    else { mpz_mul_ui(sc.v, ctx.s0_scale.v, static_cast<unsigned long>(ub)); }

    mpz_sub(sc.c0, sc.u, sc.v);
    mpz_mul_2exp(sc.c1, sc.v, 1);
    mpz_gcd(sc.g, sc.c0, sc.c1);
    if (mpz_sgn(sc.g) == 0) return 0;
    mpz_divexact(sc.c0, sc.c0, sc.g);
    mpz_divexact(sc.c1, sc.c1, sc.g);
    if (mpz_even_p(sc.c1)) return 0;

    // norm_ok = |c0^2 + c0*c1 + d0_c * c1^2|
    mpz_mul(sc.norm_ok, sc.c0, sc.c0);
    mpz_addmul(sc.norm_ok, sc.c0, sc.c1);
    mpz_mul(sc.t, sc.c1, sc.c1);
    mpz_addmul(sc.norm_ok, ctx.d0_c.v, sc.t);
    mpz_abs(sc.norm_ok, sc.norm_ok);
    if (mpz_sgn(sc.norm_ok) == 0) return 0;
    const mp_bitcnt_t e2 = mpz_scan1(sc.norm_ok, 0);
    if (e2 == 0) return 0;
    const int32_t mag = static_cast<int32_t>(e2);
    return mpz_even_p(sc.c0) ? mag : -mag;
}

static std::vector<std::pair<ColKey, int32_t>> fold_relation_c2_signed(
    int64_t a, int64_t b,
    const std::vector<uint64_t>& p0,
    const std::vector<uint64_t>& p1,
    const Side0OkCtx* s0_ctx = nullptr,
    Side0Scratch* s0_sc = nullptr)
{
    std::vector<std::pair<ColKey, int32_t>> raw;
    raw.reserve(p0.size() + p1.size() + 1u);
    if (s0_ctx && s0_ctx->d0_splits_2) {
        Side0Scratch local_sc;
        int32_t w2 = fold_side0_p2_weight(*s0_ctx, a, b, s0_sc ? *s0_sc : local_sc);
        if (w2 != 0) raw.push_back({{2ULL, 0ULL, 0u}, w2});
    }
    auto add_side = [&](uint8_t side, const std::vector<uint64_t>& ps) {
        for (uint64_t p : ps) {
            if (p <= 1ULL) throw std::runtime_error("fold_relation_c2_signed: invalid prime");
            if (p == 2ULL) continue;
            uint64_t bm = mod_i64(b, p);
            if (bm == 0ULL) continue; // projective ideal: sigma-fixed -> FREE
            uint64_t r = mulmod_u64(mod_i64(a, p), invmod_u64(bm, p), p);
            if (r == 0ULL) continue; // r==0 ideal: sigma-fixed -> FREE
            uint64_t half = p >> 1;
            if (r <= half) raw.push_back({{p, r, side}, 1});
            else raw.push_back({{p, p - r, side}, -1});
        }
    };
    add_side(0u, p0);
    add_side(1u, p1);
    std::sort(raw.begin(), raw.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
    std::vector<std::pair<ColKey, int32_t>> out;
    out.reserve(raw.size());
    for (const auto& kv : raw) {
        if (!out.empty() && out.back().first == kv.first) {
            out.back().second += kv.second;
        } else {
            out.push_back(kv);
        }
    }
    out.erase(std::remove_if(out.begin(), out.end(), [](const auto& kv) { return kv.second == 0; }), out.end());
    return out;
}

static bool parse_rel_line(const std::string& line, int64_t& a_out, int64_t& b_out,
                           std::vector<uint64_t>& p0, std::vector<uint64_t>& p1) {
    size_t s = line.find_first_not_of(" \t\r\n");
    if (s == std::string::npos || line[s] == '#') return false;
    std::string_view sv(line.data() + s, line.size() - s);
    while (!sv.empty() && (sv.back() == '\r' || sv.back() == '\n' || sv.back() == ' ' || sv.back() == '\t')) {
        sv.remove_suffix(1);
    }
    if (sv.size() >= 6 && sv.substr(0, 6) == "Taken:") {
        sv.remove_prefix(6);
        while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) sv.remove_prefix(1);
    }
    size_t c1 = sv.find(':');
    size_t c2 = (c1 == std::string_view::npos) ? std::string_view::npos : sv.find(':', c1 + 1);
    if (c1 == std::string_view::npos || c2 == std::string_view::npos || sv.find(':', c2 + 1) != std::string_view::npos) {
        throw std::runtime_error("parse_rel_line: expected 3 colon-separated fields");
    }
    std::string_view ab = sv.substr(0, c1);
    size_t comma = ab.find(',');
    if (comma == std::string_view::npos) throw std::runtime_error("parse_rel_line: bad a,b pair");
    auto parse_i64 = [](std::string_view tok) -> int64_t {
        std::string tmp(tok);
        size_t pos = 0;
        long long v = std::stoll(tmp, &pos, 10);
        if (pos != tmp.size()) throw std::runtime_error("parse_rel_line: bad int64 " + tmp);
        return static_cast<int64_t>(v);
    };
    a_out = parse_i64(ab.substr(0, comma));
    b_out = parse_i64(ab.substr(comma + 1));

    auto parse_hex_list = [](std::string_view fstr, std::vector<uint64_t>& dst) {
        dst.clear();
        size_t i = 0;
        while (i < fstr.size()) {
            size_t j = fstr.find(',', i);
            if (j == std::string_view::npos) j = fstr.size();
            std::string_view tok = fstr.substr(i, j - i);
            while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.remove_prefix(1);
            while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.remove_suffix(1);
            if (!tok.empty()) {
                for (char c : tok) {
                    const bool is_hex = (c >= '0' && c <= '9') ||
                                        (c >= 'a' && c <= 'f') ||
                                        (c >= 'A' && c <= 'F');
                    if (!is_hex) throw std::runtime_error("parse_rel_line: bad hex prime " + std::string(tok));
                }
                std::string tmp(tok);
                size_t pos = 0;
                unsigned long long p = 0ULL;
                try {
                    p = std::stoull(tmp, &pos, 16);
                } catch (const std::exception&) {
                    throw std::runtime_error("parse_rel_line: out-of-range prime " + tmp);
                }
                if (pos != tmp.size() || p <= 1ULL || p > static_cast<unsigned long long>(std::numeric_limits<int64_t>::max())) {
                    throw std::runtime_error("parse_rel_line: bad prime " + tmp);
                }
                dst.push_back(static_cast<uint64_t>(p));
            }
            i = j + 1;
        }
    };
    parse_hex_list(sv.substr(c1 + 1, c2 - c1 - 1), p0);
    parse_hex_list(sv.substr(c2 + 1), p1);
    return true;
}

// Bucketed Markowitz priority queue + flat CSR/pool incidence + col_heavy clearing + purge cascade.
static size_t run_markowitz_pq(
    std::vector<std::vector<SparseEntry>>& srows,
    std::vector<SmVec>& sms,
    std::vector<uint8_t>& r_alive,
    uint32_t m_ncols,
    std::vector<uint32_t>& mdeg,
    size_t max_deg,
    size_t max_weight,
    const mpz_t N_mod)
{
    if (m_ncols == 0u || srows.empty()) return 0;

    // 1. Build flat CSR incidence for initially-light columns (mdeg <= max_deg).
    //    Heavy columns (mdeg > max_deg) keep empty incidence lists until mdeg drops <= max_deg.
    std::vector<uint8_t> col_heavy(m_ncols, 0u);
    std::vector<uint8_t> heavy_pending(m_ncols, 0u);
    std::vector<uint32_t> newly_light_cols;
    std::vector<uint32_t> csr_ptr(static_cast<size_t>(m_ncols) + 1u, 0u);
    for (uint32_t c = 0; c < m_ncols; ++c) {
        if (mdeg[c] > max_deg) {
            col_heavy[c] = 1u;
            csr_ptr[static_cast<size_t>(c) + 1u] = csr_ptr[c];
        } else {
            csr_ptr[static_cast<size_t>(c) + 1u] = csr_ptr[c] + mdeg[c];
        }
    }
    std::vector<uint32_t> csr_end(csr_ptr.begin(), csr_ptr.begin() + m_ncols);
    std::vector<uint32_t> csr_data(csr_ptr[m_ncols]);
    for (uint32_t i = 0; i < static_cast<uint32_t>(srows.size()); ++i) {
        if (!r_alive[i]) continue;
        for (const auto& e : srows[i]) {
            if (!col_heavy[e.col]) csr_data[csr_end[e.col]++] = i;
        }
    }
    struct IncNode { uint32_t ri; uint32_t next; };
    std::vector<uint32_t> extra_head(m_ncols, UINT32_MAX);
    std::vector<IncNode> extra_pool;

    // 2. Intrusive doubly-linked degree buckets [2 .. max_deg] for O(1) greedy Markowitz PQ.
    std::vector<uint32_t> bucket_head(max_deg + 1u, UINT32_MAX);
    std::vector<uint32_t> b_prev(m_ncols, UINT32_MAX);
    std::vector<uint32_t> b_next(m_ncols, UINT32_MAX);
    std::vector<uint8_t> b_deg(m_ncols, 0u);
    size_t min_bucket = max_deg + 1u;

    auto pq_remove = [&](uint32_t c) {
        uint8_t d = b_deg[c];
        if (d == 0u) return;
        uint32_t p = b_prev[c];
        uint32_t n = b_next[c];
        if (p != UINT32_MAX) b_next[p] = n;
        else bucket_head[d] = n;
        if (n != UINT32_MAX) b_prev[n] = p;
        b_prev[c] = UINT32_MAX;
        b_next[c] = UINT32_MAX;
        b_deg[c] = 0u;
    };
    auto pq_push = [&](uint32_t c, uint32_t d) {
        if (col_heavy[c] || d < 2u || d > max_deg) {
            pq_remove(c);
            return;
        }
        if (b_deg[c] == static_cast<uint8_t>(d)) return;
        pq_remove(c);
        uint32_t hd = bucket_head[d];
        b_prev[c] = UINT32_MAX;
        b_next[c] = hd;
        if (hd != UINT32_MAX) b_prev[hd] = c;
        bucket_head[d] = c;
        b_deg[c] = static_cast<uint8_t>(d);
        if (d < min_bucket) min_bucket = d;
    };
    auto pq_pop_min = [&]() -> uint32_t {
        while (min_bucket <= max_deg) {
            uint32_t c = bucket_head[min_bucket];
            if (c != UINT32_MAX) {
                pq_remove(c);
                return c;
            }
            ++min_bucket;
        }
        return UINT32_MAX;
    };

    auto find_entry = [](const std::vector<SparseEntry>& r, uint32_t col) -> int32_t {
        size_t lo = 0, hi = r.size();
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (r[mid].col < col) lo = mid + 1;
            else if (r[mid].col > col) hi = mid;
            else return r[mid].val;
        }
        return 0;
    };

    std::vector<uint32_t> live_buf;
    std::vector<uint32_t> seen_mark(srows.size(), 0u);
    uint32_t mark_gen = 0u;
    auto gather_live = [&](uint32_t c) {
        live_buf.clear();
        if (col_heavy[c]) return;
        if (++mark_gen == 0u) {
            std::fill(seen_mark.begin(), seen_mark.end(), 0u);
            mark_gen = 1u;
        }
        const uint32_t beg = csr_ptr[c];
        uint32_t write = beg;
        for (uint32_t idx = beg; idx < csr_end[c]; ++idx) {
            uint32_t ri = csr_data[idx];
            if (!r_alive[ri] || seen_mark[ri] == mark_gen) continue;
            if (find_entry(srows[ri], c) == 0) continue;
            seen_mark[ri] = mark_gen;
            csr_data[write++] = ri;
            live_buf.push_back(ri);
        }
        csr_end[c] = write;

        uint32_t* link = &extra_head[c];
        uint32_t cur_node = *link;
        while (cur_node != UINT32_MAX) {
            uint32_t ri = extra_pool[cur_node].ri;
            uint32_t nxt = extra_pool[cur_node].next;
            if (!r_alive[ri] || seen_mark[ri] == mark_gen || find_entry(srows[ri], c) == 0) {
                *link = nxt;
            } else {
                seen_mark[ri] = mark_gen;
                live_buf.push_back(ri);
                link = &extra_pool[cur_node].next;
            }
            cur_node = nxt;
        }
    };

    std::vector<uint32_t> singleton_stk;
    auto mark_deg_dec = [&](uint32_t c) {
        if (mdeg[c] > 0u) --mdeg[c];
        if (col_heavy[c]) {
            if (mdeg[c] <= max_deg && !heavy_pending[c]) {
                heavy_pending[c] = 1u;
                newly_light_cols.push_back(c);
            }
            return;
        }
        if (mdeg[c] == 1u) {
            pq_remove(c);
            singleton_stk.push_back(c);
        } else if (mdeg[c] == 0u) {
            pq_remove(c);
        } else if (mdeg[c] <= max_deg) {
            pq_push(c, mdeg[c]);
        }
    };

    auto purge_singletons = [&]() -> size_t {
        size_t purged = 0;
        while (!singleton_stk.empty()) {
            uint32_t c = singleton_stk.back();
            singleton_stk.pop_back();
            if (col_heavy[c] || mdeg[c] != 1u) continue;
            gather_live(c);
            if (live_buf.size() != 1u) continue;
            uint32_t ri = live_buf[0];
            if (!r_alive[ri]) continue;
            r_alive[ri] = 0u;
            for (const auto& e : srows[ri]) {
                mark_deg_dec(e.col);
            }
            std::vector<SparseEntry>().swap(srows[ri]);
            ++purged;
        }
        return purged;
    };

    std::vector<uint8_t> rebuild_mask(m_ncols, 0u);
    auto rebuild_newly_light = [&]() {
        if (newly_light_cols.empty()) return;
        size_t active_cnt = 0;
        for (uint32_t c : newly_light_cols) {
            heavy_pending[c] = 0u;
            if (!col_heavy[c]) continue;
            if (mdeg[c] > max_deg) continue;
            col_heavy[c] = 0u;
            csr_end[c] = csr_ptr[c];
            extra_head[c] = UINT32_MAX;
            if (mdeg[c] > 0u) {
                rebuild_mask[c] = 1u;
                ++active_cnt;
            }
        }
        if (active_cnt > 0u) {
            for (uint32_t ri = 0; ri < static_cast<uint32_t>(srows.size()); ++ri) {
                if (!r_alive[ri]) continue;
                for (const auto& e : srows[ri]) {
                    if (rebuild_mask[e.col]) {
                        uint32_t idx = static_cast<uint32_t>(extra_pool.size());
                        extra_pool.push_back({ri, extra_head[e.col]});
                        extra_head[e.col] = idx;
                    }
                }
            }
            for (uint32_t c : newly_light_cols) {
                if (rebuild_mask[c]) {
                    rebuild_mask[c] = 0u;
                    if (mdeg[c] == 1u) singleton_stk.push_back(c);
                    else if (mdeg[c] >= 2u && mdeg[c] <= max_deg) pq_push(c, mdeg[c]);
                }
            }
        }
        newly_light_cols.clear();
    };

    auto merge_rows_scaled = [](const std::vector<SparseEntry>& r,
                                const std::vector<SparseEntry>& piv,
                                int64_t scale,
                                std::vector<SparseEntry>& out) -> bool {
        out.clear();
        if (out.capacity() < r.size() + piv.size()) out.reserve(r.size() + piv.size());
        size_t i = 0, j = 0;
        while (i < r.size() && j < piv.size()) {
            if (r[i].col < piv[j].col) {
                if (r[i].val < -1000 || r[i].val > 1000) return false;
                out.push_back(r[i++]);
            } else if (piv[j].col < r[i].col) {
                int64_t nv = -scale * static_cast<int64_t>(piv[j].val);
                if (nv < -1000 || nv > 1000) return false;
                out.push_back({piv[j].col, static_cast<int32_t>(nv)});
                ++j;
            } else {
                int64_t nv = static_cast<int64_t>(r[i].val) - scale * static_cast<int64_t>(piv[j].val);
                if (nv < -1000 || nv > 1000) return false;
                if (nv != 0) out.push_back({r[i].col, static_cast<int32_t>(nv)});
                ++i; ++j;
            }
        }
        while (i < r.size()) {
            if (r[i].val < -1000 || r[i].val > 1000) return false;
            out.push_back(r[i++]);
        }
        while (j < piv.size()) {
            int64_t nv = -scale * static_cast<int64_t>(piv[j].val);
            if (nv < -1000 || nv > 1000) return false;
            out.push_back({piv[j].col, static_cast<int32_t>(nv)});
            ++j;
        }
        return true;
    };

    for (uint32_t c = 0; c < m_ncols; ++c) {
        if (!col_heavy[c]) {
            if (mdeg[c] == 1u) singleton_stk.push_back(c);
            else if (mdeg[c] >= 2u && mdeg[c] <= max_deg) pq_push(c, mdeg[c]);
        }
    }
    purge_singletons();

    size_t total_elims = 0;
    Mpz tmp_sm;
    std::vector<std::vector<SparseEntry>> cand_rows;
    std::vector<int64_t> cand_scales;
    std::vector<uint32_t> others;

    auto try_eliminate_col = [&](uint32_t k) -> bool {
        if (col_heavy[k] || mdeg[k] < 2u || mdeg[k] > max_deg) return false;
        gather_live(k);
        const size_t d = live_buf.size();
        if (d < 2u || d > max_deg) return false;

        size_t best_pos = d;
        size_t best_w = SIZE_MAX;
        int32_t w0 = 0;
        for (size_t p = 0; p < d; ++p) {
            int32_t w = find_entry(srows[live_buf[p]], k);
            if (w == 1 || w == -1) {
                size_t rw = srows[live_buf[p]].size();
                if (rw < best_w) { best_w = rw; best_pos = p; w0 = w; }
            }
        }
        if (best_pos == d) return false;
        const uint32_t piv_ri = live_buf[best_pos];
        const auto& piv_row = srows[piv_ri];

        if (cand_rows.size() < d - 1u) cand_rows.resize(d - 1u);
        for (size_t ci = 0; ci < d - 1u; ++ci) {
            if (cand_rows[ci].capacity() < max_weight) cand_rows[ci].reserve(max_weight);
        }
        cand_scales.resize(d - 1u);
        others.clear();
        if (others.capacity() < d - 1u) others.reserve(d - 1u);
        size_t ci = 0;
        for (size_t p = 0; p < d; ++p) {
            if (p == best_pos) continue;
            const uint32_t ri = live_buf[p];
            const int32_t wr = find_entry(srows[ri], k);
            if (wr == 0 || wr < -16 || wr > 16) return false;
            const int64_t scale = static_cast<int64_t>(w0) * static_cast<int64_t>(wr);
            if (!merge_rows_scaled(srows[ri], piv_row, scale, cand_rows[ci])) return false;
            if (cand_rows[ci].empty() || cand_rows[ci].size() > max_weight) return false;
            others.push_back(ri);
            cand_scales[ci] = scale;
            ++ci;
        }

        auto inc_col = [&](uint32_t c, uint32_t ri) {
            ++mdeg[c];
            if (col_heavy[c]) return;
            if (mdeg[c] > max_deg) {
                col_heavy[c] = 1u;
                pq_remove(c);
                csr_end[c] = csr_ptr[c];
                extra_head[c] = UINT32_MAX;
            } else {
                uint32_t idx = static_cast<uint32_t>(extra_pool.size());
                extra_pool.push_back({ri, extra_head[c]});
                extra_head[c] = idx;
                if (mdeg[c] >= 2u) pq_push(c, mdeg[c]);
            }
        };

        for (size_t idx = 0; idx < others.size(); ++idx) {
            const uint32_t ri = others[idx];
            const int64_t scale = cand_scales[idx];
            if (scale == 1) {
                for (int s = 0; s < SS384_NSM; ++s) {
                    mpz_sub(sms[ri].v[s].v, sms[ri].v[s].v, sms[piv_ri].v[s].v);
                    if (mpz_sgn(sms[ri].v[s].v) < 0) mpz_add(sms[ri].v[s].v, sms[ri].v[s].v, N_mod);
                }
            } else if (scale == -1) {
                for (int s = 0; s < SS384_NSM; ++s) {
                    mpz_add(sms[ri].v[s].v, sms[ri].v[s].v, sms[piv_ri].v[s].v);
                    if (mpz_cmp(sms[ri].v[s].v, N_mod) >= 0) mpz_sub(sms[ri].v[s].v, sms[ri].v[s].v, N_mod);
                }
            } else {
                for (int s = 0; s < SS384_NSM; ++s) {
                    mpz_mul_si(tmp_sm.v, sms[piv_ri].v[s].v, static_cast<long>(scale));
                    mpz_sub(sms[ri].v[s].v, sms[ri].v[s].v, tmp_sm.v);
                    mpz_mod(sms[ri].v[s].v, sms[ri].v[s].v, N_mod);
                }
            }
            const auto& old_r = srows[ri];
            const auto& new_r = cand_rows[idx];
            const bool shrunk = new_r.size() < old_r.size();
            size_t oi = 0, ni = 0;
            while (oi < old_r.size() && ni < new_r.size()) {
                if (old_r[oi].col < new_r[ni].col) {
                    mark_deg_dec(old_r[oi++].col);
                } else if (new_r[ni].col < old_r[oi].col) {
                    inc_col(new_r[ni++].col, ri);
                } else {
                    if (shrunk) {
                        uint32_t c = new_r[ni].col;
                        if (!col_heavy[c] && mdeg[c] >= 2u && mdeg[c] <= max_deg) pq_push(c, mdeg[c]);
                    }
                    ++oi; ++ni;
                }
            }
            while (oi < old_r.size()) mark_deg_dec(old_r[oi++].col);
            while (ni < new_r.size()) inc_col(new_r[ni++].col, ri);
            srows[ri].assign(new_r.begin(), new_r.end());
        }
        for (const auto& e : piv_row) mark_deg_dec(e.col);
        r_alive[piv_ri] = 0u;
        std::vector<SparseEntry>().swap(srows[piv_ri]);
        pq_remove(k);
        csr_end[k] = csr_ptr[k];
        extra_head[k] = UINT32_MAX;
        ++total_elims;
        return true;
    };

    const size_t rebuild_thresh = std::max<size_t>(1024u, m_ncols / 32u);
    for (;;) {
        uint32_t k = pq_pop_min();
        if (k == UINT32_MAX) {
            if (!newly_light_cols.empty() || !singleton_stk.empty()) {
                while (!newly_light_cols.empty() || !singleton_stk.empty()) {
                    if (!newly_light_cols.empty()) rebuild_newly_light();
                    purge_singletons();
                }
                if (min_bucket <= max_deg) continue;
            }
            break;
        }
        if (try_eliminate_col(k)) {
            purge_singletons();
            if (newly_light_cols.size() >= rebuild_thresh) {
                rebuild_newly_light();
                purge_singletons();
            }
        }
    }
    // Final fixed-point cleanup: clear any remaining col_heavy <= max_deg and purge all singletons.
    while (!newly_light_cols.empty() || !singleton_stk.empty()) {
        if (!newly_light_cols.empty()) rebuild_newly_light();
        purge_singletons();
    }
    for (uint32_t c = 0; c < m_ncols; ++c) {
        if (col_heavy[c] && mdeg[c] <= max_deg) {
            newly_light_cols.push_back(c);
            heavy_pending[c] = 1u;
        }
    }
    while (!newly_light_cols.empty() || !singleton_stk.empty()) {
        if (!newly_light_cols.empty()) rebuild_newly_light();
        purge_singletons();
    }
    return total_elims;
}

// 2-core-preserving square trim: drops heaviest excess rows safely, then uses cascade-aware
// 2-core trim if needed so zero unpurged singletons are created and nrows == ncols + nsm.
static void square_trim_2core(
    std::vector<size_t>& keep,
    const std::vector<std::vector<SparseEntry>>& srows,
    size_t nsm)
{
    std::unordered_map<uint32_t, uint32_t> cdeg;
    cdeg.reserve(keep.size() * 2u);
    for (size_t i : keep) for (const auto& e : srows[i]) ++cdeg[e.col];
    uint32_t ncols = static_cast<uint32_t>(cdeg.size());
    size_t target = static_cast<size_t>(ncols) + nsm;
    if (keep.size() < target) {
        throw std::runtime_error("insufficient rows for square augmented matrix");
    }
    if (keep.size() == target) return;

    // Compact live rows to local [0..n_keep) and columns to [0..ncols) for fast cascade simulation.
    const size_t n_keep = keep.size();
    std::unordered_map<uint32_t, uint32_t> cmap;
    cmap.reserve(ncols);
    std::vector<uint32_t> deg(ncols, 0u);
    std::vector<std::vector<uint32_t>> lrows(n_keep);
    for (size_t li = 0; li < n_keep; ++li) {
        const auto& sr = srows[keep[li]];
        lrows[li].reserve(sr.size());
        for (const auto& e : sr) {
            auto [it, ins] = cmap.emplace(e.col, static_cast<uint32_t>(cmap.size()));
            uint32_t lc = it->second;
            lrows[li].push_back(lc);
            ++deg[lc];
        }
    }
    std::vector<uint32_t> init_deg = deg;
    std::vector<uint8_t> alive(n_keep, 1u);
    size_t alive_n = n_keep;
    size_t alive_cols = ncols;

    // Phase 1: Drop heaviest rows that only touch columns with deg >= 3 (zero singletons).
    std::vector<size_t> order(n_keep);
    for (size_t i = 0; i < n_keep; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return lrows[a].size() > lrows[b].size(); });
    for (size_t li : order) {
        if (alive_n <= alive_cols + nsm) break;
        bool safe = true;
        for (uint32_t lc : lrows[li]) if (deg[lc] < 3u) { safe = false; break; }
        if (safe) {
            alive[li] = 0u;
            --alive_n;
            for (uint32_t lc : lrows[li]) --deg[lc];
        }
    }

    // Phase 2: 2-core-preserving cascade trim when every remaining row touches >= 1 deg-2 column.
    if (alive_n > alive_cols + nsm) {
        std::vector<std::vector<size_t>> by_col(ncols);
        for (size_t li = 0; li < n_keep; ++li) {
            if (!alive[li]) continue;
            for (uint32_t lc : lrows[li]) by_col[lc].push_back(li);
        }
        std::vector<size_t> cands;
        for (size_t li = 0; li < n_keep; ++li) if (alive[li]) cands.push_back(li);
        std::sort(cands.begin(), cands.end(), [&](size_t a, size_t b) {
            size_t d2a = 0, d2b = 0;
            for (uint32_t lc : lrows[a]) if (deg[lc] == 2u) ++d2a;
            for (uint32_t lc : lrows[b]) if (deg[lc] == 2u) ++d2b;
            if (d2a != d2b) return d2a < d2b;
            return lrows[a].size() > lrows[b].size();
        });
        std::vector<int32_t> deg_delta(ncols, 0);
        std::vector<uint32_t> touched_cols;
        std::vector<size_t> sim_dead;
        std::vector<uint32_t> stk;
        for (size_t seed_li : cands) {
            if (alive_n <= alive_cols + nsm) break;
            if (!alive[seed_li]) continue;
            sim_dead.clear();
            touched_cols.clear();
            stk.clear();
            auto apply_dec = [&](uint32_t lc) {
                if (deg_delta[lc] == 0) touched_cols.push_back(lc);
                --deg_delta[lc];
                int32_t nd = static_cast<int32_t>(deg[lc]) + deg_delta[lc];
                if (nd == 1) stk.push_back(lc);
            };
            alive[seed_li] = 0u;
            sim_dead.push_back(seed_li);
            for (uint32_t lc : lrows[seed_li]) apply_dec(lc);
            while (!stk.empty()) {
                uint32_t ck = stk.back(); stk.pop_back();
                if (static_cast<int32_t>(deg[ck]) + deg_delta[ck] != 1) continue;
                for (size_t ri : by_col[ck]) {
                    if (!alive[ri]) continue;
                    alive[ri] = 0u;
                    sim_dead.push_back(ri);
                    for (uint32_t lc2 : lrows[ri]) apply_dec(lc2);
                    break;
                }
            }
            size_t new_alive_n = alive_n - sim_dead.size();
            size_t cols_lost = 0;
            for (uint32_t lc : touched_cols) {
                if (deg[lc] > 0u && static_cast<int32_t>(deg[lc]) + deg_delta[lc] == 0) ++cols_lost;
            }
            size_t new_alive_cols = alive_cols - cols_lost;
            if (new_alive_cols > 0 && new_alive_n >= new_alive_cols + nsm) {
                for (uint32_t lc : touched_cols) {
                    deg[lc] = static_cast<uint32_t>(static_cast<int32_t>(deg[lc]) + deg_delta[lc]);
                    deg_delta[lc] = 0;
                }
                alive_n = new_alive_n;
                alive_cols = new_alive_cols;
            } else {
                for (size_t ri : sim_dead) alive[ri] = 1u;
                for (uint32_t lc : touched_cols) deg_delta[lc] = 0;
            }
        }
    }

    std::vector<size_t> next_keep;
    next_keep.reserve(alive_n);
    for (size_t li = 0; li < n_keep; ++li) if (alive[li]) next_keep.push_back(keep[li]);
    keep.swap(next_keep);
    for (uint32_t lc = 0; lc < ncols; ++lc) {
        if (deg[lc] == 1u && init_deg[lc] >= 2u) {
            throw std::runtime_error("square_trim_2core: created an unpurged singleton column");
        }
    }
}

static int cmd_selftest() {
    auto check = [](bool cond, const char* msg) {
        if (!cond) throw std::runtime_error(std::string("selftest failed: ") + msg);
    };
    SmCtx ctx;
    SmScratch sc;
    Side0OkCtx s0_ctx;
    Side0Scratch s0_sc;
    // 1. C_2 signed folding + multiplicity + opposite-sign cancellation + fixed ideal drops + p==2 splitting
    auto r1 = fold_relation_c2_signed(3, 1, {2, 5, 7}, {11}, &s0_ctx, &s0_sc);
    check(r1.size() == 3, "r1 size");
    check(r1[0].first.side == 0 && r1[0].first.p == 5 && r1[0].first.r == 2 && r1[0].second == -1, "r1[0]");
    check(r1[1].first.side == 0 && r1[1].first.p == 7 && r1[1].first.r == 3 && r1[1].second == 1, "r1[1]");
    check(r1[2].first.side == 1 && r1[2].first.p == 11 && r1[2].first.r == 3 && r1[2].second == 1, "r1[2]");
    auto r_mult = fold_relation_c2_signed(3, 1, {5, 5}, {}, &s0_ctx, &s0_sc);
    check(r_mult.size() == 1 && r_mult[0].second == -2, "r_mult");
    auto r_pos = fold_relation_c2_signed(-3, 1, {5}, {}, &s0_ctx, &s0_sc);
    check(r_pos.size() == 1 && r_pos[0].second == 1, "r_pos");
    check(fold_relation_c2_signed(5, 5, {5}, {5}, &s0_ctx, &s0_sc).empty(), "projective drop");
    check(fold_relation_c2_signed(6, 1, {3}, {2}, &s0_ctx, &s0_sc).empty(), "r=0 drop");
    auto r2_18 = fold_relation_c2_signed(1, 8, {2}, {}, &s0_ctx, &s0_sc);
    check(r2_18.size() == 1 && r2_18[0].first.side == 0 && r2_18[0].first.p == 2 && r2_18[0].first.r == 0 && r2_18[0].second == 1, "p=2 (1,8)");
    auto r2_38 = fold_relation_c2_signed(3, 8, {2}, {}, &s0_ctx, &s0_sc);
    check(r2_38.size() == 1 && r2_38[0].first.side == 0 && r2_38[0].first.p == 2 && r2_38[0].first.r == 0 && r2_38[0].second == -3, "p=2 (3,8)");
    auto r2_58 = fold_relation_c2_signed(5, 8, {2}, {}, &s0_ctx, &s0_sc);
    check(r2_58.size() == 1 && r2_58[0].first.side == 0 && r2_58[0].first.p == 2 && r2_58[0].first.r == 0 && r2_58[0].second == 2, "p=2 (5,8)");
    auto r2_n18 = fold_relation_c2_signed(-1, 8, {2}, {}, &s0_ctx, &s0_sc);
    check(r2_n18.size() == 1 && r2_n18[0].first.side == 0 && r2_n18[0].first.p == 2 && r2_n18[0].first.r == 0 && r2_n18[0].second == -1, "p=2 (-1,8)");

    // 2. Bit-for-bit parity with filter_ss384.py on (17, 5), (23, 11), (-17, 5)
    SmVec s17, s23, sn17;
    compute_sm_odd(ctx, 17, 5, s17, sc);
    compute_sm_odd(ctx, 23, 11, s23, sc);
    compute_sm_odd(ctx, -17, 5, sn17, sc);
    check(s17.v[0].to_hex_prefixed() == "0x1059902f83a7e311b6c4d4cedb7a18f6a3916fb7c30fccf2ee682f4ddd893ce79f93d88096566b807d24c4bc04d08c96", "s17[0]");
    check(s17.v[1].to_hex_prefixed() == "0x18d65a547d75548aae8f43321311d26d91691ad5d9fda059e3be086da4324f8209408d676551e9b459b1c1d3a4e70d97", "s17[1]");
    check(s17.v[2].to_hex_prefixed() == "0x10124b09a9389b6324e393235536189da42688e0051e19c0da3c73e97935fe3affc90835b8d8c52d069a5f025ca05372", "s17[2]");
    check(s23.v[0].to_hex_prefixed() == "0x2c91282b7429effde3a4a2a8647e0c9937ca92e1df8d401995358b6700f60286d21f0ff4c51979d69f64ef6aa53b8bcc", "s23[0]");
    check(s23.v[1].to_hex_prefixed() == "0x22b6801a5558dbbba0e0e6ac8541853f5f990b79edaa3e5535e4f6d9483285550220c55f4dd11c87e22e7c913dc108e9", "s23[1]");
    check(s23.v[2].to_hex_prefixed() == "0xbaf8ec0230b46daa43e93d610f35f18fcc2193b2be532e949abc1cb7eaeb10ada3ce8dccff9184a8acb5d6f43e2f66f", "s23[2]");
    check(sn17.v[0].to_hex_prefixed() == "0x1e61749b9e752a70c915f2efbb7ac5a0e7dac4a1e097bd81844a79de595c149b63e59a18bec9159ed97a5af2d83bbc4d", "sn17[0]");
    check(sn17.v[1].to_hex_prefixed() == "0x15e4aa76a4a7b8f7d14b848c83e30c29fa031983c9a9ea1a8ef4a0be92b30200fa38e531efcd976afced5ddb38253b4c", "sn17[1]");
    check(sn17.v[2].to_hex_prefixed() == "0x1ea8b9c178e4721f5af7349b41bec5f9e745ab799e8970b398763542bdaf534803b06a639c46bbf25004c0ac806bf571", "sn17[2]");

    // 3. Reject non-invertible (0, 0)
    bool threw = false;
    try { SmVec bad; compute_sm_odd(ctx, 0, 0, bad, sc); } catch (const std::exception&) { threw = true; }
    check(threw, "non-invertible (0,0)");

    // 4. Optional sub-LPB filter predicate helper
    auto passes_lpb_cut = [](const std::vector<uint64_t>& p0, const std::vector<uint64_t>& p1,
                             uint64_t lim0, uint64_t lim1) -> bool {
        if (lim0 > 0ULL) for (uint64_t p : p0) if (p > lim0) return false;
        if (lim1 > 0ULL) for (uint64_t p : p1) if (p > lim1) return false;
        return true;
    };
    check(passes_lpb_cut({2, 100}, {50}, 128, 64), "sub-LPB keep");
    check(!passes_lpb_cut({2, 129}, {50}, 128, 64), "sub-LPB drop s0");
    check(!passes_lpb_cut({2, 100}, {65}, 128, 64), "sub-LPB drop s1");

    // 5. Markowitz regression test: col_heavy cleared when mdeg drops <= max_deg & purge_singletons cascade
    {
        // Col 0 starts with deg 4 > max_deg=3 (col_heavy=1).
        // Col 5 is an initial singleton in row 6, whose purge drops col 7 from deg 3 -> deg 2 (cascade!).
        // Eliminating col 6 cancels col 0 in rows 4+5, dropping col 0 from deg 4 -> deg 2 (weight 1 in rows 1,3),
        // which MUST clear col_heavy[0] and eliminate col 0!
        std::vector<std::vector<SparseEntry>> test_rows = {
            {{0, 1}, {1, 1}, {3, 1}},          // 0: col 1 elim merges 0+1 -> {0:1, 3:1, 4:1}
            {{1, -1}, {4, 1}},                 // 1
            {{0, 1}, {2, 1}, {3, 1}},          // 2: col 2 elim merges 2+3 -> {0:1, 3:1, 4:1}
            {{2, -1}, {4, -1}},                // 3: -> {0:1, 3:1, 4:-1} (distinct from row 1!)
            {{0, 1}, {3, 1}, {6, 1}},          // 4: col 6 elim merges 4+5 -> {3:1, 4:1} (cancels col 0!)
            {{0, -1}, {4, 1}, {6, -1}},        // 5
            {{3, 1}, {4, 1}, {5, 1}, {7, 1}},  // 6: col 5 singleton -> purged, drops col 7 to deg 2!
            {{3, 1}, {7, 1}},                  // 7
            {{4, 1}, {7, -1}},                 // 8
            {{3, 1}, {4, -1}},                 // 9
            {{3, 1}, {4, 1}},                  // 10
        };
        std::vector<SmVec> test_sms(test_rows.size());
        for (size_t i = 0; i < test_rows.size(); ++i) {
            test_sms[i].v[0].set_i64(static_cast<int64_t>(i + 1));
        }
        std::vector<uint8_t> test_alive(test_rows.size(), 1u);
        std::vector<uint32_t> test_deg(8, 0u);
        for (const auto& r : test_rows) for (const auto& e : r) ++test_deg[e.col];
        check(test_deg[0] == 4u && test_deg[5] == 1u && test_deg[7] == 3u, "markowitz test setup");
        run_markowitz_pq(test_rows, test_sms, test_alive, 8u, test_deg, 3u, 20u, ctx.N.v);
        for (uint32_t c = 0; c < 8u; ++c) {
            check(test_deg[c] != 1u, "no unpurged singleton after run_markowitz_pq");
        }
        check(test_deg[5] == 0u, "initial singleton col 5 purged");
        check(test_deg[7] == 0u, "purge_singletons cascade col 7 eliminated");
        check(test_deg[0] == 0u, "formerly-heavy col 0 cleared and eliminated");
    }

    // 5b. Regression test: heavy->singleton->heavy->deg2 re-entry when PQ becomes empty (p=17 -> p=19 -> p=23 cascade)
    {
        // max_deg = 2.
        // col 0 (p=17): deg 3 (rows 0, 1, 2) -> heavy!
        // col 1 (p=19): deg 3 (rows 2, 3, 4) -> heavy!
        // col 2 (p=23): deg 2 (rows 0, 1) -> light, in PQ!
        // cols 3, 4 (p=29, 31): dense core (rows 2..7) so rows 3, 4 survive after col 1 drops to deg 2.
        // Step 1: eliminate col 2 (merges rows 0+1, cancelling col 0!) -> col 0 drops from deg 3 -> deg 1 (in row 2, queued in newly_light_cols), PQ is now EMPTY!
        // Step 2: rebuild_newly_light clears col 0 -> purge_singletons removes row 2 -> col 1 drops from deg 3 -> deg 2 (in rows 3, 4, queued in newly_light_cols)!
        // Step 3: loop MUST continue rebuilding newly_light_cols, re-enter PQ, and eliminate col 1!
        std::vector<std::vector<SparseEntry>> casc_rows = {
            {{0, 1}, {2, 1}, {3, 1}},          // 0: col 2 elim cancels col 0 via row 1
            {{0, -1}, {2, -1}, {4, 1}},        // 1
            {{0, 1}, {1, 1}, {3, 1}},          // 2: purged when col 0 becomes singleton -> drops col 1 to deg 2!
            {{1, 1}, {3, 1}, {4, 1}},          // 3
            {{1, -1}, {3, -1}, {4, 1}},        // 4
            {{3, 1}, {4, 1}},                  // 5
            {{3, 1}, {4, -1}},                 // 6
        };
        std::vector<SmVec> casc_sms(casc_rows.size());
        for (size_t i = 0; i < casc_rows.size(); ++i) casc_sms[i].v[0].set_i64(static_cast<int64_t>(i + 1));
        std::vector<uint8_t> casc_alive(casc_rows.size(), 1u);
        std::vector<uint32_t> casc_deg(5, 0u);
        for (const auto& r : casc_rows) for (const auto& e : r) ++casc_deg[e.col];
        check(casc_deg[0] == 3u && casc_deg[1] == 3u && casc_deg[2] == 2u, "heavy cascade setup");
        run_markowitz_pq(casc_rows, casc_sms, casc_alive, 5u, casc_deg, 2u, 20u, ctx.N.v);
        check(casc_deg[2] == 0u, "col 2 eliminated");
        check(casc_deg[0] == 0u, "col 0 heavy->singleton purged");
        check(casc_deg[1] == 0u, "col 1 heavy->deg2 re-entered PQ and eliminated");
    }

    // 6. square_trim_2core regression test on deg-2-locked matrix (every row touches a deg-2 col)
    {
        std::vector<std::vector<SparseEntry>> lock_rows = {
            {{0, 1}, {4, 1}}, {{0, 1}, {5, 1}},
            {{1, 1}, {4, 1}}, {{1, 1}, {5, 1}},
            {{2, 1}, {4, 1}}, {{2, 1}, {5, 1}},
            {{3, 1}, {4, 1}}, {{3, 1}, {5, 1}},
            {{6, 1}, {4, 1}}, {{6, 1}, {5, 1}},
            {{7, 1}, {4, 1}}, {{7, 1}, {5, 1}},
        };
        std::vector<size_t> lock_keep(lock_rows.size());
        for (size_t i = 0; i < lock_rows.size(); ++i) lock_keep[i] = i;
        square_trim_2core(lock_keep, lock_rows, SS384_NSM);
        std::unordered_map<uint32_t, uint32_t> fdeg;
        for (size_t ri : lock_keep) for (const auto& e : lock_rows[ri]) ++fdeg[e.col];
        check(lock_keep.size() == fdeg.size() + SS384_NSM, "square_trim_2core exact square count");
        for (const auto& kv : fdeg) check(kv.second >= 2u, "square_trim_2core zero singletons");
    }

    printf("[PASS] filter_ss384.cpp selftest: C_2 signed folding (incl. p=2), Markowitz PQ/col_heavy, 2-core trim & 3-odd-SM parity!\n");
    return 0;
}

// Shell-free line reader supporting plain text files and .gz shards (via fork/execvp gzip -dc).
class ShardLineReader {
    std::ifstream ifs_;
    FILE* gfp_ = nullptr;
    pid_t pid_ = -1;
    std::string path_;
    char* gz_line_ = nullptr;
    size_t gz_cap_ = 0;
    bool is_gz_ = false;

public:
    explicit ShardLineReader(const std::string& path) : path_(path) {
        is_gz_ = path.size() >= 3 && path.compare(path.size() - 3, 3, ".gz") == 0;
        if (!is_gz_) {
            ifs_.open(path);
            if (!ifs_) throw std::runtime_error("cannot open input: " + path);
            return;
        }
        int fds[2];
        if (::pipe(fds) != 0) throw std::runtime_error("pipe() failed for " + path);
        pid_t pid = ::fork();
        if (pid < 0) {
            ::close(fds[0]);
            ::close(fds[1]);
            throw std::runtime_error("fork() failed for " + path);
        }
        if (pid == 0) {
            ::close(fds[0]);
            if (fds[1] != STDOUT_FILENO) {
                if (::dup2(fds[1], STDOUT_FILENO) < 0) _exit(127);
                ::close(fds[1]);
            }
            char* const args[] = {const_cast<char*>("gzip"), const_cast<char*>("-dc"),
                                  const_cast<char*>("--"), const_cast<char*>(path_.c_str()), nullptr};
            ::execvp("gzip", args);
            _exit(127);
        }
        ::close(fds[1]);
        pid_ = pid;
        gfp_ = ::fdopen(fds[0], "r");
        if (!gfp_) {
            ::close(fds[0]);
            int st = 0;
            while (::waitpid(pid_, &st, 0) < 0 && errno == EINTR) {}
            pid_ = -1;
            throw std::runtime_error("fdopen() failed for " + path);
        }
    }

    ShardLineReader(const ShardLineReader&) = delete;
    ShardLineReader& operator=(const ShardLineReader&) = delete;

    ~ShardLineReader() {
        std::free(gz_line_);
        gz_line_ = nullptr;
        gz_cap_ = 0;
        if (gfp_) {
            std::fclose(gfp_);
            gfp_ = nullptr;
        }
        if (pid_ > 0) {
            int st = 0;
            while (::waitpid(pid_, &st, 0) < 0 && errno == EINTR) {}
            pid_ = -1;
        }
    }

    bool getline(std::string& out) {
        if (!is_gz_) return static_cast<bool>(std::getline(ifs_, out));
        ssize_t n = ::getline(&gz_line_, &gz_cap_, gfp_);
        if (n < 0) {
            if (std::ferror(gfp_) || !std::feof(gfp_)) {
                throw std::runtime_error("I/O error reading gzip stream: " + path_);
            }
            return false;
        }
        if (n > 0 && gz_line_[n - 1] == '\n') --n;
        out.assign(gz_line_, static_cast<size_t>(n));
        return true;
    }

    void finish() {
        if (!is_gz_) {
            if (ifs_.bad()) throw std::runtime_error("I/O error reading input: " + path_);
            ifs_.close();
            return;
        }
        if (gfp_) {
            const bool err = std::ferror(gfp_) != 0;
            std::fclose(gfp_);
            gfp_ = nullptr;
            if (err) throw std::runtime_error("I/O error reading gzip stream: " + path_);
        }
        if (pid_ > 0) {
            int st = 0;
            while (::waitpid(pid_, &st, 0) < 0) {
                if (errno != EINTR) throw std::runtime_error("waitpid() failed for " + path_);
            }
            pid_ = -1;
            if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
                throw std::runtime_error("gzip -dc failed on " + path_);
            }
        }
    }
};

static int cmd_build(int argc, char** argv) {
    std::vector<std::string> inputs;
    std::string mat_out, sm_out, col_map_out;
    bool has_col_map_out = false;
    size_t max_rels = 0;
    size_t max_weight = 80;
    size_t lpb0_cut = 0;
    size_t lpb1_cut = 0;
    bool do_merge = true;
    bool do_markowitz = false;
    bool has_max_deg = false;
    bool has_cull_frac = false;
    size_t max_deg = 24;
    double cull_frac = 0.0;
    bool do_trim = true;
    int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));

    auto parse_size_strict = [](const char* raw, const char* name) -> size_t {
        std::string s(raw ? raw : "");
        if (s.empty()) throw std::invalid_argument(std::string("empty ") + name);
        for (char c : s) if (c < '0' || c > '9') throw std::invalid_argument(std::string("invalid ") + name + ": " + s);
        size_t pos = 0;
        unsigned long long v = 0ULL;
        try { v = std::stoull(s, &pos, 10); } catch (const std::exception&) {
            throw std::invalid_argument(std::string("out-of-range ") + name + ": " + s);
        }
        if (pos != s.size()) throw std::invalid_argument(std::string("invalid ") + name + ": " + s);
        return static_cast<size_t>(v);
    };
    auto parse_double_strict = [](const char* raw, const char* name) -> double {
        std::string s(raw ? raw : "");
        if (s.empty() || !(s[0] >= '0' && s[0] <= '9')) {
            throw std::invalid_argument(std::string("invalid ") + name + " (expected decimal in [0, 1)): " + s);
        }
        bool seen_dot = false;
        for (char c : s) {
            if (c >= '0' && c <= '9') continue;
            if (c == '.' && !seen_dot) { seen_dot = true; continue; }
            throw std::invalid_argument(std::string("invalid ") + name + " (expected decimal in [0, 1)): " + s);
        }
        errno = 0;
        char* end = nullptr;
        double v = std::strtod(s.c_str(), &end);
        if (errno == ERANGE || !end || *end != '\0' || !(v >= 0.0 && v < 1.0)) {
            throw std::invalid_argument(std::string("invalid ") + name + " (expected [0, 1)): " + s);
        }
        return v;
    };

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* f) -> const char* {
            if (i + 1 >= argc) throw std::invalid_argument(std::string("missing value for ") + f);
            return argv[++i];
        };
        if (a == "--mat-out") mat_out = need("--mat-out");
        else if (a == "--sm-out") sm_out = need("--sm-out");
        else if (a == "--col-map-out") {
            col_map_out = need("--col-map-out");
            if (col_map_out.empty()) throw std::invalid_argument("--col-map-out must not be empty");
            has_col_map_out = true;
        }
        else if (a == "--max-rels") max_rels = parse_size_strict(need("--max-rels"), "--max-rels");
        else if (a == "--max-weight") max_weight = parse_size_strict(need("--max-weight"), "--max-weight");
        else if (a == "--lpb0-cut") {
            lpb0_cut = parse_size_strict(need("--lpb0-cut"), "--lpb0-cut");
            if (lpb0_cut > 62) throw std::invalid_argument("--lpb0-cut must be in 0..62");
        }
        else if (a == "--lpb1-cut") {
            lpb1_cut = parse_size_strict(need("--lpb1-cut"), "--lpb1-cut");
            if (lpb1_cut > 62) throw std::invalid_argument("--lpb1-cut must be in 0..62");
        }
        else if (a == "--markowitz") do_markowitz = true;
        else if (a == "--max-deg") {
            max_deg = parse_size_strict(need("--max-deg"), "--max-deg");
            if (max_deg < 2 || max_deg > 64) throw std::invalid_argument("--max-deg must be in 2..64");
            has_max_deg = true;
        }
        else if (a == "--cull-frac") {
            cull_frac = parse_double_strict(need("--cull-frac"), "--cull-frac");
            has_cull_frac = true;
        }
        else if (a == "--threads") {
            size_t tv = parse_size_strict(need("--threads"), "--threads");
            if (tv == 0 || tv > 1024) throw std::invalid_argument("--threads must be in 1..1024");
            threads = static_cast<int>(tv);
        }
        else if (a == "--no-merge") do_merge = false;
        else if (a == "--no-trim") do_trim = false;
        else if (!a.empty() && a[0] != '-') inputs.push_back(a);
        else { fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 2; }
    }
    if (inputs.empty() || mat_out.empty() || sm_out.empty() || threads <= 0) {
        fprintf(stderr, "Usage: %s build <rels[.gz]...> --mat-out <m> --sm-out <s> [--col-map-out <c>] [--max-rels N] [--max-weight W] [--lpb0-cut B0] [--lpb1-cut B1] [--markowitz] [--max-deg D] [--cull-frac F] [--threads T] [--no-merge] [--no-trim]\n", argv[0]);
        return 2;
    }
    if ((has_max_deg || has_cull_frac) && (!do_markowitz || !do_merge || max_weight == 0)) {
        throw std::invalid_argument("--max-deg and --cull-frac require --markowitz with merge enabled (--max-weight > 0)");
    }

    // 1. Load, C_2-dedup, and fold into compact flat CSR (avoids per-row/per-col heap overhead at 300M rels).
    std::unordered_set<PairKey, PairKeyHash> seen_ab;
    std::unordered_map<ColKey, uint32_t, ColKeyHash> col_id;
    std::vector<ColKey> col_keys;
    std::vector<int64_t> rel_a, rel_b;
    std::vector<uint64_t> row_ptr;
    std::vector<SparseEntry> entries;
    row_ptr.push_back(0ULL);
    std::vector<uint64_t> p0, p1;
    const uint64_t lim0 = (lpb0_cut > 0) ? (1ULL << lpb0_cut) : 0ULL;
    const uint64_t lim1 = (lpb1_cut > 0) ? (1ULL << lpb1_cut) : 0ULL;
    uint64_t raw_cnt = 0, dup_cnt = 0, lpb_drop_cnt = 0;
    const bool keep_col_keys = has_col_map_out;

    Side0OkCtx s0_ctx;
    Side0Scratch s0_sc;
    std::string line;
    for (const auto& path : inputs) {
        ShardLineReader reader(path);
        bool hit_cap = false;
        while (reader.getline(line)) {
            int64_t a = 0, b = 0;
            if (!parse_rel_line(line, a, b, p0, p1)) continue;
            ++raw_cnt;
            if (lim0 > 0ULL || lim1 > 0ULL) {
                bool ok = true;
                if (lim0 > 0ULL) for (uint64_t p : p0) if (p > lim0) { ok = false; break; }
                if (ok && lim1 > 0ULL) for (uint64_t p : p1) if (p > lim1) { ok = false; break; }
                if (!ok) { ++lpb_drop_cnt; continue; }
            }
            PairKey pk{abs_i64(a), abs_i64(b)};
            if (!seen_ab.insert(pk).second) { ++dup_cnt; continue; }
            auto folded = fold_relation_c2_signed(a, b, p0, p1, &s0_ctx, &s0_sc);
            if (folded.empty()) continue;
            if (rel_a.size() >= UINT32_MAX) throw std::overflow_error("relation count exceeds uint32");
            for (const auto& kv : folded) {
                auto it = col_id.find(kv.first);
                uint32_t id = 0;
                if (it == col_id.end()) {
                    if (col_id.size() >= UINT32_MAX) throw std::overflow_error("column count exceeds uint32");
                    id = static_cast<uint32_t>(col_id.size());
                    col_id.emplace(kv.first, id);
                    if (keep_col_keys) col_keys.push_back(kv.first);
                } else {
                    id = it->second;
                }
                entries.push_back({id, kv.second});
            }
            rel_a.push_back(a);
            rel_b.push_back(b);
            row_ptr.push_back(static_cast<uint64_t>(entries.size()));
            if (max_rels > 0 && rel_a.size() >= max_rels) { hit_cap = true; break; }
        }
        if (!hit_cap) reader.finish();
        if (hit_cap) break;
    }
    const uint32_t max_col = static_cast<uint32_t>(col_id.size());
    seen_ab.clear();
    std::unordered_set<PairKey, PairKeyHash>().swap(seen_ab);
    col_id.clear();
    std::unordered_map<ColKey, uint32_t, ColKeyHash>().swap(col_id);

    // 2. Flat CSR iterative 2-core singleton purge (uint64_t offsets handle >4B edges cleanly)
    const size_t n_rels = rel_a.size();
    std::vector<uint8_t> alive(n_rels, 1u);
    std::vector<uint32_t> deg(max_col, 0u);
    for (const auto& e : entries) ++deg[e.col];
    std::vector<uint64_t> col_ptr(static_cast<size_t>(max_col) + 1u, 0ULL);
    for (uint32_t c = 0; c < max_col; ++c) col_ptr[static_cast<size_t>(c) + 1u] = col_ptr[c] + deg[c];
    std::vector<uint32_t> col_rows(entries.size());
    std::vector<uint64_t> cur = col_ptr;
    for (size_t i = 0; i < n_rels; ++i) {
        const uint32_t ri = static_cast<uint32_t>(i);
        for (uint64_t p = row_ptr[i]; p < row_ptr[i + 1u]; ++p) {
            col_rows[cur[entries[p].col]++] = ri;
        }
    }
    std::vector<uint64_t>().swap(cur);
    std::vector<uint32_t> stack;
    std::vector<uint8_t> in_stack(max_col, 0u);
    for (uint32_t c = 0; c < max_col; ++c) {
        if (deg[c] == 1u) { stack.push_back(c); in_stack[c] = 1u; }
    }
    while (!stack.empty()) {
        uint32_t c = stack.back(); stack.pop_back();
        if (deg[c] != 1u) continue;
        for (uint64_t cp = col_ptr[c]; cp < col_ptr[static_cast<size_t>(c) + 1u]; ++cp) {
            const uint32_t ri = col_rows[cp];
            if (!alive[ri]) continue;
            alive[ri] = 0u;
            for (uint64_t rp = row_ptr[ri]; rp < row_ptr[static_cast<size_t>(ri) + 1u]; ++rp) {
                const uint32_t ec = entries[rp].col;
                if (deg[ec] > 0u) --deg[ec];
                if (deg[ec] == 1u && !in_stack[ec]) {
                    in_stack[ec] = 1u;
                    stack.push_back(ec);
                }
            }
        }
    }
    std::vector<uint32_t>().swap(col_rows);
    std::vector<uint64_t>().swap(col_ptr);
    std::vector<uint32_t>().swap(deg);
    std::vector<uint8_t>().swap(in_stack);
    std::vector<uint32_t>().swap(stack);

    std::vector<int64_t> sa, sb;
    std::vector<std::vector<SparseEntry>> srows;
    for (size_t i = 0; i < n_rels; ++i) {
        if (!alive[i]) continue;
        sa.push_back(rel_a[i]);
        sb.push_back(rel_b[i]);
        const uint64_t beg = row_ptr[i], end = row_ptr[i + 1u];
        srows.emplace_back(entries.begin() + static_cast<std::ptrdiff_t>(beg),
                           entries.begin() + static_cast<std::ptrdiff_t>(end));
    }
    std::vector<SparseEntry>().swap(entries);
    std::vector<uint64_t>().swap(row_ptr);
    std::vector<int64_t>().swap(rel_a);
    std::vector<int64_t>().swap(rel_b);
    std::vector<uint8_t>().swap(alive);
    printf("[filter_ss384.cpp] raw=%llu lpb_drop=%llu dups=%llu uniq=%zu after_purge=%zu\n",
           static_cast<unsigned long long>(raw_cnt), static_cast<unsigned long long>(lpb_drop_cnt),
           static_cast<unsigned long long>(dup_cnt), n_rels, srows.size());
    if (srows.empty()) throw std::runtime_error("no relations survived singleton purge");

    // 3. Multi-threaded GMP odd Schirokauer maps (3 cols) on surviving rows only
    SmCtx ctx;
    std::vector<SmVec> sms(srows.size());
    std::atomic<size_t> next_i{0};
    std::atomic<int> err_flag{0};
    std::string err_msg;
    std::mutex err_mtx;
    const int nthr = std::min(threads, static_cast<int>(std::max<size_t>(1, srows.size())));
    {
        std::vector<std::jthread> workers;
        workers.reserve(static_cast<size_t>(nthr));
        for (int t = 0; t < nthr; ++t) {
            workers.emplace_back([&]() {
                try {
                    SmScratch sc;
                    for (;;) {
                        size_t i = next_i.fetch_add(1, std::memory_order_relaxed);
                        if (i >= srows.size()) break;
                        compute_sm_odd(ctx, sa[i], sb[i], sms[i], sc);
                    }
                } catch (const std::exception& e) {
                    std::lock_guard<std::mutex> lk(err_mtx);
                    if (!err_flag.exchange(1)) err_msg = e.what();
                }
            });
        }
    }
    if (err_flag.load()) throw std::runtime_error(err_msg);

    // 4. Optional merge: default single-pass deg-2 (bit-for-bit parity with filter_ss384.py),
    //    or --markowitz multi-pass unit-weight Markowitz merge (deg 2..max_deg) + excess-safe heavy-row cull.
    std::vector<uint8_t> r_alive(srows.size(), 1u);
    if (do_merge && max_weight > 0 && do_markowitz) {
        // Compact surviving columns to dense [0..m_ncols) for fast vector-indexed Markowitz.
        std::vector<uint32_t> m_active;
        {
            std::unordered_set<uint32_t> seen;
            seen.reserve(srows.size() * 2u);
            for (const auto& r : srows) for (const auto& e : r) seen.insert(e.col);
            m_active.assign(seen.begin(), seen.end());
            std::sort(m_active.begin(), m_active.end());
        }
        const uint32_t m_ncols = static_cast<uint32_t>(m_active.size());
        std::unordered_map<uint32_t, uint32_t> m_map;
        m_map.reserve(m_ncols);
        for (uint32_t i = 0; i < m_ncols; ++i) m_map[m_active[i]] = i;
        if (keep_col_keys) {
            std::vector<ColKey> next_keys;
            next_keys.reserve(m_ncols);
            for (uint32_t old_c : m_active) next_keys.push_back(col_keys[old_c]);
            col_keys.swap(next_keys);
        }
        std::vector<uint32_t>().swap(m_active);

        std::vector<uint32_t> mdeg(m_ncols, 0u);
        for (uint32_t i = 0; i < static_cast<uint32_t>(srows.size()); ++i) {
            auto& r = srows[i];
            for (auto& e : r) {
                e.col = m_map[e.col];
                ++mdeg[e.col];
            }
            std::sort(r.begin(), r.end(), [](const auto& x, const auto& y) { return x.col < y.col; });
        }
        std::unordered_map<uint32_t, uint32_t>().swap(m_map);

        // Optional excess-preserving heavy-row cull before Markowitz (keeps all col degrees >= 2).
        size_t live_rows = srows.size();
        size_t live_cols = 0;
        for (uint32_t c = 0; c < m_ncols; ++c) if (mdeg[c] > 0u) ++live_cols;
        if (cull_frac > 0.0 && live_rows > live_cols + SS384_NSM) {
            const size_t init_excess = live_rows - (live_cols + SS384_NSM);
            const size_t drop_budget = static_cast<size_t>(static_cast<double>(init_excess) * cull_frac);
            std::vector<uint32_t> order(srows.size());
            for (uint32_t i = 0; i < static_cast<uint32_t>(srows.size()); ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                return srows[a].size() > srows[b].size();
            });
            size_t dropped_cull = 0;
            for (uint32_t ri : order) {
                if (dropped_cull >= drop_budget) break;
                if (!r_alive[ri]) continue;
                bool safe = true;
                for (const auto& e : srows[ri]) {
                    if (mdeg[e.col] < 3u) { safe = false; break; }
                }
                if (!safe) continue;
                r_alive[ri] = 0u;
                for (const auto& e : srows[ri]) --mdeg[e.col];
                std::vector<SparseEntry>().swap(srows[ri]);
                --live_rows;
                ++dropped_cull;
            }
            printf("[filter_ss384.cpp] cull_excess: dropped=%zu of budget=%zu (init_excess=%zu, rows=%zu, cols=%zu)\n",
                   dropped_cull, drop_budget, init_excess, live_rows, live_cols);
        }

        const auto t_mkw0 = std::chrono::steady_clock::now();
        const size_t total_elims = run_markowitz_pq(srows, sms, r_alive, m_ncols, mdeg, max_deg, max_weight, ctx.N.v);
        const double mkw_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mkw0).count();
        printf("[filter_ss384.cpp] markowitz: elims=%zu (max_deg=%zu, max_weight=%zu, %.1f ms)\n",
               total_elims, max_deg, max_weight, mkw_ms);
    } else if (do_merge && max_weight > 0) {
        std::unordered_map<uint32_t, std::unordered_set<uint32_t>> mcol;
        for (uint32_t i = 0; i < static_cast<uint32_t>(srows.size()); ++i) {
            for (const auto& e : srows[i]) mcol[e.col].insert(i);
        }
        std::vector<uint32_t> keys;
        keys.reserve(mcol.size());
        for (const auto& kv : mcol) keys.push_back(kv.first);
        std::sort(keys.begin(), keys.end());
        Mpz tmp_sm;
        for (uint32_t k : keys) {
            auto& idxs = mcol[k];
            std::vector<uint32_t> live;
            for (uint32_t i : idxs) if (r_alive[i]) live.push_back(i);
            if (live.size() != 2u) continue;
            uint32_t i0 = live[0], i1 = live[1];
            auto find_w = [](const std::vector<SparseEntry>& r, uint32_t col) -> int32_t {
                for (const auto& e : r) if (e.col == col) return e.val;
                return 0;
            };
            int32_t w0 = find_w(srows[i0], k), w1 = find_w(srows[i1], k);
            if (std::abs(w0) != 1 || std::abs(w1) != 1) continue;
            std::vector<SparseEntry> merged;
            merged.reserve(srows[i0].size() + srows[i1].size());
            for (const auto& e : srows[i1]) merged.push_back({e.col, w0 * e.val});
            for (const auto& e : srows[i0]) merged.push_back({e.col, -w1 * e.val});
            std::sort(merged.begin(), merged.end(), [](const auto& x, const auto& y) { return x.col < y.col; });
            std::vector<SparseEntry> compact;
            for (const auto& e : merged) {
                if (!compact.empty() && compact.back().col == e.col) compact.back().val += e.val;
                else compact.push_back(e);
            }
            compact.erase(std::remove_if(compact.begin(), compact.end(),
                [](const auto& e) { return e.val == 0; }), compact.end());
            if (compact.empty() || compact.size() > max_weight) continue;
            bool big_w = false;
            for (const auto& e : compact) if (std::abs(e.val) > 1000) big_w = true;
            if (big_w) continue;
            for (int s = 0; s < SS384_NSM; ++s) {
                mpz_mul_si(tmp_sm.v, sms[i1].v[s].v, w0);
                mpz_set(sms[i1].v[s].v, tmp_sm.v);
                mpz_mul_si(tmp_sm.v, sms[i0].v[s].v, w1);
                mpz_sub(sms[i1].v[s].v, sms[i1].v[s].v, tmp_sm.v);
                mpz_mod(sms[i1].v[s].v, sms[i1].v[s].v, ctx.N.v);
            }
            for (const auto& e : srows[i1]) mcol[e.col].erase(i1);
            for (const auto& e : compact) mcol[e.col].insert(i1);
            srows[i1] = std::move(compact);
            r_alive[i0] = 0u;
        }
    }

    std::vector<size_t> keep;
    for (size_t i = 0; i < srows.size(); ++i) if (r_alive[i] && !srows[i].empty()) keep.push_back(i);
    if (do_merge && max_weight > 0) printf("[filter_ss384.cpp] after_merge=%zu (max_weight=%zu)\n", keep.size(), max_weight);

    // 5. Safe 2-core-preserving square trim + column compaction
    if (do_trim) {
        square_trim_2core(keep, srows, SS384_NSM);
    }
    std::vector<uint32_t> active_cols;
    {
        std::unordered_set<uint32_t> seen;
        for (size_t i : keep) for (const auto& e : srows[i]) seen.insert(e.col);
        active_cols.assign(seen.begin(), seen.end());
        std::sort(active_cols.begin(), active_cols.end());
    }
    std::unordered_map<uint32_t, uint32_t> cmap;
    for (uint32_t i = 0; i < static_cast<uint32_t>(active_cols.size()); ++i) cmap[active_cols[i]] = i;
    uint32_t ncols = static_cast<uint32_t>(active_cols.size());
    if (do_trim && keep.size() != static_cast<size_t>(ncols) + SS384_NSM) {
        throw std::runtime_error("after trimming/compacting, matrix is non-square; pass --no-trim or collect more excess");
    }

    // 6. Export exact load_sparse_text + DenseSmMatrix<6>::save_sm_text files
    uint64_t nnz = 0;
    for (size_t i : keep) nnz += srows[i].size();
    {
        const auto d_mat = std::filesystem::path(mat_out).parent_path();
        if (!d_mat.empty()) std::filesystem::create_directories(d_mat);
        const auto d_sm = std::filesystem::path(sm_out).parent_path();
        if (!d_sm.empty()) std::filesystem::create_directories(d_sm);
    }
    std::ofstream fm(mat_out);
    if (!fm) throw std::runtime_error("cannot write " + mat_out);
    fm << "# ss-384 Even(4,2) C_2-signed folded matrix (nsm=" << SS384_NSM << ")\n";
    fm << keep.size() << " " << ncols << "\n";
    for (size_t i : keep) {
        auto r = srows[i];
        std::sort(r.begin(), r.end(), [&](const auto& x, const auto& y) { return cmap[x.col] < cmap[y.col]; });
        fm << r.size();
        for (const auto& e : r) {
            uint32_t nc = cmap[e.col];
            if (e.val == 1) fm << " " << nc;
            else fm << " " << nc << ":" << e.val;
        }
        fm << "\n";
    }
    fm.flush();
    if (!fm.good()) throw std::runtime_error("I/O error writing " + mat_out);

    std::ofstream fs(sm_out);
    if (!fs) throw std::runtime_error("cannot write " + sm_out);
    fs << "# ss-384 odd Schirokauer maps (side0: x; side1: x, x^3)\n";
    fs << keep.size() << " " << SS384_NSM << " 0x" << SS384_N_HEX << "\n";
    for (size_t i : keep) {
        for (int s = 0; s < SS384_NSM; ++s) {
            if (s > 0) fs << " ";
            fs << sms[i].v[s].to_hex_prefixed();
        }
        fs << "\n";
    }
    fs.flush();
    if (!fs.good()) throw std::runtime_error("I/O error writing " + sm_out);
    if (keep_col_keys) {
        const auto d_cm = std::filesystem::path(col_map_out).parent_path();
        if (!d_cm.empty()) std::filesystem::create_directories(d_cm);
        std::ofstream fc(col_map_out);
        if (!fc) throw std::runtime_error("cannot write " + col_map_out);
        fc << "# col_idx side p r (canonical C_2-folded orbit)\n";
        for (uint32_t i = 0; i < static_cast<uint32_t>(active_cols.size()); ++i) {
            const ColKey& k = col_keys[active_cols[i]];
            fc << i << " " << static_cast<unsigned>(k.side) << " " << k.p << " " << k.r << "\n";
        }
        fc.flush();
        if (!fc.good()) throw std::runtime_error("I/O error writing " + col_map_out);
    }
    printf("[filter_ss384.cpp] exported nrows=%zu ncols=%u nsm=%d nnz=%llu -> %s, %s%s\n",
           keep.size(), ncols, SS384_NSM, static_cast<unsigned long long>(nnz),
           mat_out.c_str(), sm_out.c_str(),
           keep_col_keys ? (", " + col_map_out).c_str() : "");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "selftest") return cmd_selftest();
        if (std::string(argv[1]) == "build") return cmd_build(argc, argv);
        fprintf(stderr, "Usage: %s [selftest | build <rels...> --mat-out <m> --sm-out <s> [--col-map-out <c>]]\n", argv[0]);
        return 2;
    } catch (const std::exception& e) {
        fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
