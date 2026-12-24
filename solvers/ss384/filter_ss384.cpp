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

static std::vector<std::pair<ColKey, int32_t>> fold_relation_c2_signed(
    int64_t a, int64_t b,
    const std::vector<uint64_t>& p0,
    const std::vector<uint64_t>& p1)
{
    std::vector<std::pair<ColKey, int32_t>> raw;
    raw.reserve(p0.size() + p1.size());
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

static int cmd_selftest() {
    auto check = [](bool cond, const char* msg) {
        if (!cond) throw std::runtime_error(std::string("selftest failed: ") + msg);
    };
    SmCtx ctx;
    SmScratch sc;
    // 1. C_2 signed folding + multiplicity + opposite-sign cancellation + fixed ideal drops
    auto r1 = fold_relation_c2_signed(3, 1, {2, 5, 7}, {11});
    check(r1.size() == 3, "r1 size");
    check(r1[0].first.side == 0 && r1[0].first.p == 5 && r1[0].first.r == 2 && r1[0].second == -1, "r1[0]");
    check(r1[1].first.side == 0 && r1[1].first.p == 7 && r1[1].first.r == 3 && r1[1].second == 1, "r1[1]");
    check(r1[2].first.side == 1 && r1[2].first.p == 11 && r1[2].first.r == 3 && r1[2].second == 1, "r1[2]");
    auto r_mult = fold_relation_c2_signed(3, 1, {5, 5}, {});
    check(r_mult.size() == 1 && r_mult[0].second == -2, "r_mult");
    auto r_pos = fold_relation_c2_signed(-3, 1, {5}, {});
    check(r_pos.size() == 1 && r_pos[0].second == 1, "r_pos");
    check(fold_relation_c2_signed(5, 5, {5}, {5}).empty(), "projective drop");
    check(fold_relation_c2_signed(6, 1, {3}, {2}).empty(), "r=0 drop");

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

    printf("[PASS] filter_ss384.cpp selftest: C_2 signed folding, sub-LPB predicate & bit-for-bit 3-odd-SM parity with Python!\n");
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
            auto folded = fold_relation_c2_signed(a, b, p0, p1);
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

        // Track incidence lists ONLY for columns with mdeg <= max_deg (bounds RAM strictly to O(max_deg * m_ncols)).
        std::vector<uint8_t> col_heavy(m_ncols, 0u);
        std::vector<std::vector<uint32_t>> col_rows(m_ncols);
        for (uint32_t c = 0; c < m_ncols; ++c) {
            if (mdeg[c] > max_deg) col_heavy[c] = 1u;
            else col_rows[c].reserve(mdeg[c]);
        }
        for (uint32_t i = 0; i < static_cast<uint32_t>(srows.size()); ++i) {
            for (const auto& e : srows[i]) {
                if (!col_heavy[e.col]) col_rows[e.col].push_back(i);
            }
        }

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

        // Helpers: exact binary search on sorted row, lazy live-row gather, incremental singleton purge.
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
            auto& cr = col_rows[c];
            size_t write = 0;
            for (size_t idx = 0; idx < cr.size(); ++idx) {
                uint32_t ri = cr[idx];
                if (!r_alive[ri] || seen_mark[ri] == mark_gen) continue;
                if (find_entry(srows[ri], c) == 0) continue;
                seen_mark[ri] = mark_gen;
                cr[write++] = ri;
                live_buf.push_back(ri);
            }
            cr.resize(write);
        };
        std::vector<uint32_t> singleton_stk;
        auto purge_singletons = [&]() -> size_t {
            size_t purged = 0;
            while (!singleton_stk.empty()) {
                uint32_t c = singleton_stk.back(); singleton_stk.pop_back();
                if (col_heavy[c] || mdeg[c] != 1u) continue;
                gather_live(c);
                if (live_buf.size() != 1u) continue;
                uint32_t ri = live_buf[0];
                if (!r_alive[ri]) continue;
                r_alive[ri] = 0u;
                for (const auto& e : srows[ri]) {
                    if (mdeg[e.col] > 0u) {
                        --mdeg[e.col];
                        if (!col_heavy[e.col] && mdeg[e.col] == 1u) singleton_stk.push_back(e.col);
                    }
                }
                std::vector<SparseEntry>().swap(srows[ri]);
                ++purged;
            }
            return purged;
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

        // Markowitz sweep: monotonic d_cap = 2 .. max_deg with incremental low-degree cascade queue
        // (avoids O(waves * max_deg * m_ncols) full rescans on multi-million-row matrices).
        size_t total_elims = 0;
        Mpz tmp_sm;
        std::vector<std::vector<SparseEntry>> cand_rows;
        std::vector<int64_t> cand_scales;
        std::vector<uint32_t> others;
        std::vector<uint32_t> cascade_q;
        std::vector<uint8_t> in_cascade(m_ncols, 0u);

        auto try_eliminate_col = [&](uint32_t k, size_t d_cap) -> bool {
            if (col_heavy[k] || mdeg[k] < 2u || mdeg[k] > d_cap) return false;
            gather_live(k);
            const size_t d = live_buf.size();
            if (d < 2u || d > d_cap) return false;

            // Pick lightest unit-weight (|w0| == 1) pivot row in column k to minimize fill-in.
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

            // Pre-check all (d - 1) eliminations atomically before mutating matrix or SMs.
            if (cand_rows.size() < d - 1u) cand_rows.resize(d - 1u);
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

            // Commit pivot elimination: r' = r - scale * piv_row (exact mod N on SMs!).
            auto dec_col = [&](uint32_t c) {
                if (mdeg[c] > 0u) --mdeg[c];
                if (col_heavy[c]) return;
                if (mdeg[c] == 1u) singleton_stk.push_back(c);
                else if (mdeg[c] >= 2u && mdeg[c] <= d_cap && !in_cascade[c]) {
                    in_cascade[c] = 1u;
                    cascade_q.push_back(c);
                }
            };
            auto inc_col = [&](uint32_t c, uint32_t ri) {
                ++mdeg[c];
                if (col_heavy[c]) return;
                if (mdeg[c] > max_deg) {
                    col_heavy[c] = 1u;
                    std::vector<uint32_t>().swap(col_rows[c]);
                } else {
                    col_rows[c].push_back(ri);
                }
            };
            for (size_t idx = 0; idx < others.size(); ++idx) {
                const uint32_t ri = others[idx];
                const int64_t scale = cand_scales[idx];
                for (int s = 0; s < SS384_NSM; ++s) {
                    mpz_mul_si(tmp_sm.v, sms[piv_ri].v[s].v, static_cast<long>(scale));
                    mpz_sub(sms[ri].v[s].v, sms[ri].v[s].v, tmp_sm.v);
                    mpz_mod(sms[ri].v[s].v, sms[ri].v[s].v, ctx.N.v);
                }
                const auto& old_r = srows[ri];
                const auto& new_r = cand_rows[idx];
                size_t oi = 0, ni = 0;
                while (oi < old_r.size() && ni < new_r.size()) {
                    if (old_r[oi].col < new_r[ni].col) {
                        dec_col(old_r[oi++].col);
                    } else if (new_r[ni].col < old_r[oi].col) {
                        inc_col(new_r[ni++].col, ri);
                    } else {
                        ++oi; ++ni;
                    }
                }
                while (oi < old_r.size()) dec_col(old_r[oi++].col);
                while (ni < new_r.size()) inc_col(new_r[ni++].col, ri);
                // Copy into srows[ri] (reusing its capacity only as needed, avoiding 2*max_weight ratchet).
                srows[ri].assign(new_r.begin(), new_r.end());
            }
            for (const auto& e : piv_row) dec_col(e.col);
            r_alive[piv_ri] = 0u;
            std::vector<SparseEntry>().swap(srows[piv_ri]);
            std::vector<uint32_t>().swap(col_rows[k]);
            ++total_elims;
            return true;
        };

        for (size_t d_cap = 2u; d_cap <= max_deg; ++d_cap) {
            for (uint32_t k = 0; k < m_ncols; ++k) {
                if (try_eliminate_col(k, d_cap)) {
                    purge_singletons();
                    while (!cascade_q.empty()) {
                        uint32_t ck = cascade_q.back();
                        cascade_q.pop_back();
                        in_cascade[ck] = 0u;
                        if (try_eliminate_col(ck, d_cap)) purge_singletons();
                    }
                }
            }
        }
        printf("[filter_ss384.cpp] markowitz: elims=%zu (max_deg=%zu, max_weight=%zu)\n",
               total_elims, max_deg, max_weight);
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

    // 5. Safe degree-preserving square trim + column compaction
    std::unordered_map<uint32_t, uint32_t> cdeg;
    for (size_t i : keep) for (const auto& e : srows[i]) ++cdeg[e.col];
    uint32_t ncols = static_cast<uint32_t>(cdeg.size());
    size_t target = static_cast<size_t>(ncols) + SS384_NSM;
    if (do_trim) {
        if (keep.size() < target) {
            throw std::runtime_error("insufficient rows for square augmented matrix");
        }
        if (keep.size() > target) {
            std::vector<size_t> order = keep;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return srows[a].size() > srows[b].size(); });
            std::unordered_set<size_t> dropped;
            size_t alive_n = keep.size();
            for (size_t i : order) {
                if (alive_n <= target) break;
                bool safe = true;
                for (const auto& e : srows[i]) if (cdeg[e.col] < 3u) { safe = false; break; }
                if (safe) {
                    dropped.insert(i);
                    --alive_n;
                    for (const auto& e : srows[i]) --cdeg[e.col];
                }
            }
            std::vector<size_t> next_keep;
            for (size_t i : keep) if (!dropped.count(i)) next_keep.push_back(i);
            keep.swap(next_keep);
            if (keep.size() > target) {
                std::sort(keep.begin(), keep.end(), [&](size_t a, size_t b) { return srows[a].size() < srows[b].size(); });
                keep.resize(target);
            }
        }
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
    ncols = static_cast<uint32_t>(active_cols.size());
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
