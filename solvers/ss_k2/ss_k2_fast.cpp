// Clean-room MIT native C++20/GMP fast-path acceleration for ss-k2 (ss-128..320).
// Implements:
//   - GMP 4D integer-scaled LLL (Cohen Alg. 2.6.7)
//   - GMP fast_res_even4_deg3 resultant & Bernstein product/remainder-tree screening
//   - In-memory C_2 orbit vlogs lookup, OneMissTable, & exact odd-SM computation
//   - In-process special-q descent via las_engine::sieve_special_q (zero subprocess fork/exec)
//
// Compile as shared library: libss_k2_fast.{so,dylib}
// Compile as standalone test: -DSSK2_FAST_MAIN

#include "las_engine.hpp"
#include <gmp.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ss_k2_fast {

using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i64 = int64_t;
using u128 = unsigned __int128;

struct Mpz {
    mpz_t v;
    Mpz() { mpz_init(v); }
    explicit Mpz(long x) { mpz_init_set_si(v, x); }
    explicit Mpz(unsigned long x) { mpz_init_set_ui(v, x); }
    Mpz(const Mpz &o) { mpz_init_set(v, o.v); }
    Mpz(Mpz &&o) noexcept {
        mpz_init(v);
        mpz_swap(v, o.v);
    }
    Mpz &operator=(const Mpz &o) {
        if (this != &o) mpz_set(v, o.v);
        return *this;
    }
    Mpz &operator=(Mpz &&o) noexcept {
        if (this != &o) mpz_swap(v, o.v);
        return *this;
    }
    ~Mpz() { mpz_clear(v); }
};

static bool parse_hex_mpz(mpz_t out, const char *s) {
    if (!s || !*s) return false;
    bool neg = false;
    if (*s == '-') { neg = true; s++; }
    else if (*s == '+') { s++; }
    if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s += 2;
    if (!*s) return false;
    if (mpz_set_str(out, s, 16) != 0) return false;
    if (neg && mpz_sgn(out) != 0) mpz_neg(out, out);
    return true;
}

static std::string mpz_to_hex(const mpz_t x) {
    size_t need = mpz_sizeinbase(x, 16) + 3u;
    std::vector<char> buf(need);
    mpz_get_str(buf.data(), 16, x);
    return std::string(buf.data());
}

static inline void mpz_set_u64(mpz_t out, u64 x) {
    mpz_import(out, 1, -1, sizeof(u64), 0, 0, &x);
}

static inline void mpz_set_i64(mpz_t out, i64 x) {
    u64 mag = (x < 0) ? ((u64)(-(x + 1)) + 1ULL) : (u64)x;
    mpz_set_u64(out, mag);
    if (x < 0) mpz_neg(out, out);
}

static inline u64 mpz_get_u64(const mpz_t x) {
    u64 w = 0;
    size_t cnt = 0;
    if (mpz_sgn(x) != 0) mpz_export(&w, &cnt, -1, sizeof(u64), 0, 0, x);
    return w;
}

// ---------------- Exact 4D Integer LLL (matches solve_ss_k2.py:int_lll_4d bit-for-bit) ----------------
static bool int_lll_4d_mpz(std::array<std::array<Mpz, 4>, 4> &B) {
    Mpz mu[4][4];
    Mpz d[5];
    mpz_set_ui(d[0].v, 1);
    Mpz u, tmp;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j <= i; j++) {
            mpz_set_ui(u.v, 0);
            for (int c = 0; c < 4; c++) mpz_addmul(u.v, B[i][c].v, B[j][c].v);
            for (int t = 0; t < j; t++) {
                mpz_mul(u.v, d[t + 1].v, u.v);
                mpz_mul(tmp.v, mu[i][t].v, mu[j][t].v);
                mpz_sub(u.v, u.v, tmp.v);
                mpz_divexact(u.v, u.v, d[t].v);
            }
            if (j < i) {
                mpz_set(mu[i][j].v, u.v);
            } else {
                if (mpz_sgn(u.v) <= 0) return false;
                mpz_set(d[i + 1].v, u.v);
            }
        }
    }

    Mpz two_abs, two_d, q, b_new, lhs, rhs, t_mu, mik_mu;
    int k = 1;
    while (k < 4) {
        for (int j = k - 1; j >= 0; j--) {
            mpz_abs(two_abs.v, mu[k][j].v);
            mpz_mul_2exp(two_abs.v, two_abs.v, 1);
            if (mpz_cmp(two_abs.v, d[j + 1].v) > 0) {
                // (2 * |mkj| + dj1) // (2 * dj1) with sign of mkj
                mpz_add(tmp.v, two_abs.v, d[j + 1].v);
                mpz_mul_2exp(two_d.v, d[j + 1].v, 1);
                mpz_tdiv_q(q.v, tmp.v, two_d.v);
                if (mpz_sgn(mu[k][j].v) < 0) mpz_neg(q.v, q.v);
                if (mpz_sgn(q.v) != 0) {
                    for (int c = 0; c < 4; c++) mpz_submul(B[k][c].v, q.v, B[j][c].v);
                    mpz_submul(mu[k][j].v, q.v, d[j + 1].v);
                    for (int t = 0; t < j; t++) mpz_submul(mu[k][t].v, q.v, mu[j][t].v);
                }
            }
        }
        mpz_mul(b_new.v, d[k + 1].v, d[k - 1].v);
        mpz_addmul(b_new.v, mu[k][k - 1].v, mu[k][k - 1].v);
        mpz_mul_ui(lhs.v, b_new.v, 100);
        mpz_mul(rhs.v, d[k].v, d[k].v);
        mpz_mul_ui(rhs.v, rhs.v, 99);
        if (mpz_cmp(lhs.v, rhs.v) >= 0) {
            k++;
        } else {
            if (mpz_sgn(d[k].v) <= 0) return false;
            std::swap(B[k], B[k - 1]);
            for (int j = 0; j < k - 1; j++) mpz_swap(mu[k][j].v, mu[k - 1][j].v);
            for (int i = k + 1; i < 4; i++) {
                mpz_set(t_mu.v, mu[i][k - 1].v);
                mpz_set(mik_mu.v, mu[i][k].v);
                mpz_mul(tmp.v, mu[k][k - 1].v, t_mu.v);
                mpz_addmul(tmp.v, d[k - 1].v, mik_mu.v);
                mpz_divexact(mu[i][k - 1].v, tmp.v, d[k].v);
                mpz_mul(tmp.v, d[k + 1].v, t_mu.v);
                mpz_submul(tmp.v, mu[k][k - 1].v, mik_mu.v);
                mpz_divexact(mu[i][k].v, tmp.v, d[k].v);
            }
            mpz_divexact(d[k].v, b_new.v, d[k].v);
            if (mpz_sgn(d[k].v) <= 0) return false;
            k = (k > 1) ? (k - 1) : 1;
        }
    }

    auto norm2 = [](const std::array<Mpz, 4> &r) -> Mpz {
        Mpz s;
        for (int i = 0; i < 4; i++) mpz_addmul(s.v, r[i].v, r[i].v);
        return s;
    };
    std::array<Mpz, 4> n2;
    for (int i = 0; i < 4; i++) n2[i] = norm2(B[i]);
    for (int i = 0; i < 4; i++) {
        for (int j = i + 1; j < 4; j++) {
            if (mpz_cmp(n2[j].v, n2[i].v) < 0) {
                std::swap(B[i], B[j]);
                std::swap(n2[i], n2[j]);
            }
        }
    }
    return true;
}

// ---------------- Exact Resultant & Bernstein Remainder Tree ----------------
static bool fast_res_even4_deg3_mpz(
    mpz_t out,
    const mpz_t c0, const mpz_t c2, const mpz_t c4,
    const mpz_t h0, const mpz_t h1, const mpz_t h2, const mpz_t h3
) {
    if (mpz_sgn(c4) == 0) {
        mpz_set_ui(out, 0);
        return false;
    }
    Mpz q0, q1, q2, q3, t0, t1, t2, u0, u1, tmp, c4sq;
    mpz_mul(q0.v, h0, h0);
    mpz_mul(q1.v, h0, h2);
    mpz_mul_2exp(q1.v, q1.v, 1);
    mpz_submul(q1.v, h1, h1);

    mpz_mul(q2.v, h2, h2);
    mpz_mul(tmp.v, h1, h3);
    mpz_submul_ui(q2.v, tmp.v, 2);

    mpz_mul(q3.v, h3, h3);
    mpz_neg(q3.v, q3.v);

    mpz_mul(t2.v, c4, q2.v);
    mpz_submul(t2.v, c2, q3.v);
    mpz_mul(t1.v, c4, q1.v);
    mpz_submul(t1.v, c0, q3.v);
    mpz_mul(t0.v, c4, q0.v);

    mpz_mul(u1.v, c4, t1.v);
    mpz_submul(u1.v, c2, t2.v);
    mpz_mul(u0.v, c4, t0.v);
    mpz_submul(u0.v, c0, t2.v);

    mpz_mul(tmp.v, u0.v, u0.v);
    mpz_mul(out, c4, tmp.v);
    mpz_mul(tmp.v, u0.v, u1.v);
    mpz_submul(out, c2, tmp.v);
    mpz_mul(tmp.v, u1.v, u1.v);
    mpz_addmul(out, c0, tmp.v);

    mpz_mul(c4sq.v, c4, c4);
    mpz_divexact(out, out, c4sq.v);
    return true;
}

static void build_product_tree_mpz(std::vector<std::vector<Mpz>> &tree) {
    while (tree.back().size() > 1) {
        const auto &cur = tree.back();
        size_t n = cur.size();
        size_t nxt_n = (n + 1) >> 1;
        std::vector<Mpz> nxt(nxt_n);
        for (size_t i = 0; i < nxt_n; i++) {
            if (2 * i + 1 < n) mpz_mul(nxt[i].v, cur[2 * i].v, cur[2 * i + 1].v);
            else mpz_set(nxt[i].v, cur[2 * i].v);
        }
        tree.push_back(std::move(nxt));
    }
}

static void batch_strip_product_mpz(std::vector<Mpz> &norms, const mpz_t fb_prod) {
    if (norms.empty()) return;
    std::vector<size_t> active;
    active.reserve(norms.size());
    for (size_t i = 0; i < norms.size(); i++) {
        if (mpz_cmp_ui(norms[i].v, 1) > 0) active.push_back(i);
    }
    if (active.empty()) return;
    std::vector<std::vector<Mpz>> tree(1);
    tree[0].reserve(active.size());
    for (size_t idx : active) tree[0].push_back(norms[idx]);
    build_product_tree_mpz(tree);
    const size_t depth = tree.size();
    std::vector<Mpz> rems(1);
    mpz_mod(rems[0].v, fb_prod, tree[depth - 1][0].v);

    for (size_t lvl = depth - 1; lvl > 0; lvl--) {
        const auto &nodes = tree[lvl - 1];
        std::vector<Mpz> nxt(nodes.size());
        for (size_t i = 0; i < nodes.size(); i++) {
            mpz_mod(nxt[i].v, rems[i >> 1].v, nodes[i].v);
        }
        rems = std::move(nxt);
    }
    Mpz pw, g;
    for (size_t i = 0; i < active.size(); i++) {
        size_t idx = active[i];
        mpz_powm_ui(pw.v, rems[i].v, 256, norms[idx].v);
        mpz_gcd(g.v, norms[idx].v, pw.v);
        mpz_divexact(norms[idx].v, norms[idx].v, g.v);
    }
}

// ---------------- 64-bit / GMP Primality & Factoring ----------------
static inline u64 gcd64(u64 a, u64 b) {
    while (b) { u64 t = a % b; a = b; b = t; }
    return a;
}

static u64 pow_mod64(u64 a, u64 d, u64 mod) {
    u64 res = 1 % mod;
    a %= mod;
    while (d) {
        if (d & 1ULL) res = (u64)(((u128)res * a) % mod);
        a = (u64)(((u128)a * a) % mod);
        d >>= 1;
    }
    return res;
}

static u64 inv_mod64(u64 a, u64 p) {
    a %= p;
    if (a == 0) return 0;
    i64 t = 0, newt = 1;
    i64 r = (i64)p, newr = (i64)a;
    while (newr != 0) {
        i64 q = r / newr;
        i64 tt = t - q * newt; t = newt; newt = tt;
        i64 rr = r - q * newr; r = newr; newr = rr;
    }
    if (t < 0) t += (i64)p;
    return (u64)t;
}

static bool is_prime_u64(u64 n) {
    if (n < 2) return false;
    static const u64 sprimes[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43};
    for (u64 p : sprimes) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    u64 d = n - 1;
    int s = __builtin_ctzll(d);
    d >>= s;
    for (u64 a : sprimes) {
        if (a >= n) break;
        u64 x = pow_mod64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (int r = 1; r < s; r++) {
            x = (u64)(((u128)x * x) % n);
            if (x == n - 1) { comp = false; break; }
        }
        if (comp) return false;
    }
    return true;
}

static u64 rho_split_u64(u64 n) {
    if ((n & 1ULL) == 0) return 2;
    for (u64 c = 1; c < 32; c++) {
        u64 y = 2, r = 1, q = 1, g = 1, x = 0, ys = 0;
        const u64 m = 64;
        while (g == 1) {
            x = y;
            for (u64 i = 0; i < r; i++) y = (u64)(((u128)y * y + c) % n);
            u64 k = 0;
            while (k < r && g == 1) {
                ys = y;
                u64 lim = std::min(m, r - k);
                for (u64 i = 0; i < lim; i++) {
                    y = (u64)(((u128)y * y + c) % n);
                    u64 diff = (x >= y) ? (x - y) : (y - x);
                    q = (u64)(((u128)q * diff) % n);
                }
                g = gcd64(q, n);
                k += m;
            }
            r <<= 1;
        }
        if (g == n) {
            do {
                ys = (u64)(((u128)ys * ys + c) % n);
                u64 diff = (x >= ys) ? (x - ys) : (ys - x);
                g = gcd64(diff, n);
            } while (g == 1);
        }
        if (g > 1 && g < n) return g;
    }
    return n;
}

static void rho_split_mpz(mpz_t out, const mpz_t n) {
    if (mpz_even_p(n)) { mpz_set_ui(out, 2); return; }
    Mpz y, x, ys, q, g, diff;
    for (u64 c = 1; c < 32; c++) {
        mpz_set_ui(y.v, 2); mpz_set_ui(q.v, 1); mpz_set_ui(g.v, 1);
        u64 r = 1;
        const u64 m = 64;
        while (mpz_cmp_ui(g.v, 1) == 0) {
            mpz_set(x.v, y.v);
            for (u64 i = 0; i < r; i++) {
                mpz_mul(y.v, y.v, y.v); mpz_add_ui(y.v, y.v, c); mpz_mod(y.v, y.v, n);
            }
            u64 k = 0;
            while (k < r && mpz_cmp_ui(g.v, 1) == 0) {
                mpz_set(ys.v, y.v);
                u64 lim = std::min(m, r - k);
                for (u64 i = 0; i < lim; i++) {
                    mpz_mul(y.v, y.v, y.v); mpz_add_ui(y.v, y.v, c); mpz_mod(y.v, y.v, n);
                    mpz_sub(diff.v, x.v, y.v); mpz_abs(diff.v, diff.v);
                    mpz_mul(q.v, q.v, diff.v); mpz_mod(q.v, q.v, n);
                }
                mpz_gcd(g.v, q.v, n);
                k += m;
            }
            r <<= 1;
        }
        if (mpz_cmp(g.v, n) == 0) {
            do {
                mpz_mul(ys.v, ys.v, ys.v); mpz_add_ui(ys.v, ys.v, c); mpz_mod(ys.v, ys.v, n);
                mpz_sub(diff.v, x.v, ys.v); mpz_abs(diff.v, diff.v);
                mpz_gcd(g.v, diff.v, n);
            } while (mpz_cmp_ui(g.v, 1) == 0);
        }
        if (mpz_cmp_ui(g.v, 1) > 0 && mpz_cmp(g.v, n) < 0) { mpz_set(out, g.v); return; }
    }
    mpz_set(out, n);
}

static const std::vector<u32> &get_sprimes_2000() {
    static const std::vector<u32> sp = []() {
        std::vector<u32> out;
        for (u32 p = 2; p <= 2000; p++) if (is_prime_u64(p)) out.push_back(p);
        return out;
    }();
    return sp;
}

struct PrimeFac {
    u64 p;
    u32 e;
};

static bool factor_if_smooth_mpz(const mpz_t val, u64 max_p, const std::unordered_set<u64> *fb_primes,
                                 std::vector<PrimeFac> &out) {
    out.clear();
    if (mpz_sgn(val) == 0) return false;
    Mpz n;
    mpz_abs(n.v, val);
    auto add_fac = [&](u64 p) {
        for (auto &f : out) { if (f.p == p) { f.e++; return; } }
        out.push_back({p, 1});
    };
    for (u32 p : get_sprimes_2000()) {
        if (p > max_p) break;
        if (mpz_divisible_ui_p(n.v, p)) {
            u32 cnt = 0;
            while (mpz_divisible_ui_p(n.v, p)) {
                mpz_divexact_ui(n.v, n.v, p);
                cnt++;
            }
            out.push_back({p, cnt});
            if (mpz_cmp_ui(n.v, 1) == 0) return true;
        }
    }
    if (mpz_cmp_ui(n.v, 1) == 0) return true;

    std::vector<Mpz> stack(1);
    mpz_set(stack[0].v, n.v);
    while (!stack.empty()) {
        Mpz cur = std::move(stack.back());
        stack.pop_back();
        if (mpz_cmp_ui(cur.v, 1) <= 0) continue;
        if (mpz_sizeinbase(cur.v, 2) <= 63) {
            u64 v = mpz_get_u64(cur.v);
            if (is_prime_u64(v)) {
                if (v > max_p) return false;
                if (fb_primes && v > 2 && fb_primes->find(v) == fb_primes->end()) return false;
                add_fac(v);
                continue;
            }
            u64 d = rho_split_u64(v);
            if (d <= 1 || d >= v) return false;
            stack.emplace_back(); mpz_set_u64(stack.back().v, d);
            stack.emplace_back(); mpz_set_u64(stack.back().v, v / d);
            continue;
        }
        if (mpz_probab_prime_p(cur.v, 25) > 0) return false; // > 63 bits > max_p (<= 2^28)
        Mpz d, q;
        rho_split_mpz(d.v, cur.v);
        if (mpz_cmp_ui(d.v, 1) <= 0 || mpz_cmp(d.v, cur.v) >= 0) return false;
        mpz_divexact(q.v, cur.v, d.v);
        stack.push_back(std::move(d));
        stack.push_back(std::move(q));
    }
    return true;
}

// ---------------- Polynomial Mod N^2 & Mod p ----------------
static void poly_mul_mod_mpz(
    std::vector<Mpz> &out,
    const std::vector<Mpz> &a,
    const std::vector<Mpz> &b,
    const std::vector<Mpz> &f,
    const mpz_t mod
) {
    const size_t deg = f.size() - 1;
    std::vector<Mpz> res(a.size() + b.size() - 1);
    for (size_t i = 0; i < a.size(); i++) {
        if (mpz_sgn(a[i].v) == 0) continue;
        for (size_t j = 0; j < b.size(); j++) {
            mpz_addmul(res[i + j].v, a[i].v, b[j].v);
        }
    }
    for (size_t i = 0; i < res.size(); i++) mpz_mod(res[i].v, res[i].v, mod);
    Mpz tmp;
    for (size_t k = res.size(); k-- > deg;) {
        if (mpz_sgn(res[k].v) == 0) continue;
        for (size_t i = 0; i < deg; i++) {
            if (mpz_sgn(f[i].v) == 0) continue;
            mpz_mul(tmp.v, res[k].v, f[i].v);
            mpz_sub(res[k - deg + i].v, res[k - deg + i].v, tmp.v);
            mpz_mod(res[k - deg + i].v, res[k - deg + i].v, mod);
        }
    }
    out.resize(deg);
    for (size_t i = 0; i < deg; i++) mpz_mod(out[i].v, res[i].v, mod);
}

static void poly_pow_mod_mpz(
    std::vector<Mpz> &out,
    const std::vector<Mpz> &a,
    const mpz_t e_in,
    const std::vector<Mpz> &f,
    const mpz_t mod
) {
    const size_t deg = f.size() - 1;
    std::vector<Mpz> res(deg), base(a.size());
    mpz_set_ui(res[0].v, 1);
    for (size_t i = 0; i < a.size(); i++) mpz_mod(base[i].v, a[i].v, mod);
    size_t nbits = mpz_sizeinbase(e_in, 2);
    for (size_t b = 0; b < nbits; b++) {
        if (mpz_tstbit(e_in, b)) {
            std::vector<Mpz> nxt;
            poly_mul_mod_mpz(nxt, res, base, f, mod);
            res = std::move(nxt);
        }
        if (b + 1 < nbits) {
            std::vector<Mpz> sq;
            poly_mul_mod_mpz(sq, base, base, f, mod);
            base = std::move(sq);
        }
    }
    out = std::move(res);
}

static std::vector<u64> poly_gcd_mod_u64(std::vector<u64> u, std::vector<u64> v, u64 p) {
    auto trim = [&](std::vector<u64> &a) {
        for (auto &x : a) x %= p;
        while (!a.empty() && a.back() == 0) a.pop_back();
    };
    trim(u);
    trim(v);
    while (!v.empty()) {
        u64 inv = inv_mod64(v.back(), p);
        for (auto &x : v) x = (u64)(((u128)x * inv) % p);
        while (u.size() >= v.size() && !u.empty()) {
            u64 c = u.back();
            size_t sh = u.size() - v.size();
            for (size_t i = 0; i < v.size(); i++) {
                u64 sub = (u64)(((u128)c * v[i]) % p);
                u[sh + i] = (u[sh + i] >= sub) ? (u[sh + i] - sub) : (u[sh + i] + p - sub);
            }
            trim(u);
        }
        std::swap(u, v);
    }
    if (!u.empty()) {
        u64 inv = inv_mod64(u.back(), p);
        for (auto &x : u) x = (u64)(((u128)x * inv) % p);
    }
    return u;
}

static u64 tonelli_shanks_u64(u64 n, u64 p) {
    n %= p;
    if (n == 0) return 0;
    if (p == 2) return n;
    if ((p & 3ULL) == 3ULL) return pow_mod64(n, (p + 1) >> 2, p);
    u64 q = p - 1, s = 0;
    while ((q & 1ULL) == 0) { q >>= 1; s++; }
    u64 z = 2;
    while (pow_mod64(z, (p - 1) >> 1, p) != p - 1) z++;
    u64 c = pow_mod64(z, q, p);
    u64 r = pow_mod64(n, (q + 1) >> 1, p);
    u64 t = pow_mod64(n, q, p);
    u64 m = s;
    while (t != 1) {
        u64 i = 1, tmp = (u64)(((u128)t * t) % p);
        while (tmp != 1) { tmp = (u64)(((u128)tmp * tmp) % p); i++; }
        u64 b = pow_mod64(c, 1ULL << (m - i - 1), p);
        r = (u64)(((u128)r * b) % p);
        c = (u64)(((u128)b * b) % p);
        t = (u64)(((u128)t * c) % p);
        m = i;
    }
    return r;
}

// ---------------- SsK2Ctx: In-Memory C_2 Lookup + LLL + In-Process Descent ----------------
struct VlogKey {
    u8 side;
    u32 p;
    u32 r;
    bool operator==(const VlogKey &o) const { return side == o.side && p == o.p && r == o.r; }
};
struct VlogKeyHash {
    size_t operator()(const VlogKey &k) const {
        return std::hash<u64>{}(((u64)k.side << 62) | ((u64)k.p << 32) | k.r);
    }
};

struct IdealWeight {
    VlogKey key;
    i64 w;
};

struct SsK2Ctx {
    Mpz P, N, N2;
    Mpz s2, inv_m1;
    Mpz Y0, Y2, C0, C2, C4;
    std::vector<Mpz> f0, f1;
    Mpz exp0, exp1;
    Mpz sm_logs[3];

    // Exact O_{K_0} parameters matching Even42SmCtx
    Mpz d0, s0_scale;
    int d0_mod4 = 0;
    bool d0_splits_2 = false;
    std::unordered_map<u32, u32> s0_odd_split;
    std::unordered_set<u64> skip_side1_primes;

    std::unordered_map<VlogKey, Mpz, VlogKeyHash> vlogs;
    Mpz p_prod;
    u32 strip_lim = 1u << 18;
    u32 cof_max_bits = 56;
    int desc_lpb = 22;
    int desc_mfb = 44;
    u32 desc_max_p = 1u << 22;
    u32 desc_lim0 = 262144;
    u32 desc_lim1 = 131072;
    int threads = 8;
    std::string poly_path;

    // Lazy in-process las_engine state (loaded once on first descent, never forked!)
    bool las_loaded = false;
    las::PolyPair pp;
    las::SideFB fb[2];
    las_engine::SideSmallTD std_td[2];

    SsK2Ctx() : f0(3), f1(5), p_prod(1UL) {}

    void ensure_las_loaded() {
        if (las_loaded) return;
        pp = las::PolyPair::load(poly_path);
        u32 max_lim = std::max(desc_lim0, desc_lim1);
        auto all_p = las::sieve_primes_upto(max_lim);
        fb[0] = las::build_side_fb(pp, 0, desc_lim0, 2048, 4096, all_p, threads);
        fb[1] = las::build_side_fb(pp, 1, desc_lim1, 2048, 4096, all_p, threads);
        std_td[0] = las_engine::build_small_td(fb[0]);
        std_td[1] = las_engine::build_small_td(fb[1]);
        las_loaded = true;
    }

    void build_side1_strip_product() {
        Mpz disc_c, four_c4;
        mpz_mul(disc_c.v, C2.v, C2.v);
        mpz_mul_ui(four_c4.v, C4.v, 4);
        mpz_submul(disc_c.v, four_c4.v, C0.v);
        auto has_lin_root = [&](u32 pv) -> bool {
            u64 c4m = mpz_fdiv_ui(C4.v, pv);
            u64 c2m = mpz_fdiv_ui(C2.v, pv);
            u64 c0m = mpz_fdiv_ui(C0.v, pv);
            if (c4m == 0) {
                if (c2m == 0) return c0m == 0;
                u64 u0 = (u64)(((u128)(c0m ? pv - c0m : 0ULL) * inv_mod64(c2m, pv)) % pv);
                return u0 == 0 || pow_mod64(u0, (pv - 1) >> 1, pv) == 1;
            }
            u64 d = mpz_fdiv_ui(disc_c.v, pv);
            if (d == 0) {
                u64 neg_c2 = c2m ? (pv - c2m) : 0ULL;
                u64 u0 = (u64)(((u128)neg_c2 * inv_mod64((2 * c4m) % pv, pv)) % pv);
                return u0 == 0 || pow_mod64(u0, (pv - 1) >> 1, pv) == 1;
            }
            if (pow_mod64(d, (pv - 1) >> 1, pv) != 1) return false;
            u64 sq = tonelli_shanks_u64(d, pv);
            u64 inv2c4 = inv_mod64((2 * c4m) % pv, pv);
            u64 neg_c2 = c2m ? (pv - c2m) : 0ULL;
            u64 u1 = (u64)(((u128)((neg_c2 + sq) % pv) * inv2c4) % pv);
            if (u1 == 0 || pow_mod64(u1, (pv - 1) >> 1, pv) == 1) return true;
            u64 u2 = (u64)(((u128)((neg_c2 + pv - sq) % pv) * inv2c4) % pv);
            return u2 == 0 || pow_mod64(u2, (pv - 1) >> 1, pv) == 1;
        };

        auto primes = las::sieve_primes_upto(strip_lim - 1u);
        std::vector<Mpz> ok_ps;
        for (u32 p : primes) {
            if (p < 3u) continue;
            if (mpz_sgn(C4.v) != 0 && mpz_divisible_ui_p(C4.v, p)) continue;
            if (skip_side1_primes.count(p)) continue;
            if (has_lin_root(p)) ok_ps.emplace_back((unsigned long)p);
        }
        if (ok_ps.empty()) {
            mpz_set_ui(p_prod.v, 1);
        } else {
            std::vector<std::vector<Mpz>> tree;
            tree.push_back(std::move(ok_ps));
            build_product_tree_mpz(tree);
            mpz_set(p_prod.v, tree.back()[0].v);
        }
    }

    bool fold_side0_exact_c(i64 a, i64 b, const std::vector<u64> &p0, std::vector<IdealWeight> &out) const {
        out.clear();
        auto add_w = [&](u8 side, u32 p, u32 r, i64 delta) {
            if (delta == 0) return;
            VlogKey k{side, p, r};
            for (auto &iw : out) {
                if (iw.key == k) { iw.w += delta; return; }
            }
            out.push_back({k, delta});
        };

        if (d0_splits_2 || !s0_odd_split.empty()) {
            Mpz ma, mb, u, v, g, tmp;
            mpz_set_i64(ma.v, a);
            mpz_set_i64(mb.v, b);
            mpz_mul(u.v, Y2.v, ma.v);
            mpz_mul(v.v, s0_scale.v, mb.v);
            mpz_neg(v.v, v.v);

            Mpz norm_ok;
            if (d0_mod4 == 1) {
                Mpz c0, c1, k1, one_minus_d0;
                mpz_sub(c0.v, u.v, v.v);
                mpz_mul_2exp(c1.v, v.v, 1);
                mpz_gcd(g.v, c0.v, c1.v);
                if (mpz_cmp_ui(g.v, 1) > 0) {
                    mpz_divexact(c0.v, c0.v, g.v);
                    mpz_divexact(c1.v, c1.v, g.v);
                }
                mpz_ui_sub(one_minus_d0.v, 1, d0.v);
                mpz_divexact_ui(k1.v, one_minus_d0.v, 4);
                mpz_mul(norm_ok.v, c0.v, c0.v);
                mpz_addmul(norm_ok.v, c0.v, c1.v);
                mpz_mul(tmp.v, c1.v, c1.v);
                mpz_addmul(norm_ok.v, k1.v, tmp.v);
                mpz_abs(norm_ok.v, norm_ok.v);
                if (mpz_sgn(norm_ok.v) == 0) return false;

                if (d0_splits_2) {
                    i64 e2 = 0;
                    while (mpz_even_p(norm_ok.v)) {
                        mpz_fdiv_q_2exp(norm_ok.v, norm_ok.v, 1);
                        e2++;
                    }
                    if (e2 > 0) add_w(0, 2, 0, mpz_even_p(c0.v) ? e2 : -e2);
                }
                for (const auto &kv : s0_odd_split) {
                    u32 q = kv.first, r_sq = kv.second;
                    i64 eq = 0;
                    while (mpz_divisible_ui_p(norm_ok.v, q)) {
                        mpz_divexact_ui(norm_ok.v, norm_ok.v, q);
                        eq++;
                    }
                    if (eq > 0) {
                        u64 c0m = mpz_fdiv_ui(c0.v, q);
                        u64 c1m = mpz_fdiv_ui(c1.v, q);
                        if ((2 * c0m + c1m + c1m * r_sq) % q == 0) add_w(0, q, r_sq, eq);
                        else if ((2 * c0m + c1m + q - ((c1m * r_sq) % q)) % q == 0) add_w(0, q, r_sq, -eq);
                        else return false;
                    }
                }
            } else {
                mpz_gcd(g.v, u.v, v.v);
                if (mpz_cmp_ui(g.v, 1) > 0) {
                    mpz_divexact(u.v, u.v, g.v);
                    mpz_divexact(v.v, v.v, g.v);
                }
                mpz_mul(norm_ok.v, u.v, u.v);
                mpz_mul(tmp.v, v.v, v.v);
                mpz_submul(norm_ok.v, d0.v, tmp.v);
                mpz_abs(norm_ok.v, norm_ok.v);
                if (mpz_sgn(norm_ok.v) == 0) return false;
                for (const auto &kv : s0_odd_split) {
                    u32 q = kv.first, r_sq = kv.second;
                    i64 eq = 0;
                    while (mpz_divisible_ui_p(norm_ok.v, q)) {
                        mpz_divexact_ui(norm_ok.v, norm_ok.v, q);
                        eq++;
                    }
                    if (eq > 0) {
                        u64 um = mpz_fdiv_ui(u.v, q);
                        u64 vm = mpz_fdiv_ui(v.v, q);
                        if ((um + vm * r_sq) % q == 0) add_w(0, q, r_sq, eq);
                        else if ((um + q - ((vm * r_sq) % q)) % q == 0) add_w(0, q, r_sq, -eq);
                        else return false;
                    }
                }
            }
        }

        for (u64 p64 : p0) {
            if (p64 <= 1 || p64 >= (1ULL << 32)) return false;
            u32 p = (u32)p64;
            if (p == 2 || s0_odd_split.count(p) || (b % (i64)p == 0)) continue;
            i64 bm_s = b % (i64)p; if (bm_s < 0) bm_s += (i64)p;
            i64 am_s = a % (i64)p; if (am_s < 0) am_s += (i64)p;
            u32 r = (u32)(((u128)am_s * inv_mod64((u64)bm_s, p)) % p);
            if (r == 0) continue;
            if (r <= (p >> 1)) add_w(0, p, r, 1);
            else add_w(0, p, p - r, -1);
        }
        return true;
    }

    bool fold_relation_exact_c(i64 a, i64 b, const std::vector<u64> &p0, const std::vector<u64> &p1,
                               std::vector<IdealWeight> &out) const {
        for (u64 p : p1) if (skip_side1_primes.count(p)) return false;
        if (!fold_side0_exact_c(a, b, p0, out)) return false;
        auto add_w = [&](u8 side, u32 p, u32 r, i64 delta) {
            VlogKey k{side, p, r};
            for (auto &iw : out) { if (iw.key == k) { iw.w += delta; return; } }
            out.push_back({k, delta});
        };
        for (u64 p64 : p1) {
            if (p64 <= 1 || p64 >= (1ULL << 32)) return false;
            u32 p = (u32)p64;
            if (p == 2 || (b % (i64)p == 0)) continue;
            i64 bm_s = b % (i64)p; if (bm_s < 0) bm_s += (i64)p;
            i64 am_s = a % (i64)p; if (am_s < 0) am_s += (i64)p;
            u32 r = (u32)(((u128)am_s * inv_mod64((u64)bm_s, p)) % p);
            if (r == 0) continue;
            if (r <= (p >> 1)) add_w(1, p, r, 1);
            else add_w(1, p, p - r, -1);
        }
        size_t wr = 0;
        for (size_t i = 0; i < out.size(); i++) {
            if (out[i].w != 0) out[wr++] = out[i];
        }
        out.resize(wr);
        return true;
    }

    bool compute_sm_odd_c(i64 a, i64 b, Mpz sm_out[3]) const {
        Mpz am, nbm;
        mpz_set_i64(am.v, a); mpz_mod(am.v, am.v, N2.v);
        mpz_set_i64(nbm.v, b); mpz_neg(nbm.v, nbm.v); mpz_mod(nbm.v, nbm.v, N2.v);
        std::vector<Mpz> lin0(2), lin1(4);
        mpz_set(lin0[0].v, am.v); mpz_set(lin0[1].v, nbm.v);
        mpz_set(lin1[0].v, am.v); mpz_set(lin1[1].v, nbm.v);
        std::vector<Mpz> pw0, pw1;
        poly_pow_mod_mpz(pw0, lin0, exp0.v, f0, N2.v);
        poly_pow_mod_mpz(pw1, lin1, exp1.v, f1, N2.v);

        Mpz tmp;
        mpz_sub_ui(tmp.v, pw0[0].v, 1);
        if (!mpz_divisible_p(tmp.v, N.v) || !mpz_divisible_p(pw0[1].v, N.v)) return false;
        mpz_sub_ui(tmp.v, pw1[0].v, 1);
        if (!mpz_divisible_p(tmp.v, N.v)) return false;
        for (int i = 1; i < 4; i++) {
            if (!mpz_divisible_p(pw1[i].v, N.v)) return false;
        }
        mpz_divexact(sm_out[0].v, pw0[1].v, N.v); mpz_mod(sm_out[0].v, sm_out[0].v, N.v);
        mpz_divexact(sm_out[1].v, pw1[1].v, N.v); mpz_mod(sm_out[1].v, sm_out[1].v, N.v);
        mpz_divexact(sm_out[2].v, pw1[3].v, N.v); mpz_mod(sm_out[2].v, sm_out[2].v, N.v);
        return true;
    }

    bool exact_side1_ideal_weights_c(
        const std::array<Mpz, 4> &hv,
        const std::vector<PrimeFac> &cnt,
        std::vector<IdealWeight> &ideals
    ) const {
        ideals.clear();
        int deg_h = 3;
        while (deg_h > 0 && mpz_sgn(hv[(size_t)deg_h].v) == 0) deg_h--;

        for (const auto &pf : cnt) {
            u64 p = pf.p;
            u32 e = pf.e;
            if (p >= (1ULL << 32)) return false;
            if (mpz_divisible_ui_p(C4.v, p) && (e > 1 || mpz_divisible_ui_p(hv[(size_t)deg_h].v, p))) {
                return false;
            }
            std::vector<u64> cp(5), hp(4);
            auto mod_p = [&](const mpz_t x) -> u64 { return mpz_fdiv_ui(x, p); };
            cp[0] = mod_p(C0.v); cp[1] = 0; cp[2] = mod_p(C2.v); cp[3] = 0; cp[4] = mod_p(C4.v);
            for (int i = 0; i < 4; i++) hp[i] = mod_p(hv[i].v);
            auto gp = poly_gcd_mod_u64(cp, hp, p);
            if (gp.size() != 2) return false;
            u64 r = (gp[0] == 0) ? 0ULL : (p - gp[0]);
            if (e > 1) {
                Mpz mr, deriv, pe, mod, rl, fv, inv_d, hval;
                mpz_set_u64(mr.v, r);
                // deriv = (4*c4*r^3 + 2*c2*r) % p
                Mpz r2, r3;
                mpz_mul(r2.v, mr.v, mr.v);
                mpz_mul(r3.v, r2.v, mr.v);
                mpz_mul_ui(deriv.v, C4.v, 4); mpz_mul(deriv.v, deriv.v, r3.v);
                Mpz t2; mpz_mul_ui(t2.v, C2.v, 2); mpz_addmul(deriv.v, t2.v, mr.v);
                mpz_mod_ui(deriv.v, deriv.v, p);
                if (mpz_sgn(deriv.v) == 0) return false;
                mpz_set_ui(mod.v, p);
                mpz_set(rl.v, mr.v);
                for (u32 it = 0; it < e; it++) {
                    mpz_mul_ui(mod.v, mod.v, p);
                    mpz_mul(r2.v, rl.v, rl.v);
                    mpz_mul(fv.v, r2.v, r2.v);
                    mpz_mul(fv.v, fv.v, C4.v);
                    mpz_addmul(fv.v, C2.v, r2.v);
                    mpz_add(fv.v, fv.v, C0.v);
                    mpz_mod(fv.v, fv.v, mod.v);
                    mpz_invert(inv_d.v, deriv.v, mod.v);
                    mpz_submul(rl.v, fv.v, inv_d.v);
                    mpz_mod(rl.v, rl.v, mod.v);
                }
                mpz_ui_pow_ui(pe.v, p, e);
                mpz_set_ui(hval.v, 0);
                for (int i = deg_h; i >= 0; i--) {
                    mpz_mul(hval.v, hval.v, rl.v);
                    mpz_add(hval.v, hval.v, hv[(size_t)i].v);
                    mpz_mod(hval.v, hval.v, pe.v);
                }
                if (mpz_sgn(hval.v) != 0) return false;
            }
            if (r == 0) continue;
            u32 p32 = (u32)p;
            if (r <= (p >> 1)) ideals.push_back({{1, p32, (u32)r}, (i64)e});
            else ideals.push_back({{1, p32, (u32)(p - r)}, -(i64)e});
        }
        return true;
    }

    bool descend_ideal_c(const VlogKey &key, int depth, Mpz &out_val) {
        auto it = vlogs.find(key);
        if (it != vlogs.end()) {
            mpz_set(out_val.v, it->second.v);
            return true;
        }
        if (depth >= 3 || key.p > (1u << 28)) return false;
        ensure_las_loaded();

        las_engine::ThreadWork tw;
        std::memset(tw.surv_map, -1, sizeof(tw.surv_map));
        std::vector<las::Relation> rels;
        std::vector<IdealWeight> folded;

        struct DeferredRel {
            VlogKey miss;
            i64 a, b;
            std::vector<IdealWeight> folded;
        };

        auto roots = las::filter_galois_roots(las::find_poly_roots_mod(pp, key.side, (u64)key.p),
                                              (u64)key.p, las::GaloisMode::AUTOM2_NEG);
        if (roots.empty()) return false;

        for (int I_val : {11, 12}) {
            for (size_t ee : {(size_t)4, (size_t)0}) {
                las_engine::Config cfg;
                cfg.poly_path = poly_path;
                cfg.sqside = key.side;
                cfg.logI = I_val;
                cfg.lim[0] = desc_lim0;
                cfg.lim[1] = desc_lim1;
                cfg.lpb[0] = desc_lpb;
                cfg.lpb[1] = desc_lpb;
                cfg.mfb[0] = desc_mfb;
                cfg.mfb[1] = desc_mfb;
                cfg.galois = las::GaloisMode::AUTOM2_NEG;
                cfg.quiet = true;
                cfg.exit_early = ee;

                rels.clear();
                u64 surv = 0, pts = 0;
                for (u64 r_sq : roots) {
                    las::QBasis qb = las::reduce_q_lattice((u64)key.p, r_sq, pp.skew);
                    las_engine::SpecialQ sq{(u64)key.p, r_sq, qb, las::compute_J_safe(qb, cfg.logI, pp.skew)};
                    las_engine::sieve_special_q(pp, fb, std_td, cfg, sq, tw, rels, surv, pts);
                    if (ee > 0 && rels.size() >= ee) break;
                }

                std::vector<DeferredRel> cands_1;
                for (const auto &rel : rels) {
                    if (!fold_relation_exact_c(rel.a, (i64)rel.b, rel.p0, rel.p1, folded)) continue;
                    i64 kw = 0;
                    for (const auto &iw : folded) {
                        if (iw.key == key) { kw = iw.w; break; }
                    }
                    if (kw != 1 && kw != -1) continue;

                    std::vector<VlogKey> miss;
                    for (const auto &iw : folded) {
                        if (!(iw.key == key) && vlogs.find(iw.key) == vlogs.end()) {
                            miss.push_back(iw.key);
                            if (miss.size() > 1) break;
                        }
                    }
                    if (miss.empty()) {
                        Mpz acc, tmp, sm[3];
                        for (const auto &iw : folded) {
                            if (iw.key == key) continue;
                            mpz_set_i64(tmp.v, iw.w);
                            mpz_addmul(acc.v, tmp.v, vlogs.at(iw.key).v);
                        }
                        if (!compute_sm_odd_c(rel.a, (i64)rel.b, sm)) continue;
                        for (int si = 0; si < 3; si++) mpz_addmul(acc.v, sm[si].v, sm_logs[si].v);
                        if (kw == 1) mpz_neg(acc.v, acc.v);
                        mpz_mod(out_val.v, acc.v, N.v);
                        vlogs[key] = out_val;
                        return true;
                    }
                    if (miss.size() == 1 && depth < 2 && miss[0].p < desc_max_p && cands_1.size() < 3) {
                        cands_1.push_back({miss[0], rel.a, (i64)rel.b, folded});
                    }
                }
                for (const auto &dr : cands_1) {
                    Mpz sub_v;
                    if (!descend_ideal_c(dr.miss, depth + 1, sub_v)) continue;
                    bool all_ok = true;
                    i64 kw = 0;
                    for (const auto &iw : dr.folded) {
                        if (iw.key == key) kw = iw.w;
                        else if (vlogs.find(iw.key) == vlogs.end()) { all_ok = false; break; }
                    }
                    if (!all_ok || (kw != 1 && kw != -1)) continue;
                    Mpz acc, tmp, sm[3];
                    for (const auto &iw : dr.folded) {
                        if (iw.key == key) continue;
                        mpz_set_i64(tmp.v, iw.w);
                        mpz_addmul(acc.v, tmp.v, vlogs.at(iw.key).v);
                    }
                    if (!compute_sm_odd_c(dr.a, dr.b, sm)) continue;
                    for (int si = 0; si < 3; si++) mpz_addmul(acc.v, sm[si].v, sm_logs[si].v);
                    if (kw == 1) mpz_neg(acc.v, acc.v);
                    mpz_mod(out_val.v, acc.v, N.v);
                    vlogs[key] = out_val;
                    return true;
                }
                if (rels.empty()) break; // ee==0 wouldn't find anything more if ee==4 already ran full sieve
            }
        }
        return false;
    }

    int find_vlog_c(
        const mpz_t z0_in, const mpz_t z1_in,
        const mpz_t gt0_in, const mpz_t gt1_in,
        const mpz_t log_g_in, bool is_g,
        u64 seed, u32 max_steps, u32 batch_size,
        Mpz &out_val,
        u64 &st_tot, u64 &st_cof_pass, u64 &st_one_miss, u64 &st_desc_fail
    ) {
        st_tot = st_cof_pass = st_one_miss = st_desc_fail = 0;
        // SplitMix64 RNG for e in [1, N-1]
        u64 rng_st = seed ? seed : 0x517cc1b727220a95ULL;
        auto next_u64 = [&]() -> u64 {
            u64 z = (rng_st += 0x9e3779b97f4a7c15ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            return z ^ (z >> 31);
        };
        Mpz e_cur, n_m1;
        mpz_sub_ui(n_m1.v, N.v, 1);
        {
            u64 words[6];
            for (int i = 0; i < 6; i++) words[i] = next_u64();
            mpz_import(e_cur.v, 6, -1, sizeof(u64), 0, 0, words);
            mpz_mod(e_cur.v, e_cur.v, n_m1.v);
            mpz_add_ui(e_cur.v, e_cur.v, 1);
        }

        auto fp2_mul = [&](Mpz &r0, Mpz &r1, const mpz_t a0, const mpz_t a1, const mpz_t b0, const mpz_t b1) {
            Mpz t0, t1, s;
            mpz_mul(t0.v, a0, b0);
            mpz_submul(t0.v, a1, b1);
            mpz_mod(t0.v, t0.v, P.v);
            mpz_mul(t1.v, a0, b1);
            mpz_addmul(t1.v, a1, b0);
            mpz_mod(t1.v, t1.v, P.v);
            mpz_set(r0.v, t0.v);
            mpz_set(r1.v, t1.v);
        };
        auto fp2_pow = [&](Mpz &r0, Mpz &r1, const mpz_t a0, const mpz_t a1, const mpz_t e) {
            mpz_set_ui(r0.v, 1); mpz_set_ui(r1.v, 0);
            Mpz b0, b1; mpz_mod(b0.v, a0, P.v); mpz_mod(b1.v, a1, P.v);
            size_t nb = mpz_sizeinbase(e, 2);
            for (size_t b = 0; b < nb; b++) {
                if (mpz_tstbit(e, b)) fp2_mul(r0, r1, r0.v, r1.v, b0.v, b1.v);
                if (b + 1 < nb) fp2_mul(b0, b1, b0.v, b1.v, b0.v, b1.v);
            }
        };

        Mpz step0, step1, cand0, cand1;
        if (is_g) {
            mpz_set(step0.v, z0_in); mpz_set(step1.v, z1_in);
            fp2_pow(cand0, cand1, z0_in, z1_in, e_cur.v);
        } else {
            mpz_set(step0.v, gt0_in); mpz_set(step1.v, gt1_in);
            Mpz p0, p1;
            fp2_pow(p0, p1, gt0_in, gt1_in, e_cur.v);
            fp2_mul(cand0, cand1, z0_in, z1_in, p0.v, p1.v);
        }

        Mpz neg_s2;
        mpz_neg(neg_s2.v, s2.v);
        mpz_mod(neg_s2.v, neg_s2.v, P.v);

        struct OneMissEntry { Mpz base; Mpz coeff; };
        std::unordered_map<VlogKey, OneMissEntry, VlogKeyHash> one_miss;

        struct BufCand {
            std::array<Mpz, 4> hv;
            Mpz rn;
            Mpz eh;
        };
        std::vector<BufCand> buf_c;
        std::vector<Mpz> buf_n;
        buf_c.reserve(batch_size + 64);
        buf_n.reserve(batch_size + 64);

        static const int combos[40][4] = {
            {0,0,0,1},{0,0,1,-1},{0,0,1,0},{0,0,1,1},{0,1,-1,-1},{0,1,-1,0},{0,1,-1,1},{0,1,0,-1},
            {0,1,0,0},{0,1,0,1},{0,1,1,-1},{0,1,1,0},{0,1,1,1},{1,-1,-1,-1},{1,-1,-1,0},{1,-1,-1,1},
            {1,-1,0,-1},{1,-1,0,0},{1,-1,0,1},{1,-1,1,-1},{1,-1,1,0},{1,-1,1,1},{1,0,-1,-1},{1,0,-1,0},
            {1,0,-1,1},{1,0,0,-1},{1,0,0,0},{1,0,0,1},{1,0,1,-1},{1,0,1,0},{1,0,1,1},{1,1,-1,-1},
            {1,1,-1,0},{1,1,-1,1},{1,1,0,-1},{1,1,0,0},{1,1,0,1},{1,1,1,-1},{1,1,1,0},{1,1,1,1}
        };

        auto try_cand = [&](const BufCand &bc, const mpz_t cof, bool allow_descend,
                            std::vector<std::tuple<u32, const BufCand *, Mpz>> &deferred,
                            Mpz &val_out, bool &is_shifted) -> bool {
            is_shifted = false;
            st_cof_pass++;
            std::vector<PrimeFac> c_facs, s_facs;
            if (mpz_cmp_ui(cof, 1) != 0) {
                if (!factor_if_smooth_mpz(cof, 1ULL << 28, nullptr, c_facs)) return false;
            }
            Mpz g;
            mpz_divexact(g.v, bc.rn.v, cof);
            if (mpz_cmp_ui(g.v, 1) != 0) {
                if (!factor_if_smooth_mpz(g.v, strip_lim, nullptr, s_facs)) return false;
            }
            // Merge c_facs + s_facs
            std::vector<PrimeFac> cnt = std::move(s_facs);
            for (const auto &cf : c_facs) {
                bool found = false;
                for (auto &f : cnt) { if (f.p == cf.p) { f.e += cf.e; found = true; break; } }
                if (!found) cnt.push_back(cf);
            }
            std::vector<IdealWeight> ideals;
            if (!exact_side1_ideal_weights_c(bc.hv, cnt, ideals)) return false;

            std::vector<VlogKey> missing;
            for (const auto &iw : ideals) {
                if (vlogs.find(iw.key) == vlogs.end()) {
                    bool dup = false;
                    for (const auto &mk : missing) if (mk == iw.key) { dup = true; break; }
                    if (!dup) {
                        missing.push_back(iw.key);
                        if (missing.size() > 2) return false;
                    }
                }
            }

            auto eval_sm_hv = [&](Mpz &sm_term) -> bool {
                std::vector<Mpz> hv_mod(4), pw1;
                for (int i = 0; i < 4; i++) mpz_mod(hv_mod[i].v, bc.hv[i].v, N2.v);
                poly_pow_mod_mpz(pw1, hv_mod, exp1.v, f1, N2.v);
                Mpz tmp;
                mpz_sub_ui(tmp.v, pw1[0].v, 1);
                if (!mpz_divisible_p(tmp.v, N.v)) return false;
                for (int i = 1; i < 4; i++) if (!mpz_divisible_p(pw1[i].v, N.v)) return false;
                Mpz q1, q3;
                mpz_divexact(q1.v, pw1[1].v, N.v);
                mpz_divexact(q3.v, pw1[3].v, N.v);
                mpz_mul(sm_term.v, q1.v, sm_logs[1].v);
                mpz_addmul(sm_term.v, q3.v, sm_logs[2].v);
                mpz_mod(sm_term.v, sm_term.v, N.v);
                return true;
            };

            if (missing.empty()) {
                Mpz sm_term;
                if (!eval_sm_hv(sm_term)) return false;
                Mpz acc, tmp;
                for (const auto &iw : ideals) {
                    mpz_set_i64(tmp.v, iw.w);
                    mpz_addmul(acc.v, tmp.v, vlogs.at(iw.key).v);
                }
                mpz_add(acc.v, acc.v, sm_term.v);
                mpz_mod(val_out.v, acc.v, N.v);
                return true;
            }
            if (missing.size() == 1 && !is_g) {
                Mpz sm_term;
                if (!eval_sm_hv(sm_term)) return false;
                const VlogKey &mk = missing[0];
                Mpz mc;
                for (const auto &iw : ideals) {
                    if (iw.key == mk) {
                        Mpz wi; mpz_set_i64(wi.v, iw.w);
                        mpz_add(mc.v, mc.v, wi.v);
                    }
                }
                mpz_mod(mc.v, mc.v, N.v);
                if (mpz_sgn(mc.v) != 0) {
                    Mpz acc_known, wi;
                    for (const auto &iw : ideals) {
                        if (iw.key == mk) continue;
                        mpz_set_i64(wi.v, iw.w);
                        mpz_addmul(acc_known.v, wi.v, vlogs.at(iw.key).v);
                    }
                    mpz_add(acc_known.v, acc_known.v, sm_term.v);
                    mpz_submul(acc_known.v, bc.eh.v, log_g_in);
                    mpz_mod(acc_known.v, acc_known.v, N.v);

                    auto it = one_miss.find(mk);
                    if (it == one_miss.end()) {
                        one_miss[mk] = {acc_known, mc};
                    } else {
                        Mpz dc;
                        mpz_sub(dc.v, it->second.coeff.v, mc.v);
                        mpz_mod(dc.v, dc.v, N.v);
                        if (mpz_sgn(dc.v) != 0) {
                            Mpz inv_dc, log_q;
                            mpz_invert(inv_dc.v, dc.v, N.v);
                            mpz_sub(log_q.v, acc_known.v, it->second.base.v);
                            mpz_mul(log_q.v, log_q.v, inv_dc.v);
                            mpz_mod(log_q.v, log_q.v, N.v);
                            mpz_set(val_out.v, it->second.base.v);
                            mpz_addmul(val_out.v, it->second.coeff.v, log_q.v);
                            mpz_mod(val_out.v, val_out.v, N.v);
                            st_one_miss++;
                            is_shifted = true;
                            return true;
                        }
                    }
                }
            }
            if (!allow_descend) {
                if (deferred.size() < 32) {
                    u32 max_mp = 0;
                    for (const auto &mk : missing) max_mp = std::max(max_mp, mk.p);
                    Mpz ccopy; mpz_set(ccopy.v, cof);
                    deferred.emplace_back(max_mp, &bc, std::move(ccopy));
                }
                return false;
            }
            Mpz acc, lv, wi, sm_term;
            for (const auto &iw : ideals) {
                if (!descend_ideal_c(iw.key, 0, lv)) { st_desc_fail++; return false; }
                mpz_set_i64(wi.v, iw.w);
                mpz_addmul(acc.v, wi.v, lv.v);
            }
            if (!eval_sm_hv(sm_term)) return false;
            mpz_add(acc.v, acc.v, sm_term.v);
            mpz_mod(val_out.v, acc.v, N.v);
            return true;
        };

        // Montgomery batch inversion step chunk (64 fp2 steps -> 1 mpz_invert!)
        const u32 STEP_CHUNK = 64;
        std::vector<Mpz> chunk_u(STEP_CHUNK), chunk_v(STEP_CHUNK), chunk_e(STEP_CHUNK), prefs(STEP_CHUNK);

        u32 step_i = 0;
        while (step_i < max_steps) {
            u32 take = std::min(STEP_CHUNK, max_steps - step_i);
            std::vector<u32> nz_idx;
            nz_idx.reserve(take);
            Mpz prod_acc(1UL);
            for (u32 ti = 0; ti < take; ti++) {
                mpz_set(chunk_u[ti].v, cand0.v);
                mpz_mul(chunk_v[ti].v, cand1.v, inv_m1.v);
                mpz_mod(chunk_v[ti].v, chunk_v[ti].v, P.v);
                mpz_set(chunk_e[ti].v, e_cur.v);
                if (mpz_sgn(chunk_v[ti].v) != 0) {
                    mpz_set(prefs[nz_idx.size()].v, prod_acc.v);
                    nz_idx.push_back(ti);
                    mpz_mul(prod_acc.v, prod_acc.v, chunk_v[ti].v);
                    mpz_mod(prod_acc.v, prod_acc.v, P.v);
                }
                fp2_mul(cand0, cand1, cand0.v, cand1.v, step0.v, step1.v);
                mpz_add_ui(e_cur.v, e_cur.v, 1);
                if (mpz_cmp(e_cur.v, N.v) >= 0) mpz_sub(e_cur.v, e_cur.v, N.v);
                step_i++;
            }
            if (!nz_idx.empty()) {
                Mpz inv_all;
                mpz_invert(inv_all.v, prod_acc.v, P.v);
                std::vector<Mpz> ws(nz_idx.size());
                for (size_t k = nz_idx.size(); k-- > 0;) {
                    u32 ti = nz_idx[k];
                    Mpz vi;
                    mpz_mul(vi.v, inv_all.v, prefs[k].v);
                    mpz_mod(vi.v, vi.v, P.v);
                    mpz_mul(inv_all.v, inv_all.v, chunk_v[ti].v);
                    mpz_mod(inv_all.v, inv_all.v, P.v);
                    mpz_mul(ws[k].v, chunk_u[ti].v, vi.v);
                    mpz_mod(ws[k].v, ws[k].v, P.v);
                }
                for (size_t k = 0; k < nz_idx.size(); k++) {
                    u32 ti = nz_idx[k];
                    std::array<std::array<Mpz, 4>, 4> B;
                    mpz_set(B[0][0].v, P.v);
                    mpz_set(B[1][0].v, ws[k].v); mpz_set_ui(B[1][1].v, 1);
                    mpz_set(B[2][0].v, neg_s2.v); mpz_set_ui(B[2][2].v, 1);
                    mpz_mul(B[3][0].v, ws[k].v, s2.v); mpz_mod(B[3][0].v, B[3][0].v, P.v); mpz_set_ui(B[3][3].v, 1);
                    if (!int_lll_4d_mpz(B)) continue;

                    for (int ci = 0; ci < 40; ci++) {
                        std::array<Mpz, 4> hv;
                        for (int j = 0; j < 4; j++) {
                            for (int r = 0; r < 4; r++) {
                                if (combos[ci][r] == 1) mpz_add(hv[j].v, hv[j].v, B[r][j].v);
                                else if (combos[ci][r] == -1) mpz_sub(hv[j].v, hv[j].v, B[r][j].v);
                            }
                        }
                        if (mpz_sgn(hv[3].v) == 0) continue;
                        Mpz g_h3c4;
                        mpz_gcd(g_h3c4.v, C4.v, hv[3].v);
                        if (mpz_cmp_ui(g_h3c4.v, 1) != 0) continue;

                        Mpz rn;
                        fast_res_even4_deg3_mpz(rn.v, C0.v, C2.v, C4.v, hv[0].v, hv[1].v, hv[2].v, hv[3].v);
                        mpz_abs(rn.v, rn.v);
                        if (mpz_sgn(rn.v) == 0 || mpz_even_p(rn.v)) continue;
                        if (mpz_divisible_p(rn.v, C4.v)) continue;
                        bool skip_hit = false;
                        for (u64 sp : skip_side1_primes) {
                            if (mpz_divisible_ui_p(rn.v, sp)) { skip_hit = true; break; }
                        }
                        if (skip_hit) continue;

                        buf_n.push_back(rn);
                        buf_c.push_back({std::move(hv), std::move(rn), chunk_e[ti]});
                    }
                }
            }

            if (buf_n.size() >= batch_size || step_i == max_steps) {
                if (!buf_n.empty()) {
                    st_tot += buf_n.size();
                    batch_strip_product_mpz(buf_n, p_prod.v);
                    std::vector<std::tuple<u32, const BufCand *, Mpz>> deferred;
                    Mpz lv;
                    bool is_shifted = false;
                    auto finish_hit = [&](const BufCand &bc) -> int {
                        if (is_shifted) { mpz_set(out_val.v, lv.v); return 1; }
                        if (is_g) {
                            if (mpz_sgn(bc.eh.v) == 0) return 0;
                            Mpz inv_e;
                            mpz_invert(inv_e.v, bc.eh.v, N.v);
                            mpz_mul(out_val.v, lv.v, inv_e.v);
                            mpz_mod(out_val.v, out_val.v, N.v);
                            return 1;
                        }
                        mpz_set(out_val.v, lv.v);
                        mpz_submul(out_val.v, bc.eh.v, log_g_in);
                        mpz_mod(out_val.v, out_val.v, N.v);
                        return 1;
                    };
                    for (size_t i = 0; i < buf_c.size(); i++) {
                        if (mpz_sizeinbase(buf_n[i].v, 2) <= cof_max_bits) {
                            if (try_cand(buf_c[i], buf_n[i].v, false, deferred, lv, is_shifted)) {
                                if (finish_hit(buf_c[i])) return 1;
                            }
                        }
                    }
                    if (!deferred.empty()) {
                        std::sort(deferred.begin(), deferred.end(),
                                  [](const auto &a, const auto &b) { return std::get<0>(a) < std::get<0>(b); });
                        for (const auto &df : deferred) {
                            const BufCand *bc = std::get<1>(df);
                            if (try_cand(*bc, std::get<2>(df).v, true, deferred, lv, is_shifted)) {
                                if (finish_hit(*bc)) return 1;
                            }
                        }
                    }
                    buf_c.clear();
                    buf_n.clear();
                }
            }
        }
        return 0;
    }
};

} // namespace ss_k2_fast

// ---------------- C ABI Exports ----------------
extern "C" {

int ss_k2_int_lll_4d_hex(const char *in_hex, char *out_buf, size_t out_cap) {
    using namespace ss_k2_fast;
    if (!in_hex || !out_buf || out_cap == 0) return -1;
    std::array<std::array<Mpz, 4>, 4> B;
    const char *p = in_hex;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            while (*p && std::isspace((unsigned char)*p)) p++;
            if (!*p) return -1;
            const char *st = p;
            while (*p && !std::isspace((unsigned char)*p)) p++;
            std::string tok(st, (size_t)(p - st));
            if (!parse_hex_mpz(B[i][j].v, tok.c_str())) return -1;
        }
    }
    if (!int_lll_4d_mpz(B)) return -1;
    std::string out;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            if (i > 0 || j > 0) out.push_back(' ');
            out += mpz_to_hex(B[i][j].v);
        }
    }
    if (out.size() + 1u > out_cap) return -(int)(out.size() + 2u);
    std::memcpy(out_buf, out.data(), out.size() + 1u);
    return (int)out.size();
}

int ss_k2_fast_res_even4_deg3_hex(const char *in_hex, char *out_buf, size_t out_cap) {
    using namespace ss_k2_fast;
    if (!in_hex || !out_buf || out_cap == 0) return -1;
    Mpz args[7];
    const char *p = in_hex;
    for (int i = 0; i < 7; i++) {
        while (*p && std::isspace((unsigned char)*p)) p++;
        if (!*p) return -1;
        const char *st = p;
        while (*p && !std::isspace((unsigned char)*p)) p++;
        std::string tok(st, (size_t)(p - st));
        if (!parse_hex_mpz(args[i].v, tok.c_str())) return -1;
    }
    Mpz res;
    if (!fast_res_even4_deg3_mpz(res.v, args[0].v, args[1].v, args[2].v, args[3].v, args[4].v, args[5].v, args[6].v)) {
        return -1;
    }
    std::string out = mpz_to_hex(res.v);
    if (out.size() + 1u > out_cap) return -(int)(out.size() + 2u);
    std::memcpy(out_buf, out.data(), out.size() + 1u);
    return (int)out.size();
}

void *ss_k2_ctx_create(
    const char *poly_path,
    const char *p_hex, const char *n_hex,
    const char *s2_hex, const char *inv_m1_hex,
    const char *y0_hex, const char *y2_hex,
    const char *c0_hex, const char *c2_hex, const char *c4_hex,
    const char *exp0_hex, const char *exp1_hex,
    const char *f0_0_hex, const char *f1_0_hex, const char *f1_2_hex,
    const char *d0_hex, const char *s0_scale_hex, int d0_mod4, int d0_splits_2,
    uint32_t n_s0_odd, const uint32_t *s0_qs, const uint32_t *s0_rs,
    uint32_t n_skip_s1, const uint64_t *skip_s1_ps,
    const char *sm0_hex, const char *sm1_hex, const char *sm2_hex,
    uint32_t n_vlogs, const uint8_t *v_sides, const uint32_t *v_ps, const uint32_t *v_rs,
    const char *vlogs_hex_lines,
    uint32_t strip_bits, uint32_t cof_max_bits,
    int desc_lpb, int desc_mfb, uint32_t desc_lim0, uint32_t desc_lim1, int threads
) {
    using namespace ss_k2_fast;
    if (strip_bits >= 31u || desc_lpb <= 0 || desc_lpb >= 31) return nullptr;
    if (n_s0_odd > 0 && (!s0_qs || !s0_rs)) return nullptr;
    if (n_skip_s1 > 0 && !skip_s1_ps) return nullptr;
    if (n_vlogs > 0 && (!v_sides || !v_ps || !v_rs || !vlogs_hex_lines)) return nullptr;
    auto *ctx = new SsK2Ctx();
    ctx->poly_path = poly_path ? poly_path : "";
    bool ok = parse_hex_mpz(ctx->P.v, p_hex) &&
              parse_hex_mpz(ctx->N.v, n_hex) &&
              parse_hex_mpz(ctx->s2.v, s2_hex) &&
              parse_hex_mpz(ctx->inv_m1.v, inv_m1_hex) &&
              parse_hex_mpz(ctx->Y0.v, y0_hex) &&
              parse_hex_mpz(ctx->Y2.v, y2_hex) &&
              parse_hex_mpz(ctx->C0.v, c0_hex) &&
              parse_hex_mpz(ctx->C2.v, c2_hex) &&
              parse_hex_mpz(ctx->C4.v, c4_hex) &&
              parse_hex_mpz(ctx->f0[0].v, f0_0_hex) &&
              parse_hex_mpz(ctx->f1[0].v, f1_0_hex) &&
              parse_hex_mpz(ctx->f1[2].v, f1_2_hex) &&
              parse_hex_mpz(ctx->exp0.v, exp0_hex) &&
              parse_hex_mpz(ctx->exp1.v, exp1_hex) &&
              parse_hex_mpz(ctx->d0.v, d0_hex) &&
              parse_hex_mpz(ctx->s0_scale.v, s0_scale_hex) &&
              parse_hex_mpz(ctx->sm_logs[0].v, sm0_hex) &&
              parse_hex_mpz(ctx->sm_logs[1].v, sm1_hex) &&
              parse_hex_mpz(ctx->sm_logs[2].v, sm2_hex);
    if (!ok || mpz_sgn(ctx->P.v) <= 0 || mpz_sgn(ctx->N.v) <= 0) {
        delete ctx;
        return nullptr;
    }
    mpz_mul(ctx->N2.v, ctx->N.v, ctx->N.v);
    mpz_set_ui(ctx->f0[2].v, 1);
    mpz_set_ui(ctx->f1[4].v, 1);

    ctx->d0_mod4 = d0_mod4;
    ctx->d0_splits_2 = (d0_splits_2 != 0);
    for (u32 i = 0; i < n_s0_odd; i++) ctx->s0_odd_split[s0_qs[i]] = s0_rs[i];
    for (u32 i = 0; i < n_skip_s1; i++) ctx->skip_side1_primes.insert(skip_s1_ps[i]);

    ctx->vlogs.reserve((size_t)n_vlogs * 2u + 16u);
    const char *vp = vlogs_hex_lines ? vlogs_hex_lines : "";
    for (u32 i = 0; i < n_vlogs; i++) {
        while (*vp && std::isspace((unsigned char)*vp)) vp++;
        const char *st = vp;
        while (*vp && !std::isspace((unsigned char)*vp)) vp++;
        std::string tok(st, (size_t)(vp - st));
        Mpz lv;
        if (tok.empty() || !parse_hex_mpz(lv.v, tok.c_str())) {
            delete ctx;
            return nullptr;
        }
        ctx->vlogs[{v_sides[i], v_ps[i], v_rs[i]}] = std::move(lv);
    }

    ctx->strip_lim = 1u << strip_bits;
    ctx->cof_max_bits = cof_max_bits;
    ctx->desc_lpb = desc_lpb;
    ctx->desc_mfb = desc_mfb;
    ctx->desc_max_p = 1u << desc_lpb;
    ctx->desc_lim0 = desc_lim0;
    ctx->desc_lim1 = desc_lim1;
    ctx->threads = threads;
    ctx->build_side1_strip_product();
    return ctx;
}

void ss_k2_ctx_free(void *handle) {
    delete static_cast<ss_k2_fast::SsK2Ctx *>(handle);
}

int ss_k2_ctx_lookup_vlog(void *handle, uint8_t side, uint32_t p, uint32_t r, char *out_buf, size_t out_cap) {
    using namespace ss_k2_fast;
    if (!handle || !out_buf || out_cap == 0) return -1;
    auto *ctx = static_cast<SsK2Ctx *>(handle);
    auto it = ctx->vlogs.find({side, p, r});
    if (it == ctx->vlogs.end()) return 0;
    std::string hx = mpz_to_hex(it->second.v);
    if (hx.size() + 1u > out_cap) return -1;
    std::memcpy(out_buf, hx.data(), hx.size() + 1u);
    return 1;
}

int ss_k2_descend_ideal(void *handle, uint8_t side, uint32_t p, uint32_t r, char *out_buf, size_t out_cap) {
    using namespace ss_k2_fast;
    if (!handle || !out_buf || out_cap == 0) return -1;
    auto *ctx = static_cast<SsK2Ctx *>(handle);
    Mpz val;
    if (!ctx->descend_ideal_c({side, p, r}, 0, val)) return 0;
    std::string hx = mpz_to_hex(val.v);
    if (hx.size() + 1u > out_cap) return -1;
    std::memcpy(out_buf, hx.data(), hx.size() + 1u);
    return 1;
}

int ss_k2_find_vlog(
    void *handle,
    const char *z0_hex, const char *z1_hex,
    const char *gt0_hex, const char *gt1_hex,
    const char *log_g_hex, int is_g,
    uint64_t seed, uint32_t max_steps, uint32_t batch_size,
    char *out_buf, size_t out_cap,
    uint64_t *out_tot, uint64_t *out_cof_pass,
    uint64_t *out_one_miss, uint64_t *out_desc_fail
) {
    using namespace ss_k2_fast;
    if (!handle || !z0_hex || !z1_hex || !out_buf || out_cap == 0) return -1;
    auto *ctx = static_cast<SsK2Ctx *>(handle);
    Mpz z0, z1, gt0, gt1, lg, res;
    if (!parse_hex_mpz(z0.v, z0_hex) || !parse_hex_mpz(z1.v, z1_hex)) return -1;
    if (gt0_hex && *gt0_hex && !parse_hex_mpz(gt0.v, gt0_hex)) return -1;
    if (gt1_hex && *gt1_hex && !parse_hex_mpz(gt1.v, gt1_hex)) return -1;
    if (log_g_hex && *log_g_hex && !parse_hex_mpz(lg.v, log_g_hex)) return -1;
    u64 tot = 0, cp = 0, om = 0, df = 0;
    int rc = ctx->find_vlog_c(z0.v, z1.v, gt0.v, gt1.v, lg.v, is_g != 0,
                              seed, max_steps, batch_size, res, tot, cp, om, df);
    if (out_tot) *out_tot = tot;
    if (out_cof_pass) *out_cof_pass = cp;
    if (out_one_miss) *out_one_miss = om;
    if (out_desc_fail) *out_desc_fail = df;
    if (rc != 1) return rc;
    std::string hx = mpz_to_hex(res.v);
    if (hx.size() + 1u > out_cap) return -1;
    std::memcpy(out_buf, hx.data(), hx.size() + 1u);
    return 1;
}

} // extern "C"

#ifdef SSK2_FAST_MAIN
#include <cassert>

int main() {
    using namespace ss_k2_fast;
    printf("=== ss_k2_fast C++20/GMP Unit Tests ===\n");

    // 1. 4D LLL congruence check on 192-bit prime
    const char *p_hx = "a51058bcd34160fc58257cbb0a1d6caa51175124e9fb106b";
    const char *w_hx = "123456789abcdef0123456789abcdef0123456789abcdef";
    const char *ns2_hx = "a51058bcd34160fc58257cbb0a1d6caa51175124e9fb1058"; // P - 19
    const char *ws2_hx = "5a123456789abcdef0123456789abcdef0123456789abcd";
    char in_buf[2048], out_buf[4096];
    std::snprintf(
        in_buf, sizeof(in_buf),
        "%s 0 0 0 "
        "%s 1 0 0 "
        "%s 0 1 0 "
        "%s 0 0 1",
        p_hx, w_hx, ns2_hx, ws2_hx
    );
    int rc = ss_k2_int_lll_4d_hex(in_buf, out_buf, sizeof(out_buf));
    assert(rc > 0);
    // Verify first vector has short entries (< 60 bits since 192/4 = 48 bits)
    Mpz P192, W192, S2, lhs, rhs;
    parse_hex_mpz(P192.v, p_hx);
    parse_hex_mpz(W192.v, w_hx);
    mpz_set_ui(S2.v, 19);
    const char *ptr = out_buf;
    Mpz hv[4];
    for (int j = 0; j < 4; j++) {
        while (*ptr && std::isspace((unsigned char)*ptr)) ptr++;
        const char *st = ptr;
        while (*ptr && !std::isspace((unsigned char)*ptr)) ptr++;
        std::string tok(st, (size_t)(ptr - st));
        assert(parse_hex_mpz(hv[j].v, tok.c_str()));
        assert(mpz_sizeinbase(hv[j].v, 2) <= 56);
    }
    mpz_set(lhs.v, hv[0].v); mpz_addmul(lhs.v, hv[2].v, S2.v);
    mpz_set(rhs.v, hv[1].v); mpz_addmul(rhs.v, hv[3].v, S2.v);
    mpz_submul(lhs.v, rhs.v, W192.v);
    mpz_mod(lhs.v, lhs.v, P192.v);
    assert(mpz_sgn(lhs.v) == 0);
    printf("[PASS] 1. GMP 4D LLL reduced 192-bit congruence lattice to <= 56b\n");

    // 2. fast_res_even4_deg3 check for ss-192 C4=9 polynomial
    // c = [19, 0, -7, 0, 9], hv = [9, -18, 11, -2] -> Res = -11234685 or +11234685
    char res_buf[256];
    rc = ss_k2_fast_res_even4_deg3_hex("13 -7 9 9 -12 b -2", res_buf, sizeof(res_buf));
    assert(rc > 0);
    Mpz res_v;
    parse_hex_mpz(res_v.v, res_buf);
    mpz_abs(res_v.v, res_v.v);
    assert(mpz_cmp_ui(res_v.v, 11234685UL) == 0);
    assert(ss_k2_fast_res_even4_deg3_hex("13 -7 0 9 -12 b -2", res_buf, sizeof(res_buf)) == -1);
    std::vector<Mpz> zero_norms(3);
    mpz_set_ui(zero_norms[0].v, 0);
    mpz_set_ui(zero_norms[1].v, 1);
    mpz_set_ui(zero_norms[2].v, 15);
    Mpz test_fb_prod(15UL);
    batch_strip_product_mpz(zero_norms, test_fb_prod.v);
    assert(mpz_cmp_ui(zero_norms[0].v, 0) == 0 && mpz_cmp_ui(zero_norms[1].v, 1) == 0 && mpz_cmp_ui(zero_norms[2].v, 1) == 0);
    printf("[PASS] 2. GMP fast_res_even4_deg3 (C4=9, 3||rn, c4==0 guard) & batch_strip (0/1 guard) verified\n");

    // 3. In-process las_engine special-q descent check on ss128_conj42_even.poly
    std::string poly_p = "polys/ss128_conj42_even.poly";
    FILE *fp = std::fopen(poly_p.c_str(), "r");
    if (!fp) poly_p = "solvers/ss_k2/polys/ss128_conj42_even.poly";
    else std::fclose(fp);

    las::PolyPair pp = las::PolyPair::load(poly_p);
    auto all_p = las::sieve_primes_upto(65536);
    las::SideFB fb[2];
    fb[0] = las::build_side_fb(pp, 0, 65536, 2048, 4096, all_p, 2);
    fb[1] = las::build_side_fb(pp, 1, 65536, 2048, 4096, all_p, 2);
    las_engine::SideSmallTD std_td[2] = {las_engine::build_small_td(fb[0]), las_engine::build_small_td(fb[1])};
    las_engine::Config cfg;
    cfg.poly_path = poly_p; cfg.sqside = 1; cfg.logI = 11;
    cfg.lim[0] = 65536; cfg.lim[1] = 65536; cfg.lpb[0] = 22; cfg.lpb[1] = 22;
    cfg.mfb[0] = 44; cfg.mfb[1] = 44; cfg.galois = las::GaloisMode::AUTOM2_NEG;
    cfg.quiet = true; cfg.verify_all = true; cfg.exit_early = 2;
    las_engine::ThreadWork tw;
    std::memset(tw.surv_map, -1, sizeof(tw.surv_map));
    std::vector<las::Relation> rels;
    u64 surv = 0, pts = 0;
    for (u64 q = 65537; rels.empty() && q < 66000; q += 2) {
        if (!las::is_prime64(q)) continue;
        auto rs = las::filter_galois_roots(las::find_poly_roots_mod(pp, 1, q), q, cfg.galois);
        for (u64 r : rs) {
            las::QBasis qb = las::reduce_q_lattice(q, r, pp.skew);
            las_engine::SpecialQ sq{q, r, qb, las::compute_J_safe(qb, cfg.logI, pp.skew)};
            las_engine::sieve_special_q(pp, fb, std_td, cfg, sq, tw, rels, surv, pts);
            if (!rels.empty()) break;
        }
    }
    assert(!rels.empty());
    printf("[PASS] 3. In-process las_engine special-q descent produced %zu verified ss-128 relation(s)!\n", rels.size());
    return 0;
}
#endif
