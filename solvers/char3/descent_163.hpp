#pragma once

#include "descent.hpp"
#include "frob_rep_163.hpp"
#include "lin_alg_block.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

namespace char3 {

// ============================================================================
// Stack-allocated Poly6_163 over GF(729) with MAX_CAP = 256 (for deg 163!)
// ============================================================================
struct Poly6_163 {
    static constexpr int MAX_CAP = 256;
    int deg = -1;
    uint16_t c[MAX_CAP]{};

    static Poly6_163 zero() { return Poly6_163{}; }
    static Poly6_163 constant(uint16_t a) {
        Poly6_163 p;
        if (a != GF729::ZERO) { p.deg = 0; p.c[0] = a; }
        return p;
    }
    static Poly6_163 x() {
        Poly6_163 p;
        p.deg = 1;
        p.c[0] = GF729::ZERO;
        p.c[1] = GF729::ONE;
        return p;
    }

    bool is_zero() const { return deg < 0; }
    void trim() {
        while (deg >= 0 && c[deg] == GF729::ZERO) --deg;
    }

    static Poly6_163 from_poly12(const Poly12& p) {
        CHAR3_REQUIRE(static_cast<int>(p.c.size()) <= MAX_CAP,
                      "Poly6_163::from_poly12: degree exceeds MAX_CAP");
        Poly6_163 r;
        r.deg = p.deg();
        for (int i = 0; i <= r.deg; ++i) r.c[i] = GF729::from12(p.c[i]);
        r.trim();
        return r;
    }

    Poly12 to_poly12() const {
        if (deg < 0) return Poly12::zero();
        std::vector<uint32_t> out(deg + 1);
        for (int i = 0; i <= deg; ++i) out[i] = GF729::to12(c[i]);
        return Poly12(std::move(out));
    }

    Poly6_163 monic() const {
        if (deg < 0 || c[deg] == GF729::ONE) return *this;
        uint16_t inv_lc = GF729::inv(c[deg]);
        Poly6_163 r;
        r.deg = deg;
        for (int i = 0; i <= deg; ++i) r.c[i] = GF729::mul(c[i], inv_lc);
        return r;
    }

    static Poly6_163 add(const Poly6_163& a, const Poly6_163& b) {
        const auto& F = GF729::instance();
        Poly6_163 r;
        int m = std::max(a.deg, b.deg);
        r.deg = m;
        for (int i = 0; i <= m; ++i) {
            uint16_t ai = (i <= a.deg) ? a.c[i] : GF729::ZERO;
            uint16_t bi = (i <= b.deg) ? b.c[i] : GF729::ZERO;
            r.c[i] = F.add(ai, bi);
        }
        r.trim();
        return r;
    }

    static Poly6_163 sub(const Poly6_163& a, const Poly6_163& b) {
        const auto& F = GF729::instance();
        Poly6_163 r;
        int m = std::max(a.deg, b.deg);
        r.deg = m;
        for (int i = 0; i <= m; ++i) {
            uint16_t ai = (i <= a.deg) ? a.c[i] : GF729::ZERO;
            uint16_t bi = (i <= b.deg) ? b.c[i] : GF729::ZERO;
            r.c[i] = F.sub(ai, bi);
        }
        r.trim();
        return r;
    }

    static Poly6_163 neg(const Poly6_163& a) {
        Poly6_163 r;
        r.deg = a.deg;
        for (int i = 0; i <= a.deg; ++i) r.c[i] = GF729::neg(a.c[i]);
        return r;
    }

    static Poly6_163 mul(const Poly6_163& a, const Poly6_163& b) {
        if (a.deg < 0 || b.deg < 0) return zero();
        const auto& F = GF729::instance();
        Poly6_163 r;
        r.deg = a.deg + b.deg;
        CHAR3_REQUIRE(r.deg < MAX_CAP, "Poly6_163::mul: product degree exceeds MAX_CAP");
        for (int i = 0; i <= r.deg; ++i) r.c[i] = GF729::ZERO;
        for (int i = 0; i <= a.deg; ++i) {
            uint16_t ai = a.c[i];
            if (ai == GF729::ZERO) continue;
            for (int j = 0; j <= b.deg; ++j) {
                uint16_t bj = b.c[j];
                if (bj == GF729::ZERO) continue;
                r.c[i + j] = F.add(r.c[i + j], GF729::mul(ai, bj));
            }
        }
        r.trim();
        return r;
    }

    static Poly6_163 mulmod(const Poly6_163& a, const Poly6_163& b, const Poly6_163& m) {
        CHAR3_REQUIRE(m.deg >= 0 && m.deg < MAX_CAP, "Poly6_163::mulmod: invalid modulus degree");
        if (a.deg < 0 || b.deg < 0) return zero();
        const auto& F = GF729::instance();
        int prod_deg = a.deg + b.deg;
        CHAR3_REQUIRE(prod_deg < 2 * MAX_CAP, "Poly6_163::mulmod: product degree exceeds buffer");
        uint16_t buf[2 * MAX_CAP];
        for (int i = 0; i <= prod_deg; ++i) buf[i] = GF729::ZERO;
        for (int i = 0; i <= a.deg; ++i) {
            uint16_t ai = a.c[i];
            if (ai == GF729::ZERO) continue;
            for (int j = 0; j <= b.deg; ++j) {
                uint16_t bj = b.c[j];
                if (bj == GF729::ZERO) continue;
                buf[i + j] = F.add(buf[i + j], GF729::mul(ai, bj));
            }
        }
        int dm = m.deg;
        uint16_t inv_lc = (m.c[dm] == GF729::ONE) ? GF729::ONE : GF729::inv(m.c[dm]);
        for (int i = prod_deg; i >= dm; --i) {
            uint16_t v = buf[i];
            if (v == GF729::ZERO) continue;
            uint16_t co = (inv_lc == GF729::ONE) ? v : GF729::mul(v, inv_lc);
            int sh = i - dm;
            buf[i] = GF729::ZERO;
            for (int j = 0; j < dm; ++j) {
                uint16_t mj = m.c[j];
                if (mj != GF729::ZERO) buf[sh + j] = F.sub(buf[sh + j], GF729::mul(co, mj));
            }
        }
        Poly6_163 r;
        r.deg = std::min(prod_deg, dm - 1);
        for (int i = 0; i <= r.deg; ++i) r.c[i] = buf[i];
        r.trim();
        return r;
    }

    static std::pair<Poly6_163, Poly6_163> divmod(const Poly6_163& a, const Poly6_163& b) {
        CHAR3_REQUIRE(b.deg >= 0 && b.deg < MAX_CAP,
                      "Poly6_163::divmod: division by zero or invalid degree");
        const auto& F = GF729::instance();
        Poly6_163 rem = a;
        int db = b.deg;
        if (rem.deg < db) return {zero(), rem};
        uint16_t inv_lc = (b.c[db] == GF729::ONE) ? GF729::ONE : GF729::inv(b.c[db]);
        Poly6_163 q;
        q.deg = rem.deg - db;
        for (int i = 0; i <= q.deg; ++i) q.c[i] = GF729::ZERO;
        while (rem.deg >= db) {
            int sh = rem.deg - db;
            uint16_t co = (inv_lc == GF729::ONE) ? rem.c[rem.deg] : GF729::mul(rem.c[rem.deg], inv_lc);
            q.c[sh] = co;
            for (int i = 0; i <= db; ++i) {
                uint16_t bi = b.c[i];
                if (bi != GF729::ZERO) rem.c[sh + i] = F.sub(rem.c[sh + i], GF729::mul(co, bi));
            }
            rem.trim();
        }
        q.trim();
        return {q, rem};
    }

    static Poly6_163 cube_mod(const Poly6_163& a, const Poly6_163& m) {
        CHAR3_REQUIRE(m.deg >= 0 && m.deg < MAX_CAP, "Poly6_163::cube_mod: invalid modulus degree");
        if (a.deg < 0) return zero();
        const auto& F = GF729::instance();
        int top = 3 * a.deg;
        CHAR3_REQUIRE(top < 3 * MAX_CAP, "Poly6_163::cube_mod: degree exceeds buffer");
        uint16_t buf[3 * MAX_CAP];
        for (int i = 0; i <= top; ++i) buf[i] = GF729::ZERO;
        for (int i = 0; i <= a.deg; ++i) {
            if (a.c[i] != GF729::ZERO) buf[3 * i] = GF729::cube(a.c[i]);
        }
        int dm = m.deg;
        uint16_t inv_lc = (m.c[dm] == GF729::ONE) ? GF729::ONE : GF729::inv(m.c[dm]);
        for (int i = top; i >= dm; --i) {
            uint16_t v = buf[i];
            if (v == GF729::ZERO) continue;
            uint16_t co = (inv_lc == GF729::ONE) ? v : GF729::mul(v, inv_lc);
            int sh = i - dm;
            buf[i] = GF729::ZERO;
            for (int j = 0; j < dm; ++j) {
                uint16_t mj = m.c[j];
                if (mj != GF729::ZERO) buf[sh + j] = F.sub(buf[sh + j], GF729::mul(co, mj));
            }
        }
        Poly6_163 r;
        r.deg = std::min(top, dm - 1);
        for (int i = 0; i <= r.deg; ++i) r.c[i] = buf[i];
        r.trim();
        return r;
    }

    Poly6_163 deriv() const {
        if (deg <= 0) return zero();
        Poly6_163 r;
        r.deg = deg - 1;
        for (int i = 1; i <= deg; ++i) {
            int rem = i % 3;
            if (rem == 0) r.c[i - 1] = GF729::ZERO;
            else if (rem == 1) r.c[i - 1] = c[i];
            else r.c[i - 1] = GF729::neg(c[i]);
        }
        r.trim();
        return r;
    }

    Poly6_163 coeff_cube() const {
        Poly6_163 r;
        r.deg = deg;
        for (int i = 0; i <= deg; ++i) r.c[i] = GF729::cube(c[i]);
        return r;
    }

    Poly6_163 coeff_frob9() const {
        Poly6_163 r;
        r.deg = deg;
        for (int i = 0; i <= deg; ++i) r.c[i] = GF729::frob9(c[i]);
        return r;
    }

    template <size_t K>
    static bool fast_smooth_test(const Poly6_163& f_in, const std::array<int, K>& check_degs) {
        Poly6_163 f = f_in.monic();
        int n = f.deg;
        if (n <= 1) return true;
        int max_k = 0;
        for (int k : check_degs) if (k > max_k) max_k = k;

        Poly6_163 x729 = x();
        for (int s = 0; s < 6; ++s) x729 = cube_mod(x729, f);

        thread_local std::vector<Poly6_163> xp;
        if (static_cast<int>(xp.size()) < n) xp.resize(static_cast<size_t>(n));
        xp[0] = constant(GF729::ONE);
        xp[1] = x729;
        for (int i = 2; i < n; ++i) xp[i] = mulmod(xp[i - 1], x729, f);

        const auto& F = GF729::instance();
        auto apply_frob = [&](const Poly6_163& g) -> Poly6_163 {
            Poly6_163 out;
            out.deg = n - 1;
            for (int j = 0; j < n; ++j) out.c[j] = GF729::ZERO;
            for (int i = 0; i <= g.deg; ++i) {
                uint16_t ci = g.c[i];
                if (ci == GF729::ZERO) continue;
                const Poly6_163& xi = xp[i];
                for (int j = 0; j <= xi.deg; ++j) {
                    uint16_t xij = xi.c[j];
                    if (xij != GF729::ZERO) out.c[j] = F.add(out.c[j], GF729::mul(ci, xij));
                }
            }
            out.trim();
            return out;
        };

        Poly6_163 acc = f.deriv();
        if (acc.is_zero()) return true;
        Poly6_163 h = x();
        for (int k = 1; k <= max_k; ++k) {
            h = apply_frob(h);
            for (int ck : check_degs) {
                if (k == ck) {
                    acc = mulmod(acc, sub(h, x()), f);
                    if (acc.is_zero()) return true;
                }
            }
        }
        return acc.is_zero();
    }
};

// ============================================================================
// Complete 3-Layer Individual-Log Descent Engine for char3-163
//   Frobenius rep: q = 81, h0 = sigma, h1 = Y^2 + Y, I163 = X^163 + X^82 - sigma
//   Layer 1: CF split over GF(3^6) (deg <= 81) into 20-smooth factors
//   Layer 2: Classical Special-Q over GF(3^6) (13..20 -> <=12 -> <=8 -> A4={1,2,3,4,6,8})
//   Layer 3: Even degs split in half over GF(3^12) (factor 2), D=4->3->2->1
// ============================================================================
class Char3_163Descent {
public:
    static constexpr uint32_t SIGMA = Char3_163FrobRep::SIGMA;
    static constexpr uint32_t NEG_SIGMA = SIGMA + GF3_12::TWO; // sigma^(-1) == -sigma!

    const Char3_163FrobRep& rep;
    const FactorBaseTable163& fb;
    U320 n_mod;
    U320 inv81_mod_n;
    U320 inv27_mod_n;
    Poly6_163 I6;
    Poly12 h1_pows[8];
    Poly12 H6_poly;        // h1(Y)^3 = Y^6 + Y^3
    uint32_t sigma_pows[4]; // 1, sigma, -1, -sigma
    uint16_t neg_sigma6_pows[4]; // (-sigma)^j in GF(729): 1, -sigma, -1, +sigma

    struct PolyKey {
        std::array<uint32_t, 5> c{};
        bool operator==(const PolyKey& o) const { return c == o.c; }
    };
    struct PolyKeyHash {
        size_t operator()(const PolyKey& k) const {
            uint64_t h = 0x9e3779b97f4a7c15ULL;
            for (uint32_t v : k.c) h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return static_cast<size_t>(h);
        }
    };

    mutable std::mutex cache_mtx;
    mutable std::unordered_map<PolyKey, U320, PolyKeyHash> log_cache;

    mutable std::atomic<uint64_t> stat_deg2_calls{0};
    mutable std::atomic<uint64_t> stat_deg2_direct{0};
    mutable std::atomic<uint64_t> stat_deg2_flip{0};
    mutable std::atomic<uint64_t> stat_deg2_q27{0};
    mutable std::atomic<uint64_t> stat_deg3_calls{0};
    mutable std::atomic<uint64_t> stat_deg4_calls{0};
    mutable std::atomic<uint64_t> stat_cache_hits{0};

    Char3_163Descent(const Char3_163FrobRep& rep_, const FactorBaseTable163& fb_)
        : rep(rep_), fb(fb_), n_mod(rep_.n_mod) {
        inv81_mod_n = U320::inv_mod_prime(U320(81), n_mod);
        inv27_mod_n = U320::inv_mod_prime(U320(27), n_mod);
        I6 = Poly6_163::from_poly12(rep.I_poly);
        h1_pows[0] = Poly12::constant(GF3_12::ONE);
        for (int i = 1; i < 8; ++i) h1_pows[i] = Poly12::mul(h1_pows[i - 1], rep.h1_poly);
        H6_poly = h1_pows[3]; // Y^6 + Y^3

        sigma_pows[0] = GF3_12::ONE;
        sigma_pows[1] = SIGMA;
        sigma_pows[2] = GF3_12::TWO;
        sigma_pows[3] = NEG_SIGMA;

        neg_sigma6_pows[0] = GF729::ONE;
        neg_sigma6_pows[1] = GF729::from12(NEG_SIGMA);
        neg_sigma6_pows[2] = GF729::TWO;
        neg_sigma6_pows[3] = GF729::from12(SIGMA);

        (void)GF729::instance();
        (void)SubfieldBases::instance();
    }

    // 6-fold Galois canonicalization under a -> a^9 (Phi_2: z -> z^(3^(2*163)))
    // log(P^(9^j)) == b_mult[j % 3] * log(P) (mod n)
    std::pair<PolyKey, int> canonical_key(const Poly12& P) const {
        CHAR3_REQUIRE(P.deg() >= 2 && P.deg() <= 4,
                      "Char3_163Descent::canonical_key: expected degree in [2, 4]");
        PolyKey best;
        best.c.fill(GF3_12::ZERO);
        for (int i = 0; i <= P.deg(); ++i) best.c[i] = P.c[i];
        int best_j = 0;

        PolyKey cur = best;
        for (int j = 1; j < 6; ++j) {
            for (int i = 0; i <= P.deg(); ++i) cur.c[i] = GF3_12::frob9(cur.c[i]);
            if (cur.c < best.c) {
                best = cur;
                best_j = j;
            }
        }
        return {best, best_j};
    }

    U320 scale_frob_log(const U320& v, int shift) const {
        int r = ((shift % 3) + 3) % 3;
        if (r == 0) return v;
        return U320::mul_mod(v, rep.b_mult[r], n_mod);
    }

    bool lookup_cache(const Poly12& P, U320& out) const {
        auto [key, j] = canonical_key(P);
        std::lock_guard<std::mutex> lk(cache_mtx);
        auto it = log_cache.find(key);
        if (it == log_cache.end()) return false;
        stat_cache_hits.fetch_add(1, std::memory_order_relaxed);
        out = scale_frob_log(it->second, -j);
        return true;
    }

    void store_cache(const Poly12& P, const U320& log_P) const {
        auto [key, j] = canonical_key(P);
        U320 canon_log = scale_frob_log(log_P, j);
        std::lock_guard<std::mutex> lk(cache_mtx);
        auto it = log_cache.find(key);
        if (it != log_cache.end() && it->second != canon_log) {
            std::fprintf(stderr, "[FATAL CACHE MISMATCH char3-163] deg=%d j=%d old=0x%s new=0x%s\n",
                         P.deg(), j, it->second.to_hex().c_str(), canon_log.to_hex().c_str());
            for (int k = 0; k <= P.deg(); ++k) std::fprintf(stderr, "  P.c[%d]=%u\n", k, P.c[k]);
            throw std::runtime_error("Char3_163Descent: inconsistent cached discrete log");
        }
        log_cache[key] = canon_log;
    }

    // ========================================================================
    // Degree 1 over GF(3^12)
    // ========================================================================
    U320 log_deg1(const Poly12& P) const {
        CHAR3_REQUIRE(P.deg() == 1, "Char3_163Descent::log_deg1: expected degree-1 polynomial");
        Poly12 pm = P.monic();
        return fb.log_linear(rep, GF3_12::neg(pm.c[0]));
    }

    // ========================================================================
    // Degree 2 -> 1 Direct Projective (q = 81) for h0 = sigma, h1 = Y^2 + Y
    //   Assumes p1 != 1 (p1 == 1 is handled in O(1) by GKZ Remark 1!)
    //   RHS numerator: R(Y) = a*Y^3 + (a+c)*Y^2 + (c+sigma)*Y + b*sigma
    // ========================================================================
    bool try_deg2_direct(uint32_t p1, uint32_t p0, U320& out_log) const {
        const auto& F = GF3_12::instance();
        uint32_t q1 = GF3_12::frob81(p1);
        uint32_t q0 = GF3_12::frob81(p0);
        CHAR3_REQUIRE(q1 != GF3_12::ONE, "try_deg2_direct (163): p1 == 1 must use GKZ Remark 1");

        // u = (q1 - 1)^(-1)
        uint32_t q1_m1 = F.sub(q1, GF3_12::ONE);
        uint32_t u = GF3_12::inv(q1_m1);
        uint32_t one_m_q1 = GF3_12::neg(q1_m1);

        // a(s) = s;  c(s) = c1*s + c0;  b(s) = b1*s + b0
        uint32_t a1 = GF3_12::ONE, a0 = GF3_12::ZERO;
        uint32_t c1 = GF3_12::mul(u, F.sub(F.sub(GF3_12::sqr(q1), q1), q0));
        uint32_t c0 = GF3_12::mul(u, SIGMA);
        uint32_t ns_q0 = GF3_12::mul(NEG_SIGMA, q0);
        uint32_t b1 = GF3_12::mul(ns_q0, F.add(one_m_q1, c1));
        uint32_t b0 = GF3_12::mul(ns_q0, c0);

        auto test_s = [&](uint32_t s) -> bool {
            uint32_t a = F.add(GF3_12::mul(a1, s), a0);
            uint32_t b = F.add(GF3_12::mul(b1, s), b0);
            uint32_t c = F.add(GF3_12::mul(c1, s), c0);
            if (a == GF3_12::ZERO) return false;
            uint32_t denom = F.sub(b, GF3_12::frob81(a));
            if (denom == GF3_12::ZERO) return false;
            uint32_t c_minus_ab = F.sub(c, GF3_12::mul(a, b));
            if (c_minus_ab == GF3_12::ZERO) return false;
            uint32_t lhs = GF3_12::mul(GF3_12::frob81(denom), denom);
            uint32_t rhs = GF3_12::mul(rep.bluher_B, GF3_12::frob81(c_minus_ab));
            if (lhs != rhs) return false;

            uint32_t scale = GF3_12::div(c_minus_ab, denom);
            U320 sum_lhs(0);
            for (int i = 0; i < 82; ++i) {
                uint32_t root = F.sub(GF3_12::mul(scale, rep.bluher_roots[i]), a);
                sum_lhs = U320::add_mod(sum_lhs, fb.log_linear(rep, root), n_mod);
            }
            // Quotient of R(Y) / Q(Y) is a*(Y - y_cof) where y_cof = q1 - 1 - c/a
            uint32_t y_cof = F.sub(q1_m1, GF3_12::div(c, a));
            uint32_t cof_root = GF3_12::inv_frob81(y_cof);
            U320 cof_log = fb.log_linear(rep, cof_root);
            out_log = U320::sub_mod(U320::mul_mod(sum_lhs, inv81_mod_n, n_mod), cof_log, n_mod);
            return true;
        };

        if (test_s(GF3_12::ZERO)) return true;

        uint32_t u0 = F.sub(b0, GF3_12::frob81(a0));
        uint32_t u0_inv81 = GF3_12::inv_frob81(u0);
        uint32_t P0 = F.sub(GF3_12::mul(u0, u0_inv81), F.sub(c0, GF3_12::mul(a0, b0)));
        uint32_t P0_81 = GF3_12::frob81(P0);
        uint32_t a1_81 = GF3_12::frob81(a1);
        uint32_t a1b1 = GF3_12::mul(a1, b1);
        uint32_t lin_rhs_coeff = F.sub(c1, F.add(GF3_12::mul(a1, b0), GF3_12::mul(a0, b1)));

        for (uint32_t w = 0; w < GF3_12::STEP_GF81; ++w) {
            uint32_t w81 = GF3_12::frob81(w);
            uint32_t u1 = F.sub(GF3_12::mul(b1, w), GF3_12::mul(a1_81, w81));
            uint32_t u1_inv81 = GF3_12::inv_frob81(u1);
            uint32_t P2 = F.add(GF3_12::mul(u1, u1_inv81), GF3_12::mul(a1b1, GF3_12::sqr(w)));
            uint32_t P1 = F.sub(
                F.add(GF3_12::mul(u1, u0_inv81), GF3_12::mul(u0, u1_inv81)),
                GF3_12::mul(lin_rhs_coeff, w));

            uint32_t P2_81 = GF3_12::frob81(P2);
            uint32_t P1_81 = GF3_12::frob81(P1);
            uint32_t det1 = F.sub(GF3_12::mul(P2_81, P1), GF3_12::mul(P2, P1_81));
            if (det1 != GF3_12::ZERO) {
                uint32_t det0 = F.sub(GF3_12::mul(P2_81, P0), GF3_12::mul(P2, P0_81));
                uint32_t lam = GF3_12::neg(GF3_12::div(det0, det1));
                if (lam != GF3_12::ZERO && GF3_12::is_in_gf81(lam)) {
                    if (test_s(GF3_12::mul(lam, w))) return true;
                }
            } else if (P2 != GF3_12::ZERO) {
                uint32_t r1 = GF3_12::div(P1, P2);
                uint32_t r0 = GF3_12::div(P0, P2);
                if (GF3_12::is_in_gf81(r1) && GF3_12::is_in_gf81(r0)) {
                    uint32_t roots[2];
                    if (F.roots_deg2(r1, r0, roots) == 2) {
                        for (int j = 0; j < 2; ++j) {
                            if (roots[j] != GF3_12::ZERO && GF3_12::is_in_gf81(roots[j])) {
                                if (test_s(GF3_12::mul(roots[j], w))) return true;
                            }
                        }
                    }
                }
            } else if (P1 != GF3_12::ZERO) {
                uint32_t lam = GF3_12::neg(GF3_12::div(P0, P1));
                if (lam != GF3_12::ZERO && GF3_12::is_in_gf81(lam)) {
                    if (test_s(GF3_12::mul(lam, w))) return true;
                }
            }
        }
        return false;
    }

    // ========================================================================
    // Fallback 2 (q' = 27) for h0 = sigma, h1 = Y^2 + Y:
    //   X^3 = (-sigma) / H6(Y),  H6(Y) = Y^6 + Y^3
    //   R7(Y) = (a^27*Y + b^27)*(c*(-sigma) + d*H6) - (a*(-sigma) + b*H6)*(c^27*Y + d^27)
    // ========================================================================
    bool try_deg2_q27(const Poly12& P, U320& out_log, int depth) const {
        const auto& F = GF3_12::instance();
        const auto& B = SubfieldBases::instance();
        uint32_t q1 = GF3_12::frob81(P.c[1]);
        uint32_t q0 = GF3_12::frob81(P.c[0]);
        Poly12 Q({q0, q1, GF3_12::ONE});

        Poly12 H6m = Poly12::mod(H6_poly, Q);
        uint32_t h6_0 = (H6m.deg() >= 0) ? H6m.c[0] : GF3_12::ZERO;
        uint32_t h6_1 = (H6m.deg() >= 1) ? H6m.c[1] : GF3_12::ZERO;

        auto mul_Y_modQ = [&](uint32_t x0, uint32_t x1, uint32_t& r0, uint32_t& r1) {
            r0 = GF3_12::neg(GF3_12::mul(q0, x1));
            r1 = F.sub(x0, GF3_12::mul(q1, x1));
        };
        auto mul_modQ = [&](uint32_t x0, uint32_t x1, uint32_t y0, uint32_t y1, uint32_t& r0, uint32_t& r1) {
            uint32_t p0 = GF3_12::mul(x0, y0);
            uint32_t p1 = F.add(GF3_12::mul(x0, y1), GF3_12::mul(x1, y0));
            uint32_t p2 = GF3_12::mul(x1, y1);
            r0 = F.sub(p0, GF3_12::mul(q0, p2));
            r1 = F.sub(p1, GF3_12::mul(q1, p2));
        };

        auto eval_lhs27 = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) -> U320 {
            U320 lhs_sum(0);
            auto add_cube_term = [&](uint32_t u, uint32_t v) {
                if (u == GF3_12::ZERO) return;
                uint32_t root = GF3_12::neg(GF3_12::cbrt(GF3_12::div(v, u)));
                lhs_sum = U320::add_mod(lhs_sum, fb.log_linear(rep, root), n_mod);
            };
            add_cube_term(c, d);
            for (int ai = 0; ai < 27; ++ai) {
                uint32_t alpha = (ai == 26) ? GF3_12::ZERO : (uint32_t(ai) * GF3_12::STEP_GF27);
                add_cube_term(F.sub(a, GF3_12::mul(alpha, c)), F.sub(b, GF3_12::mul(alpha, d)));
            }
            return U320::mul_mod(lhs_sum, inv27_mod_n, n_mod);
        };

        struct SavedCand {
            U320 lhs_scaled;
            std::vector<std::pair<Poly12, int>> deg2_facs;
        };
        std::vector<SavedCand> type1_cands, type2_cands;

        const PolyKey p_key = canonical_key(P).first;
        static std::atomic<uint64_t> q27_tid{0};
        thread_local std::mt19937_64 rng(
            0x1632727271234567ULL ^ (q27_tid.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL));
        const int min_trials = (depth == 0) ? 8000 : 5000;
        const int max_trials = (depth == 0) ? 50000 : 25000;
        for (int trial = 0; trial < max_trials; ++trial) {
            if (trial >= min_trials &&
                (type1_cands.size() >= 2 || (trial >= 2 * min_trials && (!type1_cands.empty() || !type2_cands.empty())))) {
                break;
            }
            uint32_t c = GF3_12::ONE;
            uint32_t d = static_cast<uint32_t>(rng() % GF3_12::Q);
            uint32_t c27 = GF3_12::ONE;
            uint32_t d27 = GF3_12::frob27(d);

            // t1 = c*(-sigma) + d*H6 mod Q
            uint32_t t1_0 = F.add(GF3_12::mul(c, NEG_SIGMA), GF3_12::mul(d, h6_0));
            uint32_t t1_1 = GF3_12::mul(d, h6_1);
            uint32_t yt1_0, yt1_1;
            mul_Y_modQ(t1_0, t1_1, yt1_0, yt1_1);

            // u2 = c^27*Y + d^27;  sn_u2 = (-sigma)*u2;  h6_u2 = H6*u2 mod Q
            uint32_t sn_u2_0 = GF3_12::mul(NEG_SIGMA, d27);
            uint32_t sn_u2_1 = GF3_12::mul(NEG_SIGMA, c27);
            uint32_t h6_u2_0, h6_u2_1;
            mul_modQ(h6_0, h6_1, d27, c27, h6_u2_0, h6_u2_1);

            uint8_t mat[8][8];
            for (int k = 0; k < 4; ++k) {
                uint32_t ek = B.e27[k];
                uint32_t ek27 = GF3_12::frob27(ek);
                uint32_t ca0 = F.sub(GF3_12::mul(ek27, yt1_0), GF3_12::mul(ek, sn_u2_0));
                uint32_t ca1 = F.sub(GF3_12::mul(ek27, yt1_1), GF3_12::mul(ek, sn_u2_1));
                uint32_t cb0 = F.sub(GF3_12::mul(ek27, t1_0), GF3_12::mul(ek, h6_u2_0));
                uint32_t cb1 = F.sub(GF3_12::mul(ek27, t1_1), GF3_12::mul(ek, h6_u2_1));
                const auto& a0c = B.to27[ca0];
                const auto& a1c = B.to27[ca1];
                const auto& b0c = B.to27[cb0];
                const auto& b1c = B.to27[cb1];
                for (int j = 0; j < 4; ++j) {
                    mat[j][k] = a0c[j];
                    mat[4 + j][k] = a1c[j];
                    mat[j][4 + k] = b0c[j];
                    mat[4 + j][4 + k] = b1c[j];
                }
            }
            uint8_t basis[8][8];
            int nb = Char3_97Descent::nullspace_8x8_gf27(B, mat, basis);
            if (nb < 2) continue;

            for (int bi = 0; bi < nb; ++bi) {
                uint32_t a = B.from27(basis[bi][0], basis[bi][1], basis[bi][2], basis[bi][3]);
                uint32_t b = B.from27(basis[bi][4], basis[bi][5], basis[bi][6], basis[bi][7]);
                uint32_t a27 = GF3_12::frob27(a), b27 = GF3_12::frob27(b);
                uint32_t m11 = F.sub(GF3_12::mul(a27, d), GF3_12::mul(b, c27));
                uint32_t m01 = F.sub(GF3_12::mul(b27, d), GF3_12::mul(b, d27));
                uint32_t m10 = GF3_12::mul(NEG_SIGMA, F.sub(GF3_12::mul(a27, c), GF3_12::mul(a, c27)));
                uint32_t m00 = GF3_12::mul(NEG_SIGMA, F.sub(GF3_12::mul(b27, c), GF3_12::mul(a, d27)));
                // R7(Y) = m11*Y^7 + m01*Y^6 + m11*Y^4 + m01*Y^3 + m10*Y + m00
                Poly12 R7({m00, m10, GF3_12::ZERO, m01, m11, GF3_12::ZERO, m01, m11});
                if (R7.is_zero()) continue;
                auto [cof, rem] = Poly12::divmod(R7, Q);
                CHAR3_REQUIRE(rem.is_zero(), "try_deg2_q27 (163): Q did not divide R7");
                Poly12 cof_x = cof.coeff_frob(8);
                auto fac = Poly12::factor_over_subfield(cof_x, 12);
                bool two_smooth = true;
                bool direct_ok = true;
                U320 lin_cof_log(0), direct_deg2_log(0);
                std::vector<std::pair<Poly12, int>> d2s;
                for (const auto& [fp, mult] : fac) {
                    if (fp.deg() > 2 || (fp.deg() == 2 && canonical_key(fp).first == p_key)) {
                        two_smooth = false;
                        break;
                    }
                    if (fp.deg() == 1) {
                        U320 fl = log_deg1(fp);
                        if (mult > 1) fl = U320::mul_mod(fl, U320(mult), n_mod);
                        lin_cof_log = U320::add_mod(lin_cof_log, fl, n_mod);
                    } else {
                        d2s.push_back({fp, mult});
                        if (direct_ok) {
                            U320 fl;
                            if (fp.c[1] == GF3_12::ONE) {
                                try_log_deg2_recursive(fp, depth + 1, fl);
                            } else if (!lookup_cache(fp, fl)) {
                                if (!try_deg2_direct(fp.c[1], fp.c[0], fl)) {
                                    direct_ok = false;
                                } else {
                                    store_cache(fp, fl);
                                }
                            }
                            if (direct_ok) {
                                if (mult > 1) fl = U320::mul_mod(fl, U320(mult), n_mod);
                                direct_deg2_log = U320::add_mod(direct_deg2_log, fl, n_mod);
                            }
                        }
                    }
                }
                if (!two_smooth) continue;
                U320 lhs_val = U320::sub_mod(eval_lhs27(a, b, c, d), lin_cof_log, n_mod);
                if (direct_ok) {
                    out_log = U320::sub_mod(lhs_val, direct_deg2_log, n_mod);
                    return true;
                }
                if (depth < 2) {
                    if (d2s.size() == 1 && type1_cands.size() < 4) type1_cands.push_back({lhs_val, std::move(d2s)});
                    else if (d2s.size() == 2 && type2_cands.size() < 3) type2_cands.push_back({lhs_val, std::move(d2s)});
                }
            }
        }

        if (depth < 2) {
            for (const auto& cand : type1_cands) {
                U320 fl;
                if (try_log_deg2_recursive(cand.deg2_facs[0].first, depth + 1, fl)) {
                    if (cand.deg2_facs[0].second > 1) fl = U320::mul_mod(fl, U320(cand.deg2_facs[0].second), n_mod);
                    out_log = U320::sub_mod(cand.lhs_scaled, fl, n_mod);
                    return true;
                }
            }
            for (const auto& cand : type2_cands) {
                U320 f0, f1;
                if (try_log_deg2_recursive(cand.deg2_facs[0].first, depth + 1, f0) &&
                    try_log_deg2_recursive(cand.deg2_facs[1].first, depth + 1, f1)) {
                    if (cand.deg2_facs[0].second > 1) f0 = U320::mul_mod(f0, U320(cand.deg2_facs[0].second), n_mod);
                    if (cand.deg2_facs[1].second > 1) f1 = U320::mul_mod(f1, U320(cand.deg2_facs[1].second), n_mod);
                    out_log = U320::sub_mod(cand.lhs_scaled, U320::add_mod(f0, f1, n_mod), n_mod);
                    return true;
                }
            }
        }
        return false;
    }

    bool try_log_deg2_recursive(const Poly12& P_in, int depth, U320& out_log) const {
        Poly12 P = P_in.monic();
        uint32_t r2[2];
        if (GF3_12::instance().roots_deg2(P.c[1], P.c[0], r2) == 2) {
            out_log = U320::add_mod(fb.log_linear(rep, r2[0]), fb.log_linear(rep, r2[1]), n_mod);
            return true;
        }
        // GKZ Remark 1 for h0 = sigma, h1 = Y^2 + Y:
        // When p1 == 1: P(X) = X^2 + X + p0 => Q(Y) = h1(Y) + q0 = (q0/sigma)*h1(Y)*(X + sigma/q0)
        // => 81 * log(P) == log(X - (-sigma/q0)) (mod n)!
        if (P.c[1] == GF3_12::ONE) {
            uint32_t q0 = GF3_12::frob81(P.c[0]);
            if (q0 == GF3_12::ZERO) {
                out_log = U320(0);
            } else {
                uint32_t root = GF3_12::div(NEG_SIGMA, q0);
                out_log = U320::mul_mod(fb.log_linear(rep, root), inv81_mod_n, n_mod);
            }
            return true;
        }
        if (lookup_cache(P, out_log)) return true;
        stat_deg2_calls.fetch_add(1, std::memory_order_relaxed);

        // 1. Direct projective 2->1 (q = 81)
        if (try_deg2_direct(P.c[1], P.c[0], out_log)) {
            stat_deg2_direct.fetch_add(1, std::memory_order_relaxed);
            store_cache(P, out_log);
            return true;
        }

        // 2. Fallback 1: Frobenius flip h1(Y)^2 * P(X) == Q'(Y)
        //   Q'(Y) = p0*Y^4 + (2*p0)*Y^3 + (p0 + p1*sigma)*Y^2 + (p1*sigma)*Y + 2
        const PolyKey p_key = canonical_key(P).first;
        std::vector<std::pair<Poly12, int>> flip_fac;
        bool flip_is_2smooth = false;
        {
            const auto& F = GF3_12::instance();
            uint32_t p1 = P.c[1], p0 = P.c[0];
            uint32_t p1_s = GF3_12::mul(p1, SIGMA);
            Poly12 Qp({
                GF3_12::TWO,
                p1_s,
                F.add(p0, p1_s),
                GF3_12::neg(p0),
                p0
            });
            flip_fac = Poly12::factor_over_subfield(Qp.coeff_frob(8), 12);
            flip_is_2smooth = true;
            bool ok_dir = true;
            U320 acc(0);
            for (const auto& [fp, mult] : flip_fac) {
                if (fp.deg() > 2 || (fp.deg() == 2 && canonical_key(fp).first == p_key)) {
                    flip_is_2smooth = false;
                    ok_dir = false;
                    break;
                }
                U320 fl(0);
                if (fp.deg() == 1) {
                    fl = log_deg1(fp);
                } else if (fp.c[1] == GF3_12::ONE) {
                    try_log_deg2_recursive(fp, depth + 1, fl);
                } else if (!lookup_cache(fp, fl)) {
                    if (!try_deg2_direct(fp.c[1], fp.c[0], fl)) ok_dir = false;
                    else store_cache(fp, fl);
                }
                if (ok_dir) {
                    if (mult > 1) fl = U320::mul_mod(fl, U320(mult), n_mod);
                    acc = U320::add_mod(acc, fl, n_mod);
                }
            }
            if (ok_dir) {
                out_log = U320::mul_mod(acc, U320(81), n_mod);
                stat_deg2_flip.fetch_add(1, std::memory_order_relaxed);
                store_cache(P, out_log);
                return true;
            }
        }

        // 3. Fallback 2: q' = 27 linear algebra
        if (try_deg2_q27(P, out_log, depth)) {
            stat_deg2_q27.fetch_add(1, std::memory_order_relaxed);
            store_cache(P, out_log);
            return true;
        }

        // 4. Fallback 3: recurse on flip's 2-smooth factors
        if (flip_is_2smooth && depth < 2) {
            bool ok = true;
            U320 acc(0);
            for (const auto& [fp, mult] : flip_fac) {
                U320 fl(0);
                if (fp.deg() == 1) fl = log_deg1(fp);
                else if (!try_log_deg2_recursive(fp, depth + 1, fl)) { ok = false; break; }
                if (mult > 1) fl = U320::mul_mod(fl, U320(mult), n_mod);
                acc = U320::add_mod(acc, fl, n_mod);
            }
            if (ok) {
                out_log = U320::mul_mod(acc, U320(81), n_mod);
                stat_deg2_flip.fetch_add(1, std::memory_order_relaxed);
                store_cache(P, out_log);
                return true;
            }
        }
        return false;
    }

    U320 log_deg2(const Poly12& P_in) const {
        U320 res;
        if (try_log_deg2_recursive(P_in, 0, res)) return res;
        static std::atomic<uint64_t> prom_tid{0};
        thread_local std::mt19937_64 rng_p(
            0x1639182736455667ULL ^ (prom_tid.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL));
        for (int att = 0; att < 16; ++att) {
            uint32_t r = static_cast<uint32_t>(rng_p() % GF3_12::Q);
            Poly12 P3 = Poly12::mul(P_in.monic(), Poly12::linear(GF3_12::neg(r)));
            auto l3 = try_log_degD_over12<3>(P3, 1);
            if (!l3) continue;
            res = U320::sub_mod(*l3, fb.log_linear(rep, r), n_mod);
            store_cache(P_in.monic(), res);
            return res;
        }
        throw std::runtime_error("Char3_163Descent::log_deg2 failed after 16 degree-3 promotion attempts");
    }

    // ========================================================================
    // Degree D -> D-1 over GF(3^12) (D in {3, 4}) for h0 = sigma, h1 = Y^2 + Y
    //   tilde(F)(Y) = sum_{i=0..M} f_i * sigma^i * h1(Y)^(M - i)
    // ========================================================================
    template <int D>
    std::optional<U320> try_log_degD_over12(const Poly12& P_in, int parallel_threads = 1) const {
        static_assert(D == 3 || D == 4);
        constexpr int M_DEG = D - 1;
        constexpr int DIM = 3 * D;

        Poly12 P = P_in.monic();
        CHAR3_REQUIRE(P.deg() == D, "try_log_degD_over12 (163): polynomial degree mismatch");
        U320 cached;
        if (lookup_cache(P, cached)) return cached;

        if constexpr (D == 3) stat_deg3_calls.fetch_add(1, std::memory_order_relaxed);
        else stat_deg4_calls.fetch_add(1, std::memory_order_relaxed);

        const auto& F = GF3_12::instance();
        const auto& B = SubfieldBases::instance();

        uint32_t q_arr[D];
        Poly12 Q;
        Q.c.resize(D + 1);
        for (int i = 0; i < D; ++i) {
            q_arr[i] = GF3_12::frob81(P.c[i]);
            Q.c[i] = q_arr[i];
        }
        Q.c[D] = GF3_12::ONE;

        // Precompute Y^i mod Q and (sigma^i * h1(Y)^(M_DEG - i)) mod Q!
        uint32_t yi_modQ[D][D];
        uint32_t hi_modQ[D][D];
        Poly12 hi_polys[D];
        for (int i = 0; i < D; ++i) {
            for (int k = 0; k < D; ++k) yi_modQ[i][k] = GF3_12::ZERO;
            yi_modQ[i][i] = GF3_12::ONE;

            hi_polys[i] = Poly12::scalar_mul(h1_pows[M_DEG - i], sigma_pows[i]);
            Poly12 hm = Poly12::mod(hi_polys[i], Q);
            for (int k = 0; k < D; ++k) hi_modQ[i][k] = (k <= hm.deg()) ? hm.c[k] : GF3_12::ZERO;
        }

        uint32_t eb_arr[3] = {B.e81[0], B.e81[1], B.e81[2]};
        uint32_t eb81_arr[3] = {
            GF3_12::frob81(B.e81[0]), GF3_12::frob81(B.e81[1]), GF3_12::frob81(B.e81[2])
        };

        Poly12 found_F, found_G, found_cof_x;
        bool found = false;

        static std::atomic<uint64_t> degD_tid{0};
        thread_local std::mt19937_64 rng(
            0x163343434abcdef1ULL ^ (degD_tid.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL));
        for (int trial = 0; trial < 2000000 && !found; ++trial) {
            uint32_t g_param = static_cast<uint32_t>(rng() % GF3_12::Q);
            uint32_t g_param81 = GF3_12::frob81(g_param);
            uint32_t g_param2 = GF3_12::ZERO;

            uint32_t tG[D], G81[D];
            for (int k = 0; k < D; ++k) { tG[k] = GF3_12::ZERO; G81[k] = GF3_12::ZERO; }
            if constexpr (D == 3) {
                g_param2 = static_cast<uint32_t>(rng() % GF3_12::Q);
                uint32_t g_param2_81 = GF3_12::frob81(g_param2);
                G81[0] = g_param81; G81[1] = g_param2_81; G81[2] = GF3_12::ONE;
                for (int k = 0; k < D; ++k) {
                    tG[k] = F.add(hi_modQ[2][k],
                                  F.add(GF3_12::mul(g_param2, hi_modQ[1][k]), GF3_12::mul(g_param, hi_modQ[0][k])));
                }
            } else {
                G81[1] = g_param81; G81[2] = GF3_12::ONE;
                for (int k = 0; k < D; ++k) {
                    tG[k] = F.add(hi_modQ[2][k], GF3_12::mul(g_param, hi_modQ[1][k]));
                }
            }

            uint8_t mat[DIM][DIM];
            for (int i = 0; i < D; ++i) {
                uint32_t yi_tG[D], hi_G81[D];
                Char3_97Descent::poly_mul_modQ<D>(yi_modQ[i], tG, q_arr, yi_tG);
                Char3_97Descent::poly_mul_modQ<D>(hi_modQ[i], G81, q_arr, hi_G81);
                for (int b = 0; b < 3; ++b) {
                    int col = 3 * i + b;
                    uint32_t eb = eb_arr[b];
                    uint32_t eb81 = eb81_arr[b];
                    for (int k = 0; k < D; ++k) {
                        uint32_t val = F.sub(GF3_12::mul(eb81, yi_tG[k]), GF3_12::mul(eb, hi_G81[k]));
                        const auto& crd = B.to81[val];
                        mat[3 * k + 0][col] = crd[0];
                        mat[3 * k + 1][col] = crd[1];
                        mat[3 * k + 2][col] = crd[2];
                    }
                }
            }

            uint8_t basis[DIM][DIM];
            int nb = Char3_97Descent::nullspace_gf81_fixed<DIM>(B, mat, basis);
            if (nb < 2) continue;

            Poly12 Gp = (D == 3) ? Poly12({g_param, g_param2, GF3_12::ONE})
                                 : Poly12({GF3_12::ZERO, g_param, GF3_12::ONE});

            for (int bi = 0; bi < nb; ++bi) {
                std::vector<uint32_t> fc(D);
                for (int i = 0; i < D; ++i) {
                    fc[i] = B.from81(basis[bi][3 * i], basis[bi][3 * i + 1], basis[bi][3 * i + 2]);
                }
                Poly12 Fp(std::move(fc));
                auto make_tilde = [&](const Poly12& A) {
                    Poly12 res = Poly12::zero();
                    for (int i = 0; i <= M_DEG && i <= A.deg(); ++i) {
                        if (A.c[i] != GF3_12::ZERO) {
                            res = Poly12::add(res, Poly12::scalar_mul(hi_polys[i], A.c[i]));
                        }
                    }
                    return res;
                };
                Poly12 Rnum = Poly12::sub(
                    Poly12::mul(Fp.coeff_frob(4), make_tilde(Gp)),
                    Poly12::mul(make_tilde(Fp), Gp.coeff_frob(4)));
                if (Rnum.is_zero()) continue;

                auto [cof, rem] = Poly12::divmod(Rnum, Q);
                CHAR3_REQUIRE(rem.is_zero(), "try_log_degD_over12 (163): Q did not divide Rnum");
                Poly12 cof_x = cof.coeff_frob(8);
                auto fac = Poly12::factor_over_subfield(cof_x, 12);
                bool ok = true;
                for (const auto& [fp, mult] : fac) {
                    if (fp.deg() > M_DEG) { ok = false; break; }
                }
                if (ok) {
                    if constexpr (D == 3) {
                        std::vector<std::pair<Poly12, int>> lhs_facs;
                        auto app = [&](const Poly12& poly) {
                            if (poly.deg() <= 0) return;
                            for (auto& fm : Poly12::factor_over_subfield(poly, 12)) lhs_facs.push_back(std::move(fm));
                        };
                        app(Gp);
                        for (int ai = 0; ai < 81; ++ai) {
                            uint32_t alpha = (ai == 80) ? GF3_12::ZERO : (uint32_t(ai) * GF3_12::STEP_GF81);
                            app(Poly12::sub(Fp, Poly12::scalar_mul(Gp, alpha)));
                        }
                        bool all_good = true;
                        U320 cof_sum(0);
                        for (const auto& [fp, mult] : fac) {
                            U320 fl(0);
                            if (fp.deg() == 1) fl = log_deg1(fp);
                            else if (!try_log_deg2_recursive(fp, 0, fl)) { all_good = false; break; }
                            if (mult > 1) fl = U320::mul_mod(fl, U320(mult), n_mod);
                            cof_sum = U320::add_mod(cof_sum, fl, n_mod);
                        }
                        if (!all_good) continue;

                        U320 lhs_sum(0);
                        if (parallel_threads > 1 && lhs_facs.size() > 8) {
                            std::atomic<size_t> next_idx{0};
                            std::atomic<bool> failed_any{false};
                            std::mutex exc_mtx;
                            std::exception_ptr worker_exc = nullptr;
                            std::vector<U320> partial(parallel_threads, U320(0));
                            std::vector<std::thread> workers;
                            workers.reserve(parallel_threads);
                            ThreadJoinGuard join_guard{workers, &failed_any};
                            for (int t = 0; t < parallel_threads; ++t) {
                                workers.emplace_back([&, t]() {
                                    try {
                                        U320 loc(0);
                                        while (!failed_any.load(std::memory_order_relaxed)) {
                                            size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                                            if (idx >= lhs_facs.size()) break;
                                            U320 fl(0);
                                            const auto& fp = lhs_facs[idx].first;
                                            if (fp.deg() == 1) fl = log_deg1(fp);
                                            else if (!try_log_deg2_recursive(fp, 0, fl)) {
                                                failed_any.store(true, std::memory_order_relaxed);
                                                break;
                                            }
                                            if (lhs_facs[idx].second > 1) {
                                                fl = U320::mul_mod(fl, U320(lhs_facs[idx].second), n_mod);
                                            }
                                            loc = U320::add_mod(loc, fl, n_mod);
                                        }
                                        partial[t] = loc;
                                    } catch (...) {
                                        failed_any.store(true, std::memory_order_relaxed);
                                        std::lock_guard<std::mutex> lk(exc_mtx);
                                        if (!worker_exc) worker_exc = std::current_exception();
                                    }
                                });
                            }
                            join_guard.join_all();
                            if (worker_exc) std::rethrow_exception(worker_exc);
                            if (failed_any.load()) continue;
                            for (const auto& pv : partial) lhs_sum = U320::add_mod(lhs_sum, pv, n_mod);
                        } else {
                            for (const auto& [fp, mult] : lhs_facs) {
                                U320 fl(0);
                                if (fp.deg() == 1) fl = log_deg1(fp);
                                else if (!try_log_deg2_recursive(fp, 0, fl)) { all_good = false; break; }
                                if (mult > 1) fl = U320::mul_mod(fl, U320(mult), n_mod);
                                lhs_sum = U320::add_mod(lhs_sum, fl, n_mod);
                            }
                            if (!all_good) continue;
                        }
                        U320 res = U320::sub_mod(U320::mul_mod(lhs_sum, inv81_mod_n, n_mod), cof_sum, n_mod);
                        store_cache(P, res);
                        return res;
                    } else {
                        found_F = std::move(Fp);
                        found_G = std::move(Gp);
                        found_cof_x = std::move(cof_x);
                        found = true;
                        break;
                    }
                }
            }
        }
        if constexpr (D == 3) {
            return std::nullopt;
        }
        if (!found) {
            return std::nullopt;
        }

        std::vector<std::pair<Poly12, int>> lhs_factors;
        auto append_factors = [&](const Poly12& poly, std::vector<std::pair<Poly12, int>>& dst) {
            if (poly.deg() <= 0) return;
            for (auto& fm : Poly12::factor_over_subfield(poly, 12)) dst.push_back(std::move(fm));
        };
        append_factors(found_G, lhs_factors);
        for (int ai = 0; ai < 81; ++ai) {
            uint32_t alpha = (ai == 80) ? GF3_12::ZERO : (uint32_t(ai) * GF3_12::STEP_GF81);
            append_factors(Poly12::sub(found_F, Poly12::scalar_mul(found_G, alpha)), lhs_factors);
        }
        auto cof_factors = Poly12::factor_over_subfield(found_cof_x, 12);

        auto solve_child = [&](const Poly12& fp) -> U320 {
            if (fp.deg() == 1) return log_deg1(fp);
            if (fp.deg() == 2) return log_deg2(fp);
            if constexpr (D == 4) {
                if (fp.deg() == 3) return log_degD_over12<3>(fp, 1);
            }
            throw std::runtime_error("Char3_163Descent::solve_child: unexpected child polynomial degree");
        };

        U320 lhs_sum(0);
        if (parallel_threads > 1 && lhs_factors.size() > 8) {
            std::atomic<size_t> next_idx{0};
            std::atomic<bool> failed_any{false};
            std::mutex exc_mtx;
            std::exception_ptr worker_exc = nullptr;
            std::vector<U320> partial(parallel_threads, U320(0));
            std::vector<std::thread> workers;
            workers.reserve(parallel_threads);
            ThreadJoinGuard join_guard{workers, &failed_any};
            for (int t = 0; t < parallel_threads; ++t) {
                workers.emplace_back([&, t]() {
                    try {
                        U320 loc(0);
                        while (!failed_any.load(std::memory_order_relaxed)) {
                            size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= lhs_factors.size()) break;
                            U320 fl = solve_child(lhs_factors[idx].first);
                            if (lhs_factors[idx].second > 1) fl = U320::mul_mod(fl, U320(lhs_factors[idx].second), n_mod);
                            loc = U320::add_mod(loc, fl, n_mod);
                        }
                        partial[t] = loc;
                    } catch (...) {
                        failed_any.store(true, std::memory_order_relaxed);
                        std::lock_guard<std::mutex> lk(exc_mtx);
                        if (!worker_exc) worker_exc = std::current_exception();
                    }
                });
            }
            join_guard.join_all();
            if (worker_exc) std::rethrow_exception(worker_exc);
            for (const auto& pv : partial) lhs_sum = U320::add_mod(lhs_sum, pv, n_mod);
        } else {
            for (const auto& [fp, mult] : lhs_factors) {
                U320 fl = solve_child(fp);
                if (mult > 1) fl = U320::mul_mod(fl, U320(mult), n_mod);
                lhs_sum = U320::add_mod(lhs_sum, fl, n_mod);
            }
        }

        U320 cof_sum(0);
        for (const auto& [fp, mult] : cof_factors) {
            U320 fl = solve_child(fp);
            if (mult > 1) fl = U320::mul_mod(fl, U320(mult), n_mod);
            cof_sum = U320::add_mod(cof_sum, fl, n_mod);
        }

        U320 res = U320::sub_mod(U320::mul_mod(lhs_sum, inv81_mod_n, n_mod), cof_sum, n_mod);
        store_cache(P, res);
        return res;
    }

    template <int D>
    U320 log_degD_over12(const Poly12& P_in, int parallel_threads = 1) const {
        auto res = try_log_degD_over12<D>(P_in, parallel_threads);
        if (!res) {
            throw std::runtime_error("Char3_163Descent::log_degD_over12 exhausted search trials");
        }
        return *res;
    }

    // ========================================================================
    // Layer 2: Classical Special-Q over GF(3^6) (Form 2, a = 1)
    //   X^3 = (-sigma) / H6(Y),  H6(Y) = Y^6 + Y^3
    //   R_w(Y) = sum_{j=0..d} (w1_j*Y + w0_j) * (-sigma)^j * H6(Y)^(d - j)
    //   log(Q) == 27 * log(R_w^(9)(X)) - log(L_w / Q) (mod n)
    // ========================================================================
    enum class TargetMode { TO_A4, TO_8, TO_12 };

    struct ClassicalSplit {
        Poly6_163 L_cof;
        Poly6_163 R_real;
    };

    ClassicalSplit classical_special_q_gf729(const Poly6_163& Q_in, TargetMode mode) const {
        Poly6_163 Q = Q_in.monic();
        int D = Q.deg;
        CHAR3_REQUIRE(D >= 5, "classical_special_q_gf729 (163): expected degree >= 5");

        Poly6_163 x27 = Poly6_163::x();
        for (int s = 0; s < 3; ++s) x27 = Poly6_163::cube_mod(x27, Q);

        Poly6_163 r0 = Q, r1 = x27;
        Poly6_163 t0 = Poly6_163::zero(), t1 = Poly6_163::constant(GF729::ONE);
        while (r1.deg > D / 2) {
            auto [q, r2] = Poly6_163::divmod(r0, r1);
            Poly6_163 t2 = Poly6_163::sub(t0, Poly6_163::mul(q, t1));
            r0 = r1; r1 = r2;
            t0 = t1; t1 = t2;
        }
        Poly6_163 u0 = Poly6_163::neg(r0), u1 = t0;
        Poly6_163 v0 = Poly6_163::neg(r1), v1 = t1;
        if (std::max(u0.deg, u1.deg) > std::max(v0.deg, v1.deg)) {
            std::swap(u0, v0);
            std::swap(u1, v1);
        }

        // H6_6(Y) = Y^6 + Y^3 in GF(729)[Y], precompute powers up to 23 (23*6+1 = 139 < 256)
        Poly6_163 H6_6;
        H6_6.deg = 6;
        for (int i = 0; i < 6; ++i) H6_6.c[i] = GF729::ZERO;
        H6_6.c[3] = GF729::ONE;
        H6_6.c[6] = GF729::ONE;

        constexpr int MAX_H6_POW = 24;
        Poly6_163 H6_pows[MAX_H6_POW];
        H6_pows[0] = Poly6_163::constant(GF729::ONE);
        for (int i = 1; i < MAX_H6_POW; ++i) H6_pows[i] = Poly6_163::mul(H6_pows[i - 1], H6_6);

        auto verify_allowed = [&](const Poly6_163& p) -> bool {
            if (p.deg <= 1) return true;
            if (mode == TargetMode::TO_A4) {
                static constexpr std::array<int, 2> CHK = {6, 8};
                if (!Poly6_163::fast_smooth_test(p, CHK)) return false;
            } else if (mode == TargetMode::TO_8) {
                static constexpr std::array<int, 4> CHK = {5, 6, 7, 8};
                if (!Poly6_163::fast_smooth_test(p, CHK)) return false;
            } else {
                static constexpr std::array<int, 6> CHK = {7, 8, 9, 10, 11, 12};
                if (!Poly6_163::fast_smooth_test(p, CHK)) return false;
            }
            auto fac = Poly12::factor_over_subfield(p.to_poly12(), 6);
            for (const auto& [fp, mult] : fac) {
                int df = fp.deg();
                if (mode == TargetMode::TO_A4) {
                    if (!(df <= 4 || df == 6 || df == 8)) return false;
                } else if (mode == TargetMode::TO_8) {
                    if (df > 8) return false;
                } else {
                    if (df > 12) return false;
                }
            }
            return true;
        };

        auto make_Lw = [&](const Poly6_163& w0, const Poly6_163& w1) -> Poly6_163 {
            Poly6_163 L;
            L.deg = std::max(w0.deg, w1.deg >= 0 ? w1.deg + 27 : -1);
            for (int i = 0; i <= L.deg; ++i) L.c[i] = GF729::ZERO;
            for (int i = 0; i <= w0.deg; ++i) L.c[i] = w0.c[i];
            const auto& F = GF729::instance();
            for (int i = 0; i <= w1.deg; ++i) {
                if (w1.c[i] != GF729::ZERO) L.c[i + 27] = F.add(L.c[i + 27], w1.c[i]);
            }
            L.trim();
            return L;
        };

        auto [u_cof, u_rem] = Poly6_163::divmod(make_Lw(u0, u1), Q);
        auto [v_cof, v_rem] = Poly6_163::divmod(make_Lw(v0, v1), Q);
        CHAR3_REQUIRE(u_rem.is_zero() && v_rem.is_zero(),
                      "classical_special_q_gf729 (163): lattice basis does not vanish mod Q");

        const auto& F6 = GF729::instance();
        static std::atomic<uint64_t> cq_tid{0};
        thread_local std::mt19937_64 rng(
            0x1636666777788889ULL ^ (cq_tid.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL));

        auto try_ab = [&](const Poly6_163& a_p, const Poly6_163& b_p, ClassicalSplit& out) -> bool {
            Poly6_163 L_cof = Poly6_163::add(Poly6_163::mul(a_p, u_cof), Poly6_163::mul(b_p, v_cof));
            if (L_cof.deg < 0) return false;
            if (!verify_allowed(L_cof)) return false;

            Poly6_163 tw0 = Poly6_163::add(Poly6_163::mul(a_p, u0), Poly6_163::mul(b_p, v0));
            Poly6_163 tw1 = Poly6_163::add(Poly6_163::mul(a_p, u1), Poly6_163::mul(b_p, v1));
            Poly6_163 w0 = tw0.coeff_cube();
            Poly6_163 w1 = tw1.coeff_cube();
            int d = std::max(w0.deg, w1.deg);
            if (d < 0 || d >= MAX_H6_POW) return false;

            // R_w(Y) = sum_{j=0..d} (w1_j*Y + w0_j) * (-sigma)^j * H6(Y)^(d - j)
            Poly6_163 Rw = Poly6_163::zero();
            for (int j = 0; j <= d; ++j) {
                uint16_t w0j = (j <= w0.deg) ? w0.c[j] : GF729::ZERO;
                uint16_t w1j = (j <= w1.deg) ? w1.c[j] : GF729::ZERO;
                if (w0j == GF729::ZERO && w1j == GF729::ZERO) continue;
                uint16_t sc = neg_sigma6_pows[j & 3];
                uint16_t sw0 = GF729::mul(w0j, sc);
                uint16_t sw1 = GF729::mul(w1j, sc);
                const Poly6_163& hp = H6_pows[d - j];
                if (sw0 != GF729::ZERO) {
                    for (int k = 0; k <= hp.deg; ++k) {
                        if (hp.c[k] != GF729::ZERO) {
                            while (Rw.deg < k) Rw.c[++Rw.deg] = GF729::ZERO;
                            Rw.c[k] = F6.add(Rw.c[k], GF729::mul(sw0, hp.c[k]));
                        }
                    }
                }
                if (sw1 != GF729::ZERO) {
                    for (int k = 0; k <= hp.deg; ++k) {
                        if (hp.c[k] != GF729::ZERO) {
                            while (Rw.deg < k + 1) Rw.c[++Rw.deg] = GF729::ZERO;
                            Rw.c[k + 1] = F6.add(Rw.c[k + 1], GF729::mul(sw1, hp.c[k]));
                        }
                    }
                }
            }
            Rw.trim();
            Poly6_163 R_real = Rw.coeff_frob9(); // R_w^(1/81) in GF(3^6)
            if (R_real.deg < 0) return false;
            if (!verify_allowed(R_real)) return false;

            out.L_cof = L_cof;
            out.R_real = R_real;
            return true;
        };

        ClassicalSplit split;
        for (uint16_t b0 = 0; b0 < GF729::Q; ++b0) {
            if (try_ab(Poly6_163::constant(GF729::ONE), Poly6_163::constant(b0), split)) return split;
        }
        for (int tr = 0; tr < 300000; ++tr) {
            uint16_t a0 = static_cast<uint16_t>(rng() % GF729::Q);
            uint16_t b0 = static_cast<uint16_t>(rng() % GF729::Q);
            Poly6_163 ap; ap.deg = 1; ap.c[0] = a0; ap.c[1] = GF729::ONE;
            if (try_ab(ap, Poly6_163::constant(b0), split)) return split;
        }
        for (int tr = 0; tr < 2000000; ++tr) {
            uint16_t a0 = static_cast<uint16_t>(rng() % GF729::Q);
            uint16_t b0 = static_cast<uint16_t>(rng() % GF729::Q);
            uint16_t b1 = static_cast<uint16_t>(rng() % GF729::QM1);
            Poly6_163 ap; ap.deg = 1; ap.c[0] = a0; ap.c[1] = GF729::ONE;
            Poly6_163 bp; bp.deg = 1; bp.c[0] = b0; bp.c[1] = b1;
            if (try_ab(ap, bp, split)) return split;
        }
        throw std::runtime_error("Char3_163Descent::classical_special_q_gf729 exhausted all search trials");
    }

    // ========================================================================
    // Solve logarithm of ANY monic irreducible polynomial P(X) in GF(3^6)[X]
    // ========================================================================
    U320 log_irred_gf729(const Poly12& P_in, int parallel_threads = 1, bool verbose = false) const {
        Poly12 P = P_in.monic();
        int d = P.deg();
        if (d <= 0) return U320(0);
        if (d == 1) return log_deg1(P);
        if (d == 2) {
            uint32_t r[2];
            int nr = GF3_12::instance().roots_deg2(P.c[1], P.c[0], r);
            CHAR3_REQUIRE(nr == 2, "log_irred_gf729 (163): deg-2 failed to split over GF(3^12)");
            return U320::mul_mod(fb.log_linear(rep, r[0]), U320(2), n_mod);
        }
        if (d == 3) return log_degD_over12<3>(P, 1);
        if (d == 4) {
            auto fac = Poly12::factor_over_subfield(P, 12);
            CHAR3_REQUIRE(fac.size() == 2 && fac[0].first.deg() == 2 && fac[0].second == 1,
                          "log_irred_gf729 (163): deg-4 did not split into 2 deg-2 factors");
            return U320::mul_mod(log_deg2(fac[0].first), U320(2), n_mod);
        }
        if (d == 6) {
            auto fac = Poly12::factor_over_subfield(P, 12);
            CHAR3_REQUIRE(fac.size() == 2 && fac[0].first.deg() == 3 && fac[0].second == 1,
                          "log_irred_gf729 (163): deg-6 did not split into 2 deg-3 factors");
            return U320::mul_mod(log_degD_over12<3>(fac[0].first, parallel_threads), U320(2), n_mod);
        }
        if (d == 8) {
            auto fac = Poly12::factor_over_subfield(P, 12);
            CHAR3_REQUIRE(fac.size() == 2 && fac[0].first.deg() == 4 && fac[0].second == 1,
                          "log_irred_gf729 (163): deg-8 did not split into 2 deg-4 factors");
            return U320::mul_mod(log_degD_over12<4>(fac[0].first, parallel_threads), U320(2), n_mod);
        }

        // Classical Special-Q schedule:
        //   d in {5, 7}   -> A4 = {1,2,3,4,6,8}
        //   d in {9..12}  -> <= 8
        //   d in {13..20} -> <= 12
        TargetMode mode = (d <= 7) ? TargetMode::TO_A4
                        : (d <= 12) ? TargetMode::TO_8
                                    : TargetMode::TO_12;
        auto t0 = std::chrono::steady_clock::now();
        ClassicalSplit sp = classical_special_q_gf729(Poly6_163::from_poly12(P), mode);
        if (verbose) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::printf("    [ClassQ] deg %d -> L_cof(deg %d), R_real(deg %d) in %.1f ms\n",
                        d, sp.L_cof.deg, sp.R_real.deg, ms);
            std::fflush(stdout);
        }

        auto eval_poly6_log = [&](const Poly6_163& f) -> U320 {
            auto fac = Poly12::factor_over_subfield(f.to_poly12(), 6);
            U320 acc(0);
            for (const auto& [fp, mult] : fac) {
                U320 fl = log_irred_gf729(fp, parallel_threads, verbose);
                if (mult > 1) fl = U320::mul_mod(fl, U320(mult), n_mod);
                acc = U320::add_mod(acc, fl, n_mod);
            }
            return acc;
        };

        U320 log_L = eval_poly6_log(sp.L_cof);
        U320 log_R = eval_poly6_log(sp.R_real);
        return U320::sub_mod(U320::mul_mod(log_R, U320(27), n_mod), log_L, n_mod);
    }

    // ========================================================================
    // Layer 1: Initial Continued-Fraction Split over GF(3^6)[X] (deg <= 81 -> 20-smooth!)
    // ========================================================================
    U320 individual_log(const Poly12& z_in, int nthreads = 0, bool verbose = true) const {
        if (nthreads <= 0) {
            nthreads = static_cast<int>(std::thread::hardware_concurrency());
            if (nthreads < 1) nthreads = 1;
            if (nthreads > 10) nthreads = 10;
        } else if (nthreads > 256) {
            nthreads = 256;
        }
        Poly6_163 z0 = Poly6_163::from_poly12(Poly12::mod(z_in, rep.I_poly));
        CHAR3_REQUIRE(z0.deg >= 0, "Char3_163Descent::individual_log: zero input element");
        if (z0.deg == 0) return U320(0);

        std::vector<uint16_t> lin_roots;
        std::vector<U320> lin_logs;
        for (uint16_t g6 = 0; g6 < GF729::QM1 && lin_roots.size() < 64; ++g6) {
            uint32_t g12 = GF729::to12(g6);
            if (rep.orbit_id[g12] < 0) continue;
            lin_roots.push_back(g6);
            lin_logs.push_back(fb.log_linear(rep, g12));
        }

        // 20-smooth check: divisors of {11, 12, 13, 14, 15, 16, 17, 18, 19, 20} cover ALL 1..20!
        auto is_layer1_smooth = [&](const Poly6_163& f) -> bool {
            static constexpr std::array<int, 10> L1_CHECK = {11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
            if (!Poly6_163::fast_smooth_test(f, L1_CHECK)) return false;
            auto fac = Poly12::factor_over_subfield(f.to_poly12(), 6);
            for (const auto& [fp, mult] : fac) {
                if (fp.deg() > 20) return false;
            }
            return true;
        };

        auto t_l1 = std::chrono::steady_clock::now();
        std::atomic<bool> found_flag{false};
        std::atomic<uint64_t> total_trials{0};
        std::mutex res_mtx;
        std::exception_ptr worker_exc = nullptr;
        Poly6_163 win_r, win_t;
        U320 win_shift_log(0);

        // I163(X) = X^163 + X^82 - sigma => X^163 = 2*X^82 + sigma (trinomial reduction!)
        const uint16_t sigma6 = GF729::from12(SIGMA);

        auto worker = [&](int tid) {
            try {
                std::mt19937_64 rng(0x163a2b3c4d5e6f71ULL ^ (uint64_t(tid) * 0x9e3779b97f4a7c15ULL));
                Poly6_163 cur = z0;
                U320 cur_log(0);
                for (int k = 0; k < 60; ++k) {
                    size_t idx = rng() % lin_roots.size();
                    Poly6_163 lin; lin.deg = 1; lin.c[0] = GF729::neg(lin_roots[idx]); lin.c[1] = GF729::ONE;
                    cur = Poly6_163::mulmod(cur, lin, I6);
                    cur_log = U320::add_mod(cur_log, lin_logs[idx], n_mod);
                }

                size_t step_idx = tid % lin_roots.size();
                uint16_t step_neg_r = GF729::neg(lin_roots[step_idx]);
                U320 step_log = lin_logs[step_idx];
                const auto& F6 = GF729::instance();

                while (!found_flag.load(std::memory_order_relaxed)) {
                    Poly6_163 nxt;
                    uint16_t top = (cur.deg == 162) ? cur.c[162] : GF729::ZERO;
                    for (int i = 0; i < 163; ++i) {
                        uint16_t v = (i > 0 && i - 1 <= cur.deg) ? cur.c[i - 1] : GF729::ZERO;
                        if (i <= cur.deg) v = F6.add(v, GF729::mul(cur.c[i], step_neg_r));
                        nxt.c[i] = v;
                    }
                    if (top != GF729::ZERO) {
                        nxt.c[82] = F6.sub(nxt.c[82], top);
                        nxt.c[0] = F6.add(nxt.c[0], GF729::mul(top, sigma6));
                    }
                    nxt.deg = 162;
                    nxt.trim();
                    cur = nxt;
                    cur_log = U320::add_mod(cur_log, step_log, n_mod);
                    total_trials.fetch_add(1, std::memory_order_relaxed);

                    if (cur.deg <= 0) continue;

                    // XGCD rational reconstruction: t * cur == r (mod I163), deg(r), deg(t) <= 81
                    Poly6_163 r0 = I6, r1 = cur;
                    Poly6_163 t0 = Poly6_163::zero(), t1 = Poly6_163::constant(GF729::ONE);
                    while (r1.deg > 81) {
                        auto [q, r2] = Poly6_163::divmod(r0, r1);
                        Poly6_163 t2 = Poly6_163::sub(t0, Poly6_163::mul(q, t1));
                        r0 = r1; r1 = r2;
                        t0 = t1; t1 = t2;
                    }
                    if (r1.deg > 0 && t1.deg >= 0 && is_layer1_smooth(r1) && is_layer1_smooth(t1)) {
                        std::lock_guard<std::mutex> lk(res_mtx);
                        if (!found_flag.exchange(true)) {
                            win_r = r1;
                            win_t = t1;
                            win_shift_log = cur_log;
                        }
                        break;
                    }
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(res_mtx);
                if (!worker_exc) worker_exc = std::current_exception();
                found_flag.store(true, std::memory_order_relaxed);
            }
        };

        std::vector<std::thread> threads;
        threads.reserve(nthreads);
        ThreadJoinGuard join_guard{threads, &found_flag};
        for (int t = 0; t < nthreads; ++t) threads.emplace_back(worker, t);
        join_guard.join_all();
        if (worker_exc) std::rethrow_exception(worker_exc);

        double l1_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_l1).count();
        auto fac_r = Poly12::factor_over_subfield(win_r.to_poly12(), 6);
        auto fac_t = Poly12::factor_over_subfield(win_t.to_poly12(), 6);

        if (verbose) {
            std::printf("  [Layer 1] CF split found in %.2fs (%llu trials, %d threads): deg(r)=%d, deg(t)=%d\n",
                        l1_sec, static_cast<unsigned long long>(total_trials.load()),
                        nthreads, win_r.deg, win_t.deg);
            std::printf("    r factor degs:");
            for (const auto& [fp, m] : fac_r) std::printf(" %d(x%d)", fp.deg(), m);
            std::printf("\n    t factor degs:");
            for (const auto& [fp, m] : fac_t) std::printf(" %d(x%d)", fp.deg(), m);
            std::printf("\n");
            std::fflush(stdout);
        }

        auto t_l23 = std::chrono::steady_clock::now();
        auto eval_fac_list = [&](const std::vector<std::pair<Poly12, int>>& facs) -> U320 {
            U320 acc(0);
            for (const auto& [fp, mult] : facs) {
                U320 fl = log_irred_gf729(fp, nthreads, verbose);
                if (mult > 1) fl = U320::mul_mod(fl, U320(mult), n_mod);
                acc = U320::add_mod(acc, fl, n_mod);
            }
            return acc;
        };

        U320 log_r = eval_fac_list(fac_r);
        U320 log_t = eval_fac_list(fac_t);
        U320 log_cur = U320::sub_mod(log_r, log_t, n_mod);
        U320 log_z = U320::sub_mod(log_cur, win_shift_log, n_mod);

        if (verbose) {
            double l23_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_l23).count();
            std::printf("  [Layer 2+3] Completed descent in %.2fs (deg4=%llu, deg3=%llu, deg2=%llu [dir=%llu, flip=%llu, q27=%llu], cache_hits=%llu)\n",
                        l23_sec,
                        static_cast<unsigned long long>(stat_deg4_calls.load()),
                        static_cast<unsigned long long>(stat_deg3_calls.load()),
                        static_cast<unsigned long long>(stat_deg2_calls.load()),
                        static_cast<unsigned long long>(stat_deg2_direct.load()),
                        static_cast<unsigned long long>(stat_deg2_flip.load()),
                        static_cast<unsigned long long>(stat_deg2_q27.load()),
                        static_cast<unsigned long long>(stat_cache_hits.load()));
            std::fflush(stdout);
        }
        return log_z;
    }
};

} // namespace char3
