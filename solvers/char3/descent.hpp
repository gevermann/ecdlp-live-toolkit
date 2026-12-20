#pragma once

#include "lin_alg.hpp"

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
// L1-cache-resident GF(3^6) = GF(729) Zech arithmetic + stack-allocated Poly6
//   (Exact subfield of GF(3^12) via log12 = log6 * STEP_GF729)
// ============================================================================
struct GF729 {
    static constexpr uint16_t Q = 729;
    static constexpr uint16_t QM1 = 728;
    static constexpr uint16_t ZERO = 728;
    static constexpr uint16_t ONE = 0;
    static constexpr uint16_t TWO = 364;

    uint16_t zech[QM1]{};

    static const GF729& instance() {
        static const GF729 inst;
        return inst;
    }

    static inline uint16_t from12(uint32_t a) {
        if (a == GF3_12::ZERO) return ZERO;
        assert(a % GF3_12::STEP_GF729 == 0);
        return static_cast<uint16_t>(a / GF3_12::STEP_GF729);
    }

    static inline uint32_t to12(uint16_t a) {
        return (a == ZERO) ? GF3_12::ZERO : (uint32_t(a) * GF3_12::STEP_GF729);
    }

    static inline uint16_t neg(uint16_t a) {
        if (a == ZERO) return ZERO;
        return (a >= TWO) ? static_cast<uint16_t>(a - TWO) : static_cast<uint16_t>(a + TWO);
    }

    static inline uint16_t mul(uint16_t a, uint16_t b) {
        if (a == ZERO || b == ZERO) return ZERO;
        uint32_t s = uint32_t(a) + b;
        return static_cast<uint16_t>((s >= QM1) ? (s - QM1) : s);
    }

    static inline uint16_t inv(uint16_t a) {
        assert(a != ZERO);
        return (a == 0) ? 0 : static_cast<uint16_t>(QM1 - a);
    }

    static inline uint16_t div(uint16_t a, uint16_t b) {
        assert(b != ZERO);
        if (a == ZERO) return ZERO;
        return static_cast<uint16_t>((a >= b) ? (a - b) : (a + QM1 - b));
    }

    static inline uint16_t cube(uint16_t a) {
        if (a == ZERO) return ZERO;
        return static_cast<uint16_t>((uint32_t(a) * 3u) % QM1);
    }

    static inline uint16_t frob9(uint16_t a) {
        if (a == ZERO) return ZERO;
        return static_cast<uint16_t>((uint32_t(a) * 9u) % QM1);
    }

    inline uint16_t add(uint16_t a, uint16_t b) const {
        if (a == ZERO) return b;
        if (b == ZERO) return a;
        uint16_t d = (b >= a) ? static_cast<uint16_t>(b - a) : static_cast<uint16_t>(b + QM1 - a);
        if (d == TWO) return ZERO;
        uint32_t s = uint32_t(a) + zech[d];
        return static_cast<uint16_t>((s >= QM1) ? (s - QM1) : s);
    }

    inline uint16_t sub(uint16_t a, uint16_t b) const { return add(a, neg(b)); }

private:
    GF729() {
        const auto& F12 = GF3_12::instance();
        for (uint16_t d = 0; d < QM1; ++d) {
            uint32_t z12 = F12.zech[uint32_t(d) * GF3_12::STEP_GF729];
            zech[d] = from12(z12);
        }
        assert(zech[TWO] == ZERO);
    }
};

struct Poly6 {
    static constexpr int MAX_CAP = 128;
    int deg = -1; // -1 means zero polynomial
    uint16_t c[MAX_CAP]{};

    static Poly6 zero() { return Poly6{}; }
    static Poly6 constant(uint16_t a) {
        Poly6 p;
        if (a != GF729::ZERO) { p.deg = 0; p.c[0] = a; }
        return p;
    }
    static Poly6 x() {
        Poly6 p;
        p.deg = 1;
        p.c[0] = GF729::ZERO;
        p.c[1] = GF729::ONE;
        return p;
    }

    bool is_zero() const { return deg < 0; }
    void trim() {
        while (deg >= 0 && c[deg] == GF729::ZERO) --deg;
    }

    static Poly6 from_poly12(const Poly12& p) {
        CHAR3_REQUIRE(static_cast<int>(p.c.size()) <= MAX_CAP, "Poly6::from_poly12: degree exceeds MAX_CAP");
        Poly6 r;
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

    Poly6 monic() const {
        if (deg < 0 || c[deg] == GF729::ONE) return *this;
        uint16_t inv_lc = GF729::inv(c[deg]);
        Poly6 r;
        r.deg = deg;
        for (int i = 0; i <= deg; ++i) r.c[i] = GF729::mul(c[i], inv_lc);
        return r;
    }

    static Poly6 add(const Poly6& a, const Poly6& b) {
        const auto& F = GF729::instance();
        Poly6 r;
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

    static Poly6 sub(const Poly6& a, const Poly6& b) {
        const auto& F = GF729::instance();
        Poly6 r;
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

    static Poly6 neg(const Poly6& a) {
        Poly6 r;
        r.deg = a.deg;
        for (int i = 0; i <= a.deg; ++i) r.c[i] = GF729::neg(a.c[i]);
        return r;
    }

    static Poly6 scalar_mul(const Poly6& a, uint16_t s) {
        if (s == GF729::ZERO || a.deg < 0) return zero();
        Poly6 r;
        r.deg = a.deg;
        for (int i = 0; i <= a.deg; ++i) r.c[i] = GF729::mul(a.c[i], s);
        return r;
    }

    static Poly6 mul(const Poly6& a, const Poly6& b) {
        if (a.deg < 0 || b.deg < 0) return zero();
        const auto& F = GF729::instance();
        Poly6 r;
        r.deg = a.deg + b.deg;
        CHAR3_REQUIRE(r.deg < MAX_CAP, "Poly6::mul: product degree exceeds MAX_CAP");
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

    // Multiplication reduced mod monic M (deg(a), deg(b) < deg(M) <= 100)
    static Poly6 mulmod(const Poly6& a, const Poly6& b, const Poly6& m) {
        CHAR3_REQUIRE(m.deg >= 0 && m.deg < MAX_CAP, "Poly6::mulmod: invalid modulus degree");
        if (a.deg < 0 || b.deg < 0) return zero();
        const auto& F = GF729::instance();
        int prod_deg = a.deg + b.deg;
        CHAR3_REQUIRE(prod_deg < 2 * MAX_CAP, "Poly6::mulmod: product degree exceeds buffer");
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
        Poly6 r;
        r.deg = std::min(prod_deg, dm - 1);
        for (int i = 0; i <= r.deg; ++i) r.c[i] = buf[i];
        r.trim();
        return r;
    }

    static std::pair<Poly6, Poly6> divmod(const Poly6& a, const Poly6& b) {
        CHAR3_REQUIRE(b.deg >= 0 && b.deg < MAX_CAP, "Poly6::divmod: division by zero or invalid degree");
        const auto& F = GF729::instance();
        Poly6 rem = a;
        int db = b.deg;
        if (rem.deg < db) return {zero(), rem};
        uint16_t inv_lc = (b.c[db] == GF729::ONE) ? GF729::ONE : GF729::inv(b.c[db]);
        Poly6 q;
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

    static Poly6 mod(const Poly6& a, const Poly6& m) { return divmod(a, m).second; }

    static Poly6 cube_mod(const Poly6& a, const Poly6& m) {
        CHAR3_REQUIRE(m.deg >= 0 && m.deg < MAX_CAP, "Poly6::cube_mod: invalid modulus degree");
        if (a.deg < 0) return zero();
        const auto& F = GF729::instance();
        int top = 3 * a.deg;
        CHAR3_REQUIRE(top < 3 * MAX_CAP, "Poly6::cube_mod: degree exceeds buffer");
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
        Poly6 r;
        r.deg = std::min(top, dm - 1);
        for (int i = 0; i <= r.deg; ++i) r.c[i] = buf[i];
        r.trim();
        return r;
    }

    Poly6 deriv() const {
        if (deg <= 0) return zero();
        Poly6 r;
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

    Poly6 coeff_cube() const {
        Poly6 r;
        r.deg = deg;
        for (int i = 0; i <= deg; ++i) r.c[i] = GF729::cube(c[i]);
        return r;
    }

    Poly6 coeff_frob9() const {
        Poly6 r;
        r.deg = deg;
        for (int i = 0; i <= deg; ++i) r.c[i] = GF729::frob9(c[i]);
        return r;
    }

    // Fast GKZ smoothness test over GF(729):
    // Checks whether f'(X) * prod_{k in check_degs} (X^(729^k) - X) == 0 mod f(X).
    // (Note: returns true for all square-free polys whose irreducible factor degrees divide some k in check_degs;
    //  caller verifies exact factor degrees via factor_over_subfield(f, 6) on the rare true hits!)
    template <size_t K>
    static bool fast_smooth_test(const Poly6& f_in, const std::array<int, K>& check_degs) {
        Poly6 f = f_in.monic();
        int n = f.deg;
        if (n <= 1) return true;
        int max_k = 0;
        for (int k : check_degs) if (k > max_k) max_k = k;

        // Precompute xp[i] = X^(729 * i) mod f for i = 0..n-1
        // Compute x729 = X^729 mod f via 6 cubings
        Poly6 x729 = x();
        for (int s = 0; s < 6; ++s) x729 = cube_mod(x729, f);

        thread_local std::vector<Poly6> xp;
        if (static_cast<int>(xp.size()) < n) xp.resize(static_cast<size_t>(n));
        xp[0] = constant(GF729::ONE);
        xp[1] = x729;
        for (int i = 2; i < n; ++i) xp[i] = mulmod(xp[i - 1], x729, f);

        const auto& F = GF729::instance();
        auto apply_frob = [&](const Poly6& g) -> Poly6 {
            Poly6 out;
            out.deg = n - 1;
            for (int j = 0; j < n; ++j) out.c[j] = GF729::ZERO;
            for (int i = 0; i <= g.deg; ++i) {
                uint16_t ci = g.c[i];
                if (ci == GF729::ZERO) continue;
                const Poly6& xi = xp[i];
                for (int j = 0; j <= xi.deg; ++j) {
                    uint16_t xij = xi.c[j];
                    if (xij != GF729::ZERO) out.c[j] = F.add(out.c[j], GF729::mul(ci, xij));
                }
            }
            out.trim();
            return out;
        };

        Poly6 acc = f.deriv();
        if (acc.is_zero()) return true; // 3rd power; handle via full factorization
        Poly6 h = x();
        for (int k = 1; k <= max_k; ++k) {
            h = apply_frob(h); // X^(729^k) mod f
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
// Basis conversion tables for GF(3^12) over GF(81) (dim 3) and GF(27) (dim 4)
// ============================================================================
struct SubfieldBases {
    static constexpr uint8_t Z81 = 80;
    static constexpr uint8_t Z27 = 26;

    uint32_t e81[3] = {GF3_12::ONE, 1u, 2u};
    uint32_t e27[4] = {GF3_12::ONE, 1u, 2u, 3u};

    std::vector<std::array<uint8_t, 3>> to81;
    std::vector<std::array<uint8_t, 4>> to27;

    uint8_t add81[81][81]{}, sub81[81][81]{}, mul81[81][81]{}, inv81[81]{};
    uint8_t add27[27][27]{}, sub27[27][27]{}, mul27[27][27]{}, inv27[27]{};

    static const SubfieldBases& instance() {
        static const SubfieldBases inst;
        return inst;
    }

    inline uint32_t from81(uint8_t c0, uint8_t c1, uint8_t c2) const {
        const auto& F = GF3_12::instance();
        auto t = [](uint8_t a) -> uint32_t {
            return (a == Z81) ? GF3_12::ZERO : (uint32_t(a) * GF3_12::STEP_GF81);
        };
        return F.add(F.add(t(c0), GF3_12::mul(t(c1), e81[1])), GF3_12::mul(t(c2), e81[2]));
    }

    inline uint32_t from27(uint8_t c0, uint8_t c1, uint8_t c2, uint8_t c3) const {
        const auto& F = GF3_12::instance();
        auto t = [](uint8_t a) -> uint32_t {
            return (a == Z27) ? GF3_12::ZERO : (uint32_t(a) * GF3_12::STEP_GF27);
        };
        uint32_t r = t(c0);
        r = F.add(r, GF3_12::mul(t(c1), e27[1]));
        r = F.add(r, GF3_12::mul(t(c2), e27[2]));
        r = F.add(r, GF3_12::mul(t(c3), e27[3]));
        return r;
    }

private:
    SubfieldBases() {
        const auto& F = GF3_12::instance();
        to81.resize(GF3_12::Q);
        to27.resize(GF3_12::Q);

        auto t81 = [](uint8_t a) -> uint32_t {
            return (a == Z81) ? GF3_12::ZERO : (uint32_t(a) * GF3_12::STEP_GF81);
        };
        auto f81 = [](uint32_t a) -> uint8_t {
            return (a == GF3_12::ZERO) ? Z81 : static_cast<uint8_t>(a / GF3_12::STEP_GF81);
        };
        for (int a = 0; a < 81; ++a) {
            inv81[a] = (a == Z81) ? Z81 : f81(GF3_12::inv(t81(a)));
            for (int b = 0; b < 81; ++b) {
                add81[a][b] = f81(F.add(t81(a), t81(b)));
                sub81[a][b] = f81(F.sub(t81(a), t81(b)));
                mul81[a][b] = f81(GF3_12::mul(t81(a), t81(b)));
            }
        }
        for (uint8_t c0 = 0; c0 < 81; ++c0) {
            uint32_t x0 = t81(c0);
            for (uint8_t c1 = 0; c1 < 81; ++c1) {
                uint32_t x1 = F.add(x0, GF3_12::mul(t81(c1), e81[1]));
                for (uint8_t c2 = 0; c2 < 81; ++c2) {
                    to81[F.add(x1, GF3_12::mul(t81(c2), e81[2]))] = {c0, c1, c2};
                }
            }
        }

        auto t27 = [](uint8_t a) -> uint32_t {
            return (a == Z27) ? GF3_12::ZERO : (uint32_t(a) * GF3_12::STEP_GF27);
        };
        auto f27 = [](uint32_t a) -> uint8_t {
            return (a == GF3_12::ZERO) ? Z27 : static_cast<uint8_t>(a / GF3_12::STEP_GF27);
        };
        for (int a = 0; a < 27; ++a) {
            inv27[a] = (a == Z27) ? Z27 : f27(GF3_12::inv(t27(a)));
            for (int b = 0; b < 27; ++b) {
                add27[a][b] = f27(F.add(t27(a), t27(b)));
                sub27[a][b] = f27(F.sub(t27(a), t27(b)));
                mul27[a][b] = f27(GF3_12::mul(t27(a), t27(b)));
            }
        }
        for (uint8_t c0 = 0; c0 < 27; ++c0) {
            uint32_t x0 = t27(c0);
            for (uint8_t c1 = 0; c1 < 27; ++c1) {
                uint32_t x1 = F.add(x0, GF3_12::mul(t27(c1), e27[1]));
                for (uint8_t c2 = 0; c2 < 27; ++c2) {
                    uint32_t x2 = F.add(x1, GF3_12::mul(t27(c2), e27[2]));
                    for (uint8_t c3 = 0; c3 < 27; ++c3) {
                        to27[F.add(x2, GF3_12::mul(t27(c3), e27[3]))] = {c0, c1, c2, c3};
                    }
                }
            }
        }
    }
};

// ============================================================================
// Complete 3-Layer Individual-Log Descent Engine for char3-97
// ============================================================================
class Char3_97Descent {
public:
    const Char3_97FrobRep& rep;
    const FactorBaseTable& fb;
    U320 n_mod;
    U320 inv81_mod_n;
    U320 inv27_mod_n;
    Poly6 I6;
    Poly12 h1_pows[8];
    Poly12 H6_poly; // h1(Y)^3 = Y^6 + 2

    // Canonical Galois-orbit memoization cache for degree 2, 3, 4 polynomials over GF(3^12)
    struct PolyKey {
        std::array<uint32_t, 5> c{}; // deg <= 4 monic => up to 5 coeffs
        bool operator==(const PolyKey& o) const { return c == o.c; }
    };
    struct PolyKeyHash {
        size_t operator()(const PolyKey& k) const {
            uint64_t h = 0x9e3779b97f4a7c15ULL;
            for (uint32_t v : k.c) {
                h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            }
            return static_cast<size_t>(h);
        }
    };

    mutable std::mutex cache_mtx;
    mutable std::unordered_map<PolyKey, U320, PolyKeyHash> log_cache;

    // Stats
    mutable std::atomic<uint64_t> stat_deg2_calls{0};
    mutable std::atomic<uint64_t> stat_deg2_direct{0};
    mutable std::atomic<uint64_t> stat_deg2_flip{0};
    mutable std::atomic<uint64_t> stat_deg2_q27{0};
    mutable std::atomic<uint64_t> stat_deg3_calls{0};
    mutable std::atomic<uint64_t> stat_deg4_calls{0};
    mutable std::atomic<uint64_t> stat_cache_hits{0};

    Char3_97Descent(const Char3_97FrobRep& rep_, const FactorBaseTable& fb_)
        : rep(rep_), fb(fb_), n_mod(rep_.n_mod) {
        inv81_mod_n = U320::inv_mod_prime(U320(81), n_mod);
        inv27_mod_n = U320::inv_mod_prime(U320(27), n_mod);
        I6 = Poly6::from_poly12(rep.I_poly);
        h1_pows[0] = Poly12::constant(GF3_12::ONE);
        for (int i = 1; i < 8; ++i) h1_pows[i] = Poly12::mul(h1_pows[i - 1], rep.h1_poly);
        H6_poly = h1_pows[3]; // Y^6 + 2
        // Warm up singleton tables before any multi-threaded descent
        (void)GF729::instance();
        (void)SubfieldBases::instance();
    }

    // Canonicalize monic P(X) (deg <= 4) under 12-fold Frobenius P -> P^(3^j):
    // Returns (canonical_key, j_to_canonical) such that P_canon = P^(3^j_to_canonical)
    // => log(P_canon) == 3^(97 * j) * log(P) => log(P) == 3^(-97 * j) * log(P_canon) (mod n)
    std::pair<PolyKey, int> canonical_key(const Poly12& P) const {
        CHAR3_REQUIRE(P.deg() >= 2 && P.deg() <= 4, "canonical_key: expected degree in [2, 4]");
        PolyKey best;
        best.c.fill(GF3_12::ZERO);
        for (int i = 0; i <= P.deg(); ++i) best.c[i] = P.c[i];
        int best_j = 0;

        PolyKey cur = best;
        for (int j = 1; j < 12; ++j) {
            for (int i = 0; i <= P.deg(); ++i) cur.c[i] = GF3_12::frob3(cur.c[i]);
            if (cur.c < best.c) {
                best = cur;
                best_j = j;
            }
        }
        return {best, best_j};
    }

    // Apply 3^(97 * shift) mod n to a log value (shift may be positive or negative)
    U320 scale_frob_log(const U320& v, int shift) const {
        int r = ((shift % 6) + 6) % 6;
        U320 res = v;
        int b = r % 3;
        if (b == 1) res = U320::mul_mod(res, rep.c1_mod_n, n_mod);
        else if (b == 2) res = U320::mul_mod(res, rep.c2_mod_n, n_mod);
        if (r >= 3 && !res.is_zero()) res = U320::sub(n_mod, res);
        return res;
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
            std::fprintf(stderr, "[FATAL CACHE MISMATCH char3-97] deg=%d j=%d old=0x%s new=0x%s\n",
                         P.deg(), j, it->second.to_hex().c_str(), canon_log.to_hex().c_str());
            throw std::runtime_error("Char3_97Descent: inconsistent cached discrete log");
        }
        log_cache[key] = canon_log;
    }

    // ========================================================================
    // Degree 1 over GF(3^12): instant lookup
    // ========================================================================
    U320 log_deg1(const Poly12& P) const {
        CHAR3_REQUIRE(P.deg() == 1, "log_deg1: expected degree-1 polynomial");
        Poly12 pm = P.monic();
        // pm = X + c0 = X - (-c0)
        return fb.log_linear(rep, GF3_12::neg(pm.c[0]));
    }

    // ========================================================================
    // Degree 2 -> 1 over GF(3^12): Direct Projective (q=81) + Flip + q'=27
    // ========================================================================
    bool try_deg2_direct(uint32_t p1, uint32_t p0, U320& out_log) const {
        const auto& F = GF3_12::instance();
        uint32_t q1 = GF3_12::frob81(p1);
        uint32_t q0 = GF3_12::frob81(p0);

        if (q1 == GF3_12::ZERO) {
            uint32_t diff = F.sub(q0, GF3_12::TWO);
            out_log = (diff == GF3_12::ZERO)
                          ? U320(0)
                          : U320::mul_mod(fb.log_linear(rep, GF3_12::neg(GF3_12::inv(diff))), inv81_mod_n, n_mod);
            return true;
        }
        uint32_t inv_q1 = GF3_12::inv(q1);
        uint32_t a1 = GF3_12::ONE;
        uint32_t a0 = GF3_12::ZERO;
        uint32_t c1 = GF3_12::mul(F.add(F.sub(GF3_12::sqr(q1), q0), GF3_12::TWO), inv_q1);
        uint32_t c0 = inv_q1;
        uint32_t two_minus_q0 = F.sub(GF3_12::TWO, q0);
        uint32_t b1 = GF3_12::neg(F.add(GF3_12::mul(q1, q0), GF3_12::mul(two_minus_q0, c1)));
        uint32_t b0 = GF3_12::neg(GF3_12::mul(two_minus_q0, c0));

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
            uint32_t y_cof = F.sub(q1, GF3_12::div(c, a));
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

    // Fast stack-allocated 8x8 nullspace over GF(27)
    static int nullspace_8x8_gf27(const SubfieldBases& B, uint8_t m[8][8], uint8_t basis[8][8]) {
        int piv_col[8];
        bool is_piv[8] = {};
        int r = 0;
        for (int c = 0; c < 8 && r < 8; ++c) {
            int piv = -1;
            for (int i = r; i < 8; ++i) {
                if (m[i][c] != SubfieldBases::Z27) { piv = i; break; }
            }
            if (piv < 0) continue;
            if (piv != r) {
                for (int j = c; j < 8; ++j) std::swap(m[r][j], m[piv][j]);
            }
            uint8_t invp = B.inv27[m[r][c]];
            for (int j = c; j < 8; ++j) m[r][j] = B.mul27[m[r][j]][invp];
            for (int i = 0; i < 8; ++i) {
                if (i == r || m[i][c] == SubfieldBases::Z27) continue;
                uint8_t f = m[i][c];
                for (int j = c; j < 8; ++j) {
                    m[i][j] = B.sub27[m[i][j]][B.mul27[f][m[r][j]]];
                }
            }
            piv_col[r] = c;
            is_piv[c] = true;
            ++r;
        }
        int nb = 0;
        for (int c = 0; c < 8; ++c) {
            if (is_piv[c]) continue;
            for (int j = 0; j < 8; ++j) basis[nb][j] = SubfieldBases::Z27;
            basis[nb][c] = 0;
            for (int i = 0; i < r; ++i) {
                if (m[i][c] != SubfieldBases::Z27) {
                    basis[nb][piv_col[i]] = B.sub27[SubfieldBases::Z27][m[i][c]];
                }
            }
            ++nb;
        }
        return nb;
    }

    // Fallback 2 (q'=27): find relation with 2-smooth cofactor; prefer direct-resolvable deg-2 pieces,
    // otherwise save type-1 (single deg-2) / type-2 (two deg-2) cofactors and recurse cleanly (branching factor ~1)!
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
            U320 lhs_scaled; // (1/27) * lhs_sum - linear_cof_logs
            std::vector<std::pair<Poly12, int>> deg2_facs;
        };
        std::vector<SavedCand> type1_cands;
        std::vector<SavedCand> type2_cands;

        const PolyKey p_key = canonical_key(P).first;
        static std::atomic<uint64_t> q27_tid{0};
        thread_local std::mt19937_64 rng(
            0x2727272712345678ULL ^ (q27_tid.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL));
        const int min_trials = (depth == 0) ? 8000 : 5000;
        const int max_trials = (depth == 0) ? 50000 : 25000;
        for (int trial = 0; trial < max_trials; ++trial) {
            if (trial >= min_trials && (type1_cands.size() >= 2 || (trial >= 2 * min_trials && (!type1_cands.empty() || !type2_cands.empty())))) {
                break;
            }
            uint32_t c = GF3_12::ONE;
            uint32_t d = static_cast<uint32_t>(rng() % GF3_12::Q);
            uint32_t c27 = GF3_12::ONE;
            uint32_t d27 = GF3_12::frob27(d);

            uint32_t t1_0 = F.add(c, GF3_12::mul(d, h6_0));
            uint32_t t1_1 = GF3_12::mul(d, h6_1);
            uint32_t yt1_0, yt1_1;
            mul_Y_modQ(t1_0, t1_1, yt1_0, yt1_1);
            uint32_t t2_0 = d27, t2_1 = c27;
            uint32_t h6t2_0, h6t2_1;
            mul_modQ(h6_0, h6_1, t2_0, t2_1, h6t2_0, h6t2_1);

            uint8_t mat[8][8];
            for (int k = 0; k < 4; ++k) {
                uint32_t ek = B.e27[k];
                uint32_t ek27 = GF3_12::frob27(ek);
                uint32_t ca0 = F.sub(GF3_12::mul(ek27, yt1_0), GF3_12::mul(ek, t2_0));
                uint32_t ca1 = F.sub(GF3_12::mul(ek27, yt1_1), GF3_12::mul(ek, t2_1));
                uint32_t cb0 = F.sub(GF3_12::mul(ek27, t1_0), GF3_12::mul(ek, h6t2_0));
                uint32_t cb1 = F.sub(GF3_12::mul(ek27, t1_1), GF3_12::mul(ek, h6t2_1));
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
            int nb = nullspace_8x8_gf27(B, mat, basis);
            if (nb < 2) continue;

            for (int bi = 0; bi < nb; ++bi) {
                uint32_t a = B.from27(basis[bi][0], basis[bi][1], basis[bi][2], basis[bi][3]);
                uint32_t b = B.from27(basis[bi][4], basis[bi][5], basis[bi][6], basis[bi][7]);
                uint32_t a27 = GF3_12::frob27(a), b27 = GF3_12::frob27(b);
                uint32_t m11 = F.sub(GF3_12::mul(a27, d), GF3_12::mul(b, c27));
                uint32_t m01 = F.sub(GF3_12::mul(b27, d), GF3_12::mul(b, d27));
                uint32_t m10 = F.sub(GF3_12::mul(a27, c), GF3_12::mul(a, c27));
                uint32_t m00 = F.sub(GF3_12::mul(b27, c), GF3_12::mul(a, d27));
                Poly12 R7({
                    F.add(GF3_12::mul(GF3_12::TWO, m01), m00),
                    F.add(GF3_12::mul(GF3_12::TWO, m11), m10),
                    GF3_12::ZERO, GF3_12::ZERO, GF3_12::ZERO, GF3_12::ZERO,
                    m01, m11
                });
                if (R7.is_zero()) continue;
                auto [cof, rem] = Poly12::divmod(R7, Q);
                CHAR3_REQUIRE(rem.is_zero(), "try_deg2_q27: Q did not divide R7");
                Poly12 cof_x = cof.coeff_frob(8);
                auto fac = Poly12::factor_over_subfield(cof_x, 12);
                bool two_smooth = true;
                bool direct_ok = true;
                U320 lin_cof_log(0);
                U320 direct_deg2_log(0);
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
                            if (fp.c[1] == GF3_12::ZERO) {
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
                    if (d2s.size() == 1 && type1_cands.size() < 4) {
                        type1_cands.push_back({lhs_val, std::move(d2s)});
                    } else if (d2s.size() == 2 && type2_cands.size() < 3) {
                        type2_cands.push_back({lhs_val, std::move(d2s)});
                    }
                }
            }
        }

        if (depth < 2) {
            for (const auto& cand : type1_cands) {
                U320 fl;
                if (try_log_deg2_recursive(cand.deg2_facs[0].first, depth + 1, fl)) {
                    if (cand.deg2_facs[0].second > 1) {
                        fl = U320::mul_mod(fl, U320(cand.deg2_facs[0].second), n_mod);
                    }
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
        if (P.c[1] == GF3_12::ZERO) {
            uint32_t q0 = GF3_12::frob81(P.c[0]);
            uint32_t diff = GF3_12::instance().sub(q0, GF3_12::TWO);
            out_log = (diff == GF3_12::ZERO)
                          ? U320(0)
                          : U320::mul_mod(fb.log_linear(rep, GF3_12::neg(GF3_12::inv(diff))), inv81_mod_n, n_mod);
            return true;
        }
        if (lookup_cache(P, out_log)) return true;
        stat_deg2_calls.fetch_add(1, std::memory_order_relaxed);

        // 1. Direct projective 2->1 (q = 81, ~0.23 ms, 52%)
        if (try_deg2_direct(P.c[1], P.c[0], out_log)) {
            stat_deg2_direct.fetch_add(1, std::memory_order_relaxed);
            store_cache(P, out_log);
            return true;
        }

        // 2. Fallback 1 (fast check): Frobenius flip h1(Y)^2 * P(X) == Q'(Y) with direct children
        const PolyKey p_key = canonical_key(P).first;
        std::vector<std::pair<Poly12, int>> flip_fac;
        bool flip_is_2smooth = false;
        {
            const auto& F = GF3_12::instance();
            uint32_t p1 = P.c[1], p0 = P.c[0];
            Poly12 Qp({
                F.add(GF3_12::ONE, F.add(GF3_12::mul(GF3_12::TWO, p1), p0)),
                GF3_12::ZERO,
                F.add(p1, p0),
                GF3_12::ZERO,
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
                } else if (fp.c[1] == GF3_12::ZERO) {
                    try_log_deg2_recursive(fp, depth + 1, fl);
                } else if (!lookup_cache(fp, fl)) {
                    if (!try_deg2_direct(fp.c[1], fp.c[0], fl)) {
                        ok_dir = false;
                    } else {
                        store_cache(fp, fl);
                    }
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

        // 4. Fallback 3: recurse on flip's 2-smooth factors (allows q'=27 on them!)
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

    // Top-level guaranteed degree-2 solver (if rare ~2.5% "bad" quadratic occurs at top level,
    // promote to deg 3 via P*(X - r) and descend with 100%-good children!)
    U320 log_deg2(const Poly12& P_in) const {
        U320 res;
        if (try_log_deg2_recursive(P_in, 0, res)) return res;
        static std::atomic<uint64_t> prom_tid{0};
        thread_local std::mt19937_64 rng_p(
            0x9182736455667788ULL ^ (prom_tid.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL));
        for (int att = 0; att < 16; ++att) {
            uint32_t r = static_cast<uint32_t>(rng_p() % GF3_12::Q);
            Poly12 P3 = Poly12::mul(P_in.monic(), Poly12::linear(GF3_12::neg(r)));
            auto l3 = try_log_degD_over12<3>(P3, 1);
            if (!l3) continue;
            res = U320::sub_mod(*l3, fb.log_linear(rep, r), n_mod);
            store_cache(P_in.monic(), res);
            return res;
        }
        throw std::runtime_error("Char3_97Descent::log_deg2 failed after 16 degree-3 promotion attempts");
    }

    // ========================================================================
    // Fast stack-allocated (3D x 3D) nullspace over GF(81) for D in {3, 4}
    // ========================================================================
    template <int DIM>
    static int nullspace_gf81_fixed(const SubfieldBases& B, uint8_t m[DIM][DIM], uint8_t basis[DIM][DIM]) {
        int piv_col[DIM];
        bool is_piv[DIM] = {};
        int r = 0;
        for (int c = 0; c < DIM && r < DIM; ++c) {
            int piv = -1;
            for (int i = r; i < DIM; ++i) {
                if (m[i][c] != SubfieldBases::Z81) { piv = i; break; }
            }
            if (piv < 0) continue;
            if (piv != r) {
                for (int j = c; j < DIM; ++j) std::swap(m[r][j], m[piv][j]);
            }
            uint8_t invp = B.inv81[m[r][c]];
            for (int j = c; j < DIM; ++j) m[r][j] = B.mul81[m[r][j]][invp];
            for (int i = 0; i < DIM; ++i) {
                if (i == r || m[i][c] == SubfieldBases::Z81) continue;
                uint8_t f = m[i][c];
                for (int j = c; j < DIM; ++j) {
                    m[i][j] = B.sub81[m[i][j]][B.mul81[f][m[r][j]]];
                }
            }
            piv_col[r] = c;
            is_piv[c] = true;
            ++r;
        }
        int nb = 0;
        for (int c = 0; c < DIM; ++c) {
            if (is_piv[c]) continue;
            for (int j = 0; j < DIM; ++j) basis[nb][j] = SubfieldBases::Z81;
            basis[nb][c] = 0;
            for (int i = 0; i < r; ++i) {
                if (m[i][c] != SubfieldBases::Z81) {
                    basis[nb][piv_col[i]] = B.sub81[SubfieldBases::Z81][m[i][c]];
                }
            }
            ++nb;
        }
        return nb;
    }

    // Fast fixed-degree polynomial multiplication mod monic Q (deg D <= 4) over GF(3^12)
    template <int D>
    static void poly_mul_modQ(
        const uint32_t a[D], const uint32_t b[D], const uint32_t q[D], uint32_t out[D]) {
        const auto& F = GF3_12::instance();
        uint32_t buf[2 * D - 1];
        for (int i = 0; i < 2 * D - 1; ++i) buf[i] = GF3_12::ZERO;
        for (int i = 0; i < D; ++i) {
            if (a[i] == GF3_12::ZERO) continue;
            for (int j = 0; j < D; ++j) {
                if (b[j] == GF3_12::ZERO) continue;
                buf[i + j] = F.add(buf[i + j], GF3_12::mul(a[i], b[j]));
            }
        }
        for (int i = 2 * D - 2; i >= D; --i) {
            uint32_t v = buf[i];
            if (v == GF3_12::ZERO) continue;
            int sh = i - D;
            for (int j = 0; j < D; ++j) {
                if (q[j] != GF3_12::ZERO) buf[sh + j] = F.sub(buf[sh + j], GF3_12::mul(v, q[j]));
            }
        }
        for (int i = 0; i < D; ++i) out[i] = buf[i];
    }

    // ========================================================================
    // Degree D -> D-1 over GF(3^12) via stack-allocated (3D x 3D) GF(81) Gauss
    //   D = 3 -> <= 2 (G = X + g0, ~3 ms + children)
    //   D = 4 -> <= 3 (G = X^2 + g1*X, ~5 ms + children, optional multi-threading)
    // ========================================================================
    template <int D>
    std::optional<U320> try_log_degD_over12(const Poly12& P_in, int parallel_threads = 1) const {
        static_assert(D == 3 || D == 4);
        constexpr int M_DEG = D - 1;
        constexpr int DIM = 3 * D;

        Poly12 P = P_in.monic();
        CHAR3_REQUIRE(P.deg() == D, "try_log_degD_over12: polynomial degree mismatch");
        U320 cached;
        if (lookup_cache(P, cached)) return cached;

        if constexpr (D == 3) stat_deg3_calls.fetch_add(1, std::memory_order_relaxed);
        else stat_deg4_calls.fetch_add(1, std::memory_order_relaxed);

        const auto& F = GF3_12::instance();
        const auto& B = SubfieldBases::instance();

        // Q(Y) = P^(81)(Y)
        uint32_t q_arr[D];
        Poly12 Q;
        Q.c.resize(D + 1);
        for (int i = 0; i < D; ++i) {
            q_arr[i] = GF3_12::frob81(P.c[i]);
            Q.c[i] = q_arr[i];
        }
        Q.c[D] = GF3_12::ONE;

        // Precompute Y^i mod Q and h1(Y)^(M_DEG - i) mod Q as D-element arrays
        uint32_t yi_modQ[D][D];
        uint32_t hi_modQ[D][D];
        for (int i = 0; i < D; ++i) {
            for (int k = 0; k < D; ++k) yi_modQ[i][k] = GF3_12::ZERO;
            yi_modQ[i][i] = GF3_12::ONE;

            Poly12 hm = Poly12::mod(h1_pows[M_DEG - i], Q);
            for (int k = 0; k < D; ++k) {
                hi_modQ[i][k] = (k <= hm.deg()) ? hm.c[k] : GF3_12::ZERO;
            }
        }

        // Precompute basis elements e81[b] and e81[b]^81
        uint32_t eb_arr[3] = {B.e81[0], B.e81[1], B.e81[2]};
        uint32_t eb81_arr[3] = {
            GF3_12::frob81(B.e81[0]), GF3_12::frob81(B.e81[1]), GF3_12::frob81(B.e81[2])
        };

        // Search random G until rank <= 3D - 2 gives a (D-1)-smooth cofactor!
        // For D=3: G(X) = X + g0  (deg 1, tilde_G = h1*(1 + g0*h1))
        // For D=4: G(X) = X^2 + g1*X (deg 2, g0=0 => tilde_G = h1 + g1*h1^2, deg 4 => R_num deg <= 8, cof deg <= 4!)
        Poly12 found_F, found_G, found_cof_x;
        bool found = false;

        static std::atomic<uint64_t> degD_tid{0};
        thread_local std::mt19937_64 rng(
            0x34343434abcdef01ULL ^ (degD_tid.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL));
        for (int trial = 0; trial < 2000000 && !found; ++trial) {
            uint32_t g_param = static_cast<uint32_t>(rng() % GF3_12::Q);
            uint32_t g_param81 = GF3_12::frob81(g_param);
            uint32_t g_param2 = GF3_12::ZERO;

            uint32_t tG[D], G81[D];
            for (int k = 0; k < D; ++k) { tG[k] = GF3_12::ZERO; G81[k] = GF3_12::ZERO; }
            if constexpr (D == 3) {
                g_param2 = static_cast<uint32_t>(rng() % GF3_12::Q);
                uint32_t g_param2_81 = GF3_12::frob81(g_param2);
                // G = X^2 + g1*X + g0 (2.8e11 choices, deg <= 2)
                G81[0] = g_param81; G81[1] = g_param2_81; G81[2] = GF3_12::ONE;
                for (int k = 0; k < D; ++k) {
                    tG[k] = F.add(hi_modQ[2][k],
                                  F.add(GF3_12::mul(g_param2, hi_modQ[1][k]), GF3_12::mul(g_param, hi_modQ[0][k])));
                }
            } else {
                // G = X^2 + g_param*X => G81 = Y^2 + g_param81*Y, tG = hi_modQ[2] + g_param * hi_modQ[1]
                G81[1] = g_param81; G81[2] = GF3_12::ONE;
                for (int k = 0; k < D; ++k) {
                    tG[k] = F.add(hi_modQ[2][k], GF3_12::mul(g_param, hi_modQ[1][k]));
                }
            }

            uint8_t mat[DIM][DIM];
            for (int i = 0; i < D; ++i) {
                uint32_t yi_tG[D], hi_G81[D];
                poly_mul_modQ<D>(yi_modQ[i], tG, q_arr, yi_tG);
                poly_mul_modQ<D>(hi_modQ[i], G81, q_arr, hi_G81);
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
            int nb = nullspace_gf81_fixed<DIM>(B, mat, basis);
            if (nb < 2) continue;

            Poly12 Gp = (D == 3) ? Poly12({g_param, g_param2, GF3_12::ONE})
                                 : Poly12({GF3_12::ZERO, g_param, GF3_12::ONE});

            for (int bi = 0; bi < nb; ++bi) {
                std::vector<uint32_t> fc(D);
                for (int i = 0; i < D; ++i) {
                    fc[i] = B.from81(basis[bi][3 * i], basis[bi][3 * i + 1], basis[bi][3 * i + 2]);
                }
                Poly12 Fp(std::move(fc));
                // Compute full R_num(Y) = F^(81)(Y)*tilde_G(Y) - tilde_F(Y)*G^(81)(Y)
                auto make_tilde = [&](const Poly12& A) {
                    Poly12 res = Poly12::zero();
                    for (int i = 0; i <= M_DEG && i <= A.deg(); ++i) {
                        if (A.c[i] != GF3_12::ZERO) {
                            res = Poly12::add(res, Poly12::scalar_mul(h1_pows[M_DEG - i], A.c[i]));
                        }
                    }
                    return res;
                };
                Poly12 Rnum = Poly12::sub(
                    Poly12::mul(Fp.coeff_frob(4), make_tilde(Gp)),
                    Poly12::mul(make_tilde(Fp), Gp.coeff_frob(4)));
                if (Rnum.is_zero()) continue;

                auto [cof, rem] = Poly12::divmod(Rnum, Q);
                CHAR3_REQUIRE(rem.is_zero(), "try_log_degD_over12: Q did not divide Rnum");
                Poly12 cof_x = cof.coeff_frob(8); // ^(1/81)
                auto fac = Poly12::factor_over_subfield(cof_x, 12);
                bool ok = true;
                for (const auto& [fp, mult] : fac) {
                    if (fp.deg() > M_DEG) { ok = false; break; }
                }
                if (ok) {
                    if constexpr (D == 3) {
                        // Try resolving all deg<=2 children immediately; if any quadratic is "bad", keep searching (F, G)!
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
                        // Check cofactor first (small), then LHS children (can be parallelized if parallel_threads > 1)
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

        // Collect all irreducible factors (with signed multiplicity) to solve:
        //   81 * log(P) == log(G) + sum_{alpha in GF(81)} log(F - alpha*G) - 81 * log(cof_x)
        // Separate LHS factors (weight +1/81) and cofactor factors (weight -1)
        std::vector<std::pair<Poly12, int>> lhs_factors;
        auto append_factors = [&](const Poly12& poly, std::vector<std::pair<Poly12, int>>& dst) {
            if (poly.deg() <= 0) return;
            auto fac = Poly12::factor_over_subfield(poly, 12);
            for (auto& fm : fac) dst.push_back(std::move(fm));
        };

        append_factors(found_G, lhs_factors);
        for (int ai = 0; ai < 81; ++ai) {
            uint32_t alpha = (ai == 80) ? GF3_12::ZERO : (uint32_t(ai) * GF3_12::STEP_GF81);
            Poly12 lin = Poly12::sub(found_F, Poly12::scalar_mul(found_G, alpha));
            append_factors(lin, lhs_factors);
        }
        auto cof_factors = Poly12::factor_over_subfield(found_cof_x, 12);

        auto solve_child = [&](const Poly12& fp) -> U320 {
            if (fp.deg() == 1) return log_deg1(fp);
            if (fp.deg() == 2) return log_deg2(fp);
            if constexpr (D == 4) {
                if (fp.deg() == 3) return log_degD_over12<3>(fp, 1);
            }
            throw std::runtime_error("Char3_97Descent::solve_child: unexpected child polynomial degree");
        };

        U320 lhs_sum(0);
        if (parallel_threads > 1 && lhs_factors.size() > 8) {
            // Deduplicate deg-3 children across threads and compute in parallel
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
                            if (lhs_factors[idx].second > 1) {
                                fl = U320::mul_mod(fl, U320(lhs_factors[idx].second), n_mod);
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
            throw std::runtime_error("Char3_97Descent::log_degD_over12 exhausted search trials");
        }
        return *res;
    }

    // ========================================================================
    // Layer 2: Classical Special-Q Lattice Descent over GF(3^6) (Form 2, a = 1)
    //   Rewrites irreducible Q(X) in GF(3^6)[X] of degree D >= 5 into factors
    //   whose degrees all lie in A4 = {1, 2, 3, 4, 6, 8} (or <= 8 for D >= 9)!
    //   Identity: log(Q) == 27 * log(R_w^(9)(X)) - log(L_w / Q) (mod n)
    // ========================================================================
    struct ClassicalSplit {
        Poly6 L_cof;
        Poly6 R_real;
    };

    ClassicalSplit classical_special_q_gf729(const Poly6& Q_in, bool to_A4 = true) const {
        Poly6 Q = Q_in.monic();
        int D = Q.deg;
        CHAR3_REQUIRE(D >= 5, "classical_special_q_gf729: expected degree >= 5");

        // Compute X^27 mod Q (3 cubings)
        Poly6 x27 = Poly6::x();
        for (int s = 0; s < 3; ++s) x27 = Poly6::cube_mod(x27, Q);

        // Half-XGCD on (Q, x27): t_k * x27 == r_k (mod Q) => t_k * X^27 + (-r_k) == 0 (mod Q)
        Poly6 r0 = Q, r1 = x27;
        Poly6 t0 = Poly6::zero(), t1 = Poly6::constant(GF729::ONE);
        while (r1.deg > D / 2) {
            auto [q, r2] = Poly6::divmod(r0, r1);
            Poly6 t2 = Poly6::sub(t0, Poly6::mul(q, t1));
            r0 = r1; r1 = r2;
            t0 = t1; t1 = t2;
        }
        Poly6 u0 = Poly6::neg(r0), u1 = t0; // u1*X^27 + u0 == 0 mod Q
        Poly6 v0 = Poly6::neg(r1), v1 = t1; // v1*X^27 + v0 == 0 mod Q
        if (std::max(u0.deg, u1.deg) > std::max(v0.deg, v1.deg)) {
            std::swap(u0, v0);
            std::swap(u1, v1);
        }

        // Precompute h1_6(Y)^3 = Y^6 + 2 in Poly6, and its powers up to d_max = 17 (17*6+1 = 103 < 128)
        Poly6 H6_6;
        H6_6.deg = 6;
        for (int i = 0; i < 6; ++i) H6_6.c[i] = GF729::ZERO;
        H6_6.c[0] = GF729::TWO;
        H6_6.c[6] = GF729::ONE;

        constexpr int MAX_H6_POW = 18;
        Poly6 H6_pows[MAX_H6_POW];
        H6_pows[0] = Poly6::constant(GF729::ONE);
        for (int i = 1; i < MAX_H6_POW; ++i) H6_pows[i] = Poly6::mul(H6_pows[i - 1], H6_6);

        // Helper: check if polynomial over GF(729) factors strictly into allowed degrees
        auto verify_allowed = [&](const Poly6& p) -> bool {
            if (p.deg <= 1) return true;
            if (to_A4) {
                static constexpr std::array<int, 2> A4_CHECK = {6, 8};
                if (!Poly6::fast_smooth_test(p, A4_CHECK)) return false;
            } else {
                static constexpr std::array<int, 4> B8_CHECK = {5, 6, 7, 8};
                if (!Poly6::fast_smooth_test(p, B8_CHECK)) return false;
            }
            auto fac = Poly12::factor_over_subfield(p.to_poly12(), 6);
            for (const auto& [fp, mult] : fac) {
                int df = fp.deg();
                if (to_A4) {
                    if (!(df <= 4 || df == 6 || df == 8)) return false;
                } else {
                    if (df > 8) return false;
                }
            }
            return true;
        };

        // Precompute shifted lattice basis: u_Lw = (u1*X^27 + u0)/Q, v_Lw = (v1*X^27 + v0)/Q!
        // Because L_w(a*u + b*v) / Q == a * u_Lw + b * v_Lw! (HUGE speedup: ZERO divisions in inner loop!)
        auto make_Lw = [&](const Poly6& w0, const Poly6& w1) -> Poly6 {
            Poly6 L;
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

        auto [u_cof, u_rem] = Poly6::divmod(make_Lw(u0, u1), Q);
        auto [v_cof, v_rem] = Poly6::divmod(make_Lw(v0, v1), Q);
        CHAR3_REQUIRE(u_rem.is_zero() && v_rem.is_zero(),
                      "classical_special_q_gf729: lattice basis does not vanish mod Q");

        // Sample (a, b) with a(X) = X + a0, b(X) = b1*X + b0 (start b1 = ZERO for delta=1 with min deg, then nonzero b1)
        const auto& F6 = GF729::instance();
        static std::atomic<uint64_t> cq_tid{0};
        thread_local std::mt19937_64 rng(
            0x6666777788889999ULL ^ (cq_tid.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL));

        auto try_ab = [&](const Poly6& a_p, const Poly6& b_p, ClassicalSplit& out) -> bool {
            Poly6 L_cof = Poly6::add(Poly6::mul(a_p, u_cof), Poly6::mul(b_p, v_cof));
            if (L_cof.deg < 0) return false;
            if (!verify_allowed(L_cof)) return false;

            Poly6 tw0 = Poly6::add(Poly6::mul(a_p, u0), Poly6::mul(b_p, v0));
            Poly6 tw1 = Poly6::add(Poly6::mul(a_p, u1), Poly6::mul(b_p, v1));
            Poly6 w0 = tw0.coeff_cube();
            Poly6 w1 = tw1.coeff_cube();
            int d = std::max(w0.deg, w1.deg);
            if (d < 0 || d >= MAX_H6_POW) return false;

            // R_w(Y) = sum_{j=0..d} (w1_j * Y + w0_j) * H6(Y)^(d - j)
            Poly6 Rw = Poly6::zero();
            for (int j = 0; j <= d; ++j) {
                uint16_t w0j = (j <= w0.deg) ? w0.c[j] : GF729::ZERO;
                uint16_t w1j = (j <= w1.deg) ? w1.c[j] : GF729::ZERO;
                if (w0j == GF729::ZERO && w1j == GF729::ZERO) continue;
                const Poly6& hp = H6_pows[d - j];
                if (w0j != GF729::ZERO) {
                    for (int k = 0; k <= hp.deg; ++k) {
                        if (hp.c[k] != GF729::ZERO) {
                            while (Rw.deg < k) Rw.c[++Rw.deg] = GF729::ZERO;
                            Rw.c[k] = F6.add(Rw.c[k], GF729::mul(w0j, hp.c[k]));
                        }
                    }
                }
                if (w1j != GF729::ZERO) {
                    for (int k = 0; k <= hp.deg; ++k) {
                        if (hp.c[k] != GF729::ZERO) {
                            while (Rw.deg < k + 1) Rw.c[++Rw.deg] = GF729::ZERO;
                            Rw.c[k + 1] = F6.add(Rw.c[k + 1], GF729::mul(w1j, hp.c[k]));
                        }
                    }
                }
            }
            Rw.trim();
            Poly6 R_real = Rw.coeff_frob9(); // R_w^(1/81) in GF(3^6)
            if (R_real.deg < 0) return false;
            if (!verify_allowed(R_real)) return false;

            out.L_cof = L_cof;
            out.R_real = R_real;
            return true;
        };

        ClassicalSplit split;
        // First try delta = 0 (a = 1, b = b0) — tiny degrees if lucky!
        for (uint16_t b0 = 0; b0 < GF729::Q; ++b0) {
            if (try_ab(Poly6::constant(GF729::ONE), Poly6::constant(b0), split)) return split;
        }
        // Next try delta = 1: a = X + a0, b = b0 (531,441 points, randomized order)
        for (int tr = 0; tr < 300000; ++tr) {
            uint16_t a0 = static_cast<uint16_t>(rng() % GF729::Q);
            uint16_t b0 = static_cast<uint16_t>(rng() % GF729::Q);
            Poly6 ap; ap.deg = 1; ap.c[0] = a0; ap.c[1] = GF729::ONE;
            if (try_ab(ap, Poly6::constant(b0), split)) return split;
        }
        // Next try delta = 1 full: a = X + a0, b = b1*X + b0 (387M points)
        for (int tr = 0; tr < 2000000; ++tr) {
            uint16_t a0 = static_cast<uint16_t>(rng() % GF729::Q);
            uint16_t b0 = static_cast<uint16_t>(rng() % GF729::Q);
            uint16_t b1 = static_cast<uint16_t>(rng() % GF729::QM1);
            Poly6 ap; ap.deg = 1; ap.c[0] = a0; ap.c[1] = GF729::ONE;
            Poly6 bp; bp.deg = 1; bp.c[0] = b0; bp.c[1] = b1;
            if (try_ab(ap, bp, split)) return split;
        }
        throw std::runtime_error("Char3_97Descent::classical_special_q_gf729 exhausted all search trials");
    }

    // ========================================================================
    // Solve logarithm of ANY monic irreducible polynomial P(X) in GF(3^6)[X]
    // (Using GKZ Principle of Parsimony: even deg splits in half over GF(3^12)!)
    // ========================================================================
    U320 log_irred_gf729(const Poly12& P_in, int parallel_threads = 1, bool verbose = false) const {
        Poly12 P = P_in.monic();
        int d = P.deg();
        if (d <= 0) return U320(0);
        if (d == 1) return log_deg1(P);
        if (d == 2) {
            // Splits into 2 conjugate linear factors over GF(3^12) with IDENTICAL log mod n!
            uint32_t r[2];
            int nr = GF3_12::instance().roots_deg2(P.c[1], P.c[0], r);
            CHAR3_REQUIRE(nr == 2, "log_irred_gf729: degree-2 GF(729) irred failed to split over GF(3^12)");
            return U320::mul_mod(fb.log_linear(rep, r[0]), U320(2), n_mod);
        }
        if (d == 3) {
            return log_degD_over12<3>(P, 1);
        }
        if (d == 4) {
            // Splits into 2 conjugate degree-2 factors over GF(3^12) with IDENTICAL log mod n!
            auto fac = Poly12::factor_over_subfield(P, 12);
            CHAR3_REQUIRE(fac.size() == 2 && fac[0].first.deg() == 2 && fac[0].second == 1,
                          "log_irred_gf729: degree-4 GF(729) irred did not split into 2 deg-2 factors");
            return U320::mul_mod(log_deg2(fac[0].first), U320(2), n_mod);
        }
        if (d == 6) {
            // Splits into 2 conjugate degree-3 factors over GF(3^12) with IDENTICAL log mod n!
            auto fac = Poly12::factor_over_subfield(P, 12);
            CHAR3_REQUIRE(fac.size() == 2 && fac[0].first.deg() == 3 && fac[0].second == 1,
                          "log_irred_gf729: degree-6 GF(729) irred did not split into 2 deg-3 factors");
            return U320::mul_mod(log_degD_over12<3>(fac[0].first, parallel_threads), U320(2), n_mod);
        }
        if (d == 8) {
            // Splits into 2 conjugate degree-4 factors over GF(3^12) with IDENTICAL log mod n!
            auto fac = Poly12::factor_over_subfield(P, 12);
            CHAR3_REQUIRE(fac.size() == 2 && fac[0].first.deg() == 4 && fac[0].second == 1,
                          "log_irred_gf729: degree-8 GF(729) irred did not split into 2 deg-4 factors");
            return U320::mul_mod(log_degD_over12<4>(fac[0].first, parallel_threads), U320(2), n_mod);
        }

        // d in {5, 7, 9, 10, 11, 12}: classical special-Q over GF(3^6)!
        // For d in {5, 7} descend directly to A4 = {1,2,3,4,6,8}; for d >= 9 descend to <= 8 first.
        bool direct_A4 = (d <= 7);
        auto t0 = std::chrono::steady_clock::now();
        ClassicalSplit sp = classical_special_q_gf729(Poly6::from_poly12(P), direct_A4);
        if (verbose) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::printf("    [ClassQ] deg %d -> L_cof(deg %d), R_real(deg %d) in %.1f ms\n",
                        d, sp.L_cof.deg, sp.R_real.deg, ms);
            std::fflush(stdout);
        }

        auto eval_poly6_log = [&](const Poly6& f) -> U320 {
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
        // log(Q) == 27 * log(R_real) - log(L_cof) (mod n)
        return U320::sub_mod(U320::mul_mod(log_R, U320(27), n_mod), log_L, n_mod);
    }

    // ========================================================================
    // Layer 1: Initial Continued-Fraction Split over GF(3^6)[X]
    //   Given target z in GF(3^6)[X]/(I97), multiplies by random known linear
    //   product s_k in GF(3^6)[X] until XGCD rational split z' == r / t (deg <= 48)
    //   has BOTH r and t smooth into allowed degrees {1,2,3,4,5,6,7,8,10,12}!
    //   Then recursively solves all factors and returns exact log_fb(z) mod n!
    // ========================================================================
    U320 individual_log(const Poly12& z_in, int nthreads = 0, bool verbose = true) const {
        if (nthreads <= 0) {
            nthreads = static_cast<int>(std::thread::hardware_concurrency());
            if (nthreads < 1) nthreads = 1;
            if (nthreads > 10) nthreads = 10;
        } else if (nthreads > 256) {
            nthreads = 256;
        }
        Poly6 z0 = Poly6::from_poly12(Poly12::mod(z_in, rep.I_poly));
        CHAR3_REQUIRE(z0.deg >= 0, "Char3_97Descent::individual_log: zero input element");
        if (z0.deg == 0) return U320(0);

        // Precompute a small pool of 64 linear elements (X - gamma_i) over GF(3^6) \ GF(27)
        // to randomize z quickly while tracking the exact added log!
        std::vector<uint16_t> lin_roots;
        std::vector<U320> lin_logs;
        for (uint16_t g6 = 0; g6 < GF729::QM1 && lin_roots.size() < 64; ++g6) {
            uint32_t g12 = GF729::to12(g6);
            if (rep.orbit_id[g12] < 0) continue;
            lin_roots.push_back(g6);
            lin_logs.push_back(fb.log_linear(rep, g12));
        }

        // Check allowed degrees {1,2,3,4,5,6,7,8,10,12} (divisors of {7, 8, 10, 12})
        auto is_layer1_smooth = [&](const Poly6& f) -> bool {
            static constexpr std::array<int, 4> L1_CHECK = {7, 8, 10, 12};
            if (!Poly6::fast_smooth_test(f, L1_CHECK)) return false;
            auto fac = Poly12::factor_over_subfield(f.to_poly12(), 6);
            for (const auto& [fp, mult] : fac) {
                int df = fp.deg();
                if (!(df <= 8 || df == 10 || df == 12)) return false;
            }
            return true;
        };

        auto t_l1 = std::chrono::steady_clock::now();
        std::atomic<bool> found_flag{false};
        std::atomic<uint64_t> total_trials{0};
        std::mutex res_mtx;
        std::exception_ptr worker_exc = nullptr;
        Poly6 win_r, win_t;
        U320 win_shift_log(0);

        // Multi-threaded Layer 1 search!
        auto worker = [&](int tid) {
            try {
                std::mt19937_64 rng(0x1a2b3c4d5e6f7081ULL ^ (uint64_t(tid) * 0x9e3779b97f4a7c15ULL));
                // Build a random dense multiplier step_poly = prod of 40 random linear elements over GF(3^6)
                auto make_random_start = [&](Poly6& cur, U320& cur_log) {
                    cur = z0;
                    cur_log = U320(0);
                    for (int k = 0; k < 40; ++k) {
                        size_t idx = rng() % lin_roots.size();
                        Poly6 lin; lin.deg = 1; lin.c[0] = GF729::neg(lin_roots[idx]); lin.c[1] = GF729::ONE;
                        cur = Poly6::mulmod(cur, lin, I6);
                        cur_log = U320::add_mod(cur_log, lin_logs[idx], n_mod);
                    }
                };

                Poly6 cur;
                U320 cur_log;
                make_random_start(cur, cur_log);

                // Step multiplier: a single linear factor (X - r_step) per iteration -> O(97) mulmod!
                size_t step_idx = tid % lin_roots.size();
                uint16_t step_neg_r = GF729::neg(lin_roots[step_idx]);
                U320 step_log = lin_logs[step_idx];
                const auto& F6 = GF729::instance();

                while (!found_flag.load(std::memory_order_relaxed)) {
                    // Step cur <- cur * (X + step_neg_r) mod I6
                    Poly6 nxt;
                    uint16_t top = (cur.deg == I6.deg - 1) ? cur.c[I6.deg - 1] : GF729::ZERO;
                    for (int i = 0; i < I6.deg; ++i) {
                        uint16_t v = (i > 0 && i - 1 <= cur.deg) ? cur.c[i - 1] : GF729::ZERO;
                        if (i <= cur.deg) v = F6.add(v, GF729::mul(cur.c[i], step_neg_r));
                        if (top != GF729::ZERO && I6.c[i] != GF729::ZERO) {
                            v = F6.sub(v, GF729::mul(top, I6.c[i]));
                        }
                        nxt.c[i] = v;
                    }
                    nxt.deg = I6.deg - 1;
                    nxt.trim();
                    cur = nxt;
                    cur_log = U320::add_mod(cur_log, step_log, n_mod);
                    total_trials.fetch_add(1, std::memory_order_relaxed);

                    if (cur.deg <= 0) continue;

                    // Rational reconstruction via XGCD on (I6, cur): t * cur == r (mod I6)
                    Poly6 r0 = I6, r1 = cur;
                    Poly6 t0 = Poly6::zero(), t1 = Poly6::constant(GF729::ONE);
                    while (r1.deg > 48) {
                        auto [q, r2] = Poly6::divmod(r0, r1);
                        Poly6 t2 = Poly6::sub(t0, Poly6::mul(q, t1));
                        r0 = r1; r1 = r2;
                        t0 = t1; t1 = t2;
                    }
                    // Check (r1, t1) (deg r1 <= 48, deg t1 <= 48)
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

        // Solve all factors of r and t!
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
        // cur == r / t (mod I97) and cur == z0 * prod(lin) => log(z0) == log(r) - log(t) - win_shift_log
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
