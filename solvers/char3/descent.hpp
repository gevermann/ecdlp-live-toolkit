#pragma once

#include "lin_alg.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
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
    static constexpr uint16_t EXP_ZERO = 1456;

    uint16_t zech[QM1]{};
    // 10-bit-per-trit packed GF(3)^6 basis rep of w^k for k in [0, 1455]; [1456..2912] = 0
    // Allows branchless dot products acc += exp64[a + b] for up to 511 terms without overflow!
    uint64_t exp64[2913]{};
    uint16_t log_poly[Q]{};

    static const GF729& instance() {
        static const GF729 inst;
        return inst;
    }

    static inline uint16_t to_exp_idx(uint16_t a) {
        return (a == ZERO) ? EXP_ZERO : a;
    }

    inline uint16_t reduce_acc64(uint64_t acc) const {
        if (acc == 0) return ZERO;
        uint32_t t0 = static_cast<uint32_t>(acc & 0x3ffu) % 3u;
        uint32_t t1 = static_cast<uint32_t>((acc >> 10) & 0x3ffu) % 3u;
        uint32_t t2 = static_cast<uint32_t>((acc >> 20) & 0x3ffu) % 3u;
        uint32_t t3 = static_cast<uint32_t>((acc >> 30) & 0x3ffu) % 3u;
        uint32_t t4 = static_cast<uint32_t>((acc >> 40) & 0x3ffu) % 3u;
        uint32_t t5 = static_cast<uint32_t>((acc >> 50) & 0x3ffu) % 3u;
        uint32_t p3 = ((((t5 * 3u + t4) * 3u + t3) * 3u + t2) * 3u + t1) * 3u + t0;
        return log_poly[p3];
    }

    static inline uint16_t from12(uint32_t a) {
        if (a == GF3_12::ZERO) return ZERO;
        CHAR3_REQUIRE(a < GF3_12::ZERO && a % GF3_12::STEP_GF729 == 0,
                      "GF729::from12: element not in GF(729)");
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
        CHAR3_REQUIRE(zech[TWO] == ZERO, "GF729: zech[TWO] != ZERO");

        // Build exact F_3-vector-space isomorphism GF(729) <-> GF(3)^6 using {1, w, w^2, w^3, w^4, w^5}
        // where w = v^STEP_GF729 is a primitive element of GF(729)
        uint32_t wpow[6];
        for (int r = 0; r < 6; ++r) wpow[r] = uint32_t(r) * GF3_12::STEP_GF729;
        bool seen[Q]{};
        int seen_cnt = 0;
        for (uint32_t t5 = 0; t5 < 3; ++t5)
        for (uint32_t t4 = 0; t4 < 3; ++t4)
        for (uint32_t t3 = 0; t3 < 3; ++t3)
        for (uint32_t t2 = 0; t2 < 3; ++t2)
        for (uint32_t t1 = 0; t1 < 3; ++t1)
        for (uint32_t t0 = 0; t0 < 3; ++t0) {
            uint32_t tr[6] = {t0, t1, t2, t3, t4, t5};
            uint32_t x = GF3_12::ZERO;
            for (int r = 0; r < 6; ++r) {
                if (tr[r] == 1) x = F12.add(x, wpow[r]);
                else if (tr[r] == 2) x = F12.sub(x, wpow[r]);
            }
            uint16_t k = from12(x);
            uint32_t p3 = ((((t5 * 3u + t4) * 3u + t3) * 3u + t2) * 3u + t1) * 3u + t0;
            log_poly[p3] = k;
            if (!seen[k]) { seen[k] = true; ++seen_cnt; }
            if (k != ZERO) {
                uint64_t p64 = uint64_t(t0) | (uint64_t(t1) << 10) | (uint64_t(t2) << 20) |
                               (uint64_t(t3) << 30) | (uint64_t(t4) << 40) | (uint64_t(t5) << 50);
                exp64[k] = p64;
                exp64[k + QM1] = p64;
            }
        }
        CHAR3_REQUIRE(seen_cnt == Q && log_poly[0] == ZERO, "GF729: exp64 basis build failed");
    }
};

struct Poly6 {
    static constexpr int MAX_CAP = 128;
    static_assert(3 * MAX_CAP <= 511, "Poly6 accumulators must fit in 10-bit GF729::exp64 lanes");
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
        uint64_t buf[MAX_CAP];
        for (int i = 0; i <= r.deg; ++i) buf[i] = 0;
        uint16_t b_idx[MAX_CAP];
        for (int j = 0; j <= b.deg; ++j) b_idx[j] = GF729::to_exp_idx(b.c[j]);
        for (int i = 0; i <= a.deg; ++i) {
            uint16_t ai = a.c[i];
            if (ai == GF729::ZERO) continue;
            const uint64_t* row = F.exp64 + ai;
            for (int j = 0; j <= b.deg; ++j) buf[i + j] += row[b_idx[j]];
        }
        for (int i = 0; i <= r.deg; ++i) r.c[i] = F.reduce_acc64(buf[i]);
        r.trim();
        return r;
    }

    // Multiplication reduced mod monic M (deg(a), deg(b) < deg(M) <= 100)
    static Poly6 mulmod(const Poly6& a, const Poly6& b, const Poly6& m) {
        CHAR3_REQUIRE(m.deg >= 0 && m.deg < MAX_CAP, "Poly6::mulmod: invalid modulus degree");
        if (a.deg < 0 || b.deg < 0) return zero();
        CHAR3_REQUIRE(a.deg < MAX_CAP && b.deg < MAX_CAP, "Poly6::mulmod: operand degree exceeds MAX_CAP");
        const auto& F = GF729::instance();
        int prod_deg = a.deg + b.deg;
        CHAR3_REQUIRE(prod_deg < 2 * MAX_CAP, "Poly6::mulmod: product degree exceeds buffer");
        uint64_t buf[2 * MAX_CAP];
        for (int i = 0; i <= prod_deg; ++i) buf[i] = 0;
        uint16_t b_idx[MAX_CAP];
        for (int j = 0; j <= b.deg; ++j) b_idx[j] = GF729::to_exp_idx(b.c[j]);
        for (int i = 0; i <= a.deg; ++i) {
            uint16_t ai = a.c[i];
            if (ai == GF729::ZERO) continue;
            const uint64_t* row = F.exp64 + ai;
            for (int j = 0; j <= b.deg; ++j) buf[i + j] += row[b_idx[j]];
        }
        int dm = m.deg;
        if (prod_deg >= dm) {
            uint16_t inv_lc = (m.c[dm] == GF729::ONE) ? GF729::ONE : GF729::inv(m.c[dm]);
            uint16_t m_idx[MAX_CAP];
            for (int j = 0; j < dm; ++j) m_idx[j] = GF729::to_exp_idx(m.c[j]);
            for (int i = prod_deg; i >= dm; --i) {
                uint16_t v = F.reduce_acc64(buf[i]);
                if (v == GF729::ZERO) continue;
                uint16_t co = (inv_lc == GF729::ONE) ? v : GF729::mul(v, inv_lc);
                const uint64_t* row = F.exp64 + GF729::neg(co);
                int sh = i - dm;
                for (int j = 0; j < dm; ++j) buf[sh + j] += row[m_idx[j]];
            }
        }
        Poly6 r;
        r.deg = std::min(prod_deg, dm - 1);
        for (int i = 0; i <= r.deg; ++i) r.c[i] = F.reduce_acc64(buf[i]);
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

    static Poly6 mod(const Poly6& a, const Poly6& m) {
        CHAR3_REQUIRE(m.deg >= 0 && m.deg < MAX_CAP, "Poly6::mod: division by zero or invalid degree");
        const auto& F = GF729::instance();
        Poly6 rem = a;
        int db = m.deg;
        if (rem.deg < db) return rem;
        uint16_t inv_lc = (m.c[db] == GF729::ONE) ? GF729::ONE : GF729::inv(m.c[db]);
        while (rem.deg >= db) {
            int sh = rem.deg - db;
            uint16_t co = (inv_lc == GF729::ONE) ? rem.c[rem.deg] : GF729::mul(rem.c[rem.deg], inv_lc);
            for (int i = 0; i <= db; ++i) {
                uint16_t bi = m.c[i];
                if (bi != GF729::ZERO) rem.c[sh + i] = F.sub(rem.c[sh + i], GF729::mul(co, bi));
            }
            rem.trim();
        }
        return rem;
    }

    static Poly6 cube_mod(const Poly6& a, const Poly6& m) {
        CHAR3_REQUIRE(m.deg >= 0 && m.deg < MAX_CAP, "Poly6::cube_mod: invalid modulus degree");
        if (a.deg < 0) return zero();
        CHAR3_REQUIRE(a.deg < MAX_CAP, "Poly6::cube_mod: operand degree exceeds MAX_CAP");
        const auto& F = GF729::instance();
        int top = 3 * a.deg;
        CHAR3_REQUIRE(top < 3 * MAX_CAP, "Poly6::cube_mod: degree exceeds buffer");
        uint64_t buf[3 * MAX_CAP];
        for (int i = 0; i <= top; ++i) buf[i] = 0;
        for (int i = 0; i <= a.deg; ++i) {
            if (a.c[i] != GF729::ZERO) buf[3 * i] = F.exp64[GF729::cube(a.c[i])];
        }
        int dm = m.deg;
        if (top >= dm) {
            uint16_t inv_lc = (m.c[dm] == GF729::ONE) ? GF729::ONE : GF729::inv(m.c[dm]);
            uint16_t m_idx[MAX_CAP];
            for (int j = 0; j < dm; ++j) m_idx[j] = GF729::to_exp_idx(m.c[j]);
            for (int i = top; i >= dm; --i) {
                uint16_t v = F.reduce_acc64(buf[i]);
                if (v == GF729::ZERO) continue;
                uint16_t co = (inv_lc == GF729::ONE) ? v : GF729::mul(v, inv_lc);
                const uint64_t* row = F.exp64 + GF729::neg(co);
                int sh = i - dm;
                for (int j = 0; j < dm; ++j) buf[sh + j] += row[m_idx[j]];
            }
        }
        Poly6 r;
        r.deg = std::min(top, dm - 1);
        for (int i = 0; i <= r.deg; ++i) r.c[i] = F.reduce_acc64(buf[i]);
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

        const auto& F = GF729::instance();
        uint16_t f_idx[MAX_CAP];
        for (int j = 0; j < n; ++j) f_idx[j] = GF729::to_exp_idx(f.c[j]);

        // Compute x729 = X^729 mod f via 6 cubings
        Poly6 x729 = x();
        for (int s = 0; s < 6; ++s) x729 = cube_mod(x729, f);

        // Precompute flat n x n Frobenius matrix xp_idx[i * n + j] with EXP_ZERO encoding!
        thread_local std::vector<uint16_t> xp_idx;
        if (static_cast<int>(xp_idx.size()) < n * n) xp_idx.resize(static_cast<size_t>(n) * n);
        uint16_t x729_idx[MAX_CAP];
        for (int j = 0; j < n; ++j) {
            x729_idx[j] = (j <= x729.deg) ? GF729::to_exp_idx(x729.c[j]) : GF729::EXP_ZERO;
            xp_idx[j] = (j == 0) ? GF729::ONE : GF729::EXP_ZERO;
            xp_idx[n + j] = x729_idx[j];
        }
        Poly6 cur = x729;
        uint64_t buf[2 * MAX_CAP];
        for (int i = 2; i < n; ++i) {
            int prod_deg = (cur.deg >= 0 && x729.deg >= 0) ? (cur.deg + x729.deg) : -1;
            if (prod_deg < 0) {
                cur = zero();
            } else {
                for (int k = 0; k <= prod_deg; ++k) buf[k] = 0;
                for (int a = 0; a <= cur.deg; ++a) {
                    uint16_t ca = cur.c[a];
                    if (ca == GF729::ZERO) continue;
                    const uint64_t* row = F.exp64 + ca;
                    for (int b = 0; b <= x729.deg; ++b) buf[a + b] += row[x729_idx[b]];
                }
                for (int k = prod_deg; k >= n; --k) {
                    uint16_t v = F.reduce_acc64(buf[k]);
                    if (v == GF729::ZERO) continue;
                    const uint64_t* row = F.exp64 + GF729::neg(v);
                    int sh = k - n;
                    for (int b = 0; b < n; ++b) buf[sh + b] += row[f_idx[b]];
                }
                cur.deg = std::min(prod_deg, n - 1);
                for (int b = 0; b <= cur.deg; ++b) cur.c[b] = F.reduce_acc64(buf[b]);
                cur.trim();
            }
            uint16_t* dst = &xp_idx[static_cast<size_t>(i) * n];
            for (int b = 0; b < n; ++b) {
                dst[b] = (b <= cur.deg) ? GF729::to_exp_idx(cur.c[b]) : GF729::EXP_ZERO;
            }
        }

        auto apply_frob = [&](const Poly6& g) -> Poly6 {
            uint64_t acc[MAX_CAP];
            for (int j = 0; j < n; ++j) acc[j] = 0;
            for (int i = 0; i <= g.deg; ++i) {
                uint16_t ci = g.c[i];
                if (ci == GF729::ZERO) continue;
                const uint64_t* row = F.exp64 + ci;
                const uint16_t* xi = &xp_idx[static_cast<size_t>(i) * n];
                for (int j = 0; j < n; ++j) acc[j] += row[xi[j]];
            }
            Poly6 out;
            out.deg = n - 1;
            for (int j = 0; j < n; ++j) out.c[j] = F.reduce_acc64(acc[j]);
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
    // Distinct roots in GF(81) of depressed cubic z^3 + alpha*z + d = 0 (alpha = 0->ONE, 1->g)
    uint8_t dep_cubic_cnt[2][81]{};
    uint8_t dep_cubic_roots[2][81][3]{};

    static const SubfieldBases& instance() {
        static const SubfieldBases inst;
        return inst;
    }

    // Distinct roots in GF(81) of monic quadratic y^2 + b*y + c = 0 (char 3: (y - b)^2 = b^2 - c)
    inline int roots_deg2_gf81(uint8_t b, uint8_t c, uint8_t out[2]) const {
        uint8_t disc = sub81[mul81[b][b]][c];
        if (disc == Z81) {
            out[0] = b;
            return 1;
        }
        if (disc & 1u) return 0;
        uint8_t s = static_cast<uint8_t>(disc >> 1);
        out[0] = add81[b][s];
        out[1] = sub81[b][s];
        return 2;
    }

    // Distinct roots in GF(81) of monic cubic y^3 + c2*y^2 + c1*y + c0 = 0
    inline int roots_deg3_gf81(uint8_t c2, uint8_t c1, uint8_t c0, uint8_t out[3]) const {
        if (c2 == Z81) {
            if (c1 == Z81) {
                uint8_t nc0 = sub81[Z81][c0];
                out[0] = (nc0 == Z81) ? Z81 : static_cast<uint8_t>((uint32_t(nc0) * 27u) % 80u);
                return 1;
            }
            int par = c1 & 1u;
            uint8_t s = static_cast<uint8_t>(c1 >> 1);
            uint8_t s3 = static_cast<uint8_t>((uint32_t(s) * 3u) % 80u);
            uint8_t d = mul81[c0][inv81[s3]];
            int n = dep_cubic_cnt[par][d];
            for (int i = 0; i < n; ++i) out[i] = mul81[s][dep_cubic_roots[par][d][i]];
            return n;
        }
        // Substitute y = u + alpha where alpha = c1 / c2 to kill linear term: u^3 + c2*u^2 + d = 0
        uint8_t alpha = mul81[c1][inv81[c2]];
        uint8_t a2 = mul81[alpha][alpha];
        uint8_t a3 = mul81[a2][alpha];
        uint8_t d = add81[add81[a3][mul81[c2][a2]]][add81[mul81[c1][alpha]][c0]];
        if (d == Z81) {
            out[0] = alpha;
            out[1] = sub81[alpha][c2];
            return 2;
        }
        // u = 1 / w => w^3 + (c2 / d) * w + (1 / d) = 0
        uint8_t inv_d = inv81[d];
        uint8_t w1 = mul81[c2][inv_d];
        uint8_t w_roots[3];
        int n = roots_deg3_gf81(Z81, w1, inv_d, w_roots);
        for (int i = 0; i < n; ++i) out[i] = add81[inv81[w_roots[i]]][alpha];
        return n;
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
        for (int par = 0; par < 2; ++par) {
            uint8_t alpha = static_cast<uint8_t>(par); // 0 = ONE, 1 = primitive generator g
            for (uint8_t z = 0; z <= Z81; ++z) {
                uint8_t z3 = (z == Z81) ? Z81 : static_cast<uint8_t>((uint32_t(z) * 3u) % 80u);
                uint8_t lhs = add81[z3][mul81[alpha][z]];
                uint8_t d = sub81[Z81][lhs];
                uint8_t& cnt = dep_cubic_cnt[par][d];
                CHAR3_REQUIRE(cnt < 3, "SubfieldBases: depressed cubic had >3 roots in GF(81)");
                dep_cubic_roots[par][d][cnt++] = z;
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
// Zero-allocation stack-allocated small polynomial over GF(3^12) (deg <= 7)
// Used for fast Layer-3 deg-3/deg-4/deg-5 smoothness & factorization checks!
// ============================================================================
struct SmallPoly12 {
    static constexpr int MAX_D = 9;
    int deg = -1;
    uint32_t c[MAX_D + 1]{};

    static SmallPoly12 zero() { return SmallPoly12{}; }
    static SmallPoly12 constant(uint32_t a) {
        SmallPoly12 p;
        if (a != GF3_12::ZERO) { p.deg = 0; p.c[0] = a; }
        return p;
    }
    static SmallPoly12 x() {
        SmallPoly12 p;
        p.deg = 1; p.c[0] = GF3_12::ZERO; p.c[1] = GF3_12::ONE;
        return p;
    }

    bool is_zero() const { return deg < 0; }
    void trim() { while (deg >= 0 && c[deg] == GF3_12::ZERO) --deg; }

    bool operator==(const SmallPoly12& o) const {
        if (deg != o.deg) return false;
        for (int i = 0; i <= deg; ++i) if (c[i] != o.c[i]) return false;
        return true;
    }

    SmallPoly12 monic() const {
        if (deg < 0 || c[deg] == GF3_12::ONE) return *this;
        uint32_t inv_lc = GF3_12::inv(c[deg]);
        SmallPoly12 r;
        r.deg = deg;
        for (int i = 0; i <= deg; ++i) r.c[i] = GF3_12::mul(c[i], inv_lc);
        return r;
    }

    SmallPoly12 coeff_inv_frob81() const {
        SmallPoly12 r;
        r.deg = deg;
        for (int i = 0; i <= deg; ++i) r.c[i] = GF3_12::inv_frob81(c[i]);
        return r;
    }

    SmallPoly12 coeff_frob81() const {
        SmallPoly12 r;
        r.deg = deg;
        for (int i = 0; i <= deg; ++i) r.c[i] = GF3_12::frob81(c[i]);
        return r;
    }

    void add_scaled_inplace(const SmallPoly12& h, uint32_t s) {
        if (s == GF3_12::ZERO || h.deg < 0) return;
        const auto& F = GF3_12::instance();
        for (int i = deg + 1; i <= h.deg; ++i) c[i] = GF3_12::ZERO;
        if (h.deg > deg) deg = h.deg;
        for (int i = 0; i <= h.deg; ++i) {
            if (h.c[i] != GF3_12::ZERO) c[i] = F.add(c[i], GF3_12::mul(h.c[i], s));
        }
        trim();
    }

    static SmallPoly12 mul(const SmallPoly12& a, const SmallPoly12& b) {
        if (a.deg < 0 || b.deg < 0) return zero();
        CHAR3_REQUIRE(a.deg + b.deg <= MAX_D, "SmallPoly12::mul: product degree > MAX_D");
        const auto& F = GF3_12::instance();
        SmallPoly12 r;
        r.deg = a.deg + b.deg;
        for (int i = 0; i <= r.deg; ++i) r.c[i] = GF3_12::ZERO;
        for (int i = 0; i <= a.deg; ++i) {
            uint32_t ai = a.c[i];
            if (ai == GF3_12::ZERO) continue;
            for (int j = 0; j <= b.deg; ++j) {
                uint32_t bj = b.c[j];
                if (bj != GF3_12::ZERO) r.c[i + j] = F.add(r.c[i + j], GF3_12::mul(ai, bj));
            }
        }
        r.trim();
        return r;
    }

    Poly12 to_poly12() const {
        if (deg < 0) return Poly12::zero();
        return Poly12(std::vector<uint32_t>(c, c + deg + 1));
    }

    static SmallPoly12 from_poly12(const Poly12& p) {
        CHAR3_REQUIRE(p.deg() <= MAX_D, "SmallPoly12::from_poly12: degree > MAX_D");
        SmallPoly12 r;
        r.deg = p.deg();
        for (int i = 0; i <= r.deg; ++i) r.c[i] = p.c[i];
        r.trim();
        return r;
    }

    SmallPoly12 deriv() const {
        if (deg <= 0) return zero();
        SmallPoly12 r;
        r.deg = deg - 1;
        for (int i = 1; i <= deg; ++i) {
            int rem = i % 3;
            if (rem == 0) r.c[i - 1] = GF3_12::ZERO;
            else if (rem == 1) r.c[i - 1] = c[i];
            else r.c[i - 1] = GF3_12::neg(c[i]);
        }
        r.trim();
        return r;
    }

    static SmallPoly12 sub(const SmallPoly12& a, const SmallPoly12& b) {
        const auto& F = GF3_12::instance();
        SmallPoly12 r;
        r.deg = std::max(a.deg, b.deg);
        for (int i = 0; i <= r.deg; ++i) {
            uint32_t ai = (i <= a.deg) ? a.c[i] : GF3_12::ZERO;
            uint32_t bi = (i <= b.deg) ? b.c[i] : GF3_12::ZERO;
            r.c[i] = F.sub(ai, bi);
        }
        r.trim();
        return r;
    }

    static std::pair<SmallPoly12, SmallPoly12> divmod(const SmallPoly12& a, const SmallPoly12& b) {
        CHAR3_REQUIRE(b.deg >= 0, "SmallPoly12::divmod: division by zero");
        const auto& F = GF3_12::instance();
        SmallPoly12 rem = a;
        int db = b.deg;
        if (rem.deg < db) return {zero(), rem};
        uint32_t inv_lc = (b.c[db] == GF3_12::ONE) ? GF3_12::ONE : GF3_12::inv(b.c[db]);
        SmallPoly12 q;
        q.deg = rem.deg - db;
        for (int i = 0; i <= q.deg; ++i) q.c[i] = GF3_12::ZERO;
        while (rem.deg >= db) {
            int sh = rem.deg - db;
            uint32_t co = (inv_lc == GF3_12::ONE) ? rem.c[rem.deg] : GF3_12::mul(rem.c[rem.deg], inv_lc);
            q.c[sh] = co;
            for (int i = 0; i <= db; ++i) {
                uint32_t bi = b.c[i];
                if (bi != GF3_12::ZERO) rem.c[sh + i] = F.sub(rem.c[sh + i], GF3_12::mul(co, bi));
            }
            rem.trim();
        }
        q.trim();
        return {q, rem};
    }

    static SmallPoly12 mod(const SmallPoly12& a, const SmallPoly12& m) { return divmod(a, m).second; }

    static SmallPoly12 gcd(SmallPoly12 a, SmallPoly12 b) {
        while (!b.is_zero()) {
            SmallPoly12 r = mod(a, b);
            a = b;
            b = r;
        }
        return a.monic();
    }

    static SmallPoly12 mulmod(const SmallPoly12& a, const SmallPoly12& b, const SmallPoly12& m) {
        CHAR3_REQUIRE(m.deg >= 0 && m.deg <= MAX_D, "SmallPoly12::mulmod: invalid modulus degree");
        if (a.deg < 0 || b.deg < 0) return zero();
        CHAR3_REQUIRE(a.deg <= MAX_D && b.deg <= MAX_D, "SmallPoly12::mulmod: operand degree > MAX_D");
        const auto& F = GF3_12::instance();
        int prod_deg = a.deg + b.deg;
        uint32_t buf[2 * MAX_D + 2];
        for (int i = 0; i <= prod_deg; ++i) buf[i] = GF3_12::ZERO;
        for (int i = 0; i <= a.deg; ++i) {
            uint32_t ai = a.c[i];
            if (ai == GF3_12::ZERO) continue;
            for (int j = 0; j <= b.deg; ++j) {
                uint32_t bj = b.c[j];
                if (bj != GF3_12::ZERO) buf[i + j] = F.add(buf[i + j], GF3_12::mul(ai, bj));
            }
        }
        int dm = m.deg;
        uint32_t inv_lc = (m.c[dm] == GF3_12::ONE) ? GF3_12::ONE : GF3_12::inv(m.c[dm]);
        for (int i = prod_deg; i >= dm; --i) {
            uint32_t v = buf[i];
            if (v == GF3_12::ZERO) continue;
            uint32_t co = (inv_lc == GF3_12::ONE) ? v : GF3_12::mul(v, inv_lc);
            int sh = i - dm;
            buf[i] = GF3_12::ZERO;
            for (int j = 0; j < dm; ++j) {
                uint32_t mj = m.c[j];
                if (mj != GF3_12::ZERO) buf[sh + j] = F.sub(buf[sh + j], GF3_12::mul(co, mj));
            }
        }
        SmallPoly12 r;
        r.deg = std::min(prod_deg, dm - 1);
        for (int i = 0; i <= r.deg; ++i) r.c[i] = buf[i];
        r.trim();
        return r;
    }

    static SmallPoly12 cube_mod(const SmallPoly12& a, const SmallPoly12& m) {
        CHAR3_REQUIRE(m.deg >= 0 && m.deg <= MAX_D, "SmallPoly12::cube_mod: invalid modulus degree");
        if (a.deg < 0) return zero();
        CHAR3_REQUIRE(a.deg <= MAX_D, "SmallPoly12::cube_mod: operand degree > MAX_D");
        const auto& F = GF3_12::instance();
        int top = 3 * a.deg;
        uint32_t buf[3 * MAX_D + 2];
        for (int i = 0; i <= top; ++i) buf[i] = GF3_12::ZERO;
        for (int i = 0; i <= a.deg; ++i) {
            if (a.c[i] != GF3_12::ZERO) buf[3 * i] = GF3_12::cube(a.c[i]);
        }
        int dm = m.deg;
        uint32_t inv_lc = (m.c[dm] == GF3_12::ONE) ? GF3_12::ONE : GF3_12::inv(m.c[dm]);
        for (int i = top; i >= dm; --i) {
            uint32_t v = buf[i];
            if (v == GF3_12::ZERO) continue;
            uint32_t co = (inv_lc == GF3_12::ONE) ? v : GF3_12::mul(v, inv_lc);
            int sh = i - dm;
            buf[i] = GF3_12::ZERO;
            for (int j = 0; j < dm; ++j) {
                uint32_t mj = m.c[j];
                if (mj != GF3_12::ZERO) buf[sh + j] = F.sub(buf[sh + j], GF3_12::mul(co, mj));
            }
        }
        SmallPoly12 r;
        r.deg = std::min(top, dm - 1);
        for (int i = 0; i <= r.deg; ++i) r.c[i] = buf[i];
        r.trim();
        return r;
    }

    // X^(3^12) mod f via 12 stack-allocated cubings (for monic f with deg >= 2)
    static SmallPoly12 frob12_x(const SmallPoly12& f) {
        SmallPoly12 cur = x();
        for (int s = 0; s < 12; ++s) cur = cube_mod(cur, f);
        return cur;
    }

    // g(h) mod f via Horner's rule
    static SmallPoly12 compose_mod(const SmallPoly12& g, const SmallPoly12& h, const SmallPoly12& f) {
        if (g.deg < 0) return zero();
        const auto& F = GF3_12::instance();
        SmallPoly12 res = constant(g.c[g.deg]);
        for (int i = g.deg - 1; i >= 0; --i) {
            res = mulmod(res, h, f);
            if (g.c[i] != GF3_12::ZERO) {
                if (res.deg < 0) {
                    res = constant(g.c[i]);
                } else {
                    res.c[0] = F.add(res.c[0], g.c[i]);
                    res.trim();
                }
            }
        }
        return res;
    }

    // Fast stack-allocated 2-smoothness test + full factorization for deg <= 5 over GF(3^12).
    // Returns true iff f_in is 2-smooth, writing linear roots (with repetition) and irreducible monic deg-2 (p1, p0).
    static bool factor_deg5_2smooth(
        const SmallPoly12& f_in,
        uint32_t lin_roots[5], int& n_lin,
        std::pair<uint32_t, uint32_t> deg2s[2], int& n_deg2) {
        n_lin = 0;
        n_deg2 = 0;
        SmallPoly12 f = f_in.monic();
        CHAR3_REQUIRE(f.deg <= 5, "SmallPoly12::factor_deg5_2smooth: degree > 5");
        if (f.deg <= 0) return true;
        const auto& F = GF3_12::instance();
        if (f.deg == 1) {
            lin_roots[n_lin++] = GF3_12::neg(f.c[0]);
            return true;
        }
        if (f.deg == 2) {
            uint32_t r2[2];
            if (F.roots_deg2(f.c[1], f.c[0], r2) == 2) {
                lin_roots[n_lin++] = r2[0];
                lin_roots[n_lin++] = r2[1];
            } else {
                deg2s[n_deg2++] = {f.c[1], f.c[0]};
            }
            return true;
        }
        // Check square-free; rare repeated factors fall back to Poly12::factor_over_subfield
        SmallPoly12 df = f.deriv();
        if (df.is_zero() || gcd(f, df).deg > 0) {
            auto fac = Poly12::factor_over_subfield(f.to_poly12(), 12);
            for (const auto& [fp, mult] : fac) {
                if (fp.deg() > 2) return false;
                for (int m = 0; m < mult; ++m) {
                    if (fp.deg() == 1) lin_roots[n_lin++] = GF3_12::neg(fp.c[0]);
                    else deg2s[n_deg2++] = {fp.c[1], fp.c[0]};
                }
            }
            return true;
        }

        // Square-free deg in {3, 4, 5}:
        SmallPoly12 x1 = frob12_x(f);
        SmallPoly12 g1 = gcd(sub(x1, x()), f);
        SmallPoly12 f2 = (g1.deg == 0) ? f : divmod(f, g1).first.monic();
        if (f2.deg == 3 || f2.deg == 5) return false; // odd deg with no roots => has irred deg >= 3!
        if (f2.deg == 4) {
            SmallPoly12 x1m = (g1.deg == 0) ? x1 : mod(x1, f2);
            SmallPoly12 x2 = compose_mod(x1m, x1m, f2);
            if (!(x2 == x())) return false; // irreducible deg 4!
            auto fac2 = Poly12::factor_over_subfield(f2.to_poly12(), 12);
            for (const auto& [fp, mult] : fac2) {
                if (fp.deg() != 2 || mult != 1) return false;
                deg2s[n_deg2++] = {fp.c[1], fp.c[0]};
            }
        } else if (f2.deg == 2) {
            deg2s[n_deg2++] = {f2.c[1], f2.c[0]};
        }

        // Extract linear roots of g1
        if (g1.deg == 1) {
            lin_roots[n_lin++] = GF3_12::neg(g1.c[0]);
        } else if (g1.deg == 2) {
            uint32_t r2[2];
            int nr = F.roots_deg2(g1.c[1], g1.c[0], r2);
            CHAR3_REQUIRE(nr == 2, "SmallPoly12::factor_deg5_2smooth: g1 deg-2 failed");
            lin_roots[n_lin++] = r2[0];
            lin_roots[n_lin++] = r2[1];
        } else if (g1.deg == 3) {
            uint32_t r3[3];
            int nr = F.roots_deg3(g1.c[2], g1.c[1], g1.c[0], r3);
            CHAR3_REQUIRE(nr == 3, "SmallPoly12::factor_deg5_2smooth: g1 deg-3 failed");
            for (int i = 0; i < 3; ++i) lin_roots[n_lin++] = r3[i];
        } else if (g1.deg >= 4) {
            auto fac1 = Poly12::factor_over_subfield(g1.to_poly12(), 12);
            for (const auto& [fp, mult] : fac1) {
                CHAR3_REQUIRE(fp.deg() == 1, "SmallPoly12::factor_deg5_2smooth: g1 non-linear");
                for (int m = 0; m < mult; ++m) lin_roots[n_lin++] = GF3_12::neg(fp.c[0]);
            }
        }
        return true;
    }

    // Fast stack-allocated 3-smoothness test for deg <= 4 over GF(3^12)
    static bool is_deg4_3smooth(const SmallPoly12& f_in) {
        SmallPoly12 f = f_in.monic();
        if (f.deg <= 3) return true;
        if (f.deg > 4) return false;
        SmallPoly12 df = f.deriv();
        if (df.is_zero() || gcd(f, df).deg > 0) return true; // not square-free => cannot be irred deg 4
        SmallPoly12 x1 = frob12_x(f);
        if (gcd(sub(x1, x()), f).deg > 0) return true; // has a linear root => remaining deg <= 3
        SmallPoly12 x2 = compose_mod(x1, x1, f);
        return x2 == x(); // true iff splits into 2 quadratics
    }

    // Fast stack-allocated factorization for any polynomial of deg <= 3 over GF(3^12)
    static void factor_deg_le3(
        const SmallPoly12& f_in,
        uint32_t lin_roots[3], int& n_lin,
        std::pair<uint32_t, uint32_t>& deg2_out, bool& has_deg2,
        SmallPoly12& deg3_out, bool& has_deg3) {
        n_lin = 0;
        has_deg2 = false;
        has_deg3 = false;
        SmallPoly12 f = f_in.monic();
        CHAR3_REQUIRE(f.deg <= 3, "SmallPoly12::factor_deg_le3: degree > 3");
        if (f.deg <= 0) return;
        const auto& F = GF3_12::instance();
        if (f.deg == 1) {
            lin_roots[n_lin++] = GF3_12::neg(f.c[0]);
            return;
        }
        if (f.deg == 2) {
            uint32_t r2[2];
            if (F.roots_deg2(f.c[1], f.c[0], r2) == 2) {
                lin_roots[n_lin++] = r2[0];
                lin_roots[n_lin++] = r2[1];
            } else {
                deg2_out = {f.c[1], f.c[0]};
                has_deg2 = true;
            }
            return;
        }
        // deg == 3: roots_deg3 catches ALL 3-linear splits (including every non-square-free cubic!)
        uint32_t r3[3];
        if (F.roots_deg3(f.c[2], f.c[1], f.c[0], r3) == 3) {
            lin_roots[0] = r3[0]; lin_roots[1] = r3[1]; lin_roots[2] = r3[2];
            n_lin = 3;
            return;
        }
        // Guaranteed square-free with either 0 or 1 root in GF(3^12)
        SmallPoly12 x1 = frob12_x(f);
        SmallPoly12 g1 = gcd(sub(x1, x()), f);
        if (g1.deg == 0) {
            deg3_out = f;
            has_deg3 = true;
        } else {
            CHAR3_REQUIRE(g1.deg == 1, "SmallPoly12::factor_deg_le3: unexpected g1 degree");
            lin_roots[n_lin++] = GF3_12::neg(g1.c[0]);
            SmallPoly12 q2 = divmod(f, g1).first.monic();
            deg2_out = {q2.c[1], q2.c[0]};
            has_deg2 = true;
        }
    }
};

// ============================================================================
// Fast O(81) GF(81)^3 solver for Direct Projective 2 -> 1 (replaces 6,643-step loop!)
// Solves denom(s) * denom(s)^(1/81) == bluher_B * (c(s) - a(s)*b(s)) over s in GF(3^12)
// by writing s = x0*e0 + x1*e1 + x2*e2 (x_i in GF(81)), eliminating x0^2 from 2 of the 3
// equations, and solving a univariate cubic in x1 over GF(81) for each of the 81 values of x2!
// ============================================================================
template <typename TestFn>
inline bool solve_deg2_direct_gf81(
    uint32_t a1, uint32_t a0,
    uint32_t b1, uint32_t b0,
    uint32_t c1, uint32_t c0,
    uint32_t bluher_B,
    TestFn&& test_s) {
    if (test_s(GF3_12::ZERO)) return true;

    const auto& F = GF3_12::instance();
    const auto& B = SubfieldBases::instance();
    constexpr uint8_t Z = SubfieldBases::Z81;

    uint32_t a1_81 = GF3_12::frob81(a1);
    uint32_t uc = F.sub(b0, GF3_12::frob81(a0));
    uint32_t uc_i = GF3_12::inv_frob81(uc);
    uint32_t uk[3], uk_i[3];
    for (int k = 0; k < 3; ++k) {
        uint32_t ek = B.e81[k];
        uk[k] = F.sub(GF3_12::mul(b1, ek), GF3_12::mul(a1_81, GF3_12::frob81(ek)));
        uk_i[k] = GF3_12::inv_frob81(uk[k]);
    }

    uint32_t ab = GF3_12::mul(bluher_B, GF3_12::mul(a1, b1));
    uint32_t lin = GF3_12::mul(bluher_B, F.sub(c1, F.add(GF3_12::mul(a1, b0), GF3_12::mul(a0, b1))));
    uint32_t con = GF3_12::mul(bluher_B, F.sub(c0, GF3_12::mul(a0, b0)));

    // F(x0, x1, x2) = sum_{i<=j} Q[i][j] x_i x_j + sum_i L[i] x_i + K == 0 in GF(3^12)
    uint32_t Q12[3][3]{};
    uint32_t L12[3]{};
    for (int i = 0; i < 3; ++i) {
        Q12[i][i] = F.add(GF3_12::mul(uk[i], uk_i[i]), GF3_12::mul(ab, GF3_12::sqr(B.e81[i])));
        L12[i] = F.sub(F.add(GF3_12::mul(uk[i], uc_i), GF3_12::mul(uc, uk_i[i])),
                       GF3_12::mul(lin, B.e81[i]));
        for (int j = i + 1; j < 3; ++j) {
            uint32_t cross_u = F.add(GF3_12::mul(uk[i], uk_i[j]), GF3_12::mul(uk[j], uk_i[i]));
            uint32_t cross_ab = GF3_12::mul(GF3_12::TWO, GF3_12::mul(ab, GF3_12::mul(B.e81[i], B.e81[j])));
            Q12[i][j] = Q12[j][i] = F.add(cross_u, cross_ab);
        }
    }
    uint32_t K12 = F.sub(GF3_12::mul(uc, uc_i), con);

    // Choose a variable with nonzero quadratic self-term as x0
    int perm[3] = {0, 1, 2};
    if (Q12[0][0] == GF3_12::ZERO) {
        if (Q12[1][1] != GF3_12::ZERO) { perm[0] = 1; perm[1] = 0; }
        else if (Q12[2][2] != GF3_12::ZERO) { perm[0] = 2; perm[2] = 0; }
        else {
            // Ultra-rare degenerate case (Q00=Q11=Q22=0): exact projective fallback
            uint32_t P0 = K12;
            uint32_t P0_81 = GF3_12::frob81(P0);
            for (uint32_t w = 0; w < GF3_12::STEP_GF81; ++w) {
                uint32_t w81 = GF3_12::frob81(w);
                uint32_t u1 = F.sub(GF3_12::mul(b1, w), GF3_12::mul(a1_81, w81));
                uint32_t u1_i = GF3_12::inv_frob81(u1);
                uint32_t P2 = F.add(GF3_12::mul(u1, u1_i), GF3_12::mul(ab, GF3_12::sqr(w)));
                uint32_t P1 = F.sub(F.add(GF3_12::mul(u1, uc_i), GF3_12::mul(uc, u1_i)), GF3_12::mul(lin, w));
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
                    uint32_t r1 = GF3_12::div(P1, P2), r0 = GF3_12::div(P0, P2);
                    if (GF3_12::is_in_gf81(r1) && GF3_12::is_in_gf81(r0)) {
                        uint32_t roots[2];
                        if (F.roots_deg2(r1, r0, roots) == 2) {
                            for (int j = 0; j < 2; ++j)
                                if (roots[j] != GF3_12::ZERO && GF3_12::is_in_gf81(roots[j]))
                                    if (test_s(GF3_12::mul(roots[j], w))) return true;
                        }
                    }
                } else if (P1 != GF3_12::ZERO) {
                    uint32_t lam = GF3_12::neg(GF3_12::div(P0, P1));
                    if (lam != GF3_12::ZERO && GF3_12::is_in_gf81(lam)) {
                        if (test_s(GF3_12::mul(lam, w))) return true;
                    }
                } else if (P0 == GF3_12::ZERO) {
                    for (uint32_t k = 0; k < 80; ++k) {
                        if (test_s(GF3_12::mul(k * GF3_12::STEP_GF81, w))) return true;
                    }
                }
            }
            return false;
        }
    }

    // Unpack 10 coefficients into 3 equations over GF(81):
    // eq[r]: q00*x0^2 + (q01*x1 + q02*x2 + l0)*x0 + (q11*x1^2 + q12*x1*x2 + q22*x2^2 + l1*x1 + l2*x2 + k) = 0
    uint8_t eq[3][10];
    const uint32_t coeffs12[10] = {
        Q12[perm[0]][perm[0]], Q12[perm[0]][perm[1]], Q12[perm[0]][perm[2]],
        Q12[perm[1]][perm[1]], Q12[perm[1]][perm[2]], Q12[perm[2]][perm[2]],
        L12[perm[0]], L12[perm[1]], L12[perm[2]], K12
    };
    for (int t = 0; t < 10; ++t) {
        const auto& c81 = B.to81[coeffs12[t]];
        eq[0][t] = c81[0]; eq[1][t] = c81[1]; eq[2][t] = c81[2];
    }

    // Pivot on q00 so eq[0] has q00 = 1 and eq[1], eq[2] have q00 = 0 (purely linear in x0!)
    int piv_r = (eq[0][0] != Z) ? 0 : ((eq[1][0] != Z) ? 1 : 2);
    if (piv_r != 0) {
        for (int t = 0; t < 10; ++t) std::swap(eq[0][t], eq[piv_r][t]);
    }
    uint8_t inv_q00 = B.inv81[eq[0][0]];
    for (int t = 0; t < 10; ++t) eq[0][t] = B.mul81[eq[0][t]][inv_q00];
    for (int r = 1; r < 3; ++r) {
        uint8_t f = eq[r][0];
        if (f == Z) continue;
        for (int t = 0; t < 10; ++t) eq[r][t] = B.sub81[eq[r][t]][B.mul81[f][eq[0][t]]];
    }

    const uint8_t b01 = eq[0][1], b11 = eq[1][1], b21 = eq[2][1];
    const uint8_t c02 = eq[0][3], c12 = eq[1][3], c22 = eq[2][3];

    auto test_triple = [&](uint8_t x0, uint8_t x1, uint8_t x2) -> bool {
        uint8_t orig[3];
        orig[perm[0]] = x0;
        orig[perm[1]] = x1;
        orig[perm[2]] = x2;
        return test_s(B.from81(orig[0], orig[1], orig[2]));
    };

    for (uint8_t x2 = 0; x2 <= Z; ++x2) {
        uint8_t x2_sq = B.mul81[x2][x2];
        uint8_t b00 = B.add81[B.mul81[eq[0][2]][x2]][eq[0][6]];
        uint8_t b10 = B.add81[B.mul81[eq[1][2]][x2]][eq[1][6]];
        uint8_t b20 = B.add81[B.mul81[eq[2][2]][x2]][eq[2][6]];

        uint8_t c01 = B.add81[B.mul81[eq[0][4]][x2]][eq[0][7]];
        uint8_t c11 = B.add81[B.mul81[eq[1][4]][x2]][eq[1][7]];
        uint8_t c21 = B.add81[B.mul81[eq[2][4]][x2]][eq[2][7]];

        uint8_t c00 = B.add81[B.add81[B.mul81[eq[0][5]][x2_sq]][B.mul81[eq[0][8]][x2]]][eq[0][9]];
        uint8_t c10 = B.add81[B.add81[B.mul81[eq[1][5]][x2_sq]][B.mul81[eq[1][8]][x2]]][eq[1][9]];
        uint8_t c20 = B.add81[B.add81[B.mul81[eq[2][5]][x2_sq]][B.mul81[eq[2][8]][x2]]][eq[2][9]];

        // Eliminant cubic P(x1) = B1(x1)*C2(x1) - B2(x1)*C1(x1) = d3*x1^3 + d2*x1^2 + d1*x1 + d0
        uint8_t d3 = B.sub81[B.mul81[b11][c22]][B.mul81[b21][c12]];
        uint8_t d2 = B.sub81[B.add81[B.mul81[b11][c21]][B.mul81[b10][c22]]]
                            [B.add81[B.mul81[b21][c11]][B.mul81[b20][c12]]];
        uint8_t d1 = B.sub81[B.add81[B.mul81[b11][c20]][B.mul81[b10][c21]]]
                            [B.add81[B.mul81[b21][c10]][B.mul81[b20][c11]]];
        uint8_t d0 = B.sub81[B.mul81[b10][c20]][B.mul81[b20][c10]];

        auto try_x1 = [&](uint8_t x1) -> bool {
            uint8_t B1 = B.add81[B.mul81[b11][x1]][b10];
            uint8_t B2 = B.add81[B.mul81[b21][x1]][b20];
            uint8_t C1 = B.add81[B.mul81[B.add81[B.mul81[c12][x1]][c11]][x1]][c10];
            uint8_t C2 = B.add81[B.mul81[B.add81[B.mul81[c22][x1]][c21]][x1]][c20];
            uint8_t B0 = B.add81[B.mul81[b01][x1]][b00];
            uint8_t C0 = B.add81[B.mul81[B.add81[B.mul81[c02][x1]][c01]][x1]][c00];
            if (B1 != Z) {
                uint8_t x0 = B.sub81[Z][B.mul81[C1][B.inv81[B1]]];
                if (B.add81[B.mul81[B2][x0]][C2] != Z) return false;
                uint8_t eq0 = B.add81[B.add81[B.mul81[x0][x0]][B.mul81[B0][x0]]][C0];
                if (eq0 == Z && test_triple(x0, x1, x2)) return true;
                return false;
            }
            if (B2 != Z) {
                if (C1 != Z) return false;
                uint8_t x0 = B.sub81[Z][B.mul81[C2][B.inv81[B2]]];
                uint8_t eq0 = B.add81[B.add81[B.mul81[x0][x0]][B.mul81[B0][x0]]][C0];
                if (eq0 == Z && test_triple(x0, x1, x2)) return true;
                return false;
            }
            if (C1 == Z && C2 == Z) {
                uint8_t r0[2];
                int n0 = B.roots_deg2_gf81(B0, C0, r0);
                for (int i = 0; i < n0; ++i) {
                    if (test_triple(r0[i], x1, x2)) return true;
                }
            }
            return false;
        };

        if (d3 != Z) {
            uint8_t inv3 = B.inv81[d3];
            uint8_t r1[3];
            int n1 = B.roots_deg3_gf81(B.mul81[d2][inv3], B.mul81[d1][inv3], B.mul81[d0][inv3], r1);
            for (int i = 0; i < n1; ++i) if (try_x1(r1[i])) return true;
        } else if (d2 != Z) {
            uint8_t inv2 = B.inv81[d2];
            uint8_t r1[2];
            int n1 = B.roots_deg2_gf81(B.mul81[d1][inv2], B.mul81[d0][inv2], r1);
            for (int i = 0; i < n1; ++i) if (try_x1(r1[i])) return true;
        } else if (d1 != Z) {
            uint8_t x1 = B.sub81[Z][B.mul81[d0][B.inv81[d1]]];
            if (try_x1(x1)) return true;
        } else if (d0 == Z) {
            for (uint8_t x1 = 0; x1 <= Z; ++x1) if (try_x1(x1)) return true;
        }
    }
    return false;
}

// ============================================================================
// Fast Lower-Hessenberg GF(27) polynomial-GCD pencil search for q'=27 fallback
//   Precomputes 5 basis matrices Mc = cols[1..7](M(1,0)) and Md[k] = cols[1..7](M(0, e27[k])).
//   Since column 3+k of Md[k] is zero, transforms Md[sweep_k] -> [I_6; 0] via invertible U,
//   reduces each 6x6 block to lower Hessenberg, and solves gcd(P0(w), P1(w)) over GF(27)[w]!
// ============================================================================
struct Q27FastSearch {
    static constexpr uint8_t Z = SubfieldBases::Z27;

    static inline void poly_det6(
        const SubfieldBases& B,
        const uint8_t r00[7], const uint8_t r01[6],
        const uint8_t r10[6], const uint8_t r11[5],
        uint8_t out[7]) {
        for (int k = 0; k <= 6; ++k) {
            uint8_t acc = Z;
            int j_max1 = std::min(k, 4);
            for (int j = 0; j <= j_max1; ++j) {
                uint8_t a = r00[k - j], b = r11[j];
                if (a != Z && b != Z) acc = B.add27[acc][B.mul27[a][b]];
            }
            int j_min2 = std::max(0, k - 5);
            int j_max2 = std::min(k, 5);
            for (int j = j_min2; j <= j_max2; ++j) {
                uint8_t a = r01[k - j], b = r10[j];
                if (a != Z && b != Z) acc = B.sub27[acc][B.mul27[a][b]];
            }
            out[k] = acc;
        }
    }

    static inline int poly_gcd6(
        const SubfieldBases& B, const uint8_t p0_in[7], const uint8_t p1_in[7], uint8_t g_out[7]) {
        uint8_t a[7], b[7];
        int da = 6, db = 6;
        for (int i = 0; i <= 6; ++i) { a[i] = p0_in[i]; b[i] = p1_in[i]; }
        while (da >= 0 && a[da] == Z) --da;
        while (db >= 0 && b[db] == Z) --db;
        if (da < 0) {
            if (db < 0) return -1;
            if (db == 0) { g_out[0] = 0; return 0; }
            uint8_t inv_lb = B.inv27[b[db]];
            for (int i = 0; i <= db; ++i) g_out[i] = B.mul27[b[i]][inv_lb];
            return db;
        }
        if (da == 0) { g_out[0] = 0; return 0; }
        while (db >= 0) {
            if (db == 0) { g_out[0] = 0; return 0; }
            if (da < db) {
                std::swap(da, db);
                for (int i = 0; i <= da; ++i) std::swap(a[i], b[i]);
            }
            if (db <= 0) { g_out[0] = 0; return 0; }
            uint8_t inv_lb = B.inv27[b[db]];
            while (da >= db && da >= 0) {
                uint8_t co = B.mul27[a[da]][inv_lb];
                int sh = da - db;
                a[da] = Z;
                for (int j = 0; j < db; ++j) {
                    if (b[j] != Z) a[sh + j] = B.sub27[a[sh + j]][B.mul27[co][b[j]]];
                }
                while (da >= 0 && a[da] == Z) --da;
            }
            if (da < 0) {
                for (int i = 0; i <= db; ++i) g_out[i] = B.mul27[b[i]][inv_lb];
                return db;
            }
            if (da == 0) { g_out[0] = 0; return 0; }
            std::swap(da, db);
            for (int i = 0; i <= 6; ++i) std::swap(a[i], b[i]);
        }
        uint8_t inv_la = B.inv27[a[da]];
        for (int i = 0; i <= da; ++i) g_out[i] = B.mul27[a[i]][inv_la];
        return da;
    }

    static inline uint8_t eval_poly(const SubfieldBases& B, const uint8_t* p, int d, uint8_t x) {
        if (d < 0) return Z;
        uint8_t acc = p[d];
        for (int i = d - 1; i >= 0; --i) acc = B.add27[B.mul27[acc][x]][p[i]];
        return acc;
    }

    // Exact degree-6 polynomial resultant/GCD root finder over GF(27) for Hessenberg pencil A + w3*I_6!
    // Replaces the 27-point scalar sweep with ~3.5x fewer ops (96.3% instant reject via deg(gcd(P0,P1))==0).
    static int find_hits_poly(
        const SubfieldBases& B,
        const uint8_t A[6][6], const uint8_t vt[6], const uint8_t Cb[2][6], const uint8_t vb[2],
        uint8_t out_w3[27]) {
        uint8_t neg_inv_sup[5];
        for (int i = 0; i < 5; ++i) neg_inv_sup[i] = B.sub27[Z][B.inv27[A[i][i + 1]]];

        uint8_t ex[6][6];
        uint8_t ey[6][5];
        for (int i = 0; i < 6; ++i) {
            for (int k = 0; k < 6; ++k) ex[i][k] = Z;
            for (int k = 0; k < 5; ++k) ey[i][k] = Z;
        }
        ex[0][0] = 0;

        for (int i = 0; i < 5; ++i) {
            uint8_t aii = A[i][i];
            uint8_t sc = neg_inv_sup[i];
            uint8_t sx[6] = {Z, Z, Z, Z, Z, Z};
            for (int k = 0; k <= i; ++k) {
                uint8_t ek = ex[i][k];
                if (ek != Z) {
                    if (aii != Z) sx[k] = B.add27[sx[k]][B.mul27[aii][ek]];
                    sx[k + 1] = B.add27[sx[k + 1]][ek];
                }
            }
            for (int j = 0; j < i; ++j) {
                uint8_t aij = A[i][j];
                if (aij == Z) continue;
                for (int k = 0; k <= j; ++k) {
                    if (ex[j][k] != Z) sx[k] = B.add27[sx[k]][B.mul27[aij][ex[j][k]]];
                }
            }
            for (int k = 0; k <= i + 1; ++k) ex[i + 1][k] = B.mul27[sx[k]][sc];

            uint8_t sy[5] = {vt[i], Z, Z, Z, Z};
            if (i > 0) {
                for (int k = 0; k < i; ++k) {
                    uint8_t ek = ey[i][k];
                    if (ek != Z) {
                        if (aii != Z) sy[k] = B.add27[sy[k]][B.mul27[aii][ek]];
                        sy[k + 1] = B.add27[sy[k + 1]][ek];
                    }
                }
                for (int j = 1; j < i; ++j) {
                    uint8_t aij = A[i][j];
                    if (aij == Z) continue;
                    for (int k = 0; k < j; ++k) {
                        if (ey[j][k] != Z) sy[k] = B.add27[sy[k]][B.mul27[aij][ey[j][k]]];
                    }
                }
            }
            for (int k = 0; k <= i; ++k) ey[i + 1][k] = B.mul27[sy[k]][sc];
        }

        uint8_t r00[7] = {Z, Z, Z, Z, Z, Z, Z};
        uint8_t r01[6] = {vt[5], Z, Z, Z, Z, Z};
        uint8_t a55 = A[5][5];
        for (int k = 0; k <= 5; ++k) {
            uint8_t ek = ex[5][k];
            if (ek != Z) {
                if (a55 != Z) r00[k] = B.add27[r00[k]][B.mul27[a55][ek]];
                r00[k + 1] = B.add27[r00[k + 1]][ek];
            }
        }
        for (int k = 0; k < 5; ++k) {
            uint8_t ek = ey[5][k];
            if (ek != Z) {
                if (a55 != Z) r01[k] = B.add27[r01[k]][B.mul27[a55][ek]];
                r01[k + 1] = B.add27[r01[k + 1]][ek];
            }
        }
        for (int j = 0; j < 5; ++j) {
            uint8_t a5j = A[5][j];
            if (a5j == Z) continue;
            for (int k = 0; k <= j; ++k) {
                if (ex[j][k] != Z) r00[k] = B.add27[r00[k]][B.mul27[a5j][ex[j][k]]];
            }
            if (j > 0) {
                for (int k = 0; k < j; ++k) {
                    if (ey[j][k] != Z) r01[k] = B.add27[r01[k]][B.mul27[a5j][ey[j][k]]];
                }
            }
        }

        uint8_t r10[6] = {Z, Z, Z, Z, Z, Z};
        uint8_t r11[5] = {vb[0], Z, Z, Z, Z};
        uint8_t r20[6] = {Z, Z, Z, Z, Z, Z};
        uint8_t r21[5] = {vb[1], Z, Z, Z, Z};
        for (int j = 0; j < 6; ++j) {
            uint8_t c0 = Cb[0][j], c1 = Cb[1][j];
            if (c0 != Z) {
                for (int k = 0; k <= j; ++k)
                    if (ex[j][k] != Z) r10[k] = B.add27[r10[k]][B.mul27[c0][ex[j][k]]];
                if (j > 0) {
                    for (int k = 0; k < j; ++k)
                        if (ey[j][k] != Z) r11[k] = B.add27[r11[k]][B.mul27[c0][ey[j][k]]];
                }
            }
            if (c1 != Z) {
                for (int k = 0; k <= j; ++k)
                    if (ex[j][k] != Z) r20[k] = B.add27[r20[k]][B.mul27[c1][ex[j][k]]];
                if (j > 0) {
                    for (int k = 0; k < j; ++k)
                        if (ey[j][k] != Z) r21[k] = B.add27[r21[k]][B.mul27[c1][ey[j][k]]];
                }
            }
        }

        uint8_t P0[7], P1[7], G[7];
        poly_det6(B, r00, r01, r10, r11, P0);
        poly_det6(B, r00, r01, r20, r21, P1);
        int dg = poly_gcd6(B, P0, P1, G);
        if (dg == 0) return 0;
        if (dg == 1) {
            uint8_t w3 = B.sub27[Z][G[0]];
            uint8_t v10 = eval_poly(B, r10, 5, w3);
            uint8_t v11 = eval_poly(B, r11, 4, w3);
            uint8_t v20 = eval_poly(B, r20, 5, w3);
            uint8_t v21 = eval_poly(B, r21, 4, w3);
            if (B.mul27[v10][v21] == B.mul27[v11][v20]) {
                out_w3[0] = w3;
                return 1;
            }
            return 0;
        }
        int cnt = 0;
        for (uint8_t w3 = 0; w3 <= Z; ++w3) {
            if (dg > 0 && eval_poly(B, G, dg, w3) != Z) continue;
            uint8_t v10 = eval_poly(B, r10, 5, w3);
            uint8_t v11 = eval_poly(B, r11, 4, w3);
            uint8_t v20 = eval_poly(B, r20, 5, w3);
            uint8_t v21 = eval_poly(B, r21, 4, w3);
            if (B.mul27[v10][v21] == B.mul27[v11][v20]) out_w3[cnt++] = w3;
        }
        return cnt;
    }

    static int nullspace_8x7_gf27(const SubfieldBases& B, uint8_t m[8][7], uint8_t basis[7][7]) {
        int piv_col[7];
        bool is_piv[7] = {};
        int r = 0;
        for (int c = 0; c < 7 && r < 8; ++c) {
            int piv = -1;
            for (int i = r; i < 8; ++i) {
                if (m[i][c] != Z) { piv = i; break; }
            }
            if (piv < 0) continue;
            if (piv != r) {
                for (int j = c; j < 7; ++j) std::swap(m[r][j], m[piv][j]);
            }
            uint8_t invp = B.inv27[m[r][c]];
            for (int j = c; j < 7; ++j) m[r][j] = B.mul27[m[r][j]][invp];
            for (int i = 0; i < 8; ++i) {
                if (i == r || m[i][c] == Z) continue;
                uint8_t f = m[i][c];
                for (int j = c; j < 7; ++j) m[i][j] = B.sub27[m[i][j]][B.mul27[f][m[r][j]]];
            }
            piv_col[r] = c;
            is_piv[c] = true;
            ++r;
        }
        int nb = 0;
        for (int c = 0; c < 7; ++c) {
            if (is_piv[c]) continue;
            for (int j = 0; j < 7; ++j) basis[nb][j] = Z;
            basis[nb][c] = 0; // ONE
            for (int i = 0; i < r; ++i) {
                if (m[i][c] != Z) basis[nb][piv_col[i]] = B.sub27[Z][m[i][c]];
            }
            ++nb;
        }
        return nb;
    }

    // Runs fast Hessenberg sweep over distinct (w0,w1,w2,w3) in GF(27)^4.
    // Calls on_hit(d, a, b) for every linearly-independent solution with a_c0 = 0; stops when on_hit returns true.
    template <typename HitFn, typename StopFn>
    static bool run(
        const SubfieldBases& B,
        const uint8_t Mc[8][7],
        const uint8_t Md[4][8][7],
        int max_batches,
        uint64_t seed,
        HitFn&& on_hit,
        StopFn&& should_stop) {
        int limit_batches = std::clamp(max_batches, 0, 19683);

        // Find sweep_k in {3, 2, 1, 0} such that the 6 non-zero columns of Md[sweep_k] have full rank 6
        int sweep_k = -1;
        int cperm[7] = {};
        uint8_t U[8][8]{};
        for (int cand_k = 3; cand_k >= 0; --cand_k) {
            int zcol = 3 + cand_k;
            int idx = 0;
            for (int c = 0; c < 7; ++c) if (c != zcol) cperm[idx++] = c;
            cperm[6] = zcol;

            uint8_t aug[8][14];
            for (int r = 0; r < 8; ++r) {
                for (int c = 0; c < 6; ++c) aug[r][c] = Md[cand_k][r][cperm[c]];
                for (int c = 0; c < 8; ++c) aug[r][6 + c] = (r == c) ? 0 : Z;
            }
            int rank = 0;
            for (int c = 0; c < 6 && rank < 8; ++c) {
                int piv = -1;
                for (int i = rank; i < 8; ++i) if (aug[i][c] != Z) { piv = i; break; }
                if (piv < 0) break;
                if (piv != rank) {
                    for (int j = c; j < 14; ++j) std::swap(aug[rank][j], aug[piv][j]);
                }
                uint8_t invp = B.inv27[aug[rank][c]];
                for (int j = c; j < 14; ++j) aug[rank][j] = B.mul27[aug[rank][j]][invp];
                for (int i = 0; i < 8; ++i) {
                    if (i == rank || aug[i][c] == Z) continue;
                    uint8_t f = aug[i][c];
                    for (int j = c; j < 14; ++j) aug[i][j] = B.sub27[aug[i][j]][B.mul27[f][aug[rank][j]]];
                }
                ++rank;
            }
            if (rank == 6) {
                sweep_k = cand_k;
                for (int r = 0; r < 8; ++r)
                    for (int c = 0; c < 8; ++c) U[r][c] = aug[r][6 + c];
                break;
            }
        }

        auto process_exact_hit = [&](const uint8_t w[4]) -> bool {
            uint8_t M[8][7];
            for (int r = 0; r < 8; ++r) {
                for (int c = 0; c < 7; ++c) {
                    uint8_t v = Mc[r][c];
                    for (int k = 0; k < 4; ++k) {
                        if (w[k] != Z) v = B.add27[v][B.mul27[w[k]][Md[k][r][c]]];
                    }
                    M[r][c] = v;
                }
            }
            uint8_t basis7[7][7];
            int nb7 = nullspace_8x7_gf27(B, M, basis7);
            if (nb7 <= 0) return false;
            uint32_t d = B.from27(w[0], w[1], w[2], w[3]);
            for (int bi = 0; bi < nb7; ++bi) {
                uint32_t a = B.from27(Z, basis7[bi][0], basis7[bi][1], basis7[bi][2]);
                uint32_t b = B.from27(basis7[bi][3], basis7[bi][4], basis7[bi][5], basis7[bi][6]);
                if (on_hit(d, a, b)) return true;
            }
            return false;
        };

        std::mt19937_64 rng(seed);
        if (sweep_k < 0) {
            // Ultra-rare fallback if all four Md[k] had rank < 6: direct 8x7 search
            int max_trials = limit_batches * 27;
            for (int tr = 0; tr < max_trials; ++tr) {
                if ((tr & 255) == 0 && should_stop(tr)) break;
                uint8_t w[4] = {
                    static_cast<uint8_t>(rng() % 27), static_cast<uint8_t>(rng() % 27),
                    static_cast<uint8_t>(rng() % 27), static_cast<uint8_t>(rng() % 27)
                };
                if (process_exact_hit(w)) return true;
            }
            return false;
        }

        int other_k[3];
        int ok_idx = 0;
        for (int k = 0; k < 4; ++k) if (k != sweep_k) other_k[ok_idx++] = k;

        // Precompute Tc = U * perm(Mc) and Td[0..2] = U * perm(Md[other_k[0..2]])
        auto transform_mat = [&](const uint8_t src[8][7], uint8_t dst[8][7]) {
            for (int r = 0; r < 8; ++r) {
                for (int c = 0; c < 7; ++c) {
                    int sc = cperm[c];
                    uint8_t acc = Z;
                    for (int k = 0; k < 8; ++k) {
                        uint8_t u = U[r][k];
                        if (u != Z) acc = B.add27[acc][B.mul27[u][src[k][sc]]];
                    }
                    dst[r][c] = acc;
                }
            }
        };
        uint8_t Tc[8][7], Td[3][8][7];
        transform_mat(Mc, Tc);
        for (int i = 0; i < 3; ++i) transform_mat(Md[other_k[i]], Td[i]);

        // Visit all 27^2 = 729 pairs (u1, u2) in duplicate-free strided order,
        // sweeping u0 = 0..26 per pair so C_base = Tc + u1*Td[1] + u2*Td[2] is reused 27x!
        constexpr int TOTAL_PAIRS = 729;
        int start = static_cast<int>(rng() % TOTAL_PAIRS);
        int step = static_cast<int>(rng() % (TOTAL_PAIRS - 1)) + 1;
        if (step % 3 == 0) ++step;
        if (step >= TOTAL_PAIRS) step = 1;

        int batch = 0;
        for (int p = 0; p < TOTAL_PAIRS && batch < limit_batches; ++p) {
            int pidx = (start + (p * step) % TOTAL_PAIRS) % TOTAL_PAIRS;
            uint8_t u1 = static_cast<uint8_t>(pidx % 27);
            uint8_t u2 = static_cast<uint8_t>(pidx / 27);

            uint8_t Cbase[8][7];
            for (int r = 0; r < 8; ++r) {
                for (int c = 0; c < 7; ++c) {
                    uint8_t v = Tc[r][c];
                    if (u1 != Z) v = B.add27[v][B.mul27[u1][Td[1][r][c]]];
                    if (u2 != Z) v = B.add27[v][B.mul27[u2][Td[2][r][c]]];
                    Cbase[r][c] = v;
                }
            }

            for (uint8_t u0 = 0; u0 <= Z && batch < limit_batches; ++u0, ++batch) {
                if (batch > 0 && should_stop(batch * 27)) return false;

                uint8_t A[6][6], vt[6], Cb[2][6], vb[2];
                if (u0 == Z) {
                    for (int r = 0; r < 6; ++r) {
                        for (int c = 0; c < 6; ++c) A[r][c] = Cbase[r][c];
                        vt[r] = Cbase[r][6];
                    }
                    for (int br = 0; br < 2; ++br) {
                        for (int c = 0; c < 6; ++c) Cb[br][c] = Cbase[6 + br][c];
                        vb[br] = Cbase[6 + br][6];
                    }
                } else {
                    for (int r = 0; r < 6; ++r) {
                        for (int c = 0; c < 6; ++c)
                            A[r][c] = B.add27[Cbase[r][c]][B.mul27[u0][Td[0][r][c]]];
                        vt[r] = B.add27[Cbase[r][6]][B.mul27[u0][Td[0][r][6]]];
                    }
                    for (int br = 0; br < 2; ++br) {
                        for (int c = 0; c < 6; ++c)
                            Cb[br][c] = B.add27[Cbase[6 + br][c]][B.mul27[u0][Td[0][6 + br][c]]];
                        vb[br] = B.add27[Cbase[6 + br][6]][B.mul27[u0][Td[0][6 + br][6]]];
                    }
                }

                // Reduce A to Lower Hessenberg via exact similarity A <- S^(-1) A S, vt <- S^(-1) vt, Cb <- Cb S
                bool hess_ok = true;
                for (int i = 0; i < 4; ++i) {
                    int piv = -1;
                    for (int j = i + 1; j < 6; ++j) {
                        if (A[i][j] != Z) { piv = j; break; }
                    }
                    if (piv < 0) { hess_ok = false; break; }
                    if (piv != i + 1) {
                        for (int r = 0; r < 6; ++r) std::swap(A[r][i + 1], A[r][piv]);
                        for (int c = 0; c < 6; ++c) std::swap(A[i + 1][c], A[piv][c]);
                        std::swap(vt[i + 1], vt[piv]);
                        std::swap(Cb[0][i + 1], Cb[0][piv]);
                        std::swap(Cb[1][i + 1], Cb[1][piv]);
                    }
                    uint8_t invp = B.inv27[A[i][i + 1]];
                    for (int j = i + 2; j < 6; ++j) {
                        if (A[i][j] == Z) continue;
                        uint8_t f = B.mul27[A[i][j]][invp];
                        for (int r = i; r < 6; ++r) A[r][j] = B.sub27[A[r][j]][B.mul27[f][A[r][i + 1]]];
                        Cb[0][j] = B.sub27[Cb[0][j]][B.mul27[f][Cb[0][i + 1]]];
                        Cb[1][j] = B.sub27[Cb[1][j]][B.mul27[f][Cb[1][i + 1]]];
                        for (int c = 0; c < 6; ++c) A[i + 1][c] = B.add27[A[i + 1][c]][B.mul27[f][A[j][c]]];
                        vt[i + 1] = B.add27[vt[i + 1]][B.mul27[f][vt[j]]];
                    }
                }
                if (!hess_ok || A[4][5] == Z) continue;

                uint8_t hit_w3[27];
                int n_hits = find_hits_poly(B, A, vt, Cb, vb, hit_w3);
                for (int hi = 0; hi < n_hits; ++hi) {
                    uint8_t w[4];
                    w[other_k[0]] = u0;
                    w[other_k[1]] = u1;
                    w[other_k[2]] = u2;
                    w[sweep_k] = hit_w3[hi];
                    if (process_exact_hit(w)) return true;
                }
            }
        }
        return false;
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
    Mod151Ctx mod_ctx;
    M151 m_c_mont[3]{};
    M151 m_c_inv81[3]{};
    M151 m_c_inv27[3]{};
    M151 m_inv81_mont{};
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

    static std::vector<PolyKey>& active_promote_orbits() {
        thread_local std::vector<PolyKey> active;
        return active;
    }
    static bool is_active_promote_orbit(const PolyKey& k) {
        for (const auto& ak : active_promote_orbits()) {
            if (ak == k) return true;
        }
        return false;
    }
    struct ActiveOrbitGuard {
        size_t prev_sz;
        explicit ActiveOrbitGuard(const PolyKey& k) : prev_sz(active_promote_orbits().size()) {
            active_promote_orbits().push_back(k);
        }
        explicit ActiveOrbitGuard(const std::vector<PolyKey>& ks) : prev_sz(active_promote_orbits().size()) {
            auto& v = active_promote_orbits();
            v.insert(v.end(), ks.begin(), ks.end());
        }
        ~ActiveOrbitGuard() { active_promote_orbits().resize(prev_sz); }
        ActiveOrbitGuard(const ActiveOrbitGuard&) = delete;
        ActiveOrbitGuard& operator=(const ActiveOrbitGuard&) = delete;
    };

    static constexpr size_t CACHE_SHARDS = 64;
    mutable std::array<std::mutex, CACHE_SHARDS> cache_mtx;
    mutable std::array<std::unordered_map<PolyKey, U320, PolyKeyHash>, CACHE_SHARDS> log_cache;

    // Stats
    mutable std::atomic<uint64_t> stat_deg2_calls{0};
    mutable std::atomic<uint64_t> stat_deg2_direct{0};
    mutable std::atomic<uint64_t> stat_deg2_flip{0};
    mutable std::atomic<uint64_t> stat_deg2_q27{0};
    mutable std::atomic<uint64_t> stat_deg3_calls{0};
    mutable std::atomic<uint64_t> stat_deg4_calls{0};
    mutable std::atomic<uint64_t> stat_cache_hits{0};

    Char3_97Descent(const Char3_97FrobRep& rep_, const FactorBaseTable& fb_)
        : rep(rep_), fb(fb_), n_mod(rep_.n_mod), mod_ctx(rep_.n_mod) {
        inv81_mod_n = U320::inv_mod_prime(U320(81), n_mod);
        inv27_mod_n = U320::inv_mod_prime(U320(27), n_mod);
        U320 cs[3] = {U320(1), rep.c1_mod_n, rep.c2_mod_n};
        for (int b = 0; b < 3; ++b) {
            m_c_mont[b] = mod_ctx.to_mont(cs[b]);
            m_c_inv81[b] = mod_ctx.to_mont(U320::mul_mod(cs[b], inv81_mod_n, n_mod));
            m_c_inv27[b] = mod_ctx.to_mont(U320::mul_mod(cs[b], inv27_mod_n, n_mod));
        }
        m_inv81_mont = m_c_inv81[0];
        I6 = Poly6::from_poly12(rep.I_poly);
        h1_pows[0] = Poly12::constant(GF3_12::ONE);
        for (int i = 1; i < 8; ++i) h1_pows[i] = Poly12::mul(h1_pows[i - 1], rep.h1_poly);
        H6_poly = h1_pows[3]; // Y^6 + 2
        // Warm up singleton tables before any multi-threaded descent
        (void)GF729::instance();
        (void)SubfieldBases::instance();
    }

    // Fast Montgomery multiplication: computes a * b_raw mod n where b_mont = to_mont(b_raw)
    inline U320 fast_mul_mont(const U320& a, const M151& b_mont) const {
        M151 r = mod_ctx.mul(M151{{a.w[0], a.w[1], a.w[2]}}, b_mont);
        U320 out(0);
        out.w[0] = r.w[0]; out.w[1] = r.w[1]; out.w[2] = r.w[2];
        return out;
    }

    inline U320 fast_mul(const U320& a, const U320& b) const {
        if (a.is_zero() || b.is_zero()) return U320(0);
        return fast_mul_mont(a, mod_ctx.to_mont(b));
    }

    inline U320 fast_log_linear(uint32_t a) const {
        int32_t oid = rep.orbit_id[a];
        if (oid < 0) return U320(0);
        const U320& base = fb.orbit_logs[oid];
        uint8_t bk = rep.orbit_bucket[a];
        int8_t sg = rep.orbit_sign[a];
        U320 v = (bk == 0) ? base : fast_mul_mont(base, m_c_mont[bk]);
        if (sg < 0 && !v.is_zero()) v = U320::sub(n_mod, v);
        return v;
    }

    // Fast 3-bucket unreduced sum of linear logs scaled by scale_m[0..2] (ZERO muls inside loop!)
    inline U320 sum_linear_roots_scaled(
        const uint32_t* roots, int cnt, const M151 scale_m[3]) const {
        M151 pos[3] = {M151::zero(), M151::zero(), M151::zero()};
        M151 neg[3] = {M151::zero(), M151::zero(), M151::zero()};
        for (int i = 0; i < cnt; ++i) {
            uint32_t a = roots[i];
            int32_t oid = rep.orbit_id[a];
            if (oid < 0) continue;
            const U320& lg = fb.orbit_logs[oid];
            M151 m{{lg.w[0], lg.w[1], lg.w[2]}};
            uint8_t bk = rep.orbit_bucket[a];
            if (rep.orbit_sign[a] >= 0) pos[bk].add_unreduced(m);
            else neg[bk].add_unreduced(m);
        }
        M151 acc = M151::zero();
        for (int bk = 0; bk < 3; ++bk) {
            if (!pos[bk].is_zero()) acc = mod_ctx.add(acc, mod_ctx.mul(pos[bk], scale_m[bk]));
            if (!neg[bk].is_zero()) acc = mod_ctx.sub(acc, mod_ctx.mul(neg[bk], scale_m[bk]));
        }
        U320 out(0);
        out.w[0] = acc.w[0]; out.w[1] = acc.w[1]; out.w[2] = acc.w[2];
        return out;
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
        if (b != 0) res = fast_mul_mont(res, m_c_mont[b]);
        if (r >= 3 && !res.is_zero()) res = U320::sub(n_mod, res);
        return res;
    }

    bool lookup_cache(const Poly12& P, U320& out) const {
        auto [key, j] = canonical_key(P);
        size_t sh = PolyKeyHash{}(key) & (CACHE_SHARDS - 1);
        std::lock_guard<std::mutex> lk(cache_mtx[sh]);
        auto it = log_cache[sh].find(key);
        if (it == log_cache[sh].end()) return false;
        stat_cache_hits.fetch_add(1, std::memory_order_relaxed);
        out = scale_frob_log(it->second, -j);
        return true;
    }

    void store_cache(const Poly12& P, const U320& log_P) const {
        auto [key, j] = canonical_key(P);
        U320 canon_log = scale_frob_log(log_P, j);
        size_t sh = PolyKeyHash{}(key) & (CACHE_SHARDS - 1);
        std::lock_guard<std::mutex> lk(cache_mtx[sh]);
        auto it = log_cache[sh].find(key);
        if (it != log_cache[sh].end() && it->second != canon_log) {
            std::fprintf(stderr, "[FATAL CACHE MISMATCH char3-97] deg=%d j=%d old=0x%s new=0x%s\n",
                         P.deg(), j, it->second.to_hex().c_str(), canon_log.to_hex().c_str());
            throw std::runtime_error("Char3_97Descent: inconsistent cached discrete log");
        }
        log_cache[sh][key] = canon_log;
    }

    // ========================================================================
    // Degree 1 over GF(3^12): instant lookup
    // ========================================================================
    U320 log_deg1(const Poly12& P) const {
        CHAR3_REQUIRE(P.deg() == 1, "log_deg1: expected degree-1 polynomial");
        Poly12 pm = P.monic();
        // pm = X + c0 = X - (-c0)
        return fast_log_linear(GF3_12::neg(pm.c[0]));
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
                          : fast_mul_mont(fast_log_linear(GF3_12::neg(GF3_12::inv(diff))), m_inv81_mont);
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
            uint32_t roots[82];
            for (int i = 0; i < 82; ++i) {
                roots[i] = F.sub(GF3_12::mul(scale, rep.bluher_roots[i]), a);
            }
            U320 lhs_scaled = sum_linear_roots_scaled(roots, 82, m_c_inv81);
            uint32_t y_cof = F.sub(q1, GF3_12::div(c, a));
            uint32_t cof_root = GF3_12::inv_frob81(y_cof);
            U320 cof_log = fast_log_linear(cof_root);
            out_log = U320::sub_mod(lhs_scaled, cof_log, n_mod);
            return true;
        };

        return solve_deg2_direct_gf81(a1, a0, b1, b0, c1, c0, rep.bluher_B, test_s);
    }

    // Fast Frobenius flip helper (only accepts direct-solved deg-2 children; cycle-free!)
    bool try_deg2_flip_direct(uint32_t p1, uint32_t p0, U320& out_log) const {
        const auto& F = GF3_12::instance();
        Poly12 P({p0, p1, GF3_12::ONE});
        const PolyKey p_key = canonical_key(P).first;
        SmallPoly12 Qp;
        Qp.deg = 4;
        Qp.c[0] = F.add(GF3_12::ONE, F.add(GF3_12::mul(GF3_12::TWO, p1), p0));
        Qp.c[1] = GF3_12::ZERO;
        Qp.c[2] = F.add(p1, p0);
        Qp.c[3] = GF3_12::ZERO;
        Qp.c[4] = p0;
        Qp.trim();
        uint32_t flip_lin[5];
        std::pair<uint32_t, uint32_t> flip_d2[2];
        int flip_nlin = 0, flip_nd2 = 0;
        if (!SmallPoly12::factor_deg5_2smooth(Qp.coeff_inv_frob81(), flip_lin, flip_nlin, flip_d2, flip_nd2))
            return false;
        for (int i = 0; i < flip_nd2; ++i) {
            Poly12 fp({flip_d2[i].second, flip_d2[i].first, GF3_12::ONE});
            if (canonical_key(fp).first == p_key) return false;
        }
        U320 acc = sum_linear_roots_scaled(flip_lin, flip_nlin, m_c_mont);
        for (int i = 0; i < flip_nd2; ++i) {
            U320 fl(0);
            uint32_t dp1 = flip_d2[i].first, dp0 = flip_d2[i].second;
            if (dp1 == GF3_12::ZERO) {
                uint32_t dq0 = GF3_12::frob81(dp0);
                uint32_t diff = F.sub(dq0, GF3_12::TWO);
                fl = (diff == GF3_12::ZERO)
                         ? U320(0)
                         : fast_mul_mont(fast_log_linear(GF3_12::neg(GF3_12::inv(diff))), m_inv81_mont);
            } else {
                Poly12 fp({dp0, dp1, GF3_12::ONE});
                if (!lookup_cache(fp, fl)) {
                    if (!try_deg2_direct(dp1, dp0, fl)) return false;
                    store_cache(fp, fl);
                }
            }
            acc = U320::add_mod(acc, fl, n_mod);
        }
        out_log = fast_mul(acc, U320(81));
        return true;
    }

    // Fallback 2 (q'=27): Lower-Hessenberg GF(27) polynomial-GCD sweep + stack-allocated deg-5 2-smooth factorer!
    bool try_deg2_q27(const Poly12& P, U320& out_log, int depth) const {
        const auto& F = GF3_12::instance();
        const auto& B = SubfieldBases::instance();
        uint32_t q1 = GF3_12::frob81(P.c[1]);
        uint32_t q0 = GF3_12::frob81(P.c[0]);
        SmallPoly12 Q;
        Q.deg = 2; Q.c[0] = q0; Q.c[1] = q1; Q.c[2] = GF3_12::ONE;

        Poly12 H6m = Poly12::mod(H6_poly, Poly12({q0, q1, GF3_12::ONE}));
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

        // Precompute the 5 GF(27) basis matrices Mc = cols[1..7](M(1,0)) and Md[k] = cols[1..7](M(0, e27[k]))
        auto fill_mat8x7 = [&](uint32_t c_val, uint32_t d_val, uint8_t dst[8][7]) {
            uint32_t c27 = GF3_12::frob27(c_val);
            uint32_t d27 = GF3_12::frob27(d_val);
            uint32_t t1_0 = F.add(c_val, GF3_12::mul(d_val, h6_0));
            uint32_t t1_1 = GF3_12::mul(d_val, h6_1);
            uint32_t yt1_0, yt1_1;
            mul_Y_modQ(t1_0, t1_1, yt1_0, yt1_1);
            uint32_t h6t2_0, h6t2_1;
            mul_modQ(h6_0, h6_1, d27, c27, h6t2_0, h6t2_1);

            for (int k = 0; k < 4; ++k) {
                uint32_t ek = B.e27[k];
                uint32_t ek27 = GF3_12::frob27(ek);
                if (k > 0) {
                    uint32_t ca0 = F.sub(GF3_12::mul(ek27, yt1_0), GF3_12::mul(ek, d27));
                    uint32_t ca1 = F.sub(GF3_12::mul(ek27, yt1_1), GF3_12::mul(ek, c27));
                    const auto& a0c = B.to27[ca0];
                    const auto& a1c = B.to27[ca1];
                    for (int j = 0; j < 4; ++j) {
                        dst[j][k - 1] = a0c[j];
                        dst[4 + j][k - 1] = a1c[j];
                    }
                }
                uint32_t cb0 = F.sub(GF3_12::mul(ek27, t1_0), GF3_12::mul(ek, h6t2_0));
                uint32_t cb1 = F.sub(GF3_12::mul(ek27, t1_1), GF3_12::mul(ek, h6t2_1));
                const auto& b0c = B.to27[cb0];
                const auto& b1c = B.to27[cb1];
                for (int j = 0; j < 4; ++j) {
                    dst[j][3 + k] = b0c[j];
                    dst[4 + j][3 + k] = b1c[j];
                }
            }
        };

        uint8_t Mc[8][7], Md[4][8][7];
        fill_mat8x7(GF3_12::ONE, GF3_12::ZERO, Mc);
        for (int k = 0; k < 4; ++k) fill_mat8x7(GF3_12::ZERO, B.e27[k], Md[k]);

        auto eval_lhs27 = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) -> U320 {
            uint32_t roots[28];
            int nr = 0;
            auto add_cube_term = [&](uint32_t u, uint32_t v) {
                if (u == GF3_12::ZERO) return;
                roots[nr++] = GF3_12::neg(GF3_12::cbrt(GF3_12::div(v, u)));
            };
            add_cube_term(c, d);
            for (int ai = 0; ai < 27; ++ai) {
                uint32_t alpha = (ai == 26) ? GF3_12::ZERO : (uint32_t(ai) * GF3_12::STEP_GF27);
                add_cube_term(F.sub(a, GF3_12::mul(alpha, c)), F.sub(b, GF3_12::mul(alpha, d)));
            }
            return sum_linear_roots_scaled(roots, nr, m_c_inv27);
        };

        struct SavedCand {
            U320 lhs_scaled;
            int n_deg2 = 0;
            std::pair<uint32_t, uint32_t> deg2s[2]{};
        };
        std::vector<SavedCand> type1_cands;
        std::vector<SavedCand> type2_cands;

        const PolyKey p_key = canonical_key(P).first;
        static std::atomic<uint64_t> q27_tid{0};
        uint64_t seed = 0x2727272712345678ULL ^
                        (q27_tid.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL);
        const int min_trials = (depth == 0) ? 18000 : 8000;
        const int max_batches = (depth == 0) ? 4500 : 2000; // up to 121,500 / 54,000 distinct d values!
        int n_rank_hits = 0;
        int n_smooth_hits = 0;

        auto on_hit = [&](uint32_t d, uint32_t a, uint32_t b) -> bool {
            uint32_t c = GF3_12::ONE, c27 = GF3_12::ONE;
            uint32_t d27 = GF3_12::frob27(d);
            uint32_t a27 = GF3_12::frob27(a), b27 = GF3_12::frob27(b);
            uint32_t m11 = F.sub(GF3_12::mul(a27, d), GF3_12::mul(b, c27));
            uint32_t m01 = F.sub(GF3_12::mul(b27, d), GF3_12::mul(b, d27));
            uint32_t m10 = F.sub(GF3_12::mul(a27, c), GF3_12::mul(a, c27));
            uint32_t m00 = F.sub(GF3_12::mul(b27, c), GF3_12::mul(a, d27));
            SmallPoly12 R7;
            R7.deg = 7;
            R7.c[0] = F.add(GF3_12::mul(GF3_12::TWO, m01), m00);
            R7.c[1] = F.add(GF3_12::mul(GF3_12::TWO, m11), m10);
            R7.c[2] = GF3_12::ZERO; R7.c[3] = GF3_12::ZERO; R7.c[4] = GF3_12::ZERO; R7.c[5] = GF3_12::ZERO;
            R7.c[6] = m01; R7.c[7] = m11;
            R7.trim();
            if (R7.is_zero()) return false;
            ++n_rank_hits;
            auto [cof, rem] = SmallPoly12::divmod(R7, Q);
            CHAR3_REQUIRE(rem.is_zero(), "try_deg2_q27: Q did not divide R7");
            SmallPoly12 cof_x = cof.coeff_inv_frob81();

            uint32_t lin_roots[5];
            std::pair<uint32_t, uint32_t> deg2s[2];
            int n_lin = 0, n_deg2 = 0;
            if (!SmallPoly12::factor_deg5_2smooth(cof_x, lin_roots, n_lin, deg2s, n_deg2)) return false;
            ++n_smooth_hits;

            for (int i = 0; i < n_deg2; ++i) {
                Poly12 fp({deg2s[i].second, deg2s[i].first, GF3_12::ONE});
                if (canonical_key(fp).first == p_key) return false;
            }

            bool direct_ok = true;
            U320 direct_deg2_log(0);
            for (int i = 0; i < n_deg2; ++i) {
                U320 fl;
                uint32_t dp1 = deg2s[i].first, dp0 = deg2s[i].second;
                if (dp1 == GF3_12::ZERO) {
                    uint32_t dq0 = GF3_12::frob81(dp0);
                    uint32_t diff = F.sub(dq0, GF3_12::TWO);
                    fl = (diff == GF3_12::ZERO)
                             ? U320(0)
                             : fast_mul_mont(fast_log_linear(GF3_12::neg(GF3_12::inv(diff))), m_inv81_mont);
                } else {
                    Poly12 fp({dp0, dp1, GF3_12::ONE});
                    if (!lookup_cache(fp, fl)) {
                        if (!try_deg2_direct(dp1, dp0, fl) && !try_deg2_flip_direct(dp1, dp0, fl)) {
                            direct_ok = false;
                            break;
                        }
                        store_cache(fp, fl);
                    }
                }
                direct_deg2_log = U320::add_mod(direct_deg2_log, fl, n_mod);
            }

            const bool want_save = !direct_ok && depth < 2 &&
                                   ((n_deg2 == 1 && type1_cands.size() < 4) ||
                                    (n_deg2 == 2 && type2_cands.size() < 3));
            if (!direct_ok && !want_save) return false;

            U320 lin_cof_log = sum_linear_roots_scaled(lin_roots, n_lin, m_c_mont);
            U320 lhs_val = U320::sub_mod(eval_lhs27(a, b, c, d), lin_cof_log, n_mod);
            if (direct_ok) {
                out_log = U320::sub_mod(lhs_val, direct_deg2_log, n_mod);
                return true;
            }
            SavedCand cand;
            cand.lhs_scaled = lhs_val;
            cand.n_deg2 = n_deg2;
            for (int i = 0; i < n_deg2; ++i) cand.deg2s[i] = deg2s[i];
            if (n_deg2 == 1) type1_cands.push_back(cand);
            else type2_cands.push_back(cand);
            return false;
        };

        auto should_stop = [&](int trials_done) -> bool {
            // Early-abort structural smooth==0 traps (~1.3% of quadratics; false abort < 0.015%)
            if (n_rank_hits >= 36 && n_smooth_hits == 0) return true;
            return trials_done >= min_trials &&
                   (type1_cands.size() >= 2 ||
                    (trials_done >= 2 * min_trials && (!type1_cands.empty() || !type2_cands.empty())));
        };

        if (Q27FastSearch::run(B, Mc, Md, max_batches, seed, on_hit, should_stop)) return true;

        if (depth < 2) {
            for (const auto& cand : type1_cands) {
                U320 fl;
                Poly12 fp({cand.deg2s[0].second, cand.deg2s[0].first, GF3_12::ONE});
                if (try_log_deg2_recursive(fp, depth + 1, fl)) {
                    out_log = U320::sub_mod(cand.lhs_scaled, fl, n_mod);
                    return true;
                }
            }
            for (const auto& cand : type2_cands) {
                U320 f0, f1;
                Poly12 fp0({cand.deg2s[0].second, cand.deg2s[0].first, GF3_12::ONE});
                Poly12 fp1({cand.deg2s[1].second, cand.deg2s[1].first, GF3_12::ONE});
                if (try_log_deg2_recursive(fp0, depth + 1, f0) &&
                    try_log_deg2_recursive(fp1, depth + 1, f1)) {
                    out_log = U320::sub_mod(cand.lhs_scaled, U320::add_mod(f0, f1, n_mod), n_mod);
                    return true;
                }
            }
        }
        return false;
    }

    bool try_log_deg2_recursive(const Poly12& P_in, int depth, U320& out_log) const {
        Poly12 P = P_in.monic();
        CHAR3_REQUIRE(P.deg() == 2, "try_log_deg2_recursive: expected degree-2 polynomial");
        uint32_t r2[2];
        if (GF3_12::instance().roots_deg2(P.c[1], P.c[0], r2) == 2) {
            out_log = U320::add_mod(fast_log_linear(r2[0]), fast_log_linear(r2[1]), n_mod);
            return true;
        }
        if (P.c[1] == GF3_12::ZERO) {
            uint32_t q0 = GF3_12::frob81(P.c[0]);
            uint32_t diff = GF3_12::instance().sub(q0, GF3_12::TWO);
            out_log = (diff == GF3_12::ZERO)
                          ? U320(0)
                          : fast_mul_mont(fast_log_linear(GF3_12::neg(GF3_12::inv(diff))), m_inv81_mont);
            return true;
        }
        if (lookup_cache(P, out_log)) return true;
        const PolyKey p_key = canonical_key(P).first;
        if (is_active_promote_orbit(p_key)) return false;
        stat_deg2_calls.fetch_add(1, std::memory_order_relaxed);

        // 1. Direct projective 2->1 (q = 81, ~0.23 ms, 52%)
        if (try_deg2_direct(P.c[1], P.c[0], out_log)) {
            stat_deg2_direct.fetch_add(1, std::memory_order_relaxed);
            store_cache(P, out_log);
            return true;
        }

        // 2. Fallback 1 (fast check): Frobenius flip h1(Y)^2 * P(X) == Q'(Y) with direct children
        uint32_t flip_lin[5];
        std::pair<uint32_t, uint32_t> flip_d2[2];
        int flip_nlin = 0, flip_nd2 = 0;
        bool flip_is_2smooth = false;
        {
            const auto& F = GF3_12::instance();
            uint32_t p1 = P.c[1], p0 = P.c[0];
            SmallPoly12 Qp;
            Qp.deg = 4;
            Qp.c[0] = F.add(GF3_12::ONE, F.add(GF3_12::mul(GF3_12::TWO, p1), p0));
            Qp.c[1] = GF3_12::ZERO;
            Qp.c[2] = F.add(p1, p0);
            Qp.c[3] = GF3_12::ZERO;
            Qp.c[4] = p0;
            Qp.trim();
            if (SmallPoly12::factor_deg5_2smooth(Qp.coeff_inv_frob81(), flip_lin, flip_nlin, flip_d2, flip_nd2)) {
                flip_is_2smooth = true;
                for (int i = 0; i < flip_nd2; ++i) {
                    Poly12 fp({flip_d2[i].second, flip_d2[i].first, GF3_12::ONE});
                    if (canonical_key(fp).first == p_key) { flip_is_2smooth = false; break; }
                }
            }
            if (flip_is_2smooth) {
                bool ok_dir = true;
                U320 acc = sum_linear_roots_scaled(flip_lin, flip_nlin, m_c_mont);
                for (int i = 0; i < flip_nd2; ++i) {
                    U320 fl(0);
                    uint32_t dp1 = flip_d2[i].first, dp0 = flip_d2[i].second;
                    if (dp1 == GF3_12::ZERO) {
                        uint32_t dq0 = GF3_12::frob81(dp0);
                        uint32_t diff = F.sub(dq0, GF3_12::TWO);
                        fl = (diff == GF3_12::ZERO)
                                 ? U320(0)
                                 : fast_mul_mont(fast_log_linear(GF3_12::neg(GF3_12::inv(diff))), m_inv81_mont);
                    } else {
                        Poly12 fp({dp0, dp1, GF3_12::ONE});
                        if (!lookup_cache(fp, fl)) {
                            if (!try_deg2_direct(dp1, dp0, fl)) { ok_dir = false; break; }
                            store_cache(fp, fl);
                        }
                    }
                    acc = U320::add_mod(acc, fl, n_mod);
                }
                if (ok_dir) {
                    out_log = fast_mul(acc, U320(81));
                    stat_deg2_flip.fetch_add(1, std::memory_order_relaxed);
                    store_cache(P, out_log);
                    return true;
                }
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
            U320 acc = sum_linear_roots_scaled(flip_lin, flip_nlin, m_c_mont);
            for (int i = 0; i < flip_nd2; ++i) {
                U320 fl(0);
                Poly12 fp({flip_d2[i].second, flip_d2[i].first, GF3_12::ONE});
                if (!try_log_deg2_recursive(fp, depth + 1, fl)) { ok = false; break; }
                acc = U320::add_mod(acc, fl, n_mod);
            }
            if (ok) {
                out_log = fast_mul(acc, U320(81));
                stat_deg2_flip.fetch_add(1, std::memory_order_relaxed);
                store_cache(P, out_log);
                return true;
            }
        }
        return false;
    }

    bool try_deg2_promote(const Poly12& P_in, int max_attempts, U320& out_log) const {
        static std::atomic<uint64_t> prom_tid{0};
        thread_local std::mt19937_64 rng_p(
            0x9182736455667788ULL ^ (prom_tid.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL));
        Poly12 Pm = P_in.monic();
        const PolyKey pm_key = canonical_key(Pm).first;
        if (is_active_promote_orbit(pm_key)) return false;
        ActiveOrbitGuard orbit_guard(pm_key);
        for (int att = 0; att < max_attempts; ++att) {
            uint32_t r = static_cast<uint32_t>(rng_p() % GF3_12::Q);
            Poly12 P3 = Poly12::mul(Pm, Poly12::linear(GF3_12::neg(r)));
            auto l3 = try_log_degD_over12<3>(P3, 1);
            if (!l3) continue;
            out_log = U320::sub_mod(*l3, fast_log_linear(r), n_mod);
            store_cache(Pm, out_log);
            return true;
        }
        return false;
    }

    // Top-level guaranteed degree-2 solver (if rare ~1.3% trap quadratic occurs at top level,
    // promote to deg 3 via P*(X - r) and descend with 100%-good children!)
    U320 log_deg2(const Poly12& P_in) const {
        U320 res;
        if (try_log_deg2_recursive(P_in, 0, res)) return res;
        if (try_deg2_promote(P_in, 16, res)) return res;
        throw std::runtime_error("Char3_97Descent::log_deg2 failed after 16 degree-3 promotion attempts");
    }

    // ========================================================================
    // Fast stack-allocated (3D x 3D) nullspace over GF(81) for D in {3, 4}
    // Forward-only elimination rejects rank >= DIM - 1 (nb <= 1) in < half ops!
    // ========================================================================
    template <int DIM>
    static int nullspace_gf81_fixed(const SubfieldBases& B, uint8_t m[DIM][DIM], uint8_t basis[DIM][DIM]) {
        constexpr uint8_t Z = SubfieldBases::Z81;
        int piv_col[DIM];
        bool is_piv[DIM] = {};
        int r = 0;
        for (int c = 0; c < DIM && r < DIM; ++c) {
            int piv = -1;
            for (int i = r; i < DIM; ++i) {
                if (m[i][c] != Z) { piv = i; break; }
            }
            if (piv < 0) continue;
            if (piv != r) {
                for (int j = c; j < DIM; ++j) std::swap(m[r][j], m[piv][j]);
            }
            uint8_t invp = B.inv81[m[r][c]];
            for (int j = c; j < DIM; ++j) m[r][j] = B.mul81[m[r][j]][invp];
            for (int i = r + 1; i < DIM; ++i) {
                uint8_t f = m[i][c];
                if (f == Z) continue;
                for (int j = c; j < DIM; ++j) {
                    m[i][j] = B.sub81[m[i][j]][B.mul81[f][m[r][j]]];
                }
            }
            piv_col[r] = c;
            is_piv[c] = true;
            ++r;
        }
        const int nb = DIM - r;
        if (nb < 2) return nb;

        // Back-eliminate ONLY on the rare (~1.2%) hits with nb >= 2!
        for (int rr = r - 1; rr >= 0; --rr) {
            int pc = piv_col[rr];
            for (int i = 0; i < rr; ++i) {
                uint8_t f = m[i][pc];
                if (f == Z) continue;
                for (int j = pc; j < DIM; ++j) {
                    m[i][j] = B.sub81[m[i][j]][B.mul81[f][m[rr][j]]];
                }
            }
        }
        int bi = 0;
        for (int c = 0; c < DIM; ++c) {
            if (is_piv[c]) continue;
            for (int j = 0; j < DIM; ++j) basis[bi][j] = Z;
            basis[bi][c] = 0;
            for (int i = 0; i < r; ++i) {
                if (m[i][c] != Z) {
                    basis[bi][piv_col[i]] = B.sub81[Z][m[i][c]];
                }
            }
            ++bi;
        }
        return bi;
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
    //   D = 3 -> <= 2 (G = X^2 + g1*X + g0)
    //   D = 4 -> <= 3 (G = X^2 + g1*X, optional multi-threading)
    // ========================================================================
    template <int D>
    std::optional<U320> try_log_degD_over12(
        const Poly12& P_in, int parallel_threads = 1) const {
        static_assert(D == 3 || D == 4);
        constexpr int M_DEG = D - 1;
        constexpr int DIM = 3 * D;

        Poly12 P = P_in.monic();
        CHAR3_REQUIRE(P.deg() == D, "try_log_degD_over12: polynomial degree mismatch");
        U320 cached;
        if (lookup_cache(P, cached)) return cached;

        Poly12 found_F, found_G, found_cof_x;
        if constexpr (D == 4) {
            if (!find_deg4_relation(P, found_F, found_G, found_cof_x)) return std::nullopt;
        } else {
            stat_deg3_calls.fetch_add(1, std::memory_order_relaxed);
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

            uint32_t yi_modQ[D][D];
            uint32_t hi_modQ[D][D];
            for (int i = 0; i < D; ++i) {
                for (int k = 0; k < D; ++k) yi_modQ[i][k] = GF3_12::ZERO;
                yi_modQ[i][i] = GF3_12::ONE;
                Poly12 hm = Poly12::mod(h1_pows[M_DEG - i], Q);
                for (int k = 0; k < D; ++k) hi_modQ[i][k] = (k <= hm.deg()) ? hm.c[k] : GF3_12::ZERO;
            }

            uint32_t eb_arr[3] = {B.e81[0], B.e81[1], B.e81[2]};
            uint32_t eb81_arr[3] = {
                GF3_12::frob81(B.e81[0]), GF3_12::frob81(B.e81[1]), GF3_12::frob81(B.e81[2])
            };

            SmallPoly12 hi_sm[D];
            for (int i = 0; i <= M_DEG; ++i) {
                hi_sm[i] = SmallPoly12::from_poly12(h1_pows[M_DEG - i]);
            }
            SmallPoly12 Q_sm = SmallPoly12::from_poly12(Q);

            static std::atomic<uint64_t> degD_tid{0};
            thread_local std::mt19937_64 rng(
                0x34343434abcdef01ULL ^ (degD_tid.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL));
            for (int trial = 0; trial < 2000000; ++trial) {
                uint32_t g_param = static_cast<uint32_t>(rng() % GF3_12::Q);
                uint32_t g_param81 = GF3_12::frob81(g_param);
                uint32_t g_param2 = static_cast<uint32_t>(rng() % GF3_12::Q);
                uint32_t g_param2_81 = GF3_12::frob81(g_param2);

                uint32_t tG[D], G81[D] = {g_param81, g_param2_81, GF3_12::ONE};
                for (int k = 0; k < D; ++k) {
                    tG[k] = F.add(hi_modQ[2][k],
                                  F.add(GF3_12::mul(g_param2, hi_modQ[1][k]), GF3_12::mul(g_param, hi_modQ[0][k])));
                }

                uint8_t mat[DIM][DIM];
                for (int i = 0; i < D; ++i) {
                    uint32_t yi_tG[D], hi_G81[D];
                    poly_mul_modQ<D>(yi_modQ[i], tG, q_arr, yi_tG);
                    poly_mul_modQ<D>(hi_modQ[i], G81, q_arr, hi_G81);
                    for (int b = 0; b < 3; ++b) {
                        int col = 3 * i + b;
                        uint32_t eb = eb_arr[b], eb81 = eb81_arr[b];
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

                SmallPoly12 Gp_sm;
                Gp_sm.deg = 2;
                Gp_sm.c[0] = g_param; Gp_sm.c[1] = g_param2; Gp_sm.c[2] = GF3_12::ONE;
                SmallPoly12 Gp_81 = Gp_sm.coeff_frob81();
                SmallPoly12 Gp_tilde = SmallPoly12::zero();
                for (int i = 0; i <= 2; ++i) {
                    if (Gp_sm.c[i] != GF3_12::ZERO) Gp_tilde.add_scaled_inplace(hi_sm[i], Gp_sm.c[i]);
                }

                for (int bi = 0; bi < nb; ++bi) {
                    SmallPoly12 Fp_sm;
                    Fp_sm.deg = D - 1;
                    for (int i = 0; i < D; ++i) {
                        Fp_sm.c[i] = B.from81(basis[bi][3 * i], basis[bi][3 * i + 1], basis[bi][3 * i + 2]);
                    }
                    Fp_sm.trim();
                    SmallPoly12 Fp_tilde = SmallPoly12::zero();
                    for (int i = 0; i <= M_DEG && i <= Fp_sm.deg; ++i) {
                        if (Fp_sm.c[i] != GF3_12::ZERO) Fp_tilde.add_scaled_inplace(hi_sm[i], Fp_sm.c[i]);
                    }
                    SmallPoly12 Rnum = SmallPoly12::sub(
                        SmallPoly12::mul(Fp_sm.coeff_frob81(), Gp_tilde),
                        SmallPoly12::mul(Fp_tilde, Gp_81));
                    if (Rnum.is_zero()) continue;

                    auto [cof, rem] = SmallPoly12::divmod(Rnum, Q_sm);
                    CHAR3_REQUIRE(rem.is_zero(), "try_log_degD_over12: Q did not divide Rnum");

                    SmallPoly12 cof_x = cof.coeff_inv_frob81();
                    uint32_t cof_lin[3];
                    int cof_nlin = 0;
                    std::pair<uint32_t, uint32_t> cof_d2{};
                    SmallPoly12 cof_d3{};
                    bool has_cof_d2 = false, has_cof_d3 = false;
                    SmallPoly12::factor_deg_le3(cof_x, cof_lin, cof_nlin, cof_d2, has_cof_d2, cof_d3, has_cof_d3);
                    if (has_cof_d3) {
                        if (nb == 2) break;
                        continue;
                    }

                    U320 cof_sum = sum_linear_roots_scaled(cof_lin, cof_nlin, m_c_mont);
                    if (has_cof_d2) {
                        U320 fl(0);
                        Poly12 fp({cof_d2.second, cof_d2.first, GF3_12::ONE});
                        if (!try_log_deg2_recursive(fp, 0, fl)) {
                            if (nb == 2) break;
                            continue;
                        }
                        cof_sum = U320::add_mod(cof_sum, fl, n_mod);
                    }

                    uint32_t lhs_lin_roots[164];
                    int n_lhs_lin = 0;
                    std::vector<std::pair<uint32_t, uint32_t>> lhs_d2s;
                    lhs_d2s.reserve(64);
                    auto add_quad = [&](uint32_t c0, uint32_t c1, uint32_t c2) {
                        if (c2 != GF3_12::ZERO) {
                            uint32_t inv2 = (c2 == GF3_12::ONE) ? GF3_12::ONE : GF3_12::inv(c2);
                            uint32_t p1 = GF3_12::mul(c1, inv2);
                            uint32_t p0 = GF3_12::mul(c0, inv2);
                            uint32_t r2[2];
                            if (F.roots_deg2(p1, p0, r2) == 2) {
                                lhs_lin_roots[n_lhs_lin++] = r2[0];
                                lhs_lin_roots[n_lhs_lin++] = r2[1];
                            } else {
                                lhs_d2s.push_back({p1, p0});
                            }
                        } else if (c1 != GF3_12::ZERO) {
                            lhs_lin_roots[n_lhs_lin++] = GF3_12::neg(GF3_12::div(c0, c1));
                        }
                    };
                    uint32_t f0 = (Fp_sm.deg >= 0) ? Fp_sm.c[0] : GF3_12::ZERO;
                    uint32_t f1 = (Fp_sm.deg >= 1) ? Fp_sm.c[1] : GF3_12::ZERO;
                    uint32_t f2 = (Fp_sm.deg >= 2) ? Fp_sm.c[2] : GF3_12::ZERO;
                    add_quad(g_param, g_param2, GF3_12::ONE);
                    for (int ai = 0; ai < 81; ++ai) {
                        uint32_t alpha = (ai == 80) ? GF3_12::ZERO : (uint32_t(ai) * GF3_12::STEP_GF81);
                        uint32_t q0c = F.sub(f0, GF3_12::mul(alpha, g_param));
                        uint32_t q1c = F.sub(f1, GF3_12::mul(alpha, g_param2));
                        uint32_t q2c = F.sub(f2, alpha);
                        add_quad(q0c, q1c, q2c);
                    }

                    U320 lhs_sum = sum_linear_roots_scaled(lhs_lin_roots, n_lhs_lin, m_c_mont);
                    bool all_good = true;
                    if (parallel_threads > 1 && lhs_d2s.size() > 6) {
                        int nt = std::min(std::min(parallel_threads, 256), static_cast<int>(lhs_d2s.size()));
                        std::atomic<size_t> next_idx{0};
                        std::atomic<bool> failed_any{false};
                        std::mutex exc_mtx;
                        std::exception_ptr worker_exc = nullptr;
                        std::vector<U320> partial(nt, U320(0));
                        std::vector<std::thread> workers;
                        workers.reserve(nt);
                        ThreadJoinGuard join_guard{workers, &failed_any};
                        const auto parent_active = active_promote_orbits();
                        for (int t = 0; t < nt; ++t) {
                            workers.emplace_back([&, t]() {
                                ActiveOrbitGuard worker_orbit_guard(parent_active);
                                try {
                                    U320 loc(0);
                                    while (!failed_any.load(std::memory_order_relaxed)) {
                                        size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                                        if (idx >= lhs_d2s.size()) break;
                                        U320 fl(0);
                                        Poly12 fp({lhs_d2s[idx].second, lhs_d2s[idx].first, GF3_12::ONE});
                                        if (!try_log_deg2_recursive(fp, 0, fl)) {
                                            failed_any.store(true, std::memory_order_relaxed);
                                            break;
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
                        if (failed_any.load()) {
                            if (nb == 2) break;
                            continue;
                        }
                        for (const auto& pv : partial) lhs_sum = U320::add_mod(lhs_sum, pv, n_mod);
                    } else {
                        for (const auto& [p1, p0] : lhs_d2s) {
                            U320 fl(0);
                            Poly12 fp({p0, p1, GF3_12::ONE});
                            if (!try_log_deg2_recursive(fp, 0, fl)) { all_good = false; break; }
                            lhs_sum = U320::add_mod(lhs_sum, fl, n_mod);
                        }
                        if (!all_good) {
                            if (nb == 2) break;
                            continue;
                        }
                    }

                    U320 res = U320::sub_mod(fast_mul_mont(lhs_sum, m_inv81_mont), cof_sum, n_mod);
                    store_cache(P, res);
                    return res;
                }
            }
            return std::nullopt;
        }

        // Collect all irreducible factors via stack-allocated deg<=3 factoring!
        //   81 * log(P) == log(G) + sum_{alpha in GF(81)} log(F - alpha*G) - 81 * log(cof_x)
        struct ChildTask {
            Poly12 poly;
            int mult;
            bool is_cof;
        };
        std::vector<ChildTask> tasks;
        tasks.reserve(100);
        U320 lhs_lin_sum(0);
        U320 cof_lin_sum(0);

        auto append_deg_le3 = [&](const Poly12& poly, bool is_cof) {
            if (poly.deg() <= 0) return;
            SmallPoly12 sm = SmallPoly12::from_poly12(poly);
            uint32_t lins[3];
            int nlin = 0;
            std::pair<uint32_t, uint32_t> d2{};
            SmallPoly12 d3{};
            bool has_d2 = false, has_d3 = false;
            SmallPoly12::factor_deg_le3(sm, lins, nlin, d2, has_d2, d3, has_d3);
            for (int i = 0; i < nlin; ++i) {
                U320 fl = fast_log_linear(lins[i]);
                if (is_cof) cof_lin_sum = U320::add_mod(cof_lin_sum, fl, n_mod);
                else lhs_lin_sum = U320::add_mod(lhs_lin_sum, fl, n_mod);
            }
            if (has_d2) tasks.push_back({Poly12({d2.second, d2.first, GF3_12::ONE}), 1, is_cof});
            if (has_d3) tasks.push_back({d3.to_poly12(), 1, is_cof});
        };

        append_deg_le3(found_G, false);
        for (int ai = 0; ai < 81; ++ai) {
            uint32_t alpha = (ai == 80) ? GF3_12::ZERO : (uint32_t(ai) * GF3_12::STEP_GF81);
            append_deg_le3(Poly12::sub(found_F, Poly12::scalar_mul(found_G, alpha)), false);
        }
        for (const auto& [fp, mult] : Poly12::factor_over_subfield(found_cof_x, 12)) {
            if (fp.deg() == 1) {
                U320 fl = log_deg1(fp);
                if (mult > 1) fl = U320::mul_mod(fl, U320(mult), n_mod);
                cof_lin_sum = U320::add_mod(cof_lin_sum, fl, n_mod);
            } else {
                tasks.push_back({fp, mult, true});
            }
        }

        // Schedule deg-3 tasks before deg-2 tasks to minimize parallel tail latency!
        std::stable_partition(tasks.begin(), tasks.end(), [](const ChildTask& t) { return t.poly.deg() == 3; });

        auto solve_child = [&](const Poly12& fp) -> U320 {
            if (fp.deg() == 1) return log_deg1(fp);
            if (fp.deg() == 2) return log_deg2(fp);
            if constexpr (D == 4) {
                if (fp.deg() == 3) return log_degD_over12<3>(fp, 1);
            }
            throw std::runtime_error("Char3_97Descent::solve_child: unexpected child polynomial degree");
        };

        U320 lhs_sum = lhs_lin_sum;
        U320 cof_sum = cof_lin_sum;
        if (parallel_threads > 1 && tasks.size() > 4) {
            int nt = std::min(std::min(parallel_threads, 256), static_cast<int>(tasks.size()));
            std::atomic<size_t> next_idx{0};
            std::atomic<bool> failed_any{false};
            std::mutex exc_mtx;
            std::exception_ptr worker_exc = nullptr;
            std::vector<U320> partial_lhs(nt, U320(0));
            std::vector<U320> partial_cof(nt, U320(0));
            std::vector<std::thread> workers;
            workers.reserve(nt);
            ThreadJoinGuard join_guard{workers, &failed_any};
            for (int t = 0; t < nt; ++t) {
                workers.emplace_back([&, t]() {
                    try {
                        U320 loc_lhs(0), loc_cof(0);
                        while (!failed_any.load(std::memory_order_relaxed)) {
                            size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= tasks.size()) break;
                            U320 fl = solve_child(tasks[idx].poly);
                            if (tasks[idx].mult > 1) {
                                fl = U320::mul_mod(fl, U320(tasks[idx].mult), n_mod);
                            }
                            if (tasks[idx].is_cof) loc_cof = U320::add_mod(loc_cof, fl, n_mod);
                            else loc_lhs = U320::add_mod(loc_lhs, fl, n_mod);
                        }
                        partial_lhs[t] = loc_lhs;
                        partial_cof[t] = loc_cof;
                    } catch (...) {
                        failed_any.store(true, std::memory_order_relaxed);
                        std::lock_guard<std::mutex> lk(exc_mtx);
                        if (!worker_exc) worker_exc = std::current_exception();
                    }
                });
            }
            join_guard.join_all();
            if (worker_exc) std::rethrow_exception(worker_exc);
            for (const auto& pv : partial_lhs) lhs_sum = U320::add_mod(lhs_sum, pv, n_mod);
            for (const auto& pv : partial_cof) cof_sum = U320::add_mod(cof_sum, pv, n_mod);
        } else {
            for (const auto& task : tasks) {
                U320 fl = solve_child(task.poly);
                if (task.mult > 1) fl = U320::mul_mod(fl, U320(task.mult), n_mod);
                if (task.is_cof) cof_sum = U320::add_mod(cof_sum, fl, n_mod);
                else lhs_sum = U320::add_mod(lhs_sum, fl, n_mod);
            }
        }

        U320 res = U320::sub_mod(fast_mul_mont(lhs_sum, m_inv81_mont), cof_sum, n_mod);
        store_cache(P, res);
        return res;
    }

    // Find a 3-smooth degree-4 relation (F, G, cof_x) for monic degree-4 P over GF(3^12)
    bool find_deg4_relation(
        const Poly12& P_in, Poly12& out_F, Poly12& out_G, Poly12& out_cof_x) const {
        constexpr int D = 4;
        constexpr int M_DEG = 3;
        constexpr int DIM = 12;

        Poly12 P = P_in.monic();
        CHAR3_REQUIRE(P.deg() == D, "find_deg4_relation: expected degree-4 polynomial");
        stat_deg4_calls.fetch_add(1, std::memory_order_relaxed);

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

        uint32_t yi_modQ[D][D];
        uint32_t hi_modQ[D][D];
        for (int i = 0; i < D; ++i) {
            for (int k = 0; k < D; ++k) yi_modQ[i][k] = GF3_12::ZERO;
            yi_modQ[i][i] = GF3_12::ONE;
            Poly12 hm = Poly12::mod(h1_pows[M_DEG - i], Q);
            for (int k = 0; k < D; ++k) hi_modQ[i][k] = (k <= hm.deg()) ? hm.c[k] : GF3_12::ZERO;
        }
        uint32_t eb_arr[3] = {B.e81[0], B.e81[1], B.e81[2]};
        uint32_t eb81_arr[3] = {
            GF3_12::frob81(B.e81[0]), GF3_12::frob81(B.e81[1]), GF3_12::frob81(B.e81[2])
        };

        SmallPoly12 hi_sm[D];
        for (int i = 0; i <= M_DEG; ++i) {
            hi_sm[i] = SmallPoly12::from_poly12(h1_pows[M_DEG - i]);
        }
        SmallPoly12 Q_sm = SmallPoly12::from_poly12(Q);

        static std::atomic<uint64_t> deg4_tid{0};
        thread_local std::mt19937_64 rng(
            0x44444444abcdef01ULL ^ (deg4_tid.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL));
        for (int trial = 0; trial < 2000000; ++trial) {
            uint32_t g_param = static_cast<uint32_t>(rng() % GF3_12::Q);
            uint32_t g_param81 = GF3_12::frob81(g_param);
            uint32_t tG[D], G81[D] = {GF3_12::ZERO, g_param81, GF3_12::ONE, GF3_12::ZERO};
            for (int k = 0; k < D; ++k) {
                tG[k] = F.add(hi_modQ[2][k], GF3_12::mul(g_param, hi_modQ[1][k]));
            }
            uint8_t mat[DIM][DIM];
            for (int i = 0; i < D; ++i) {
                uint32_t yi_tG[D], hi_G81[D];
                poly_mul_modQ<D>(yi_modQ[i], tG, q_arr, yi_tG);
                poly_mul_modQ<D>(hi_modQ[i], G81, q_arr, hi_G81);
                for (int b = 0; b < 3; ++b) {
                    int col = 3 * i + b;
                    uint32_t eb = eb_arr[b], eb81 = eb81_arr[b];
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

            SmallPoly12 Gp_sm;
            Gp_sm.deg = 2;
            Gp_sm.c[0] = GF3_12::ZERO; Gp_sm.c[1] = g_param; Gp_sm.c[2] = GF3_12::ONE;
            SmallPoly12 Gp_81 = Gp_sm.coeff_frob81();
            SmallPoly12 Gp_tilde = SmallPoly12::zero();
            Gp_tilde.add_scaled_inplace(hi_sm[2], GF3_12::ONE);
            Gp_tilde.add_scaled_inplace(hi_sm[1], g_param);

            for (int bi = 0; bi < nb; ++bi) {
                SmallPoly12 Fp_sm;
                Fp_sm.deg = D - 1;
                for (int i = 0; i < D; ++i) {
                    Fp_sm.c[i] = B.from81(basis[bi][3 * i], basis[bi][3 * i + 1], basis[bi][3 * i + 2]);
                }
                Fp_sm.trim();
                SmallPoly12 Fp_tilde = SmallPoly12::zero();
                for (int i = 0; i <= M_DEG && i <= Fp_sm.deg; ++i) {
                    if (Fp_sm.c[i] != GF3_12::ZERO) Fp_tilde.add_scaled_inplace(hi_sm[i], Fp_sm.c[i]);
                }
                SmallPoly12 Rnum = SmallPoly12::sub(
                    SmallPoly12::mul(Fp_sm.coeff_frob81(), Gp_tilde),
                    SmallPoly12::mul(Fp_tilde, Gp_81));
                if (Rnum.is_zero()) continue;

                auto [cof, rem] = SmallPoly12::divmod(Rnum, Q_sm);
                CHAR3_REQUIRE(rem.is_zero(), "find_deg4_relation: Q did not divide Rnum");
                SmallPoly12 cof_x_sm = cof.coeff_inv_frob81();
                if (!SmallPoly12::is_deg4_3smooth(cof_x_sm)) {
                    if (nb == 2) break;
                    continue;
                }
                out_F = Fp_sm.to_poly12();
                out_G = Gp_sm.to_poly12();
                out_cof_x = cof_x_sm.to_poly12();
                return true;
            }
        }
        return false;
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
    //   whose degrees lie in A4={1,2,3,4,6,8} or <= 8!
    //   Identity: log(Q) == 27 * log(R_w^(9)(X)) - log(L_w / Q) (mod n)
    // ========================================================================
    enum class TargetMode { TO_A4, TO_8 };

    struct ClassicalSplit {
        Poly6 L_cof;
        Poly6 R_real;
    };

    ClassicalSplit classical_special_q_gf729_mode(
        const Poly6& Q_in, TargetMode mode, int parallel_threads = 1) const {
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
            if (mode == TargetMode::TO_A4) {
                static constexpr std::array<int, 2> A4_CHECK = {6, 8};
                if (!Poly6::fast_smooth_test(p, A4_CHECK)) return false;
            } else {
                static constexpr std::array<int, 4> B8_CHECK = {5, 6, 7, 8};
                if (!Poly6::fast_smooth_test(p, B8_CHECK)) return false;
            }
            auto fac = Poly12::factor_over_subfield(p.to_poly12(), 6);
            for (const auto& [fp, mult] : fac) {
                int df = fp.deg();
                if (mode == TargetMode::TO_A4) {
                    if (!(df <= 4 || df == 6 || df == 8)) return false;
                } else {
                    if (df > 8) return false;
                }
            }
            return true;
        };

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

        const auto& F6 = GF729::instance();
        const bool test_R_first = (D <= 5); // for D=5, deg(R_real)=19 < deg(L_cof)=25 (~2x faster reject!)

        auto build_R_real = [&](const Poly6& a_p, const Poly6& b_p, Poly6& R_real) -> bool {
            Poly6 tw0 = Poly6::add(Poly6::mul(a_p, u0), Poly6::mul(b_p, v0));
            Poly6 tw1 = Poly6::add(Poly6::mul(a_p, u1), Poly6::mul(b_p, v1));
            Poly6 w0 = tw0.coeff_cube();
            Poly6 w1 = tw1.coeff_cube();
            int d = std::max(w0.deg, w1.deg);
            if (d < 0 || d >= MAX_H6_POW) return false;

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
            R_real = Rw.coeff_frob9(); // R_w^(1/81) in GF(3^6)
            return R_real.deg >= 0;
        };

        auto try_ab = [&](const Poly6& a_p, const Poly6& b_p, ClassicalSplit& out) -> bool {
            if (test_R_first) {
                Poly6 R_real;
                if (!build_R_real(a_p, b_p, R_real) || !verify_allowed(R_real)) return false;
                Poly6 L_cof = Poly6::add(Poly6::mul(a_p, u_cof), Poly6::mul(b_p, v_cof));
                if (L_cof.deg < 0 || !verify_allowed(L_cof)) return false;
                out.L_cof = L_cof;
                out.R_real = R_real;
                return true;
            }
            Poly6 L_cof = Poly6::add(Poly6::mul(a_p, u_cof), Poly6::mul(b_p, v_cof));
            if (L_cof.deg < 0 || !verify_allowed(L_cof)) return false;
            Poly6 R_real;
            if (!build_R_real(a_p, b_p, R_real) || !verify_allowed(R_real)) return false;
            out.L_cof = L_cof;
            out.R_real = R_real;
            return true;
        };

        ClassicalSplit split;
        static std::atomic<uint64_t> cq_call_id{0};
        uint64_t base_seed = 0x6666777788889999ULL ^
                             (cq_call_id.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL);

        if (parallel_threads <= 1) {
            for (uint16_t b0 = 0; b0 < GF729::Q; ++b0) {
                if (try_ab(Poly6::constant(GF729::ONE), Poly6::constant(b0), split)) return split;
            }
            std::mt19937_64 rng(base_seed);
            for (int tr = 0; tr < 300000; ++tr) {
                uint16_t a0 = static_cast<uint16_t>(rng() % GF729::Q);
                uint16_t b0 = static_cast<uint16_t>(rng() % GF729::Q);
                Poly6 ap; ap.deg = 1; ap.c[0] = a0; ap.c[1] = GF729::ONE;
                if (try_ab(ap, Poly6::constant(b0), split)) return split;
            }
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

        // Parallel delta = 0 (all 729 b0s) + delta = 1 search across all worker threads!
        std::atomic<bool> found_flag{false};
        std::atomic<uint16_t> next_b0{0};
        std::mutex res_mtx;
        std::exception_ptr worker_exc = nullptr;
        int nt = std::min(parallel_threads, 256);
        int phase1_per_t = (300000 + nt - 1) / nt;
        int phase2_per_t = (2000000 + nt - 1) / nt;

        std::vector<std::thread> workers;
        workers.reserve(nt);
        ThreadJoinGuard join_guard{workers, &found_flag};
        for (int t = 0; t < nt; ++t) {
            workers.emplace_back([&, t]() {
                try {
                    ClassicalSplit loc;
                    while (!found_flag.load(std::memory_order_relaxed)) {
                        uint16_t b0 = next_b0.fetch_add(1, std::memory_order_relaxed);
                        if (b0 >= GF729::Q) break;
                        if (try_ab(Poly6::constant(GF729::ONE), Poly6::constant(b0), loc)) {
                            std::lock_guard<std::mutex> lk(res_mtx);
                            if (!found_flag.exchange(true)) split = loc;
                            return;
                        }
                    }
                    std::mt19937_64 rng(base_seed ^ (uint64_t(t + 1) * 0xbf58476d1ce4e5b9ULL));
                    for (int tr = 0; tr < phase1_per_t && !found_flag.load(std::memory_order_relaxed); ++tr) {
                        uint16_t a0 = static_cast<uint16_t>(rng() % GF729::Q);
                        uint16_t b0 = static_cast<uint16_t>(rng() % GF729::Q);
                        Poly6 ap; ap.deg = 1; ap.c[0] = a0; ap.c[1] = GF729::ONE;
                        if (try_ab(ap, Poly6::constant(b0), loc)) {
                            std::lock_guard<std::mutex> lk(res_mtx);
                            if (!found_flag.exchange(true)) split = loc;
                            return;
                        }
                    }
                    for (int tr = 0; tr < phase2_per_t && !found_flag.load(std::memory_order_relaxed); ++tr) {
                        uint16_t a0 = static_cast<uint16_t>(rng() % GF729::Q);
                        uint16_t b0 = static_cast<uint16_t>(rng() % GF729::Q);
                        uint16_t b1 = static_cast<uint16_t>(rng() % GF729::QM1);
                        Poly6 ap; ap.deg = 1; ap.c[0] = a0; ap.c[1] = GF729::ONE;
                        Poly6 bp; bp.deg = 1; bp.c[0] = b0; bp.c[1] = b1;
                        if (try_ab(ap, bp, loc)) {
                            std::lock_guard<std::mutex> lk(res_mtx);
                            if (!found_flag.exchange(true)) split = loc;
                            return;
                        }
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(res_mtx);
                    if (!worker_exc) worker_exc = std::current_exception();
                    found_flag.store(true, std::memory_order_relaxed);
                }
            });
        }
        join_guard.join_all();
        if (worker_exc) std::rethrow_exception(worker_exc);
        if (!found_flag.load()) {
            throw std::runtime_error("Char3_97Descent::classical_special_q_gf729 exhausted all search trials");
        }
        return split;
    }

    ClassicalSplit classical_special_q_gf729(
        const Poly6& Q_in, bool to_A4 = true, int parallel_threads = 1) const {
        return classical_special_q_gf729_mode(
            Q_in, to_A4 ? TargetMode::TO_A4 : TargetMode::TO_8, parallel_threads);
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
            uint32_t r[2];
            int nr = GF3_12::instance().roots_deg2(P.c[1], P.c[0], r);
            CHAR3_REQUIRE(nr == 2, "log_irred_gf729: degree-2 GF(729) irred failed to split over GF(3^12)");
            U320 v = fast_log_linear(r[0]);
            return U320::add_mod(v, v, n_mod);
        }
        if (d == 3) {
            return log_degD_over12<3>(P, parallel_threads);
        }
        if (d == 4) {
            auto fac = Poly12::factor_over_subfield(P, 12);
            CHAR3_REQUIRE(fac.size() == 2 && fac[0].first.deg() == 2 && fac[0].second == 1,
                          "log_irred_gf729: degree-4 GF(729) irred did not split into 2 deg-2 factors");
            U320 v = log_deg2(fac[0].first);
            return U320::add_mod(v, v, n_mod);
        }
        if (d == 6) {
            auto fac = Poly12::factor_over_subfield(P, 12);
            CHAR3_REQUIRE(fac.size() == 2 && fac[0].first.deg() == 3 && fac[0].second == 1,
                          "log_irred_gf729: degree-6 GF(729) irred did not split into 2 deg-3 factors");
            U320 v = log_degD_over12<3>(fac[0].first, parallel_threads);
            return U320::add_mod(v, v, n_mod);
        }
        if (d == 8) {
            auto fac = Poly12::factor_over_subfield(P, 12);
            CHAR3_REQUIRE(fac.size() == 2 && fac[0].first.deg() == 4 && fac[0].second == 1,
                          "log_irred_gf729: degree-8 GF(729) irred did not split into 2 deg-4 factors");
            U320 v = log_degD_over12<4>(fac[0].first, parallel_threads);
            return U320::add_mod(v, v, n_mod);
        }

        // d <= 7 -> A4={1,2,3,4,6,8} (fast + low variance with Poly-GCD Q27); d >= 9 -> <= 8
        TargetMode mode = (d <= 7) ? TargetMode::TO_A4 : TargetMode::TO_8;
        auto t0 = std::chrono::steady_clock::now();
        ClassicalSplit sp = classical_special_q_gf729_mode(Poly6::from_poly12(P), mode, parallel_threads);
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
                if (mult > 1) fl = fast_mul(fl, U320(mult));
                acc = U320::add_mod(acc, fl, n_mod);
            }
            return acc;
        };

        U320 log_L = eval_poly6_log(sp.L_cof);
        U320 log_R = eval_poly6_log(sp.R_real);
        return U320::sub_mod(fast_mul(log_R, U320(27)), log_L, n_mod);
    }

    // ========================================================================
    // Layer 1 + Batched Layer 2/3 Individual-Log Engine for char3-97
    //   Layer 1: CF split over GF(3^6)[X] (deg <= 48) into ALL {1..12}-smooth factors
    //            with a short cost-scored window (~0.4s max) to pick cheap trees!
    //   Layer 2: Wave-parallel Classical Special-Q expansion (deg 5, 7 -> A4, deg 9..12 -> <= 8)
    //   Layer 3: Galois-deduplicated batched Phase B1 (deg 4) + Phase B2 (deg 3 + deg 2)
    //            in a single zero-barrier dynamic work queue across all CPU cores!
    // ========================================================================
    U320 individual_log(const Poly12& z_in, int nthreads = 0, bool verbose = true) const {
        if (nthreads <= 0) {
            nthreads = static_cast<int>(std::thread::hardware_concurrency());
            if (nthreads < 1) nthreads = 1;
            if (nthreads > 64) nthreads = 64;
        } else if (nthreads > 256) {
            nthreads = 256;
        }
        Poly6 z0 = Poly6::from_poly12(Poly12::mod(z_in, rep.I_poly));
        CHAR3_REQUIRE(z0.deg >= 0, "Char3_97Descent::individual_log: zero input element");
        if (z0.deg == 0) return U320(0);

        std::vector<uint16_t> lin_roots;
        std::vector<U320> lin_logs;
        for (uint16_t g6 = 0; g6 < GF729::QM1 && lin_roots.size() < 64; ++g6) {
            uint32_t g12 = GF729::to12(g6);
            if (rep.orbit_id[g12] < 0) continue;
            lin_roots.push_back(g6);
            lin_logs.push_back(fast_log_linear(g12));
        }

        // Allow ALL degrees {1..12} (divisors of {7, 8, 9, 10, 11, 12} cover every degree 1..12!)
        auto score_layer1_poly = [&](const Poly6& f, int& out_cost,
                                     std::vector<std::pair<Poly12, int>>& out_fac) -> bool {
            static constexpr std::array<int, 6> L1_CHECK = {7, 8, 9, 10, 11, 12};
            if (!Poly6::fast_smooth_test(f, L1_CHECK)) return false;
            auto fac = Poly12::factor_over_subfield(f.to_poly12(), 6);
            static constexpr int DEG_COST[13] = {0, 0, 0, 2, 1, 55, 2, 130, 40, 280, 320, 350, 400};
            int cost = 0;
            for (const auto& [fp, mult] : fac) {
                int df = fp.deg();
                if (df > 12) return false;
                cost += DEG_COST[df];
            }
            out_cost = cost;
            out_fac = std::move(fac);
            return true;
        };

        auto t_l1 = std::chrono::steady_clock::now();
        std::atomic<bool> stop_flag{false};
        std::atomic<int64_t> first_hit_ms{0};
        std::atomic<uint64_t> total_trials{0};
        std::mutex res_mtx;
        std::exception_ptr worker_exc = nullptr;
        Poly6 win_r, win_t;
        std::vector<std::pair<Poly12, int>> win_fac_r, win_fac_t;
        U320 win_shift_log(0);
        int best_cost = 1 << 30;
        constexpr int FAST_ACCEPT_COST = 450;
        constexpr int64_t WINDOW_MS = 350;

        auto worker = [&](int tid) {
            try {
                std::mt19937_64 rng(0x1a2b3c4d5e6f7081ULL ^ (uint64_t(tid) * 0x9e3779b97f4a7c15ULL));
                Poly6 cur = z0;
                U320 cur_log(0);
                for (int k = 0; k < 40; ++k) {
                    size_t idx = rng() % lin_roots.size();
                    Poly6 lin; lin.deg = 1; lin.c[0] = GF729::neg(lin_roots[idx]); lin.c[1] = GF729::ONE;
                    cur = Poly6::mulmod(cur, lin, I6);
                    cur_log = U320::add_mod(cur_log, lin_logs[idx], n_mod);
                }

                size_t step_idx = tid % lin_roots.size();
                uint16_t step_neg_r = GF729::neg(lin_roots[step_idx]);
                U320 step_log = lin_logs[step_idx];
                const auto& F6 = GF729::instance();
                uint64_t local_iter = 0;

                while (!stop_flag.load(std::memory_order_relaxed)) {
                    if ((++local_iter & 63u) == 0) {
                        int64_t fh = first_hit_ms.load(std::memory_order_relaxed);
                        if (fh > 0) {
                            int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t_l1).count();
                            if (now_ms - fh >= WINDOW_MS) {
                                stop_flag.store(true, std::memory_order_relaxed);
                                break;
                            }
                        }
                    }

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

                    // Lazy half-XGCD: track only remainder r1 during search; replay t1 only on smooth r1 hits!
                    Poly6 r0 = I6, r1 = cur;
                    while (r1.deg > 48) {
                        r0 = Poly6::mod(r0, r1);
                        std::swap(r0, r1);
                    }
                    int cr = 0, ct = 0;
                    std::vector<std::pair<Poly12, int>> fac_r_cand, fac_t_cand;
                    if (r1.deg > 0 && score_layer1_poly(r1, cr, fac_r_cand)) {
                        Poly6 rr0 = I6, rr1 = cur;
                        Poly6 t0 = Poly6::zero(), t1 = Poly6::constant(GF729::ONE);
                        while (rr1.deg > 48) {
                            auto [q, rr2] = Poly6::divmod(rr0, rr1);
                            Poly6 t2 = Poly6::sub(t0, Poly6::mul(q, t1));
                            rr0 = rr1; rr1 = rr2;
                            t0 = t1; t1 = t2;
                        }
                        if (t1.deg >= 0 && score_layer1_poly(t1, ct, fac_t_cand)) {
                            int tot_cost = cr + ct;
                            int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t_l1).count();
                            if (now_ms <= 0) now_ms = 1;
                            std::lock_guard<std::mutex> lk(res_mtx);
                            if (first_hit_ms.load(std::memory_order_relaxed) == 0) {
                                first_hit_ms.store(now_ms, std::memory_order_relaxed);
                            }
                            if (tot_cost < best_cost) {
                                best_cost = tot_cost;
                                win_r = r1;
                                win_t = t1;
                                win_fac_r = std::move(fac_r_cand);
                                win_fac_t = std::move(fac_t_cand);
                                win_shift_log = cur_log;
                            }
                            if (best_cost <= FAST_ACCEPT_COST) {
                                stop_flag.store(true, std::memory_order_relaxed);
                                break;
                            }
                        }
                    }
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(res_mtx);
                if (!worker_exc) worker_exc = std::current_exception();
                stop_flag.store(true, std::memory_order_relaxed);
            }
        };

        std::vector<std::thread> threads;
        threads.reserve(nthreads);
        ThreadJoinGuard join_guard{threads, &stop_flag};
        for (int t = 0; t < nthreads; ++t) threads.emplace_back(worker, t);
        join_guard.join_all();
        if (worker_exc) std::rethrow_exception(worker_exc);
        CHAR3_REQUIRE(best_cost < (1 << 30), "Char3_97Descent::individual_log: Layer 1 failed to find split");

        double l1_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_l1).count();
        const auto& fac_r = win_fac_r;
        const auto& fac_t = win_fac_t;

        if (verbose) {
            std::printf("  [Layer 1] CF split found in %.2fs (%llu trials, %d threads, cost=%d): deg(r)=%d, deg(t)=%d\n",
                        l1_sec, static_cast<unsigned long long>(total_trials.load()),
                        nthreads, best_cost, win_r.deg, win_t.deg);
            std::printf("    r factor degs:");
            for (const auto& [fp, m] : fac_r) std::printf(" %d(x%d)", fp.deg(), m);
            std::printf("\n    t factor degs:");
            for (const auto& [fp, m] : fac_t) std::printf(" %d(x%d)", fp.deg(), m);
            std::printf("\n");
            std::fflush(stdout);
        }

        // ====================================================================
        // Phase A: Wave-Parallel Layer 2 Tree Expansion -> Galois-deduped leaves!
        // ====================================================================
        auto t_l23 = std::chrono::steady_clock::now();
        U320 total_log(0);
        std::unordered_map<PolyKey, U320, PolyKeyHash> deg2_map, deg3_map, deg4_map;

        auto add_weighted_poly = [&](std::unordered_map<PolyKey, U320, PolyKeyHash>& mp,
                                     const Poly12& P_raw, const U320& w) {
            if (w.is_zero()) return;
            Poly12 P = P_raw.monic();
            auto [key, j] = canonical_key(P);
            U320 adj_w = scale_frob_log(w, -j);
            auto it = mp.find(key);
            if (it == mp.end()) mp.emplace(key, adj_w);
            else it->second = U320::add_mod(it->second, adj_w, n_mod);
        };

        struct CqNode {
            Poly6 poly;
            U320 weight;
        };
        std::vector<CqNode> cq_queue;

        auto ingest_gf729_factor = [&](const Poly12& P_in, const U320& w) {
            if (w.is_zero()) return;
            Poly12 P = P_in.monic();
            int d = P.deg();
            if (d <= 0) return;
            if (d == 1) {
                total_log = U320::add_mod(total_log, fast_mul(w, log_deg1(P)), n_mod);
            } else if (d == 2) {
                uint32_t r[2];
                int nr = GF3_12::instance().roots_deg2(P.c[1], P.c[0], r);
                CHAR3_REQUIRE(nr == 2, "individual_log: deg-2 GF(729) irred failed to split");
                U320 w2 = U320::add_mod(w, w, n_mod);
                total_log = U320::add_mod(total_log, fast_mul(w2, fast_log_linear(r[0])), n_mod);
            } else if (d == 3) {
                add_weighted_poly(deg3_map, P, w);
            } else if (d == 4) {
                auto fac = Poly12::factor_over_subfield(P, 12);
                CHAR3_REQUIRE(fac.size() == 2 && fac[0].first.deg() == 2 && fac[0].second == 1,
                              "individual_log: deg-4 GF(729) irred did not split into 2 deg-2");
                add_weighted_poly(deg2_map, fac[0].first, U320::add_mod(w, w, n_mod));
            } else if (d == 6) {
                auto fac = Poly12::factor_over_subfield(P, 12);
                CHAR3_REQUIRE(fac.size() == 2 && fac[0].first.deg() == 3 && fac[0].second == 1,
                              "individual_log: deg-6 GF(729) irred did not split into 2 deg-3");
                add_weighted_poly(deg3_map, fac[0].first, U320::add_mod(w, w, n_mod));
            } else if (d == 8) {
                auto fac = Poly12::factor_over_subfield(P, 12);
                CHAR3_REQUIRE(fac.size() == 2 && fac[0].first.deg() == 4 && fac[0].second == 1,
                              "individual_log: deg-8 GF(729) irred did not split into 2 deg-4");
                add_weighted_poly(deg4_map, fac[0].first, U320::add_mod(w, w, n_mod));
            } else {
                cq_queue.push_back({Poly6::from_poly12(P), w});
            }
        };

        for (const auto& [fp, mult] : fac_r) ingest_gf729_factor(fp, U320(static_cast<uint64_t>(mult)));
        for (const auto& [fp, mult] : fac_t) {
            ingest_gf729_factor(fp, U320::sub_mod(U320(0), U320(static_cast<uint64_t>(mult)), n_mod));
        }

        auto cq_mode_for = [](int d) {
            return (d <= 7) ? TargetMode::TO_A4 : TargetMode::TO_8;
        };

        auto ingest_split = [&](const ClassicalSplit& sp, const U320& w) {
            U320 w_R = fast_mul(w, U320(27));
            U320 w_L = w.is_zero() ? U320(0) : U320::sub(n_mod, w);
            for (const auto& [fp, mult] : Poly12::factor_over_subfield(sp.L_cof.to_poly12(), 6)) {
                U320 wm = (mult == 1) ? w_L : fast_mul(w_L, U320(static_cast<uint64_t>(mult)));
                ingest_gf729_factor(fp, wm);
            }
            for (const auto& [fp, mult] : Poly12::factor_over_subfield(sp.R_real.to_poly12(), 6)) {
                U320 wm = (mult == 1) ? w_R : fast_mul(w_R, U320(static_cast<uint64_t>(mult)));
                ingest_gf729_factor(fp, wm);
            }
        };

        int cq_count = 0;
        while (!cq_queue.empty()) {
            // Separate heavy nodes (deg >= 11) which cooperate across all threads from small wave nodes
            std::vector<CqNode> heavy, batch;
            for (auto& node : cq_queue) {
                if (node.poly.deg >= 11) heavy.push_back(std::move(node));
                else batch.push_back(std::move(node));
            }
            cq_queue.clear();

            for (const auto& node : heavy) {
                auto sp = classical_special_q_gf729_mode(node.poly, cq_mode_for(node.poly.deg), nthreads);
                ++cq_count;
                ingest_split(sp, node.weight);
            }
            if (!heavy.empty()) {
                // Keep batch items in queue for next wave
                for (auto& b : batch) cq_queue.push_back(std::move(b));
                continue;
            }
            if (batch.size() <= 4 || nthreads <= 1) {
                for (const auto& node : batch) {
                    auto sp = classical_special_q_gf729_mode(node.poly, cq_mode_for(node.poly.deg), nthreads);
                    ++cq_count;
                    ingest_split(sp, node.weight);
                }
            } else {
                // Sort descending by degree (heaviest ClassQ nodes first to avoid E-core tail latency)
                std::sort(batch.begin(), batch.end(),
                          [](const CqNode& a, const CqNode& b) { return a.poly.deg > b.poly.deg; });
                // Parallel wave: expand all small ClassQ nodes simultaneously across nthreads!
                std::vector<ClassicalSplit> splits(batch.size());
                std::atomic<size_t> next_idx{0};
                std::atomic<bool> failed_any{false};
                std::mutex exc_mtx;
                std::exception_ptr w_exc = nullptr;
                int nt = std::min(nthreads, static_cast<int>(batch.size()));
                std::vector<std::thread> ws;
                ws.reserve(nt);
                ThreadJoinGuard jg{ws, &failed_any};
                for (int t = 0; t < nt; ++t) {
                    ws.emplace_back([&]() {
                        try {
                            while (!failed_any.load(std::memory_order_relaxed)) {
                                size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                                if (idx >= batch.size()) break;
                                splits[idx] = classical_special_q_gf729_mode(
                                    batch[idx].poly, cq_mode_for(batch[idx].poly.deg), 1);
                            }
                        } catch (...) {
                            failed_any.store(true, std::memory_order_relaxed);
                            std::lock_guard<std::mutex> lk(exc_mtx);
                            if (!w_exc) w_exc = std::current_exception();
                        }
                    });
                }
                jg.join_all();
                if (w_exc) std::rethrow_exception(w_exc);
                cq_count += static_cast<int>(batch.size());
                for (size_t i = 0; i < batch.size(); ++i) ingest_split(splits[i], batch[i].weight);
            }
        }
        double l2_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_l23).count();

        // ====================================================================
        // Phase B1: Parallel Batch Expansion of ALL unique deg-4 leaves!
        // ====================================================================
        std::vector<std::pair<Poly12, U320>> deg4_list;
        deg4_list.reserve(deg4_map.size());
        for (const auto& [key, w] : deg4_map) {
            if (w.is_zero()) continue;
            Poly12 P;
            P.c.assign(key.c.begin(), key.c.begin() + 5);
            P.trim();
            U320 cached;
            if (lookup_cache(P, cached)) {
                total_log = U320::add_mod(total_log, fast_mul(w, cached), n_mod);
            } else {
                deg4_list.push_back({std::move(P), w});
            }
        }

        if (!deg4_list.empty()) {
            struct B1Out {
                U320 lin_log{0};
                std::vector<std::pair<Poly12, U320>> d2s;
                std::vector<std::pair<Poly12, U320>> d3s;
            };
            int nt = std::min(nthreads, static_cast<int>(deg4_list.size()));
            std::vector<B1Out> per_t(nt);
            std::atomic<size_t> next_idx{0};
            std::atomic<bool> failed_any{false};
            std::mutex exc_mtx;
            std::exception_ptr w_exc = nullptr;
            std::vector<std::thread> ws;
            ws.reserve(nt);
            ThreadJoinGuard jg{ws, &failed_any};
            for (int t = 0; t < nt; ++t) {
                ws.emplace_back([&, t]() {
                    try {
                        auto& out = per_t[t];
                        while (!failed_any.load(std::memory_order_relaxed)) {
                            size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= deg4_list.size()) break;
                            const Poly12& P4 = deg4_list[idx].first;
                            const U320& W = deg4_list[idx].second;
                            Poly12 Fp, Gp, cof_x;
                            if (!find_deg4_relation(P4, Fp, Gp, cof_x)) {
                                throw std::runtime_error("Char3_97Descent: find_deg4_relation exhausted trials");
                            }
                            U320 W_lhs = fast_mul_mont(W, m_inv81_mont);
                            U320 W_cof = U320::sub(n_mod, W);

                            uint32_t lhs_lins[256];
                            int n_lhs_lin = 0;
                            auto process_lhs = [&](const Poly12& poly) {
                                if (poly.deg() <= 0) return;
                                SmallPoly12 sm = SmallPoly12::from_poly12(poly);
                                uint32_t lins[3];
                                int nlin = 0;
                                std::pair<uint32_t, uint32_t> d2{};
                                SmallPoly12 d3{};
                                bool has_d2 = false, has_d3 = false;
                                SmallPoly12::factor_deg_le3(sm, lins, nlin, d2, has_d2, d3, has_d3);
                                for (int i = 0; i < nlin; ++i) lhs_lins[n_lhs_lin++] = lins[i];
                                if (has_d2) out.d2s.push_back({Poly12({d2.second, d2.first, GF3_12::ONE}), W_lhs});
                                if (has_d3) out.d3s.push_back({d3.to_poly12(), W_lhs});
                            };
                            process_lhs(Gp);
                            for (int ai = 0; ai < 81; ++ai) {
                                uint32_t alpha = (ai == 80) ? GF3_12::ZERO : (uint32_t(ai) * GF3_12::STEP_GF81);
                                process_lhs(Poly12::sub(Fp, Poly12::scalar_mul(Gp, alpha)));
                            }
                            U320 lhs_lin_sum = sum_linear_roots_scaled(lhs_lins, n_lhs_lin, m_c_mont);
                            out.lin_log = U320::add_mod(out.lin_log, fast_mul(W_lhs, lhs_lin_sum), n_mod);

                            uint32_t cof_lins[8];
                            int n_cof_lin = 0;
                            for (const auto& [fp, mult] : Poly12::factor_over_subfield(cof_x, 12)) {
                                if (fp.deg() == 1) {
                                    uint32_t r = GF3_12::neg(fp.monic().c[0]);
                                    for (int m = 0; m < mult; ++m) cof_lins[n_cof_lin++] = r;
                                } else {
                                    U320 wm = (mult == 1) ? W_cof : fast_mul(W_cof, U320(static_cast<uint64_t>(mult)));
                                    if (fp.deg() == 2) out.d2s.push_back({fp, wm});
                                    else out.d3s.push_back({fp, wm});
                                }
                            }
                            if (n_cof_lin > 0) {
                                U320 cof_lin_sum = sum_linear_roots_scaled(cof_lins, n_cof_lin, m_c_mont);
                                out.lin_log = U320::add_mod(out.lin_log, fast_mul(W_cof, cof_lin_sum), n_mod);
                            }
                        }
                    } catch (...) {
                        failed_any.store(true, std::memory_order_relaxed);
                        std::lock_guard<std::mutex> lk(exc_mtx);
                        if (!w_exc) w_exc = std::current_exception();
                    }
                });
            }
            jg.join_all();
            if (w_exc) std::rethrow_exception(w_exc);
            for (const auto& out : per_t) {
                total_log = U320::add_mod(total_log, out.lin_log, n_mod);
                for (const auto& [fp, w] : out.d2s) add_weighted_poly(deg2_map, fp, w);
                for (const auto& [fp, w] : out.d3s) add_weighted_poly(deg3_map, fp, w);
            }
        }

        // ====================================================================
        // Phase B2: Single Zero-Barrier Dynamic Queue for ALL deg-3 + deg-2 leaves!
        // ====================================================================
        struct LeafJob {
            Poly12 poly;
            U320 weight;
            int deg;
        };
        std::vector<LeafJob> jobs;
        jobs.reserve(deg3_map.size() + deg2_map.size());
        for (const auto& [key, w] : deg3_map) {
            if (w.is_zero()) continue;
            Poly12 P;
            P.c.assign(key.c.begin(), key.c.begin() + 4);
            P.trim();
            jobs.push_back({std::move(P), w, 3});
        }
        for (const auto& [key, w] : deg2_map) {
            if (w.is_zero()) continue;
            Poly12 P;
            P.c.assign(key.c.begin(), key.c.begin() + 3);
            P.trim();
            jobs.push_back({std::move(P), w, 2});
        }

        if (!jobs.empty()) {
            int nt = std::min(nthreads, static_cast<int>(jobs.size()));
            if (nt <= 1) {
                for (const auto& job : jobs) {
                    U320 fl = (job.deg == 3) ? log_degD_over12<3>(job.poly, 1) : log_deg2(job.poly);
                    total_log = U320::add_mod(total_log, fast_mul(job.weight, fl), n_mod);
                }
            } else {
                std::atomic<size_t> next_idx{0};
                std::atomic<bool> failed_any{false};
                std::mutex exc_mtx;
                std::exception_ptr w_exc = nullptr;
                std::vector<U320> partial(nt, U320(0));
                std::vector<std::thread> ws;
                ws.reserve(nt);
                ThreadJoinGuard jg{ws, &failed_any};
                for (int t = 0; t < nt; ++t) {
                    ws.emplace_back([&, t]() {
                        try {
                            U320 loc(0);
                            while (!failed_any.load(std::memory_order_relaxed)) {
                                size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                                if (idx >= jobs.size()) break;
                                const auto& job = jobs[idx];
                                U320 fl = (job.deg == 3) ? log_degD_over12<3>(job.poly, 1) : log_deg2(job.poly);
                                loc = U320::add_mod(loc, fast_mul(job.weight, fl), n_mod);
                            }
                            partial[t] = loc;
                        } catch (...) {
                            failed_any.store(true, std::memory_order_relaxed);
                            std::lock_guard<std::mutex> lk(exc_mtx);
                            if (!w_exc) w_exc = std::current_exception();
                        }
                    });
                }
                jg.join_all();
                if (w_exc) std::rethrow_exception(w_exc);
                for (const auto& pv : partial) total_log = U320::add_mod(total_log, pv, n_mod);
            }
        }

        U320 log_z = U320::sub_mod(total_log, win_shift_log, n_mod);

        if (verbose) {
            double l23_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_l23).count();
            std::printf("  [Layer 2+3] Completed descent in %.2fs (L2=%.2fs/%d ClassQ, L3=%.2fs: deg4=%zu, deg3=%zu, deg2=%llu [dir=%llu, flip=%llu, q27=%llu], cache_hits=%llu)\n",
                        l23_sec, l2_sec, cq_count, l23_sec - l2_sec,
                        deg4_list.size(), deg3_map.size(),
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
