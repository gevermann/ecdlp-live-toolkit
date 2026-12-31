#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace char3 {

// ============================================================================
// GF(3^12) = GF(3)[v] / (v^12 + v^5 + v + 2) in Zech-logarithm representation
//   - Non-zero element x = v^k is represented by k in [0, 531439]
//   - Zero is represented by ZERO = 531440
//   - ONE = 0, TWO (-1) = 265720
//   - Subfields (zero-cost divisibility check):
//       GF(3)    : multiples of 265720 (0, 265720, ZERO)
//       GF(3^2)  : multiples of  66430
//       GF(3^3)  : multiples of  20440
//       GF(3^4)  : multiples of   6643   (q = 81)
//       GF(3^6)  : multiples of    730   (q0 = 729)
// ============================================================================
struct GF3_12 {
    static constexpr uint32_t Q = 531441;
    static constexpr uint32_t QM1 = 531440;
    static constexpr uint32_t ZERO = 531440;
    static constexpr uint32_t ONE = 0;
    static constexpr uint32_t TWO = 265720; // -1 = v^((3^12 - 1)/2)

    static constexpr uint32_t STEP_GF3 = 265720;
    static constexpr uint32_t STEP_GF9 = 66430;
    static constexpr uint32_t STEP_GF27 = 20440;
    static constexpr uint32_t STEP_GF81 = 6643;
    static constexpr uint32_t STEP_GF729 = 730;

    std::vector<uint32_t> zech;     // zech[d] = log(1 + v^d), zech[TWO] = ZERO
    std::vector<uint32_t> as_root;  // as_root[a] = root z of z^3 - z = a, or ZERO if Tr(a) != 0
    std::vector<uint32_t> exp_poly; // exp_poly[k] = packed base-3 polynomial rep of v^k (0..531440)
    std::vector<uint32_t> log_poly; // log_poly[p] = k where v^k == p (log_poly[0] = ZERO)

    static const GF3_12& instance() {
        static const GF3_12 inst;
        return inst;
    }

    static inline uint32_t from_gf3(int c) {
        c = ((c % 3) + 3) % 3;
        if (c == 0) return ZERO;
        if (c == 1) return ONE;
        return TWO;
    }

    static inline int to_gf3(uint32_t a) {
        if (a == ZERO) return 0;
        if (a == ONE) return 1;
        if (a == TWO) return 2;
        return -1;
    }

    static inline bool is_in_gf3(uint32_t a) { return a == ZERO || a == ONE || a == TWO; }
    static inline bool is_in_gf9(uint32_t a) { return a == ZERO || (a % STEP_GF9 == 0); }
    static inline bool is_in_gf27(uint32_t a) { return a == ZERO || (a % STEP_GF27 == 0); }
    static inline bool is_in_gf81(uint32_t a) { return a == ZERO || (a % STEP_GF81 == 0); }
    static inline bool is_in_gf729(uint32_t a) { return a == ZERO || (a % STEP_GF729 == 0); }

    static inline uint32_t neg(uint32_t a) {
        if (a == ZERO) return ZERO;
        return (a >= TWO) ? (a - TWO) : (a + TWO);
    }

    static inline uint32_t mul(uint32_t a, uint32_t b) {
        if (a == ZERO || b == ZERO) return ZERO;
        uint32_t s = a + b;
        return (s >= QM1) ? (s - QM1) : s;
    }

    static inline uint32_t inv(uint32_t a) {
        assert(a != ZERO);
        return (a == 0) ? 0 : (QM1 - a);
    }

    static inline uint32_t div(uint32_t a, uint32_t b) {
        assert(b != ZERO);
        if (a == ZERO) return ZERO;
        return (a >= b) ? (a - b) : (a + QM1 - b);
    }

    static inline uint32_t sqr(uint32_t a) {
        if (a == ZERO) return ZERO;
        uint32_t s = a + a;
        return (s >= QM1) ? (s - QM1) : s;
    }

    // Exact division-free reduction mod QM1 = 531440 for s < 2^44 (exact up to 38,984,293,508,159):
    // ceil(2^64 / 531440) = 34710868722170; QM1 * INV_QM1_CEIL - 2^64 = 473,184 < 2^19.
    static constexpr uint64_t INV_QM1_CEIL = 34710868722170ULL;
    static inline uint32_t mod_qm1_fast(uint64_t s) {
        uint64_t q = static_cast<uint64_t>((static_cast<unsigned __int128>(s) * INV_QM1_CEIL) >> 64);
        return static_cast<uint32_t>(s - q * QM1);
    }

    static inline uint32_t cube(uint32_t a) {
        if (a == ZERO) return ZERO;
        uint32_t s = a + a + a;
        if (s >= QM1) s -= QM1;
        if (s >= QM1) s -= QM1;
        return s;
    }

    static inline uint32_t pow(uint32_t a, uint64_t e) {
        if (e == 0) return ONE;
        if (a == ZERO) return ZERO;
        return static_cast<uint32_t>((uint64_t(a) * (e % QM1)) % QM1);
    }

    // Frobenius maps a^(3^k)
    static inline uint32_t frob3(uint32_t a) { return cube(a); }
    static inline uint32_t frob9(uint32_t a) {
        if (a == ZERO) return ZERO;
        return mod_qm1_fast(uint64_t(a) * 9u);
    }
    static inline uint32_t frob27(uint32_t a) {
        if (a == ZERO) return ZERO;
        return mod_qm1_fast(uint64_t(a) * 27u);
    }
    static inline uint32_t frob81(uint32_t a) {
        if (a == ZERO) return ZERO;
        return mod_qm1_fast(uint64_t(a) * 81u);
    }
    static inline uint32_t frob729(uint32_t a) {
        if (a == ZERO) return ZERO;
        return mod_qm1_fast(uint64_t(a) * 729u);
    }
    // Inverse of frob81: a^(81^2) = a^(6561) since (81)^3 = 3^12 = 1 on GF(3^12)*
    static inline uint32_t inv_frob81(uint32_t a) {
        if (a == ZERO) return ZERO;
        return mod_qm1_fast(uint64_t(a) * 6561u);
    }
    // Cube root: a^(3^11) = a^177147
    static inline uint32_t cbrt(uint32_t a) {
        if (a == ZERO) return ZERO;
        return mod_qm1_fast(uint64_t(a) * 177147u);
    }

    inline uint32_t add(uint32_t a, uint32_t b) const {
        if (a == ZERO) return b;
        if (b == ZERO) return a;
        uint32_t d = (b >= a) ? (b - a) : (b + QM1 - a);
        if (d == TWO) return ZERO;
        uint32_t z = zech[d];
        uint32_t s = a + z;
        return (s >= QM1) ? (s - QM1) : s;
    }

    inline uint32_t sub(uint32_t a, uint32_t b) const {
        return add(a, neg(b));
    }

    // Fast quadratic root finder: y^2 + b*y + c = 0 over GF(3^12)
    // Returns 0 or 2 (possibly equal) roots.
    inline int roots_deg2(uint32_t b, uint32_t c, uint32_t out[2]) const {
        // (y - b)^2 = b^2 - c  (since 2 = -1 mod 3)
        uint32_t disc = sub(sqr(b), c);
        if (disc == ZERO) {
            out[0] = out[1] = b;
            return 2;
        }
        if (disc & 1u) return 0; // non-square
        uint32_t s = disc >> 1;
        out[0] = add(b, s);
        out[1] = sub(b, s);
        return 2;
    }

    // Fast Artin-Schreier cubic root finder: monic y^3 + c2*y^2 + c1*y + c0 = 0 over GF(3^12)
    // Returns 3 if splits completely (with multiplicity) over GF(3^12), else 0.
    inline int roots_deg3(uint32_t c2, uint32_t c1, uint32_t c0, uint32_t out[3]) const {
        if (c2 == ZERO) {
            // y^3 + c1*y + c0 = 0
            if (c1 == ZERO) {
                uint32_t r = cbrt(neg(c0));
                out[0] = out[1] = out[2] = r;
                return 3;
            }
            uint32_t neg_c1 = neg(c1);
            if (neg_c1 & 1u) return 0; // -c1 must be a square s^2
            uint32_t s = neg_c1 >> 1;
            // y = s*z => s^3 (z^3 - z) + c0 = 0 => z^3 - z = -c0 / s^3
            uint32_t s3 = cube(s);
            uint32_t alpha = div(neg(c0), s3);
            uint32_t z0 = as_root[alpha];
            if (z0 == ZERO && alpha != ZERO) return 0; // Tr(alpha) != 0
            out[0] = mul(s, z0);
            out[1] = mul(s, add(z0, ONE));
            out[2] = mul(s, add(z0, TWO));
            return 3;
        }
        // c2 != 0: substitute y = u + alpha where alpha = c1 / c2 to kill linear term
        // u^3 + c2*u^2 + d = 0, where d = alpha^3 + c2*alpha^2 + c1*alpha + c0
        uint32_t alpha = div(c1, c2);
        uint32_t a2 = sqr(alpha);
        uint32_t a3 = cube(alpha);
        uint32_t d = add(add(a3, mul(c2, a2)), add(mul(c1, alpha), c0));
        if (d == ZERO) {
            // u^2 (u + c2) = 0 => u in {0, 0, -c2}
            out[0] = alpha;
            out[1] = alpha;
            out[2] = sub(alpha, c2);
            return 3;
        }
        // u = 1/w => w^3 + (c2/d)*w + (1/d) = 0
        uint32_t inv_d = inv(d);
        uint32_t w1 = mul(c2, inv_d);
        uint32_t w0 = inv_d;
        uint32_t w_roots[3];
        if (roots_deg3(ZERO, w1, w0, w_roots) != 3) return 0;
        // All w_roots are non-zero since w0 = 1/d != 0
        out[0] = add(inv(w_roots[0]), alpha);
        out[1] = add(inv(w_roots[1]), alpha);
        out[2] = add(inv(w_roots[2]), alpha);
        return 3;
    }

private:
    GF3_12() {
        zech.assign(QM1, ZERO);
        as_root.assign(Q, ZERO);
        exp_poly.assign(QM1, 0);
        log_poly.assign(Q, ZERO);

        // Primitive polynomial: v^12 + v^5 + v + 2 = 0 => v^12 = 2*v^5 + 2*v + 1
        uint8_t cur[12] = {};
        cur[0] = 1; // v^0 = 1

        auto pack = [](const uint8_t c[12]) -> uint32_t {
            uint32_t v = 0;
            for (int i = 11; i >= 0; --i) v = v * 3u + c[i];
            return v;
        };

        for (uint32_t k = 0; k < QM1; ++k) {
            uint32_t p = pack(cur);
            exp_poly[k] = p;
            log_poly[p] = k;
            // Multiply by v mod (v^12 + v^5 + v + 2)
            uint8_t top = cur[11];
            for (int i = 11; i > 0; --i) cur[i] = cur[i - 1];
            cur[0] = 0;
            if (top == 1) {
                cur[0] = (cur[0] + 1) % 3;
                cur[1] = (cur[1] + 2) % 3;
                cur[5] = (cur[5] + 2) % 3;
            } else if (top == 2) {
                cur[0] = (cur[0] + 2) % 3;
                cur[1] = (cur[1] + 1) % 3;
                cur[5] = (cur[5] + 1) % 3;
            }
        }
        assert(pack(cur) == 1); // verify period 3^12 - 1

        // Build Zech table: zech[d] = log(1 + v^d)
        for (uint32_t d = 0; d < QM1; ++d) {
            uint32_t p = exp_poly[d];
            uint32_t c0 = p % 3u;
            uint32_t p_plus_1 = (p - c0) + ((c0 + 1u) % 3u);
            zech[d] = log_poly[p_plus_1];
        }
        assert(zech[TWO] == ZERO);

        // Build Artin-Schreier table: for each z in GF(3^12), alpha = z^3 - z => as_root[alpha] = z
        // Note: z=0 gives alpha=0 -> as_root[ZERO] = ZERO; for alpha != ZERO, as_root[alpha] == ZERO means no root.
        as_root[ZERO] = ZERO;
        for (uint32_t z = 0; z < QM1; ++z) {
            uint32_t z3 = cube(z);
            uint32_t alpha = sub(z3, z);
            if (alpha != ZERO) as_root[alpha] = z;
        }
    }
};

// ============================================================================
// Polynomial ring over GF(3^12)[X]
// ============================================================================
struct Poly12 {
    std::vector<uint32_t> c; // c[i] = coeff of X^i (in GF3_12 log-rep)

    Poly12() = default;
    explicit Poly12(std::vector<uint32_t> coeffs) : c(std::move(coeffs)) { trim(); }

    static Poly12 zero() { return Poly12{}; }
    static Poly12 constant(uint32_t a) {
        if (a == GF3_12::ZERO) return zero();
        return Poly12{{a}};
    }
    static Poly12 x() { return Poly12{{GF3_12::ZERO, GF3_12::ONE}}; }
    static Poly12 linear(uint32_t a0, uint32_t a1 = GF3_12::ONE) {
        return Poly12{{a0, a1}};
    }

    void trim() {
        while (!c.empty() && c.back() == GF3_12::ZERO) c.pop_back();
    }

    bool is_zero() const { return c.empty(); }
    int deg() const { return static_cast<int>(c.size()) - 1; }
    uint32_t lc() const { return c.empty() ? GF3_12::ZERO : c.back(); }

    bool operator==(const Poly12& o) const { return c == o.c; }
    bool operator!=(const Poly12& o) const { return c != o.c; }

    Poly12 monic() const {
        if (c.empty() || c.back() == GF3_12::ONE) return *this;
        uint32_t inv_lc = GF3_12::inv(c.back());
        Poly12 r;
        r.c.resize(c.size());
        for (size_t i = 0; i < c.size(); ++i) r.c[i] = GF3_12::mul(c[i], inv_lc);
        return r;
    }

    uint32_t eval(uint32_t xval) const {
        const auto& F = GF3_12::instance();
        uint32_t res = GF3_12::ZERO;
        for (int i = deg(); i >= 0; --i) {
            res = F.add(GF3_12::mul(res, xval), c[i]);
        }
        return res;
    }

    static Poly12 add(const Poly12& a, const Poly12& b) {
        const auto& F = GF3_12::instance();
        size_t n = std::max(a.c.size(), b.c.size());
        Poly12 r;
        r.c.resize(n, GF3_12::ZERO);
        for (size_t i = 0; i < n; ++i) {
            uint32_t ai = (i < a.c.size()) ? a.c[i] : GF3_12::ZERO;
            uint32_t bi = (i < b.c.size()) ? b.c[i] : GF3_12::ZERO;
            r.c[i] = F.add(ai, bi);
        }
        r.trim();
        return r;
    }

    static Poly12 sub(const Poly12& a, const Poly12& b) {
        const auto& F = GF3_12::instance();
        size_t n = std::max(a.c.size(), b.c.size());
        Poly12 r;
        r.c.resize(n, GF3_12::ZERO);
        for (size_t i = 0; i < n; ++i) {
            uint32_t ai = (i < a.c.size()) ? a.c[i] : GF3_12::ZERO;
            uint32_t bi = (i < b.c.size()) ? b.c[i] : GF3_12::ZERO;
            r.c[i] = F.sub(ai, bi);
        }
        r.trim();
        return r;
    }

    static Poly12 scalar_mul(const Poly12& a, uint32_t s) {
        if (s == GF3_12::ZERO || a.is_zero()) return zero();
        Poly12 r;
        r.c.resize(a.c.size());
        for (size_t i = 0; i < a.c.size(); ++i) r.c[i] = GF3_12::mul(a.c[i], s);
        return r;
    }

    static Poly12 mul(const Poly12& a, const Poly12& b) {
        if (a.is_zero() || b.is_zero()) return zero();
        const auto& F = GF3_12::instance();
        Poly12 r;
        r.c.assign(a.c.size() + b.c.size() - 1, GF3_12::ZERO);
        for (size_t i = 0; i < a.c.size(); ++i) {
            uint32_t ai = a.c[i];
            if (ai == GF3_12::ZERO) continue;
            for (size_t j = 0; j < b.c.size(); ++j) {
                uint32_t bj = b.c[j];
                if (bj == GF3_12::ZERO) continue;
                r.c[i + j] = F.add(r.c[i + j], GF3_12::mul(ai, bj));
            }
        }
        r.trim();
        return r;
    }

    static std::pair<Poly12, Poly12> divmod(const Poly12& a, const Poly12& b) {
        if (b.is_zero()) throw std::invalid_argument("Poly12::divmod: division by zero");
        const auto& F = GF3_12::instance();
        Poly12 rem = a;
        int db = b.deg();
        if (rem.deg() < db) return {zero(), rem};
        uint32_t inv_lc = GF3_12::inv(b.lc());
        Poly12 q;
        q.c.assign(rem.deg() - db + 1, GF3_12::ZERO);
        while (rem.deg() >= db) {
            int sh = rem.deg() - db;
            uint32_t coef = GF3_12::mul(rem.lc(), inv_lc);
            q.c[sh] = coef;
            for (int i = 0; i <= db; ++i) {
                uint32_t bi = b.c[i];
                if (bi != GF3_12::ZERO) {
                    rem.c[sh + i] = F.sub(rem.c[sh + i], GF3_12::mul(coef, bi));
                }
            }
            rem.trim();
        }
        q.trim();
        return {q, rem};
    }

    static Poly12 mod(const Poly12& a, const Poly12& m) { return divmod(a, m).second; }
    static Poly12 mulmod(const Poly12& a, const Poly12& b, const Poly12& m) { return mod(mul(a, b), m); }

    static Poly12 gcd(Poly12 a, Poly12 b) {
        while (!b.is_zero()) {
            Poly12 r = mod(a, b);
            a = std::move(b);
            b = std::move(r);
        }
        return a.monic();
    }

    // Extended Euclidean algorithm: returns (g, u, v) with g monic and u*a + v*b = g
    static void xgcd(Poly12 a, Poly12 b, Poly12& g, Poly12& u, Poly12& v) {
        Poly12 u0 = constant(GF3_12::ONE), u1 = zero();
        Poly12 v0 = zero(), v1 = constant(GF3_12::ONE);
        while (!b.is_zero()) {
            auto [q, r] = divmod(a, b);
            Poly12 u2 = sub(u0, mul(q, u1));
            Poly12 v2 = sub(v0, mul(q, v1));
            a = std::move(b); b = std::move(r);
            u0 = std::move(u1); u1 = std::move(u2);
            v0 = std::move(v1); v1 = std::move(v2);
        }
        if (!a.is_zero()) {
            uint32_t inv_lc = GF3_12::inv(a.lc());
            g = scalar_mul(a, inv_lc);
            u = scalar_mul(u0, inv_lc);
            v = scalar_mul(v0, inv_lc);
        } else {
            g = zero(); u = zero(); v = zero();
        }
    }

    static Poly12 invmod(const Poly12& a, const Poly12& m) {
        Poly12 g, u, v;
        xgcd(a, m, g, u, v);
        if (g.deg() != 0 || g.c[0] != GF3_12::ONE) {
            throw std::runtime_error("Poly12::invmod: polynomial not invertible modulo m");
        }
        return mod(u, m);
    }

    // Cube polynomial in characteristic 3: (sum c_i X^i)^3 = sum c_i^3 X^(3i) mod m
    static Poly12 cube_mod(const Poly12& a, const Poly12& m) {
        if (a.is_zero()) return zero();
        Poly12 r;
        r.c.assign(3 * a.deg() + 1, GF3_12::ZERO);
        for (size_t i = 0; i < a.c.size(); ++i) {
            if (a.c[i] != GF3_12::ZERO) r.c[3 * i] = GF3_12::cube(a.c[i]);
        }
        r.trim();
        return mod(r, m);
    }

    static Poly12 frob_pow_mod(Poly12 a, int k, const Poly12& m) {
        for (int i = 0; i < k; ++i) a = cube_mod(a, m);
        return a;
    }

    static Poly12 powmod_u64(Poly12 base, uint64_t exp, const Poly12& m) {
        Poly12 res = constant(GF3_12::ONE);
        base = mod(base, m);
        while (exp > 0) {
            if (exp & 1u) res = mulmod(res, base, m);
            base = mulmod(base, base, m);
            exp >>= 1;
        }
        return res;
    }

    // Apply Frobenius (a -> a^(3^s)) to coefficients ONLY (not X)
    Poly12 coeff_frob(int s) const {
        uint64_t p = 1;
        for (int i = 0; i < s; ++i) p = (p * 3u) % GF3_12::QM1;
        Poly12 r;
        r.c.resize(c.size());
        for (size_t i = 0; i < c.size(); ++i) r.c[i] = GF3_12::pow(c[i], p);
        return r;
    }

    // Derivative in characteristic 3
    Poly12 deriv() const {
        if (deg() <= 0) return zero();
        Poly12 r;
        r.c.assign(c.size() - 1, GF3_12::ZERO);
        for (size_t i = 1; i < c.size(); ++i) {
            int rem = static_cast<int>(i % 3);
            if (rem == 1) r.c[i - 1] = c[i];
            else if (rem == 2) r.c[i - 1] = GF3_12::neg(c[i]);
        }
        r.trim();
        return r;
    }

    static std::vector<std::pair<Poly12, int>> factor_over_subfield(Poly12 f, int sub_k);

private:
    static void factor_sqfree(
        Poly12 f, int mult, int sub_k, std::vector<std::pair<Poly12, int>>& out);
    static void edf(
        Poly12 g, int d, int mult, int sub_k, std::vector<std::pair<Poly12, int>>& out);
};

// Precompute Frobenius matrix for X -> X^(3^s) mod f, then apply quickly
struct Poly12FrobMap {
    Poly12 mod_poly;
    int deg_f;
    int step_k; // power is 3^step_k
    std::vector<Poly12> xp; // xp[i] = X^(i * 3^step_k) mod f

    Poly12FrobMap(const Poly12& f, int k) : mod_poly(f.monic()), deg_f(f.deg()), step_k(k) {
        if (deg_f <= 0) {
            throw std::invalid_argument("Poly12FrobMap: modulus polynomial must have degree >= 1");
        }
        xp.resize(static_cast<size_t>(deg_f));
        xp[0] = Poly12::constant(GF3_12::ONE);
        if (deg_f > 1) {
            Poly12 x1 = Poly12::frob_pow_mod(Poly12::x(), step_k, mod_poly);
            xp[1] = x1;
            for (int i = 2; i < deg_f; ++i) {
                xp[i] = Poly12::mulmod(xp[i - 1], x1, mod_poly);
            }
        }
    }

    Poly12 apply(const Poly12& g_in) const {
        Poly12 g = (g_in.deg() >= deg_f) ? Poly12::mod(g_in, mod_poly) : g_in;
        const auto& F = GF3_12::instance();
        uint64_t p = 1;
        for (int i = 0; i < step_k; ++i) p = (p * 3u) % GF3_12::QM1;
        std::vector<uint32_t> acc(static_cast<size_t>(deg_f), GF3_12::ZERO);
        for (size_t i = 0; i < g.c.size(); ++i) {
            if (g.c[i] == GF3_12::ZERO) continue;
            uint32_t ci = GF3_12::pow(g.c[i], p);
            const auto& xi = xp[i];
            for (size_t j = 0; j < xi.c.size(); ++j) {
                if (xi.c[j] != GF3_12::ZERO) {
                    acc[j] = F.add(acc[j], GF3_12::mul(ci, xi.c[j]));
                }
            }
        }
        return Poly12(std::move(acc));
    }

    Poly12 apply_x_only(const Poly12& g_in) const {
        Poly12 g = (g_in.deg() >= deg_f) ? Poly12::mod(g_in, mod_poly) : g_in;
        const auto& F = GF3_12::instance();
        std::vector<uint32_t> acc(static_cast<size_t>(deg_f), GF3_12::ZERO);
        for (size_t i = 0; i < g.c.size(); ++i) {
            uint32_t ci = g.c[i];
            if (ci == GF3_12::ZERO) continue;
            const auto& xi = xp[i];
            for (size_t j = 0; j < xi.c.size(); ++j) {
                if (xi.c[j] != GF3_12::ZERO) {
                    acc[j] = F.add(acc[j], GF3_12::mul(ci, xi.c[j]));
                }
            }
        }
        return Poly12(std::move(acc));
    }
};

inline std::vector<std::pair<Poly12, int>> Poly12::factor_over_subfield(Poly12 f, int sub_k) {
    if (sub_k != 6 && sub_k != 12) {
        throw std::invalid_argument("Poly12::factor_over_subfield: sub_k must be 6 or 12");
    }
    if (sub_k == 6) {
        for (uint32_t coeff : f.c) {
            if (!GF3_12::is_in_gf729(coeff)) {
                throw std::invalid_argument("Poly12::factor_over_subfield: coefficient not in GF(3^6) for sub_k=6");
            }
        }
    }
    std::vector<std::pair<Poly12, int>> result;
    f = f.monic();
    if (f.deg() <= 0) return result;

    auto sqfree = [&](auto&& self, Poly12 h, int mult_scale) -> void {
        h = h.monic();
        if (h.deg() <= 0) return;
        Poly12 dh = h.deriv();
        if (dh.is_zero()) {
            Poly12 g;
            g.c.assign(h.deg() / 3 + 1, GF3_12::ZERO);
            for (int i = 0; i <= h.deg(); i += 3) {
                g.c[i / 3] = GF3_12::cbrt(h.c[i]);
            }
            g.trim();
            self(self, g, mult_scale * 3);
            return;
        }
        Poly12 g = gcd(h, dh);
        Poly12 w = divmod(h, g).first;
        int i = 1;
        while (w.deg() > 0) {
            Poly12 y = gcd(w, g);
            Poly12 z = divmod(w, y).first;
            if (z.deg() > 0) {
                factor_sqfree(z, i * mult_scale, sub_k, result);
            }
            w = y;
            g = divmod(g, y).first;
            ++i;
        }
        if (g.deg() > 0) {
            Poly12 cbrt_g;
            cbrt_g.c.assign(g.deg() / 3 + 1, GF3_12::ZERO);
            for (int j = 0; j <= g.deg(); j += 3) {
                cbrt_g.c[j / 3] = GF3_12::cbrt(g.c[j]);
            }
            cbrt_g.trim();
            self(self, cbrt_g, mult_scale * 3);
        }
    };
    sqfree(sqfree, f, 1);
    int total_deg = 0;
    for (const auto& [fp, m] : result) total_deg += fp.deg() * m;
    if (total_deg != f.deg()) {
        throw std::runtime_error("Poly12::factor_over_subfield lost a factor");
    }
    return result;
}

inline void Poly12::factor_sqfree(
    Poly12 f, int mult, int sub_k, std::vector<std::pair<Poly12, int>>& out) {
    f = f.monic();
    if (f.deg() == 0) return;
    if (f.deg() == 1) {
        out.push_back({f, mult});
        return;
    }
    Poly12FrobMap fmap(f, sub_k);
    Poly12 h = x();
    int d = 1;
    while (f.deg() >= 2 * d) {
        h = fmap.apply_x_only(h);
        Poly12 g = gcd(sub(h, x()), f);
        if (g.deg() > 0) {
            edf(g, d, mult, sub_k, out);
            f = divmod(f, g).first;
            if (f.deg() <= 0) return;
            h = mod(h, f);
            fmap = Poly12FrobMap(f, sub_k);
        }
        ++d;
    }
    if (f.deg() > 0) {
        out.push_back({f.monic(), mult});
    }
}

inline void Poly12::edf(
    Poly12 g, int d, int mult, int sub_k, std::vector<std::pair<Poly12, int>>& out) {
    g = g.monic();
    if (g.deg() == d) {
        out.push_back({g, mult});
        return;
    }
    if (d == 1 && sub_k == 12 && g.deg() == 2) {
        uint32_t r[2];
        int nr = GF3_12::instance().roots_deg2(g.c[1], g.c[0], r);
        if (nr != 2) throw std::runtime_error("Poly12::edf: expected 2 roots in GF(3^12)");
        out.push_back({linear(GF3_12::neg(r[0])), mult});
        out.push_back({linear(GF3_12::neg(r[1])), mult});
        return;
    }
    if (d == 1 && sub_k == 12 && g.deg() == 3) {
        uint32_t r[3];
        int nr = GF3_12::instance().roots_deg3(g.c[2], g.c[1], g.c[0], r);
        if (nr != 3) throw std::runtime_error("Poly12::edf: expected 3 roots in GF(3^12)");
        for (int i = 0; i < 3; ++i) out.push_back({linear(GF3_12::neg(r[i])), mult});
        return;
    }
    static std::atomic<uint64_t> edf_tid{0};
    thread_local std::mt19937_64 rng(
        0x9e3779b97f4a7c15ULL ^ (edf_tid.fetch_add(1, std::memory_order_relaxed) * 0xbf58476d1ce4e5b9ULL));
    uint32_t step = (sub_k == 6) ? GF3_12::STEP_GF729 : 1u;
    uint32_t sub_q = (sub_k == 6) ? 729u : GF3_12::Q;
    std::vector<Poly12> stack{g};
    while (!stack.empty()) {
        Poly12 cur = std::move(stack.back());
        stack.pop_back();
        if (cur.deg() == d) {
            out.push_back({cur.monic(), mult});
            continue;
        }
        Poly12 a;
        a.c.resize(cur.deg());
        for (int i = 0; i < cur.deg(); ++i) {
            uint32_t v = static_cast<uint32_t>(rng() % sub_q);
            a.c[i] = (v == sub_q - 1) ? GF3_12::ZERO : (v * step);
        }
        a.trim();
        if (a.deg() <= 0) {
            stack.push_back(std::move(cur));
            continue;
        }
        Poly12 g1 = gcd(a, cur);
        if (g1.deg() > 0 && g1.deg() < cur.deg()) {
            stack.push_back(g1);
            stack.push_back(divmod(cur, g1).first);
            continue;
        }
        Poly12 b = a;
        Poly12 p = a;
        int total_k = sub_k * d;
        for (int j = 1; j < total_k; ++j) {
            p = cube_mod(p, cur);
            b = mulmod(b, p, cur);
        }
        Poly12 g2 = gcd(sub(b, constant(GF3_12::ONE)), cur);
        if (g2.deg() > 0 && g2.deg() < cur.deg()) {
            stack.push_back(g2);
            stack.push_back(divmod(cur, g2).first);
        } else {
            stack.push_back(cur);
        }
    }
}

} // namespace char3
