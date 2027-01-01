#pragma once

#include "descent.hpp"
#include "frob_rep_163.hpp"
#include "lin_alg_block.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
// Stack-allocated Poly6_163 over GF(729) with MAX_CAP = 256 (for deg 163!)
// ============================================================================
struct Poly6_163 {
    static constexpr int MAX_CAP = 256;
    static_assert(2 * MAX_CAP - 1 <= 511, "Poly6_163 fast_smooth_test accumulators must fit in 10-bit lanes");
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

    static Poly6_163 mulmod(const Poly6_163& a, const Poly6_163& b, const Poly6_163& m) {
        CHAR3_REQUIRE(m.deg >= 0 && m.deg < MAX_CAP, "Poly6_163::mulmod: invalid modulus degree");
        if (a.deg < 0 || b.deg < 0) return zero();
        CHAR3_REQUIRE(a.deg < MAX_CAP && b.deg < MAX_CAP, "Poly6_163::mulmod: operand degree exceeds MAX_CAP");
        const auto& F = GF729::instance();
        int prod_deg = a.deg + b.deg;
        CHAR3_REQUIRE(prod_deg < 2 * MAX_CAP, "Poly6_163::mulmod: product degree exceeds buffer");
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
            if (a.deg + 1 + (prod_deg - dm + 1) > 500) {
                for (int k = 0; k <= prod_deg; ++k) {
                    uint16_t v = F.reduce_acc64(buf[k]);
                    buf[k] = (v == GF729::ZERO) ? 0 : F.exp64[v];
                }
            }
            uint16_t inv_lc = (m.c[dm] == GF729::ONE) ? GF729::ONE : GF729::inv(m.c[dm]);
            uint16_t m_idx[MAX_CAP];
            for (int j = 0; j < dm; ++j) m_idx[j] = GF729::to_exp_idx(m.c[j]);
            const bool need_guard = (prod_deg - dm > 450);
            int steps = 0;
            for (int i = prod_deg; i >= dm; --i) {
                uint16_t v = F.reduce_acc64(buf[i]);
                if (v == GF729::ZERO) continue;
                uint16_t co = (inv_lc == GF729::ONE) ? v : GF729::mul(v, inv_lc);
                const uint64_t* row = F.exp64 + GF729::neg(co);
                int sh = i - dm;
                for (int j = 0; j < dm; ++j) buf[sh + j] += row[m_idx[j]];
                if (need_guard && (++steps & 255) == 0) {
                    for (int k = 0; k < i; ++k) {
                        uint16_t rv = F.reduce_acc64(buf[k]);
                        buf[k] = (rv == GF729::ZERO) ? 0 : F.exp64[rv];
                    }
                }
            }
        }
        Poly6_163 r;
        r.deg = std::min(prod_deg, dm - 1);
        for (int i = 0; i <= r.deg; ++i) r.c[i] = F.reduce_acc64(buf[i]);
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

    static Poly6_163 mod(const Poly6_163& a, const Poly6_163& m) {
        CHAR3_REQUIRE(m.deg >= 0 && m.deg < MAX_CAP,
                      "Poly6_163::mod: division by zero or invalid degree");
        const auto& F = GF729::instance();
        Poly6_163 rem = a;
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

    static Poly6_163 cube_mod(const Poly6_163& a, const Poly6_163& m) {
        CHAR3_REQUIRE(m.deg >= 0 && m.deg < MAX_CAP, "Poly6_163::cube_mod: invalid modulus degree");
        if (a.deg < 0) return zero();
        CHAR3_REQUIRE(a.deg < MAX_CAP, "Poly6_163::cube_mod: operand degree exceeds MAX_CAP");
        const auto& F = GF729::instance();
        int top = 3 * a.deg;
        CHAR3_REQUIRE(top < 3 * MAX_CAP, "Poly6_163::cube_mod: degree exceeds buffer");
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
            const bool need_guard = (top - dm > 450);
            int steps = 0;
            for (int i = top; i >= dm; --i) {
                uint16_t v = F.reduce_acc64(buf[i]);
                if (v == GF729::ZERO) continue;
                uint16_t co = (inv_lc == GF729::ONE) ? v : GF729::mul(v, inv_lc);
                const uint64_t* row = F.exp64 + GF729::neg(co);
                int sh = i - dm;
                for (int j = 0; j < dm; ++j) buf[sh + j] += row[m_idx[j]];
                if (need_guard && (++steps & 255) == 0) {
                    for (int k = 0; k < i; ++k) {
                        uint16_t rv = F.reduce_acc64(buf[k]);
                        buf[k] = (rv == GF729::ZERO) ? 0 : F.exp64[rv];
                    }
                }
            }
        }
        Poly6_163 r;
        r.deg = std::min(top, dm - 1);
        for (int i = 0; i <= r.deg; ++i) r.c[i] = F.reduce_acc64(buf[i]);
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
        static_assert(K > 0, "Poly6_163::fast_smooth_test: check_degs must be non-empty");
        Poly6_163 f = f_in.monic();
        int n = f.deg;
        if (n <= 1) return true;
        int max_k = 0;
        uint64_t check_mask = 0;
        for (int k : check_degs) {
            CHAR3_REQUIRE(k >= 1 && k <= 63, "Poly6_163::fast_smooth_test: degree out of [1, 63]");
            if (k > max_k) max_k = k;
            check_mask |= (uint64_t(1) << k);
        }

        const auto& F = GF729::instance();
        uint16_t f_idx[MAX_CAP];
        for (int j = 0; j < n; ++j) f_idx[j] = GF729::to_exp_idx(f.c[j]);

        Poly6_163 x729 = x();
        for (int s = 0; s < 6; ++s) x729 = cube_mod(x729, f);

        thread_local std::vector<uint16_t> xp_idx;
        if (static_cast<int>(xp_idx.size()) < n * n) xp_idx.resize(static_cast<size_t>(n) * n);
        uint16_t x729_idx[MAX_CAP];
        for (int j = 0; j < n; ++j) {
            x729_idx[j] = (j <= x729.deg) ? GF729::to_exp_idx(x729.c[j]) : GF729::EXP_ZERO;
            xp_idx[j] = (j == 0) ? GF729::ONE : GF729::EXP_ZERO;
            xp_idx[n + j] = x729_idx[j];
        }
        Poly6_163 cur = x729;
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

        auto apply_frob = [&](const Poly6_163& g) -> Poly6_163 {
            uint64_t acc[MAX_CAP];
            for (int j = 0; j < n; ++j) acc[j] = 0;
            for (int i = 0; i <= g.deg; ++i) {
                uint16_t ci = g.c[i];
                if (ci == GF729::ZERO) continue;
                const uint64_t* row = F.exp64 + ci;
                const uint16_t* xi = &xp_idx[static_cast<size_t>(i) * n];
                for (int j = 0; j < n; ++j) acc[j] += row[xi[j]];
            }
            Poly6_163 out;
            out.deg = n - 1;
            for (int j = 0; j < n; ++j) out.c[j] = F.reduce_acc64(acc[j]);
            out.trim();
            return out;
        };

        Poly6_163 acc = f.deriv();
        if (acc.is_zero()) return true;

        std::array<Poly6_163, K> h_saved;
        Poly6_163 h = x();
        for (int k = 1; k <= max_k; ++k) {
            h = apply_frob(h);
            if (check_mask & (uint64_t(1) << k)) {
                for (size_t idx = 0; idx < K; ++idx) {
                    if (check_degs[idx] == k) h_saved[idx] = h;
                }
            }
        }
        // Multiply in caller-specified order (high-probability degrees first for early exit)
        for (size_t idx = 0; idx < K; ++idx) {
            Poly6_163 hx = h_saved[idx];
            if (hx.deg < 0) {
                hx.c[0] = GF729::ZERO;
                hx.c[1] = GF729::TWO;
                hx.deg = 1;
            } else if (hx.deg == 0) {
                hx.c[1] = GF729::TWO;
                hx.deg = 1;
            } else {
                hx.c[1] = F.sub(hx.c[1], GF729::ONE);
                hx.trim();
            }
            acc = mulmod(acc, hx, f);
            if (acc.is_zero()) return true;
        }
        return acc.is_zero();
    }

    struct HalfXgcdTrace {
        static constexpr int MAX_STEPS = 96;
        static constexpr int MAX_Q_COEFFS = 256;
        uint16_t q_coeffs[MAX_Q_COEFFS];
        uint16_t q_offs[MAX_STEPS];
        uint16_t q_lens[MAX_STEPS];
        int steps = 0;
        int total_coeffs = 0;
    };

    static void divmod_in_place_trace(Poly6_163& rem, const Poly6_163& m, HalfXgcdTrace& tr) {
        CHAR3_REQUIRE(m.deg >= 0 && m.deg < MAX_CAP,
                      "Poly6_163::divmod_in_place_trace: division by zero or invalid degree");
        const auto& F = GF729::instance();
        int db = m.deg;
        if (rem.deg < db) {
            CHAR3_REQUIRE(tr.steps < HalfXgcdTrace::MAX_STEPS,
                          "Poly6_163::divmod_in_place_trace: trace step overflow");
            tr.q_offs[tr.steps] = static_cast<uint16_t>(tr.total_coeffs);
            tr.q_lens[tr.steps] = 0;
            tr.steps++;
            return;
        }
        int qd = rem.deg - db;
        int qlen = qd + 1;
        CHAR3_REQUIRE(tr.steps < HalfXgcdTrace::MAX_STEPS &&
                      tr.total_coeffs + qlen <= HalfXgcdTrace::MAX_Q_COEFFS,
                      "Poly6_163::divmod_in_place_trace: trace buffer overflow");
        uint16_t* qbuf = tr.q_coeffs + tr.total_coeffs;
        for (int i = 0; i < qlen; ++i) qbuf[i] = GF729::ZERO;
        uint16_t inv_lc = (m.c[db] == GF729::ONE) ? GF729::ONE : GF729::inv(m.c[db]);
        while (rem.deg >= db) {
            int sh = rem.deg - db;
            uint16_t co = (inv_lc == GF729::ONE) ? rem.c[rem.deg] : GF729::mul(rem.c[rem.deg], inv_lc);
            qbuf[sh] = co;
            for (int i = 0; i <= db; ++i) {
                uint16_t bi = m.c[i];
                if (bi != GF729::ZERO) rem.c[sh + i] = F.sub(rem.c[sh + i], GF729::mul(co, bi));
            }
            rem.trim();
        }
        while (qd >= 0 && qbuf[qd] == GF729::ZERO) --qd;
        tr.q_offs[tr.steps] = static_cast<uint16_t>(tr.total_coeffs);
        tr.q_lens[tr.steps] = static_cast<uint16_t>(qd >= 0 ? (qd + 1) : 0);
        tr.total_coeffs += (qd >= 0) ? (qd + 1) : 0;
        tr.steps++;
    }

    static Poly6_163 half_xgcd_r1(const Poly6_163& m, const Poly6_163& cur, int target_deg, HalfXgcdTrace& tr) {
        tr.steps = 0;
        tr.total_coeffs = 0;
        Poly6_163 r0 = m, r1 = cur;
        while (r1.deg > target_deg) {
            divmod_in_place_trace(r0, r1, tr);
            std::swap(r0, r1);
        }
        return r1;
    }

    static Poly6_163 replay_t1_from_trace(const HalfXgcdTrace& tr) {
        Poly6_163 t0 = zero();
        Poly6_163 t1 = constant(GF729::ONE);
        for (int s = 0; s < tr.steps; ++s) {
            uint16_t len = tr.q_lens[s];
            if (len == 0) {
                std::swap(t0, t1);
                continue;
            }
            Poly6_163 q;
            q.deg = static_cast<int>(len) - 1;
            const uint16_t* qp = tr.q_coeffs + tr.q_offs[s];
            for (int i = 0; i <= q.deg; ++i) q.c[i] = qp[i];
            Poly6_163 t2 = sub(t0, mul(q, t1));
            t0 = t1;
            t1 = t2;
        }
        return t1;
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
    Mod259Ctx mod_ctx;
    M259 m_b_mont[3]{};
    M259 m_b_inv81[3]{};
    M259 m_b_inv27[3]{};
    M259 m_inv81_mont{};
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

    mutable std::atomic<uint64_t> stat_deg2_calls{0};
    mutable std::atomic<uint64_t> stat_deg2_direct{0};
    mutable std::atomic<uint64_t> stat_deg2_flip{0};
    mutable std::atomic<uint64_t> stat_deg2_q27{0};
    mutable std::atomic<uint64_t> stat_deg3_calls{0};
    mutable std::atomic<uint64_t> stat_deg4_calls{0};
    mutable std::atomic<uint64_t> stat_cache_hits{0};

    Char3_163Descent(const Char3_163FrobRep& rep_, const FactorBaseTable163& fb_)
        : rep(rep_), fb(fb_), n_mod(rep_.n_mod), mod_ctx(rep_.n_mod) {
        inv81_mod_n = U320::inv_mod_prime(U320(81), n_mod);
        inv27_mod_n = U320::inv_mod_prime(U320(27), n_mod);
        for (int b = 0; b < 3; ++b) {
            m_b_mont[b] = mod_ctx.to_mont(rep.b_mult[b]);
            m_b_inv81[b] = mod_ctx.to_mont(U320::mul_mod(rep.b_mult[b], inv81_mod_n, n_mod));
            m_b_inv27[b] = mod_ctx.to_mont(U320::mul_mod(rep.b_mult[b], inv27_mod_n, n_mod));
        }
        m_inv81_mont = m_b_inv81[0];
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

    inline U320 fast_mul_mont(const U320& a, const M259& b_mont) const {
        M259 r = mod_ctx.mul(M259{{a.w[0], a.w[1], a.w[2], a.w[3], a.w[4]}}, b_mont);
        U320 out(0);
        for (int i = 0; i < 5; ++i) out.w[i] = r.w[i];
        return out;
    }

    inline U320 fast_mul(const U320& a, const U320& b) const {
        if (a.is_zero() || b.is_zero()) return U320(0);
        return fast_mul_mont(a, mod_ctx.to_mont(b));
    }

    inline U320 fast_log_linear(uint32_t a) const {
        int32_t oid = rep.orbit_id[a];
        if (oid < 0) return U320(0);
        uint8_t bk = rep.orbit_bucket[a];
        if (bk == 0) return fb.orbit_logs[oid];
        return fast_mul_mont(fb.orbit_logs[oid], m_b_mont[bk]);
    }

    // Fast 3-bucket unreduced sum of linear logs scaled by scale_m[0..2] (3 Montgomery muls total!)
    inline U320 sum_linear_roots_scaled(
        const uint32_t* roots, int cnt, const M259 scale_m[3]) const {
        M259 bsum[3] = {M259::zero(), M259::zero(), M259::zero()};
        for (int i = 0; i < cnt; ++i) {
            uint32_t a = roots[i];
            int32_t oid = rep.orbit_id[a];
            if (oid < 0) continue;
            const U320& lg = fb.orbit_logs[oid];
            M259 m{{lg.w[0], lg.w[1], lg.w[2], lg.w[3], lg.w[4]}};
            bsum[rep.orbit_bucket[a]].add_unreduced(m);
        }
        M259 acc = M259::zero();
        for (int bk = 0; bk < 3; ++bk) {
            if (!bsum[bk].is_zero()) acc = mod_ctx.add(acc, mod_ctx.mul(bsum[bk], scale_m[bk]));
        }
        U320 out(0);
        for (int i = 0; i < 5; ++i) out.w[i] = acc.w[i];
        return out;
    }

    U320 scale_frob_log(const U320& v, int shift) const {
        int r = ((shift % 3) + 3) % 3;
        if (r == 0) return v;
        return fast_mul_mont(v, m_b_mont[r]);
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
            std::fprintf(stderr, "[FATAL CACHE MISMATCH char3-163] deg=%d j=%d old=0x%s new=0x%s\n",
                         P.deg(), j, it->second.to_hex().c_str(), canon_log.to_hex().c_str());
            for (int k = 0; k <= P.deg(); ++k) std::fprintf(stderr, "  P.c[%d]=%u\n", k, P.c[k]);
            throw std::runtime_error("Char3_163Descent: inconsistent cached discrete log");
        }
        log_cache[sh][key] = canon_log;
    }

    // ========================================================================
    // Degree 1 over GF(3^12)
    // ========================================================================
    U320 log_deg1(const Poly12& P) const {
        CHAR3_REQUIRE(P.deg() == 1, "Char3_163Descent::log_deg1: expected degree-1 polynomial");
        Poly12 pm = P.monic();
        return fast_log_linear(GF3_12::neg(pm.c[0]));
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
            uint32_t roots[82];
            for (int i = 0; i < 82; ++i) {
                roots[i] = F.sub(GF3_12::mul(scale, rep.bluher_roots[i]), a);
            }
            U320 lhs_scaled = sum_linear_roots_scaled(roots, 82, m_b_inv81);
            // Quotient of R(Y) / Q(Y) is a*(Y - y_cof) where y_cof = q1 - 1 - c/a
            uint32_t y_cof = F.sub(q1_m1, GF3_12::div(c, a));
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
        uint32_t p1_s = GF3_12::mul(p1, SIGMA);
        SmallPoly12 Qp;
        Qp.deg = 4;
        Qp.c[0] = GF3_12::TWO;
        Qp.c[1] = p1_s;
        Qp.c[2] = F.add(p0, p1_s);
        Qp.c[3] = GF3_12::neg(p0);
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
        U320 acc = sum_linear_roots_scaled(flip_lin, flip_nlin, m_b_mont);
        for (int i = 0; i < flip_nd2; ++i) {
            U320 fl(0);
            uint32_t dp1 = flip_d2[i].first, dp0 = flip_d2[i].second;
            if (dp1 == GF3_12::ONE) {
                uint32_t dq0 = GF3_12::frob81(dp0);
                fl = (dq0 == GF3_12::ZERO)
                         ? U320(0)
                         : fast_mul_mont(fast_log_linear(GF3_12::div(NEG_SIGMA, dq0)), m_inv81_mont);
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

    // ========================================================================
    // Fallback 2 (q' = 27) for h0 = sigma, h1 = Y^2 + Y:
    //   Lower-Hessenberg GF(27) polynomial-GCD sweep + stack-allocated deg-5 2-smooth factorer!
    // ========================================================================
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
            uint32_t t1_0 = F.add(GF3_12::mul(c_val, NEG_SIGMA), GF3_12::mul(d_val, h6_0));
            uint32_t t1_1 = GF3_12::mul(d_val, h6_1);
            uint32_t yt1_0, yt1_1;
            mul_Y_modQ(t1_0, t1_1, yt1_0, yt1_1);
            uint32_t sn_u2_0 = GF3_12::mul(NEG_SIGMA, d27);
            uint32_t sn_u2_1 = GF3_12::mul(NEG_SIGMA, c27);
            uint32_t h6_u2_0, h6_u2_1;
            mul_modQ(h6_0, h6_1, d27, c27, h6_u2_0, h6_u2_1);

            for (int k = 0; k < 4; ++k) {
                uint32_t ek = B.e27[k];
                uint32_t ek27 = GF3_12::frob27(ek);
                if (k > 0) {
                    uint32_t ca0 = F.sub(GF3_12::mul(ek27, yt1_0), GF3_12::mul(ek, sn_u2_0));
                    uint32_t ca1 = F.sub(GF3_12::mul(ek27, yt1_1), GF3_12::mul(ek, sn_u2_1));
                    const auto& a0c = B.to27[ca0];
                    const auto& a1c = B.to27[ca1];
                    for (int j = 0; j < 4; ++j) {
                        dst[j][k - 1] = a0c[j];
                        dst[4 + j][k - 1] = a1c[j];
                    }
                }
                uint32_t cb0 = F.sub(GF3_12::mul(ek27, t1_0), GF3_12::mul(ek, h6_u2_0));
                uint32_t cb1 = F.sub(GF3_12::mul(ek27, t1_1), GF3_12::mul(ek, h6_u2_1));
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
            return sum_linear_roots_scaled(roots, nr, m_b_inv27);
        };

        struct SavedCand {
            U320 lhs_scaled;
            int n_deg2 = 0;
            std::pair<uint32_t, uint32_t> deg2s[2]{};
        };
        std::vector<SavedCand> type1_cands, type2_cands;

        const PolyKey p_key = canonical_key(P).first;
        static std::atomic<uint64_t> q27_tid{0};
        uint64_t seed = 0x1632727271234567ULL ^
                        (q27_tid.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL);
        const int min_trials = (depth == 0) ? 18000 : 8000;
        const int max_batches = (depth == 0) ? 4500 : 2000;
        int n_rank_hits = 0;
        int n_smooth_hits = 0;

        auto on_hit = [&](uint32_t d, uint32_t a, uint32_t b) -> bool {
            uint32_t c = GF3_12::ONE, c27 = GF3_12::ONE;
            uint32_t d27 = GF3_12::frob27(d);
            uint32_t a27 = GF3_12::frob27(a), b27 = GF3_12::frob27(b);
            uint32_t m11 = F.sub(GF3_12::mul(a27, d), GF3_12::mul(b, c27));
            uint32_t m01 = F.sub(GF3_12::mul(b27, d), GF3_12::mul(b, d27));
            uint32_t m10 = GF3_12::mul(NEG_SIGMA, F.sub(GF3_12::mul(a27, c), GF3_12::mul(a, c27)));
            uint32_t m00 = GF3_12::mul(NEG_SIGMA, F.sub(GF3_12::mul(b27, c), GF3_12::mul(a, d27)));
            // R7(Y) = m11*Y^7 + m01*Y^6 + m11*Y^4 + m01*Y^3 + m10*Y + m00
            SmallPoly12 R7;
            R7.deg = 7;
            R7.c[0] = m00; R7.c[1] = m10; R7.c[2] = GF3_12::ZERO;
            R7.c[3] = m01; R7.c[4] = m11; R7.c[5] = GF3_12::ZERO;
            R7.c[6] = m01; R7.c[7] = m11;
            R7.trim();
            if (R7.is_zero()) return false;
            ++n_rank_hits;
            auto [cof, rem] = SmallPoly12::divmod(R7, Q);
            CHAR3_REQUIRE(rem.is_zero(), "try_deg2_q27 (163): Q did not divide R7");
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
                if (dp1 == GF3_12::ONE) {
                    uint32_t dq0 = GF3_12::frob81(dp0);
                    fl = (dq0 == GF3_12::ZERO)
                             ? U320(0)
                             : fast_mul_mont(fast_log_linear(GF3_12::div(NEG_SIGMA, dq0)), m_inv81_mont);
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

            U320 lin_cof_log = sum_linear_roots_scaled(lin_roots, n_lin, m_b_mont);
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
        CHAR3_REQUIRE(P.deg() == 2, "try_log_deg2_recursive (163): expected degree-2 polynomial");
        uint32_t r2[2];
        if (GF3_12::instance().roots_deg2(P.c[1], P.c[0], r2) == 2) {
            out_log = U320::add_mod(fast_log_linear(r2[0]), fast_log_linear(r2[1]), n_mod);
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
                out_log = fast_mul_mont(fast_log_linear(root), m_inv81_mont);
            }
            return true;
        }
        if (lookup_cache(P, out_log)) return true;
        const PolyKey p_key = canonical_key(P).first;
        if (is_active_promote_orbit(p_key)) return false;
        stat_deg2_calls.fetch_add(1, std::memory_order_relaxed);

        // 1. Direct projective 2->1 (q = 81)
        if (try_deg2_direct(P.c[1], P.c[0], out_log)) {
            stat_deg2_direct.fetch_add(1, std::memory_order_relaxed);
            store_cache(P, out_log);
            return true;
        }

        // 2. Fallback 1: Frobenius flip h1(Y)^2 * P(X) == Q'(Y)
        //   Q'(Y) = p0*Y^4 + (2*p0)*Y^3 + (p0 + p1*sigma)*Y^2 + (p1*sigma)*Y + 2
        uint32_t flip_lin[5];
        std::pair<uint32_t, uint32_t> flip_d2[2];
        int flip_nlin = 0, flip_nd2 = 0;
        bool flip_is_2smooth = false;
        {
            const auto& F = GF3_12::instance();
            uint32_t p1 = P.c[1], p0 = P.c[0];
            uint32_t p1_s = GF3_12::mul(p1, SIGMA);
            SmallPoly12 Qp;
            Qp.deg = 4;
            Qp.c[0] = GF3_12::TWO;
            Qp.c[1] = p1_s;
            Qp.c[2] = F.add(p0, p1_s);
            Qp.c[3] = GF3_12::neg(p0);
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
                U320 acc = sum_linear_roots_scaled(flip_lin, flip_nlin, m_b_mont);
                for (int i = 0; i < flip_nd2; ++i) {
                    U320 fl(0);
                    uint32_t dp1 = flip_d2[i].first, dp0 = flip_d2[i].second;
                    if (dp1 == GF3_12::ONE) {
                        uint32_t dq0 = GF3_12::frob81(dp0);
                        fl = (dq0 == GF3_12::ZERO)
                                 ? U320(0)
                                 : fast_mul_mont(fast_log_linear(GF3_12::div(NEG_SIGMA, dq0)), m_inv81_mont);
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

        // 4. Fallback 3: recurse on flip's 2-smooth factors
        if (flip_is_2smooth && depth < 2) {
            bool ok = true;
            U320 acc = sum_linear_roots_scaled(flip_lin, flip_nlin, m_b_mont);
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
            0x1639182736455667ULL ^ (prom_tid.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL));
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

    U320 log_deg2(const Poly12& P_in) const {
        U320 res;
        if (try_log_deg2_recursive(P_in, 0, res)) return res;
        if (try_deg2_promote(P_in, 16, res)) return res;
        throw std::runtime_error("Char3_163Descent::log_deg2 failed after 16 degree-3 promotion attempts");
    }

    // ========================================================================
    // Degree D -> D-1 over GF(3^12) (D in {3, 4}) for h0 = sigma, h1 = Y^2 + Y
    //   tilde(F)(Y) = sum_{i=0..M} f_i * sigma^i * h1(Y)^(M - i)
    // ========================================================================
    template <int D>
    std::optional<U320> try_log_degD_over12(
        const Poly12& P_in, int parallel_threads = 1) const {
        static_assert(D == 3 || D == 4);
        constexpr int M_DEG = D - 1;
        constexpr int DIM = 3 * D;

        Poly12 P = P_in.monic();
        CHAR3_REQUIRE(P.deg() == D, "try_log_degD_over12 (163): polynomial degree mismatch");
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
            SmallPoly12 hi_sm[D];
            for (int i = 0; i < D; ++i) {
                for (int k = 0; k < D; ++k) yi_modQ[i][k] = GF3_12::ZERO;
                yi_modQ[i][i] = GF3_12::ONE;
                Poly12 hi_p = Poly12::scalar_mul(h1_pows[M_DEG - i], sigma_pows[i]);
                hi_sm[i] = SmallPoly12::from_poly12(hi_p);
                Poly12 hm = Poly12::mod(hi_p, Q);
                for (int k = 0; k < D; ++k) hi_modQ[i][k] = (k <= hm.deg()) ? hm.c[k] : GF3_12::ZERO;
            }
            SmallPoly12 Q_sm = SmallPoly12::from_poly12(Q);

            uint32_t eb_arr[3] = {B.e81[0], B.e81[1], B.e81[2]};
            uint32_t eb81_arr[3] = {
                GF3_12::frob81(B.e81[0]), GF3_12::frob81(B.e81[1]), GF3_12::frob81(B.e81[2])
            };

            static std::atomic<uint64_t> degD_tid{0};
            thread_local std::mt19937_64 rng(
                0x163343434abcdef1ULL ^ (degD_tid.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL));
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
                    Char3_97Descent::poly_mul_modQ<D>(yi_modQ[i], tG, q_arr, yi_tG);
                    Char3_97Descent::poly_mul_modQ<D>(hi_modQ[i], G81, q_arr, hi_G81);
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
                int nb = Char3_97Descent::nullspace_gf81_fixed<DIM>(B, mat, basis);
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
                    CHAR3_REQUIRE(rem.is_zero(), "try_log_degD_over12 (163): Q did not divide Rnum");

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

                    U320 cof_sum = sum_linear_roots_scaled(cof_lin, cof_nlin, m_b_mont);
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

                    U320 lhs_sum = sum_linear_roots_scaled(lhs_lin_roots, n_lhs_lin, m_b_mont);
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

        std::stable_partition(tasks.begin(), tasks.end(), [](const ChildTask& t) { return t.poly.deg() == 3; });

        auto solve_child = [&](const Poly12& fp) -> U320 {
            if (fp.deg() == 1) return log_deg1(fp);
            if (fp.deg() == 2) return log_deg2(fp);
            if constexpr (D == 4) {
                if (fp.deg() == 3) return log_degD_over12<3>(fp, 1);
            }
            throw std::runtime_error("Char3_163Descent::solve_child: unexpected child polynomial degree");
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
                            if (tasks[idx].mult > 1) fl = U320::mul_mod(fl, U320(tasks[idx].mult), n_mod);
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
        CHAR3_REQUIRE(P.deg() == D, "find_deg4_relation (163): expected degree-4 polynomial");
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
        SmallPoly12 hi_sm[D];
        for (int i = 0; i < D; ++i) {
            for (int k = 0; k < D; ++k) yi_modQ[i][k] = GF3_12::ZERO;
            yi_modQ[i][i] = GF3_12::ONE;
            Poly12 hi_p = Poly12::scalar_mul(h1_pows[M_DEG - i], sigma_pows[i]);
            hi_sm[i] = SmallPoly12::from_poly12(hi_p);
            Poly12 hm = Poly12::mod(hi_p, Q);
            for (int k = 0; k < D; ++k) hi_modQ[i][k] = (k <= hm.deg()) ? hm.c[k] : GF3_12::ZERO;
        }
        SmallPoly12 Q_sm = SmallPoly12::from_poly12(Q);
        uint32_t eb_arr[3] = {B.e81[0], B.e81[1], B.e81[2]};
        uint32_t eb81_arr[3] = {
            GF3_12::frob81(B.e81[0]), GF3_12::frob81(B.e81[1]), GF3_12::frob81(B.e81[2])
        };

        static std::atomic<uint64_t> deg4_tid{0};
        thread_local std::mt19937_64 rng(
            0x163444444abcdef1ULL ^ (deg4_tid.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL));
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
                Char3_97Descent::poly_mul_modQ<D>(yi_modQ[i], tG, q_arr, yi_tG);
                Char3_97Descent::poly_mul_modQ<D>(hi_modQ[i], G81, q_arr, hi_G81);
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
            int nb = Char3_97Descent::nullspace_gf81_fixed<DIM>(B, mat, basis);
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
                CHAR3_REQUIRE(rem.is_zero(), "find_deg4_relation (163): Q did not divide Rnum");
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

    ClassicalSplit classical_special_q_gf729(
        const Poly6_163& Q_in, TargetMode mode, int parallel_threads = 1) const {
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
                static constexpr std::array<int, 2> CHK = {8, 6};
                if (!Poly6_163::fast_smooth_test(p, CHK)) return false;
            } else if (mode == TargetMode::TO_8) {
                static constexpr std::array<int, 4> CHK = {8, 7, 6, 5};
                if (!Poly6_163::fast_smooth_test(p, CHK)) return false;
            } else {
                static constexpr std::array<int, 6> CHK = {12, 10, 8, 9, 11, 7};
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
        const bool test_R_first = (D <= 5);

        auto build_R_real = [&](const Poly6_163& a_p, const Poly6_163& b_p, Poly6_163& R_real) -> bool {
            Poly6_163 tw0 = Poly6_163::add(Poly6_163::mul(a_p, u0), Poly6_163::mul(b_p, v0));
            Poly6_163 tw1 = Poly6_163::add(Poly6_163::mul(a_p, u1), Poly6_163::mul(b_p, v1));
            Poly6_163 w0 = tw0.coeff_cube();
            Poly6_163 w1 = tw1.coeff_cube();
            int d = std::max(w0.deg, w1.deg);
            if (d < 0 || d >= MAX_H6_POW) return false;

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
            R_real = Rw.coeff_frob9();
            return R_real.deg >= 0;
        };

        auto try_ab = [&](const Poly6_163& a_p, const Poly6_163& b_p, ClassicalSplit& out) -> bool {
            if (test_R_first) {
                Poly6_163 R_real;
                if (!build_R_real(a_p, b_p, R_real) || !verify_allowed(R_real)) return false;
                Poly6_163 L_cof = Poly6_163::add(Poly6_163::mul(a_p, u_cof), Poly6_163::mul(b_p, v_cof));
                if (L_cof.deg < 0 || !verify_allowed(L_cof)) return false;
                out.L_cof = L_cof;
                out.R_real = R_real;
                return true;
            }
            Poly6_163 L_cof = Poly6_163::add(Poly6_163::mul(a_p, u_cof), Poly6_163::mul(b_p, v_cof));
            if (L_cof.deg < 0 || !verify_allowed(L_cof)) return false;
            Poly6_163 R_real;
            if (!build_R_real(a_p, b_p, R_real) || !verify_allowed(R_real)) return false;
            out.L_cof = L_cof;
            out.R_real = R_real;
            return true;
        };

        ClassicalSplit split;
        static std::atomic<uint64_t> cq_call_id{0};
        uint64_t base_seed = 0x1636666777788889ULL ^
                             (cq_call_id.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL);

        if (parallel_threads <= 1) {
            for (uint16_t b0 = 0; b0 < GF729::Q; ++b0) {
                if (try_ab(Poly6_163::constant(GF729::ONE), Poly6_163::constant(b0), split)) return split;
            }
            std::mt19937_64 rng(base_seed);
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
                        if (try_ab(Poly6_163::constant(GF729::ONE), Poly6_163::constant(b0), loc)) {
                            std::lock_guard<std::mutex> lk(res_mtx);
                            if (!found_flag.exchange(true)) split = loc;
                            return;
                        }
                    }
                    std::mt19937_64 rng(base_seed ^ (uint64_t(t + 1) * 0xbf58476d1ce4e5b9ULL));
                    for (int tr = 0; tr < phase1_per_t && !found_flag.load(std::memory_order_relaxed); ++tr) {
                        uint16_t a0 = static_cast<uint16_t>(rng() % GF729::Q);
                        uint16_t b0 = static_cast<uint16_t>(rng() % GF729::Q);
                        Poly6_163 ap; ap.deg = 1; ap.c[0] = a0; ap.c[1] = GF729::ONE;
                        if (try_ab(ap, Poly6_163::constant(b0), loc)) {
                            std::lock_guard<std::mutex> lk(res_mtx);
                            if (!found_flag.exchange(true)) split = loc;
                            return;
                        }
                    }
                    for (int tr = 0; tr < phase2_per_t && !found_flag.load(std::memory_order_relaxed); ++tr) {
                        uint16_t a0 = static_cast<uint16_t>(rng() % GF729::Q);
                        uint16_t b0 = static_cast<uint16_t>(rng() % GF729::Q);
                        uint16_t b1 = static_cast<uint16_t>(rng() % GF729::QM1);
                        Poly6_163 ap; ap.deg = 1; ap.c[0] = a0; ap.c[1] = GF729::ONE;
                        Poly6_163 bp; bp.deg = 1; bp.c[0] = b0; bp.c[1] = b1;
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
            throw std::runtime_error("Char3_163Descent::classical_special_q_gf729 exhausted all search trials");
        }
        return split;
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
            U320 v = fast_log_linear(r[0]);
            return U320::add_mod(v, v, n_mod);
        }
        if (d == 3) return log_degD_over12<3>(P, parallel_threads);
        if (d == 4) {
            auto fac = Poly12::factor_over_subfield(P, 12);
            CHAR3_REQUIRE(fac.size() == 2 && fac[0].first.deg() == 2 && fac[0].second == 1,
                          "log_irred_gf729 (163): deg-4 did not split into 2 deg-2 factors");
            U320 v = log_deg2(fac[0].first);
            return U320::add_mod(v, v, n_mod);
        }
        if (d == 6) {
            auto fac = Poly12::factor_over_subfield(P, 12);
            CHAR3_REQUIRE(fac.size() == 2 && fac[0].first.deg() == 3 && fac[0].second == 1,
                          "log_irred_gf729 (163): deg-6 did not split into 2 deg-3 factors");
            U320 v = log_degD_over12<3>(fac[0].first, parallel_threads);
            return U320::add_mod(v, v, n_mod);
        }
        if (d == 8) {
            auto fac = Poly12::factor_over_subfield(P, 12);
            CHAR3_REQUIRE(fac.size() == 2 && fac[0].first.deg() == 4 && fac[0].second == 1,
                          "log_irred_gf729 (163): deg-8 did not split into 2 deg-4 factors");
            U320 v = log_degD_over12<4>(fac[0].first, parallel_threads);
            return U320::add_mod(v, v, n_mod);
        }

        TargetMode mode = (d <= 7)  ? TargetMode::TO_A4
                        : (d <= 12) ? TargetMode::TO_8
                                    : TargetMode::TO_12;
        auto t0 = std::chrono::steady_clock::now();
        ClassicalSplit sp = classical_special_q_gf729(Poly6_163::from_poly12(P), mode, parallel_threads);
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
    // Layer 1 + Batched Layer 2/3 Individual-Log Engine for char3-163
    //   Layer 1: CF split over GF(3^6)[X] (deg <= 81 -> 20-smooth) with short
    //            cost-scored window (~1.2s max) to avoid expensive deg 19-20 clusters!
    //   Layer 2: Wave-parallel Classical Special-Q expansion (deg 5, 7 -> A4,
    //            deg 9..12 -> <= 8, deg 13..20 -> <= 12)
    //   Layer 3: Galois-deduplicated batched Phase B1 (deg 4) + Phase B2 (deg 3 + deg 2)
    //            in a single zero-barrier dynamic work queue across all CPU cores!
    // ========================================================================
    U320 individual_log(const Poly12& z_in, int nthreads = 0, bool verbose = true,
                        int64_t l1_window_ms = 1200, int fast_accept_cost = 3500) const {
        if (nthreads <= 0) {
            nthreads = static_cast<int>(std::thread::hardware_concurrency());
            if (nthreads < 1) nthreads = 1;
            if (nthreads > 64) nthreads = 64;
        } else if (nthreads > 256) {
            nthreads = 256;
        }
        if (l1_window_ms < 0) l1_window_ms = 0;
        if (fast_accept_cost < 0) fast_accept_cost = 0;
        Poly6_163 z0 = Poly6_163::from_poly12(Poly12::mod(z_in, rep.I_poly));
        CHAR3_REQUIRE(z0.deg >= 0, "Char3_163Descent::individual_log: zero input element");
        if (z0.deg == 0) return U320(0);

        std::vector<uint16_t> lin_roots;
        std::vector<U320> lin_logs;
        for (uint16_t g6 = 0; g6 < GF729::QM1 && lin_roots.size() < 64; ++g6) {
            uint32_t g12 = GF729::to12(g6);
            if (rep.orbit_id[g12] < 0) continue;
            lin_roots.push_back(g6);
            lin_logs.push_back(fast_log_linear(g12));
        }

        // 20-smooth check + empirical tree-cost estimate (in ~ms)
        auto score_layer1_poly = [&](const Poly6_163& f, int& out_cost,
                                     std::vector<std::pair<Poly12, int>>& out_fac) -> bool {
            if (f.deg > 20) {
                static constexpr std::array<int, 10> L1_CHECK = {20, 18, 16, 15, 14, 12, 19, 17, 13, 11};
                if (!Poly6_163::fast_smooth_test(f, L1_CHECK)) return false;
            }
            auto fac = Poly12::factor_over_subfield(f.to_poly12(), 6);
            static constexpr int DEG_COST[21] = {
                0, 0, 0, 2, 1, 55, 2, 130, 40, 280, 320, 350, 400,
                700, 800, 900, 1050, 1350, 1600, 2000, 2400
            };
            int cost = 0;
            for (const auto& [fp, mult] : fac) {
                int df = fp.deg();
                if (df > 20) return false;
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
        Poly6_163 win_r, win_t;
        std::vector<std::pair<Poly12, int>> win_fac_r, win_fac_t;
        U320 win_shift_log(0);
        int best_cost = 1 << 30;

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
                uint64_t local_iter = 0;
                Poly6_163::HalfXgcdTrace xgcd_trace;

                while (!stop_flag.load(std::memory_order_relaxed)) {
                    if ((++local_iter & 15u) == 0) {
                        int64_t fh = first_hit_ms.load(std::memory_order_relaxed);
                        if (fh > 0) {
                            int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t_l1).count();
                            if (now_ms - fh >= l1_window_ms) {
                                stop_flag.store(true, std::memory_order_relaxed);
                                break;
                            }
                        }
                    }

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

                    // Single-pass half-XGCD: record compact quotients while finding r1;
                    // recover t1 from quotient trace on smooth r1 hits with zero re-division!
                    Poly6_163 r1 = Poly6_163::half_xgcd_r1(I6, cur, 81, xgcd_trace);
                    int cr = 0, ct = 0;
                    std::vector<std::pair<Poly12, int>> fac_r_cand, fac_t_cand;
                    if (r1.deg > 0 && score_layer1_poly(r1, cr, fac_r_cand)) {
                        Poly6_163 t1 = Poly6_163::replay_t1_from_trace(xgcd_trace);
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
                            if (l1_window_ms == 0 || best_cost <= fast_accept_cost) {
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
        CHAR3_REQUIRE(best_cost < (1 << 30), "Char3_163Descent::individual_log: Layer 1 failed to find split");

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
            Poly6_163 poly;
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
                CHAR3_REQUIRE(nr == 2, "individual_log (163): deg-2 GF(729) irred failed to split");
                U320 w2 = U320::add_mod(w, w, n_mod);
                total_log = U320::add_mod(total_log, fast_mul(w2, fast_log_linear(r[0])), n_mod);
            } else if (d == 3) {
                add_weighted_poly(deg3_map, P, w);
            } else if (d == 4) {
                auto fac = Poly12::factor_over_subfield(P, 12);
                CHAR3_REQUIRE(fac.size() == 2 && fac[0].first.deg() == 2 && fac[0].second == 1,
                              "individual_log (163): deg-4 GF(729) irred did not split into 2 deg-2");
                add_weighted_poly(deg2_map, fac[0].first, U320::add_mod(w, w, n_mod));
            } else if (d == 6) {
                auto fac = Poly12::factor_over_subfield(P, 12);
                CHAR3_REQUIRE(fac.size() == 2 && fac[0].first.deg() == 3 && fac[0].second == 1,
                              "individual_log (163): deg-6 GF(729) irred did not split into 2 deg-3");
                add_weighted_poly(deg3_map, fac[0].first, U320::add_mod(w, w, n_mod));
            } else if (d == 8) {
                auto fac = Poly12::factor_over_subfield(P, 12);
                CHAR3_REQUIRE(fac.size() == 2 && fac[0].first.deg() == 4 && fac[0].second == 1,
                              "individual_log (163): deg-8 GF(729) irred did not split into 2 deg-4");
                add_weighted_poly(deg4_map, fac[0].first, U320::add_mod(w, w, n_mod));
            } else {
                cq_queue.push_back({Poly6_163::from_poly12(P), w});
            }
        };

        for (const auto& [fp, mult] : fac_r) ingest_gf729_factor(fp, U320(static_cast<uint64_t>(mult)));
        for (const auto& [fp, mult] : fac_t) {
            ingest_gf729_factor(fp, U320::sub_mod(U320(0), U320(static_cast<uint64_t>(mult)), n_mod));
        }

        auto cq_mode_for = [](int d) {
            return (d <= 7)  ? TargetMode::TO_A4
                 : (d <= 12) ? TargetMode::TO_8
                             : TargetMode::TO_12;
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
            std::vector<CqNode> heavy, batch;
            for (auto& node : cq_queue) {
                if (node.poly.deg >= 11) heavy.push_back(std::move(node));
                else batch.push_back(std::move(node));
            }
            cq_queue.clear();

            for (const auto& node : heavy) {
                auto sp = classical_special_q_gf729(node.poly, cq_mode_for(node.poly.deg), nthreads);
                ++cq_count;
                ingest_split(sp, node.weight);
            }
            if (!heavy.empty()) {
                for (auto& b : batch) cq_queue.push_back(std::move(b));
                continue;
            }
            if (batch.size() <= 4 || nthreads <= 1) {
                for (const auto& node : batch) {
                    auto sp = classical_special_q_gf729(node.poly, cq_mode_for(node.poly.deg), nthreads);
                    ++cq_count;
                    ingest_split(sp, node.weight);
                }
            } else {
                std::sort(batch.begin(), batch.end(),
                          [](const CqNode& a, const CqNode& b) { return a.poly.deg > b.poly.deg; });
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
                                splits[idx] = classical_special_q_gf729(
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
                                throw std::runtime_error("Char3_163Descent: find_deg4_relation exhausted trials");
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
                            U320 lhs_lin_sum = sum_linear_roots_scaled(lhs_lins, n_lhs_lin, m_b_mont);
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
                                U320 cof_lin_sum = sum_linear_roots_scaled(cof_lins, n_cof_lin, m_b_mont);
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

struct Char3_163CliOptions {
    std::string fb_path = "fb_char3_163.bin";
    std::string qx_hex;
    std::string qy_hex;
    std::string sign_handle;
    std::string sign_round;
    bool self_test = false;
    bool serve_mode = false;
    int nthreads = 0;
    int64_t l1_window_ms = 1200;
    int fast_cost = 3500;
};

inline bool parse_char3_163_int_arg(const char* s, int64_t min_v, int64_t max_v, int64_t& out) {
    if (!s || !*s) return false;
    char* end = nullptr;
    errno = 0;
    long long v = std::strtoll(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < min_v || v > max_v) return false;
    out = static_cast<int64_t>(v);
    return true;
}

inline bool parse_char3_163_cli(
    int argc, const char* const* argv, Char3_163CliOptions& opts, std::string& err_msg) {
    opts = Char3_163CliOptions{};
    err_msg.clear();
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--fb") {
            if (i + 1 >= argc) { err_msg = "--fb requires a path"; return false; }
            opts.fb_path = argv[++i];
        } else if (arg == "--qx") {
            if (i + 1 >= argc) { err_msg = "--qx requires a hex value"; return false; }
            opts.qx_hex = argv[++i];
        } else if (arg == "--qy") {
            if (i + 1 >= argc) { err_msg = "--qy requires a hex value"; return false; }
            opts.qy_hex = argv[++i];
        } else if (arg == "--threads") {
            int64_t v = 0;
            if (i + 1 >= argc || !parse_char3_163_int_arg(argv[i + 1], 0, 256, v)) {
                err_msg = "--threads requires an integer in [0, 256]";
                return false;
            }
            opts.nthreads = static_cast<int>(v);
            ++i;
        } else if (arg == "--l1-window-ms") {
            int64_t v = 0;
            if (i + 1 >= argc || !parse_char3_163_int_arg(argv[i + 1], 0, 600000, v)) {
                err_msg = "--l1-window-ms requires an integer in [0, 600000]";
                return false;
            }
            opts.l1_window_ms = v;
            ++i;
        } else if (arg == "--fast-cost") {
            int64_t v = 0;
            if (i + 1 >= argc || !parse_char3_163_int_arg(argv[i + 1], 0, 1000000, v)) {
                err_msg = "--fast-cost requires an integer in [0, 1000000]";
                return false;
            }
            opts.fast_cost = static_cast<int>(v);
            ++i;
        } else if (arg == "--handle") {
            if (i + 1 >= argc) { err_msg = "--handle requires a value"; return false; }
            opts.sign_handle = argv[++i];
        } else if (arg == "--round") {
            if (i + 1 >= argc) { err_msg = "--round requires a value"; return false; }
            opts.sign_round = argv[++i];
        } else if (arg == "--self-test") {
            opts.self_test = true;
        } else if (arg == "--serve") {
            opts.serve_mode = true;
        } else {
            err_msg = "Unknown argument '" + arg + "'";
            return false;
        }
    }
    if (opts.sign_round.empty() != opts.sign_handle.empty()) {
        err_msg = "--round and --handle must either both be provided or both be omitted";
        return false;
    }
    if (!opts.self_test && !opts.serve_mode && (opts.qx_hex.empty() || opts.qy_hex.empty())) {
        err_msg = "missing mode (--self-test, --serve, or --qx/--qy)";
        return false;
    }
    return true;
}

} // namespace char3
