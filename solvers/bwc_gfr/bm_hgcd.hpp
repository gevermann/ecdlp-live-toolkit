// Clean-room MIT opt-in Half-GCD Berlekamp-Massey over GF(r) (any odd prime r < 2^(64*N)).
// Pure C++20/C++17 header using bwc_gfr::MontCtxN<N> (zero external dependencies).
//
// Replaces O(L^2) scalar berlekamp_massey_gfr_n for large Wiedemann Krylov sequences:
//   - Polynomial multiplication: basecase (<=32) + Karatsuba (O(n^1.585))
//   - Extended GCD / Half-GCD over F_r[x]: O(M(n) log n)
//   - Matches berlekamp_massey_gfr_n's exact normalized convention: C[0] == 1, deg(C) == L,
//     sum_{i=0}^L C[i] * s[k - i] == 0 for all L <= k < s.size().
#pragma once

#include "gfr_field_n.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace bwc_gfr {

template <size_t N>
struct PolyN {
    using Uint = UIntN<N>;
    std::vector<Uint> c; // little-endian: c[i] is coeff of x^i

    void trim() {
        while (!c.empty() && c.back().is_zero()) c.pop_back();
    }
    int deg() const { return static_cast<int>(c.size()) - 1; }
    bool is_zero() const { return c.empty(); }
};

template <size_t N>
inline PolyN<N> poly_add(const MontCtxN<N>& f, const PolyN<N>& a, const PolyN<N>& b) {
    PolyN<N> r;
    const size_t n = std::max(a.c.size(), b.c.size());
    r.c.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const auto av = (i < a.c.size()) ? a.c[i] : UIntN<N>::zero();
        const auto bv = (i < b.c.size()) ? b.c[i] : UIntN<N>::zero();
        r.c[i] = f.add(av, bv);
    }
    r.trim();
    return r;
}

template <size_t N>
inline PolyN<N> poly_sub(const MontCtxN<N>& f, const PolyN<N>& a, const PolyN<N>& b) {
    PolyN<N> r;
    const size_t n = std::max(a.c.size(), b.c.size());
    r.c.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const auto av = (i < a.c.size()) ? a.c[i] : UIntN<N>::zero();
        const auto bv = (i < b.c.size()) ? b.c[i] : UIntN<N>::zero();
        r.c[i] = f.sub(av, bv);
    }
    r.trim();
    return r;
}

template <size_t N>
inline PolyN<N> poly_shift_up(const PolyN<N>& a, size_t k) {
    if (a.is_zero() || k == 0) return a;
    PolyN<N> r;
    r.c.assign(k + a.c.size(), UIntN<N>::zero());
    for (size_t i = 0; i < a.c.size(); ++i) r.c[i + k] = a.c[i];
    return r;
}

template <size_t N>
inline PolyN<N> poly_shift_down(const PolyN<N>& a, size_t k) {
    if (k >= a.c.size()) return {};
    PolyN<N> r;
    r.c.assign(a.c.begin() + static_cast<std::ptrdiff_t>(k), a.c.end());
    r.trim();
    return r;
}

template <size_t N>
inline PolyN<N> poly_mul_raw(const MontCtxN<N>& f, const UIntN<N>* a, size_t na,
                             const UIntN<N>* b, size_t nb) {
    PolyN<N> r;
    if (na == 0 || nb == 0) return r;
    if (std::min(na, nb) <= 32) {
        r.c.assign(na + nb - 1, UIntN<N>::zero());
        for (size_t i = 0; i < na; ++i) {
            if (a[i].is_zero()) continue;
            for (size_t j = 0; j < nb; ++j) {
                if (b[j].is_zero()) continue;
                r.c[i + j] = f.add(r.c[i + j], f.mul(a[i], b[j]));
            }
        }
        r.trim();
        return r;
    }
    // Balanced Karatsuba split
    const size_t m = std::max(na, nb) / 2;
    const size_t na0 = std::min(na, m), nb0 = std::min(nb, m);
    const size_t na1 = na - na0, nb1 = nb - nb0;
    PolyN<N> z0 = poly_mul_raw(f, a, na0, b, nb0);
    PolyN<N> z2 = poly_mul_raw(f, a + na0, na1, b + nb0, nb1);

    std::vector<UIntN<N>> sa(std::max(na0, na1)), sb(std::max(nb0, nb1));
    for (size_t i = 0; i < sa.size(); ++i) {
        const auto x0 = (i < na0) ? a[i] : UIntN<N>::zero();
        const auto x1 = (i < na1) ? a[na0 + i] : UIntN<N>::zero();
        sa[i] = f.add(x0, x1);
    }
    for (size_t i = 0; i < sb.size(); ++i) {
        const auto y0 = (i < nb0) ? b[i] : UIntN<N>::zero();
        const auto y1 = (i < nb1) ? b[nb0 + i] : UIntN<N>::zero();
        sb[i] = f.add(y0, y1);
    }
    PolyN<N> z1 = poly_mul_raw(f, sa.data(), sa.size(), sb.data(), sb.size());
    z1 = poly_sub(f, z1, z0);
    z1 = poly_sub(f, z1, z2);

    r.c.assign(na + nb - 1, UIntN<N>::zero());
    for (size_t i = 0; i < z0.c.size(); ++i) r.c[i] = f.add(r.c[i], z0.c[i]);
    for (size_t i = 0; i < z1.c.size(); ++i) {
        if (i + m < r.c.size()) r.c[i + m] = f.add(r.c[i + m], z1.c[i]);
    }
    for (size_t i = 0; i < z2.c.size(); ++i) {
        if (i + 2 * m < r.c.size()) r.c[i + 2 * m] = f.add(r.c[i + 2 * m], z2.c[i]);
    }
    r.trim();
    return r;
}

template <size_t N>
inline PolyN<N> poly_mul(const MontCtxN<N>& f, const PolyN<N>& a, const PolyN<N>& b) {
    return poly_mul_raw(f, a.c.data(), a.c.size(), b.c.data(), b.c.size());
}

template <size_t N>
inline PolyN<N> poly_mod_xn(PolyN<N> a, size_t n) {
    if (a.c.size() > n) a.c.resize(n);
    a.trim();
    return a;
}

template <size_t N>
inline PolyN<N> poly_rev(const PolyN<N>& a, size_t len) {
    PolyN<N> r;
    r.c.assign(len, UIntN<N>::zero());
    for (size_t i = 0; i < std::min(len, a.c.size()); ++i) r.c[len - 1 - i] = a.c[i];
    r.trim();
    return r;
}

// Compute a^{-1} mod x^n via Newton iteration (requires a[0] != 0).
template <size_t N>
inline PolyN<N> poly_inv_mod_xn(const MontCtxN<N>& f, const PolyN<N>& a, size_t n) {
    PolyN<N> g;
    g.c = {f.inv_mod(a.c[0])};
    PolyN<N> two;
    two.c = {f.add(f.one, f.one)};
    size_t k = 1;
    while (k < n) {
        const size_t k2 = std::min(2 * k, n);
        PolyN<N> ak = poly_mod_xn(a, k2);
        PolyN<N> t = poly_sub(f, two, poly_mod_xn(poly_mul(f, ak, g), k2));
        g = poly_mod_xn(poly_mul(f, g, t), k2);
        k = k2;
    }
    return g;
}

// Polynomial division with remainder: a = q * b + r, deg(r) < deg(b).
// Uses schoolbook for small quotients and Newton reversal for large ones.
template <size_t N>
inline void poly_divmod(const MontCtxN<N>& f, const PolyN<N>& a, const PolyN<N>& b,
                        PolyN<N>& q_out, PolyN<N>& r_out) {
    const int da = a.deg(), db = b.deg();
    if (db < 0) throw std::invalid_argument("poly_divmod: division by zero");
    if (da < db) {
        q_out = {};
        r_out = a;
        return;
    }
    const size_t qlen = static_cast<size_t>(da - db + 1);
    if (qlen <= 32 || static_cast<size_t>(db) <= 32) {
        PolyN<N> rem = a;
        q_out.c.assign(qlen, UIntN<N>::zero());
        const auto inv_lc = f.inv_mod(b.c.back());
        for (int i = da - db; i >= 0; --i) {
            const size_t hi = static_cast<size_t>(i + db);
            if (hi >= rem.c.size() || rem.c[hi].is_zero()) continue;
            const auto coef = f.mul(rem.c[hi], inv_lc);
            q_out.c[static_cast<size_t>(i)] = coef;
            for (int j = 0; j <= db; ++j) {
                rem.c[static_cast<size_t>(i + j)] = f.sub(rem.c[static_cast<size_t>(i + j)], f.mul(coef, b.c[static_cast<size_t>(j)]));
            }
        }
        q_out.trim();
        rem.trim();
        r_out = std::move(rem);
        return;
    }
    PolyN<N> ar = poly_rev(a, static_cast<size_t>(da + 1));
    PolyN<N> br = poly_rev(b, static_cast<size_t>(db + 1));
    PolyN<N> inv_br = poly_inv_mod_xn(f, br, qlen);
    PolyN<N> qr = poly_mod_xn(poly_mul(f, poly_mod_xn(ar, qlen), inv_br), qlen);
    q_out = poly_rev(qr, qlen);
    r_out = poly_sub(f, a, poly_mul(f, q_out, b));
}

template <size_t N>
struct Mat2x2 {
    PolyN<N> m00, m01, m10, m11;
    static Mat2x2 identity(const MontCtxN<N>& f) {
        Mat2x2 I;
        I.m00.c = {f.one};
        I.m11.c = {f.one};
        return I;
    }
};

template <size_t N>
inline Mat2x2<N> mat_mul(const MontCtxN<N>& f, const Mat2x2<N>& A, const Mat2x2<N>& B) {
    Mat2x2<N> C;
    C.m00 = poly_add(f, poly_mul(f, A.m00, B.m00), poly_mul(f, A.m01, B.m10));
    C.m01 = poly_add(f, poly_mul(f, A.m00, B.m01), poly_mul(f, A.m01, B.m11));
    C.m10 = poly_add(f, poly_mul(f, A.m10, B.m00), poly_mul(f, A.m11, B.m10));
    C.m11 = poly_add(f, poly_mul(f, A.m10, B.m01), poly_mul(f, A.m11, B.m11));
    return C;
}

template <size_t N>
inline void mat_apply(const MontCtxN<N>& f, const Mat2x2<N>& M,
                      PolyN<N>& a, PolyN<N>& b) {
    PolyN<N> na = poly_add(f, poly_mul(f, M.m00, a), poly_mul(f, M.m01, b));
    PolyN<N> nb = poly_add(f, poly_mul(f, M.m10, a), poly_mul(f, M.m11, b));
    a = std::move(na);
    b = std::move(nb);
}

// Standard Half-GCD: given deg(a) > deg(b), returns M such that applying M to (a, b)
// yields (a', b') with deg(a') >= m_deg and deg(b') < m_deg (where m_deg = deg(a)/2).
// Actually follows Thull-Yap / Moenck textbook HGCD with strict degree termination.
template <size_t N>
inline Mat2x2<N> poly_hgcd(const MontCtxN<N>& f, PolyN<N> a, PolyN<N> b) {
    const int da = a.deg();
    if (da < 0 || b.deg() >= da) throw std::invalid_argument("poly_hgcd: requires deg(a) > deg(b)");
    const int m = (da + 1) / 2;
    if (b.deg() < m || da <= 64) {
        Mat2x2<N> M = Mat2x2<N>::identity(f);
        while (b.deg() >= m) {
            PolyN<N> q, r;
            poly_divmod(f, a, b, q, r);
            // Update M := [[0, 1], [1, -q]] * M
            Mat2x2<N> nm;
            nm.m00 = M.m10;
            nm.m01 = M.m11;
            nm.m10 = poly_sub(f, M.m00, poly_mul(f, q, M.m10));
            nm.m11 = poly_sub(f, M.m01, poly_mul(f, q, M.m11));
            M = std::move(nm);
            a = std::move(b);
            b = std::move(r);
        }
        return M;
    }
    const size_t cut = static_cast<size_t>(m);
    PolyN<N> a0 = poly_shift_down(a, cut);
    PolyN<N> b0 = poly_shift_down(b, cut);
    Mat2x2<N> M1 = poly_hgcd(f, a0, b0);
    mat_apply(f, M1, a, b);
    if (b.deg() < m) return M1;

    PolyN<N> q, r;
    poly_divmod(f, a, b, q, r);
    // Q = [[0, 1], [1, -q]]
    Mat2x2<N> Q;
    Q.m01.c = {f.one};
    Q.m10.c = {f.one};
    Q.m11 = poly_sub(f, {}, q);
    Mat2x2<N> M12 = mat_mul(f, Q, M1);
    a = std::move(b);
    b = std::move(r);
    if (b.deg() < m) return M12;

    const int k = 2 * m - a.deg();
    if (k <= 0) {
        return M12;
    }
    PolyN<N> a2 = poly_shift_down(a, static_cast<size_t>(k));
    PolyN<N> b2 = poly_shift_down(b, static_cast<size_t>(k));
    Mat2x2<N> M2 = poly_hgcd(f, a2, b2);
    return mat_mul(f, M2, M12);
}

// Subquadratic Half-GCD Berlekamp-Massey matching berlekamp_massey_gfr_n's exact convention:
// Returns C with C[0] == 1, length L + 1 (preserving trailing zeros when C[L] == 0,
// required for singular-matrix Wiedemann Jordan blocks M^d * w == 0!), such that
// sum_{i=0}^L C[i] * s[k - i] == 0 for all L <= k < s.size().
//
// Note: Uses Karatsuba multiplication (no external NTT/FLINT deps), so currently slower than
// scalar berlekamp_massey_gfr_n up to L <= 4096. Kept opt-in until paired with NTT/FLINT.
template <size_t N>
inline std::vector<UIntN<N>> bm_hgcd_gfr_n(const MontCtxN<N>& f, const std::vector<UIntN<N>>& s) {
    const size_t n2 = s.size();
    if (n2 == 0) return {f.one};
    if (n2 <= 128) return berlekamp_massey_gfr_n(f, s);

    // Form R0 = x^{n2}, R1 = sum_{i=0}^{n2-1} s[i] * x^i (Padé / Euclidean BM dual)
    PolyN<N> r0, r1;
    r0.c.assign(n2 + 1, UIntN<N>::zero());
    r0.c[n2] = f.one;
    r1.c = s;
    r1.trim();
    if (r1.is_zero()) return {f.one};

    const int half = static_cast<int>(n2 / 2);
    Mat2x2<N> T = Mat2x2<N>::identity(f);
    while (r1.deg() >= half) {
        if (r1.deg() > half + 16 && r0.deg() > 128) {
            Mat2x2<N> M = poly_hgcd(f, r0, r1);
            mat_apply(f, M, r0, r1);
            T = mat_mul(f, M, T);
            if (r1.deg() < half) break;
        }
        PolyN<N> q, r;
        poly_divmod(f, r0, r1, q, r);
        Mat2x2<N> nm;
        nm.m00 = T.m10;
        nm.m01 = T.m11;
        nm.m10 = poly_sub(f, T.m00, poly_mul(f, q, T.m10));
        nm.m11 = poly_sub(f, T.m01, poly_mul(f, q, T.m11));
        T = std::move(nm);
        r0 = std::move(r1);
        r1 = std::move(r);
    }
    // Exact Padé invariant: T.m11(x) * S(x) ≡ r1(x) (mod x^{n2}).
    // Therefore C(x) * S(x) has zero coeffs for all deg in [L, n2 - 1] iff L = max(deg(C), deg(r1) + 1)!
    // Preserving trailing zeros up to length L + 1 is critical for singular Wiedemann (C[L] == 0).
    PolyN<N> C = T.m11;
    C.trim();
    if (C.is_zero() || C.c[0].is_zero()) {
        return berlekamp_massey_gfr_n(f, s);
    }
    const auto inv0 = f.inv_mod(C.c[0]);
    for (auto& coef : C.c) coef = f.mul(coef, inv0);
    const size_t deg_c = static_cast<size_t>(std::max(0, C.deg()));
    const size_t deg_r_plus1 = r1.is_zero() ? 0u : static_cast<size_t>(r1.deg() + 1);
    const size_t L = std::max(deg_c, deg_r_plus1);
    C.c.resize(L + 1u, UIntN<N>::zero());
    return C.c;
}

} // namespace bwc_gfr
