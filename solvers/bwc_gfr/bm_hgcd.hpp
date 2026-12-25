// Clean-room MIT opt-in Half-GCD Berlekamp-Massey over GF(r) (any odd prime r < 2^(64*N)).
// Pure C++20/C++17 header using bwc_gfr::MontCtxN<N> (zero external dependencies).
//
// Polynomial multiplication uses:
//   - Schoolbook basecase (min(na, nb) <= 32)
//   - Karatsuba (min(na, nb) < 128, or N > 6 / length > 2^23)
//   - Exact multi-prime 60-bit NTT + Garner CRT (O(n log n), 14 primes = 840 bits
//     for U384 up to 2^22 terms, 2^24-smooth roots, zero external libs!)
//
// Matches berlekamp_massey_gfr_n's exact normalized convention:
//   C[0] == 1, length L + 1 (preserving trailing zeros when C[L] == 0, critical for
//   singular-matrix Wiedemann Jordan blocks M^d * w == 0!), such that
//   sum_{i=0}^L C[i] * s[k - i] == 0 for all L <= k < s.size().
#pragma once

#include "gfr_field_n.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace bwc_gfr {

namespace detail_ntt {

struct NttPrime {
    uint64_t p;
    uint64_t g;
};

// 14 distinct 60-bit primes p = k * 2^24 + 1 (total product = 840.00 bits > 2*384 + 24 = 792 bits).
// Sorted descending with p_0 < 2 * p_13 for branchless Garner reduction.
static constexpr size_t MAX_NTT_PRIMES = 14u;
static constexpr NttPrime NTT_PRIMES[MAX_NTT_PRIMES] = {
    {1152921504556515329ULL, 3ULL},
    {1152921504204193793ULL, 3ULL},
    {1152921503952535553ULL, 3ULL},
    {1152921503432441857ULL, 5ULL},
    {1152921503080120321ULL, 17ULL},
    {1152921502744576001ULL, 3ULL},
    {1152921501620502529ULL, 7ULL},
    {1152921501268180993ULL, 10ULL},
    {1152921501234626561ULL, 6ULL},
    {1152921501033299969ULL, 3ULL},
    {1152921500680978433ULL, 3ULL},
    {1152921499909226497ULL, 5ULL},
    {1152921499724677121ULL, 3ULL},
    {1152921499271692289ULL, 3ULL},
};

static_assert(NTT_PRIMES[0].p < (1ULL << 60), "NTT primes must be < 2^60");
static_assert(NTT_PRIMES[0].p < 2ULL * NTT_PRIMES[MAX_NTT_PRIMES - 1].p,
              "NTT primes must satisfy p_0 < 2 * p_last");

inline uint64_t mulmod64(uint64_t a, uint64_t b, uint64_t p) {
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) % p);
}

inline uint64_t powmod64(uint64_t a, uint64_t e, uint64_t p) {
    uint64_t r = 1ULL;
    a %= p;
    while (e) {
        if (e & 1ULL) r = mulmod64(r, a, p);
        a = mulmod64(a, a, p);
        e >>= 1;
    }
    return r;
}

// Division-free 64-bit Montgomery context for p < 2^60 (R = 2^64).
// All hot-loop arithmetic uses only 128-bit multiplies & shifts (zero hardware division).
struct NttMont64 {
    uint64_t p;
    uint64_t inv; // -p^(-1) mod 2^64
    uint64_t r1;  // 2^64 mod p
    uint64_t r2;  // 2^128 mod p

    static NttMont64 make(uint64_t p) {
        uint64_t x = 1ULL;
        for (int i = 0; i < 6; ++i) x *= (2ULL - p * x);
        const uint64_t inv = 0ULL - x;
        const uint64_t r1 = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) % p);
        const uint64_t r2 = mulmod64(r1, r1, p);
        return {p, inv, r1, r2};
    }

    // Valid for any a < 2^64, b < p < 2^60: t + m*p < 2^125 < 2^128, output in [0, p).
    inline uint64_t mont_mul(uint64_t a, uint64_t b) const {
        const unsigned __int128 t = static_cast<unsigned __int128>(a) * b;
        const uint64_t m = static_cast<uint64_t>(t) * inv;
        const unsigned __int128 u = t + static_cast<unsigned __int128>(m) * p;
        const uint64_t r = static_cast<uint64_t>(u >> 64);
        return (r >= p) ? (r - p) : r;
    }

    inline uint64_t to_mont(uint64_t a) const { return mont_mul(a, r2); }
};

inline void ntt_inplace_mont(std::vector<uint64_t>& a, bool invert,
                             const NttMont64& m, uint64_t g) {
    const size_t n = a.size();
    const uint64_t p = m.p;
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        uint64_t wlen = powmod64(g, (p - 1ULL) / static_cast<uint64_t>(len), p);
        if (invert) wlen = powmod64(wlen, p - 2ULL, p);
        const uint64_t wlen_m = m.to_mont(wlen);
        const size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len) {
            uint64_t w = m.r1;
            for (size_t j = 0; j < half; ++j) {
                const uint64_t u = a[i + j];
                const uint64_t v = m.mont_mul(a[i + j + half], w);
                const uint64_t s = u + v;
                a[i + j] = (s >= p) ? (s - p) : s;
                a[i + j + half] = (u >= v) ? (u - v) : (u + p - v);
                w = m.mont_mul(w, wlen_m);
            }
        }
    }
    if (invert) {
        // Multiplying Mont-form output by STANDARD-form inv_n cancels R and exits Mont form!
        const uint64_t inv_n = powmod64(static_cast<uint64_t>(n), p - 2ULL, p);
        for (uint64_t& x : a) x = m.mont_mul(x, inv_n);
    }
}

template <size_t N>
inline uint64_t uintn_to_mont_p(const UIntN<N>& x, const NttMont64& m, const uint64_t* pow64_r2) {
    uint64_t acc = 0ULL;
    for (size_t i = 0; i < N; ++i) {
        if (x.w[i] != 0ULL) {
            const uint64_t term = m.mont_mul(x.w[i], pow64_r2[i]);
            acc += term;
            if (acc >= m.p) acc -= m.p;
        }
    }
    return acc;
}

template <size_t N>
inline size_t uintn_bitlen(const UIntN<N>& x) {
    for (size_t i = N; i-- > 0;) {
        if (x.w[i] != 0ULL) {
            return i * 64u + static_cast<size_t>(64 - __builtin_clzll(x.w[i]));
        }
    }
    return 0u;
}

template <size_t N>
inline UIntN<N> uintn_from_u64_mod(const MontCtxN<N>& f, uint64_t v) {
    // If any upper limb of f.mod is nonzero, f.mod >= 2^64 > v.
    for (size_t i = 1; i < N; ++i) {
        if (f.mod.w[i] != 0ULL) return UIntN<N>::from_u64(v);
    }
    return UIntN<N>::from_u64(v % f.mod.w[0]);
}

template <size_t N>
inline std::vector<UIntN<N>> poly_mul_ntt_crt(
    const MontCtxN<N>& f,
    const UIntN<N>* a, size_t na,
    const UIntN<N>* b, size_t nb)
{
    if (na == 0 || nb == 0) return {};
    constexpr size_t MAX_NTT_LEN = size_t{1} << 24;
    if (na > MAX_NTT_LEN || nb > MAX_NTT_LEN || na - 1u > MAX_NTT_LEN - nb) {
        throw std::invalid_argument("poly_mul_ntt_crt: output length exceeds 2^24 NTT limit");
    }
    const size_t out_len = na + nb - 1u;
    size_t ntt_n = 1;
    while (ntt_n < out_len) ntt_n <<= 1;

    // Select exact minimum number of ~60-bit primes covering min(na,nb) * (mod-1)^2.
    // Every NTT_PRIMES[k].p > 1.1529e18 > 2^59.999, so K primes strictly exceed 2^(59.9*K).
    const size_t mod_bits = uintn_bitlen(f.mod);
    const size_t min_ab = std::min(na, nb);
    size_t log_min = 0u;
    for (size_t t = min_ab; t > 0u; t >>= 1) ++log_min;
    const size_t need_bits = 2u * mod_bits + log_min + 2u;
    size_t K = (need_bits + 58u) / 59u;
    if (K == 0u) K = 1u;
    if (K > MAX_NTT_PRIMES) {
        throw std::invalid_argument("poly_mul_ntt_crt: modulus/length exceeds 840-bit CRT capacity");
    }

    // Precompute standard (non-Montgomery) inputs once.
    std::vector<UIntN<N>> a_std(na), b_std(nb);
    for (size_t i = 0; i < na; ++i) a_std[i] = f.from_mont(a[i]);
    for (size_t i = 0; i < nb; ++i) b_std[i] = f.from_mont(b[i]);

    // Precompute 64-bit Montgomery contexts & run K independent division-free NTTs.
    NttMont64 mctx[MAX_NTT_PRIMES];
    std::vector<std::vector<uint64_t>> res_mod(K);
    std::vector<uint64_t> fa(ntt_n), fb(ntt_n);
    for (size_t k = 0; k < K; ++k) {
        const uint64_t p = NTT_PRIMES[k].p;
        const uint64_t g = NTT_PRIMES[k].g;
        mctx[k] = NttMont64::make(p);
        uint64_t pow64_r2[N];
        pow64_r2[0] = mctx[k].r2; // mont(2^64 * 2^0)
        for (size_t l = 1; l < N; ++l) {
            pow64_r2[l] = mctx[k].mont_mul(pow64_r2[l - 1], mctx[k].r2); // * 2^64
        }
        std::fill(fa.begin(), fa.end(), 0ULL);
        std::fill(fb.begin(), fb.end(), 0ULL);
        for (size_t i = 0; i < na; ++i) fa[i] = uintn_to_mont_p(a_std[i], mctx[k], pow64_r2);
        for (size_t i = 0; i < nb; ++i) fb[i] = uintn_to_mont_p(b_std[i], mctx[k], pow64_r2);
        ntt_inplace_mont(fa, false, mctx[k], g);
        ntt_inplace_mont(fb, false, mctx[k], g);
        for (size_t i = 0; i < ntt_n; ++i) fa[i] = mctx[k].mont_mul(fa[i], fb[i]);
        ntt_inplace_mont(fa, true, mctx[k], g); // exits Mont form -> standard [0, p)
        res_mod[k].assign(fa.begin(), fa.begin() + static_cast<std::ptrdiff_t>(out_len));
    }

    // Precompute Mont-form Garner inverses and prefix products prod_mont[k] = prod_{j<k} p_j * R mod r.
    uint64_t inv_p_mont[MAX_NTT_PRIMES][MAX_NTT_PRIMES] = {};
    UIntN<N> prod_mont[MAX_NTT_PRIMES];
    UIntN<N> cur_prod = f.one;
    for (size_t k = 0; k < K; ++k) {
        prod_mont[k] = cur_prod;
        const uint64_t pk = NTT_PRIMES[k].p;
        for (size_t j = 0; j < k; ++j) {
            inv_p_mont[k][j] = mctx[k].to_mont(powmod64(NTT_PRIMES[j].p % pk, pk - 2ULL, pk));
        }
        const UIntN<N> pk_mont = f.to_mont(uintn_from_u64_mod(f, pk));
        cur_prod = f.mul(cur_prod, pk_mont);
    }

    // Division-free Garner CRT into (N+1)-limb accumulator (sum < 14*2^60*2^(64*N) < 2^(64*(N+1))),
    // reduced with ONLY 2 Montgomery multiplications per output coefficient!
    std::vector<UIntN<N>> out(out_len, UIntN<N>::zero());
    uint64_t d[MAX_NTT_PRIMES];
    for (size_t i = 0; i < out_len; ++i) {
        uint64_t acc[N + 1];
        for (size_t l = 0; l <= N; ++l) acc[l] = 0ULL;
        for (size_t k = 0; k < K; ++k) {
            const uint64_t pk = NTT_PRIMES[k].p;
            const NttMont64& mk = mctx[k];
            uint64_t t = res_mod[k][i];
            for (size_t j = 0; j < k; ++j) {
                const uint64_t dj = (d[j] >= pk) ? (d[j] - pk) : d[j];
                t = (t >= dj) ? (t - dj) : (t + pk - dj);
                t = mk.mont_mul(t, inv_p_mont[k][j]); // standard * mont -> standard [0, pk)
            }
            d[k] = t;
            if (t != 0ULL) {
                uint64_t carry = 0ULL;
                const UIntN<N>& pm = prod_mont[k];
                for (size_t l = 0; l < N; ++l) {
                    const unsigned __int128 cur =
                        static_cast<unsigned __int128>(t) * pm.w[l] + acc[l] + carry;
                    acc[l] = static_cast<uint64_t>(cur);
                    carry = static_cast<uint64_t>(cur >> 64);
                }
                acc[N] += carry;
            }
        }
        // acc = acc_lo + acc_hi * 2^(64*N) == (sum d_k prod_k) * R (mod f.mod)
        // Contract: MontCtxN<N>::mul(x, y) is exact for any x < 2^(64*N) when y < f.mod (here y = f.one).
        UIntN<N> acc_lo{};
        for (size_t l = 0; l < N; ++l) acc_lo.w[l] = acc[l];
        UIntN<N> r_lo = f.mul(acc_lo, f.one); // acc_lo * R * R^-1 = acc_lo mod f.mod
        if (acc[N] != 0ULL) {
            const UIntN<N> r_hi = f.mul(uintn_from_u64_mod(f, acc[N]), f.r2); // acc_hi * R mod f.mod
            r_lo = f.add(r_lo, r_hi);
        }
        out[i] = r_lo;
    }
    return out;
}

} // namespace detail_ntt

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
    const size_t min_n = std::min(na, nb);
    if (min_n <= 32) {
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
    // Use exact O(n log n) multi-prime NTT + Garner CRT when large enough and within 2^23 limit.
    if (N <= 6u && min_n >= 128u && (na + nb - 1u) <= (1u << 23)) {
        r.c = detail_ntt::poly_mul_ntt_crt(f, a, na, b, nb);
        r.trim();
        return r;
    }
    // Balanced Karatsuba fallback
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
                rem.c[static_cast<size_t>(i + j)] =
                    f.sub(rem.c[static_cast<size_t>(i + j)], f.mul(coef, b.c[static_cast<size_t>(j)]));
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
    Mat2x2<N> Q;
    Q.m01.c = {f.one};
    Q.m10.c = {f.one};
    Q.m11 = poly_sub(f, {}, q);
    Mat2x2<N> M12 = mat_mul(f, Q, M1);
    a = std::move(b);
    b = std::move(r);
    if (b.deg() < m) return M12;

    const int k = 2 * m - a.deg();
    if (k <= 0) return M12;
    PolyN<N> a2 = poly_shift_down(a, static_cast<size_t>(k));
    PolyN<N> b2 = poly_shift_down(b, static_cast<size_t>(k));
    Mat2x2<N> M2 = poly_hgcd(f, a2, b2);
    return mat_mul(f, M2, M12);
}

template <size_t N>
inline std::vector<UIntN<N>> bm_hgcd_gfr_n(const MontCtxN<N>& f, const std::vector<UIntN<N>>& s) {
    const size_t n2 = s.size();
    if (n2 == 0) return {f.one};
    if (n2 <= 128) return berlekamp_massey_gfr_n(f, s);

    PolyN<N> r0, r1;
    r0.c.assign(n2 + 1, UIntN<N>::zero());
    r0.c[n2] = f.one;
    r1.c = s;
    r1.trim();
    if (r1.is_zero()) return {f.one};

    const int half = static_cast<int>(n2 / 2);
    Mat2x2<N> T = Mat2x2<N>::identity(f);
    while (r1.deg() >= half) {
        if (r1.deg() > half + 16 && r0.deg() >= 2 * half && r0.deg() > 128) {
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
