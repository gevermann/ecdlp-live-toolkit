// Clean-room MIT generalized GF(r) Montgomery arithmetic for odd primes r < 2^(64*N),
// plus zero-multiply 2-bucket Phi_6 SpMV (for MNT6-159 C_6 folding) and batched AoS
// multi-column Krylov/Wiedemann solvers.
//
// Targets covered out of the box:
//   - U192 / MontCtx192 (N=3): mnt6-159 (158-bit R), up to 192-bit primes
//   - U384 / MontCtx384 (N=6): ss-384   (382-bit N), up to 384-bit primes
// Existing U128 / MontCtx128 in gfr_field.hpp remains unchanged.
#pragma once

#include "gfr_field.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace bwc_gfr {

template <size_t N>
struct UIntN {
    static_assert(N >= 1, "UIntN requires N >= 1");
    uint64_t w[N];

    BWC_HD static UIntN zero() {
        UIntN z{};
        for (size_t i = 0; i < N; ++i) z.w[i] = 0ULL;
        return z;
    }

    BWC_HD static UIntN one() {
        UIntN z = zero();
        z.w[0] = 1ULL;
        return z;
    }

    BWC_HD static UIntN from_u64(uint64_t x) {
        UIntN z = zero();
        z.w[0] = x;
        return z;
    }

    BWC_HD bool is_zero() const {
        uint64_t acc = 0ULL;
        for (size_t i = 0; i < N; ++i) acc |= w[i];
        return acc == 0ULL;
    }

    BWC_HD bool is_one() const {
        if (w[0] != 1ULL) return false;
        for (size_t i = 1; i < N; ++i) {
            if (w[i] != 0ULL) return false;
        }
        return true;
    }

    BWC_HD bool eq(const UIntN& o) const {
        for (size_t i = 0; i < N; ++i) {
            if (w[i] != o.w[i]) return false;
        }
        return true;
    }

    BWC_HD static int cmp(const UIntN& a, const UIntN& b) {
        for (size_t i = N; i-- > 0;) {
            if (a.w[i] != b.w[i]) return a.w[i] < b.w[i] ? -1 : 1;
        }
        return 0;
    }

    static UIntN from_hex(const std::string& raw) {
        std::string s = raw;
        if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s = s.substr(2);
        std::string clean;
        for (char c : s) {
            if (c == '_' || c == ' ' || c == '\t') continue;
            clean.push_back(c);
        }
        if (clean.empty()) throw std::invalid_argument("UIntN::from_hex: empty string");
        UIntN out = zero();
        for (char c : clean) {
            uint64_t d = 0;
            if (c >= '0' && c <= '9') d = static_cast<uint64_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<uint64_t>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') d = static_cast<uint64_t>(10 + c - 'A');
            else throw std::invalid_argument("UIntN::from_hex: invalid hex char");
            if (out.w[N - 1] >> 60) {
                throw std::overflow_error("UIntN::from_hex: exceeds limb width");
            }
            for (size_t i = N - 1; i > 0; --i) {
                out.w[i] = (out.w[i] << 4) | (out.w[i - 1] >> 60);
            }
            out.w[0] = (out.w[0] << 4) | d;
        }
        return out;
    }

    std::string to_hex() const {
        static constexpr char HEX[] = "0123456789abcdef";
        if (is_zero()) return "0x0";
        std::string out;
        bool started = false;
        for (size_t i = N; i-- > 0;) {
            for (int shift = 60; shift >= 0; shift -= 4) {
                unsigned d = static_cast<unsigned>((w[i] >> shift) & 0xfULL);
                if (!started && d == 0u) continue;
                started = true;
                out.push_back(HEX[d]);
            }
        }
        return "0x" + out;
    }
};

using U192 = UIntN<3>;
using U384 = UIntN<6>;

template <size_t N>
struct MontCtxN {
    using Uint = UIntN<N>;
    Uint mod;     // odd modulus r < 2^(64*N), r >= 3
    uint64_t inv; // -r^(-1) mod 2^64
    Uint one;     // R mod r = 2^(64*N) mod r
    Uint r2;      // R^2 mod r = 2^(128*N) mod r

    static MontCtxN make(const Uint& m) {
        bool ge3 = (m.w[0] >= 3ULL);
        for (size_t i = 1; i < N; ++i) {
            if (m.w[i] != 0ULL) ge3 = true;
        }
        if (!ge3) throw std::invalid_argument("MontCtxN: modulus must be >= 3");
        if ((m.w[0] & 1ULL) == 0ULL) throw std::invalid_argument("MontCtxN: modulus must be odd");

        MontCtxN ctx{};
        ctx.mod = m;
        uint64_t x = 1ULL;
        for (int i = 0; i < 6; ++i) x *= (2ULL - m.w[0] * x);
        ctx.inv = 0ULL - x;

        Uint cur = Uint::one();
        for (size_t b = 0; b < 64u * N; ++b) cur = ctx.add(cur, cur);
        ctx.one = cur;
        for (size_t b = 0; b < 64u * N; ++b) cur = ctx.add(cur, cur);
        ctx.r2 = cur;
        return ctx;
    }

    BWC_HD Uint add(const Uint& a, const Uint& b) const {
        Uint res{};
        uint64_t c = 0ULL;
        for (size_t i = 0; i < N; ++i) res.w[i] = addc64(a.w[i], b.w[i], c, c);
        if (c || Uint::cmp(res, mod) >= 0) {
            uint64_t bw = 0ULL;
            for (size_t i = 0; i < N; ++i) res.w[i] = subb64(res.w[i], mod.w[i], bw, bw);
        }
        return res;
    }

    BWC_HD Uint sub(const Uint& a, const Uint& b) const {
        Uint res{};
        uint64_t bw = 0ULL;
        for (size_t i = 0; i < N; ++i) res.w[i] = subb64(a.w[i], b.w[i], bw, bw);
        if (bw) {
            uint64_t c = 0ULL;
            for (size_t i = 0; i < N; ++i) res.w[i] = addc64(res.w[i], mod.w[i], c, c);
        }
        return res;
    }

    BWC_HD Uint neg(const Uint& a) const {
        if (a.is_zero()) return a;
        Uint res{};
        uint64_t bw = 0ULL;
        for (size_t i = 0; i < N; ++i) res.w[i] = subb64(mod.w[i], a.w[i], bw, bw);
        return res;
    }

    // Overflow-proof N-limb CIOS Montgomery multiplication for ANY odd r < 2^(64*N).
    // Extra carry words t[N], t[N+1] ensure bit (64*N - 1) set never wraps.
    BWC_HD Uint mul(const Uint& a, const Uint& b) const {
        uint64_t t[N + 2];
        for (size_t i = 0; i < N + 2; ++i) t[i] = 0ULL;

        for (size_t i = 0; i < N; ++i) {
            const uint64_t ai = a.w[i];
            uint64_t carry = 0ULL;
            for (size_t j = 0; j < N; ++j) {
                uint64_t lo, hi, c1, c2;
                mul64x64(ai, b.w[j], lo, hi);
                uint64_t s = addc64(t[j], lo, 0ULL, c1);
                s = addc64(s, carry, 0ULL, c2);
                t[j] = s;
                carry = hi + c1 + c2; // strictly <= 2^64 - 1
            }
            uint64_t cN = 0ULL;
            t[N] = addc64(t[N], carry, 0ULL, cN);
            t[N + 1] += cN;

            const uint64_t m = t[0] * inv;
            uint64_t lo0, hi0, c0;
            mul64x64(m, mod.w[0], lo0, hi0);
            (void)addc64(t[0], lo0, 0ULL, c0);
            carry = hi0 + c0; // strictly <= 2^64 - 1
            for (size_t j = 1; j < N; ++j) {
                uint64_t lo, hi, c1, c2;
                mul64x64(m, mod.w[j], lo, hi);
                uint64_t s = addc64(t[j], lo, 0ULL, c1);
                s = addc64(s, carry, 0ULL, c2);
                t[j - 1] = s;
                carry = hi + c1 + c2; // strictly <= 2^64 - 1
            }
            uint64_t cTop = 0ULL;
            t[N - 1] = addc64(t[N], carry, 0ULL, cTop);
            t[N] = t[N + 1] + cTop;
            t[N + 1] = 0ULL;
        }

        Uint res{};
        for (size_t i = 0; i < N; ++i) res.w[i] = t[i];
        if (t[N] || Uint::cmp(res, mod) >= 0) {
            uint64_t bw = 0ULL;
            for (size_t i = 0; i < N; ++i) res.w[i] = subb64(res.w[i], mod.w[i], bw, bw);
        }
        return res;
    }

    BWC_HD Uint to_mont(const Uint& x) const {
        Uint r = x;
        if (Uint::cmp(r, mod) >= 0) {
            uint64_t bw = 0ULL;
            for (size_t i = 0; i < N; ++i) r.w[i] = subb64(r.w[i], mod.w[i], bw, bw);
        }
        return mul(r, r2);
    }

    BWC_HD Uint from_mont(const Uint& x) const { return mul(x, Uint::one()); }

    BWC_HD Uint from_i64_mont(int64_t v) const {
        if (v == 0) return Uint::zero();
        uint64_t mag = (v < 0) ? (0ULL - static_cast<uint64_t>(v)) : static_cast<uint64_t>(v);
        Uint m = to_mont(Uint::from_u64(mag));
        return (v < 0) ? neg(m) : m;
    }

    BWC_HD Uint mac_i32(const Uint& acc, int32_t val, const Uint& x) const {
        if (val == 1) return add(acc, x);
        if (val == -1) return sub(acc, x);
        if (val == 2) return add(acc, add(x, x));
        if (val == -2) return sub(acc, add(x, x));
        if (val == 0) return acc;
        return add(acc, mul(x, from_i64_mont(static_cast<int64_t>(val))));
    }

    BWC_HD Uint pow(Uint base, const Uint& exp) const {
        Uint res = one;
        size_t top = N;
        while (top > 0 && exp.w[top - 1] == 0ULL) --top;
        if (top == 0) return res;
        for (size_t i = 0; i + 1 < top; ++i) {
            uint64_t e = exp.w[i];
            for (int b = 0; b < 64; ++b) {
                if (e & 1ULL) res = mul(res, base);
                base = mul(base, base);
                e >>= 1;
            }
        }
        uint64_t e = exp.w[top - 1];
        while (e) {
            if (e & 1ULL) res = mul(res, base);
            e >>= 1;
            if (e) base = mul(base, base);
        }
        return res;
    }

    BWC_HD Uint inv_mod(const Uint& x) const {
        Uint e = mod;
        uint64_t bw = 0ULL;
        e.w[0] = subb64(e.w[0], 2ULL, 0ULL, bw);
        for (size_t i = 1; i < N; ++i) e.w[i] = subb64(e.w[i], 0ULL, bw, bw);
        return pow(x, e);
    }
};

using MontCtx192 = MontCtxN<3>;
using MontCtx384 = MontCtxN<6>;

// ============================================================================
// Zero-multiply 2-bucket Phi_6 CSR SpMV (for MNT6-159 C_6 folded LA):
//   Every omega_6^j == c0 + c1 * M (mod R) with c0, c1 in {-1, 0, +1}:
//     j=0: ( 1,  0), j=1: ( 0, -1), j=2: (-1, -1),
//     j=3: (-1,  0), j=4: ( 0,  1), j=5: ( 1,  1).
//   Inner loop uses pure add/sub into (acc0, acc1), and ONLY ONE multiply by
//   m_mont (M in Montgomery form, e.g. 80-bit M = 2|x| on mnt6-159) per row!
// ============================================================================
struct Phi6CsrMatrix {
    uint32_t nrows = 0;
    uint32_t ncols = 0;
    std::vector<uint32_t> row_ptr;
    std::vector<uint32_t> cols;
    std::vector<uint8_t>  j_exp; // 0..5, representing omega_6^j = c0 + c1 * M
    std::vector<int32_t>  vals;  // signed multiplicity (typically +-1)

    size_t nnz() const { return cols.size(); }
};

template <size_t N>
BWC_HD UIntN<N> mac_signed_i32(const MontCtxN<N>& f, const UIntN<N>& acc,
                               int8_t sgn, int32_t v, const UIntN<N>& x) {
    if (sgn > 0) return f.mac_i32(acc, v, x);
    if (sgn < 0) return f.sub(acc, f.mac_i32(UIntN<N>::zero(), v, x));
    return acc;
}

template <size_t N>
inline void spmv_phi6_2bucket(const MontCtxN<N>& f, const Phi6CsrMatrix& m,
                              const UIntN<N>& m_mont,
                              const UIntN<N>* x, UIntN<N>* y) {
    using Uint = UIntN<N>;
    static constexpr int8_t C0[6] = { 1,  0, -1, -1, 0, 1};
    static constexpr int8_t C1[6] = { 0, -1, -1,  0, 1, 1};
    for (uint32_t r = 0; r < m.nrows; ++r) {
        Uint acc0 = Uint::zero();
        Uint acc1 = Uint::zero();
        for (uint32_t q = m.row_ptr[r]; q < m.row_ptr[r + 1]; ++q) {
            const uint8_t j = m.j_exp[q] % 6u;
            const int32_t v = m.vals[q];
            const Uint& xj = x[m.cols[q]];
            acc0 = mac_signed_i32(f, acc0, C0[j], v, xj);
            acc1 = mac_signed_i32(f, acc1, C1[j], v, xj);
        }
        y[r] = acc1.is_zero() ? acc0 : f.add(acc0, f.mul(m_mont, acc1));
    }
}

// Pre-split branchless 4-bucket Phi_6 CSR (+acc0, -acc0, +acc1, -acc1):
//   Eliminates random sign/j_exp branch mispredictions in the inner loop AND drops
//   per-nonzero vals/j_exp arrays for unit-weight (+-1) entries (rare |v| > 1 entries
//   go into an overflow list). Measured 2.63x faster than explicit omega_6^j multiply
//   (and naive branching 2-bucket) on Apple ARM64 CPU (U192, n=4096, nnz=98k).
struct Phi6BucketCsr {
    uint32_t nrows = 0;
    uint32_t ncols = 0;
    std::vector<uint32_t> row_ptr[4]; // 0:+acc0, 1:-acc0, 2:+acc1, 3:-acc1 (unit-weight)
    std::vector<uint32_t> cols[4];
    std::vector<uint32_t> ov_row_ptr; // rare |v| > 1 entries
    std::vector<uint32_t> ov_cols;
    std::vector<uint8_t>  ov_j_exp;
    std::vector<int32_t>  ov_vals;

    static Phi6BucketCsr from_phi6_csr(const Phi6CsrMatrix& m) {
        static constexpr int8_t C0[6] = { 1,  0, -1, -1, 0, 1};
        static constexpr int8_t C1[6] = { 0, -1, -1,  0, 1, 1};
        Phi6BucketCsr out;
        out.nrows = m.nrows;
        out.ncols = m.ncols;
        for (int b = 0; b < 4; ++b) out.row_ptr[b].push_back(0u);
        out.ov_row_ptr.push_back(0u);
        for (uint32_t r = 0; r < m.nrows; ++r) {
            for (uint32_t q = m.row_ptr[r]; q < m.row_ptr[r + 1]; ++q) {
                const uint8_t j = m.j_exp[q] % 6u;
                const int32_t v = m.vals[q];
                const uint32_t col = m.cols[q];
                if (v == 1 || v == -1) {
                    const int32_t w0 = static_cast<int32_t>(C0[j]) * v;
                    const int32_t w1 = static_cast<int32_t>(C1[j]) * v;
                    if (w0 > 0) out.cols[0].push_back(col);
                    else if (w0 < 0) out.cols[1].push_back(col);
                    if (w1 > 0) out.cols[2].push_back(col);
                    else if (w1 < 0) out.cols[3].push_back(col);
                } else if (v != 0) {
                    out.ov_cols.push_back(col);
                    out.ov_j_exp.push_back(j);
                    out.ov_vals.push_back(v);
                }
            }
            for (int b = 0; b < 4; ++b) out.row_ptr[b].push_back(static_cast<uint32_t>(out.cols[b].size()));
            out.ov_row_ptr.push_back(static_cast<uint32_t>(out.ov_cols.size()));
        }
        return out;
    }
};

template <size_t N>
inline void spmv_phi6_branchless(const MontCtxN<N>& f, const Phi6BucketCsr& m,
                                 const UIntN<N>& m_mont,
                                 const UIntN<N>* x, UIntN<N>* y) {
    using Uint = UIntN<N>;
    static constexpr int8_t C0[6] = { 1,  0, -1, -1, 0, 1};
    static constexpr int8_t C1[6] = { 0, -1, -1,  0, 1, 1};
    for (uint32_t r = 0; r < m.nrows; ++r) {
        Uint a0p = Uint::zero(), a0n = Uint::zero();
        Uint a1p = Uint::zero(), a1n = Uint::zero();
        for (uint32_t q = m.row_ptr[0][r]; q < m.row_ptr[0][r + 1]; ++q) a0p = f.add(a0p, x[m.cols[0][q]]);
        for (uint32_t q = m.row_ptr[1][r]; q < m.row_ptr[1][r + 1]; ++q) a0n = f.add(a0n, x[m.cols[1][q]]);
        for (uint32_t q = m.row_ptr[2][r]; q < m.row_ptr[2][r + 1]; ++q) a1p = f.add(a1p, x[m.cols[2][q]]);
        for (uint32_t q = m.row_ptr[3][r]; q < m.row_ptr[3][r + 1]; ++q) a1n = f.add(a1n, x[m.cols[3][q]]);
        Uint a0 = f.sub(a0p, a0n);
        Uint a1 = f.sub(a1p, a1n);
        for (uint32_t q = m.ov_row_ptr[r]; q < m.ov_row_ptr[r + 1]; ++q) {
            const uint8_t j = m.ov_j_exp[q] % 6u;
            const int32_t v = m.ov_vals[q];
            const Uint& xj = x[m.ov_cols[q]];
            a0 = mac_signed_i32(f, a0, C0[j], v, xj);
            a1 = mac_signed_i32(f, a1, C1[j], v, xj);
        }
        y[r] = a1.is_zero() ? a0 : f.add(a0, f.mul(m_mont, a1));
    }
}

// Generic N-limb Berlekamp-Massey over GF(r) (values in Montgomery form).
template <size_t N>
inline std::vector<UIntN<N>> berlekamp_massey_gfr_n(const MontCtxN<N>& f,
                                                    const std::vector<UIntN<N>>& s) {
    using Uint = UIntN<N>;
    std::vector<Uint> C = {f.one};
    std::vector<Uint> B = {f.one};
    Uint b = f.one;
    size_t L = 0;
    size_t m = 1;
    for (size_t n = 0; n < s.size(); ++n) {
        Uint d = s[n];
        for (size_t i = 1; i <= L; ++i) d = f.add(d, f.mul(C[i], s[n - i]));
        if (d.is_zero()) {
            ++m;
        } else {
            std::vector<Uint> T = C;
            Uint coef = f.mul(d, f.inv_mod(b));
            if (C.size() < B.size() + m) C.resize(B.size() + m, Uint::zero());
            for (size_t i = 0; i < B.size(); ++i) C[i + m] = f.sub(C[i + m], f.mul(coef, B[i]));
            if (2 * L <= n) {
                L = n + 1 - L;
                B = std::move(T);
                b = d;
                m = 1;
            } else {
                ++m;
            }
        }
    }
    C.resize(L + 1);
    return C;
}

template <size_t N>
inline UIntN<N> rand_elem_mont_n(const MontCtxN<N>& f, std::mt19937_64& rng) {
    using Uint = UIntN<N>;
    size_t top = N;
    while (top > 0 && f.mod.w[top - 1] == 0ULL) --top;
    uint64_t hi_mask = 0ULL;
    if (top > 0) {
        hi_mask = f.mod.w[top - 1];
        hi_mask |= hi_mask >> 1; hi_mask |= hi_mask >> 2; hi_mask |= hi_mask >> 4;
        hi_mask |= hi_mask >> 8; hi_mask |= hi_mask >> 16; hi_mask |= hi_mask >> 32;
    }
    Uint raw = Uint::zero();
    do {
        for (size_t i = 0; i + 1 < top; ++i) raw.w[i] = rng();
        if (top > 0) raw.w[top - 1] = rng() & hi_mask;
    } while (Uint::cmp(raw, f.mod) >= 0);
    return f.to_mont(raw);
}

// Generic N-limb Wiedemann right-nullspace solver (M * x == 0 mod r, x != 0).
template <size_t N, typename ApplyFn>
inline bool wiedemann_solve_gfr_n(
    const MontCtxN<N>& f, uint32_t n,
    ApplyFn&& apply_m,
    std::vector<UIntN<N>>& out_x, uint64_t seed = 0xC0FFEE159ULL, int max_trials = 8) {
    using Uint = UIntN<N>;
    if (n == 0) throw std::invalid_argument("wiedemann_solve_gfr_n: n == 0");
    std::mt19937_64 rng(seed);
    std::vector<Uint> u(n), v(n), cur(n), nxt(n), w(n), seq(2u * static_cast<size_t>(n));
    auto vec_nz = [&](const std::vector<Uint>& vec) {
        for (uint32_t i = 0; i < n; ++i) if (!vec[i].is_zero()) return true;
        return false;
    };
    for (int trial = 0; trial < max_trials; ++trial) {
        for (uint32_t i = 0; i < n; ++i) {
            u[i] = rand_elem_mont_n(f, rng);
            v[i] = rand_elem_mont_n(f, rng);
        }
        cur = v;
        for (size_t k = 0; k < seq.size(); ++k) {
            Uint acc = Uint::zero();
            for (uint32_t i = 0; i < n; ++i) acc = f.add(acc, f.mul(u[i], cur[i]));
            seq[k] = acc;
            if (k + 1 < seq.size()) {
                apply_m(cur.data(), nxt.data());
                cur.swap(nxt);
            }
        }
        std::vector<Uint> C = berlekamp_massey_gfr_n(f, seq);
        const size_t L = C.size() - 1;
        if (L == 0) continue;
        size_t d = 0;
        while (d <= L && C[L - d].is_zero()) ++d;
        if (d > L) continue;
        std::fill(w.begin(), w.end(), Uint::zero());
        cur = v;
        for (size_t j = d; j <= L; ++j) {
            const Uint coef = C[L - j];
            if (!coef.is_zero()) {
                for (uint32_t i = 0; i < n; ++i) w[i] = f.add(w[i], f.mul(coef, cur[i]));
            }
            if (j < L) {
                apply_m(cur.data(), nxt.data());
                cur.swap(nxt);
            }
        }
        if (!vec_nz(w)) continue;
        for (size_t step = 0; step <= d; ++step) {
            apply_m(w.data(), nxt.data());
            if (!vec_nz(nxt)) {
                out_x = std::move(w);
                return true;
            }
            w.swap(nxt);
        }
    }
    return false;
}

// Batched W-lane AoS Wiedemann right-nullspace solver (reuses the same matrix pass
// for W independent random (u_w, v_w) Krylov sequences in parallel, splitwidth=1 layout).
// Returns true on the first lane w that recovers a verified nonzero M * x == 0 mod r.
template <size_t N, typename ApplyFn>
inline bool wiedemann_solve_batch_gfr_n(
    const MontCtxN<N>& f, uint32_t n, uint32_t W,
    ApplyFn&& apply_batch,
    std::vector<UIntN<N>>& out_x, uint64_t seed = 0xB10C7ULL) {
    using Uint = UIntN<N>;
    if (n == 0 || W == 0) throw std::invalid_argument("wiedemann_solve_batch_gfr_n: n/W == 0");
    std::mt19937_64 rng(seed);
    const size_t total = static_cast<size_t>(n) * W;
    const size_t seq_len = 2u * static_cast<size_t>(n);
    std::vector<Uint> u(total), v(total), cur(total), nxt(total);
    std::vector<std::vector<Uint>> seqs(W, std::vector<Uint>(seq_len));

    for (size_t i = 0; i < total; ++i) {
        u[i] = rand_elem_mont_n(f, rng);
        v[i] = rand_elem_mont_n(f, rng);
    }

    // 1. Batched Krylov sweep: all W sequences computed in one AoS pass per step
    cur = v;
    for (size_t k = 0; k < seq_len; ++k) {
        for (uint32_t lane = 0; lane < W; ++lane) {
            Uint acc = Uint::zero();
            for (uint32_t i = 0; i < n; ++i) {
                const size_t idx = static_cast<size_t>(i) * W + lane;
                acc = f.add(acc, f.mul(u[idx], cur[idx]));
            }
            seqs[lane][k] = acc;
        }
        if (k + 1 < seq_len) {
            apply_batch(cur.data(), nxt.data());
            cur.swap(nxt);
        }
    }

    // 2. Berlekamp-Massey per lane; keep lanes with nontrivial minimal polynomial
    std::vector<std::vector<Uint>> polys(W);
    std::vector<size_t> d_lead(W, 0), L_deg(W, 0);
    size_t max_L = 0;
    for (uint32_t lane = 0; lane < W; ++lane) {
        polys[lane] = berlekamp_massey_gfr_n(f, seqs[lane]);
        const size_t L = polys[lane].size() - 1;
        L_deg[lane] = L;
        size_t d = 0;
        while (d <= L && polys[lane][L - d].is_zero()) ++d;
        d_lead[lane] = d;
        if (L > 0 && d <= L && L > max_L) max_L = L;
    }
    if (max_L == 0) return false;

    // 3. Batched mksol: evaluate all W candidate combinations w = sum_{j=0}^{L-d} C[L-d-j] * M^j * v in one AoS sweep
    size_t max_LmD = 0;
    for (uint32_t lane = 0; lane < W; ++lane) {
        const size_t L = L_deg[lane];
        if (L > 0 && d_lead[lane] <= L && (L - d_lead[lane]) > max_LmD) max_LmD = L - d_lead[lane];
    }
    std::vector<Uint> w_buf(total, Uint::zero());
    cur = v;
    for (size_t j = 0; j <= max_LmD; ++j) {
        for (uint32_t lane = 0; lane < W; ++lane) {
            const size_t L = L_deg[lane];
            const size_t j_eff = j + d_lead[lane];
            if (L == 0 || j_eff > L) continue;
            const Uint coef = polys[lane][L - j_eff];
            if (coef.is_zero()) continue;
            for (uint32_t i = 0; i < n; ++i) {
                const size_t idx = static_cast<size_t>(i) * W + lane;
                w_buf[idx] = f.add(w_buf[idx], f.mul(coef, cur[idx]));
            }
        }
        if (j < max_LmD) {
            apply_batch(cur.data(), nxt.data());
            cur.swap(nxt);
        }
    }

    // 4. Strip remaining factors of M via batched AoS checks
    size_t max_d = 0;
    for (uint32_t lane = 0; lane < W; ++lane) {
        if (L_deg[lane] > 0 && d_lead[lane] <= L_deg[lane] && d_lead[lane] > max_d) {
            max_d = d_lead[lane];
        }
    }
    for (size_t step = 0; step <= max_d; ++step) {
        apply_batch(w_buf.data(), nxt.data());
        for (uint32_t lane = 0; lane < W; ++lane) {
            bool w_nz = false, n_nz = false;
            for (uint32_t i = 0; i < n; ++i) {
                const size_t idx = static_cast<size_t>(i) * W + lane;
                if (!w_buf[idx].is_zero()) w_nz = true;
                if (!nxt[idx].is_zero()) n_nz = true;
            }
            if (w_nz && !n_nz) {
                out_x.resize(n);
                for (uint32_t i = 0; i < n; ++i) out_x[i] = w_buf[static_cast<size_t>(i) * W + lane];
                return true;
            }
        }
        w_buf.swap(nxt);
    }
    return false;
}

} // namespace bwc_gfr
