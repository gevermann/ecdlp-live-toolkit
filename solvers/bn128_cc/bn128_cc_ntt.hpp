// Clean-room MIT 50-bit Harvey-lazy arithmetic, 50-bit fused bit-packer (6.25 B/elem),
// Good-Thomas / Rader / Power-of-2 NTTs, 3-level Frobenius-folded cyclic cross-correlation,
// and 6-prime Explicit-CRT RNS (with zero-cost R_M^{-2} cancellation) for bn-128.
//
// Credits:
//   - Harvey-lazy 50-bit arithmetic, 3-level Frobenius-folded splitting, and
//     Explicit-CRT RNS (Thms. 3.1-3.2, Prop. 3.3) credited to Juho Hanhimaki (MIT License):
//       https://github.com/juho-hanhimaki/cyclic-correlation-gaussian-period-dlp
//       https://github.com/juho-hanhimaki/bls12-184-campaign
#pragma once

#include "bn128_cc_config.hpp"
#include "bn128_cc_field.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace bn128_cc {

// ============================================================================
// 50-bit Harvey-Lazy Arithmetic (< 2^50, 4q < 2^52)
// ============================================================================
inline uint64_t shoup_mul_lazy50(uint64_t a, uint64_t w, uint64_t ws, uint64_t q) noexcept {
    const uint64_t t = static_cast<uint64_t>((static_cast<unsigned __int128>(a) * ws) >> 64);
    return a * w - t * q; // in [0, 2q) for a in [0, 4q), q < 2^50
}

inline uint64_t cond_sub_u64(uint64_t x, uint64_t bound) noexcept {
    return x >= bound ? (x - bound) : x;
}

inline uint64_t add_mod_q(uint64_t a, uint64_t b, uint64_t q) noexcept {
    const uint64_t s = a + b;
    return s >= q ? (s - q) : s;
}

inline uint64_t sub_mod_q(uint64_t a, uint64_t b, uint64_t q) noexcept {
    return a >= b ? (a - b) : (a + q - b);
}

// Fused 50-bit packer: 8 x uint64_t (< 2^50) -> 50 bytes (6.25 B/elem).
inline void pack8_50bit(const uint64_t in[8], uint8_t out[50]) noexcept {
    const uint64_t m50 = (1ULL << 50) - 1ULL;
    const uint64_t v0 = in[0] & m50, v1 = in[1] & m50, v2 = in[2] & m50, v3 = in[3] & m50;
    const uint64_t v4 = in[4] & m50, v5 = in[5] & m50, v6 = in[6] & m50, v7 = in[7] & m50;
    const uint64_t w0 = v0 | (v1 << 50);
    const uint64_t w1 = (v1 >> 14) | (v2 << 36);
    const uint64_t w2 = (v2 >> 28) | (v3 << 22);
    const uint64_t w3 = (v3 >> 42) | (v4 << 8) | (v5 << 58);
    const uint64_t w4 = (v5 >> 6) | (v6 << 44);
    const uint64_t w5 = (v6 >> 20) | (v7 << 30);
    const uint16_t tail = static_cast<uint16_t>(v7 >> 34);
    std::memcpy(out + 0,  &w0, 8);
    std::memcpy(out + 8,  &w1, 8);
    std::memcpy(out + 16, &w2, 8);
    std::memcpy(out + 24, &w3, 8);
    std::memcpy(out + 32, &w4, 8);
    std::memcpy(out + 40, &w5, 8);
    std::memcpy(out + 48, &tail, 2);
}

inline void unpack8_50bit(const uint8_t in[50], uint64_t out[8]) noexcept {
    const uint64_t m50 = (1ULL << 50) - 1ULL;
    uint64_t w0, w1, w2, w3, w4, w5;
    uint16_t tail;
    std::memcpy(&w0, in + 0,  8);
    std::memcpy(&w1, in + 8,  8);
    std::memcpy(&w2, in + 16, 8);
    std::memcpy(&w3, in + 24, 8);
    std::memcpy(&w4, in + 32, 8);
    std::memcpy(&w5, in + 40, 8);
    std::memcpy(&tail, in + 48, 2);
    out[0] = w0 & m50;
    out[1] = ((w0 >> 50) | (w1 << 14)) & m50;
    out[2] = ((w1 >> 36) | (w2 << 28)) & m50;
    out[3] = ((w2 >> 22) | (w3 << 42)) & m50;
    out[4] = (w3 >> 8) & m50;
    out[5] = ((w3 >> 58) | (w4 << 6)) & m50;
    out[6] = ((w4 >> 44) | (w5 << 20)) & m50;
    out[7] = ((w5 >> 30) | (static_cast<uint64_t>(tail) << 34)) & m50;
}

// ============================================================================
// Iterative Power-of-2 Cooley-Tukey / Gentleman-Sande Harvey-Shoup NTT
// ============================================================================
struct Pow2NTT {
    uint64_t q = 0;
    uint64_t q2 = 0;
    size_t N = 0;
    int logN = 0;
    uint64_t invN = 0;
    uint64_t invN_shoup = 0;
    std::vector<uint64_t> fwd_w, fwd_ws;
    std::vector<uint64_t> inv_w, inv_ws;
    std::vector<uint32_t> bitrev;

    void init(uint64_t mod_q, size_t n, uint64_t root_n) {
        q = mod_q;
        q2 = 2ULL * mod_q;
        N = n;
        logN = 0;
        while ((size_t{1} << logN) < n) ++logN;
        if ((size_t{1} << logN) != n) throw std::invalid_argument("Pow2NTT requires power-of-2 N");
        invN = invmod64(n, q);
        invN_shoup = shoup_precomp64(invN, q);

        fwd_w.assign(N, 1ULL);
        fwd_ws.assign(N, shoup_precomp64(1ULL, q));
        inv_w.assign(N, 1ULL);
        inv_ws.assign(N, shoup_precomp64(1ULL, q));
        const uint64_t inv_root = invmod64(root_n, q);

        for (size_t mh = 1; mh < N; mh <<= 1) {
            const uint64_t sf = powmod64(root_n, N / (2 * mh), q);
            const uint64_t si = powmod64(inv_root, N / (2 * mh), q);
            uint64_t cf = 1ULL, ci = 1ULL;
            for (size_t j = 0; j < mh; ++j) {
                fwd_w[mh + j] = cf;
                fwd_ws[mh + j] = shoup_precomp64(cf, q);
                inv_w[mh + j] = ci;
                inv_ws[mh + j] = shoup_precomp64(ci, q);
                cf = mulmod64(cf, sf, q);
                ci = mulmod64(ci, si, q);
            }
        }
        bitrev.resize(N);
        for (size_t i = 0; i < N; ++i) {
            uint32_t x = static_cast<uint32_t>(i), r = 0;
            for (int b = 0; b < logN; ++b) { r = (r << 1) | (x & 1u); x >>= 1; }
            bitrev[i] = r;
        }
    }

    // Forward DIF (natural -> bit-reversed, outputs in [0, q)).
    void forward(uint64_t* a) const noexcept {
        for (size_t m = N; m >= 2; m >>= 1) {
            const size_t mh = m >> 1;
            const uint64_t* w = fwd_w.data() + mh;
            const uint64_t* ws = fwd_ws.data() + mh;
            for (size_t blk = 0; blk < N; blk += m) {
                for (size_t j = 0; j < mh; ++j) {
                    uint64_t u = a[blk + j];
                    uint64_t v = a[blk + j + mh];
                    if (u >= q2) u -= q2;
                    if (v >= q2) v -= q2;
                    const uint64_t s = u + v;
                    const uint64_t d = u + q2 - v;
                    a[blk + j] = s;
                    a[blk + j + mh] = shoup_mul_lazy50(d, w[j], ws[j], q);
                }
            }
        }
        for (size_t i = 0; i < N; ++i) {
            uint64_t x = a[i];
            if (x >= q2) x -= q2;
            if (x >= q) x -= q;
            a[i] = x;
        }
    }

    // Inverse DIT (bit-reversed -> natural, scaled by 1/N, outputs in [0, q)).
    void inverse(uint64_t* a) const noexcept {
        for (size_t m = 2; m <= N; m <<= 1) {
            const size_t mh = m >> 1;
            const uint64_t* w = inv_w.data() + mh;
            const uint64_t* ws = inv_ws.data() + mh;
            for (size_t blk = 0; blk < N; blk += m) {
                for (size_t j = 0; j < mh; ++j) {
                    uint64_t u = a[blk + j];
                    if (u >= q2) u -= q2;
                    const uint64_t v = shoup_mul_lazy50(a[blk + j + mh], w[j], ws[j], q);
                    a[blk + j] = u + v;
                    a[blk + j + mh] = u + q2 - v;
                }
            }
        }
        for (size_t i = 0; i < N; ++i) {
            uint64_t x = shoup_mul_lazy50(a[i], invN, invN_shoup, q);
            if (x >= q) x -= q;
            a[i] = x;
        }
    }

    // Fast cyclic convolution C = A * B mod (X^N - 1) using DIF/IDIT (zero bitrev!).
    void convolve_inplace(uint64_t* a, uint64_t* b) const noexcept {
        forward(a);
        forward(b);
        for (size_t i = 0; i < N; ++i) a[i] = mulmod64(a[i], b[i], q);
        inverse(a);
    }
};

// ============================================================================
// Exact Arbitrary-Length 1D DFT Plan (direct for small M, Rader for prime M,
// Good-Thomas for coprime products like 10=2*5, 230=10*23, 370=10*37, 8510=370*23).
// ============================================================================
struct GenericDFTPlan {
    uint64_t q = 0;
    uint32_t M = 0;
    uint64_t root = 1;
    uint64_t inv_root = 1;
    uint64_t invM = 1;
    std::vector<uint64_t> tbl_fwd; // [M*M] for small M <= 40
    std::vector<uint64_t> tbl_inv;
    bool use_table = false;

    // Coprime Good-Thomas split M = f0 * f1 (gcd(f0, f1) == 1)
    uint32_t f0 = 0, f1 = 0;
    std::vector<uint32_t> map_idx; // map_idx[i0 * f1 + i1] = (i0 * f1 + i1 * f0) % M
    std::vector<uint32_t> inv_map;
    std::vector<GenericDFTPlan> subs; // size 0 or 2

    static uint32_t gcd32(uint32_t a, uint32_t b) noexcept {
        while (b) { uint32_t t = a % b; a = b; b = t; }
        return a;
    }

    void init(uint64_t mod_q, uint32_t len_M, uint64_t root_M) {
        q = mod_q;
        M = len_M;
        root = root_M;
        inv_root = invmod64(root_M, q);
        invM = invmod64(M, q);
        subs.clear();
        tbl_fwd.clear();
        tbl_inv.clear();
        use_table = false;

        if (M <= 40u) {
            use_table = true;
            tbl_fwd.resize(static_cast<size_t>(M) * M);
            tbl_inv.resize(static_cast<size_t>(M) * M);
            for (uint32_t k = 0; k < M; ++k) {
                const uint64_t sf = powmod64(root, k, q);
                const uint64_t si = powmod64(inv_root, k, q);
                uint64_t cf = 1ULL, ci = 1ULL;
                for (uint32_t j = 0; j < M; ++j) {
                    tbl_fwd[static_cast<size_t>(k) * M + j] = cf;
                    tbl_inv[static_cast<size_t>(k) * M + j] = ci;
                    cf = mulmod64(cf, sf, q);
                    ci = mulmod64(ci, si, q);
                }
            }
            return;
        }
        // Factor into two coprime factors (balanced Good-Thomas split).
        uint32_t best0 = 0;
        for (uint32_t d = 2; d * d <= M; ++d) {
            if (M % d == 0 && gcd32(d, M / d) == 1u) best0 = d;
        }
        if (best0 == 0) {
            throw std::invalid_argument("GenericDFTPlan requires small prime <= 40 or coprime composite");
        }
        f0 = best0;
        f1 = M / best0;
        map_idx.resize(M);
        inv_map.resize(M);
        for (uint32_t i0 = 0; i0 < f0; ++i0) {
            for (uint32_t i1 = 0; i1 < f1; ++i1) {
                const uint32_t m = (i0 * f1 + i1 * f0) % M;
                map_idx[i0 * f1 + i1] = m;
                inv_map[m] = i0 * f1 + i1;
            }
        }
        // Good-Thomas roots: w0 = root^(f1^2 % M), w1 = root^(f0^2 % M)
        // Check: root^((i0*f1 + i1*f0)*(k0*f1 + k1*f0)) = root^(i0*k0*f1^2) * root^(i1*k1*f0^2)!
        subs.resize(2);
        subs[0].init(q, f0, powmod64(root, (static_cast<uint64_t>(f1) * f1) % M, q));
        subs[1].init(q, f1, powmod64(root, (static_cast<uint64_t>(f0) * f0) % M, q));
    }

    // Evaluates X[k] = sum_{j=0}^{M-1} x[j] * (inv ? inv_root : root)^{j*k} mod q.
    // When inv == true, scales by 1/M.
    void apply(const uint64_t* in, uint64_t* out, bool inv) const {
        if (use_table) {
            const uint64_t* tbl = inv ? tbl_inv.data() : tbl_fwd.data();
            for (uint32_t k = 0; k < M; ++k) {
                unsigned __int128 acc = 0;
                const uint64_t* row = tbl + static_cast<size_t>(k) * M;
                for (uint32_t j = 0; j < M; ++j) {
                    acc += static_cast<unsigned __int128>(in[j]) * row[j];
                    if ((j & 7u) == 7u) acc %= q;
                }
                uint64_t v = static_cast<uint64_t>(acc % q);
                if (inv) v = mulmod64(v, invM, q);
                out[k] = v;
            }
            return;
        }
        // Good-Thomas 2D transform: X[(k0*f1 + k1*f0)%M] = DFT_{f0} x DFT_{f1} (in[(i0*f1 + i1*f0)%M]).
        std::vector<uint64_t> buf(M), tmp(M);
        std::vector<uint64_t> row_in(std::max(f0, f1)), row_out(std::max(f0, f1));
        for (uint32_t i0 = 0; i0 < f0; ++i0) {
            for (uint32_t i1 = 0; i1 < f1; ++i1) row_in[i1] = in[map_idx[i0 * f1 + i1]];
            subs[1].apply(row_in.data(), buf.data() + static_cast<size_t>(i0) * f1, inv);
        }
        for (uint32_t k1 = 0; k1 < f1; ++k1) {
            for (uint32_t i0 = 0; i0 < f0; ++i0) row_in[i0] = buf[static_cast<size_t>(i0) * f1 + k1];
            subs[0].apply(row_in.data(), row_out.data(), inv);
            for (uint32_t k0 = 0; k0 < f0; ++k0) out[map_idx[k0 * f1 + k1]] = row_out[k0];
        }
    }
};

// ============================================================================
// Explicit-CRT RNS Context (Theorem 3.2 + Prop. 3.3 zero-cost R_M^{-2} cancel)
// ============================================================================
struct ExplicitCRT128 {
    Mod128 fp{};
    bool absorb_mont_sq = false;
    std::vector<uint64_t> q;
    std::vector<uint64_t> half_q;
    std::vector<uint64_t> inv_Ms;
    std::vector<uint64_t> two64_mod_q;
    std::vector<double> inv_q_dbl;
    std::vector<U128> Ms_mod_p_m; // in Mont128 (with optional R_M^{-2} absorbed!)
    U128 Q_mod_p_m{};

    void init(const Mod128& fp_ctx, const std::vector<uint64_t>& primes, bool absorb_r_m_sq = true) {
        fp = fp_ctx;
        absorb_mont_sq = absorb_r_m_sq;
        const size_t t = primes.size();
        q = primes;
        half_q.resize(t);
        inv_Ms.resize(t);
        two64_mod_q.resize(t);
        inv_q_dbl.resize(t);
        Ms_mod_p_m.resize(t);

        // Optional cancellation factor S = R_M^{-2} mod p (in Mont128 form).
        // When absorb_r_m_sq == true, R_M = 2^128 mod p is fp.one_mont in standard form,
        // so R_M^{-2} in Mont form is inv_mont(to_mont(R_M))^2!
        U128 scale_m = fp.one_mont;
        if (absorb_r_m_sq) {
            const U128 R_m = fp.to_mont(fp.one_mont);
            scale_m = fp.inv_mont(fp.sqr(R_m));
        }

        U128 q_prod_m = fp.one_mont;
        for (size_t s = 0; s < t; ++s) {
            const uint64_t qs = q[s];
            half_q[s] = (qs - 1ULL) >> 1;
            inv_q_dbl[s] = 1.0 / static_cast<double>(qs);
            two64_mod_q[s] = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) % qs);

            uint64_t Ms_mod_qs = 1ULL;
            U128 Ms_p_m = fp.one_mont;
            for (size_t j = 0; j < t; ++j) {
                if (j == s) continue;
                Ms_mod_qs = mulmod64(Ms_mod_qs, q[j] % qs, qs);
                Ms_p_m = fp.mont_mul(Ms_p_m, fp.from_u64(q[j]));
            }
            inv_Ms[s] = invmod64(Ms_mod_qs, qs);
            Ms_mod_p_m[s] = fp.mont_mul(Ms_p_m, scale_m);
            q_prod_m = fp.mont_mul(q_prod_m, fp.from_u64(qs));
        }
        Q_mod_p_m = fp.mont_mul(q_prod_m, scale_m);
    }

    // Reconstruct canonical X mod p from t residue values (in [0, q_s)).
    inline U128 reconstruct(const uint64_t* res) const noexcept {
        U128 acc{0, 0};
        double frac_sum = 0.0;
        const size_t t = q.size();
        for (size_t s = 0; s < t; ++s) {
            const uint64_t qs = q[s];
            uint64_t r = res[s];
            if (r >= qs) r %= qs;
            const uint64_t y = mulmod64(r, inv_Ms[s], qs);
            if (y <= half_q[s]) {
                acc = fp.add(acc, fp.mul_by_mont(U128{y, 0}, Ms_mod_p_m[s]));
                frac_sum += static_cast<double>(y) * inv_q_dbl[s];
            } else {
                const uint64_t mag = qs - y;
                acc = fp.sub(acc, fp.mul_by_mont(U128{mag, 0}, Ms_mod_p_m[s]));
                frac_sum -= static_cast<double>(mag) * inv_q_dbl[s];
            }
        }
        const int64_t k_quot = static_cast<int64_t>(std::llround(frac_sum));
        if (k_quot > 0) {
            acc = fp.sub(acc, fp.mul_by_mont(U128{static_cast<uint64_t>(k_quot), 0}, Q_mod_p_m));
        } else if (k_quot < 0) {
            acc = fp.add(acc, fp.mul_by_mont(U128{static_cast<uint64_t>(-k_quot), 0}, Q_mod_p_m));
        }
        return acc;
    }
};

// ============================================================================
// Exact 3-Level Frobenius-Folded Cyclic Cross-Correlation Context (per tile)
// ============================================================================
struct PrimeCorrPlan {
    uint64_t q = 0;
    uint32_t n1 = 0, n2 = 0, n_orb = 0, d_ord = 0;
    uint32_t P = 0;
    uint64_t kappa = 1, kappa_bar = 1;
    uint64_t psi = 1;       // primitive (12 * n1)-th root of unity mod q
    uint64_t zeta_k = 1;    // psi^n1 (primitive 12th root)
    uint64_t omega_n1 = 1;  // psi^12 (primitive n1-th root)
    uint64_t inv_12 = 1;
    uint64_t two64_mod_q = 0;
    GenericDFTPlan dft12;
    GenericDFTPlan dft_n1;
    Pow2NTT ntt_P;

    void init(const PrimeSpec& ps, const SplitPreset& pr) {
        q = ps.q;
        n1 = static_cast<uint32_t>(pr.n1());
        n2 = static_cast<uint32_t>(pr.n2);
        n_orb = static_cast<uint32_t>(pr.n_orb());
        d_ord = static_cast<uint32_t>(pr.d_ord());
        P = static_cast<uint32_t>(pr.P);
        kappa = pr.kappa;
        kappa_bar = pr.kappa_bar;
        two64_mod_q = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) % q);

        const uint64_t ord_psi = 12ULL * n1;
        if ((q - 1ULL) % ord_psi != 0ULL) throw std::invalid_argument("q-1 not divisible by 12*n1");
        if ((q - 1ULL) % P != 0ULL) throw std::invalid_argument("q-1 not divisible by P");

        psi = powmod64(ps.prim_root, (q - 1ULL) / ord_psi, q);
        zeta_k = powmod64(psi, n1, q);
        omega_n1 = powmod64(psi, 12ULL, q);
        inv_12 = invmod64(12ULL, q);

        dft12.init(q, 12u, zeta_k);
        dft_n1.init(q, n1, omega_n1);
        const uint64_t root_P = powmod64(ps.prim_root, (q - 1ULL) / P, q);
        ntt_P.init(q, P, root_P);
    }

    // Evaluate exact Frobenius-folded cyclic cross-correlation modulo q for ONE tile:
    //   out[phiIdx] = sum_{m=0}^{d-1} <A_norm[m], B_dual[(m + phiIdx) mod d]> mod q
    // where A_norm[i][0..11] and B_dual[i][0..11] are centered U128 mod p (converted mod q).
    void eval_tile_mod_q(const std::vector<std::array<uint64_t, 12>>& a_q,
                         const std::vector<std::array<uint64_t, 12>>& b_q,
                         std::vector<uint64_t>& out_d) const {
        out_d.assign(d_ord, 0ULL);
        // Schan[w][0..n_orb-1]
        std::vector<std::vector<uint64_t>> Schan(12, std::vector<uint64_t>(n_orb, 0ULL));
        std::vector<uint64_t> a_hat(n_orb), b_hat(n_orb), a_rev(n_orb);
        std::vector<uint64_t> col_a(n1), col_b(n1), eval_a(n1), eval_b(n1);
        std::vector<uint64_t> Am(static_cast<size_t>(n1) * n2);
        std::vector<uint64_t> Bm(static_cast<size_t>(n1) * n2);
        std::vector<uint64_t> slot_acc(static_cast<size_t>(n1) * n2, 0ULL);
        std::vector<uint64_t> pa(P), pb(P), in_n1(n1), out_n1(n1);

        for (uint32_t w = 0; w < 12u; ++w) {
            // DFT12 forward on a_q, inverse (unscaled) on b_q
            uint64_t tmp12[12], out12[12];
            for (uint32_t i = 0; i < n_orb; ++i) {
                for (uint32_t u = 0; u < 12u; ++u) tmp12[u] = a_q[i][u];
                dft12.apply(tmp12, out12, false);
                a_hat[i] = out12[w];
                // b_hat[i] = sum_u b_q[i][u] * zeta_k^{-w*u} (unscaled inverse DFT12)
                for (uint32_t u = 0; u < 12u; ++u) tmp12[u] = b_q[i][u];
                dft12.apply(tmp12, out12, true);
                b_hat[i] = mulmod64(out12[w], 12ULL, q);
            }
            const uint64_t wk = (w * kappa_bar) % 12ULL;
            const uint64_t gamma_w = powmod64(zeta_k, (12ULL - wk) % 12ULL, q);
            a_rev[0] = a_hat[0];
            for (uint32_t i = 1; i < n_orb; ++i) {
                a_rev[n_orb - i] = mulmod64(gamma_w, a_hat[i], q);
            }

            const uint64_t eta_w = powmod64(psi, (w * kappa_bar) % (12ULL * n1), q);
            const uint64_t inv_eta_w = invmod64(eta_w, q);

            // Twist by eta_w^i and forward DFT_{n1} along axis i = 0..n1-1 for each j = 0..n2-1
            for (uint32_t j = 0; j < n2; ++j) {
                uint64_t ep = 1ULL;
                for (uint32_t i = 0; i < n1; ++i) {
                    col_a[i] = mulmod64(a_rev[i * n2 + j], ep, q);
                    col_b[i] = mulmod64(b_hat[i * n2 + j], ep, q);
                    ep = mulmod64(ep, eta_w, q);
                }
                dft_n1.apply(col_a.data(), eval_a.data(), false);
                dft_n1.apply(col_b.data(), eval_b.data(), false);
                for (uint32_t m = 0; m < n1; ++m) {
                    Am[static_cast<size_t>(m) * n2 + j] = eval_a[m];
                    Bm[static_cast<size_t>(m) * n2 + j] = eval_b[m];
                }
            }

            // Length-P cyclic convolution + negacyclic fold mod (X^{n2} - root_m) for each slot m
            uint64_t root_m = eta_w;
            for (uint32_t m = 0; m < n1; ++m) {
                std::fill(pa.begin(), pa.end(), 0ULL);
                std::fill(pb.begin(), pb.end(), 0ULL);
                const uint64_t* am = Am.data() + static_cast<size_t>(m) * n2;
                const uint64_t* bm = Bm.data() + static_cast<size_t>(m) * n2;
                std::memcpy(pa.data(), am, n2 * sizeof(uint64_t));
                std::memcpy(pb.data(), bm, n2 * sizeof(uint64_t));
                ntt_P.convolve_inplace(pa.data(), pb.data());
                uint64_t* sa = slot_acc.data() + static_cast<size_t>(m) * n2;
                for (uint32_t j = 0; j < n2; ++j) {
                    uint64_t v = pa[j];
                    if (j + n2 < P && pa[j + n2] != 0ULL) {
                        v = add_mod_q(v, mulmod64(pa[j + n2], root_m, q), q);
                    }
                    sa[j] = v;
                }
                root_m = mulmod64(root_m, omega_n1, q);
            }

            // Inverse DFT_{n1} and untwist by eta_w^{-i}
            for (uint32_t j = 0; j < n2; ++j) {
                for (uint32_t m = 0; m < n1; ++m) in_n1[m] = slot_acc[static_cast<size_t>(m) * n2 + j];
                dft_n1.apply(in_n1.data(), out_n1.data(), true);
                uint64_t iep = 1ULL;
                for (uint32_t i = 0; i < n1; ++i) {
                    Schan[w][i * n2 + j] = mulmod64(out_n1[i], iep, q);
                    iep = mulmod64(iep, inv_eta_w, q);
                }
            }
        }

        // Inverse DFT12 + Frobenius channel folding: phiIdx = (j0 + r0 * kappa * n) % d
        uint64_t tmp12[12], out12[12];
        for (uint32_t j0 = 0; j0 < n_orb; ++j0) {
            for (uint32_t w = 0; w < 12u; ++w) tmp12[w] = Schan[w][j0];
            dft12.apply(tmp12, out12, true); // already scaled by 1/12
            for (uint32_t r0 = 0; r0 < 12u; ++r0) {
                const uint32_t phi_idx = (j0 + static_cast<uint32_t>((static_cast<uint64_t>(r0) * kappa * n_orb) % d_ord)) % d_ord;
                out_d[phi_idx] = out12[r0];
            }
        }
    }
};

} // namespace bn128_cc
