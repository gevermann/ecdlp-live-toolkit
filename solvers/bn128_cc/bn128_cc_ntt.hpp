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
#include "bn128_cc_simd.hpp"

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

// Fused 48-bit packer: 8 x uint64_t (< 2^48) -> 48 bytes (6.00 B/elem, -4% vs 50b!).
// Used with 6x<2^48 Hoeffding-bounded CRT primes on bn-128 CAND_2619B_P20x25 (Hanhimaki #3829).
inline void pack8_48bit(const uint64_t in[8], uint8_t out[48]) noexcept {
    const uint64_t m48 = (1ULL << 48) - 1ULL;
    const uint64_t v0 = in[0] & m48, v1 = in[1] & m48, v2 = in[2] & m48, v3 = in[3] & m48;
    const uint64_t v4 = in[4] & m48, v5 = in[5] & m48, v6 = in[6] & m48, v7 = in[7] & m48;
    const uint64_t w0 = v0 | (v1 << 48);
    const uint64_t w1 = (v1 >> 16) | (v2 << 32);
    const uint64_t w2 = (v2 >> 32) | (v3 << 16);
    const uint64_t w3 = v4 | (v5 << 48);
    const uint64_t w4 = (v5 >> 16) | (v6 << 32);
    const uint64_t w5 = (v6 >> 32) | (v7 << 16);
    std::memcpy(out + 0,  &w0, 8);
    std::memcpy(out + 8,  &w1, 8);
    std::memcpy(out + 16, &w2, 8);
    std::memcpy(out + 24, &w3, 8);
    std::memcpy(out + 32, &w4, 8);
    std::memcpy(out + 40, &w5, 8);
}

inline void unpack8_48bit(const uint8_t in[48], uint64_t out[8]) noexcept {
    const uint64_t m48 = (1ULL << 48) - 1ULL;
    uint64_t w0, w1, w2, w3, w4, w5;
    std::memcpy(&w0, in + 0,  8);
    std::memcpy(&w1, in + 8,  8);
    std::memcpy(&w2, in + 16, 8);
    std::memcpy(&w3, in + 24, 8);
    std::memcpy(&w4, in + 32, 8);
    std::memcpy(&w5, in + 40, 8);
    out[0] = w0 & m48;
    out[1] = ((w0 >> 48) | (w1 << 16)) & m48;
    out[2] = ((w1 >> 32) | (w2 << 32)) & m48;
    out[3] = (w2 >> 16) & m48;
    out[4] = w3 & m48;
    out[5] = ((w3 >> 48) | (w4 << 16)) & m48;
    out[6] = ((w4 >> 32) | (w5 << 32)) & m48;
    out[7] = (w5 >> 16) & m48;
}

// ============================================================================
// Iterative Power-of-2 Cooley-Tukey / Gentleman-Sande Harvey-Shoup NTT
// ============================================================================
struct Pow2NTT {
    uint64_t q = 0;
    uint64_t q2 = 0;
    uint64_t q_inv52 = 0;
    size_t N = 0;
    int logN = 0;
    uint64_t invN = 0;
    uint64_t invN_ws52 = 0;
    uint64_t invN_r52 = 0;
    uint64_t invN_r52_ws = 0;
    std::vector<uint64_t> fwd_w, fwd_ws52;
    std::vector<uint64_t> inv_w, inv_ws52;
    std::vector<uint32_t> bitrev;

    void init(uint64_t mod_q, size_t n, uint64_t root_n) {
        q = mod_q;
        q2 = 2ULL * mod_q;
        q_inv52 = mont_qinv52(mod_q);
        N = n;
        logN = 0;
        while ((size_t{1} << logN) < n) ++logN;
        if ((size_t{1} << logN) != n) throw std::invalid_argument("Pow2NTT requires power-of-2 N");
        invN = invmod64(n, q);
        invN_ws52 = shoup_precomp_backend(invN, q);
        const uint64_t r52 = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 52) % q);
        invN_r52 = mulmod64(invN, r52, q);
        invN_r52_ws = shoup_precomp_backend(invN_r52, q);

        fwd_w.assign(N, 1ULL);
        fwd_ws52.assign(N, shoup_precomp_backend(1ULL, q));
        inv_w.assign(N, 1ULL);
        inv_ws52.assign(N, shoup_precomp_backend(1ULL, q));
        const uint64_t inv_root = invmod64(root_n, q);

        for (size_t mh = 1; mh < N; mh <<= 1) {
            const uint64_t sf = powmod64(root_n, N / (2 * mh), q);
            const uint64_t si = powmod64(inv_root, N / (2 * mh), q);
            uint64_t cf = 1ULL, ci = 1ULL;
            for (size_t j = 0; j < mh; ++j) {
                fwd_w[mh + j] = cf;
                fwd_ws52[mh + j] = shoup_precomp_backend(cf, q);
                inv_w[mh + j] = ci;
                inv_ws52[mh + j] = shoup_precomp_backend(ci, q);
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
    // Uses AVX-512 IFMA52 8-lane blocks automatically on Zen 5 / Emerald Rapids!
    void forward(uint64_t* a) const noexcept {
        for (size_t m = N; m >= 2; m >>= 1) {
            const size_t mh = m >> 1;
            const uint64_t* w = fwd_w.data() + mh;
            const uint64_t* ws = fwd_ws52.data() + mh;
            for (size_t blk = 0; blk < N; blk += m) {
                dif_block_50(a + blk, a + blk + mh, w, ws, mh, q, q2);
            }
        }
        reduce_4q_to_q_50(a, N, q);
    }

    // Inverse DIT (bit-reversed -> natural, scaled by `scale`, outputs in [0, q)).
    void inverse_scaled(uint64_t* a, uint64_t scale, uint64_t scale_ws) const noexcept {
        for (size_t m = 2; m <= N; m <<= 1) {
            const size_t mh = m >> 1;
            const uint64_t* w = inv_w.data() + mh;
            const uint64_t* ws = inv_ws52.data() + mh;
            for (size_t blk = 0; blk < N; blk += m) {
                dit_block_50(a + blk, a + blk + mh, w, ws, mh, q, q2);
            }
        }
        scale_mod_50(a, N, scale, scale_ws, q);
    }

    // Inverse DIT (bit-reversed -> natural, scaled by 1/N, outputs in [0, q)).
    void inverse(uint64_t* a) const noexcept {
        inverse_scaled(a, invN, invN_ws52);
    }

    // Fast cyclic convolution C = A * B mod (X^N - 1) using DIF/IDIT (zero bitrev!).
    // Uses R=2^52 Montgomery pointwise multiply with 2^52 absorbed into invN (0 extra passes!).
    // Handles aliasing (a == b) safely by squaring in frequency domain.
    void convolve_inplace(uint64_t* a, uint64_t* b) const noexcept {
        if (a == b) {
            forward(a);
            pointwise_mul_mont_50(a, a, N, q, q_inv52);
            inverse_scaled(a, invN_r52, invN_r52_ws);
            return;
        }
        forward(a);
        forward(b);
        pointwise_mul_mont_50(a, b, N, q, q_inv52);
        inverse_scaled(a, invN_r52, invN_r52_ws);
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
    uint64_t invM_ws = 0;
    std::vector<uint64_t> tbl_fwd;    // [M*M] for small M <= 80
    std::vector<uint64_t> tbl_fwd_ws; // Shoup precomp for tbl_fwd
    std::vector<uint64_t> tbl_inv;
    std::vector<uint64_t> tbl_inv_ws; // Shoup precomp for tbl_inv (includes invM)
    bool use_table = false;

    // Coprime Good-Thomas split M = f0 * f1 (gcd(f0, f1) == 1)
    uint32_t f0 = 0, f1 = 0;
    std::vector<uint32_t> map_idx; // map_idx[i0 * f1 + i1] = (i0 * f1 + i1 * f0) % M
    std::vector<uint32_t> inv_map;
    std::vector<GenericDFTPlan> subs; // size 0 or 2

    // Non-coprime Cooley-Tukey 2D split M = f0 * f1 (e.g., 37 * 37 = 1369 for CAND_730B_P20)
    bool use_ct = false;
    std::vector<uint64_t> ct_tw_fwd, ct_tw_fwd_ws;
    std::vector<uint64_t> ct_tw_inv, ct_tw_inv_ws;

    // Bluestein chirp-z DFT for arbitrary odd prime M > 80 (when pow2 L >= 2*M - 1 divides q - 1)
    bool use_bluestein = false;
    uint32_t blue_L = 0;
    Pow2NTT blue_ntt;
    std::vector<uint64_t> blue_chirp_fwd, blue_chirp_fwd_ws;
    std::vector<uint64_t> blue_chirp_inv, blue_chirp_inv_ws;
    std::vector<uint64_t> blue_out_inv, blue_out_inv_ws;
    std::vector<uint64_t> blue_b_fwd_ntt, blue_b_inv_ntt;

    // Specialized branchless half_q Rader DFT for primes M in {7, 13, 37} when (M - 1) | (q - 1).
    // Replaces c_{3,0} = (w3 + w3^2)/2 = -1/2 mod q with branchless half_mod_odd_q (saves 1 mul
    // per DFT-3 butterfly; credited to Juho Hanhimaki, bls12-184-campaign ntt50.hpp, MIT).
    bool use_rader = false;
    uint32_t r_len = 0;                    // M - 1 in {6, 12, 36}
    uint64_t r_w4 = 1;                     // primitive 4th root (M=13, 37)
    uint64_t r_w4_ws = 0;
    uint64_t r_w9 = 1;                     // primitive 9th root for Rader-37 (conv_len = 36)
    uint64_t r_w9_ws = 0;
    uint64_t r_w9_2 = 1, r_w9_2_ws = 0;
    uint64_t r_w9_4 = 1, r_w9_4_ws = 0;
    uint64_t r_c31 = 1;                    // (w3 - w3^2)/2 mod q (exact Winograd DFT-3!)
    uint64_t r_c31_ws = 0;
    std::vector<uint32_t> r_perm_in;       // g^k mod M
    std::vector<uint32_t> r_perm_out;      // g^{-k} mod M
    std::vector<uint64_t> r_H_fwd;         // DFT(b_fwd) / (M - 1)
    std::vector<uint64_t> r_H_inv;         // DFT(b_inv) / (M - 1)
    std::vector<uint64_t> r_H_fwd_ws;
    std::vector<uint64_t> r_H_inv_ws;

    static uint32_t gcd32(uint32_t a, uint32_t b) noexcept {
        while (b) { uint32_t t = a % b; a = b; b = t; }
        return a;
    }

    // Small cyclic convolution DFT of length L in {6, 12, 36} using branchless half_q DFT-3!
    inline void dft3_halfq(uint64_t& a, uint64_t& b, uint64_t& c) const noexcept {
        const uint64_t s = add_mod_q(b, c, q);
        const uint64_t d = sub_mod_q(b, c, q);
        const uint64_t base = sub_mod_q(a, half_mod_odd_q(s, q), q);
        uint64_t t = shoup_mul_lazy_fast64(d, r_c31, r_c31_ws, q);
        if (t >= q) t -= q;
        a = add_mod_q(a, s, q);
        b = add_mod_q(base, t, q);
        c = sub_mod_q(base, t, q);
    }

    inline uint64_t shoup_mul_1q(uint64_t a, uint64_t w, uint64_t ws) const noexcept {
        uint64_t p = shoup_mul_lazy_fast64(a, w, ws, q);
        return p >= q ? (p - q) : p;
    }

    inline void small_dft_halfq(uint64_t* v, bool inv) const noexcept {
        (void)inv;
        if (r_len == 6u) {
            uint64_t t[6];
            for (int i1 = 0; i1 < 3; ++i1) {
                const uint64_t a = v[(2 * i1) % 6], b = v[(3 + 2 * i1) % 6];
                t[i1] = add_mod_q(a, b, q);
                t[3 + i1] = sub_mod_q(a, b, q);
            }
            for (int i0 = 0; i0 < 2; ++i0) {
                uint64_t x0 = t[3 * i0 + 0], x1 = t[3 * i0 + 1], x2 = t[3 * i0 + 2];
                dft3_halfq(x0, x2, x1);
                v[(3 * i0 + 0) % 6] = x0;
                v[(3 * i0 + 2) % 6] = x1;
                v[(3 * i0 + 4) % 6] = x2;
            }
        } else if (r_len == 12u) {
            uint64_t t[12];
            for (int i1 = 0; i1 < 3; ++i1) {
                const uint64_t a0 = v[(0 + 4 * i1) % 12];
                const uint64_t a1 = v[(3 + 4 * i1) % 12];
                const uint64_t a2 = v[(6 + 4 * i1) % 12];
                const uint64_t a3 = v[(9 + 4 * i1) % 12];
                const uint64_t s02 = add_mod_q(a0, a2, q), d02 = sub_mod_q(a0, a2, q);
                const uint64_t s13 = add_mod_q(a1, a3, q), d13 = sub_mod_q(a1, a3, q);
                const uint64_t d13_w = shoup_mul_1q(d13, r_w4, r_w4_ws);
                t[0 * 3 + i1] = add_mod_q(s02, s13, q);
                t[1 * 3 + i1] = sub_mod_q(d02, d13_w, q);
                t[2 * 3 + i1] = sub_mod_q(s02, s13, q);
                t[3 * 3 + i1] = add_mod_q(d02, d13_w, q);
            }
            for (int k0 = 0; k0 < 4; ++k0) {
                uint64_t x0 = t[k0 * 3 + 0], x1 = t[k0 * 3 + 1], x2 = t[k0 * 3 + 2];
                dft3_halfq(x0, x1, x2);
                v[(3 * k0 + 0) % 12] = x0;
                v[(3 * k0 + 4) % 12] = x1;
                v[(3 * k0 + 8) % 12] = x2;
            }
        } else {
            uint64_t t[36];
            for (int i1 = 0; i1 < 9; ++i1) {
                const uint64_t a0 = v[(0 + 4 * i1) % 36];
                const uint64_t a1 = v[(9 + 4 * i1) % 36];
                const uint64_t a2 = v[(18 + 4 * i1) % 36];
                const uint64_t a3 = v[(27 + 4 * i1) % 36];
                const uint64_t s02 = add_mod_q(a0, a2, q), d02 = sub_mod_q(a0, a2, q);
                const uint64_t s13 = add_mod_q(a1, a3, q), d13 = sub_mod_q(a1, a3, q);
                const uint64_t d13_w = shoup_mul_1q(d13, r_w4, r_w4_ws);
                t[0 * 9 + i1] = add_mod_q(s02, s13, q);
                t[1 * 9 + i1] = add_mod_q(d02, d13_w, q);
                t[2 * 9 + i1] = sub_mod_q(s02, s13, q);
                t[3 * 9 + i1] = sub_mod_q(d02, d13_w, q);
            }
            for (int k0 = 0; k0 < 4; ++k0) {
                uint64_t* r = t + k0 * 9;
                uint64_t c[9];
                for (int j = 0; j < 3; ++j) {
                    uint64_t x0 = r[j], x1 = r[j + 3], x2 = r[j + 6];
                    dft3_halfq(x0, x1, x2);
                    c[j] = x0;
                    c[3 + j] = x1;
                    c[6 + j] = x2;
                }
                c[4] = shoup_mul_1q(c[4], r_w9, r_w9_ws);
                c[5] = shoup_mul_1q(c[5], r_w9_2, r_w9_2_ws);
                c[7] = shoup_mul_1q(c[7], r_w9_2, r_w9_2_ws);
                c[8] = shoup_mul_1q(c[8], r_w9_4, r_w9_4_ws);
                for (int j = 0; j < 3; ++j) {
                    uint64_t x0 = c[3 * j + 0], x1 = c[3 * j + 1], x2 = c[3 * j + 2];
                    dft3_halfq(x0, x1, x2);
                    v[(9 * k0 + 4 * (0 + j)) % 36] = x0;
                    v[(9 * k0 + 4 * (3 + j)) % 36] = x1;
                    v[(9 * k0 + 4 * (6 + j)) % 36] = x2;
                }
            }
        }
    }

    bool try_init_rader(uint64_t mod_q, uint32_t len_M, uint64_t root_M) {
        if (len_M != 7u && len_M != 13u && len_M != 37u) return false;
        const uint32_t L = len_M - 1u;
        if ((mod_q - 1ULL) % L != 0ULL) return false;
        // Find primitive root g_m mod M (3 for 7, 2 for 13, 2 for 37).
        const uint32_t g_m = (len_M == 7u) ? 3u : 2u;
        // Find primitive L-th root of unity mod q via small trial from 2.
        auto is_prim_L = [&](uint64_t w) {
            if (powmod64(w, L, mod_q) != 1ULL) return false;
            if (powmod64(w, L / 2u, mod_q) == 1ULL) return false;
            if (powmod64(w, L / 3u, mod_q) == 1ULL) return false;
            return true;
        };
        uint64_t wL = 0;
        for (uint64_t base = 2ULL; base < 200ULL; ++base) {
            const uint64_t cand = powmod64(base, (mod_q - 1ULL) / L, mod_q);
            if (is_prim_L(cand)) { wL = cand; break; }
        }
        if (wL == 0) return false;
        use_rader = true;
        r_len = L;
        // Match exact primitive roots used by small_dft_halfq's Good-Thomas decomposition:
        //   L=6:  w3 = wL^2  (use wL^2 -> c31 = (w3 - w3^2)/2)
        //   L=12: w4 = wL^3, w3 = wL^4
        //   L=36: w4 = wL^9, w9 = wL^16 (since 4^2 = 16 mod 36), w3 = w9^3 = wL^12
        uint64_t w3 = 1ULL;
        if (L == 6u) {
            w3 = powmod64(wL, 2ULL, mod_q);
            r_w4 = 1ULL;
            r_w9 = 1ULL;
        } else if (L == 12u) {
            r_w4 = powmod64(wL, 3ULL, mod_q);
            w3 = powmod64(wL, 4ULL, mod_q);
            r_w9 = 1ULL;
        } else {
            r_w4 = powmod64(wL, 9ULL, mod_q);
            r_w9 = powmod64(wL, 16ULL, mod_q);
            w3 = powmod64(r_w9, 3ULL, mod_q);
        }
        const uint64_t w3_2 = mulmod64(w3, w3, mod_q);
        r_w4_ws = shoup_precomp_fast64(r_w4, mod_q);
        r_w9_ws = shoup_precomp_fast64(r_w9, mod_q);
        r_w9_2 = mulmod64(r_w9, r_w9, mod_q);
        r_w9_4 = mulmod64(r_w9_2, r_w9_2, mod_q);
        r_w9_2_ws = shoup_precomp_fast64(r_w9_2, mod_q);
        r_w9_4_ws = shoup_precomp_fast64(r_w9_4, mod_q);
        r_c31 = half_mod_odd_q(sub_mod_q(w3, w3_2, mod_q), mod_q);
        r_c31_ws = shoup_precomp_fast64(r_c31, mod_q);

        r_perm_in.resize(L);
        r_perm_out.resize(L);
        uint32_t cur = 1u;
        for (uint32_t k = 0; k < L; ++k) {
            r_perm_in[k] = cur;
            cur = (cur * g_m) % len_M;
        }
        for (uint32_t k = 0; k < L; ++k) {
            r_perm_out[k] = r_perm_in[(L - k) % L];
        }
        const uint64_t invL = invmod64(L, mod_q);
        const uint64_t invL_M = mulmod64(invL, invM, mod_q);
        r_H_fwd.resize(L);
        r_H_inv.resize(L);
        r_H_fwd_ws.resize(L);
        r_H_inv_ws.resize(L);
        for (uint32_t k = 0; k < L; ++k) {
            r_H_fwd[k] = powmod64(root_M, r_perm_out[k], mod_q);
            r_H_inv[k] = powmod64(inv_root, r_perm_out[k], mod_q);
        }
        small_dft_halfq(r_H_fwd.data(), false);
        small_dft_halfq(r_H_inv.data(), false);
        for (uint32_t k = 0; k < L; ++k) {
            r_H_fwd[k] = mulmod64(r_H_fwd[k], invL, mod_q);
            r_H_inv[k] = mulmod64(r_H_inv[k], invL_M, mod_q);
            r_H_fwd_ws[k] = shoup_precomp_fast64(r_H_fwd[k], mod_q);
            r_H_inv_ws[k] = shoup_precomp_fast64(r_H_inv[k], mod_q);
        }
        return true;
    }

    inline void apply_rader(const uint64_t* in, uint64_t* out, bool inv) const noexcept {
        uint64_t a[36];
        uint64_t sum = 0ULL;
        const uint32_t L = r_len;
        for (uint32_t k = 0; k < L; ++k) {
            const uint64_t v = in[r_perm_in[k]];
            a[k] = v;
            sum = add_mod_q(sum, v, q);
        }
        const uint64_t x0 = in[0];
        const uint64_t dc = add_mod_q(x0, sum, q);
        out[0] = inv ? shoup_mul_1q(dc, invM, invM_ws) : dc;
        small_dft_halfq(a, false);
        const uint64_t* H = inv ? r_H_inv.data() : r_H_fwd.data();
        const uint64_t* Hws = inv ? r_H_inv_ws.data() : r_H_fwd_ws.data();
        for (uint32_t k = 0; k < L; ++k) {
            a[k] = shoup_mul_1q(a[k], H[k], Hws[k]);
        }
        // Reverse-DFT identity: DFT(DFT(x))[m] = L * x[-m mod L] (already scaled by 1/L in H!)
        small_dft_halfq(a, false);
        const uint64_t x0_s = inv ? shoup_mul_1q(x0, invM, invM_ws) : x0;
        for (uint32_t k = 0; k < L; ++k) {
            // Index (-k) mod L recovers cyclic conv[k] (since second forward DFT flips sign)
            out[r_perm_out[k]] = add_mod_q(x0_s, a[(L - k) % L], q);
        }
    }

    bool try_init_bluestein(uint64_t mod_q, uint32_t len_M, uint64_t root_M) {
        if (len_M <= 1u || (len_M & 1u) == 0u || mod_q >= (1ULL << 50)) return false;
        uint32_t L = 1u;
        const uint32_t need = 2u * len_M - 1u;
        while (L < need) {
            if (L > (1u << 26)) return false;
            L <<= 1;
        }
        if ((mod_q - 1ULL) % L != 0ULL) return false;
        uint64_t root_L = 0;
        for (uint64_t base = 2ULL; base < 200ULL; ++base) {
            const uint64_t cand = powmod64(base, (mod_q - 1ULL) / L, mod_q);
            if (powmod64(cand, L, mod_q) == 1ULL && powmod64(cand, L / 2u, mod_q) != 1ULL) {
                root_L = cand;
                break;
            }
        }
        if (root_L == 0) return false;

        use_bluestein = true;
        blue_L = L;
        blue_ntt.init(mod_q, L, root_L);

        // Odd len_M => 2^{-1} mod len_M = (len_M + 1) / 2, so w2^2 = root_M!
        const uint64_t inv2_M = (static_cast<uint64_t>(len_M) + 1ULL) / 2ULL;
        const uint64_t w2_fwd = powmod64(root_M, inv2_M, mod_q);
        const uint64_t w2_inv = powmod64(inv_root, inv2_M, mod_q);
        const uint64_t w2_fwd_inv = invmod64(w2_fwd, mod_q);
        const uint64_t w2_inv_inv = invmod64(w2_inv, mod_q);

        blue_chirp_fwd.resize(len_M);
        blue_chirp_fwd_ws.resize(len_M);
        blue_chirp_inv.resize(len_M);
        blue_chirp_inv_ws.resize(len_M);
        blue_out_inv.resize(len_M);
        blue_out_inv_ws.resize(len_M);
        blue_b_fwd_ntt.assign(L, 0ULL);
        blue_b_inv_ntt.assign(L, 0ULL);

        for (uint32_t k = 0; k < len_M; ++k) {
            const uint64_t k2_mod = (static_cast<uint64_t>(k) * k) % len_M;
            const uint64_t cf = powmod64(w2_fwd, k2_mod, mod_q);
            const uint64_t ci = powmod64(w2_inv, k2_mod, mod_q);
            blue_chirp_fwd[k] = cf;
            blue_chirp_fwd_ws[k] = shoup_precomp_fast64(cf, mod_q);
            blue_chirp_inv[k] = ci;
            blue_chirp_inv_ws[k] = shoup_precomp_fast64(ci, mod_q);
            blue_out_inv[k] = mulmod64(ci, invM, mod_q);
            blue_out_inv_ws[k] = shoup_precomp_fast64(blue_out_inv[k], mod_q);

            const uint64_t bf = powmod64(w2_fwd_inv, k2_mod, mod_q);
            const uint64_t bi = powmod64(w2_inv_inv, k2_mod, mod_q);
            blue_b_fwd_ntt[k] = bf;
            blue_b_inv_ntt[k] = bi;
            if (k > 0u) {
                blue_b_fwd_ntt[L - k] = bf;
                blue_b_inv_ntt[L - k] = bi;
            }
        }
        blue_ntt.forward(blue_b_fwd_ntt.data());
        blue_ntt.forward(blue_b_inv_ntt.data());
        return true;
    }

    void init(uint64_t mod_q, uint32_t len_M, uint64_t root_M) {
        q = mod_q;
        M = len_M;
        root = root_M;
        inv_root = invmod64(root_M, q);
        invM = invmod64(M, q);
        invM_ws = shoup_precomp_fast64(invM, q);
        subs.clear();
        tbl_fwd.clear();
        tbl_fwd_ws.clear();
        tbl_inv.clear();
        tbl_inv_ws.clear();
        ct_tw_fwd.clear();
        ct_tw_fwd_ws.clear();
        ct_tw_inv.clear();
        ct_tw_inv_ws.clear();
        blue_chirp_fwd.clear();
        blue_chirp_fwd_ws.clear();
        blue_chirp_inv.clear();
        blue_chirp_inv_ws.clear();
        blue_out_inv.clear();
        blue_out_inv_ws.clear();
        blue_b_fwd_ntt.clear();
        blue_b_inv_ntt.clear();
        use_table = false;
        use_rader = false;
        use_ct = false;
        use_bluestein = false;

        if (try_init_rader(mod_q, len_M, root_M)) {
            return;
        }

        // Factor into two coprime factors (balanced Good-Thomas split) BEFORE falling back to O(M^2) table.
        uint32_t best0 = 0;
        for (uint32_t d = 2; d * d <= M; ++d) {
            if (M % d == 0 && gcd32(d, M / d) == 1u) best0 = d;
        }
        if (best0 == 0) {
            if (M <= 80u) {
                use_table = true;
                const size_t sz = static_cast<size_t>(M) * M;
                tbl_fwd.resize(sz);
                tbl_fwd_ws.resize(sz);
                tbl_inv.resize(sz);
                tbl_inv_ws.resize(sz);
                for (uint32_t k = 0; k < M; ++k) {
                    const uint64_t sf = powmod64(root, k, q);
                    const uint64_t si = powmod64(inv_root, k, q);
                    uint64_t cf = 1ULL, ci = invM; // absorb 1/M into inverse table!
                    for (uint32_t j = 0; j < M; ++j) {
                        const size_t idx = static_cast<size_t>(k) * M + j;
                        tbl_fwd[idx] = cf;
                        tbl_fwd_ws[idx] = shoup_precomp_fast64(cf, q);
                        tbl_inv[idx] = ci;
                        tbl_inv_ws[idx] = shoup_precomp_fast64(ci, q);
                        cf = mulmod64(cf, sf, q);
                        ci = mulmod64(ci, si, q);
                    }
                }
                return;
            }
            // Non-coprime Cooley-Tukey 2D split (e.g., 1369 = 37 * 37 in CAND_730B_P20).
            uint32_t ct_d = 0;
            for (uint32_t d = 2; d * d <= M; ++d) {
                if (M % d == 0) ct_d = d;
            }
            if (ct_d != 0) {
                use_ct = true;
                f0 = ct_d;
                f1 = M / ct_d;
                const size_t sz = static_cast<size_t>(f0) * f1;
                ct_tw_fwd.resize(sz);
                ct_tw_fwd_ws.resize(sz);
                ct_tw_inv.resize(sz);
                ct_tw_inv_ws.resize(sz);
                for (uint32_t k0 = 0; k0 < f0; ++k0) {
                    const uint64_t sf = powmod64(root, k0, q);
                    const uint64_t si = powmod64(inv_root, k0, q);
                    uint64_t cf = 1ULL, ci = 1ULL;
                    for (uint32_t j1 = 0; j1 < f1; ++j1) {
                        const size_t idx = static_cast<size_t>(k0) * f1 + j1;
                        ct_tw_fwd[idx] = cf;
                        ct_tw_fwd_ws[idx] = shoup_precomp_fast64(cf, q);
                        ct_tw_inv[idx] = ci;
                        ct_tw_inv_ws[idx] = shoup_precomp_fast64(ci, q);
                        cf = mulmod64(cf, sf, q);
                        ci = mulmod64(ci, si, q);
                    }
                }
                subs.resize(2);
                subs[0].init(q, f0, powmod64(root, f1, q));
                subs[1].init(q, f1, powmod64(root, f0, q));
                return;
            }
            if (try_init_bluestein(mod_q, len_M, root_M)) {
                return;
            }
            throw std::invalid_argument("GenericDFTPlan requires small prime <= 80, composite, or Bluestein-compatible prime");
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

    // Zero-heap recursive workspace for Good-Thomas / Cooley-Tukey / Bluestein DFT (L2-resident per thread!).
    struct Workspace {
        std::vector<uint64_t> buf;
        std::vector<uint64_t> row_in;
        std::vector<uint64_t> row_out;
        std::vector<uint64_t> blue_buf;
        std::vector<Workspace> sub_ws;

        void init_for(const GenericDFTPlan& plan) {
            if (plan.use_table || plan.use_rader) return;
            if (plan.use_bluestein) {
                blue_buf.resize(plan.blue_L);
                return;
            }
            buf.resize(plan.M);
            row_in.resize(std::max(plan.f0, plan.f1));
            row_out.resize(std::max(plan.f0, plan.f1));
            sub_ws.resize(2);
            sub_ws[0].init_for(plan.subs[0]);
            sub_ws[1].init_for(plan.subs[1]);
        }
    };

    // Evaluates X[k] = sum_{j=0}^{M-1} x[j] * (inv ? inv_root : root)^{j*k} mod q.
    // When inv == true, scales by 1/M. Zero heap allocations when using Workspace!
    void apply_ws(const uint64_t* in, uint64_t* out, bool inv, Workspace& ws) const noexcept {
        assert(in != out || (!use_table && !use_rader));
        if (use_rader) {
            apply_rader(in, out, inv);
            return;
        }
        if (use_bluestein) {
            const uint64_t* in_c = inv ? blue_chirp_inv.data() : blue_chirp_fwd.data();
            const uint64_t* in_c_ws = inv ? blue_chirp_inv_ws.data() : blue_chirp_fwd_ws.data();
            const uint64_t* out_c = inv ? blue_out_inv.data() : blue_chirp_fwd.data();
            const uint64_t* out_c_ws = inv ? blue_out_inv_ws.data() : blue_chirp_fwd_ws.data();
            const uint64_t* b_ntt = inv ? blue_b_inv_ntt.data() : blue_b_fwd_ntt.data();
            for (uint32_t j = 0; j < M; ++j) {
                ws.blue_buf[j] = shoup_mul_1q(in[j], in_c[j], in_c_ws[j]);
            }
            std::fill(ws.blue_buf.begin() + M, ws.blue_buf.end(), 0ULL);
            blue_ntt.forward(ws.blue_buf.data());
            pointwise_mul_mont_50(ws.blue_buf.data(), b_ntt, blue_L, q, blue_ntt.q_inv52);
            blue_ntt.inverse_scaled(ws.blue_buf.data(), blue_ntt.invN_r52, blue_ntt.invN_r52_ws);
            for (uint32_t k = 0; k < M; ++k) {
                out[k] = shoup_mul_1q(ws.blue_buf[k], out_c[k], out_c_ws[k]);
            }
            return;
        }
        if (use_table) {
            const uint64_t* tbl = inv ? tbl_inv.data() : tbl_fwd.data();
            const uint64_t* tbl_ws = inv ? tbl_inv_ws.data() : tbl_fwd_ws.data();
            for (uint32_t k = 0; k < M; ++k) {
                const size_t base = static_cast<size_t>(k) * M;
                const uint64_t* row = tbl + base;
                const uint64_t* rws = tbl_ws + base;
                uint64_t acc = 0ULL;
                for (uint32_t j = 0; j < M; ++j) {
                    acc = add_mod_q(acc, shoup_mul_1q(in[j], row[j], rws[j]), q);
                }
                out[k] = acc;
            }
            return;
        }
        if (use_ct) {
            const uint64_t* tw = inv ? ct_tw_inv.data() : ct_tw_fwd.data();
            const uint64_t* twws = inv ? ct_tw_inv_ws.data() : ct_tw_fwd_ws.data();
            for (uint32_t j1 = 0; j1 < f1; ++j1) {
                for (uint32_t j0 = 0; j0 < f0; ++j0) ws.row_in[j0] = in[static_cast<size_t>(j0) * f1 + j1];
                subs[0].apply_ws(ws.row_in.data(), ws.row_out.data(), inv, ws.sub_ws[0]);
                for (uint32_t k0 = 0; k0 < f0; ++k0) {
                    const size_t idx = static_cast<size_t>(k0) * f1 + j1;
                    ws.buf[idx] = shoup_mul_1q(ws.row_out[k0], tw[idx], twws[idx]);
                }
            }
            for (uint32_t k0 = 0; k0 < f0; ++k0) {
                subs[1].apply_ws(ws.buf.data() + static_cast<size_t>(k0) * f1, ws.row_out.data(), inv, ws.sub_ws[1]);
                for (uint32_t k1 = 0; k1 < f1; ++k1) out[static_cast<size_t>(k1) * f0 + k0] = ws.row_out[k1];
            }
            return;
        }
        for (uint32_t i0 = 0; i0 < f0; ++i0) {
            for (uint32_t i1 = 0; i1 < f1; ++i1) ws.row_in[i1] = in[map_idx[i0 * f1 + i1]];
            subs[1].apply_ws(ws.row_in.data(), ws.buf.data() + static_cast<size_t>(i0) * f1, inv, ws.sub_ws[1]);
        }
        for (uint32_t k1 = 0; k1 < f1; ++k1) {
            for (uint32_t i0 = 0; i0 < f0; ++i0) ws.row_in[i0] = ws.buf[static_cast<size_t>(i0) * f1 + k1];
            subs[0].apply_ws(ws.row_in.data(), ws.row_out.data(), inv, ws.sub_ws[0]);
            for (uint32_t k0 = 0; k0 < f0; ++k0) out[map_idx[k0 * f1 + k1]] = ws.row_out[k0];
        }
    }

    void apply(const uint64_t* in, uint64_t* out, bool inv) const {
        Workspace ws;
        ws.init_for(*this);
        apply_ws(in, out, inv, ws);
    }
};

// ============================================================================
// Explicit-CRT RNS Context (Theorem 3.2 + Prop. 3.3 zero-cost R_M^{-2} cancel)
// Uses unreduced (N+1)=3-limb integer MAC + integer Barrett q28 quotient
// (matching poly_crt.hpp; zero std::llround, 1 fp.mont_mul instead of t!).
// ============================================================================
struct ExplicitCRT128 {
    Mod128 fp{};
    bool absorb_mont_sq = false;
    bool use_fast_mac = false;
    std::vector<uint64_t> q;
    std::vector<uint64_t> half_q;
    std::vector<double> inv_q_dbl;
    std::vector<uint64_t> inv_Ms;
    std::vector<uint64_t> inv_Ms_ws;
    std::vector<uint64_t> two64_mod_q;
    std::vector<uint64_t> q28_barrett_M; // floor(2^92 / q_s)
    std::vector<U128> Ms_mod_p_m;        // in Mont128 (with optional R_M^{-2} absorbed!)
    U128 Q_mod_p_m{};                    // for >=2^51 fallback path
    std::vector<U128> k_Q_mod_p;         // (k * Q * scale) mod p for k = 0..t (standard form!)

    void init(const Mod128& fp_ctx, const std::vector<uint64_t>& primes, bool absorb_r_m_sq = true) {
        fp = fp_ctx;
        absorb_mont_sq = absorb_r_m_sq;
        const size_t t = primes.size();
        q = primes;
        half_q.resize(t);
        inv_q_dbl.resize(t);
        inv_Ms.resize(t);
        inv_Ms_ws.resize(t);
        two64_mod_q.resize(t);
        q28_barrett_M.resize(t);
        Ms_mod_p_m.resize(t);
        k_Q_mod_p.resize(t + 1u);

        use_fast_mac = (t > 0 && t <= 16);
        for (uint64_t qs : q) {
            if (qs <= (1ULL << 28) || qs >= (1ULL << 51)) { use_fast_mac = false; break; }
        }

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
            q28_barrett_M[s] = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 92) / qs);

            uint64_t Ms_mod_qs = 1ULL;
            U128 Ms_p_m = fp.one_mont;
            for (size_t j = 0; j < t; ++j) {
                if (j == s) continue;
                Ms_mod_qs = mulmod64(Ms_mod_qs, q[j] % qs, qs);
                Ms_p_m = fp.mont_mul(Ms_p_m, fp.from_u64(q[j]));
            }
            inv_Ms[s] = invmod64(Ms_mod_qs, qs);
            inv_Ms_ws[s] = shoup_precomp_fast64(inv_Ms[s], qs);
            Ms_mod_p_m[s] = fp.mont_mul(Ms_p_m, scale_m);
            q_prod_m = fp.mont_mul(q_prod_m, fp.from_u64(qs));
        }
        Q_mod_p_m = fp.mont_mul(q_prod_m, scale_m);
        const U128 Q_std = fp.from_mont(Q_mod_p_m);
        k_Q_mod_p[0] = U128{0, 0};
        for (size_t k = 1; k <= t; ++k) {
            k_Q_mod_p[k] = fp.add(k_Q_mod_p[k - 1], Q_std);
        }
    }

    inline uint32_t q28_quot(size_t s, uint64_t y_s) const noexcept {
        uint64_t t = static_cast<uint64_t>(
            (static_cast<unsigned __int128>(y_s) * q28_barrett_M[s]) >> 64);
        if (static_cast<unsigned __int128>(t + 1ULL) * q[s] <=
            (static_cast<unsigned __int128>(y_s) << 28)) {
            ++t;
        }
        return static_cast<uint32_t>(t);
    }

    // Reconstruct canonical centered X in (-Q/2, Q/2) mod p from t residues in [0, q_s).
    // Uses exact unsigned 3-limb MAC for q_s < 2^51 (single fp.mont_mul), with general
    // Mont128 fallback for 62-bit GPU verification primes.
    inline U128 reconstruct(const uint64_t* res) const noexcept {
        const size_t t = q.size();
        if (use_fast_mac) {
            uint64_t acc[3] = {0ULL, 0ULL, 0ULL};
            uint64_t acc_k = 0ULL;
            for (size_t s = 0; s < t; ++s) {
                const uint64_t qs = q[s];
                uint64_t r = res[s];
                if (r >= qs) r %= qs;
                uint64_t y = shoup_mul_lazy_fast64(r, inv_Ms[s], inv_Ms_ws[s], qs);
                if (y >= qs) y -= qs;
                acc_k += static_cast<uint64_t>(q28_quot(s, y));
                if (y != 0ULL) {
                    const U128& w = Ms_mod_p_m[s];
                    unsigned __int128 c = static_cast<unsigned __int128>(y) * w.lo + acc[0];
                    acc[0] = static_cast<uint64_t>(c);
                    c = static_cast<unsigned __int128>(y) * w.hi + acc[1] + (c >> 64);
                    acc[1] = static_cast<uint64_t>(c);
                    acc[2] += static_cast<uint64_t>(c >> 64);
                }
            }
            U128 acc_fp = fp.mont_mul(U128{acc[0], acc[1]}, U128{1ULL, 0ULL});
            acc_fp = fp.add(acc_fp, fp.reduce(U128{acc[2], 0ULL}));
            uint64_t K = (acc_k + (1ULL << 27)) >> 28;
            if (K > t) K = t;
            return fp.sub(acc_fp, k_Q_mod_p[static_cast<size_t>(K)]);
        }
        U128 acc{0, 0};
        double frac_sum = 0.0;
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
    uint32_t n1 = 0, n2 = 0;
    uint64_t n_orb = 0, d_ord = 0;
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
        n_orb = pr.n_orb();
        d_ord = pr.d_ord();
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
        if (d_ord > (1ULL << 26)) {
            throw std::invalid_argument("eval_tile_mod_q is in-memory only; use stream_eval_fused_tile_all_primes for large d");
        }
        out_d.assign(static_cast<size_t>(d_ord), 0ULL);
        std::vector<std::vector<uint64_t>> Schan(12, std::vector<uint64_t>(static_cast<size_t>(n_orb), 0ULL));
        std::vector<uint64_t> a_hat(static_cast<size_t>(n_orb)), b_hat(static_cast<size_t>(n_orb)), a_rev(static_cast<size_t>(n_orb));
        std::vector<uint64_t> col_a(n1), col_b(n1), eval_a(n1), eval_b(n1);
        std::vector<uint64_t> Am(static_cast<size_t>(n1) * n2);
        std::vector<uint64_t> Bm(static_cast<size_t>(n1) * n2);
        std::vector<uint64_t> slot_acc(static_cast<size_t>(n1) * n2, 0ULL);
        std::vector<uint64_t> pa(P), pb(P), in_n1(n1), out_n1(n1);

        for (uint32_t w = 0; w < 12u; ++w) {
            uint64_t tmp12[12], out12[12];
            for (uint64_t i = 0; i < n_orb; ++i) {
                for (uint32_t u = 0; u < 12u; ++u) tmp12[u] = a_q[static_cast<size_t>(i)][u];
                dft12.apply(tmp12, out12, false);
                a_hat[static_cast<size_t>(i)] = out12[w];
                for (uint32_t u = 0; u < 12u; ++u) tmp12[u] = b_q[static_cast<size_t>(i)][u];
                dft12.apply(tmp12, out12, true);
                b_hat[static_cast<size_t>(i)] = mulmod64(out12[w], 12ULL, q);
            }
            const uint64_t wk = (w * kappa_bar) % 12ULL;
            const uint64_t gamma_w = powmod64(zeta_k, (12ULL - wk) % 12ULL, q);
            a_rev[0] = a_hat[0];
            for (uint64_t i = 1; i < n_orb; ++i) {
                a_rev[static_cast<size_t>(n_orb - i)] = mulmod64(gamma_w, a_hat[static_cast<size_t>(i)], q);
            }

            const uint64_t eta_w = powmod64(psi, (w * kappa_bar) % (12ULL * n1), q);
            const uint64_t inv_eta_w = invmod64(eta_w, q);

            for (uint32_t j = 0; j < n2; ++j) {
                uint64_t ep = 1ULL;
                for (uint32_t i = 0; i < n1; ++i) {
                    const size_t idx = static_cast<size_t>(i) * n2 + j;
                    col_a[i] = mulmod64(a_rev[idx], ep, q);
                    col_b[i] = mulmod64(b_hat[idx], ep, q);
                    ep = mulmod64(ep, eta_w, q);
                }
                dft_n1.apply(col_a.data(), eval_a.data(), false);
                dft_n1.apply(col_b.data(), eval_b.data(), false);
                for (uint32_t m = 0; m < n1; ++m) {
                    Am[static_cast<size_t>(m) * n2 + j] = eval_a[m];
                    Bm[static_cast<size_t>(m) * n2 + j] = eval_b[m];
                }
            }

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

            for (uint32_t j = 0; j < n2; ++j) {
                for (uint32_t m = 0; m < n1; ++m) in_n1[m] = slot_acc[static_cast<size_t>(m) * n2 + j];
                dft_n1.apply(in_n1.data(), out_n1.data(), true);
                uint64_t iep = 1ULL;
                for (uint32_t i = 0; i < n1; ++i) {
                    Schan[w][static_cast<size_t>(i) * n2 + j] = mulmod64(out_n1[i], iep, q);
                    iep = mulmod64(iep, inv_eta_w, q);
                }
            }
        }

        uint64_t tmp12[12], out12[12];
        for (uint64_t j0 = 0; j0 < n_orb; ++j0) {
            for (uint32_t w = 0; w < 12u; ++w) tmp12[w] = Schan[w][static_cast<size_t>(j0)];
            dft12.apply(tmp12, out12, true);
            for (uint64_t r0 = 0; r0 < 12ULL; ++r0) {
                const uint64_t phi_idx = (j0 + (r0 * kappa * n_orb) % d_ord) % d_ord;
                out_d[static_cast<size_t>(phi_idx)] = out12[r0];
            }
        }
    }
};

} // namespace bn128_cc
