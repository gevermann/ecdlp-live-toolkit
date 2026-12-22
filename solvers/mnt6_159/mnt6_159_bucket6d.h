// Clean-room MIT shared header for MNT6-159 unlimited-FB 6D special-Q lattice sieve.
// Removes sieve6d_sq_159.cu's 4,096-ideal register-array cap (Bg ~ 40k) so Bg = 1M-16M+
// and Bf = 100k-2M+ run with zero truncation using:
//   - Small ideals (ell <= L0): direct 1D line sieve into packed u16 slice buffer
//   - Large ideals (ell > L0, up to 2^31 - 1): exact O(log ell) iterative first-hit
//     + 2D Franke-Kleinjung 3-branch stepping on (c0, c1) per slice
//
// Packed counter note: two unsigned 16-bit counters share each uint32_t word (non-saturating;
// safe up to sum(lg) <= 65535 per point). prepare_bucket_ideals enforces sp.lg <= 4095.
//
// Compiles cleanly under both C++20 host compilers and CUDA nvcc (-std=c++17).
#pragma once

#include "mnt6_159_sieve6d.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mnt6_159 {

constexpr int M159_B6_MAX_H0 = 2048; // L0 <= 4096
constexpr int M159_B6_MAX_H1 = 1024; // L1 <= 2048
constexpr uint32_t M159_B6_MAX_LG = 4095u;

// Exact 2D Franke-Kleinjung basis for {(x, y) : x == s0 * y (mod ell)} with width I = L0.
// Invariants (for prime ell > I and 0 < s0 < ell):
//   -I < a0 <= 0 <= b0 < I,  a1 > 0,  b1 > 0,  b0 - a0 >= I,  b0*a1 - a0*b1 == ell.
// Special sentinel: s0 == 0 sets a0 = 0, b0 = 0, a1 = 0, b1 = 0 (handled directly).
struct FKBasis2D {
    int32_t  a0;
    int32_t  b0;
    uint32_t a1;
    uint32_t b1;
};
static_assert(sizeof(FKBasis2D) == 16, "FKBasis2D must be 16 bytes");

// Iterative O(log m) solver for smallest y >= 0 with L <= (a * y) % m <= U.
// Preconditions: 1 <= m <= 0x7fffffff, 0 <= a < m, 0 <= L <= U < m.
// Uses compact 32-bit frames (12B x 48 = 576B; max Euclidean depth for m < 2^31 is <= 45).
// Returns UINT64_MAX if no solution exists. Zero recursion, zero overflow in uint64_t.
M159_HD uint64_t min_y_in_range_u32(uint32_t m_in, uint32_t a_in, uint32_t L_in, uint32_t U_in) {
    struct Frame { uint32_t m, a, L; };
    Frame st[48];
    int sp = 0;

    uint64_t m = m_in, a = a_in, L = L_in, U = U_in;
    uint64_t res = 0ULL;
    for (;;) {
        if (L == 0ULL) {
            res = 0ULL;
            break;
        }
        if (a == 0ULL) return UINT64_MAX;
        const uint64_t y0 = (L + a - 1ULL) / a;
        if (y0 * a <= U) {
            res = y0;
            break;
        }
        const uint64_t ma = m % a;
        if (ma == 0ULL) return UINT64_MAX;
        const uint64_t nL = (a - (U % a)) % a;
        const uint64_t nU = (a - (L % a)) % a;
        if (sp >= 48) return UINT64_MAX; // unreachable for m < 2^31 (max Euclidean depth <= 45)
        st[sp++] = {static_cast<uint32_t>(m), static_cast<uint32_t>(a), static_cast<uint32_t>(L)};
        m = a;
        a = ma;
        L = nL;
        U = nU;
    }
    while (sp > 0) {
        const Frame f = st[--sp];
        res = (static_cast<uint64_t>(f.m) * res + static_cast<uint64_t>(f.L) + static_cast<uint64_t>(f.a) - 1ULL)
            / static_cast<uint64_t>(f.a);
    }
    return res;
}

// Smallest y >= 0 such that ((s0 * y + R) % ell) < I (where 0 < I < ell <= 0x7fffffff).
M159_HD uint64_t first_hit_mod_u32(uint32_t ell, uint32_t s0, uint32_t R, uint32_t I) {
    if (R >= ell) R %= ell;
    if (R < I) return 0ULL;
    if (s0 == 0u) return UINT64_MAX;
    if (s0 >= ell) s0 %= ell;
    if (s0 == 0u) return UINT64_MAX;
    // Since R >= I and I < ell: 1 <= ell - R <= ell - R + I - 1 <= ell - 1 (never wraps!).
    return min_y_in_range_u32(ell, s0, ell - R, ell - R + I - 1u);
}

// Compute 2D Franke-Kleinjung basis for prime ell > I and width I >= 2.
// Portable __host__ __device__ so GPU can compute bases in parallel from raw ideals.
// Returns true on success (false only if gcd(ell, s0) >= I, impossible for prime ell > I).
M159_HD bool fk_reduce_2d(uint32_t ell, uint32_t s0_raw, uint32_t I, FKBasis2D& out) {
    if (I < 2u || ell <= I || ell > 0x7fffffffu) return false;
    const uint32_t s0 = (s0_raw >= ell) ? (s0_raw % ell) : s0_raw;
    if (s0 == 0u) {
        out = {0, 0, 0u, 0u};
        return true;
    }
    int64_t r0 = static_cast<int64_t>(ell), r1 = static_cast<int64_t>(s0);
    int64_t t0 = 0, t1 = 1;
    int step = 0;
    while (r1 >= static_cast<int64_t>(I)) {
        const int64_t q = r0 / r1;
        const int64_t nr = r0 - q * r1;
        const int64_t nt = t0 - q * t1;
        r0 = r1; r1 = nr;
        t0 = t1; t1 = nt;
        ++step;
    }
    if (r1 <= 0) return false;
    int64_t a0 = 0, a1 = 0, b0 = 0, b1 = 0;
    if ((step & 1) == 1) {
        a0 = -r1; a1 = -t1;
        b0 = r0;  b1 = t0;
        if (b0 >= static_cast<int64_t>(I)) {
            const int64_t k = (b0 - static_cast<int64_t>(I)) / (-a0) + 1;
            b0 += k * a0;
            b1 += k * a1;
        }
    } else {
        a0 = -r0; a1 = -t0;
        b0 = r1;  b1 = t1;
        if (a0 <= -static_cast<int64_t>(I)) {
            const int64_t k = (-a0 - static_cast<int64_t>(I)) / b0 + 1;
            a0 += k * b0;
            a1 += k * b1;
        }
    }
    if (a0 <= -static_cast<int64_t>(I) || a0 > 0 || b0 < 0 || b0 >= static_cast<int64_t>(I) ||
        a1 <= 0 || b1 <= 0 || b0 - a0 < static_cast<int64_t>(I)) {
        return false;
    }
    out.a0 = static_cast<int32_t>(a0);
    out.b0 = static_cast<int32_t>(b0);
    out.a1 = static_cast<uint32_t>(a1);
    out.b1 = static_cast<uint32_t>(b1);
    return true;
}

// Compute canonical (c1_start, L1_eff) for slice (c2, c3, c4, c5).
M159_HD void slice_c1_bounds(const Slice4_159& sl, int H1, bool& all2345_zero, int& c1_start, uint32_t& L1_eff) {
    all2345_zero = (sl.c2 == 0 && sl.c3 == 0 && sl.c4 == 0 && sl.c5 == 0);
    c1_start = all2345_zero ? 0 : -H1;
    L1_eff = static_cast<uint32_t>(H1 - c1_start);
}

// Shared helper to accumulate one ideal's hits into a packed uint16_t-in-uint32_t 2D slice.
// Non-saturating: safe while per-point sum(lg) <= 65535.
M159_HD void add_packed_u16_hit(uint32_t* buf_u32, uint32_t pos, uint32_t lg) {
    const uint32_t shift = (pos & 1u) << 4;
#ifdef __CUDA_ARCH__
    atomicAdd(&buf_u32[pos >> 1], lg << shift);
#else
    buf_u32[pos >> 1] += (lg << shift);
#endif
}

M159_HD uint32_t read_packed_u16(const uint32_t* buf_u32, uint32_t pos) {
    return (buf_u32[pos >> 1] >> ((pos & 1u) << 4)) & 0xffffu;
}

// Split an ideal array (zero-copy input) into small (ell <= L0) and FK (ell > L0, precomputed basis).
// Returns false on invalid ell, lg > M159_B6_MAX_LG, or degenerate FK failure.
inline bool prepare_bucket_ideals(const ProjIdeal6D_159* src, size_t n_src, uint32_t L0,
                                  std::vector<ProjIdeal6D_159>& small_out,
                                  std::vector<ProjIdeal6D_159>& fk_ideals_out,
                                  std::vector<FKBasis2D>& fk_basis_out,
                                  bool build_fk_basis = true) {
    small_out.clear();
    fk_ideals_out.clear();
    fk_basis_out.clear();
    if (n_src > 0u && !src) return false;
    for (size_t i = 0u; i < n_src; ++i) {
        const ProjIdeal6D_159& sp = src[i];
        if (sp.ell == 0u || sp.ell > 0x7fffffffu || sp.lg > M159_B6_MAX_LG) return false;
        if (sp.ell <= L0) {
            small_out.push_back(sp);
        } else {
            if (build_fk_basis) {
                FKBasis2D basis{};
                if (!fk_reduce_2d(sp.ell, sp.s[0], L0, basis)) return false;
                fk_basis_out.push_back(basis);
            }
            fk_ideals_out.push_back(sp);
        }
    }
    return true;
}

#ifndef __CUDACC__
// CPU host-emulation mirror of sieve6d_bucket_159_kernel (exact hit parity with GPU).
inline std::vector<Cand6D_159> sieve6d_bucket_159_cpu_emu(
    const int64_t V[36],
    const std::vector<ProjIdeal6D_159>& pg,
    const std::vector<ProjIdeal6D_159>& pf,
    const std::vector<Slice4_159>& slices,
    int H0, int H1,
    uint32_t thresh_g, uint32_t thresh_f,
    int max_out
) {
    if (H0 <= 0 || H1 <= 0 || H0 > M159_B6_MAX_H0 || H1 > M159_B6_MAX_H1 || max_out <= 0 || slices.empty()) {
        return {};
    }
    const uint32_t L0 = static_cast<uint32_t>(2 * H0);
    const uint32_t L1_max = static_cast<uint32_t>(2 * H1);
    const bool use_f = (thresh_f > 0u);
    if (use_f && pf.empty()) return {};

    std::vector<ProjIdeal6D_159> pg_s, pg_fk, pf_s, pf_fk;
    std::vector<FKBasis2D> bg_fk, bf_fk;
    if (!prepare_bucket_ideals(pg.data(), pg.size(), L0, pg_s, pg_fk, bg_fk, true)) return {};
    if (use_f && !prepare_bucket_ideals(pf.data(), pf.size(), L0, pf_s, pf_fk, bf_fk, true)) return {};

    const uint32_t slice_pts = L0 * L1_max;
    const uint32_t slice_u32 = (slice_pts + 1u) >> 1;
    std::vector<uint32_t> sg(slice_u32), sf(use_f ? slice_u32 : 0u);
    std::vector<Cand6D_159> out;

    auto fill_slice = [&](uint32_t* buf, const Slice4_159& sl, int c1_start, uint32_t L1_eff,
                          const std::vector<ProjIdeal6D_159>& sm,
                          const std::vector<ProjIdeal6D_159>& fk,
                          const std::vector<FKBasis2D>& bfk) {
        std::fill(buf, buf + slice_u32, 0u);
        for (const auto& sp : sm) {
            const uint32_t ell = sp.ell, lg = sp.lg;
            const uint32_t s0 = (sp.s[0] >= ell) ? (sp.s[0] % ell) : sp.s[0];
            uint32_t idx = ideal_start_pos(sp, c1_start, sl.c2, sl.c3, sl.c4, sl.c5, H0);
            for (uint32_t y = 0u; y < L1_eff; ++y) {
                const uint32_t row = y * L0;
                for (uint32_t x = idx; x < L0; x += ell) add_packed_u16_hit(buf, row + x, lg);
                uint32_t nr = idx + s0;
                if (nr >= ell) nr -= ell;
                idx = nr;
            }
        }
        for (size_t k = 0; k < fk.size(); ++k) {
            const ProjIdeal6D_159& sp = fk[k];
            const FKBasis2D& b = bfk[k];
            const uint32_t ell = sp.ell, lg = sp.lg;
            const uint32_t s0 = (sp.s[0] >= ell) ? (sp.s[0] % ell) : sp.s[0];
            const uint32_t R = ideal_start_pos(sp, c1_start, sl.c2, sl.c3, sl.c4, sl.c5, H0);
            if (s0 == 0u) {
                if (R < L0) {
                    for (uint32_t y = 0u; y < L1_eff; ++y) add_packed_u16_hit(buf, y * L0 + R, lg);
                }
                continue;
            }
            const uint64_t y0 = first_hit_mod_u32(ell, s0, R, L0);
            if (y0 >= static_cast<uint64_t>(L1_eff)) continue;
            int64_t x = static_cast<int64_t>((static_cast<uint64_t>(R) + static_cast<uint64_t>(s0) * y0) % ell);
            uint64_t y = y0;
            while (y < static_cast<uint64_t>(L1_eff)) {
                add_packed_u16_hit(buf, static_cast<uint32_t>(y) * L0 + static_cast<uint32_t>(x), lg);
                if (x + b.a0 >= 0) {
                    x += b.a0;
                    y += b.a1;
                } else if (x + b.b0 < static_cast<int64_t>(L0)) {
                    x += b.b0;
                    y += b.b1;
                } else {
                    x += static_cast<int64_t>(b.a0) + static_cast<int64_t>(b.b0);
                    y += static_cast<uint64_t>(b.a1) + static_cast<uint64_t>(b.b1);
                }
            }
        }
    };

    for (const auto& sl : slices) {
        bool all2345_zero = false;
        int c1_start = 0;
        uint32_t L1_eff = 0u;
        slice_c1_bounds(sl, H1, all2345_zero, c1_start, L1_eff);
        fill_slice(sg.data(), sl, c1_start, L1_eff, pg_s, pg_fk, bg_fk);
        if (use_f) fill_slice(sf.data(), sl, c1_start, L1_eff, pf_s, pf_fk, bf_fk);

        int64_t base_s[6];
        for (int j = 0; j < 6; ++j) {
            base_s[j] = static_cast<int64_t>(sl.c2) * V[12 + j]
                      + static_cast<int64_t>(sl.c3) * V[18 + j]
                      + static_cast<int64_t>(sl.c4) * V[24 + j]
                      + static_cast<int64_t>(sl.c5) * V[30 + j];
        }
        const uint32_t g2345 = gcd_u32(
            gcd_u32(static_cast<uint32_t>(sl.c2 < 0 ? -sl.c2 : sl.c2),
                    static_cast<uint32_t>(sl.c3 < 0 ? -sl.c3 : sl.c3)),
            gcd_u32(static_cast<uint32_t>(sl.c4 < 0 ? -sl.c4 : sl.c4),
                    static_cast<uint32_t>(sl.c5 < 0 ? -sl.c5 : sl.c5))
        );
        for (uint32_t y = 0u; y < L1_eff; ++y) {
            const int c1 = c1_start + static_cast<int>(y);
            const uint32_t g12345 = gcd_u32(static_cast<uint32_t>(c1 < 0 ? -c1 : c1), g2345);
            int64_t base1[6];
            for (int j = 0; j < 6; ++j) base1[j] = base_s[j] + static_cast<int64_t>(c1) * V[6 + j];
            const uint32_t row = y * L0;
            for (uint32_t x = 0u; x < L0; ++x) {
                const uint32_t gv = read_packed_u16(sg.data(), row + x);
                if (gv < thresh_g) continue;
                const uint32_t fv = use_f ? read_packed_u16(sf.data(), row + x) : 0u;
                if (use_f && fv < thresh_f) continue;
                const int c0 = static_cast<int>(x) - H0;
                if (all2345_zero && c1 == 0 && c0 <= 0) continue;
                if (gcd_u32(static_cast<uint32_t>(c0 < 0 ? -c0 : c0), g12345) != 1u) continue;
                const int64_t a0 = base1[0] + static_cast<int64_t>(c0) * V[0];
                const int64_t a1 = base1[1] + static_cast<int64_t>(c0) * V[1];
                const int64_t a2 = base1[2] + static_cast<int64_t>(c0) * V[2];
                if (a0 == 0 && a1 == 0 && a2 == 0) continue;
                const int64_t b0 = base1[3] + static_cast<int64_t>(c0) * V[3];
                const int64_t b1 = base1[4] + static_cast<int64_t>(c0) * V[4];
                const int64_t b2 = base1[5] + static_cast<int64_t>(c0) * V[5];
                if (b0 == 0 && b1 == 0 && b2 == 0) continue;
                const float pen = norm_log2_penalty_k3_phi8(a0, a1, a2, b0, b1, b2);
                const int sc = static_cast<int>(gv) + static_cast<int>(use_f ? fv : 0u) - static_cast<int>(pen);
                Cand6D_159 c{};
                c.score = sc;
                c.ab[0] = a0; c.ab[1] = a1; c.ab[2] = a2;
                c.ab[3] = b0; c.ab[4] = b1; c.ab[5] = b2;
                out.push_back(c);
            }
        }
    }
    auto cmp_score = [](const Cand6D_159& a, const Cand6D_159& b) { return a.score > b.score; };
    const int keep = std::min<int>(static_cast<int>(out.size()), max_out);
    if (keep < static_cast<int>(out.size())) {
        std::nth_element(out.begin(), out.begin() + keep, out.end(), cmp_score);
    }
    std::sort(out.begin(), out.begin() + keep, cmp_score);
    out.resize(static_cast<size_t>(keep));
    return out;
}
#endif

} // namespace mnt6_159

#ifdef __CUDACC__
extern "C" {
int mnt6_159_cuda_bucket6d_available();
int mnt6_159_cuda_bucket6d_sq(
    const int64_t V_flat[36],
    const mnt6_159::ProjIdeal6D_159* pg, int n_pg,
    const mnt6_159::ProjIdeal6D_159* pf, int n_pf,
    const mnt6_159::Slice4_159* slices, int n_slices,
    int H0, int H1,
    int thresh_g, int thresh_f,
    int max_out, int64_t* out_ab
);
}
#endif
