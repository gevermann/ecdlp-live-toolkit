// Clean-room MIT shared header for MNT6-159 SexTNFS 6D special-q lattice sieve.
// Base field: K_3 = Q[w]/(w^3 + w^2 - 2w - 1)   (p mod 7 == 5)
// g-side:     K_g = K_3[Z]/(Z^2 - M),  M = +2*|x| = 791108591334256624791346 (80-bit)
// f-side:     K_f = K_3[Z]/(Z^4 + 1)             (PURE Phi_8!)
//
// Compiles cleanly under both C++20 host compilers (for CPU emulation & tests)
// and CUDA nvcc (for sieve6d_sq_159.cu).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <math.h>
#include <vector>

#ifdef __CUDACC__
#define M159_HD __host__ __device__ __forceinline__
#else
#define M159_HD inline
#endif

namespace mnt6_159 {

constexpr int M159_MAX_G      = 16;                  // 256 * 16 = 4096 max g-ideals in register array
constexpr int M159_MAX_F      = 12;                  // 256 * 12 = 3072 max f-ideals in register array
constexpr int M159_MAX_L0     = 512;                 // max line length (H0 <= 256)
constexpr double M159_M_MANT  = 0.65438968917583329; // M_PARAM / 2^80 (double precision, avoids f32 cancellation)
constexpr int M159_M_EXP      = 80;

// 32-byte aligned ideal descriptor supporting primes up to 2^31 - 1 (lifts mnt6-124's 65535 cap).
struct ProjIdeal6D_159 {
    uint32_t ell;
    uint32_t s[5]; // (-A[1..5] * A[0]^{-1}) mod ell
    uint32_t lg;   // round(log2(ell))
    uint32_t pad;
};
static_assert(sizeof(ProjIdeal6D_159) == 32, "ProjIdeal6D_159 must be 32 bytes");

struct Slice4_159 {
    int16_t c2, c3, c4, c5;
};
static_assert(sizeof(Slice4_159) == 8, "Slice4_159 must be 8 bytes");

struct Sieve6D159Params {
    int64_t  V[36];      // row-major 6x6 reduced special-q lattice V[6][6]
    int      H0;
    int      H1;
    int      L0;         // 2 * H0
    uint32_t n_pg;       // <= 256 * M159_MAX_G
    uint32_t eff_pf;     // <= 256 * M159_MAX_F (0 if thresh_f == 0)
    uint32_t thresh_g;
    uint32_t thresh_f;
    uint32_t max_out;
    uint32_t n_slices;
};

struct Cand6D_159 {
    int     score;
    int     pad;
    int64_t ab[6]; // [a0, a1, a2, b0, b1, b2]
};

struct K3d {
    double c0, c1, c2;
};

M159_HD uint32_t gcd_u32(uint32_t a, uint32_t b) {
    while (b != 0u) {
        uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

M159_HD K3d k3_mul_d(K3d x, K3d y) {
    // K_3 = Q[w]/(w^3 + w^2 - 2w - 1): w^3 = 1 + 2w - w^2, w^4 = -1 - w + 3w^2
    double t0 = x.c0 * y.c0;
    double t1 = x.c0 * y.c1 + x.c1 * y.c0;
    double t2 = x.c0 * y.c2 + x.c1 * y.c1 + x.c2 * y.c0;
    double t3 = x.c1 * y.c2 + x.c2 * y.c1;
    double t4 = x.c2 * y.c2;
    return {
        t0 + t3 - t4,
        t1 + 2.0 * t3 - t4,
        t2 - t3 + 3.0 * t4
    };
}

M159_HD double k3_norm_abs_d(K3d z) {
    double r10 = z.c2;
    double r11 = z.c0 + 2.0 * z.c2;
    double r12 = z.c1 - z.c2;
    double r20 = r12;
    double r21 = 2.0 * z.c1 - z.c2;
    double r22 = z.c0 - z.c1 + 3.0 * z.c2;
    double m0 = r11 * r22 - r12 * r21;
    double m1 = r10 * r22 - r12 * r20;
    double m2 = r10 * r21 - r11 * r20;
    return fabs(z.c0 * m0 - z.c1 * m1 + z.c2 * m2);
}

// Fast double-precision log2(|N_g(a+bZ)|) and log2(|N_f(a+bZ)|) for MNT6-159:
//   g = a^2 - M * b^2  (M = 0.65438968917583329 * 2^80)
//   f = a^4 + b^4      (pure Phi_8 — no -8*a^2*b^2 + 16*b^4 terms!)
// Uses unqualified math.h functions (CUDA __host__ __device__ portable) and exact
// zero handling so b == 0 or a ≈ sqrt(M)*b cannot suffer float32 cancellation.
M159_HD void norm_log2_gf_phi8(
    int64_t a0, int64_t a1, int64_t a2,
    int64_t b0, int64_t b1, int64_t b2,
    float& lg_ng, float& lg_nf
) {
    double da0 = static_cast<double>(a0), da1 = static_cast<double>(a1), da2 = static_cast<double>(a2);
    double ma = fmax(fabs(da0), fmax(fabs(da1), fabs(da2)));
    const bool a_zero = (ma == 0.0);
    int ea = 0;
    K3d a2_k = {0.0, 0.0, 0.0};
    if (!a_zero) {
        ea = static_cast<int>(floor(log2(ma)));
        double sa = exp2(static_cast<double>(-ea));
        K3d ah = {da0 * sa, da1 * sa, da2 * sa};
        a2_k = k3_mul_d(ah, ah);
    }

    double db0 = static_cast<double>(b0), db1 = static_cast<double>(b1), db2 = static_cast<double>(b2);
    double mb = fmax(fabs(db0), fmax(fabs(db1), fabs(db2)));
    const bool b_zero = (mb == 0.0);
    int eb = 0;
    K3d b2_k = {0.0, 0.0, 0.0};
    if (!b_zero) {
        eb = static_cast<int>(floor(log2(mb)));
        double sb = exp2(static_cast<double>(-eb));
        K3d bh = {db0 * sb, db1 * sb, db2 * sb};
        b2_k = k3_mul_d(bh, bh);
    }

    if (a_zero && b_zero) { lg_ng = 0.0f; lg_nf = 0.0f; return; }

    // g = a^2 - M * b^2
    int eg_a = 2 * ea;
    int eg_b = 2 * eb + M159_M_EXP;
    int eg = b_zero ? eg_a : (a_zero ? eg_b : ((eg_a > eg_b) ? eg_a : eg_b));
    double sa_g = a_zero ? 0.0 : exp2(static_cast<double>(eg_a - eg));
    double sb_g = b_zero ? 0.0 : (exp2(static_cast<double>(eg_b - eg)) * M159_M_MANT);
    K3d g = {
        a2_k.c0 * sa_g - b2_k.c0 * sb_g,
        a2_k.c1 * sa_g - b2_k.c1 * sb_g,
        a2_k.c2 * sa_g - b2_k.c2 * sb_g
    };
    double ng_m = k3_norm_abs_d(g);
    lg_ng = (ng_m > 1e-300)
        ? static_cast<float>(fmax(0.0, 3.0 * static_cast<double>(eg) + log2(ng_m)))
        : 0.0f;

    // Pure Phi_8: f = a^4 + b^4 = (a^2)^2 + (b^2)^2
    int ef = b_zero ? (2 * ea) : (a_zero ? (2 * eb) : ((2 * ea > 2 * eb) ? (2 * ea) : (2 * eb)));
    double sa_f = a_zero ? 0.0 : exp2(static_cast<double>(2 * ea - ef));
    double sb_f = b_zero ? 0.0 : exp2(static_cast<double>(2 * eb - ef));
    K3d u = {a2_k.c0 * sa_f, a2_k.c1 * sa_f, a2_k.c2 * sa_f};
    K3d v = {b2_k.c0 * sb_f, b2_k.c1 * sb_f, b2_k.c2 * sb_f};
    K3d u2 = k3_mul_d(u, u);
    K3d v2 = k3_mul_d(v, v);
    K3d f = {u2.c0 + v2.c0, u2.c1 + v2.c1, u2.c2 + v2.c2};
    double nf_m = k3_norm_abs_d(f);
    lg_nf = (nf_m > 1e-300)
        ? static_cast<float>(fmax(0.0, 6.0 * static_cast<double>(ef) + log2(nf_m)))
        : 0.0f;
}

M159_HD float norm_log2_penalty_k3_phi8(
    int64_t a0, int64_t a1, int64_t a2,
    int64_t b0, int64_t b1, int64_t b2
) {
    float lg_ng = 0.0f, lg_nf = 0.0f;
    norm_log2_gf_phi8(a0, a1, a2, b0, b1, b2, lg_ng, lg_nf);
    return lg_ng + lg_nf;
}

M159_HD int64_t ideal_add_term(int64_t acc, uint32_t sv, int cv, int64_t ell_i) {
    int64_t sr = static_cast<int64_t>(sv % static_cast<uint32_t>(ell_i));
    int64_t cr = static_cast<int64_t>(cv) % ell_i;
    int64_t t = (sr * cr) % ell_i;
    return (acc + t) % ell_i;
}

// Precondition: 1 <= sp.ell <= 0x7fffffffu. Reduces every term mod ell to avoid int64_t overflow.
M159_HD uint32_t ideal_start_pos(const ProjIdeal6D_159& sp, int c1_start,
                                 int c2, int c3, int c4, int c5, int H0) {
    const uint32_t ell = sp.ell;
    if (ell == 0u) return 0u;
    const int64_t ell_i = static_cast<int64_t>(ell);
    int64_t r = static_cast<int64_t>(H0) % ell_i;
    r = ideal_add_term(r, sp.s[0], c1_start, ell_i);
    r = ideal_add_term(r, sp.s[1], c2, ell_i);
    r = ideal_add_term(r, sp.s[2], c3, ell_i);
    r = ideal_add_term(r, sp.s[3], c4, ell_i);
    r = ideal_add_term(r, sp.s[4], c5, ell_i);
    if (r < 0) r += ell_i;
    return static_cast<uint32_t>(r);
}

#ifndef __CUDACC__
// CPU host-emulation mirror of sieve6d_sq_159_kernel (matches logic; GPU --fmad may differ by <=1 ULP in pen).
inline std::vector<Cand6D_159> sieve6d_sq_159_cpu_emu(
    const int64_t V[36],
    const std::vector<ProjIdeal6D_159>& pg,
    const std::vector<ProjIdeal6D_159>& pf,
    const std::vector<Slice4_159>& slices,
    int H0, int H1,
    uint32_t thresh_g, uint32_t thresh_f,
    int max_out
) {
    if (H0 <= 0 || 2 * H0 > M159_MAX_L0 || H1 <= 0 || max_out <= 0) return {};
    const uint32_t n_pg = static_cast<uint32_t>(std::min<size_t>(pg.size(), 256u * M159_MAX_G));
    const uint32_t eff_pf = (thresh_f > 0u)
        ? static_cast<uint32_t>(std::min<size_t>(pf.size(), 256u * M159_MAX_F)) : 0u;
    if (thresh_f > 0u && eff_pf == 0u) return {};
    for (uint32_t k = 0; k < n_pg; ++k) {
        if (pg[k].ell == 0u || pg[k].ell > 0x7fffffffu) return {};
    }
    for (uint32_t k = 0; k < eff_pf; ++k) {
        if (pf[k].ell == 0u || pf[k].ell > 0x7fffffffu) return {};
    }
    const uint32_t L0 = static_cast<uint32_t>(2 * H0);

    std::vector<uint32_t> sg(L0), sf(L0);
    std::vector<Cand6D_159> out;

    for (const auto& sl : slices) {
        const int c2 = sl.c2, c3 = sl.c3, c4 = sl.c4, c5 = sl.c5;
        const bool all2345_zero = (c2 == 0 && c3 == 0 && c4 == 0 && c5 == 0);
        const int c1_start = all2345_zero ? 0 : -H1;
        int64_t base_s[6];
        for (int j = 0; j < 6; ++j) {
            base_s[j] = static_cast<int64_t>(c2) * V[12 + j]
                      + static_cast<int64_t>(c3) * V[18 + j]
                      + static_cast<int64_t>(c4) * V[24 + j]
                      + static_cast<int64_t>(c5) * V[30 + j];
        }
        const uint32_t g2345 = gcd_u32(
            gcd_u32(static_cast<uint32_t>(c2 < 0 ? -c2 : c2), static_cast<uint32_t>(c3 < 0 ? -c3 : c3)),
            gcd_u32(static_cast<uint32_t>(c4 < 0 ? -c4 : c4), static_cast<uint32_t>(c5 < 0 ? -c5 : c5))
        );

        std::vector<uint32_t> idx_g(n_pg), s1_g(n_pg);
        for (uint32_t k = 0; k < n_pg; ++k) {
            s1_g[k] = (pg[k].s[0] >= pg[k].ell) ? (pg[k].s[0] % pg[k].ell) : pg[k].s[0];
            idx_g[k] = ideal_start_pos(pg[k], c1_start, c2, c3, c4, c5, H0);
        }
        std::vector<uint32_t> idx_f(eff_pf), s1_f(eff_pf);
        for (uint32_t k = 0; k < eff_pf; ++k) {
            s1_f[k] = (pf[k].s[0] >= pf[k].ell) ? (pf[k].s[0] % pf[k].ell) : pf[k].s[0];
            idx_f[k] = ideal_start_pos(pf[k], c1_start, c2, c3, c4, c5, H0);
        }

        for (int c1 = c1_start; c1 < H1; ++c1) {
            std::fill(sg.begin(), sg.end(), 0u);
            for (uint32_t k = 0; k < n_pg; ++k) {
                const uint32_t ell = pg[k].ell, lg = pg[k].lg;
                for (uint32_t pos = idx_g[k]; pos < L0; pos += ell) sg[pos] += lg;
                uint32_t nr = idx_g[k] + s1_g[k];
                if (nr >= ell) nr -= ell;
                idx_g[k] = nr;
            }
            bool hit = false;
            for (uint32_t pos = 0; pos < L0; ++pos) {
                if (sg[pos] >= thresh_g) { hit = true; break; }
            }
            if (eff_pf > 0u) {
                if (hit) {
                    std::fill(sf.begin(), sf.end(), 0u);
                    for (uint32_t k = 0; k < eff_pf; ++k) {
                        const uint32_t ell = pf[k].ell, lg = pf[k].lg;
                        for (uint32_t pos = idx_f[k]; pos < L0; pos += ell) sf[pos] += lg;
                        uint32_t nr = idx_f[k] + s1_f[k];
                        if (nr >= ell) nr -= ell;
                        idx_f[k] = nr;
                    }
                } else {
                    for (uint32_t k = 0; k < eff_pf; ++k) {
                        const uint32_t ell = pf[k].ell;
                        uint32_t nr = idx_f[k] + s1_f[k];
                        if (nr >= ell) nr -= ell;
                        idx_f[k] = nr;
                    }
                }
            }
            if (!hit) continue;

            int64_t base1[6];
            for (int j = 0; j < 6; ++j) base1[j] = base_s[j] + static_cast<int64_t>(c1) * V[6 + j];
            const uint32_t g12345 = gcd_u32(static_cast<uint32_t>(c1 < 0 ? -c1 : c1), g2345);
            for (uint32_t pos = 0; pos < L0; ++pos) {
                const uint32_t gv = sg[pos];
                if (gv < thresh_g) continue;
                const uint32_t fv = (eff_pf > 0u) ? sf[pos] : 0u;
                if (thresh_f > 0u && fv < thresh_f) continue;
                const int c0 = static_cast<int>(pos) - H0;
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
                const int sc = static_cast<int>(gv) + static_cast<int>(thresh_f ? fv : 0u) - static_cast<int>(pen);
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
int mnt6_159_cuda_sieve6d_sq_available();
int mnt6_159_cuda_sieve6d_sq(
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
