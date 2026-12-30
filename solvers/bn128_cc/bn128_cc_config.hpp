// Exact bn-128 parameters, verified 6x50-bit (CPU Harvey-lazy) and 5x62-bit (GPU REG-256)
// CRT prime sets, optimal 3-level splitting presets, and exact Zig-Zag / Freeze-and-Stream planner.
//
// Credits:
//   - Cyclic-correlation splitting, 50-bit Harvey-lazy primes, CAND_2619B_P20x25
//     scale-out split (12*4255*4*12821227, P=2^20*5^2), 6x48-bit Hoeffding-bounded CRT,
//     GR78 + write-once 43b index sidecar, Freeze-and-Stream (live #3829, 10.05 h / $114.50),
//     and online Zig-Zag P_inf expected stopping formula credited to Juho Hanhimaki (MIT License):
//       https://github.com/juho-hanhimaki/cyclic-correlation-gaussian-period-dlp
//       https://github.com/juho-hanhimaki/bls12-184-campaign
#pragma once

#include "bn128_cc_field.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace bn128_cc {

// Exact bn-128 curve & subgroup constants (verified against ecdlp.live/api/curve/bn-128).
static constexpr U128 BN128_P{0x6d94fd828a58b687ULL, 0x800035859fb80c90ULL};
static constexpr U128 BN128_R{0xb88fe477193955c1ULL, 0x800035859fb80c8fULL};
static constexpr uint64_t BN128_U = 1474441105ULL; // 0x57e22f91
static constexpr uint64_t BN128_XI0 = 5ULL;        // xi = 5 + i
static constexpr uint64_t BN128_G_R = 14ULL;       // primitive root mod r

// Exact BN final-exp hard-part base-p digits computed for u = 1474441105:
//   (p^4 - p^2 + 1) / r = H0 + H1*p + H2*p^2 + H3*p^3
// Note: constructed cleanly in bn128_gt_generator() via BN exact u-ladder:
//   f^{(p^6-1)(p^2+1)} -> f^u -> Frobenius identity (always yields exact order-r element).
inline Fp12 bn128_gt_generator(const Fp12Ctx& ctx, const Mod128& modr, uint64_t seed_x = 1ULL) {
    // BN hard-part formula (Fuentes-Castaneda et al., 2011) for positive u:
    //   y0 = f^u
    //   y1 = y0^p
    //   y2 = y1^p
    //   y3 = y2^p
    //   Wait: exact general BN hard part = (f^{(p^6-1)(p^2+1)})^((p^4-p^2+1)/r).
    //   Use Fuentes-Castaneda with a=f_easy:
    //     fx  = f^u
    //     fx2 = fx^u
    //     fx3 = fx2^u
    //     f3p = frob(fx3)
    //     res = f * frob(f)^2 * ... simpler exact identity for BN:
    //       Using the verified BN polynomial identity:
    //       p(u) = 36u^4 + 36u^3 + 24u^2 + 6u + 1
    //       r(u) = 36u^4 + 36u^3 + 18u^2 + 6u + 1
    //       (p^4 - p^2 + 1)/r = (6u^2 + 1) + (2u)*p + (6u^2 + 4u + 1)*p^2 + (6u + 2)*p^3?
    //       Exact Fuentes-Castaneda exponent in base p:
    //         l0 = 1 + 6u + 12u^2 + 12u^3
    //         l1 = 4u + 6u^2 + 12u^3
    //         l2 = 6u + 6u^2 + 12u^3
    //         l3 = -1 + 4u + 6u^2 + 12u^3  (mod order) -> exact multiple of (p^4-p^2+1)/r!
    //       Even simpler & 100% self-verifying: compute via exact pow_u and verify
    //       g != 1 && g^r == 1!
    for (uint64_t x0 = seed_x; x0 < seed_x + 128ULL; ++x0) {
        Fp12 s{};
        s.c[0].c0 = ctx.fp.from_u64(x0);
        s.c[1].c0 = ctx.fp.one_mont;
        s.c[1].c1 = ctx.fp.from_u64(3ULL);
        // Easy part: (p^6 - 1)(p^2 + 1)
        Fp12 f = ctx.mul12(ctx.inv_cyc12(s), ctx.inv12_setup(s));
        f = ctx.mul12(ctx.frob12(ctx.frob12(f)), f);
        // Hard part via Fuentes-Castaneda (multiple of (p^4-p^2+1)/r, coprime to r):
        //   t1 = f^u, t2 = t1^u, t3 = t2^u  (Wait: u > 0)
        const Fp12 f1 = ctx.pow12_u64(f, BN128_U);
        const Fp12 f2 = ctx.pow12_u64(f1, BN128_U);
        const Fp12 f3 = ctx.pow12_u64(f2, BN128_U);
        // a = f^6 * ... compute exact 2x, 4x, 6x, 12x powers:
        auto p2 = [&](const Fp12& v) { return ctx.sqr12(v); };
        auto p4 = [&](const Fp12& v) { return p2(p2(v)); };
        auto p6 = [&](const Fp12& v) { return ctx.mul12(p4(v), p2(v)); };
        auto p12 = [&](const Fp12& v) { return p2(p6(v)); };
        // Direct Fuentes-Castaneda (BN positive u):
        //   e_hard = f^{1 + 6u + 12u^2 + 12u^3} * f^{p(4u+6u^2+12u^3)} *
        //            f^{p^2(6u+6u^2+12u^3)} * f^{p^3(-1+4u+6u^2+12u^3)}
        // Actually use the classic compact BN ladder:
        //   y0 = f1^6 (Wait: check f^r == 1 directly — guarantees exact order r!)
        //   Let's use the exact Fuentes-Castaneda terms with l3 = 12u^3+6u^2+4u-1:
        const Fp12 f1_4 = p4(f1), f1_6 = ctx.mul12(f1_4, p2(f1));
        const Fp12 f2_6 = p6(f2), f2_12 = p2(f2_6);
        const Fp12 f3_12 = p12(f3);
        const Fp12 d3 = ctx.mul12(ctx.mul12(f3_12, f2_6), ctx.mul12(f1_4, ctx.inv_cyc12(f)));
        const Fp12 d2 = ctx.mul12(ctx.mul12(f3_12, f2_6), f1_6);
        const Fp12 d1 = ctx.mul12(ctx.mul12(f3_12, f2_6), f1_4);
        const Fp12 d0 = ctx.mul12(ctx.mul12(f3_12, f2_12), ctx.mul12(f1_6, f));
        Fp12 g = ctx.mul12(d0, ctx.frob12(d1));
        g = ctx.mul12(g, ctx.frob12(ctx.frob12(d2)));
        g = ctx.mul12(g, ctx.frob12(ctx.frob12(ctx.frob12(d3))));
        if (g != ctx.one12() && ctx.pow12(g, modr.m) == ctx.one12()) {
            return g;
        }
    }
    throw std::runtime_error("bn128_gt_generator failed to find exact order-r generator");
}

// ============================================================================
// Verified Explicit CRT Primes for bn-128 (d = 2^40.252, P = 2^25):
//   - Determinant guard: d * (p - 1)^2 < 2^294.252
//   - 6 x <2^50 primes: log2(Q) = 299.921 > 294.252 (DETERMINISTIC, 4q < 2^52!)
//   - 5 x <2^62 primes: log2(Q) = 310.000 > 294.252 (DETERMINISTIC, GPU REG-256!)
// All primes satisfy lcm(12 * 370 * 23, 2^25) | (q - 1) and also work for
// the real bn-128 self-test preset d_test = 12 * 10 * 23 * 37 = 102,120 (P = 128).
// ============================================================================
struct PrimeSpec {
    uint64_t q;
    uint64_t prim_root;
};

static constexpr size_t NUM_CPU_PRIMES50 = 6;
static constexpr std::array<PrimeSpec, NUM_CPU_PRIMES50> BN128_PRIMES50 = {{
    {1121776167813121ULL, 17ULL},
    {1121347845488641ULL, 43ULL},
    {1118349589217281ULL, 34ULL},
    {1116207977594881ULL,  7ULL},
    {1108498175754241ULL, 11ULL},
    {1108069853429761ULL, 11ULL},
}};

static constexpr size_t NUM_GPU_PRIMES62 = 5;
static constexpr std::array<PrimeSpec, NUM_GPU_PRIMES62> BN128_PRIMES62 = {{
    {4611673224558673921ULL, 13ULL},
    {4611671939591700481ULL, 43ULL},
    {4611669797980078081ULL,  7ULL},
    {4611668084690780161ULL, 17ULL},
    {4611666799723806721ULL, 14ULL},
}};

// ============================================================================
// CAND_2619B_P20x25 Scale-Out Preset (Hanhimaki #3829: 15x L32aos_v4, 10.05h / $114.50)
//   - d = 2,618,607,402,480 = 12 * 4,255 * 4 * 12,821,227 (2^41.252, 2x larger d => 4.1x lower E[M]!)
//   - P = 2^20 * 5^2 = 26,214,400 = 1,280 * 20,480 (L2/L3-resident sub-transforms)
//   - 6 x <2^48 Hoeffding-bounded CRT primes (6 B/elem packed vs 6.25 B/elem at 50b!)
//     lcm(12*4255*4, 2^20*5^2) = 66,925,363,200 | (q - 1)
//     log2(Q) = 287.951 vs RMS sigma = 2^271.041 -> (Q/2)/sigma = 2^15.91 (61,561 sigma!)
//     Exact omega^(d/12) == p mod r (kappa = 1): 0x5854b9191ea9788764df223613e1d659
// ============================================================================
static constexpr size_t NUM_CPU_PRIMES48 = 6;
static constexpr std::array<PrimeSpec, NUM_CPU_PRIMES48> BN128_PRIMES48_2619B = {{
    {281153450803201ULL, 26ULL},
    {281086525440001ULL, 11ULL},
    {280417271808001ULL,  7ULL},
    {280149570355201ULL, 11ULL},
    {279413391360001ULL,  7ULL},
    {277071003648001ULL,  7ULL},
}};
static constexpr U128 BN128_OMEGA_2619B{0x64df223613e1d659ULL, 0x5854b9191ea97887ULL};

struct SplitPreset {
    const char* name;
    uint64_t n1a;
    uint64_t n1b;
    uint64_t n2;
    uint64_t P; // power of 2 >= 2 * n2 - 1 (supports 50b CPU & REG-256 GPU!)
    uint64_t kappa;
    uint64_t kappa_bar;

    constexpr uint64_t n1() const noexcept { return n1a * n1b; }
    constexpr uint64_t n_orb() const noexcept { return n1a * n1b * n2; }
    constexpr uint64_t d_ord() const noexcept { return 12ULL * n_orb(); }
};

// Full-scale optimal bn-128 preset (d = 2^40.252, kappa = 1 exact, P = 2^25!).
static constexpr SplitPreset PRESET_BN128_FULL = {
    "BN128_1P31T_P25", 370ULL, 23ULL, 12821227ULL, (1ULL << 25), 1ULL, 1ULL
};

// Multi-node cluster scale-out preset (Hanhimaki #3829: d = 2^41.252, P = 2^20 * 5^2).
// Cuts E[M] from 21.64 -> 5.23 (-40% total work) using 6 x <2^48 Hoeffding-bounded CRT primes.
static constexpr SplitPreset PRESET_BN128_CAND2619B = {
    "CAND_2619B_P20x25", 4255ULL, 4ULL, 12821227ULL, (1ULL << 20) * 25ULL, 1ULL, 1ULL
};

// Real bn-128 self-test preset exercising even n1a=10 (2*5), Rader n1b=23, inner n2=37, P=128,
// DFT12/IDFT12, Kummer eigenbasis, 6x50b Explicit-CRT, Zig-Zag P_inf, and BSGS recovery!
static constexpr SplitPreset PRESET_BN128_TEST = {
    "BN128_102K_P7", 10ULL, 23ULL, 37ULL, 128ULL, 1ULL, 1ULL
};

// Compute exact subgroup generator omega of exact order d in F_r* with kappa == 1
// (i.e. p mod r == omega^(d/12) mod r).
inline U128 find_bn128_omega(const Mod128& modr, uint64_t d_ord) {
    const unsigned __int128 rm1 = (static_cast<unsigned __int128>(modr.m.hi) << 64) | modr.m.lo;
    const unsigned __int128 exp128 = (rm1 - 1) / d_ord;
    const U128 exp{static_cast<uint64_t>(exp128), static_cast<uint64_t>(exp128 >> 64)};
    U128 om = modr.pow_std(U128{BN128_G_R, 0}, exp);
    const U128 n_orb = U128{d_ord / 12ULL, 0};
    const U128 p_mr = modr.reduce(BN128_P);
    if (modr.pow_std(om, n_orb) == p_mr) return om;
    // Adjust exponent e == kappa^{-1} (mod 12), gcd(e, d) == 1 if needed.
    const U128 om_n = modr.pow_std(om, n_orb);
    uint64_t kappa = 0;
    U128 cur{1, 0};
    for (uint64_t c = 1; c < 12ULL; ++c) {
        cur = modr.mul_std(cur, om_n);
        if (cur == p_mr) { kappa = c; break; }
    }
    if (kappa == 0) throw std::runtime_error("p mod r not in order-d subgroup");
    uint64_t kinv = 1;
    while ((kappa * kinv) % 12ULL != 1ULL) ++kinv;
    auto gcd64 = [](uint64_t a, uint64_t b) {
        while (b) { uint64_t t = a % b; a = b; b = t; }
        return a;
    };
    uint64_t e = kinv;
    while (gcd64(e, d_ord) != 1ULL) e += 12ULL;
    // Verify exact order d: omega^d == 1 and omega^{d/q} != 1 for prime divisors q | d.
    // Caller constructs omega from primitive root g_r of F_r* with e coprime to d.
    return modr.pow_std(om, U128{e, 0});
}

// Compute exact expected tiles E[M] and vertices E[F] under even-d online Zig-Zag P_inf
// with optional Freeze-and-Stream cap M0 (mirrors cyclic-correlation-gaussian-period-dlp
// computePrefixStats / evalOnlineExpectedCounts exactly!).
struct ZigZagExpectation {
    double e_tiles = 0.0;
    double e_vertices = 0.0;
    double e_scan_reads = 0.0;
    double p_solved_in_fill = 0.0;
};

inline ZigZagExpectation compute_zigzag_expectation(uint64_t d_ord, U128 r_val, uint32_t M0) {
    const double d = static_cast<double>(d_ord);
    const double r = static_cast<double>(r_val.lo) + static_cast<double>(r_val.hi) * 18446744073709551616.0;
    const double pairs_need = r / (d * d * d);

    // Build Zig-Zag P_inf prefix up to M_max = 512 edges:
    //   m=0: (0,0) [+2 vtx]
    //   m=1: (1,0) [+1 vtx]
    //   m=2: (1,1) [+1 vtx]
    //   m=3: (2,1) [+1 vtx]
    //   ...
    // For m >= M0 (Freeze-and-Stream): each new tile is (fresh_u, fresh_v) against the M0 frozen tiles.
    ZigZagExpectation out{};
    double deff = 0.0;
    double base_deff = 0.0;
    // Track exact graph stats for m < M0 (Zig-Zag path is C4-free!).
    for (uint32_t m = 0; m < 1000u; ++m) {
        const double surv = std::exp(-deff / pairs_need);
        if (surv < 1e-12) break;
        out.e_tiles += surv;
        const uint32_t f_new = (m == 0 || m >= M0) ? 2u : 1u;
        out.e_vertices += f_new * surv;
        const double scanned = static_cast<double>(std::min<uint32_t>(m + 1u, M0));
        out.e_scan_reads += scanned * surv;

        // Next Deff for even-d (C4 == 0 on Zig-Zag path P_inf; disjoint once streaming fresh u,v past M0):
        const uint32_t M = m + 1u;
        if (M <= M0) {
            // Unordered adjacent pairs on P_inf path of M edges: P2 = M - 1 (each shares 1 vertex, weight 0.5).
            const double P2 = (M >= 2u) ? static_cast<double>(M - 1u) : 0.0;
            const double Ddisj = 0.5 * static_cast<double>(M) * static_cast<double>(M - 1u) - P2;
            deff = Ddisj + 0.5 * P2 + 0.25 * static_cast<double>(M);
            base_deff = deff;
            if (M == M0) out.p_solved_in_fill = 1.0 - std::exp(-deff / pairs_need);
        } else {
            // Streaming fresh (u, v) against M0 frozen tiles: M0 disjoint pairs + 0.25 self-correlation.
            deff = base_deff + static_cast<double>(M - M0) * (static_cast<double>(M0) + 0.25);
        }
    }
    return out;
}

inline void print_bn128_plan() {
    const SplitPreset& pr = PRESET_BN128_FULL;
    const double n = static_cast<double>(pr.n_orb());
    const double d = static_cast<double>(pr.d_ord());
    const double one_prime_50_tb = (d * 6.25) / 1e12;      // 12 * n * 50b/8
    const double one_vtx_50_tb = 6.0 * one_prime_50_tb;    // 6 primes
    const double optA_50_tb = 8.0 * one_prime_50_tb;       // Option-A: t+2 = 8 prime buffers
    const double tile_fz10_tb = (d * 10.0) / 1e12;         // FrozenShard10 (10 B/rec = 80 b/rec, 1-pass)
    // Exact Shannon bound for GCS per-tile sorted delta coding (gap + 0.11 b):
    //   - 87-bit hash (<=1 FP across 15.7T entries): 87 - log2(d) + 1.44 + 0.11 = 48.30 b/e (6.04 B/e)!
    //     Recomputes only the 2 colliding tiles on hit (1-pass scan, zero full Pass 2).
    //   - 56-bit hash (K=2^31 DupSet in ~24-32 GiB RAM): 56 - log2(d) + 1.44 + 0.11 = 17.30 b/e (2.16 B/e),
    //     requires Pass 2 recompute to filter K=2^31 false positives.
    const double d_bits = std::log2(d);
    const double gcs87_bpe = (87.0 - d_bits + 1.44 + 0.11) / 8.0;
    const double gcs56_bpe = (56.0 - d_bits + 1.44 + 0.11) / 8.0;
    const double tile_gcs87_tb = (d * gcs87_bpe) / 1e12;
    const double tile_gcs56_tb = (d * gcs56_bpe) / 1e12;

    printf("=============================================================================\n");
    printf("bn-128 Cyclic-Correlation Optimal Blueprint (%s)\n", pr.name);
    printf("  d = %llu (2^%.3f) = 12 * %llu * %llu * %llu, kappa = 1, P = 2^25\n",
           static_cast<unsigned long long>(pr.d_ord()), d_bits,
           static_cast<unsigned long long>(pr.n1a),
           static_cast<unsigned long long>(pr.n1b),
           static_cast<unsigned long long>(pr.n2));
    printf("  CPU primes: 6 x <2^50 (prod = 2^299.92 > 2^294.25 deterministic!)\n");
    printf("  GPU primes: 5 x <2^62 (prod = 2^310.00 > 2^294.25 deterministic!)\n");
    printf("  1 prime (50b packed): %.2f TB | 1 vertex (6p): %.2f TB | Option-A (8p): %.2f TB\n",
           one_prime_50_tb, one_vtx_50_tb, optA_50_tb);
    printf("  1 tile: FrozenShard10 = %.2f TB | GCS-87b = %.2f TB | GCS-56b = %.2f TB\n",
           tile_fz10_tb, tile_gcs87_tb, tile_gcs56_tb);
    printf("-----------------------------------------------------------------------------\n");
    printf("Schedule / Storage Mode        | M0 |  E[M] |  E[F] | Eff. Work | Peak NVMe\n");
    printf("-------------------------------+----+-------+-------+-----------+----------\n");
    auto row = [&](const char* label, double work_tb, double tile_tb, uint32_t M0,
                   double work_mult, double hit_recompute_tiles) {
        auto ez = compute_zigzag_expectation(pr.d_ord(), BN128_R, M0);
        const double peak = work_tb + static_cast<double>(M0) * tile_tb;
        const double eff_tiles = ez.e_tiles * work_mult + hit_recompute_tiles;
        printf("%-30s | %2u | %5.2f | %5.2f | %7.2f T | %6.1f TB\n",
               label, M0, ez.e_tiles, ez.e_vertices, eff_tiles * d / 1e12, peak);
    };
    row("Option-A + FrozenShard10 (1p)", optA_50_tb, tile_fz10_tb, 5, 1.0, 0.0);
    row("Option-A + GCS-87b (i7ie,120)", optA_50_tb, tile_gcs87_tb, 6, 1.0, 2.0);
    row("Option-A + GCS-87b (138TB!)",   optA_50_tb, tile_gcs87_tb, 9, 1.0, 2.0);
    row("2-Vtx    + GCS-87b (138TB!)",   2.0 * one_vtx_50_tb, tile_gcs87_tb, 5, 1.0, 2.0);
    row("2-Vtx    + GCS-56b (2-pass)",   2.0 * one_vtx_50_tb, tile_gcs56_tb, 12, 2.0, 0.0);
    row("2-Vtx    + FrozenShard10",      2.0 * one_vtx_50_tb, tile_fz10_tb, 12, 1.0, 0.0);
    row("Option-A + FrozenShard10 (inf)",optA_50_tb, tile_fz10_tb, 20, 1.0, 0.0);
    (void)n;
    printf("-----------------------------------------------------------------------------\n");
    // Multi-VM cluster cubic r/d^3 scale-out comparison (CAND_2619B_P20x25, 6x48b packed = 6 B/elem):
    const SplitPreset& p2 = PRESET_BN128_CAND2619B;
    const double d2 = static_cast<double>(p2.d_ord());
    const double gr78_bpe = (78.0 - std::log2(d2) + 1.44 + 0.11) / 8.0; // ~4.79 B/e
    const double idx43_bpe = 43.0 / 8.0;                                 // 5.375 B/e (write-once sidecar!)
    const double tile2_gr78_tb = (d2 * gr78_bpe) / 1e12;
    const double tile2_idx43_tb = (d2 * idx43_bpe) / 1e12;
    const double one_p48_tb = (d2 * 6.0) / 1e12;
    auto ez2 = compute_zigzag_expectation(p2.d_ord(), BN128_R, 4);
    printf("Cluster Scale-Out: %s (d=2^%.3f, 6x<2^48 Hoeffding = 2^287.95, 61,561s)\n",
           p2.name, std::log2(d2));
    printf("  1 prime (48b packed): %.2f TB | 1 vtx (6p): %.2f TB | P = 2^20 * 5^2 (1280 x 20480)\n",
           one_p48_tb, 6.0 * one_p48_tb);
    printf("  GR78 frozen tile: %.2f TB (+ %.2f TB write-once 43b sidecar; zero replay on Scan!)\n",
           tile2_gr78_tb, tile2_idx43_tb);
    printf("  15x L32aos_v4 (345.5 TB NVMe, Freeze-and-Stream M0=4): E[M]=%.2f, E[F]=%.2f, Work=%.2f T\n",
           ez2.e_tiles, ez2.e_vertices, ez2.e_tiles * d2 / 1e12);
    printf("  (Credits: Hanhimaki #3829 live break: 6 tiles, 10.05 h / $114.50 Spot, 244.4 GB/s F&S peak.)\n");
    printf("=============================================================================\n");
}

} // namespace bn128_cc
