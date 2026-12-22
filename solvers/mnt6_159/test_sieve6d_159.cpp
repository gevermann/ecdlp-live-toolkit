// Host-emulated verification suite for MNT6-159 pure-Phi_8 6D special-q sieve.
#include "mnt6_159_sieve6d.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace mnt6_159;

static int g_fail = 0;
#define CHECK(cond, msg) do {                                           \
    if (!(cond)) {                                                      \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        ++g_fail;                                                       \
    }                                                                   \
} while (0)

static uint32_t mod_inv_u32(uint32_t a, uint32_t p) {
    int64_t t = 0, nt = 1, r = static_cast<int64_t>(p), nr = static_cast<int64_t>(a % p);
    while (nr != 0) {
        int64_t q = r / nr;
        int64_t tmp = t; t = nt; nt = tmp - q * nt;
        tmp = r; r = nr; nr = tmp - q * nr;
    }
    if (t < 0) t += static_cast<int64_t>(p);
    return static_cast<uint32_t>(t);
}

// Build projective 6D ideal descriptor for (ell, w=wl, Z=rl) under identity lattice V = I_6:
//   (a0 + a1*w + a2*w^2) + (b0 + b1*w + b2*w^2)*r == 0 (mod ell).
static ProjIdeal6D_159 make_id_ideal(uint32_t ell, uint32_t wl, uint32_t rl) {
    uint64_t w2 = (static_cast<uint64_t>(wl) * wl) % ell;
    uint32_t A[6] = {
        1u, wl % ell, static_cast<uint32_t>(w2),
        rl % ell, static_cast<uint32_t>((static_cast<uint64_t>(rl) * wl) % ell),
        static_cast<uint32_t>((static_cast<uint64_t>(rl) * w2) % ell)
    };
    uint32_t inv0 = mod_inv_u32(A[0], ell);
    ProjIdeal6D_159 id{};
    id.ell = ell;
    for (int i = 0; i < 5; ++i) {
        uint64_t v = (static_cast<uint64_t>(A[i + 1]) * inv0) % ell;
        id.s[i] = (v == 0u) ? 0u : (ell - static_cast<uint32_t>(v));
    }
    id.lg = static_cast<uint32_t>(std::llround(std::log2(static_cast<double>(ell))));
    return id;
}

static bool ideal_divides(uint32_t ell, uint32_t wl, uint32_t rl, const int64_t ab[6]) {
    const int64_t m = static_cast<int64_t>(ell);
    auto red = [m](int64_t x) { int64_t r = x % m; return r < 0 ? r + m : r; };
    int64_t w = wl % ell, w2 = (w * w) % m, r = rl % ell;
    int64_t av = (red(ab[0]) + red(ab[1]) * w + red(ab[2]) * w2) % m;
    int64_t bv = (red(ab[3]) + red(ab[4]) * w + red(ab[5]) * w2) % m;
    return (av + bv * r) % m == 0;
}

int main() {
    // 1. Verify norm_log2_gf_phi8 against exact Python-computed bit lengths for MNT6-159:
    //   a=(1,0,0),  b=(1,0,0)  -> Ng=238.16b, Nf=3.00b
    //   a=(3,-2,1), b=(1,4,-2) -> Ng=249.02b, Nf=29.69b
    {
        float lg = 0.0f, lf = 0.0f;
        norm_log2_gf_phi8(1, 0, 0, 1, 0, 0, lg, lf);
        CHECK(std::fabs(lg - 238.16f) < 0.15f, "norm_log2_gf_phi8(1,1) Ng ~ 238.16b");
        CHECK(std::fabs(lf - 3.00f) < 0.15f, "norm_log2_gf_phi8(1,1) Nf == 3.00b (N(2)=8)");

        // Verify C_6 invariance: (a, -b) gives identical (lg_ng, lg_nf)
        float lg1 = 0.0f, lf1 = 0.0f, lg2 = 0.0f, lf2 = 0.0f;
        norm_log2_gf_phi8(3, -2, 1, 1, 4, -2, lg1, lf1);
        norm_log2_gf_phi8(3, -2, 1, -1, -4, 2, lg2, lf2);
        CHECK(std::fabs(lg1 - lg2) < 1e-4f && std::fabs(lf1 - lf2) < 1e-4f, "Z -> -Z norm invariance");
        CHECK(std::fabs(lg1 - 249.02f) < 0.25f && std::fabs(lf1 - 29.69f) < 0.25f, "sample (3,-2,1)+(1,4,-2)Z exact norms");

        // Edge cases: b == 0 (no underflow!) and near-cancellation a ≈ isqrt(M) * b (double precision!)
        float lg_b0 = 0.0f, lf_b0 = 0.0f;
        norm_log2_gf_phi8(1LL << 20, 0, 0, 0, 0, 0, lg_b0, lf_b0);
        CHECK(std::fabs(lg_b0 - 120.0f) < 0.1f && std::fabs(lf_b0 - 240.0f) < 0.1f, "b==0 exact norms (2^20)");
        float lg_can = 0.0f, lf_can = 0.0f;
        norm_log2_gf_phi8(889442854451LL, 0, 0, 1, 0, 0, lg_can, lf_can); // floor(sqrt(M))
        CHECK(std::fabs(lg_can - 114.5739f) < 0.01f, "near-cancellation a=isqrt(M) exact in double");
    }

    // 2. Verify host-emulated 6D special-q line sieve on real MNT6-159 split prime ell=337 (w=143, g_r=157, f_r=85)
    // Also test a large ideal prime ell > 65535 (verifies u32 stride upgrade vs mnt6-124's u16 cap!).
    {
        int64_t V[36] = {};
        for (int i = 0; i < 6; ++i) V[i * 6 + i] = 1;
        std::vector<ProjIdeal6D_159> pg = {make_id_ideal(337u, 143u, 157u)};
        std::vector<ProjIdeal6D_159> pf = {make_id_ideal(337u, 143u, 85u)};
        std::vector<Slice4_159> slices = {{0, 0, 0, 0}, {0, 337, 0, 0}};
        auto cands = sieve6d_sq_159_cpu_emu(V, pg, pf, slices, 200, 10, 8u, 8u, 64);
        CHECK(!cands.empty(), "6D sieve found real (ell=337) double-hit candidates");
        for (const auto& c : cands) {
            CHECK(ideal_divides(337u, 143u, 157u, c.ab), "candidate divisible by g-ideal (337,143,157)");
            CHECK(ideal_divides(337u, 143u, 85u, c.ab), "candidate divisible by f-ideal (337,143,85)");
            CHECK((c.ab[0] | c.ab[1] | c.ab[2]) != 0, "candidate a != 0");
            CHECK((c.ab[3] | c.ab[4] | c.ab[5]) != 0, "candidate b != 0");
        }

        // Large prime ell = 100003 > 65535: b == 0 candidate must be skipped, c3 == 1 candidate must hit!
        const uint32_t big_ell = 100003u;
        ProjIdeal6D_159 pid = make_id_ideal(big_ell, 12345u, 6789u);
        pid.s[0] = static_cast<uint32_t>((17ULL * mod_inv_u32(3u, big_ell)) % big_ell);
        auto bcands = sieve6d_sq_159_cpu_emu(V, {pid}, {}, {{0, 0, 0, 0}}, 32, 8, 16u, 0u, 16);
        CHECK(bcands.empty(), "b==0 candidate skipped");
        pid.s[2] = 0u;
        auto bcands2 = sieve6d_sq_159_cpu_emu(V, {pid}, {}, {{0, 1, 0, 0}}, 32, 8, 16u, 0u, 16);
        bool found_b = false;
        for (const auto& c : bcands2) {
            if (c.ab[0] == 17 && c.ab[1] == 3 && c.ab[3] == 1) found_b = true;
        }
        CHECK(found_b, "u32 ideal stride hit planted ell=100003 > 65535 candidate");

        // Verify ideal_start_pos handles unreduced s[i] >= ell, INT16_MIN, and max ell=0x7fffffffu
        ProjIdeal6D_159 unred = pid;
        unred.s[0] += big_ell;
        unred.s[2] = big_ell * 2u;
        CHECK(ideal_start_pos(unred, 0, 0, 1, 0, 0, 32) == ideal_start_pos(pid, 0, 0, 1, 0, 0, 32),
              "ideal_start_pos normalizes unreduced s[i] >= ell");
        ProjIdeal6D_159 maxp{0x7fffffffu, {12345u, 23456u, 34567u, 45678u, 56789u}, 31u, 0u};
        uint32_t sp_min = ideal_start_pos(maxp, -8, -32768, -32768, -32768, -32768, 32);
        CHECK(sp_min < maxp.ell, "ideal_start_pos max ell + INT16_MIN in [0, ell)");
        // Invalid ell == 0 / > 0x7fffffffu rejected cleanly in CPU emu
        ProjIdeal6D_159 bad_ell{0u, {0, 0, 0, 0, 0}, 1u, 0u};
        CHECK(sieve6d_sq_159_cpu_emu(V, {bad_ell}, {}, {{0, 1, 0, 0}}, 32, 8, 1u, 0u, 4).empty(),
              "cpu emu rejects ell==0");
        bad_ell.ell = 0x80000000u;
        CHECK(sieve6d_sq_159_cpu_emu(V, {bad_ell}, {}, {{0, 1, 0, 0}}, 32, 8, 1u, 0u, 4).empty(),
              "cpu emu rejects ell > 0x7fffffffu");
    }

    if (g_fail != 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("PASS: mnt6_159 pure-Phi_8 6D sieve host-emulation test suite\n");
    return 0;
}
