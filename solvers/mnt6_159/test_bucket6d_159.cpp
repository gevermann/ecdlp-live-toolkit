// Host-emulated unit test suite for MNT6-159 unlimited-FB 6D bucket/FK sieve.
#include "mnt6_159_bucket6d.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace mnt6_159;

static bool is_prime_u32(uint32_t n) {
    if (n < 2u) return false;
    for (uint32_t d = 2u; static_cast<uint64_t>(d) * d <= n; ++d) {
        if (n % d == 0u) return false;
    }
    return true;
}

static void test_first_hit_and_fk_brute() {
    std::mt19937 rng(20261222u);
    std::vector<uint32_t> primes;
    for (uint32_t p = 17u; p < 2500u; ++p) if (is_prime_u32(p)) primes.push_back(p);

    for (int trial = 0; trial < 5000; ++trial) {
        const uint32_t ell = primes[rng() % primes.size()];
        const uint32_t s0 = rng() % ell;
        const uint32_t I = 4u + (rng() % std::min(ell - 5u, 60u)); // guarantees 4 <= I < ell
        const uint32_t J = 4u + (rng() % 64u);
        const uint32_t R = rng() % ell;

        const uint64_t y_got = first_hit_mod_u32(ell, s0, R, I);
        uint64_t y_exp = UINT64_MAX;
        for (uint32_t y = 0u; y < ell; ++y) {
            if ((static_cast<uint64_t>(R) + static_cast<uint64_t>(s0) * y) % ell < I) {
                y_exp = y;
                break;
            }
        }
        assert(y_got == y_exp);

        if (s0 == 0u) continue;
        FKBasis2D b{};
        assert(fk_reduce_2d(ell, s0, I, b));
        assert(b.a0 > -static_cast<int32_t>(I) && b.a0 <= 0);
        assert(b.b0 >= 0 && b.b0 < static_cast<int32_t>(I));
        assert(b.a1 > 0u && b.b1 > 0u);
        assert(b.b0 - b.a0 >= static_cast<int32_t>(I));
        assert(static_cast<int64_t>(b.b0) * b.a1 - static_cast<int64_t>(b.a0) * b.b1 == static_cast<int64_t>(ell));

        std::vector<std::pair<uint32_t, uint32_t>> got, exp;
        for (uint32_t y = 0u; y < J; ++y) {
            const uint32_t x = static_cast<uint32_t>((static_cast<uint64_t>(R) + static_cast<uint64_t>(s0) * y) % ell);
            if (x < I) exp.emplace_back(x, y);
        }
        if (y_got < J) {
            int64_t x = static_cast<int64_t>((static_cast<uint64_t>(R) + static_cast<uint64_t>(s0) * y_got) % ell);
            uint64_t y = y_got;
            while (y < J) {
                got.emplace_back(static_cast<uint32_t>(x), static_cast<uint32_t>(y));
                if (x + b.a0 >= 0) { x += b.a0; y += b.a1; }
                else if (x + b.b0 < static_cast<int64_t>(I)) { x += b.b0; y += b.b1; }
                else { x += static_cast<int64_t>(b.a0) + b.b0; y += static_cast<uint64_t>(b.a1) + b.b1; }
            }
        }
        assert(got == exp);
    }

    // Large-prime overflow check near 2^31 - 1 (2147483629 is prime)
    const uint32_t big_p = 2147483629u;
    const uint32_t s0 = 123456789u;
    FKBasis2D big_b{};
    assert(fk_reduce_2d(big_p, s0, 256u, big_b));
    assert(static_cast<int64_t>(big_b.b0) * big_b.a1 - static_cast<int64_t>(big_b.a0) * big_b.b1 == static_cast<int64_t>(big_p));
    const uint32_t R_edge[4] = {0u, 255u, 256u, big_p - 1u};
    for (uint32_t R : R_edge) {
        const uint64_t y0 = first_hit_mod_u32(big_p, s0, R, 256u);
        assert(y0 != UINT64_MAX);
        const uint64_t x0 = (static_cast<uint64_t>(R) + static_cast<uint64_t>(s0) * y0) % big_p;
        assert(x0 < 256u);
    }
    // Reject ell <= I and lg > M159_B6_MAX_LG cleanly
    FKBasis2D dummy{};
    assert(!fk_reduce_2d(256u, 5u, 256u, dummy));
    ProjIdeal6D_159 bad_lg{};
    bad_lg.ell = 1009u; bad_lg.lg = M159_B6_MAX_LG + 1u;
    std::vector<ProjIdeal6D_159> bad_s, bad_fk;
    std::vector<FKBasis2D> bad_bfk;
    assert(!prepare_bucket_ideals(&bad_lg, 1u, 32u, bad_s, bad_fk, bad_bfk, true));
    // Check s0 == 0 sentinel and R == ell - 1
    assert(first_hit_mod_u32(big_p, 0u, 300u, 256u) == UINT64_MAX);
    assert(first_hit_mod_u32(big_p, 0u, 100u, 256u) == 0ULL);
    std::printf("[PASS] first_hit_mod_u32 + fk_reduce_2d: 5,000 random prime slices + 2^31-19 overflow check\n");
}

static void test_parity_with_sieve6d_sq() {
    int64_t V[36] = {};
    for (int i = 0; i < 6; ++i) V[i * 6 + i] = 1;
    V[0] = 1009;
    V[6] = -3; V[12] = 5; V[18] = -2; V[24] = 4; V[30] = -1;

    std::mt19937 rng(77u);
    std::vector<ProjIdeal6D_159> pg, pf;
    for (uint32_t p = 13u; p < 500u; ++p) {
        if (!is_prime_u32(p)) continue;
        ProjIdeal6D_159 d{};
        d.ell = p;
        d.lg = static_cast<uint32_t>(std::max(1, static_cast<int>(std::llround(std::log2(static_cast<double>(p))))));
        for (int i = 0; i < 5; ++i) d.s[i] = rng() % p;
        pg.push_back(d);
        if (p % 8u == 1u) pf.push_back(d);
    }
    std::vector<Slice4_159> slices = {
        {0, 0, 0, 0}, {1, 0, 0, 0}, {0, 1, -1, 0}, {1, -1, 0, 1}
    };
    const int H0 = 16, H1 = 8; // L0 = 32 -> splits ideals into small (<=32) and FK (>32)!
    auto ref = sieve6d_sq_159_cpu_emu(V, pg, pf, slices, H0, H1, 14u, 4u, 10000);
    auto got = sieve6d_bucket_159_cpu_emu(V, pg, pf, slices, H0, H1, 14u, 4u, 10000);
    assert(!ref.empty());
    assert(got.size() == ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        assert(got[i].score == ref[i].score);
        for (int j = 0; j < 6; ++j) assert(got[i].ab[j] == ref[i].ab[j]);
    }
    // Verify zero truncation above 4,096 ideals!
    std::vector<ProjIdeal6D_159> big_pg;
    uint32_t cnt = 0;
    for (uint32_t p = 13u; cnt < 5000u; p += 2u) {
        if (!is_prime_u32(p)) continue;
        ProjIdeal6D_159 d{};
        d.ell = p;
        d.lg = 12u;
        for (int i = 0; i < 5; ++i) d.s[i] = rng() % p;
        big_pg.push_back(d);
        ++cnt;
    }
    assert(big_pg.size() == 5000u);
    std::vector<ProjIdeal6D_159> empty_pf;
    // Plant one unique hit at (c0=1, c1=0, c2=0, c3=1, c4=0, c5=0) on ideal #4999 (> 4096!):
    // c3=1 ensures b != 0 (V[18+3] == 1), and s[0]=100 prevents vertical hits across c1.
    big_pg[4999].s[0] = 100u;
    big_pg[4999].s[2] = 1u;
    big_pg[4999].lg = 500u; // forces ONLY this ideal past thresh_g=400!
    std::vector<Slice4_159> one_sl = {{0, 1, 0, 0}};
    auto planted = sieve6d_bucket_159_cpu_emu(V, big_pg, empty_pf, one_sl, 16, 4, 400u, 0u, 16);
    assert(planted.size() == 1u);
    assert(planted[0].ab[0] == V[0] * 1 + V[18]); // c0=1, c1=0, c3=1
    assert(planted[0].ab[3] == V[21]);
    std::printf("[PASS] sieve6d_bucket_159 parity vs sieve6d_sq_159 (%zu cands) + 5,000-ideal zero-truncation check!\n",
                ref.size());
}

int main() {
    test_first_hit_and_fk_brute();
    test_parity_with_sieve6d_sq();
    std::printf("PASS: mnt6_159 unlimited-FB 6D bucket/FK sieve test suite\n");
    return 0;
}
