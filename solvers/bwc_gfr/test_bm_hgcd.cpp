// Host unit test comparing bm_hgcd_gfr_n against reference berlekamp_massey_gfr_n
// across LFSRs, singular Jordan-block sequences (C[L]==0), impulses, leading zeros,
// all-zero, and random non-LFSR sequences.
#include "bm_hgcd.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace bwc_gfr;

static constexpr const char* SS384_N_HEX =
    "0x2ebb04cb221d0d827fdac7be96f4de978b6c3459a3a78a7472b2a92c36e5518303797299551f811f569f1faedd0c48e3";

static void check(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("test_bm_hgcd FAIL: ") + msg);
}

static bool verify_annihilates(const MontCtx384& f, const std::vector<U384>& s, const std::vector<U384>& C) {
    if (C.empty() || !C[0].eq(f.one)) return false;
    const size_t L = C.size() - 1;
    for (size_t k = L; k < s.size(); ++k) {
        U384 acc = U384::zero();
        for (size_t i = 0; i <= L; ++i) acc = f.add(acc, f.mul(C[i], s[k - i]));
        if (!acc.is_zero()) return false;
    }
    return true;
}

static void check_exact(const MontCtx384& f, const std::vector<U384>& seq, const char* label,
                        bool require_exact_coeffs = true) {
    auto c_ref = berlekamp_massey_gfr_n(f, seq);
    auto c_hgcd = bm_hgcd_gfr_n(f, seq);
    check(verify_annihilates(f, seq, c_ref), label);
    check(verify_annihilates(f, seq, c_hgcd), label);
    check(c_hgcd.size() == c_ref.size(), label);
    if (require_exact_coeffs) {
        for (size_t i = 0; i < c_ref.size(); ++i) check(c_hgcd[i].eq(c_ref[i]), label);
    }
}

template <size_t N>
static void verify_ntt_mul(const MontCtxN<N>& fm, std::mt19937_64& rng,
                           size_t na, size_t nb, const char* lbl) {
    std::vector<UIntN<N>> a(na), b(nb);
    for (size_t i = 0; i < na; ++i) a[i] = rand_elem_mont_n(fm, rng);
    for (size_t i = 0; i < nb; ++i) b[i] = rand_elem_mont_n(fm, rng);
    auto got = detail_ntt::poly_mul_ntt_crt(fm, a.data(), na, b.data(), nb);
    check(got.size() == na + nb - 1, lbl);
    std::vector<UIntN<N>> ref(na + nb - 1, UIntN<N>::zero());
    for (size_t i = 0; i < na; ++i) {
        for (size_t j = 0; j < nb; ++j) ref[i + j] = fm.add(ref[i + j], fm.mul(a[i], b[j]));
    }
    for (size_t i = 0; i < ref.size(); ++i) check(got[i].eq(ref[i]), lbl);
}

static bool verify_annihilates_fast(const MontCtx384& f, const std::vector<U384>& s, const std::vector<U384>& C) {
    if (C.empty() || !C[0].eq(f.one)) return false;
    const size_t L = C.size() - 1;
    if (L >= s.size()) return true;
    PolyN<6> pc{C}, ps{s};
    PolyN<6> prod = poly_mul(f, pc, ps);
    for (size_t k = L; k < s.size(); ++k) {
        if (k < prod.c.size() && !prod.c[k].is_zero()) return false;
    }
    return true;
}

static std::vector<U384> make_lfsr_seq_fast(const MontCtx384& f, size_t L, size_t n2,
                                            std::mt19937_64& rng, std::vector<U384>* out_c = nullptr) {
    PolyN<6> tc, sinit;
    tc.c.resize(L + 1);
    tc.c[0] = f.one;
    for (size_t i = 1; i <= L; ++i) tc.c[i] = rand_elem_mont_n(f, rng);
    if (tc.c[L].is_zero()) tc.c[L] = f.one;
    sinit.c.resize(L);
    for (size_t i = 0; i < L; ++i) sinit.c[i] = rand_elem_mont_n(f, rng);
    PolyN<6> P = poly_mod_xn(poly_mul(f, tc, sinit), L);
    PolyN<6> invC = poly_inv_mod_xn(f, tc, n2);
    PolyN<6> seq = poly_mod_xn(poly_mul(f, P, invC), n2);
    seq.c.resize(n2, U384::zero());
    if (out_c) *out_c = tc.c;
    return seq.c;
}

static int run_bench() {
    const U384 mod = U384::from_hex(SS384_N_HEX);
    const MontCtx384 f = MontCtx384::make(mod);
    std::mt19937_64 rng(0xB10C4001ULL);

    printf("=== bwc_gfr bm_hgcd_gfr_n benchmark (U384 SS384_N) ===\n");
    for (size_t n : {size_t(4096), size_t(8192), size_t(16384), size_t(32768), size_t(65536)}) {
        const size_t L = n / 2u;
        std::vector<U384> true_c;
        std::vector<U384> seq = make_lfsr_seq_fast(f, L, n, rng, &true_c);

        // Benchmark poly_inv_mod_xn directly as well
        PolyN<6> tc_poly{true_c};
        auto ti0 = std::chrono::steady_clock::now();
        PolyN<6> inv_tc = poly_inv_mod_xn(f, tc_poly, n);
        double dt_inv = std::chrono::duration<double>(std::chrono::steady_clock::now() - ti0).count();
        PolyN<6> prod = poly_mod_xn(poly_mul(f, tc_poly, inv_tc), n);
        check(!prod.c.empty() && prod.c[0].eq(f.one), "inv check c0==1");
        for (size_t i = 1; i < prod.c.size(); ++i) check(prod.c[i].is_zero(), "inv check zero");

        double dt_scalar = -1.0;
        std::vector<U384> c_ref;
        if (n <= 8192u) {
            auto ts0 = std::chrono::steady_clock::now();
            c_ref = berlekamp_massey_gfr_n(f, seq);
            dt_scalar = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
        }

        auto t0 = std::chrono::steady_clock::now();
        auto c_hgcd = bm_hgcd_gfr_n(f, seq);
        double dt_hgcd = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        check(c_hgcd.size() == L + 1u, "bench c_hgcd length");
        for (size_t i = 0; i <= L; ++i) check(c_hgcd[i].eq(true_c[i]), "bench c_hgcd == true_c");
        if (!c_ref.empty()) {
            check(c_hgcd.size() == c_ref.size(), "bench c_hgcd == c_ref size");
            for (size_t i = 0; i < c_ref.size(); ++i) check(c_hgcd[i].eq(c_ref[i]), "bench c_hgcd == c_ref");
        }
        check(verify_annihilates_fast(f, seq, c_hgcd), "bench annihilates");

        if (dt_scalar >= 0.0) {
            printf("  n=%5zu (L=%5zu): hgcd=%.4fs | scalar_bm=%.4fs (%.2fx) | poly_inv=%.4fs | 100%% match\n",
                   n, L, dt_hgcd, dt_scalar, dt_scalar / dt_hgcd, dt_inv);
        } else {
            printf("  n=%5zu (L=%5zu): hgcd=%.4fs | poly_inv=%.4fs | exact true_c + annihilates\n",
                   n, L, dt_hgcd, dt_inv);
        }
        std::fflush(stdout);
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--bench") == 0) {
        return run_bench();
    }
    const U384 mod = U384::from_hex(SS384_N_HEX);
    const MontCtx384 f = MontCtx384::make(mod);
    std::mt19937_64 rng(0xB10C4001ULL);

    // 1. Exact parity against scalar BM across diverse LFSR orders
    for (size_t L : {1u, 17u, 64u, 70u, 120u, 180u, 256u}) {
        const size_t n2 = 2u * L + 20u;
        std::vector<U384> true_c(L + 1);
        true_c[0] = f.one;
        for (size_t i = 1; i <= L; ++i) true_c[i] = rand_elem_mont_n(f, rng);
        if (true_c[L].is_zero()) true_c[L] = f.one;
        std::vector<U384> seq(n2, U384::zero());
        for (size_t i = 0; i < L; ++i) seq[i] = rand_elem_mont_n(f, rng);
        for (size_t k = L; k < n2; ++k) {
            U384 acc = U384::zero();
            for (size_t i = 1; i <= L; ++i) acc = f.sub(acc, f.mul(true_c[i], seq[k - i]));
            seq[k] = acc;
        }
        check_exact(f, seq, "lfsr exact");
    }

    // 2. Singular Jordan-block LFSRs (C[L] == 0, trailing zeros d = 1, 5!)
    for (size_t d : {1u, 5u}) {
        for (size_t L : {100u, 150u}) {
            const size_t g_deg = L - d;
            const size_t n2 = 2u * L + 20u;
            std::vector<U384> c(L + 1, U384::zero());
            c[0] = f.one;
            for (size_t i = 1; i <= g_deg; ++i) c[i] = rand_elem_mont_n(f, rng);
            if (c[g_deg].is_zero()) c[g_deg] = f.one;
            // Trailing d coefficients stay zero -> matches singular Jordan block mu_M(t) = t^d * g(t)!
            std::vector<U384> seq(n2, U384::zero());
            for (size_t i = 0; i < L; ++i) seq[i] = rand_elem_mont_n(f, rng);
            for (size_t k = L; k < n2; ++k) {
                U384 acc = U384::zero();
                for (size_t i = 1; i <= L; ++i) acc = f.sub(acc, f.mul(c[i], seq[k - i]));
                seq[k] = acc;
            }
            check_exact(f, seq, "singular jordan-block LFSR (C[L]==0)");
        }
    }

    // 3. All-zero, impulse sequences (idx < n2/2 and idx >= n2/2), const-then-0
    check_exact(f, std::vector<U384>(200, U384::zero()), "all-zero");
    for (size_t idx : {0u, 1u, 40u, 99u, 100u, 150u}) {
        std::vector<U384> seq(200, U384::zero());
        seq[idx] = f.one;
        check_exact(f, seq, "impulse");
    }
    {
        std::vector<U384> seq(200, U384::zero());
        for (size_t i = 0; i < 60; ++i) seq[i] = f.one;
        check_exact(f, seq, "const_then_0");
    }

    // 4. LFSR with leading zeros (deg(r1) >= deg(C) regression test!)
    for (size_t L : {80u, 100u, 128u}) {
        const size_t dz = 20u;
        const size_t n2 = 2u * L + 20u;
        const size_t g_deg = L - dz;
        std::vector<U384> c(g_deg + 1, U384::zero());
        c[0] = f.one;
        for (size_t i = 1; i <= g_deg; ++i) c[i] = rand_elem_mont_n(f, rng);
        std::vector<U384> seq(n2, U384::zero());
        for (size_t i = dz; i < dz + g_deg; ++i) seq[i] = rand_elem_mont_n(f, rng);
        for (size_t k = dz + g_deg; k < n2; ++k) {
            U384 acc = U384::zero();
            for (size_t i = 1; i <= g_deg; ++i) acc = f.sub(acc, f.mul(c[i], seq[k - i]));
            seq[k] = acc;
        }
        check_exact(f, seq, "LFSR with leading zeros");
    }

    // 5. Random non-LFSR sequences (even & odd lengths: verify exact minimal length & annihilation)
    for (size_t n2 : {199u, 200u, 201u}) {
        std::vector<U384> seq(n2);
        for (size_t i = 0; i < n2; ++i) seq[i] = rand_elem_mont_n(f, rng);
        check_exact(f, seq, "random non-LFSR", false);
    }

    // 6. C[0] == 0 fallback path witness
    {
        std::vector<U384> seq(200, U384::zero());
        seq[0] = f.one;
        seq[60] = f.add(f.one, f.one);
        seq[199] = f.add(seq[60], f.one);
        check_exact(f, seq, "sparse C[0]==0 fallback", false);
    }

    // 7. Direct NTT + Garner CRT exactness vs schoolbook across U384, near-max 2^384-317, U192, GF(3)
    verify_ntt_mul(f, rng, 200u, 200u, "ntt_crt U384 SS384_N");
    verify_ntt_mul(f, rng, 150u, 310u, "ntt_crt U384 SS384_N asym");
    verify_ntt_mul(f, rng, 128u, 128u, "ntt_crt U384 crossover=128");
    verify_ntt_mul(f, rng, 129u, 129u, "ntt_crt U384 crossover=129");
    {
        const auto fmax = MontCtx384::make(U384::from_hex(
            "0xfffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffec3"));
        verify_ntt_mul(fmax, rng, 200u, 200u, "ntt_crt U384 2^384-317");
        const U384 m1 = fmax.sub(U384::zero(), fmax.one);
        std::vector<U384> a(256u, m1), b(256u, m1);
        auto got = detail_ntt::poly_mul_ntt_crt(fmax, a.data(), a.size(), b.data(), b.size());
        check(got.size() == 511u, "ntt_crt worst-case len");
        for (size_t i = 0; i < 511u; ++i) {
            const uint64_t cnt = static_cast<uint64_t>(std::min(i + 1u, 511u - i));
            check(got[i].eq(fmax.to_mont(U384::from_u64(cnt))), "ntt_crt worst-case 256*(2^384-318)^2");
        }
    }
    {
        const auto f192 = MontCtx192::make(U192::from_hex("0x248abc9cebcc918727469694bc7f6b835b34c6fd"));
        verify_ntt_mul(f192, rng, 200u, 200u, "ntt_crt U192 MNT6-159 R");
    }
    {
        const auto f3 = MontCtxN<1>::make(UIntN<1>::from_u64(3ULL));
        verify_ntt_mul(f3, rng, 200u, 200u, "ntt_crt GF(3)");
        const auto f3_384 = MontCtx384::make(U384::from_u64(3ULL));
        verify_ntt_mul(f3_384, rng, 200u, 200u, "ntt_crt U384 GF(3)");
    }

    // 8. Exact L=256 timing sanity check (14-prime 60-bit NTT + Garner CRT)
    {
        const size_t L = 256u, n2 = 2u * L;
        std::vector<U384> tc(L + 1), seq(n2, U384::zero());
        tc[0] = f.one;
        for (size_t i = 1; i <= L; ++i) tc[i] = rand_elem_mont_n(f, rng);
        if (tc[L].is_zero()) tc[L] = f.one;
        for (size_t i = 0; i < L; ++i) seq[i] = rand_elem_mont_n(f, rng);
        for (size_t k = L; k < n2; ++k) {
            U384 acc = U384::zero();
            for (size_t i = 1; i <= L; ++i) acc = f.sub(acc, f.mul(tc[i], seq[k - i]));
            seq[k] = acc;
        }
        auto t0 = std::chrono::steady_clock::now();
        auto c_ref = berlekamp_massey_gfr_n(f, seq);
        double dt_ref = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        auto t1 = std::chrono::steady_clock::now();
        auto c_hgcd = bm_hgcd_gfr_n(f, seq);
        double dt_hgcd = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        check(verify_annihilates(f, seq, c_hgcd) && c_hgcd.size() == c_ref.size(), "L=256 bench");
        for (size_t i = 0; i < c_ref.size(); ++i) check(c_hgcd[i].eq(c_ref[i]), "L=256 bench coeffs");
        std::printf("[PASS] test_bm_hgcd (edge cases + singular C[L]==0 + NTT-CRT + L=256: scalar=%.4fs, hgcd=%.4fs)\n",
                    dt_ref, dt_hgcd);
    }

    // 9. Realistic n=4096 (L=2048) exact parity against scalar BM + poly_inv_mod_xn check
    {
        const size_t L = 2048u, n2 = 2u * L;
        std::vector<U384> true_c;
        std::vector<U384> seq = make_lfsr_seq_fast(f, L, n2, rng, &true_c);
        auto c_ref = berlekamp_massey_gfr_n(f, seq);
        auto c_hgcd = bm_hgcd_gfr_n(f, seq);
        check(c_hgcd.size() == c_ref.size(), "n=4096 exact size vs scalar BM");
        for (size_t i = 0; i < c_ref.size(); ++i) check(c_hgcd[i].eq(c_ref[i]), "n=4096 exact coeffs vs scalar BM");
        check(verify_annihilates_fast(f, seq, c_hgcd), "n=4096 annihilates");
        std::printf("[PASS] test_bm_hgcd n=4096 (L=2048) exact parity vs berlekamp_massey_gfr_n\n");
    }
    return 0;
}
