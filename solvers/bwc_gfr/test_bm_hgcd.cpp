// Host unit test comparing bm_hgcd_gfr_n against reference berlekamp_massey_gfr_n
// across LFSRs, singular Jordan-block sequences (C[L]==0), impulses, leading zeros,
// all-zero, and random non-LFSR sequences.
#include "bm_hgcd.hpp"

#include <chrono>
#include <cstdio>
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

int main() {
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

    // 7. Exact L=256 timing sanity check (Karatsuba HGCD stays opt-in until NTT/FLINT multiplier added)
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
        std::printf("[PASS] test_bm_hgcd (all edge cases + singular C[L]==0 + L=256: scalar=%.4fs, hgcd=%.4fs)\n",
                    dt_ref, dt_hgcd);
    }
    return 0;
}
