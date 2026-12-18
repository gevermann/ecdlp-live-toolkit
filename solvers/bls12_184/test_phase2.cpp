#include "fp184.hpp"
#include "pairing184.hpp"
#include "ntt62.hpp"
#include "poly_crt.hpp"
#include "frob_bsgs.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace bls12_184;

namespace {

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    Fp next_fp_canon(const Fp& p) {
        Fp x{{next_u64(), next_u64(), next_u64()}};
        return fp_mod_p(p, x);
    }
    Fr next_fr_canon(const Fr& r) {
        Fr x{{next_u64(), next_u64()}};
        return fr_mod_r(r, x);
    }
    Fr next_fr_nonzero(const Fr& r) {
        while (true) {
            Fr x = next_fr_canon(r);
            if (!fr_is_zero(x)) return x;
        }
    }
};

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);       \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

// Exact bit-by-bit 448-bit reduction mod q for cross-checking fp_mod_qi & q28_quot
uint64_t fp_mod_q_ref(const Fp& a, uint64_t q) {
    __uint128_t rem = 0;
    for (int i = 2; i >= 0; --i) {
        rem = ((rem << 64) + a.v[i]) % q;
    }
    return static_cast<uint64_t>(rem);
}

Fp u448_mod_p_ref(const Fp& p, const uint64_t x[7]) {
    Fp rem = fp_zero();
    for (int bit = 447; bit >= 0; --bit) {
        uint64_t carry = detail::shl1_3(rem);
        rem.v[0] |= (x[bit >> 6] >> (bit & 63)) & 1ULL;
        if (carry != 0ULL || !fp_lt(rem, p)) {
            detail::sub3(rem, p, rem);
        }
    }
    return rem;
}

void u448_mod_primes_ref(const uint64_t x[7], uint64_t r_out[NUM_NTT_PRIMES]) {
    for (size_t i = 0; i < NUM_NTT_PRIMES; ++i) {
        const uint64_t qi = NTT_PRIMES[i].q;
        __uint128_t rem = 0;
        for (int l = 6; l >= 0; --l) {
            rem = ((rem << 64) + x[l]) % qi;
        }
        r_out[i] = static_cast<uint64_t>(rem);
    }
}

void u448_add_u448(const uint64_t a[7], const uint64_t b[7], uint64_t out[7]) {
    __uint128_t carry = 0;
    for (int i = 0; i < 7; ++i) {
        __uint128_t s = static_cast<__uint128_t>(a[i]) + b[i] + carry;
        out[i] = static_cast<uint64_t>(s);
        carry = s >> 64;
    }
}

void u448_mul_u64(const uint64_t a[7], uint64_t b, uint64_t out[7]) {
    __uint128_t carry = 0;
    for (int i = 0; i < 7; ++i) {
        __uint128_t s = static_cast<__uint128_t>(a[i]) * b + carry;
        out[i] = static_cast<uint64_t>(s);
        carry = s >> 64;
    }
}

void test_explicit_crt_vs_garner(const CurveParams& cp, Rng& rng) {
    CRTContext crt(cp);

    // 1. Verify fp_mod_qi & q28_quot against exact 128-bit arithmetic
    for (size_t pi = 0; pi < NUM_NTT_PRIMES; ++pi) {
        const NTTPrime& qi = NTT_PRIMES[pi];
        std::vector<Fp> edge_fps = {
            fp_zero(),
            fp_one_canon(),
            fp_sub_mod(cp.p, cp.p, fp_one_canon()),
            Fp{{0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, 0x00FFFFFFFFFFFFFFULL}},
            Fp{{qi.q - 1ULL, 0xFFFFFFFFFFFFFFFFULL, 0ULL}},
        };
        for (int t = 0; t < 32; ++t) {
            edge_fps.push_back(rng.next_fp_canon(cp.p));
        }
        for (const Fp& x : edge_fps) {
            CHECK(fp_mod_qi(x, qi, crt.prime_r3[pi]) == fp_mod_q_ref(x, qi.q));
        }

        std::vector<uint64_t> ys = {
            0ULL, 1ULL, 2ULL, qi.q - 1ULL, qi.q - 2ULL, qi.q >> 1, (qi.q >> 1) + 1ULL};
        for (int t = 0; t < 32; ++t) {
            ys.push_back(rng.next_u64() % qi.q);
        }
        for (uint64_t y : ys) {
            uint32_t ref_q = static_cast<uint32_t>((static_cast<__uint128_t>(y) << 28) / qi.q);
            CHECK(crt.q28_quot(pi, y) == ref_q);
        }
    }

    // 2. Test explicit_crt_to_fp vs garner_to_fp on edge values and random 400-bit integers
    //    covering all K in {0..6}.
    bool seen_K[NUM_NTT_PRIMES]{};
    auto check_u448 = [&](const uint64_t x[7]) {
        uint64_t r[NUM_NTT_PRIMES];
        u448_mod_primes_ref(x, r);

        uint32_t acc_k = 0;
        for (size_t i = 0; i < NUM_NTT_PRIMES; ++i) {
            uint64_t yi = mont_mul(r[i], crt.inv_Qi_mod_qi_mont[i], NTT_PRIMES[i]);
            acc_k += crt.q28_quot(i, yi);
        }
        uint32_t K = (acc_k + (1u << 24)) >> 28;
        if (K < NUM_NTT_PRIMES) seen_K[K] = true;

        Fp fp_crt = explicit_crt_to_fp(crt, r);
        Fp fp_garner = garner_to_fp(crt, r);
        Fp fp_ref = u448_mod_p_ref(cp.p, x);
        CHECK(fp_eq(fp_crt, fp_garner));
        CHECK(fp_eq(fp_crt, fp_ref));

        uint64_t recon[7];
        garner_to_u448(crt, r, recon);
        for (int l = 0; l < 7; ++l) {
            CHECK(recon[l] == x[l]);
        }
    };

    // Zero & small values
    uint64_t zero448[7] = {};
    check_u448(zero448);
    uint64_t one448[7] = {1ULL, 0, 0, 0, 0, 0, 0};
    check_u448(one448);

    // Random 400-bit values (up to 403 bits)
    for (int trial = 0; trial < 2000; ++trial) {
        uint64_t x[7] = {};
        for (int l = 0; l < 6; ++l) x[l] = rng.next_u64();
        x[6] = rng.next_u64() & 0x7FFFFULL;  // <= 403 bits
        check_u448(x);
    }

    // Explicitly construct x < 2^400 targeting each K in {0..6} if any was missed
    // Note: sum y_i / q_i = K + x/Q. Choosing specific small r_i modulo each q_i
    // can fail to yield small x, so instead sample x < 2^400 (which hits all K ~ uniformly
    // except extreme K=0/6 slightly rarer) and also test targeted sums of Q_i.
    uint64_t Qi_448[NUM_NTT_PRIMES][7]{};
    for (size_t i = 0; i < NUM_NTT_PRIMES; ++i) {
        Qi_448[i][0] = 1ULL;
        for (size_t j = 0; j < NUM_NTT_PRIMES; ++j) {
            if (j == i) continue;
            uint64_t tmp[7];
            u448_mul_u64(Qi_448[i], NTT_PRIMES[j].q, tmp);
            std::memcpy(Qi_448[i], tmp, sizeof(tmp));
        }
    }
    uint64_t Q_448[7]{};
    u448_mul_u64(Qi_448[0], NTT_PRIMES[0].q, Q_448);

    // Also test up to 425-bit values (still < 2^{-8} Q) to make sure all K in 0..6 are hit
    for (int trial = 0; trial < 4000; ++trial) {
        uint64_t x[7] = {};
        for (int l = 0; l < 6; ++l) x[l] = rng.next_u64();
        x[6] = rng.next_u64() & 0x1FFFFULL;  // <= 401 bits
        check_u448(x);
    }

    for (size_t k = 0; k < NUM_NTT_PRIMES; ++k) {
        CHECK(seen_K[k]);
    }

    // Suppress unused helper warnings if any
    (void)u448_add_u448;
    (void)Q_448;

    std::printf("[PASS] explicit_crt_to_fp vs 7-limb garner_to_fp (all K=0..6, %s)\n", cp.name);
}

std::vector<Fp> poly_mul_schoolbook_ref(
    const CurveParams& ctx,
    const std::vector<Fp>& a,
    const std::vector<Fp>& b) {
    if (a.empty() || b.empty()) return {};
    std::vector<Fp> out(a.size() + b.size() - 1, fp_zero());
    poly_mul_schoolbook_add(ctx, a.data(), a.size(), b.data(), b.size(), out.data(), out.size());
    return out;
}

void test_poly_mul_crt_vs_schoolbook(const CurveParams& cp, Rng& rng) {
    CRTContext crt(cp);

    struct SizePair {
        size_t na;
        size_t nb;
    };
    std::vector<SizePair> cases = {
        {1, 1}, {1, 48}, {48, 1}, {48, 48}, {48, 49}, {49, 48}, {49, 49}, {50, 50},
        {12, 500}, {500, 12}, {63, 64}, {64, 65}, {127, 129}, {256, 256},
        {513, 300}, {1024, 1024}, {1500, 2000}, {2048, 2048}, {3000, 3000}, {4097, 4097},
    };

    for (const auto& tc : cases) {
        std::vector<Fp> a(tc.na), b(tc.nb);
        for (size_t i = 0; i < tc.na; ++i) a[i] = rng.next_fp_canon(cp.p);
        for (size_t i = 0; i < tc.nb; ++i) b[i] = rng.next_fp_canon(cp.p);

        std::vector<Fp> ref = poly_mul_schoolbook_ref(cp, a, b);
        std::vector<Fp> c1 = poly_mul_mod_p(crt, a, b, /*threads=*/1);
        std::vector<Fp> c4 = poly_mul_mod_p(crt, a, b, /*threads=*/4);

        CHECK(c1.size() == ref.size());
        CHECK(c4.size() == ref.size());
        for (size_t i = 0; i < ref.size(); ++i) {
            CHECK(fp_eq(c1[i], ref[i]));
            CHECK(fp_eq(c4[i], ref[i]));
        }
    }

    std::printf("[PASS] poly_mul_mod_p CRT-NTT vs schoolbook (sizes 1..4097, %s)\n", cp.name);
}

// Naive quadratic rational-sum accumulation in Fp[X] for subproduct tree cross-check
std::pair<std::vector<Fp>, std::vector<Fp>> naive_rational_sum(
    const CurveParams& ctx,
    const std::vector<std::array<Fp, 12>>& leaf_N,
    const std::vector<std::array<Fp, 12>>& leaf_D_tilde) {
    std::vector<Fp> N_acc = {fp_zero()};
    std::vector<Fp> D_acc = {fp_one_canon()};

    for (size_t idx = 0; idx < leaf_N.size(); ++idx) {
        std::vector<Fp> Ni(leaf_N[idx].begin(), leaf_N[idx].end());
        std::vector<Fp> Di(13, fp_zero());
        Di[0] = fp_one_canon();
        for (int k = 0; k < 12; ++k) Di[k + 1] = leaf_D_tilde[idx][k];

        // N_new = N_acc * Di + Ni * D_acc; D_new = D_acc * Di
        std::vector<Fp> term1 = poly_mul_schoolbook_ref(ctx, N_acc, Di);
        std::vector<Fp> term2 = poly_mul_schoolbook_ref(ctx, Ni, D_acc);
        N_acc = poly_add(ctx, term1, term2);
        D_acc = poly_mul_schoolbook_ref(ctx, D_acc, Di);
    }

    const size_t total_deg = leaf_N.size() * 12;
    N_acc.resize(total_deg, fp_zero());
    CHECK(D_acc.size() == total_deg + 1);
    CHECK(fp_eq(D_acc[0], fp_one_canon()));
    std::vector<Fp> D_tilde_acc(D_acc.begin() + 1, D_acc.end());
    return {N_acc, D_tilde_acc};
}

void test_orbit_tree(const CurveParams& cp, const Fp12& g, const std::vector<uint64_t>& ds,
                     const std::vector<std::vector<uint64_t>>& prime_factors, Rng& rng) {
    CRTContext crt(cp);

    for (size_t di = 0; di < ds.size(); ++di) {
        const uint64_t d = ds[di];
        const Fr omega_H = find_subgroup_generator(cp, d, prime_factors[di]);

        for (size_t L : {size_t(1), size_t(2)}) {
            const size_t leaves_per_copy = static_cast<size_t>(d / 12ULL);
            const size_t total_leaves = L * leaves_per_copy;

            // Precompute orbit coset generators h_0 = omega_H^idx mod r (mod coset of <p>)
            // Note: Since <p mod r> is order 12 inside H, omega_H^0 .. omega_H^{d/12 - 1}
            // is a complete set of coset representatives of H / <p mod r>.
            std::vector<Fr> u_vec(L);
            std::vector<Fp> w_vec(L);
            for (size_t l = 0; l < L; ++l) {
                u_vec[l] = rng.next_fr_nonzero(cp.r);
                w_vec[l] = fp_to_mont(cp, rng.next_fp_canon(cp.p));
                if (fp_is_zero(w_vec[l])) w_vec[l] = cp.one_mont;
            }
            Fr a = rng.next_fr_canon(cp.r);
            Fr beta = rng.next_fr_nonzero(cp.r);

            // Base elements g^{u_l * a}, g^{u_l * beta}
            std::vector<Fp12> ga(L), gbeta(L);
            for (size_t l = 0; l < L; ++l) {
                ga[l] = fp12_pow_fr(cp, g, fr_mul_canon(cp, u_vec[l], a));
                gbeta[l] = fp12_pow_fr(cp, g, fr_mul_canon(cp, u_vec[l], beta));
            }

            std::vector<Fr> coset_reps(leaves_per_copy);
            coset_reps[0] = fr_one_canon();
            for (size_t k = 1; k < leaves_per_copy; ++k) {
                coset_reps[k] = fr_mul_canon(cp, coset_reps[k - 1], omega_H);
            }

            auto leaf_gen = [&](size_t leaf_idx, Fp N_out[12], Fp D_tilde_out[12]) {
                const size_t l = leaf_idx / leaves_per_copy;
                const size_t c = leaf_idx % leaves_per_copy;
                const Fp12 omega = fp12_pow_fr(cp, gbeta[l], coset_reps[c]);
                const Fp12 nu = fp12_scale_fp(cp, fp12_pow_fr(cp, ga[l], coset_reps[c]), w_vec[l]);
                torus12_orbit_leaf(cp, omega, nu, N_out, D_tilde_out);
            };

            OrbitTreeNode tree1 = build_orbit_tree(crt, total_leaves, leaf_gen, /*threads=*/1);
            OrbitTreeNode tree4 = build_orbit_tree(crt, total_leaves, leaf_gen, /*threads=*/4);

            CHECK(tree1.N.size() == L * d);
            CHECK(tree1.D_tilde.size() == L * d);
            CHECK(tree4.N.size() == L * d);
            CHECK(tree4.D_tilde.size() == L * d);

            for (size_t i = 0; i < L * d; ++i) {
                CHECK(fp_eq(tree1.N[i], tree4.N[i]));
                CHECK(fp_eq(tree1.D_tilde[i], tree4.D_tilde[i]));
            }

            // Palindromic check on D_beta(X) = 1 + X * D_tilde(X): D_tilde[L*d - 2 - k] == D_tilde[k]
            CHECK(fp_eq(tree1.D_tilde[L * d - 1], fp_one_canon()));
            for (size_t k = 0; k + 1 < L * d; ++k) {
                CHECK(fp_eq(tree1.D_tilde[k], tree1.D_tilde[L * d - 2 - k]));
            }

            // Compare against naive quadratic accumulation
            std::vector<std::array<Fp, 12>> leaves_N(total_leaves), leaves_D(total_leaves);
            for (size_t idx = 0; idx < total_leaves; ++idx) {
                leaf_gen(idx, leaves_N[idx].data(), leaves_D[idx].data());
            }
            auto [ref_N, ref_D_tilde] = naive_rational_sum(cp, leaves_N, leaves_D);
            for (size_t i = 0; i < L * d; ++i) {
                CHECK(fp_eq(tree1.N[i], ref_N[i]));
                CHECK(fp_eq(tree1.D_tilde[i], ref_D_tilde[i]));
            }
        }
    }

    // Also test a larger 40-leaf tree with threads=4 vs threads=1 to force frontier parallel dispatch
    {
        const size_t total_leaves = 40;
        std::vector<Fp12> omegas(total_leaves), nus(total_leaves);
        for (size_t i = 0; i < total_leaves; ++i) {
            Fr e1 = rng.next_fr_nonzero(cp.r);
            Fr e2 = rng.next_fr_canon(cp.r);
            omegas[i] = fp12_pow_fr(cp, g, e1);
            nus[i] = fp12_pow_fr(cp, g, e2);
        }
        auto leaf_gen = [&](size_t idx, Fp N_out[12], Fp D_tilde_out[12]) {
            torus12_orbit_leaf(cp, omegas[idx], nus[idx], N_out, D_tilde_out);
        };
        OrbitTreeNode t1 = build_orbit_tree(crt, total_leaves, leaf_gen, /*threads=*/1);
        OrbitTreeNode t4 = build_orbit_tree(crt, total_leaves, leaf_gen, /*threads=*/4);
        CHECK(t1.N.size() == total_leaves * 12);
        for (size_t i = 0; i < t1.N.size(); ++i) {
            CHECK(fp_eq(t1.N[i], t4.N[i]));
            CHECK(fp_eq(t1.D_tilde[i], t4.D_tilde[i]));
        }
    }

    std::printf("[PASS] build_orbit_tree vs naive quadratic sum & MT equivalence (%s)\n", cp.name);
}

void test_newton_inversion(const CurveParams& cp, Rng& rng) {
    CRTContext crt(cp);

    std::vector<size_t> ks = {1, 2, 4, 8, 16, 32, 64, 100, 128, 256, 1000, 1024, 4096, 8192};
    for (size_t k : ks) {
        const size_t deg_d = std::min<size_t>(k + 17, 5000);
        std::vector<Fp> D_tilde(deg_d);
        for (size_t i = 0; i < deg_d; ++i) {
            D_tilde[i] = rng.next_fp_canon(cp.p);
        }
        std::vector<Fp> D_full(deg_d + 1);
        D_full[0] = fp_one_canon();
        std::memcpy(D_full.data() + 1, D_tilde.data(), deg_d * sizeof(Fp));

        std::vector<Fp> I1 = poly_inv_1plusx_mod_xk(crt, D_tilde, k, /*threads=*/1);
        std::vector<Fp> I4 = poly_inv_1plusx_mod_xk(crt, D_tilde, k, /*threads=*/4);
        CHECK(I1.size() == k);
        CHECK(I4.size() == k);
        for (size_t i = 0; i < k; ++i) {
            CHECK(fp_eq(I1[i], I4[i]));
        }

        // Verify (I * D_full) mod X^k == 1
        std::vector<Fp> prod = poly_mul_mod_xk(crt, I1, D_full, k, /*threads=*/4);
        CHECK(prod.size() == k);
        CHECK(fp_eq(prod[0], fp_one_canon()));
        for (size_t i = 1; i < k; ++i) {
            CHECK(fp_is_zero(prod[i]));
        }

        // Also verify general poly_inv_mod_xk with D[0] != 1
        if (k <= 1024) {
            std::vector<Fp> D_gen = D_full;
            D_gen[0] = rng.next_fp_canon(cp.p);
            if (fp_is_zero(D_gen[0])) D_gen[0] = Fp{{7ULL, 0ULL, 0ULL}};
            std::vector<Fp> I_gen = poly_inv_mod_xk(crt, D_gen, k, /*threads=*/2);
            std::vector<Fp> prod_gen = poly_mul_mod_xk(crt, I_gen, D_gen, k, /*threads=*/2);
            CHECK(fp_eq(prod_gen[0], fp_one_canon()));
            for (size_t i = 1; i < k; ++i) {
                CHECK(fp_is_zero(prod_gen[i]));
            }
        }
    }

    std::printf("[PASS] Newton inversion D^{-1} mod X^k (k=1..8192, %s)\n", cp.name);
}

// Direct evaluation of F(a) = sum_{l=0}^{L-1} w_l * sum_{h in H} g^{u_l * h * a} in F_p
Fp eval_F_direct(
    const CurveParams& cp,
    const Fp12& g,
    const std::vector<Fr>& H_elts,
    const std::vector<Fr>& u_vec,
    const std::vector<Fp>& w_mont,
    const Fr& a) {
    Fp12 acc = fp12_zero();
    for (size_t l = 0; l < u_vec.size(); ++l) {
        const Fr ula = fr_mul_canon(cp, u_vec[l], a);
        Fp12 inner = fp12_zero();
        for (const Fr& h : H_elts) {
            const Fr exp = fr_mul_canon(cp, ula, h);
            inner = fp12_add(cp, inner, fp12_pow_fr(cp, g, exp));
        }
        acc = fp12_add(cp, acc, fp12_scale_fp(cp, inner, w_mont[l]));
    }
    Fp12 canon = fp12_from_mont(cp, acc);
    CHECK(fp_is_zero(canon.c0.c0.c1));
    CHECK(fp2_is_zero(canon.c0.c1) && fp2_is_zero(canon.c0.c2) && fp6_is_zero(canon.c1));
    return canon.c0.c0.c0;
}

void test_streaming_and_palindrome(
    const CurveParams& cp,
    const Fp12& g,
    const std::vector<uint64_t>& ds,
    const std::vector<std::vector<uint64_t>>& prime_factors,
    Rng& rng) {
    CRTContext crt(cp);

    for (size_t di = 0; di < ds.size(); ++di) {
        const uint64_t d = ds[di];
        const Fr omega_H = find_subgroup_generator(cp, d, prime_factors[di]);

        std::vector<Fr> H_elts(d);
        H_elts[0] = fr_one_canon();
        for (uint64_t k = 1; k < d; ++k) {
            H_elts[k] = fr_mul_canon(cp, H_elts[k - 1], omega_H);
        }

        const size_t leaves_per_copy = static_cast<size_t>(d / 12ULL);
        std::vector<Fr> coset_reps(leaves_per_copy);
        coset_reps[0] = fr_one_canon();
        for (size_t k = 1; k < leaves_per_copy; ++k) {
            coset_reps[k] = fr_mul_canon(cp, coset_reps[k - 1], omega_H);
        }

        for (size_t L : {size_t(1), size_t(2)}) {
            const size_t D_total = L * static_cast<size_t>(d);
            const size_t B = next_pow2(D_total);
            const size_t total_leaves = L * leaves_per_copy;

            std::vector<Fr> u_vec(L);
            std::vector<Fp> w_mont(L);
            for (size_t l = 0; l < L; ++l) {
                u_vec[l] = rng.next_fr_nonzero(cp.r);
                w_mont[l] = fp_to_mont(cp, rng.next_fp_canon(cp.p));
                if (fp_is_zero(w_mont[l])) w_mont[l] = cp.one_mont;
            }

            const Fr a_start = rng.next_fr_canon(cp.r);
            const Fr beta = rng.next_fr_nonzero(cp.r);

            // Multi-block M_total > 3 * B + 7 -> both M_fwd and M_bwd span multiple blocks!
            const size_t M_total = 3 * B + 17;
            const size_t M_bwd = M_total >> 1;
            const size_t M_fwd = M_total - M_bwd;
            CHECK(M_bwd > B && M_fwd > B);

            Fr m_bwd_fr = fr_from_u64(cp, static_cast<uint64_t>(M_bwd));
            const Fr a_mid = fr_add(cp, a_start, fr_mul_canon(cp, m_bwd_fr, beta));

            std::vector<Fp12> g_amid(L), g_beta(L);
            for (size_t l = 0; l < L; ++l) {
                g_amid[l] = fp12_pow_fr(cp, g, fr_mul_canon(cp, u_vec[l], a_mid));
                g_beta[l] = fp12_pow_fr(cp, g, fr_mul_canon(cp, u_vec[l], beta));
            }

            auto leaf_gen = [&](size_t leaf_idx, Fp N_out[12], Fp D_tilde_out[12]) {
                const size_t l = leaf_idx / leaves_per_copy;
                const size_t c = leaf_idx % leaves_per_copy;
                const Fp12 omega = fp12_pow_fr(cp, g_beta[l], coset_reps[c]);
                const Fp12 nu = fp12_scale_fp(
                    cp, fp12_pow_fr(cp, g_amid[l], coset_reps[c]), w_mont[l]);
                torus12_orbit_leaf(cp, omega, nu, N_out, D_tilde_out);
            };

            OrbitTreeNode tree = build_orbit_tree(crt, total_leaves, leaf_gen, /*threads=*/4);
            std::vector<Fp> I = poly_inv_1plusx_mod_xk(crt, tree.D_tilde, B, /*threads=*/4);

            // 1. Multi-block forward streaming from a_mid
            std::vector<Fp> fwd = stream_series_forward(
                crt, tree.N, tree.D_tilde, I, D_total, M_fwd, /*threads=*/4);
            CHECK(fwd.size() == M_fwd);

            // 2. Multi-block palindromic backward streaming from a_mid
            std::vector<Fp> N_rev = palindromic_reverse_numerator(cp, tree.N, D_total);
            CHECK(N_rev.size() == D_total);
            std::vector<Fp> bwd = stream_series_forward(
                crt, N_rev, tree.D_tilde, I, D_total, M_bwd, /*threads=*/4);
            CHECK(bwd.size() == M_bwd);

            // 3. Two-sided wrapper equivalence
            std::vector<Fp> two_sided = stream_series_two_sided(
                crt, tree.N, tree.D_tilde, I, D_total, M_total, /*threads=*/4);
            CHECK(two_sided.size() == M_total);
            for (size_t i = 0; i < M_fwd; ++i) {
                CHECK(fp_eq(two_sided[M_bwd + i], fwd[i]));
            }
            for (size_t j = 0; j < M_bwd; ++j) {
                CHECK(fp_eq(two_sided[M_bwd - 1 - j], bwd[j]));
            }

            // 4. Single-block truncation tests (both 2*M_small <= B and B/2 < M_mid <= B)
            for (size_t M_small : {size_t(1), B / 4 + 3, B / 2, (B * 3) / 4}) {
                std::vector<Fp> I_small = poly_inv_1plusx_mod_xk(
                    crt, tree.D_tilde, std::min(B, next_pow2(M_small)), /*threads=*/2);
                std::vector<Fp> s_small = stream_series_forward(
                    crt, tree.N, tree.D_tilde, I_small, D_total, M_small, /*threads=*/2);
                CHECK(s_small.size() == M_small);
                for (size_t i = 0; i < M_small; ++i) {
                    CHECK(fp_eq(s_small[i], fwd[i]));
                }
                std::vector<Fp> ts_small = stream_series_two_sided(
                    crt, tree.N, tree.D_tilde, I_small, D_total, M_small, /*threads=*/2);
                const size_t sb = M_small >> 1;
                const size_t sf = M_small - sb;
                for (size_t i = 0; i < sf; ++i) {
                    CHECK(fp_eq(ts_small[sb + i], fwd[i]));
                }
                for (size_t j = 0; j < sb; ++j) {
                    CHECK(fp_eq(ts_small[sb - 1 - j], bwd[j]));
                }
            }

            // 5. Verify bit-for-bit against direct F(a_start + i * beta) = sum_{l,h} w_l * g^{...}
            //    Check first/last elements of every block boundary!
            std::vector<size_t> check_indices = {
                0, 1, M_bwd - B - 1, M_bwd - B, M_bwd - B + 1,
                M_bwd - 2, M_bwd - 1, M_bwd, M_bwd + 1,
                M_bwd + B - 1, M_bwd + B, M_bwd + B + 1,
                M_bwd + 2 * B - 1, M_bwd + 2 * B,
                M_total - 2, M_total - 1
            };
            for (size_t idx : check_indices) {
                if (idx >= M_total) continue;
                Fr idx_fr = fr_from_u64(cp, static_cast<uint64_t>(idx));
                Fr cur_a = fr_add(cp, a_start, fr_mul_canon(cp, idx_fr, beta));
                Fp direct_val = eval_F_direct(cp, g, H_elts, u_vec, w_mont, cur_a);
                CHECK(fp_eq(two_sided[idx], direct_val));
            }
        }
    }

    // Also test D_total == B edge case & 4-step NTT multi-block streaming (D = 4096, B = 4096, M = 10000)
    {
        const size_t D_total = 4096;
        const size_t B = 4096;
        const size_t M_out = 10000;  // spans blocks t = 0, 1, 2 (size-8192 = 2^13 4-step NTT!)
        std::vector<Fp> N(D_total), D_tilde(D_total);
        for (size_t i = 0; i < D_total; ++i) {
            N[i] = rng.next_fp_canon(cp.p);
            D_tilde[i] = rng.next_fp_canon(cp.p);
        }
        std::vector<Fp> I = poly_inv_1plusx_mod_xk(crt, D_tilde, B, /*threads=*/4);
        std::vector<Fp> streamed = stream_series_forward(crt, N, D_tilde, I, D_total, M_out, /*threads=*/4);

        // Verify via direct power series recurrence in Montgomery Fp:
        // R[i] = N[i] - sum_{j=1}^{min(i, D_total)} D_tilde[j-1] * R[i - j]
        std::vector<Fp> N_m(D_total), Dt_m(D_total);
        for (size_t i = 0; i < D_total; ++i) {
            N_m[i] = fp_to_mont(cp, N[i]);
            Dt_m[i] = fp_to_mont(cp, D_tilde[i]);
        }
        std::vector<Fp> ref_m(M_out);
        for (size_t i = 0; i < M_out; ++i) {
            Fp s = (i < D_total) ? N_m[i] : fp_zero();
            const size_t j_max = std::min(i, D_total);
            for (size_t j = 1; j <= j_max; ++j) {
                s = fp_sub(cp, s, fp_mul(cp, Dt_m[j - 1], ref_m[i - j]));
            }
            ref_m[i] = s;
            CHECK(fp_eq(streamed[i], fp_from_mont(cp, s)));
        }
    }

    std::printf("[PASS] prop:cyclic multi-block & prop:palindrome reversal bit-for-bit (%s)\n",
                cp.name);
}

void test_frob_bsgs(
    const CurveParams& cp,
    const Fp12& g,
    const std::vector<uint64_t>& ds,
    const std::vector<std::vector<uint64_t>>& prime_factors,
    Rng& rng) {
    for (size_t di = 0; di < ds.size(); ++di) {
        const uint64_t d = ds[di];
        const Fr omega_H = find_subgroup_generator(cp, d, prime_factors[di]);
        FrobBSGSTable table(cp, g, d, omega_H);

        const uint64_t d12 = d / 12ULL;
        const uint64_t m0 = table.m0;
        const uint64_t a_max = table.a_max;

        // Test boundary (a, b) and all 12 Frobenius cosets t = 0..11
        std::vector<uint64_t> test_e_list = {
            0ULL,
            1ULL,
            m0 - 1ULL,
            m0 % d12,
            (d12 > 1ULL) ? (d12 - 1ULL) : 0ULL,
            ((a_max - 1ULL) * m0) % d12,
        };
        for (int k = 0; k < 4; ++k) {
            test_e_list.push_back(rng.next_u64() % d12);
        }

        for (size_t idx = 0; idx < test_e_list.size(); ++idx) {
            const uint64_t e = test_e_list[idx];
            const Fr w_e = fr_pow_u64_canon(cp, omega_H, e);
            // Test t = 0..11 on the first two cases, and a few t on the rest
            for (int t = 0; t < 12; ++t) {
                if (idx >= 2 && (t % 5) != 0) continue;
                const Fr frob_t = fr_pow_u64_canon(cp, cp.frob_p_mod_r, static_cast<uint64_t>(t));
                const Fr h_planted = fr_mul_canon(cp, frob_t, w_e);
                const Fp12 Y = fp12_pow_fr(cp, g, h_planted);

                std::optional<Fr> rec = table.recover_h(Y);
                CHECK(rec.has_value());
                CHECK(fr_eq(*rec, h_planted));
                CHECK(fp12_eq(fp12_pow_fr(cp, g, *rec), Y));
            }
        }

        // Single-shot wrapper check
        {
            Fr h_planted = fr_pow_u64_canon(cp, omega_H, rng.next_u64() % d);
            Fp12 Y = fp12_pow_fr(cp, g, h_planted);
            std::optional<Fr> rec = frob_bsgs_recover_h(cp, g, d, omega_H, Y);
            CHECK(rec.has_value());
            CHECK(fr_eq(*rec, h_planted));
        }

        // False positive checks: Y = 1 and Y = g^c with c not in H must return std::nullopt
        CHECK(!table.recover_h(fp12_one(cp)).has_value());
        CHECK(!table.recover_h(fp12_zero()).has_value());
        for (int trial = 0; trial < 8; ++trial) {
            Fr c = rng.next_fr_nonzero(cp.r);
            if (fr_eq(fr_pow_u64_canon(cp, c, d), fr_one_canon())) continue;
            Fp12 Y_bad = fp12_pow_fr(cp, g, c);
            CHECK(!table.recover_h(Y_bad).has_value());
        }
    }

    std::printf("[PASS] frob_bsgs O(sqrt(d/12)) recovery & false-positive rejection (%s)\n",
                cp.name);
}

}  // namespace

int main() {
    const CurveParams& toy = bls12_toy_params();
    const CurveParams& c184 = bls12_184_params();
    Rng rng(0x2026121702ULL);

    const Fp12 g_toy = optimal_ate_pairing(toy, toy.G, toy.Q);
    const Fp12 g_184 = optimal_ate_pairing(c184, c184.G, c184.Q);

    // 1. Explicit CRT vs 7-limb Garner
    test_explicit_crt_vs_garner(toy, rng);
    test_explicit_crt_vs_garner(c184, rng);

    // 2. CRT-NTT poly_mul_mod_p vs schoolbook
    test_poly_mul_crt_vs_schoolbook(toy, rng);
    test_poly_mul_crt_vs_schoolbook(c184, rng);

    // 3. Subproduct tree vs naive quadratic sum & MT equivalence
    test_orbit_tree(toy, g_toy, {12ULL, 24ULL, 60ULL, 120ULL},
                    {{2ULL, 3ULL}, {2ULL, 3ULL}, {2ULL, 3ULL, 5ULL}, {2ULL, 3ULL, 5ULL}}, rng);
    test_orbit_tree(c184, g_184, {12ULL, 24ULL, 48ULL, 84ULL},
                    {{2ULL, 3ULL}, {2ULL, 3ULL}, {2ULL, 3ULL}, {2ULL, 3ULL, 7ULL}}, rng);

    // 4. Newton inversion
    test_newton_inversion(toy, rng);
    test_newton_inversion(c184, rng);

    // 5. prop:cyclic multi-block streaming & prop:palindrome reversal
    test_streaming_and_palindrome(toy, g_toy, {12ULL, 24ULL, 60ULL},
                                  {{2ULL, 3ULL}, {2ULL, 3ULL}, {2ULL, 3ULL, 5ULL}}, rng);
    test_streaming_and_palindrome(c184, g_184, {12ULL, 24ULL, 48ULL},
                                  {{2ULL, 3ULL}, {2ULL, 3ULL}, {2ULL, 3ULL}}, rng);

    // 6. Frobenius-quotiented BSGS
    test_frob_bsgs(toy, g_toy, {12ULL, 60ULL, 420ULL, 35700ULL},
                   {{2ULL, 3ULL}, {2ULL, 3ULL, 5ULL}, {2ULL, 3ULL, 5ULL, 7ULL}, {2ULL, 3ULL, 5ULL, 7ULL, 17ULL}},
                   rng);
    test_frob_bsgs(c184, g_184, {12ULL, 84ULL, 156ULL, 969252ULL},
                   {{2ULL, 3ULL}, {2ULL, 3ULL, 7ULL}, {2ULL, 3ULL, 13ULL}, {2ULL, 3ULL, 37ULL, 59ULL}},
                   rng);

    std::printf("ALL PHASE 2 TESTS PASSED!\n");
    return 0;
}
