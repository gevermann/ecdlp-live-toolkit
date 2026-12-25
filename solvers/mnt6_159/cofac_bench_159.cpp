// Clean-room MIT C++20/GMP exact K_{3,7} + pure Phi_8 (Z^4 + 1) norm evaluator,
// fast trial-div + P-1 + Brent Pollard-Rho cofactorizer, and 6D special-Q rel/s benchmark
// for MNT6-159 SexTNFS (optional -DUSE_CUDA links sieve6d_sq_159.o).
//
// Build (CPU):
//   c++ -O3 -std=c++20 -pthread -Wall -Wextra -I/opt/homebrew/include
//       cofac_bench_159.cpp -L/opt/homebrew/lib -lgmp -o cofac_bench_159
// Build (CUDA + GMP):
//   nvcc -O3 -std=c++17 -arch=sm_120 -Xcompiler "-Wall -Wextra -fPIC" -c sieve6d_sq_159.cu -o sieve6d_sq_159.o
//   c++ -O3 -std=c++20 -pthread -DUSE_CUDA cofac_bench_159.cpp sieve6d_sq_159.o
//       -lgmp -L/usr/local/cuda/lib64 -lcudart -o cofac_bench_159_gpu
#include "mnt6_159_bucket6d.h"
#include "mnt6_159_sieve6d.h"

#include <gmp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef USE_CUDA
extern "C" int mnt6_159_cuda_sieve6d_sq_available(void);
extern "C" int mnt6_159_cuda_sieve6d_sq(
    const int64_t V_flat[36],
    const mnt6_159::ProjIdeal6D_159* pg, int n_pg,
    const mnt6_159::ProjIdeal6D_159* pf, int n_pf,
    const mnt6_159::Slice4_159* slices, int n_slices,
    int H0, int H1,
    int thresh_g, int thresh_f,
    int max_out, int64_t* out_ab
);
extern "C" int mnt6_159_cuda_bucket6d_available(void);
extern "C" int mnt6_159_cuda_bucket6d_sq(
    const int64_t V_flat[36],
    const mnt6_159::ProjIdeal6D_159* pg, int n_pg,
    const mnt6_159::ProjIdeal6D_159* pf, int n_pf,
    const mnt6_159::Slice4_159* slices, int n_slices,
    int H0, int H1,
    int thresh_g, int thresh_f,
    int max_out, int64_t* out_ab
);
#endif

namespace {

using namespace mnt6_159;

static constexpr const char* M_PARAM_DEC = "791108591334256624791346"; // 80-bit M = 2|x|

// RAII wrapper for mpz_t
struct Mpz {
    mpz_t v;
    Mpz() { mpz_init(v); }
    explicit Mpz(int64_t x) {
        mpz_init(v);
        set_i64(x);
    }
    Mpz(const Mpz& o) { mpz_init_set(v, o.v); }
    Mpz& operator=(const Mpz& o) {
        if (this != &o) mpz_set(v, o.v);
        return *this;
    }
    Mpz(Mpz&& o) noexcept {
        mpz_init(v);
        mpz_swap(v, o.v);
    }
    Mpz& operator=(Mpz&& o) noexcept {
        if (this != &o) mpz_swap(v, o.v);
        return *this;
    }
    ~Mpz() { mpz_clear(v); }

    void set_i64(int64_t x) {
        if (x >= 0) {
            mpz_import(v, 1, -1, sizeof(uint64_t), 0, 0, &x);
        } else {
            uint64_t mag = 0ULL - static_cast<uint64_t>(x);
            mpz_import(v, 1, -1, sizeof(uint64_t), 0, 0, &mag);
            mpz_neg(v, v);
        }
    }
};

struct K3z {
    Mpz c0, c1, c2;
};

// Exact multiplication in K_3 = Q[w]/(w^3 + w^2 - 2w - 1):
//   w^3 = 1 + 2w - w^2
//   w^4 = -1 - w + 3w^2
static void k3_mul_mpz(const K3z& a, const K3z& b, K3z& out,
                       mpz_t p0, mpz_t p1, mpz_t p2, mpz_t p3, mpz_t p4, mpz_t t) {
    mpz_mul(p0, a.c0.v, b.c0.v);
    mpz_mul(p1, a.c0.v, b.c1.v); mpz_addmul(p1, a.c1.v, b.c0.v);
    mpz_mul(p2, a.c0.v, b.c2.v); mpz_addmul(p2, a.c1.v, b.c1.v); mpz_addmul(p2, a.c2.v, b.c0.v);
    mpz_mul(p3, a.c1.v, b.c2.v); mpz_addmul(p3, a.c2.v, b.c1.v);
    mpz_mul(p4, a.c2.v, b.c2.v);

    // c0 = p0 + p3 - p4
    mpz_add(t, p0, p3); mpz_sub(out.c0.v, t, p4);
    // c1 = p1 + 2*p3 - p4
    mpz_mul_2exp(t, p3, 1); mpz_add(t, p1, t); mpz_sub(out.c1.v, t, p4);
    // c2 = p2 - p3 + 3*p4
    mpz_sub(t, p2, p3); mpz_addmul_ui(t, p4, 3); mpz_set(out.c2.v, t);
}

// Exact |N_{K_3/Q}(x)| = |det(M_x)| matching mnt6_159_sieve6d.h k3_norm_abs_d
static void k3_norm_abs_mpz(const K3z& x, mpz_t out,
                            mpz_t m01, mpz_t m02, mpz_t m11, mpz_t m12, mpz_t m21, mpz_t m22,
                            mpz_t t0, mpz_t t1, mpz_t t2) {
    // M_x columns: [x, w*x, w^2*x]:
    //   row 0: [c0,  c2,       c1 - c2]
    //   row 1: [c1,  c0 + 2c2, 2c1 - c2]
    //   row 2: [c2,  c1 - c2,  c0 - c1 + 3c2]
    mpz_set(m01, x.c2.v);
    mpz_sub(m02, x.c1.v, x.c2.v);
    mpz_mul_2exp(t0, x.c2.v, 1); mpz_add(m11, x.c0.v, t0);
    mpz_mul_2exp(t0, x.c1.v, 1); mpz_sub(m12, t0, x.c2.v);
    mpz_set(m21, m02);
    mpz_sub(t0, x.c0.v, x.c1.v); mpz_addmul_ui(t0, x.c2.v, 3); mpz_set(m22, t0);

    // det = c0*(m11*m22 - m12*m21) - m01*(c1*m22 - m12*c2) + m02*(c1*m21 - m11*c2)
    mpz_mul(t0, m11, m22); mpz_submul(t0, m12, m21); mpz_mul(out, x.c0.v, t0);
    mpz_mul(t1, x.c1.v, m22); mpz_submul(t1, m12, x.c2.v); mpz_submul(out, m01, t1);
    mpz_mul(t2, x.c1.v, m21); mpz_submul(t2, m11, x.c2.v); mpz_addmul(out, m02, t2);
    mpz_abs(out, out);
}

struct NormScratch {
    mpz_t m_param, p0, p1, p2, p3, p4, t;
    mpz_t m01, m02, m11, m12, m21, m22, t0, t1, t2;
    K3z a, b, a2, b2, g, u2, v2, f;
    NormScratch() {
        mpz_init_set_str(m_param, M_PARAM_DEC, 10);
        mpz_inits(p0, p1, p2, p3, p4, t, m01, m02, m11, m12, m21, m22, t0, t1, t2, nullptr);
    }
    NormScratch(const NormScratch&) = delete;
    NormScratch& operator=(const NormScratch&) = delete;
    NormScratch(NormScratch&&) = delete;
    NormScratch& operator=(NormScratch&&) = delete;
    ~NormScratch() {
        mpz_clears(m_param, p0, p1, p2, p3, p4, t, m01, m02, m11, m12, m21, m22, t0, t1, t2, nullptr);
    }
};

static void eval_norms_mpz(const int64_t ab[6], mpz_t ng_out, mpz_t nf_out, NormScratch& s) {
    s.a.c0.set_i64(ab[0]); s.a.c1.set_i64(ab[1]); s.a.c2.set_i64(ab[2]);
    s.b.c0.set_i64(ab[3]); s.b.c1.set_i64(ab[4]); s.b.c2.set_i64(ab[5]);

    k3_mul_mpz(s.a, s.a, s.a2, s.p0, s.p1, s.p2, s.p3, s.p4, s.t);
    k3_mul_mpz(s.b, s.b, s.b2, s.p0, s.p1, s.p2, s.p3, s.p4, s.t);

    // g = a^2 - M * b^2
    mpz_set(s.g.c0.v, s.a2.c0.v); mpz_submul(s.g.c0.v, s.m_param, s.b2.c0.v);
    mpz_set(s.g.c1.v, s.a2.c1.v); mpz_submul(s.g.c1.v, s.m_param, s.b2.c1.v);
    mpz_set(s.g.c2.v, s.a2.c2.v); mpz_submul(s.g.c2.v, s.m_param, s.b2.c2.v);
    k3_norm_abs_mpz(s.g, ng_out, s.m01, s.m02, s.m11, s.m12, s.m21, s.m22, s.t0, s.t1, s.t2);

    // Pure Phi_8: f = (a^2)^2 + (b^2)^2
    k3_mul_mpz(s.a2, s.a2, s.u2, s.p0, s.p1, s.p2, s.p3, s.p4, s.t);
    k3_mul_mpz(s.b2, s.b2, s.v2, s.p0, s.p1, s.p2, s.p3, s.p4, s.t);
    mpz_add(s.f.c0.v, s.u2.c0.v, s.v2.c0.v);
    mpz_add(s.f.c1.v, s.u2.c1.v, s.v2.c1.v);
    mpz_add(s.f.c2.v, s.u2.c2.v, s.v2.c2.v);
    k3_norm_abs_mpz(s.f, nf_out, s.m01, s.m02, s.m11, s.m12, s.m21, s.m22, s.t0, s.t1, s.t2);
}

// ---------------- Prime sieve + fast GMP cofactorizer (TD + P-1 + Brent Rho) ----------------
static std::vector<uint32_t> sieve_primes(uint32_t lim) {
    if (lim < 2u) return {};
    if (lim == std::numeric_limits<uint32_t>::max()) {
        throw std::invalid_argument("sieve_primes limit must be < UINT32_MAX");
    }
    std::vector<uint8_t> is_comp(lim + 1u, 0u);
    std::vector<uint32_t> out;
    for (uint32_t p = 2u; p <= lim; ++p) {
        if (is_comp[p]) continue;
        out.push_back(p);
        if (static_cast<uint64_t>(p) * p <= lim) {
            for (uint32_t q = p * p; q <= lim; q += p) is_comp[q] = 1u;
        }
    }
    return out;
}

static bool pollard_pm1_split(const mpz_t n, mpz_t fac, uint32_t B1 = 400u) {
    mpz_t a, g;
    mpz_init_set_ui(a, 2u);
    mpz_init(g);
    uint32_t primes_small[] = {
        2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,
        101,103,107,109,113,127,131,137,139,149,151,157,163,167,173,179,181,191,193,197,199,
        211,223,227,229,233,239,241,251,257,263,269,271,277,281,283,293,307,311,313,317,331,337,
        347,349,353,359,367,373,379,383,389,397
    };
    for (uint32_t p : primes_small) {
        if (p > B1) break;
        uint64_t pk = p;
        while (pk * p <= B1) pk *= p;
        mpz_powm_ui(a, a, static_cast<unsigned long>(pk), n);
    }
    mpz_sub_ui(a, a, 1u);
    mpz_gcd(g, a, n);
    bool ok = (mpz_cmp_ui(g, 1u) > 0 && mpz_cmp(g, n) < 0);
    if (ok) mpz_set(fac, g);
    mpz_clears(a, g, nullptr);
    return ok;
}

static bool brent_rho_split(const mpz_t n, mpz_t fac, uint32_t max_steps) {
    mpz_t y, c, x, ys, q, d, diff;
    mpz_inits(y, c, x, ys, q, d, diff, nullptr);
    bool found = false;
    for (uint32_t attempt = 0u; attempt < 3u && !found; ++attempt) {
        mpz_set_ui(y, 2u + attempt);
        mpz_set_ui(c, 1u + attempt);
        mpz_set_ui(q, 1u);
        mpz_set_ui(d, 1u);
        uint32_t r = 1u;
        uint32_t steps = 0u;
        const uint32_t m = 64u;
        while (mpz_cmp_ui(d, 1u) == 0 && steps < max_steps) {
            mpz_set(x, y);
            for (uint32_t i = 0u; i < r && steps < max_steps; ++i, ++steps) {
                mpz_mul(y, y, y); mpz_add(y, y, c); mpz_mod(y, y, n);
            }
            uint32_t k = 0u;
            while (k < r && mpz_cmp_ui(d, 1u) == 0 && steps < max_steps) {
                mpz_set(ys, y);
                const uint32_t lim = std::min(m, r - k);
                for (uint32_t i = 0u; i < lim; ++i, ++steps) {
                    mpz_mul(y, y, y); mpz_add(y, y, c); mpz_mod(y, y, n);
                    mpz_sub(diff, x, y); mpz_abs(diff, diff);
                    mpz_mul(q, q, diff); mpz_mod(q, q, n);
                }
                mpz_gcd(d, q, n);
                k += m;
            }
            r <<= 1;
        }
        if (mpz_cmp(d, n) == 0) {
            mpz_set_ui(d, 1u);
            uint32_t bt = 0u;
            while (mpz_cmp_ui(d, 1u) == 0 && bt < 2048u) {
                mpz_mul(ys, ys, ys); mpz_add(ys, ys, c); mpz_mod(ys, ys, n);
                mpz_sub(diff, x, ys); mpz_abs(diff, diff);
                mpz_gcd(d, diff, n);
                ++bt;
            }
        }
        if (mpz_cmp_ui(d, 1u) > 0 && mpz_cmp(d, n) < 0) {
            mpz_set(fac, d);
            found = true;
        }
    }
    mpz_clears(y, c, x, ys, q, d, diff, nullptr);
    return found;
}

static bool cofac_recursive(mpz_t n, uint64_t lpb_lim, int max_lp, int& used_lp, uint32_t rho_steps) {
    if (mpz_cmp_ui(n, 1u) == 0) return true;
    if (mpz_cmp_ui(n, 0u) == 0) return false;
    if (mpz_probab_prime_p(n, 10) > 0) {
        if (mpz_fits_ulong_p(n) && mpz_get_ui(n) <= lpb_lim) {
            ++used_lp;
            return used_lp <= max_lp;
        }
        return false;
    }
    if (used_lp >= max_lp) return false;
    // Quick bit bound: remaining factors must fit in (max_lp - used_lp) * log2(lpb_lim)
    const size_t bits = mpz_sizeinbase(n, 2);
    const int rem_lp = max_lp - used_lp;
    const size_t lpb_bits = static_cast<size_t>(std::ceil(std::log2(static_cast<double>(lpb_lim) + 1.0)));
    if (bits > static_cast<size_t>(rem_lp) * lpb_bits + 1u) return false;

    mpz_t fac, other;
    mpz_inits(fac, other, nullptr);
    bool split = pollard_pm1_split(n, fac) || brent_rho_split(n, fac, rho_steps);
    bool ok = false;
    if (split) {
        mpz_divexact(other, n, fac);
        if (cofac_recursive(fac, lpb_lim, max_lp, used_lp, rho_steps) &&
            cofac_recursive(other, lpb_lim, max_lp, used_lp, rho_steps)) {
            ok = true;
        }
    }
    mpz_clears(fac, other, nullptr);
    return ok;
}

static bool check_lpb_smooth(const mpz_t val_in, const std::vector<uint32_t>& td_primes,
                             uint64_t lpb_lim, int max_lp, uint32_t rho_steps,
                             uint32_t max_cofac_bits = 128u) {
    if (mpz_cmp_ui(val_in, 0u) == 0) return false;
    mpz_t n;
    mpz_init_set(n, val_in);
    mpz_abs(n, n);
    // Strip powers of 2
    const mp_bitcnt_t tw = mpz_scan1(n, 0);
    if (tw > 0) mpz_fdiv_q_2exp(n, n, tw);
    for (size_t i = 1u; i < td_primes.size(); ++i) {
        const unsigned long p = td_primes[i];
        if (mpz_cmp_ui(n, 1u) == 0) break;
        while (mpz_divisible_ui_p(n, p)) mpz_divexact_ui(n, n, p);
    }
    bool ok = false;
    if (mpz_cmp_ui(n, 1u) == 0) {
        ok = true;
    } else if (mpz_sizeinbase(n, 2) <= max_cofac_bits) {
        int used_lp = 0;
        ok = cofac_recursive(n, lpb_lim, max_lp, used_lp, rho_steps);
    }
    mpz_clear(n);
    return ok;
}

// ---------------- Lightweight 6x6 LLL for real special-Q lattice setup (with iter cap & overflow guard) ----------------
static bool lll_reduce_6x6(int64_t V[36]) {
    __int128 W[6][6];
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) W[i][j] = static_cast<__int128>(V[i * 6 + j]);

    double bs[6][6], mu[6][6], B[6];
    auto gs = [&]() {
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) bs[i][j] = static_cast<double>(W[i][j]);
            for (int k = 0; k < i; ++k) {
                double dot = 0.0;
                for (int j = 0; j < 6; ++j) dot += bs[i][j] * bs[k][j];
                mu[i][k] = (B[k] > 1e-30 && std::isfinite(dot)) ? (dot / B[k]) : 0.0;
                if (!std::isfinite(mu[i][k])) mu[i][k] = 0.0;
                for (int j = 0; j < 6; ++j) bs[i][j] -= mu[i][k] * bs[k][j];
            }
            B[i] = 0.0;
            for (int j = 0; j < 6; ++j) B[i] += bs[i][j] * bs[i][j];
        }
    };
    gs();
    int k = 1, iter = 0;
    constexpr int MAX_LLL_ITER = 2048;
    while (k < 6 && iter++ < MAX_LLL_ITER) {
        for (int j = k - 1; j >= 0; --j) {
            const double mkj = mu[k][j];
            if (std::isfinite(mkj) && std::fabs(mkj) > 0.500001 && std::fabs(mkj) < 1e15) {
                const __int128 q = static_cast<__int128>(std::llround(mkj));
                if (q != 0) {
                    bool fits = true;
                    __int128 row[6];
                    for (int m = 0; m < 6; ++m) {
                        __int128 prod = 0;
                        if (__builtin_mul_overflow(q, W[j][m], &prod) ||
                            __builtin_sub_overflow(W[k][m], prod, &row[m])) {
                            fits = false;
                            break;
                        }
                    }
                    if (fits) {
                        for (int m = 0; m < 6; ++m) W[k][m] = row[m];
                        gs();
                    }
                }
            }
        }
        if (!std::isfinite(B[k]) || !std::isfinite(B[k - 1]) ||
            B[k] >= (0.75 - mu[k][k - 1] * mu[k][k - 1]) * B[k - 1]) {
            ++k;
        } else {
            for (int m = 0; m < 6; ++m) std::swap(W[k][m], W[k - 1][m]);
            gs();
            k = std::max(k - 1, 1);
        }
    }
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            if (W[i][j] > static_cast<__int128>(INT64_MAX) ||
                W[i][j] < static_cast<__int128>(INT64_MIN)) {
                return false;
            }
            V[i * 6 + j] = static_cast<int64_t>(W[i][j]);
        }
    }
    return true;
}

static uint64_t mulmod_u64(uint64_t a, uint64_t b, uint64_t m) {
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) % m);
}

static uint64_t powmod_u64(uint64_t a, uint64_t e, uint64_t m) {
    uint64_t res = 1ULL;
    a %= m;
    while (e) {
        if (e & 1ULL) res = mulmod_u64(res, a, m);
        a = mulmod_u64(a, a, m);
        e >>= 1;
    }
    return res;
}

static uint64_t eval_vec_mod(const int64_t vec[6], uint64_t w, uint64_t r, uint64_t ell) {
    const uint64_t w2 = mulmod_u64(w, w, ell);
    auto mod_i64 = [&](int64_t x) -> uint64_t {
        int64_t rem = x % static_cast<int64_t>(ell);
        return static_cast<uint64_t>(rem < 0 ? rem + static_cast<int64_t>(ell) : rem);
    };
    uint64_t av = (mod_i64(vec[0]) + mulmod_u64(mod_i64(vec[1]), w, ell) + mulmod_u64(mod_i64(vec[2]), w2, ell)) % ell;
    uint64_t bv = (mod_i64(vec[3]) + mulmod_u64(mod_i64(vec[4]), w, ell) + mulmod_u64(mod_i64(vec[5]), w2, ell)) % ell;
    return (av + mulmod_u64(bv, r, ell)) % ell;
}

// Tonelli-Shanks square root mod odd prime p (returns false if non-residue).
static bool sqrt_mod_p(uint64_t n, uint64_t p, uint64_t& root_out) {
    n %= p;
    if (n == 0ULL) { root_out = 0ULL; return true; }
    if (p == 2ULL) { root_out = n; return true; }
    if (powmod_u64(n, (p - 1ULL) / 2ULL, p) != 1ULL) return false;
    if ((p & 3ULL) == 3ULL) { root_out = powmod_u64(n, (p + 1ULL) / 4ULL, p); return true; }
    uint64_t q = p - 1ULL, s = 0ULL;
    while ((q & 1ULL) == 0ULL) { q >>= 1; ++s; }
    uint64_t z = 2ULL;
    while (powmod_u64(z, (p - 1ULL) / 2ULL, p) != p - 1ULL) ++z;
    uint64_t m = s, c = powmod_u64(z, q, p), t = powmod_u64(n, q, p), r = powmod_u64(n, (q + 1ULL) / 2ULL, p);
    while (t != 1ULL) {
        uint64_t i = 1ULL, tt = mulmod_u64(t, t, p);
        while (tt != 1ULL) { tt = mulmod_u64(tt, tt, p); ++i; }
        uint64_t b = c;
        for (uint64_t k = 0ULL; k < m - i - 1ULL; ++k) b = mulmod_u64(b, b, p);
        m = i;
        c = mulmod_u64(b, b, p);
        t = mulmod_u64(t, c, p);
        r = mulmod_u64(r, b, p);
    }
    root_out = r;
    return true;
}

// O(log ell) cyclotomic root finder for K_3 = Q(zeta_7)^+ (w^3 + w^2 - 2w - 1 = 0).
static std::vector<uint64_t> roots_k3_mod(uint64_t ell) {
    std::vector<uint64_t> ws;
    if (ell < 13ULL) return ws;
    const uint64_t mod7 = ell % 7ULL;
    if (mod7 == 1ULL) {
        const uint64_t e = (ell - 1ULL) / 7ULL;
        for (uint64_t a = 2ULL; a < ell; ++a) {
            const uint64_t z = powmod_u64(a, e, ell);
            if (z == 1ULL) continue;
            const uint64_t z2 = mulmod_u64(z, z, ell);
            const uint64_t z3 = mulmod_u64(z2, z, ell);
            const uint64_t iz = powmod_u64(z, ell - 2ULL, ell);
            const uint64_t iz2 = mulmod_u64(iz, iz, ell);
            const uint64_t iz3 = mulmod_u64(iz2, iz, ell);
            ws = {(z + iz) % ell, (z2 + iz2) % ell, (z3 + iz3) % ell};
            std::sort(ws.begin(), ws.end());
            return ws;
        }
    } else if (mod7 == 6ULL) {
        const uint64_t e = (ell + 1ULL) / 7ULL;
        const uint64_t inv2 = (ell + 1ULL) / 2ULL;
        for (uint64_t t = 3ULL; t < ell; ++t) {
            const uint64_t d = (mulmod_u64(t, t, ell) + ell - 4ULL) % ell;
            if (powmod_u64(d, (ell - 1ULL) / 2ULL, ell) != ell - 1ULL) continue;
            auto mul2 = [&](std::pair<uint64_t, uint64_t> u, std::pair<uint64_t, uint64_t> v) {
                uint64_t x = (mulmod_u64(u.first, v.first, ell) +
                              mulmod_u64(mulmod_u64(u.second, v.second, ell), d, ell)) % ell;
                uint64_t y = (mulmod_u64(u.first, v.second, ell) +
                              mulmod_u64(u.second, v.first, ell)) % ell;
                return std::make_pair(x, y);
            };
            std::pair<uint64_t, uint64_t> res{1ULL, 0ULL}, base{mulmod_u64(t, inv2, ell), inv2};
            uint64_t k = e;
            while (k) {
                if (k & 1ULL) res = mul2(res, base);
                base = mul2(base, base);
                k >>= 1;
            }
            if (res.first != 1ULL || res.second != 0ULL) {
                auto g2 = mul2(res, res);
                auto g3 = mul2(g2, res);
                ws = {(2ULL * res.first) % ell, (2ULL * g2.first) % ell, (2ULL * g3.first) % ell};
                std::sort(ws.begin(), ws.end());
                return ws;
            }
        }
    }
    return ws;
}

struct CachedIdeal {
    uint32_t ell;
    uint8_t  lg;
    uint64_t w, r;
};

static void cache_split_ideals(uint64_t lim_g, uint64_t lim_f, const mpz_t m_mpz,
                               std::vector<CachedIdeal>& cg_out,
                               std::vector<CachedIdeal>& cf_out) {
    const auto primes = sieve_primes(static_cast<uint32_t>(std::max(lim_g, lim_f)));
    cg_out.clear(); cf_out.clear();
    for (uint32_t ell : primes) {
        if (ell < 13u || (ell % 7u != 1u && ell % 7u != 6u)) continue;
        const bool want_g = (ell <= lim_g);
        const bool want_f = (ell <= lim_f && (ell % 8u == 1u));
        if (!want_g && !want_f) continue;
        const auto ws = roots_k3_mod(ell);
        if (ws.empty()) continue;
        const uint8_t lg = static_cast<uint8_t>(std::max(1, static_cast<int>(std::llround(std::log2(static_cast<double>(ell))))));
        if (want_g) {
            const uint64_t mmod = mpz_fdiv_ui(m_mpz, ell);
            uint64_t r0 = 0ULL;
            if (mmod != 0ULL && sqrt_mod_p(mmod, ell, r0)) {
                const uint64_t r1 = ell - r0;
                for (uint64_t wl : ws) {
                    cg_out.push_back({ell, lg, wl, r0});
                    if (r1 != r0) cg_out.push_back({ell, lg, wl, r1});
                }
            }
        }
        if (want_f) {
            uint64_t imod = 0ULL, z0 = 0ULL;
            if (sqrt_mod_p(ell - 1u, ell, imod) && sqrt_mod_p(imod, ell, z0)) {
                const uint64_t rs[4] = {
                    z0, ell - z0,
                    mulmod_u64(z0, imod, ell),
                    ell - mulmod_u64(z0, imod, ell)
                };
                for (uint64_t r : rs) {
                    for (uint64_t wl : ws) cf_out.push_back({ell, lg, wl, r});
                }
            }
        }
    }
}

static void project_cached_ideals(const std::vector<CachedIdeal>& src, const int64_t V[36],
                                  std::vector<ProjIdeal6D_159>& dst) {
    dst.clear();
    dst.reserve(src.size());
    for (const auto& ci : src) {
        const uint64_t ell = ci.ell;
        uint64_t A[6];
        for (int i = 0; i < 6; ++i) A[i] = eval_vec_mod(&V[i * 6], ci.w, ci.r, ell);
        if (A[0] == 0ULL) continue;
        const uint64_t inv0 = powmod_u64(A[0], ell - 2u, ell);
        ProjIdeal6D_159 d{};
        d.ell = ci.ell; d.lg = ci.lg;
        for (int i = 0; i < 5; ++i) {
            const uint64_t pos = mulmod_u64(A[i + 1], inv0, ell);
            d.s[i] = static_cast<uint32_t>((ell - pos) % ell);
        }
        dst.push_back(d);
    }
}

static bool build_sq_lattice(uint64_t q, uint64_t wq, uint64_t rq, int64_t V[36]) {
    std::memset(V, 0, 36 * sizeof(int64_t));
    const uint64_t w2 = mulmod_u64(wq, wq, q);
    const uint64_t coeffs[6] = {1ULL, wq, w2, rq, mulmod_u64(rq, wq, q), mulmod_u64(rq, w2, q)};
    V[0] = static_cast<int64_t>(q);
    for (int i = 1; i < 6; ++i) {
        V[i * 6 + 0] = static_cast<int64_t>((q - coeffs[i]) % q);
        V[i * 6 + i] = 1;
    }
    return lll_reduce_6x6(V);
}

static int cmd_selftest() {
    NormScratch s;
    Mpz ng, nf;
    // Ground-truth vector 1 from mnt6_159_algebra.py
    int64_t ab1[6] = {3, -1, 2, 1, 2, -1};
    eval_norms_mpz(ab1, ng.v, nf.v, s);
    Mpz exp_g1, exp_f1;
    mpz_set_str(exp_g1.v, "495117529587708374116713511753792092512823417919315469232338796470735287", 10);
    mpz_set_str(exp_f1.v, "2178494569", 10);
    if (mpz_cmp(ng.v, exp_g1.v) != 0 || mpz_cmp(nf.v, exp_f1.v) != 0) {
        fprintf(stderr, "FAIL: eval_norms_mpz vector 1 mismatch\n");
        return 1;
    }
    // Ground-truth vector 2
    int64_t ab2[6] = {5, 0, -3, 2, 1, 1};
    eval_norms_mpz(ab2, ng.v, nf.v, s);
    mpz_set_str(exp_g1.v, "416393842383262742633156526642155017437498039834010804929573728889171448607", 10);
    mpz_set_str(exp_f1.v, "132677609", 10);
    if (mpz_cmp(ng.v, exp_g1.v) != 0 || mpz_cmp(nf.v, exp_f1.v) != 0) {
        fprintf(stderr, "FAIL: eval_norms_mpz vector 2 mismatch\n");
        return 1;
    }
    // Cofactorizer checks: 2LP composite split, prime > lpb reject, 0/1/pow2
    const auto td = sieve_primes(512u);
    Mpz p1(1000003), p2(1000033), prod, big_p;
    mpz_mul(prod.v, p1.v, p2.v);
    mpz_set_ui(big_p.v, 10000019ULL);
    if (!check_lpb_smooth(prod.v, td, 1ULL << 22, 2, 20000u)) {
        fprintf(stderr, "FAIL: failed to split 2LP composite\n");
        return 1;
    }
    if (check_lpb_smooth(big_p.v, td, 1ULL << 22, 2, 20000u)) {
        fprintf(stderr, "FAIL: failed to reject prime > lpb\n");
        return 1;
    }
    Mpz z(0), one(1), pow2(1024);
    if (check_lpb_smooth(z.v, td, 1024u, 2, 1000u) ||
        !check_lpb_smooth(one.v, td, 1024u, 2, 1000u) ||
        !check_lpb_smooth(pow2.v, td, 1024u, 2, 1000u)) {
        fprintf(stderr, "FAIL: 0/1/pow2 edge case\n");
        return 1;
    }
    // Regression: lll_reduce_6x6 with q > 2^53 must terminate cleanly and preserve row congruences mod q
    int64_t V55[36];
    const uint64_t q55 = (1ULL << 55) + 15ULL;
    const uint64_t w55 = 1234567890123ULL, r55 = 9876543210987ULL;
    if (!build_sq_lattice(q55, w55, r55, V55)) {
        fprintf(stderr, "FAIL: lll_reduce_6x6 overflowed int64_t for q>2^53\n");
        return 1;
    }
    if (V55[0] == 0 && V55[1] == 0) {
        fprintf(stderr, "FAIL: lll_reduce_6x6 produced degenerate zero row for q>2^53\n");
        return 1;
    }
    for (int row = 0; row < 6; ++row) {
        if (eval_vec_mod(&V55[row * 6], w55, r55, q55) != 0ULL) {
            fprintf(stderr, "FAIL: lll_reduce_6x6 row %d broke congruence mod q55\n", row);
            return 1;
        }
    }
    printf("[PASS] cofac_bench_159 selftest: exact K_{3,7}+Phi_8 norms (2 vectors), q>2^53 LLL guard & GMP TD+P-1+Rho cofac verified!\n");
    return 0;
}

static int cmd_bench(int argc, char** argv) {
    uint64_t q_start = 10000u;
    int n_sq = 8;
    uint32_t bg = 4000u, bf = 4000u;
    int lpb_g = 24, lpb_f = 22, max_lp_g = 3, max_lp_f = 2;
    int H0 = 64, H1 = 12, n_slices = 128;
    int tg = 35, tf = 10, max_out = 2048;
    int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    uint32_t td_lim = 2048u;
    uint32_t rho_steps = 8000u;
    bool use_cuda = false;
    bool use_bucket = false;

    for (int i = 2; i < argc; ++i) {
        std::string a(argv[i]);
        auto need = [&](const char* f) -> const char* {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + f);
            return argv[++i];
        };
        if (a == "--q-start") q_start = std::stoull(need("--q-start"));
        else if (a == "--n-sq") n_sq = std::stoi(need("--n-sq"));
        else if (a == "--bg") bg = static_cast<uint32_t>(std::stoul(need("--bg")));
        else if (a == "--bf") bf = static_cast<uint32_t>(std::stoul(need("--bf")));
        else if (a == "--lpb-g") lpb_g = std::stoi(need("--lpb-g"));
        else if (a == "--lpb-f") lpb_f = std::stoi(need("--lpb-f"));
        else if (a == "--max-lp-g") max_lp_g = std::stoi(need("--max-lp-g"));
        else if (a == "--max-lp-f") max_lp_f = std::stoi(need("--max-lp-f"));
        else if (a == "--h0") H0 = std::stoi(need("--h0"));
        else if (a == "--h1") H1 = std::stoi(need("--h1"));
        else if (a == "--slices") n_slices = std::stoi(need("--slices"));
        else if (a == "--tg") tg = std::stoi(need("--tg"));
        else if (a == "--tf") tf = std::stoi(need("--tf"));
        else if (a == "--max-out") max_out = std::stoi(need("--max-out"));
        else if (a == "--threads") threads = std::stoi(need("--threads"));
        else if (a == "--td-lim") td_lim = static_cast<uint32_t>(std::stoul(need("--td-lim")));
        else if (a == "--rho-steps") rho_steps = static_cast<uint32_t>(std::stoul(need("--rho-steps")));
        else if (a == "--cuda") use_cuda = true;
        else if (a == "--bucket") use_bucket = true;
        else { fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 2; }
    }
    if (n_sq <= 0 || H0 <= 0 || H1 <= 0 || n_slices <= 0 || max_out <= 0 || threads <= 0) {
        fprintf(stderr, "Invalid benchmark bounds\n");
        return 2;
    }
    if (!use_bucket && 2 * H0 > M159_MAX_L0) {
        fprintf(stderr, "Invalid H0=%d for register sieve (2*H0 > %d; pass --bucket)\n", H0, M159_MAX_L0);
        return 2;
    }
    if (use_bucket && (H0 > M159_B6_MAX_H0 || H1 > M159_B6_MAX_H1)) {
        fprintf(stderr, "Invalid H0/H1 for bucket sieve (require H0 <= %d, H1 <= %d)\n",
                M159_B6_MAX_H0, M159_B6_MAX_H1);
        return 2;
    }
    if (lpb_g <= 0 || lpb_g >= 63 || lpb_f <= 0 || lpb_f >= 63 || max_lp_g <= 0 || max_lp_f <= 0) {
        fprintf(stderr, "Invalid lpb/max_lp bounds (require 0 < lpb < 63, max_lp > 0)\n");
        return 2;
    }
    if (tg < 0 || tf < 0) {
        fprintf(stderr, "Invalid threshold bounds (require tg >= 0, tf >= 0)\n");
        return 2;
    }
    const uint64_t lpb_g_lim = 1ULL << lpb_g;
    const uint64_t lpb_f_lim = 1ULL << lpb_f;
    if (td_lim > lpb_g_lim || td_lim > lpb_f_lim) {
        fprintf(stderr, "Invalid td_lim=%u (must be <= min(2^lpb_g, 2^lpb_f))\n", td_lim);
        return 2;
    }
    if (q_start < 13ULL) q_start = 13ULL;
    const uint32_t max_cofac_g_bits = static_cast<uint32_t>(max_lp_g * lpb_g + 2);
    const uint32_t max_cofac_f_bits = static_cast<uint32_t>(max_lp_f * lpb_f + 2);

    Mpz m_mpz;
    mpz_set_str(m_mpz.v, M_PARAM_DEC, 10);
    const auto td_primes = sieve_primes(td_lim);
    std::vector<CachedIdeal> cg_cache, cf_cache;
    cache_split_ideals(bg, bf, m_mpz.v, cg_cache, cf_cache);

    // Build canonical 6D half-space slice list (c2, c3, c4, c5)
    std::vector<Slice4_159> slices;
    slices.push_back({0, 0, 0, 0});
    for (int rad = 1; static_cast<int>(slices.size()) < n_slices && rad <= 16; ++rad) {
        for (int c5 = -rad; c5 <= rad && static_cast<int>(slices.size()) < n_slices; ++c5) {
            for (int c4 = -rad; c4 <= rad && static_cast<int>(slices.size()) < n_slices; ++c4) {
                for (int c3 = -rad; c3 <= rad && static_cast<int>(slices.size()) < n_slices; ++c3) {
                    for (int c2 = -rad; c2 <= rad && static_cast<int>(slices.size()) < n_slices; ++c2) {
                        if (c2 == 0 && c3 == 0 && c4 == 0 && c5 == 0) continue;
                        if (std::max({std::abs(c2), std::abs(c3), std::abs(c4), std::abs(c5)}) != rad) continue;
                        // Canonical half-space: first nonzero coordinate positive
                        const int first = c2 ? c2 : (c3 ? c3 : (c4 ? c4 : c5));
                        if (first < 0) continue;
                        slices.push_back({static_cast<int16_t>(c2), static_cast<int16_t>(c3),
                                          static_cast<int16_t>(c4), static_cast<int16_t>(c5)});
                    }
                }
            }
        }
    }

    // Find n_sq real degree-1 split g-side special-Q primes >= q_start
    struct QItem { uint64_t q, wq, rq; };
    std::vector<QItem> qlist;
    for (uint64_t q = (q_start | 1ULL); static_cast<int>(qlist.size()) < n_sq && q < q_start + 500000ULL; q += 2ULL) {
        if (q < 13ULL || (q % 7u != 1u && q % 7u != 6u)) continue;
        bool is_p = true;
        for (uint64_t d = 3ULL; d * d <= q; d += 2ULL) if (q % d == 0ULL) { is_p = false; break; }
        if (!is_p) continue;
        const uint64_t mmod = mpz_fdiv_ui(m_mpz.v, q);
        uint64_t rq = 0ULL;
        if (mmod == 0ULL || !sqrt_mod_p(mmod, q, rq)) continue;
        const auto ws = roots_k3_mod(q);
        if (ws.empty()) continue;
        qlist.push_back({q, ws[0], rq});
    }
    if (qlist.empty()) {
        fprintf(stderr, "No special-Q primes found near %llu\n", static_cast<unsigned long long>(q_start));
        return 1;
    }

    uint64_t total_cands = 0, total_smooth_f = 0, total_rels = 0, total_q_fail = 0, active_sqs = 0;
    double total_sieve_s = 0.0, total_cofac_s = 0.0, total_pts = 0.0;
    const double pts_per_sq = static_cast<double>(slices.size()) * (2.0 * H1) * (2.0 * H0);

    std::vector<ProjIdeal6D_159> pg, pf;
    for (const auto& qi : qlist) {
        int64_t V[36];
        if (!build_sq_lattice(qi.q, qi.wq, qi.rq, V)) {
            fprintf(stderr, "WARN: skipping q=%llu (LLL basis exceeded int64_t)\n",
                    static_cast<unsigned long long>(qi.q));
            continue;
        }
        project_cached_ideals(cg_cache, V, pg);
        project_cached_ideals(cf_cache, V, pf);
        if (pg.empty() || pf.empty()) continue;
        ++active_sqs;

        auto ts0 = std::chrono::steady_clock::now();
        std::vector<int64_t> cands_ab;
        int nc = 0;
#ifdef USE_CUDA
        if (use_cuda) {
            if (use_bucket) {
                if (!mnt6_159_cuda_bucket6d_available()) {
                    fprintf(stderr, "ERROR: --cuda --bucket requested but CUDA device is unavailable\n");
                    return 1;
                }
                cands_ab.resize(static_cast<size_t>(max_out) * 6u);
                nc = mnt6_159_cuda_bucket6d_sq(
                    V, pg.data(), static_cast<int>(pg.size()),
                    pf.data(), static_cast<int>(pf.size()),
                    slices.data(), static_cast<int>(slices.size()),
                    H0, H1, tg, tf, max_out, cands_ab.data());
                if (nc < 0) {
                    fprintf(stderr, "ERROR: mnt6_159_cuda_bucket6d_sq failed (%d)\n", nc);
                    return 1;
                }
            } else {
                if (!mnt6_159_cuda_sieve6d_sq_available()) {
                    fprintf(stderr, "ERROR: --cuda requested but CUDA device is unavailable\n");
                    return 1;
                }
                cands_ab.resize(static_cast<size_t>(max_out) * 6u);
                nc = mnt6_159_cuda_sieve6d_sq(
                    V, pg.data(), static_cast<int>(pg.size()),
                    pf.data(), static_cast<int>(pf.size()),
                    slices.data(), static_cast<int>(slices.size()),
                    H0, H1, tg, tf, max_out, cands_ab.data());
                if (nc < 0) {
                    fprintf(stderr, "ERROR: mnt6_159_cuda_sieve6d_sq failed (%d)\n", nc);
                    return 1;
                }
            }
        } else
#else
        if (use_cuda) {
            fprintf(stderr, "ERROR: --cuda requested in non-CUDA build\n");
            return 2;
        }
#endif
        {
            auto cc = use_bucket
                ? sieve6d_bucket_159_cpu_emu(V, pg, pf, slices, H0, H1,
                                             static_cast<uint32_t>(tg), static_cast<uint32_t>(tf), max_out)
                : sieve6d_sq_159_cpu_emu(V, pg, pf, slices, H0, H1,
                                         static_cast<uint32_t>(tg), static_cast<uint32_t>(tf), max_out);
            nc = static_cast<int>(cc.size());
            cands_ab.resize(static_cast<size_t>(nc) * 6u);
            for (int i = 0; i < nc; ++i) {
                for (int j = 0; j < 6; ++j) cands_ab[static_cast<size_t>(i) * 6u + j] = cc[i].ab[j];
            }
        }
        total_sieve_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
        total_pts += pts_per_sq;
        total_cands += static_cast<uint64_t>(nc);

        auto tc0 = std::chrono::steady_clock::now();
        std::atomic<uint64_t> sf{0}, rels{0}, qf{0};
        std::atomic<int> next_i{0};
        const int nthr = std::min(threads, std::max(1, nc));
        std::vector<std::thread> workers;
        for (int t = 0; t < nthr; ++t) {
            workers.emplace_back([&]() {
                NormScratch sc;
                Mpz ng, nf;
                uint64_t l_sf = 0, l_rels = 0, l_qf = 0;
                for (;;) {
                    int idx = next_i.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= nc) break;
                    const int64_t* ab = &cands_ab[static_cast<size_t>(idx) * 6u];
                    eval_norms_mpz(ab, ng.v, nf.v, sc);
                    if (!mpz_divisible_ui_p(ng.v, static_cast<unsigned long>(qi.q))) { ++l_qf; continue; }
                    mpz_divexact_ui(ng.v, ng.v, static_cast<unsigned long>(qi.q));
                    // Check lighter f-side (Phi_8 Z^4 + 1) first!
                    if (check_lpb_smooth(nf.v, td_primes, lpb_f_lim, max_lp_f, rho_steps, max_cofac_f_bits)) {
                        ++l_sf;
                        if (check_lpb_smooth(ng.v, td_primes, lpb_g_lim, max_lp_g, rho_steps, max_cofac_g_bits)) {
                            ++l_rels;
                        }
                    }
                }
                sf.fetch_add(l_sf, std::memory_order_relaxed);
                rels.fetch_add(l_rels, std::memory_order_relaxed);
                qf.fetch_add(l_qf, std::memory_order_relaxed);
            });
        }
        for (auto& w : workers) w.join();
        total_cofac_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
        total_smooth_f += sf.load();
        total_rels += rels.load();
        total_q_fail += qf.load();
    }

    const double wall_s = total_sieve_s + total_cofac_s;
    printf("[BENCH mnt6_159] sqs=%llu mode=%s%s slices=%zu H0=%d H1=%d Bg=%u Bf=%u lpb=(%d,%d) max_lp=(%d,%d) td=%u\n",
           static_cast<unsigned long long>(active_sqs),
#ifdef USE_CUDA
           use_cuda ? "CUDA" : "CPU",
#else
           "CPU",
#endif
           use_bucket ? "+bucket" : "",
           slices.size(), H0, H1, bg, bf, lpb_g, lpb_f, max_lp_g, max_lp_f, td_lim);
    printf("  pts=%.2fM sieve=%.3fs (%.2f Bpts/s) cofac=%.3fs (%.0f cands/s) total=%.3fs\n",
           total_pts / 1e6, total_sieve_s,
           total_sieve_s > 0.0 ? total_pts / total_sieve_s / 1e9 : 0.0,
           total_cofac_s,
           total_cofac_s > 0.0 ? total_cands / total_cofac_s : 0.0,
           wall_s);
    printf("  cands=%llu q_fail=%llu smooth_f=%llu (%.1f%%) rels=%llu (%.2f rel/sq, %.2f rel/s)\n",
           static_cast<unsigned long long>(total_cands),
           static_cast<unsigned long long>(total_q_fail),
           static_cast<unsigned long long>(total_smooth_f),
           total_cands > 0 ? 100.0 * total_smooth_f / total_cands : 0.0,
           static_cast<unsigned long long>(total_rels),
           active_sqs > 0 ? static_cast<double>(total_rels) / active_sqs : 0.0,
           wall_s > 0.0 ? total_rels / wall_s : 0.0);
    return total_q_fail == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "selftest") return cmd_selftest();
        if (std::string(argv[1]) == "bench") return cmd_bench(argc, argv);
        fprintf(stderr, "Usage: %s [selftest | bench [options]]\n", argv[0]);
        return 2;
    } catch (const std::exception& e) {
        fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
