// Clean-room MIT native C++20/GMP fast-path for CP3-240 Stage-5A & Guillevic 6D LLL.
// Implements exact integer-scaled Cohen Alg. 2.6.7 LLL with round-half-to-even matching Python Fraction LLL.
//
// Compile as shared library: libcp3_fast.{so,dylib}
// Compile as standalone test: -DCP3_FAST_MAIN

#include <gmp.h>

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace cp3_fast {

struct Mpz {
    mpz_t v;
    Mpz() { mpz_init(v); }
    explicit Mpz(long x) { mpz_init_set_si(v, x); }
    Mpz(const Mpz &o) { mpz_init_set(v, o.v); }
    Mpz(Mpz &&o) noexcept {
        mpz_init(v);
        mpz_swap(v, o.v);
    }
    Mpz &operator=(const Mpz &o) {
        if (this != &o) mpz_set(v, o.v);
        return *this;
    }
    Mpz &operator=(Mpz &&o) noexcept {
        if (this != &o) mpz_swap(v, o.v);
        return *this;
    }
    ~Mpz() { mpz_clear(v); }
};

// Exact round(num / den) matching Python round(Fraction(num, den)) (round-half-to-even, den > 0).
static void round_div_even(mpz_t q, const mpz_t num, const mpz_t den) {
    int neg = mpz_sgn(num) < 0;
    Mpz anum, r, two_r;
    mpz_abs(anum.v, num);
    mpz_tdiv_qr(q, r.v, anum.v, den);
    mpz_mul_2exp(two_r.v, r.v, 1);
    int cmp = mpz_cmp(two_r.v, den);
    if (cmp > 0 || (cmp == 0 && mpz_odd_p(q))) {
        mpz_add_ui(q, q, 1);
    }
    if (neg && mpz_sgn(q) != 0) {
        mpz_neg(q, q);
    }
}

static void vec_dot(mpz_t out, const std::vector<Mpz> &a, const std::vector<Mpz> &b) {
    mpz_set_ui(out, 0);
    for (size_t i = 0; i < a.size(); i++) {
        mpz_addmul(out, a[i].v, b[i].v);
    }
}

// Exact integer-scaled LLL (Cohen Alg. 2.6.7). Returns false if lattice is rank-deficient (d[i] == 0).
static bool int_lll_mpz(std::vector<std::vector<Mpz>> &B, long num_delta, long den_delta) {
    const int n = (int)B.size();
    if (n <= 1) return true;
    const int m = (int)B[0].size();
    std::vector<std::vector<Mpz>> mu(n, std::vector<Mpz>(n));
    std::vector<Mpz> d(n + 1);
    mpz_set_ui(d[0].v, 1);

    Mpz u, tmp;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            vec_dot(u.v, B[i], B[j]);
            for (int t = 0; t < j; t++) {
                mpz_mul(u.v, d[t + 1].v, u.v);
                mpz_mul(tmp.v, mu[i][t].v, mu[j][t].v);
                mpz_sub(u.v, u.v, tmp.v);
                mpz_divexact(u.v, u.v, d[t].v);
            }
            if (j < i) {
                mpz_set(mu[i][j].v, u.v);
            } else {
                if (mpz_sgn(u.v) <= 0) return false;
                mpz_set(d[i + 1].v, u.v);
            }
        }
    }

    Mpz two_abs_mkj, q, b_new, lhs, rhs, t_mu, mik_mu;
    int k = 1;
    while (k < n) {
        // Size-reduce B[k] against B[j] for j = k-1 down to 0
        for (int j = k - 1; j >= 0; j--) {
            mpz_abs(two_abs_mkj.v, mu[k][j].v);
            mpz_mul_2exp(two_abs_mkj.v, two_abs_mkj.v, 1);
            if (mpz_cmp(two_abs_mkj.v, d[j + 1].v) > 0) {
                round_div_even(q.v, mu[k][j].v, d[j + 1].v);
                if (mpz_sgn(q.v) != 0) {
                    for (int c = 0; c < m; c++) {
                        mpz_submul(B[k][c].v, q.v, B[j][c].v);
                    }
                    mpz_submul(mu[k][j].v, q.v, d[j + 1].v);
                    for (int t = 0; t < j; t++) {
                        mpz_submul(mu[k][t].v, q.v, mu[j][t].v);
                    }
                }
            }
        }

        // Lovasz check: den_delta * (d[k+1]*d[k-1] + mu[k][k-1]^2) >= num_delta * d[k]^2
        mpz_mul(b_new.v, d[k + 1].v, d[k - 1].v);
        mpz_addmul(b_new.v, mu[k][k - 1].v, mu[k][k - 1].v);
        mpz_mul_si(lhs.v, b_new.v, den_delta);
        mpz_mul(rhs.v, d[k].v, d[k].v);
        mpz_mul_si(rhs.v, rhs.v, num_delta);
        if (mpz_cmp(lhs.v, rhs.v) >= 0) {
            k++;
        } else {
            std::swap(B[k], B[k - 1]);
            for (int j = 0; j < k - 1; j++) {
                mpz_swap(mu[k][j].v, mu[k - 1][j].v);
            }
            for (int i = k + 1; i < n; i++) {
                mpz_set(t_mu.v, mu[i][k - 1].v);
                mpz_set(mik_mu.v, mu[i][k].v);
                // mu[i][k-1] = (lam * t + d[k-1] * mik) / d[k]
                mpz_mul(tmp.v, mu[k][k - 1].v, t_mu.v);
                mpz_addmul(tmp.v, d[k - 1].v, mik_mu.v);
                mpz_divexact(mu[i][k - 1].v, tmp.v, d[k].v);
                // mu[i][k] = (d[k+1] * t - lam * mik) / d[k]
                mpz_mul(tmp.v, d[k + 1].v, t_mu.v);
                mpz_submul(tmp.v, mu[k][k - 1].v, mik_mu.v);
                mpz_divexact(mu[i][k].v, tmp.v, d[k].v);
            }
            mpz_divexact(d[k].v, b_new.v, d[k].v);
            if (mpz_sgn(d[k].v) <= 0) return false;
            k = (k > 1) ? (k - 1) : 1;
        }
    }
    return true;
}

} // namespace cp3_fast

extern "C" {

// Reduce an n x m integer matrix given as space-separated hex integers (base 16).
// Returns >= 0 (output string length) on success, -1 on rank-deficiency/parse error,
// or -(needed + 2) if out_buf is too small.
int cp3_lll_reduce_hex(
    const char *in_hex,
    int n,
    int m,
    int num_delta,
    int den_delta,
    char *out_buf,
    size_t out_cap
) {
    using namespace cp3_fast;
    if (!in_hex || n <= 0 || m <= 0 || num_delta <= 0 || den_delta <= 0 ||
        (int64_t)num_delta * 4 <= (int64_t)den_delta || (int64_t)num_delta >= (int64_t)den_delta ||
        !out_buf || out_cap == 0) {
        return -1;
    }
    std::vector<std::vector<Mpz>> B((size_t)n, std::vector<Mpz>((size_t)m));
    const char *p = in_hex;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < m; j++) {
            while (*p && std::isspace((unsigned char)*p)) p++;
            if (!*p) return -1;
            const char *start = p;
            while (*p && !std::isspace((unsigned char)*p)) p++;
            std::string tok(start, (size_t)(p - start));
            if (mpz_set_str(B[i][j].v, tok.c_str(), 16) != 0) return -1;
        }
    }
    if (!int_lll_mpz(B, (long)num_delta, (long)den_delta)) return -1;

    std::string out;
    out.reserve((size_t)n * (size_t)m * 32u);
    std::vector<char> tmp;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < m; j++) {
            if (i > 0 || j > 0) out.push_back(' ');
            size_t need = mpz_sizeinbase(B[i][j].v, 16) + 3u;
            if (tmp.size() < need) tmp.resize(need);
            mpz_get_str(tmp.data(), 16, B[i][j].v);
            out.append(tmp.data());
        }
    }
    if (out.size() + 1u > out_cap) {
        return -(int)(out.size() + 2u);
    }
    std::memcpy(out_buf, out.data(), out.size() + 1u);
    return (int)out.size();
}

} // extern "C"

#ifdef CP3_FAST_MAIN
#include <cassert>

int main() {
    using namespace cp3_fast;
    printf("=== cp3_fast C++20/GMP 6D LLL Unit Tests ===\n");
    // 1. Test round_div_even matching Python round-half-to-even
    Mpz q, num, den;
    mpz_set_si(den.v, 2);
    struct Case { long n, want; } cases[] = {{3, 2}, {5, 2}, {-3, -2}, {-5, -2}, {1, 0}, {-1, 0}, {7, 4}};
    for (auto c : cases) {
        mpz_set_si(num.v, c.n);
        round_div_even(q.v, num.v, den.v);
        assert(mpz_get_si(q.v) == c.want);
    }
    printf("[PASS] 1. round_div_even (half-to-even) verified\n");

    // 2. Test 6D LLL on a 240-bit Stage-5A congruence lattice
    const char *p_hex = "18e6b4f3a9d1c2e7b451098234765fedcba9876543210fedcba987654321";
    const char *m00 = "52a1b3c4d5e6f708192a3b4c5d6e7f8091a2b3c4d5e6f708192a3b4c5d6e";
    const char *m01 = "112233445566778899aabbccddeeff00112233445566778899aabbccddee";
    const char *m02 = "fedcba98765432100123456789abcdef112233445566778899aabbccddee";
    char in_buf[2048];
    std::snprintf(
        in_buf, sizeof(in_buf),
        "%s 0 0 0 0 0 "
        "0 %s 0 0 0 0 "
        "0 0 %s 0 0 0 "
        "%s %s %s 1 0 0 "
        "%s %s %s 0 1 0 "
        "%s %s %s 0 0 1",
        p_hex, p_hex, p_hex,
        m00, m01, m02,
        m01, m02, m00,
        m02, m00, m01
    );
    char out_buf[8192];
    int rc = cp3_lll_reduce_hex(in_buf, 6, 6, 99, 100, out_buf, sizeof(out_buf));
    assert(rc > 0);
    // Parse first vector and verify every coord has bitlen < 130 (since det^(1/6) ~ P^(1/2) ~ 120b)
    std::vector<Mpz> v0(6);
    const char *ptr = out_buf;
    for (int j = 0; j < 6; j++) {
        while (*ptr && std::isspace((unsigned char)*ptr)) ptr++;
        const char *st = ptr;
        while (*ptr && !std::isspace((unsigned char)*ptr)) ptr++;
        std::string tok(st, (size_t)(ptr - st));
        assert(mpz_set_str(v0[j].v, tok.c_str(), 16) == 0);
        assert(mpz_sizeinbase(v0[j].v, 2) <= 135);
    }
    printf("[PASS] 2. 6D GMP LLL reduced 240-bit congruence lattice (first vector <= 135b)\n");
    return 0;
}
#endif
