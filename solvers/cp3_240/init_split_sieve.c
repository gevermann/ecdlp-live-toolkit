/* Clean-room MIT OpenMP+GMP initial-splitting sieve for CP3-240 Guillevic degree-5 lifts.
 *
 * Given degree-6 integer polynomial R(t) = c0 + c1*t + ... + c6*t^6 (~482-bit coeffs),
 * log-sieves (u, v) in [-U_MAX, U_MAX] x [1, V_MAX] over primes p <= B1, then factors
 * surviving cofactors via GMP Pollard p-1 + Montgomery ECM up to max_prime_bits.
 *
 * Build: gcc -O3 -fopenmp init_split_sieve.c -lgmp -lm -o init_split_sieve
 * Stdin:
 *   max_prime_bits B1 U_MAX V_MAX thresh_bits
 *   c0
 *   c1
 *   ...
 *   c6
 * Stdout on hit:
 *   HIT <u> <v> <p1> <p2> ...
 */
#include <gmp.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t p;
    uint32_t r;
    uint16_t logp; /* round(16 * log2(p)) */
} RootEntry;

typedef struct {
    uint32_t p;
    uint16_t logp;
} ProjEntry;

static uint32_t gcd_u32(uint32_t a, uint32_t b) {
    while (b) { uint32_t t = a % b; a = b; b = t; }
    return a;
}

/* ============================================================================
 * O(log p) Cantor-Zassenhaus root finder over F_p for degree <= 6 polynomials
 * ============================================================================ */
typedef struct {
    int deg;       /* -1 for zero polynomial, 0..6 otherwise */
    uint32_t c[7];
} PolyFp;

static inline uint32_t addmod_p(uint32_t a, uint32_t b, uint32_t p) {
    uint32_t d = p - b;
    return (a >= d) ? (a - d) : (a + b);
}

static inline uint32_t submod_p(uint32_t a, uint32_t b, uint32_t p) {
    return (a >= b) ? (a - b) : (a + (p - b));
}

static inline uint32_t mulmod_p(uint32_t a, uint32_t b, uint32_t p) {
    return (uint32_t)(((uint64_t)a * (uint64_t)b) % p);
}

static uint32_t invmod_p(uint32_t a, uint32_t p) {
    int64_t r0 = (int64_t)p, r1 = (int64_t)(a % p);
    int64_t t0 = 0, t1 = 1;
    while (r1 != 0) {
        int64_t q = r0 / r1;
        int64_t nr = r0 - q * r1;
        int64_t nt = t0 - q * t1;
        r0 = r1; r1 = nr;
        t0 = t1; t1 = nt;
    }
    if (r0 != 1) return 0;
    return (uint32_t)(t0 < 0 ? t0 + (int64_t)p : t0);
}

static void polyfp_trim(PolyFp *f) {
    while (f->deg >= 0 && f->c[f->deg] == 0) f->deg--;
}

static PolyFp polyfp_monic(PolyFp f, uint32_t p) {
    polyfp_trim(&f);
    if (f.deg < 0) return f;
    uint32_t inv = invmod_p(f.c[f.deg], p);
    for (int i = 0; i <= f.deg; i++) f.c[i] = mulmod_p(f.c[i], inv, p);
    return f;
}

static PolyFp polyfp_mod(PolyFp a, const PolyFp *m, uint32_t p) {
    polyfp_trim(&a);
    if (a.deg < m->deg) return a;
    uint32_t inv_lm = (m->c[m->deg] == 1) ? 1u : invmod_p(m->c[m->deg], p);
    while (a.deg >= m->deg) {
        uint32_t lc = mulmod_p(a.c[a.deg], inv_lm, p);
        int sh = a.deg - m->deg;
        a.c[a.deg] = 0;
        for (int j = 0; j < m->deg; j++) {
            a.c[sh + j] = submod_p(a.c[sh + j], mulmod_p(lc, m->c[j], p), p);
        }
        polyfp_trim(&a);
    }
    return a;
}

static PolyFp polyfp_mulmod(const PolyFp *a, const PolyFp *b, const PolyFp *m, uint32_t p) {
    if (a->deg < 0 || b->deg < 0) {
        PolyFp z = {-1, {0}};
        return z;
    }
    uint32_t buf[13] = {0};
    for (int i = 0; i <= a->deg; i++) {
        if (!a->c[i]) continue;
        for (int j = 0; j <= b->deg; j++) {
            if (!b->c[j]) continue;
            buf[i + j] = addmod_p(buf[i + j], mulmod_p(a->c[i], b->c[j], p), p);
        }
    }
    int top = a->deg + b->deg;
    uint32_t inv_lm = (m->c[m->deg] == 1) ? 1u : invmod_p(m->c[m->deg], p);
    for (int i = top; i >= m->deg; i--) {
        if (!buf[i]) continue;
        uint32_t lc = mulmod_p(buf[i], inv_lm, p);
        int sh = i - m->deg;
        buf[i] = 0;
        for (int j = 0; j < m->deg; j++) {
            buf[sh + j] = submod_p(buf[sh + j], mulmod_p(lc, m->c[j], p), p);
        }
    }
    PolyFp r = {m->deg - 1, {0}};
    for (int i = 0; i < m->deg; i++) r.c[i] = buf[i];
    polyfp_trim(&r);
    return r;
}

static PolyFp polyfp_powmod(PolyFp base, uint32_t e, const PolyFp *m, uint32_t p) {
    PolyFp res = {0, {1, 0, 0, 0, 0, 0, 0}};
    base = polyfp_mod(base, m, p);
    while (e > 0) {
        if (e & 1u) res = polyfp_mulmod(&res, &base, m, p);
        e >>= 1;
        if (e > 0) base = polyfp_mulmod(&base, &base, m, p);
    }
    return res;
}

static PolyFp polyfp_gcd(PolyFp a, PolyFp b, uint32_t p) {
    polyfp_trim(&a);
    polyfp_trim(&b);
    while (b.deg >= 0) {
        PolyFp r = polyfp_mod(a, &b, p);
        a = b;
        b = r;
    }
    return polyfp_monic(a, p);
}

static PolyFp polyfp_div_exact(PolyFp a, const PolyFp *b, uint32_t p) {
    PolyFp q = {a.deg - b->deg, {0}};
    uint32_t inv_lb = (b->c[b->deg] == 1) ? 1u : invmod_p(b->c[b->deg], p);
    while (a.deg >= b->deg) {
        int sh = a.deg - b->deg;
        uint32_t lc = mulmod_p(a.c[a.deg], inv_lb, p);
        q.c[sh] = lc;
        a.c[a.deg] = 0;
        for (int j = 0; j < b->deg; j++) {
            a.c[sh + j] = submod_p(a.c[sh + j], mulmod_p(lc, b->c[j], p), p);
        }
        polyfp_trim(&a);
    }
    polyfp_trim(&q);
    return q;
}

static void cz_split_rec(PolyFp g, uint32_t p, uint32_t out_roots[6], int *n_out, uint64_t *rng) {
    polyfp_trim(&g);
    if (g.deg <= 0) return;
    if (g.deg == 1) {
        uint32_t inv1 = (g.c[1] == 1) ? 1u : invmod_p(g.c[1], p);
        out_roots[(*n_out)++] = submod_p(0u, mulmod_p(g.c[0], inv1, p), p);
        return;
    }
    uint32_t exp = (p - 1u) >> 1;
    for (int att = 0; att < 200; att++) {
        *rng = (*rng * 6364136223846793005ULL) + 1442695040888963407ULL;
        uint32_t s = (uint32_t)((*rng >> 32) % p);
        PolyFp base = {1, {s, 1, 0, 0, 0, 0, 0}};
        PolyFp h = polyfp_powmod(base, exp, &g, p);
        if (h.deg < 0) {
            h.deg = 0;
            h.c[0] = p - 1u;
        } else {
            h.c[0] = submod_p(h.c[0], 1u, p);
            polyfp_trim(&h);
        }
        PolyFp d = polyfp_gcd(g, h, p);
        if (d.deg > 0 && d.deg < g.deg) {
            PolyFp q = polyfp_div_exact(g, &d, p);
            cz_split_rec(d, p, out_roots, n_out, rng);
            cz_split_rec(q, p, out_roots, n_out, rng);
            return;
        }
    }
}

static int find_roots_fp(const uint64_t cm[7], uint32_t p, uint32_t out_roots[6]) {
    PolyFp f = {6, {0}};
    for (int k = 0; k <= 6; k++) f.c[k] = (uint32_t)(cm[k] % p);
    polyfp_trim(&f);
    if (f.deg <= 0) return 0;
    if (p <= 31) {
        int nr = 0;
        for (uint32_t r = 0; r < p; r++) {
            uint64_t val = f.c[f.deg];
            for (int k = f.deg - 1; k >= 0; k--) val = (val * r + f.c[k]) % p;
            if (val == 0 && nr < 6) out_roots[nr++] = r;
        }
        return nr;
    }
    if (f.deg == 1) {
        out_roots[0] = submod_p(0u, mulmod_p(f.c[0], invmod_p(f.c[1], p), p), p);
        return 1;
    }
    f = polyfp_monic(f, p);
    PolyFp x = {1, {0, 1, 0, 0, 0, 0, 0}};
    PolyFp xp = polyfp_powmod(x, p, &f, p);
    if (xp.deg < 1) {
        if (xp.deg < 0) xp.c[0] = 0;
        xp.deg = 1;
        xp.c[1] = p - 1u;
    } else {
        xp.c[1] = submod_p(xp.c[1], 1u, p);
        polyfp_trim(&xp);
    }
    PolyFp g = polyfp_gcd(f, xp, p);
    int nr = 0;
    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (uint64_t)p;
    cz_split_rec(g, p, out_roots, &nr, &rng);
    for (int i = 1; i < nr; i++) {
        uint32_t key = out_roots[i];
        int j = i - 1;
        while (j >= 0 && out_roots[j] > key) {
            out_roots[j + 1] = out_roots[j];
            j--;
        }
        out_roots[j + 1] = key;
    }
    return nr;
}

static int cmp_proj_entry(const void *a, const void *b) {
    const ProjEntry *pa = (const ProjEntry *)a;
    const ProjEntry *pb = (const ProjEntry *)b;
    return (pa->p > pb->p) - (pa->p < pb->p);
}

/* Evaluate homogeneous R(u, v) = sum_{i=0}^6 c_i * u^i * v^(6-i) */
static void eval_homog(mpz_t out, const mpz_t c[7], int64_t u, uint32_t v) {
    mpz_t up, vp[7], term;
    mpz_init_set_ui(up, 1);
    mpz_init(term);
    mpz_init_set_ui(vp[0], 1);
    for (int i = 1; i <= 6; i++) {
        mpz_init(vp[i]);
        mpz_mul_ui(vp[i], vp[i - 1], v);
    }
    mpz_set_ui(out, 0);
    for (int i = 0; i <= 6; i++) {
        mpz_mul(term, c[i], up);
        mpz_mul(term, term, vp[6 - i]);
        mpz_add(out, out, term);
        mpz_mul_si(up, up, u);
    }
    mpz_abs(out, out);
    mpz_clear(up);
    mpz_clear(term);
    for (int i = 0; i <= 6; i++) mpz_clear(vp[i]);
}

/* Pollard p-1 stage 1 (fast for smooth p-1) */
static int pollard_pm1(mpz_t factor, const mpz_t n, const uint32_t *primes, size_t nprimes, uint32_t B1) {
    mpz_t a, g;
    mpz_init_set_ui(a, 2);
    mpz_init(g);
    for (size_t i = 0; i < nprimes && primes[i] <= B1; i++) {
        uint64_t p = primes[i];
        uint64_t pk = p;
        while (pk <= B1 / p) pk *= p;
        mpz_powm_ui(a, a, (unsigned long)pk, n);
        if ((i & 63) == 63) {
            mpz_sub_ui(g, a, 1);
            mpz_gcd(g, g, n);
            if (mpz_cmp_ui(g, 1) > 0 && mpz_cmp(g, n) < 0) {
                mpz_set(factor, g);
                mpz_clear(a); mpz_clear(g);
                return 1;
            }
            if (mpz_cmp(g, n) == 0) {
                mpz_clear(a); mpz_clear(g);
                return 0;
            }
        }
    }
    mpz_sub_ui(g, a, 1);
    mpz_gcd(g, g, n);
    int ok = (mpz_cmp_ui(g, 1) > 0 && mpz_cmp(g, n) < 0);
    if (ok) mpz_set(factor, g);
    mpz_clear(a); mpz_clear(g);
    return ok;
}

/* Montgomery curve x-only doubling & differential addition mod n */
static void xdbl(mpz_t x2, mpz_t z2, const mpz_t x1, const mpz_t z1, const mpz_t a24, const mpz_t n,
                 mpz_t t1, mpz_t t2, mpz_t t3) {
    mpz_add(t1, x1, z1); mpz_mul(t1, t1, t1); mpz_mod(t1, t1, n);
    mpz_sub(t2, x1, z1); mpz_mul(t2, t2, t2); mpz_mod(t2, t2, n);
    mpz_sub(t3, t1, t2); if (mpz_sgn(t3) < 0) mpz_add(t3, t3, n);
    mpz_mul(x2, t1, t2); mpz_mod(x2, x2, n);
    mpz_mul(z2, a24, t3); mpz_add(z2, z2, t2); mpz_mod(z2, z2, n);
    mpz_mul(z2, z2, t3); mpz_mod(z2, z2, n);
}

static void xadd(mpz_t x3, mpz_t z3, const mpz_t xp, const mpz_t zp, const mpz_t xq, const mpz_t zq,
                 const mpz_t xd, const mpz_t zd, const mpz_t n, mpz_t t1, mpz_t t2, mpz_t t3, mpz_t t4) {
    mpz_add(t1, xp, zp); mpz_sub(t2, xq, zq); mpz_mul(t1, t1, t2); mpz_mod(t1, t1, n);
    mpz_sub(t3, xp, zp); mpz_add(t4, xq, zq); mpz_mul(t3, t3, t4); mpz_mod(t3, t3, n);
    mpz_add(t2, t1, t3); mpz_mul(t2, t2, t2); mpz_mul(x3, t2, zd); mpz_mod(x3, x3, n);
    mpz_sub(t4, t1, t3); mpz_mul(t4, t4, t4); mpz_mul(z3, t4, xd); mpz_mod(z3, z3, n);
}

static void xmul(mpz_t rx, mpz_t rz, const mpz_t px, const mpz_t pz, uint64_t k, const mpz_t a24, const mpz_t n) {
    if (k == 0) { mpz_set_ui(rx, 0); mpz_set_ui(rz, 0); return; }
    if (k == 1) { mpz_set(rx, px); mpz_set(rz, pz); return; }
    mpz_t r0x, r0z, r1x, r1z, tx, tz, t1, t2, t3, t4;
    mpz_init_set(r0x, px); mpz_init_set(r0z, pz);
    mpz_init(r1x); mpz_init(r1z); mpz_init(tx); mpz_init(tz);
    mpz_init(t1); mpz_init(t2); mpz_init(t3); mpz_init(t4);
    xdbl(r1x, r1z, px, pz, a24, n, t1, t2, t3);
    int top = 63 - __builtin_clzll(k);
    for (int b = top - 1; b >= 0; b--) {
        if ((k >> b) & 1ULL) {
            xadd(tx, tz, r0x, r0z, r1x, r1z, px, pz, n, t1, t2, t3, t4);
            mpz_set(r0x, tx); mpz_set(r0z, tz);
            xdbl(tx, tz, r1x, r1z, a24, n, t1, t2, t3);
            mpz_set(r1x, tx); mpz_set(r1z, tz);
        } else {
            xadd(tx, tz, r0x, r0z, r1x, r1z, px, pz, n, t1, t2, t3, t4);
            mpz_set(r1x, tx); mpz_set(r1z, tz);
            xdbl(tx, tz, r0x, r0z, a24, n, t1, t2, t3);
            mpz_set(r0x, tx); mpz_set(r0z, tz);
        }
    }
    mpz_set(rx, r0x); mpz_set(rz, r0z);
    mpz_clear(r0x); mpz_clear(r0z); mpz_clear(r1x); mpz_clear(r1z);
    mpz_clear(tx); mpz_clear(tz); mpz_clear(t1); mpz_clear(t2); mpz_clear(t3); mpz_clear(t4);
}

/* Suyama parametrization Montgomery ECM (finds 40-65 bit factors rapidly) */
static int ecm_one_curve(mpz_t factor, const mpz_t n, uint64_t sigma, const uint32_t *primes, size_t nprimes, uint32_t B1) {
    int ok = 0;
    mpz_t u, v, d, t1, t2, a24, x, z, g;
    mpz_init(u); mpz_init(v); mpz_init(d); mpz_init(t1); mpz_init(t2);
    mpz_init(a24); mpz_init(x); mpz_init(z); mpz_init(g);
    /* u = sigma^2 - 5, v = 4*sigma */
    mpz_set_ui(u, sigma); mpz_mul(u, u, u); mpz_sub_ui(u, u, 5); mpz_mod(u, u, n);
    mpz_set_ui(v, sigma); mpz_mul_ui(v, v, 4); mpz_mod(v, v, n);
    /* x = u^3, z = v^3 */
    mpz_powm_ui(x, u, 3, n);
    mpz_powm_ui(z, v, 3, n);
    /* a24 = (v - u)^3 * (3*u + v) / (16 * u^3 * v) mod n */
    mpz_sub(t1, v, u); mpz_powm_ui(t1, t1, 3, n);
    mpz_mul_ui(t2, u, 3); mpz_add(t2, t2, v); mpz_mul(t1, t1, t2); mpz_mod(t1, t1, n);
    mpz_mul(d, x, v); mpz_mul_ui(d, d, 16); mpz_mod(d, d, n);
    if (!mpz_invert(g, d, n)) {
        mpz_gcd(g, d, n);
        ok = (mpz_cmp_ui(g, 1) > 0 && mpz_cmp(g, n) < 0);
        if (ok) mpz_set(factor, g);
        goto done;
    }
    mpz_mul(a24, t1, g); mpz_mod(a24, a24, n);
    for (size_t i = 0; i < nprimes && primes[i] <= B1; i++) {
        uint64_t p = primes[i];
        uint64_t pk = p;
        while (pk <= B1 / p) pk *= p;
        xmul(x, z, x, z, pk, a24, n);
        if ((i & 31) == 31) {
            mpz_gcd(g, z, n);
            if (mpz_cmp_ui(g, 1) > 0 && mpz_cmp(g, n) < 0) {
                mpz_set(factor, g); ok = 1; goto done;
            }
            if (mpz_cmp(g, n) == 0) goto done;
        }
    }
    mpz_gcd(g, z, n);
    if (mpz_cmp_ui(g, 1) > 0 && mpz_cmp(g, n) < 0) { mpz_set(factor, g); ok = 1; }
done:
    mpz_clear(u); mpz_clear(v); mpz_clear(d); mpz_clear(t1); mpz_clear(t2);
    mpz_clear(a24); mpz_clear(x); mpz_clear(z); mpz_clear(g);
    return ok;
}

static int factor_smooth_rec(const mpz_t n_in, int max_bits, const uint32_t *primes, size_t nprimes,
                             mpz_t *out_facs, int *n_facs, int max_facs) {
    if (mpz_cmp_ui(n_in, 1) == 0) return 1;
    int bits = (int)mpz_sizeinbase(n_in, 2);
    if (mpz_probab_prime_p(n_in, 15) > 0) {
        if (bits > max_bits || *n_facs >= max_facs) return 0;
        mpz_init_set(out_facs[(*n_facs)++], n_in);
        return 1;
    }
    if (bits > 500) return 0; /* too large for fast ECM */
    mpz_t f, q;
    mpz_init(f); mpz_init(q);
    int split = pollard_pm1(f, n_in, primes, nprimes, 25000);
    if (!split) {
        int ncurves = (bits <= 150) ? 10 : (bits <= 280 ? 24 : 40);
        uint32_t b1 = (bits <= 150) ? 5000 : 16000;
        for (int c = 0; c < ncurves; c++) {
            if (ecm_one_curve(f, n_in, 11ULL + (uint64_t)c * 1009ULL, primes, nprimes, b1)) {
                split = 1;
                break;
            }
        }
    }
    int ok = 0;
    if (split) {
        mpz_divexact(q, n_in, f);
        ok = factor_smooth_rec(f, max_bits, primes, nprimes, out_facs, n_facs, max_facs) &&
             factor_smooth_rec(q, max_bits, primes, nprimes, out_facs, n_facs, max_facs);
    }
    mpz_clear(f); mpz_clear(q);
    return ok;
}

static int run_self_test(void) {
    /* 1. Verify Cantor-Zassenhaus root-finding matches brute-force across degrees 0..6 and primes up to 80000 */
    const uint32_t test_primes[] = {2, 3, 5, 7, 17, 31, 37, 101, 257, 1009, 10007, 79999};
    uint64_t rng = 0x123456789abcdef0ULL;
    for (size_t pi = 0; pi < sizeof(test_primes) / sizeof(test_primes[0]); pi++) {
        uint32_t p = test_primes[pi];
        int n_cases = (p <= 1009) ? 16 : 3;
        for (int tc = 0; tc < n_cases; tc++) {
            uint64_t cm[7];
            for (int k = 0; k < 7; k++) {
                rng = rng * 6364136223846793005ULL + 1ULL;
                cm[k] = (rng >> 32) % p;
            }
            if (tc == 0) cm[6] = 0; /* projective root test case */
            if (tc == 1) { /* multiple-root + degree-drop test case */
                cm[6] = 0; cm[5] = 0; cm[4] = 1; cm[3] = (p - 2) % p; cm[2] = 1; cm[1] = 0; cm[0] = 0;
            }
            uint32_t cz_r[6] = {0};
            int n_cz = find_roots_fp(cm, p, cz_r);
            uint32_t bf_r[6] = {0};
            int n_bf = 0;
            for (uint32_t r = 0; r < p; r++) {
                uint64_t val = cm[6];
                for (int k = 5; k >= 0; k--) val = (val * r + cm[k]) % p;
                if (val == 0 && n_bf < 6) bf_r[n_bf++] = r;
            }
            if (n_cz != n_bf) {
                fprintf(stderr, "FAIL: root count mismatch for p=%u tc=%d (cz=%d bf=%d)\n", p, tc, n_cz, n_bf);
                return 1;
            }
            for (int i = 0; i < n_cz; i++) {
                if (cz_r[i] != bf_r[i]) {
                    fprintf(stderr, "FAIL: root[%d] mismatch for p=%u tc=%d (%u != %u)\n", i, p, tc, cz_r[i], bf_r[i]);
                    return 1;
                }
            }
        }
    }
    printf("[PASS] init_split_sieve Cantor-Zassenhaus root finder & projective checks verified!\n");
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--self-test") == 0) {
        return run_self_test();
    }
    int max_bits = 62, thresh_bits = 190;
    uint32_t B1 = 30000, U_MAX = 65536, V_MAX = 4096;
    if (scanf("%d %u %u %u %d", &max_bits, &B1, &U_MAX, &V_MAX, &thresh_bits) != 5) {
        fprintf(stderr, "bad header\n"); return 2;
    }
    mpz_t c[7];
    for (int i = 0; i < 7; i++) {
        mpz_init(c[i]);
        if (gmp_scanf("%Zd", c[i]) != 1) {
            fprintf(stderr, "bad coeff %d\n", i);
            for (int j = 0; j <= i; j++) mpz_clear(c[j]);
            return 2;
        }
    }
    /* Sieve primes up to max(B1, 30000) */
    uint32_t PMAX = (B1 > 30000 ? B1 : 30000);
    uint8_t *is_comp = calloc(PMAX + 1, 1);
    uint32_t *primes = malloc((PMAX / 4 + 1024) * sizeof(uint32_t));
    if (!is_comp || !primes) {
        fprintf(stderr, "out of memory\n");
        free(is_comp); free(primes);
        for (int j = 0; j < 7; j++) mpz_clear(c[j]);
        return 2;
    }
    size_t nprimes = 0;
    for (uint32_t i = 2; i <= PMAX; i++) {
        if (!is_comp[i]) {
            primes[nprimes++] = i;
            if ((uint64_t)i * i <= PMAX)
                for (uint32_t j = i * i; j <= PMAX; j += i) is_comp[j] = 1;
        }
    }
    free(is_comp);

    /* Find all affine + projective roots of R(u, v) == 0 mod p for primes p <= B1 (OpenMP parallel) */
    size_t n_sieve_p = 0;
    while (n_sieve_p < nprimes && primes[n_sieve_p] <= B1) n_sieve_p++;
    size_t roots_cap = (n_sieve_p * 6 + 1024);
    RootEntry *roots = malloc(roots_cap * sizeof(RootEntry));
    size_t proj_cap = 1024;
    ProjEntry *proj_primes = malloc(proj_cap * sizeof(ProjEntry));
    if (!roots || !proj_primes) {
        fprintf(stderr, "out of memory\n");
        free(roots); free(proj_primes); free(primes);
        for (int j = 0; j < 7; j++) mpz_clear(c[j]);
        return 2;
    }
    size_t nroots = 0;
    size_t nproj = 0;
    #pragma omp parallel
    {
        RootEntry *local = malloc(65536 * sizeof(RootEntry));
        ProjEntry *local_proj = malloc(1024 * sizeof(ProjEntry));
        if (!local || !local_proj) { fprintf(stderr, "out of memory\n"); abort(); }
        size_t nloc = 0, cap = 65536;
        size_t nploc = 0, pcap = 1024;
        #pragma omp for schedule(dynamic, 32)
        for (size_t idx = 0; idx < n_sieve_p; idx++) {
            uint32_t p = primes[idx];
            uint64_t cm[7];
            int all_zero = 1;
            for (int k = 0; k < 7; k++) {
                cm[k] = mpz_fdiv_ui(c[k], p);
                if (cm[k] != 0) all_zero = 0;
            }
            /* Skip content primes dividing all coeffs (avoids p roots + uint16_t overflow) */
            if (all_zero) continue;
            uint16_t lp = (uint16_t)llround(16.0 * log2((double)p));
            if (cm[6] == 0) {
                if (nploc == pcap) {
                    pcap *= 2;
                    ProjEntry *tmp = realloc(local_proj, pcap * sizeof(ProjEntry));
                    if (!tmp) { fprintf(stderr, "out of memory\n"); abort(); }
                    local_proj = tmp;
                }
                local_proj[nploc++] = (ProjEntry){p, lp};
            }
            uint32_t r_arr[6];
            int nr = find_roots_fp(cm, p, r_arr);
            for (int ri = 0; ri < nr; ri++) {
                if (nloc == cap) {
                    cap *= 2;
                    RootEntry *tmp = realloc(local, cap * sizeof(RootEntry));
                    if (!tmp) { fprintf(stderr, "out of memory\n"); abort(); }
                    local = tmp;
                }
                local[nloc++] = (RootEntry){p, r_arr[ri], lp};
            }
        }
        #pragma omp critical
        {
            if (nroots + nloc > roots_cap) {
                while (nroots + nloc > roots_cap) roots_cap *= 2;
                RootEntry *tmp = realloc(roots, roots_cap * sizeof(RootEntry));
                if (!tmp) { fprintf(stderr, "out of memory\n"); abort(); }
                roots = tmp;
            }
            memcpy(roots + nroots, local, nloc * sizeof(RootEntry));
            nroots += nloc;
            if (nproj + nploc > proj_cap) {
                while (nproj + nploc > proj_cap) proj_cap *= 2;
                ProjEntry *tmp = realloc(proj_primes, proj_cap * sizeof(ProjEntry));
                if (!tmp) { fprintf(stderr, "out of memory\n"); abort(); }
                proj_primes = tmp;
            }
            memcpy(proj_primes + nproj, local_proj, nploc * sizeof(ProjEntry));
            nproj += nploc;
        }
        free(local);
        free(local_proj);
    }
    if (nproj > 1) qsort(proj_primes, nproj, sizeof(ProjEntry), cmp_proj_entry);

    _Atomic int found = 0;
    uint16_t thresh_x16 = (uint16_t)(thresh_bits * 16);
    size_t span = (size_t)(2 * U_MAX + 1);
    uint64_t n_surv = 0;
    uint16_t max_acc = 0;

    #pragma omp parallel
    {
        uint16_t *acc = malloc(span * sizeof(uint16_t));
        if (!acc) { fprintf(stderr, "out of memory\n"); abort(); }
        uint16_t lmax = 0;
        uint64_t lsurv = 0;
        mpz_t val;
        mpz_init(val);
        #pragma omp for schedule(dynamic, 4)
        for (uint32_t v = 1; v <= V_MAX; v++) {
            if (atomic_load_explicit(&found, memory_order_relaxed) >= 4) continue;
            uint32_t row_bonus = 0;
            for (size_t i = 0; i < nproj; i++) {
                if (proj_primes[i].p > v) break;
                if (v % proj_primes[i].p == 0) row_bonus += proj_primes[i].logp;
            }
            memset(acc, 0, span * sizeof(uint16_t));
            for (size_t i = 0; i < nroots; i++) {
                uint32_t p = roots[i].p;
                uint16_t lp = roots[i].logp;
                /* u == v * r (mod p) => (u + U_MAX) == (v * r + U_MAX) (mod p) */
                uint32_t start = (uint32_t)(((uint64_t)v * roots[i].r + U_MAX) % p);
                for (size_t pos = start; pos < span; pos += p) acc[pos] += lp;
            }
            for (size_t pos = 0; pos < span; pos++) {
                if (atomic_load_explicit(&found, memory_order_relaxed) >= 4) break;
                uint32_t tot = (uint32_t)acc[pos] + row_bonus;
                if (tot > lmax) lmax = (uint16_t)(tot > 65535u ? 65535u : tot);
                if (tot < thresh_x16) continue;
                int64_t u = (int64_t)pos - (int64_t)U_MAX;
                if (u == 0) continue;
                uint32_t au = (uint32_t)(u < 0 ? -u : u);
                if (gcd_u32(au, v) != 1) continue;
                lsurv++;
                eval_homog(val, c, u, v);
                if (mpz_sgn(val) == 0) continue;
                mpz_t facs[256];
                int nfacs = 0;
                int overflow = 0;
                /* Divide out small primes <= B1 (record each distinct prime once) */
                for (size_t i = 0; i < n_sieve_p; i++) {
                    uint32_t p = primes[i];
                    if (mpz_divisible_ui_p(val, p)) {
                        while (mpz_divisible_ui_p(val, p)) mpz_divexact_ui(val, val, p);
                        if (nfacs < 256) mpz_init_set_ui(facs[nfacs++], p);
                        else overflow = 1;
                    }
                }
                int ok = !overflow && factor_smooth_rec(val, max_bits, primes, nprimes, facs, &nfacs, 256);
                if (ok) {
                    #pragma omp critical
                    {
                        if (atomic_load_explicit(&found, memory_order_relaxed) < 4) {
                            atomic_fetch_add_explicit(&found, 1, memory_order_relaxed);
                            printf("HIT %lld %u", (long long)u, v);
                            for (int k = 0; k < nfacs; k++) gmp_printf(" %Zd", facs[k]);
                            printf("\n");
                            fflush(stdout);
                        }
                    }
                }
                for (int k = 0; k < nfacs; k++) mpz_clear(facs[k]);
            }
        }
        mpz_clear(val);
        free(acc);
        #pragma omp critical
        {
            if (lmax > max_acc) max_acc = lmax;
            n_surv += lsurv;
        }
    }
    int total_found = atomic_load_explicit(&found, memory_order_relaxed);
    fprintf(stderr, "init_split_sieve: nroots=%zu nproj=%zu max_bits_sieved=%.1f survivors=%llu found=%d\n",
            nroots, nproj, max_acc / 16.0, (unsigned long long)n_surv, total_found);

    free(proj_primes);
    free(roots);
    free(primes);
    for (int i = 0; i < 7; i++) mpz_clear(c[i]);
    return total_found > 0 ? 0 : 1;
}
