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
#include <omp.h>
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

static uint32_t gcd_u32(uint32_t a, uint32_t b) {
    while (b) { uint32_t t = a % b; a = b; b = t; }
    return a;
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

int main(void) {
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

    /* Find all roots r of R(r) == 0 mod p for primes p <= B1 (OpenMP parallel) */
    size_t n_sieve_p = 0;
    while (n_sieve_p < nprimes && primes[n_sieve_p] <= B1) n_sieve_p++;
    size_t roots_cap = (n_sieve_p * 6 + 1024);
    RootEntry *roots = malloc(roots_cap * sizeof(RootEntry));
    if (!roots) {
        fprintf(stderr, "out of memory\n");
        free(primes);
        for (int j = 0; j < 7; j++) mpz_clear(c[j]);
        return 2;
    }
    size_t nroots = 0;
    #pragma omp parallel
    {
        RootEntry *local = malloc(65536 * sizeof(RootEntry));
        if (!local) { fprintf(stderr, "out of memory\n"); abort(); }
        size_t nloc = 0, cap = 65536;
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
            for (uint32_t r = 0; r < p; r++) {
                uint64_t val = cm[6];
                val = (val * r + cm[5]) % p;
                val = (val * r + cm[4]) % p;
                val = (val * r + cm[3]) % p;
                val = (val * r + cm[2]) % p;
                val = (val * r + cm[1]) % p;
                val = (val * r + cm[0]) % p;
                if (val == 0) {
                    if (nloc == cap) {
                        cap *= 2;
                        RootEntry *tmp = realloc(local, cap * sizeof(RootEntry));
                        if (!tmp) { fprintf(stderr, "out of memory\n"); abort(); }
                        local = tmp;
                    }
                    local[nloc++] = (RootEntry){p, r, lp};
                }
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
        }
        free(local);
    }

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
                if (acc[pos] > lmax) lmax = acc[pos];
                if (acc[pos] < thresh_x16) continue;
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
    fprintf(stderr, "init_split_sieve: nroots=%zu max_bits_sieved=%.1f survivors=%llu found=%d\n",
            nroots, max_acc / 16.0, (unsigned long long)n_surv, total_found);

    free(roots);
    free(primes);
    for (int i = 0; i < 7; i++) mpz_clear(c[i]);
    return total_found > 0 ? 0 : 1;
}
