#include "descent_sieve_cuda.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace {

static constexpr uint64_t M_PARAM_GPU = 4405882775696979190ULL;
static constexpr int MAX_PRIMES_8192 = 1028;

__constant__ uint32_t c_primes[MAX_PRIMES_8192];
__constant__ uint64_t c_pinv[MAX_PRIMES_8192]; // floor((2^64 - 1) / p) == floor(2^64 / p) for odd p
__constant__ int c_n_primes_2048;
__constant__ int c_n_primes_8192;
__constant__ int64_t c_basis[36];

static std::mutex g_primes_mu;
static std::unordered_set<int> g_primes_devs;

static bool init_primes_const(int cur_dev) {
    std::lock_guard<std::mutex> lk(g_primes_mu);
    if (g_primes_devs.count(cur_dev) != 0) return true;
    uint32_t primes[MAX_PRIMES_8192];
    uint64_t pinv[MAX_PRIMES_8192];
    int n8192 = 0, n2048 = 0;
    for (uint32_t p = 3; p <= 8192; p += 2) {
        bool isp = true;
        for (uint32_t d = 3; d * d <= p; d += 2) {
            if (p % d == 0) { isp = false; break; }
        }
        if (isp) {
            primes[n8192] = p;
            pinv[n8192] = (uint64_t)((((unsigned __int128)1 << 64) - 1) / p);
            ++n8192;
            if (p <= 2048) n2048 = n8192;
        }
    }
    if (cudaMemcpyToSymbol(c_primes, primes, (size_t)n8192 * sizeof(uint32_t)) != cudaSuccess ||
        cudaMemcpyToSymbol(c_pinv, pinv, (size_t)n8192 * sizeof(uint64_t)) != cudaSuccess ||
        cudaMemcpyToSymbol(c_n_primes_2048, &n2048, sizeof(int)) != cudaSuccess ||
        cudaMemcpyToSymbol(c_n_primes_8192, &n8192, sizeof(int)) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    g_primes_devs.insert(cur_dev);
    return true;
}

// ---------------- Fixed-width multi-limb unsigned integers ----------------
template <int NL>
struct ULimb {
    uint64_t w[NL];
};

template <int NL>
__device__ __forceinline__ void ul_zero(ULimb<NL>& a) {
    #pragma unroll
    for (int i = 0; i < NL; ++i) a.w[i] = 0;
}

template <int NL>
__device__ __forceinline__ bool ul_is_zero(const ULimb<NL>& a) {
    uint64_t acc = 0;
    #pragma unroll
    for (int i = 0; i < NL; ++i) acc |= a.w[i];
    return acc == 0;
}

template <int NL>
__device__ __forceinline__ bool ul_is_one(const ULimb<NL>& a) {
    if (a.w[0] != 1) return false;
    uint64_t acc = 0;
    #pragma unroll
    for (int i = 1; i < NL; ++i) acc |= a.w[i];
    return acc == 0;
}

template <int NL>
__device__ __forceinline__ bool ul_eq(const ULimb<NL>& a, const ULimb<NL>& b) {
    uint64_t acc = 0;
    #pragma unroll
    for (int i = 0; i < NL; ++i) acc |= (a.w[i] ^ b.w[i]);
    return acc == 0;
}

template <int NL>
__device__ __forceinline__ int ul_cmp(const ULimb<NL>& a, const ULimb<NL>& b) {
    for (int i = NL - 1; i >= 0; --i) {
        if (a.w[i] != b.w[i]) return (a.w[i] > b.w[i]) ? 1 : -1;
    }
    return 0;
}

template <int NL>
__device__ __forceinline__ uint64_t ul_add(ULimb<NL>& out, const ULimb<NL>& a, const ULimb<NL>& b) {
    unsigned __int128 c = 0;
    #pragma unroll
    for (int i = 0; i < NL; ++i) {
        c += (unsigned __int128)a.w[i] + b.w[i];
        out.w[i] = (uint64_t)c;
        c >>= 64;
    }
    return (uint64_t)c;
}

template <int NL>
__device__ __forceinline__ uint64_t ul_sub(ULimb<NL>& out, const ULimb<NL>& a, const ULimb<NL>& b) {
    uint64_t borrow = 0;
    #pragma unroll
    for (int i = 0; i < NL; ++i) {
        uint64_t ai = a.w[i];
        uint64_t bi = b.w[i];
        uint64_t d1 = ai - bi;
        uint64_t b1 = (ai < bi) ? 1ULL : 0ULL;
        uint64_t d2 = d1 - borrow;
        uint64_t b2 = (d1 < borrow) ? 1ULL : 0ULL;
        out.w[i] = d2;
        borrow = b1 | b2;
    }
    return borrow;
}

template <int NL>
__device__ __forceinline__ int ul_bits(const ULimb<NL>& a) {
    for (int i = NL - 1; i >= 0; --i) {
        if (a.w[i] != 0) {
            return i * 64 + (64 - __clzll((long long)a.w[i]));
        }
    }
    return 0;
}

template <int NL>
__device__ __forceinline__ int ul_ctz(const ULimb<NL>& a) {
    for (int i = 0; i < NL; ++i) {
        if (a.w[i] != 0) {
            return i * 64 + (__ffsll((long long)a.w[i]) - 1);
        }
    }
    return NL * 64;
}

template <int NL>
__device__ __forceinline__ void ul_shr(ULimb<NL>& a, int shift) {
    if (shift <= 0) return;
    int ws = shift >> 6;
    int bs = shift & 63;
    if (ws >= NL) { ul_zero(a); return; }
    for (int i = 0; i < NL; ++i) {
        uint64_t lo = (i + ws < NL) ? a.w[i + ws] : 0ULL;
        uint64_t hi = (bs > 0 && i + ws + 1 < NL) ? a.w[i + ws + 1] : 0ULL;
        a.w[i] = (bs == 0) ? lo : ((lo >> bs) | (hi << (64 - bs)));
    }
}

template <int NL>
__device__ __forceinline__ void ul_shl1(ULimb<NL>& a) {
    uint64_t c = 0;
    #pragma unroll
    for (int i = 0; i < NL; ++i) {
        uint64_t nc = a.w[i] >> 63;
        a.w[i] = (a.w[i] << 1) | c;
        c = nc;
    }
}

template <int NL>
__device__ __forceinline__ int ul_get_bit(const ULimb<NL>& a, int bit) {
    return (int)((a.w[bit >> 6] >> (bit & 63)) & 1ULL);
}

template <int NL>
__device__ __forceinline__ void ul_set_bit(ULimb<NL>& a, int bit) {
    a.w[bit >> 6] |= (1ULL << (bit & 63));
}

template <int NL>
__device__ __noinline__ ULimb<NL> ul_gcd(ULimb<NL> u, ULimb<NL> v) {
    if (ul_is_zero(u)) return v;
    if (ul_is_zero(v)) return u;
    int su = ul_ctz(u);
    int sv = ul_ctz(v);
    int k = (su < sv) ? su : sv;
    ul_shr(u, su);
    ul_shr(v, sv);
    for (int iter = 0; iter < NL * 128 + 16; ++iter) {
        int c = ul_cmp(u, v);
        if (c == 0) break;
        if (c > 0) {
            ul_sub(u, u, v);
            int s = ul_ctz(u);
            ul_shr(u, s);
        } else {
            ul_sub(v, v, u);
            int s = ul_ctz(v);
            ul_shr(v, s);
        }
    }
    // Shift left by k
    while (k-- > 0) ul_shl1(u);
    return u;
}

template <int NL>
__device__ __noinline__ void ul_divmod(const ULimb<NL>& num, const ULimb<NL>& den, ULimb<NL>& quo, ULimb<NL>& rem) {
    ul_zero(quo);
    ul_zero(rem);
    int nb = ul_bits(num);
    for (int i = nb - 1; i >= 0; --i) {
        ul_shl1(rem);
        rem.w[0] |= (uint64_t)ul_get_bit(num, i);
        if (ul_cmp(rem, den) >= 0) {
            ul_sub(rem, rem, den);
            ul_set_bit(quo, i);
        }
    }
}

// ---------------- Signed 256-bit and 384-bit for exact k3_norm ----------------
struct S256 {
    int neg;
    ULimb<4> mag;
};

struct S384 {
    int neg;
    ULimb<6> mag;
};

__device__ __forceinline__ void i128_to_sign_mag(__int128 x, int& neg, uint64_t& lo, uint64_t& hi) {
    unsigned __int128 ux;
    if (x < 0) {
        neg = 1;
        ux = (unsigned __int128)(-(x + 1)) + 1;
    } else {
        neg = 0;
        ux = (unsigned __int128)x;
    }
    lo = (uint64_t)ux;
    hi = (uint64_t)(ux >> 64);
}

__device__ __forceinline__ S256 mul_i128_to_s256(__int128 a, __int128 b) {
    S256 r;
    int na, nb;
    uint64_t a0, a1, b0, b1;
    i128_to_sign_mag(a, na, a0, a1);
    i128_to_sign_mag(b, nb, b0, b1);
    r.neg = na ^ nb;
    unsigned __int128 p00 = (unsigned __int128)a0 * b0;
    unsigned __int128 p01 = (unsigned __int128)a0 * b1;
    unsigned __int128 p10 = (unsigned __int128)a1 * b0;
    unsigned __int128 p11 = (unsigned __int128)a1 * b1;

    r.mag.w[0] = (uint64_t)p00;
    unsigned __int128 mid = (p00 >> 64) + (uint64_t)p01 + (uint64_t)p10;
    r.mag.w[1] = (uint64_t)mid;
    unsigned __int128 hi = (mid >> 64) + (p01 >> 64) + (p10 >> 64) + (uint64_t)p11;
    r.mag.w[2] = (uint64_t)hi;
    r.mag.w[3] = (uint64_t)((hi >> 64) + (p11 >> 64));
    if (ul_is_zero(r.mag)) r.neg = 0;
    return r;
}

__device__ __forceinline__ S256 s256_sub(const S256& a, const S256& b) {
    S256 r;
    int bneg = b.neg ^ 1;
    if (a.neg == bneg) {
        r.neg = a.neg;
        ul_add(r.mag, a.mag, b.mag);
    } else {
        int c = ul_cmp(a.mag, b.mag);
        if (c >= 0) {
            r.neg = a.neg;
            ul_sub(r.mag, a.mag, b.mag);
        } else {
            r.neg = bneg;
            ul_sub(r.mag, b.mag, a.mag);
        }
    }
    if (ul_is_zero(r.mag)) r.neg = 0;
    return r;
}

__device__ __forceinline__ S384 mul_i128_s256_to_s384(__int128 a, const S256& b) {
    S384 r;
    ul_zero(r.mag);
    int na;
    uint64_t a0, a1;
    i128_to_sign_mag(a, na, a0, a1);
    r.neg = na ^ b.neg;

    // mag = (a0 + a1*2^64) * b.mag
    unsigned __int128 c = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        c += (unsigned __int128)b.mag.w[i] * a0;
        r.mag.w[i] = (uint64_t)c;
        c >>= 64;
    }
    r.mag.w[4] = (uint64_t)c;

    c = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        c += (unsigned __int128)b.mag.w[i] * a1 + r.mag.w[i + 1];
        r.mag.w[i + 1] = (uint64_t)c;
        c >>= 64;
    }
    r.mag.w[5] = (uint64_t)c;
    if (ul_is_zero(r.mag)) r.neg = 0;
    return r;
}

__device__ __forceinline__ S384 s384_add(const S384& a, const S384& b) {
    S384 r;
    if (a.neg == b.neg) {
        r.neg = a.neg;
        ul_add(r.mag, a.mag, b.mag);
    } else {
        int c = ul_cmp(a.mag, b.mag);
        if (c >= 0) {
            r.neg = a.neg;
            ul_sub(r.mag, a.mag, b.mag);
        } else {
            r.neg = b.neg;
            ul_sub(r.mag, b.mag, a.mag);
        }
    }
    if (ul_is_zero(r.mag)) r.neg = 0;
    return r;
}

__device__ __forceinline__ void k3_mul_i128(__int128 out[3], const __int128 u[3], const __int128 v[3]) {
    __int128 t0 = u[0] * v[0];
    __int128 t1 = u[0] * v[1] + u[1] * v[0];
    __int128 t2 = u[0] * v[2] + u[1] * v[1] + u[2] * v[0];
    __int128 t3 = u[1] * v[2] + u[2] * v[1];
    __int128 t4 = u[2] * v[2];
    out[0] = t0 + t3 - t4;
    out[1] = t1 + 2 * t3 - t4;
    out[2] = t2 - t3 + 3 * t4;
}

__device__ __forceinline__ ULimb<6> k3_norm_i128(const __int128 c[3]) {
    __int128 r0 = c[0], r1 = c[1], r2 = c[2];
    __int128 r3 = c[2];
    __int128 r4 = c[0] + 2 * c[2];
    __int128 r5 = c[1] - c[2];
    __int128 r6 = r5;
    __int128 r7 = 2 * c[1] - c[2];
    __int128 r8 = c[0] - c[1] + 3 * c[2];

    S256 d0 = s256_sub(mul_i128_to_s256(r4, r8), mul_i128_to_s256(r5, r7));
    S256 d1 = s256_sub(mul_i128_to_s256(r3, r8), mul_i128_to_s256(r5, r6));
    S256 d2 = s256_sub(mul_i128_to_s256(r3, r7), mul_i128_to_s256(r4, r6));

    S384 t0 = mul_i128_s256_to_s384(r0, d0);
    S384 t1 = mul_i128_s256_to_s384(r1, d1);
    t1.neg ^= 1;
    S384 t2 = mul_i128_s256_to_s384(r2, d2);
    S384 sum = s384_add(s384_add(t0, t1), t2);
    return sum.mag;
}

// Divide ULimb<6> by 128-bit q; returns true iff exact (rem == 0)
__device__ __noinline__ bool u384_divexact_u128(ULimb<6>& n, uint64_t q_lo, uint64_t q_hi) {
    if (q_hi == 0) {
        if (q_lo == 0) return false;
        ULimb<6> q;
        ul_zero(q);
        unsigned __int128 rem = 0;
        for (int i = 5; i >= 0; --i) {
            rem = (rem << 64) | n.w[i];
            q.w[i] = (uint64_t)(rem / q_lo);
            rem %= q_lo;
        }
        if (rem != 0) return false;
        n = q;
        return true;
    }
    ULimb<6> den, quo, rem;
    ul_zero(den);
    den.w[0] = q_lo;
    den.w[1] = q_hi;
    ul_divmod(n, den, quo, rem);
    if (!ul_is_zero(rem)) return false;
    n = quo;
    return true;
}

__device__ __forceinline__ uint64_t fast_mod_p(uint64_t x, uint32_t p, uint64_t inv) {
    uint64_t q = __umul64hi(x, inv);
    uint64_t r = x - q * p;
    if (r >= p) r -= p;
    return r;
}
__device__ __forceinline__ uint64_t fast_divmod_p(uint64_t x, uint32_t p, uint64_t inv, uint64_t& r_out) {
    uint64_t q = __umul64hi(x, inv);
    uint64_t r = x - q * p;
    if (r >= p) { r -= p; ++q; }
    r_out = r;
    return q;
}

// Fast trial division of ULimb<6> by 2 and odd primes c_primes[0..n_primes-1]
__device__ __noinline__ void u384_trial_div(ULimb<6>& n, int n_primes) {
    if (ul_is_zero(n)) return;
    int tz = ul_ctz(n);
    if (tz > 0) ul_shr(n, tz);
    int nl = 6;
    while (nl > 1 && n.w[nl - 1] == 0) --nl;
    if (nl == 1 && n.w[0] <= 1) return;



    for (int pi = 0; pi < n_primes; ++pi) {
        uint32_t p = c_primes[pi];
        if (nl == 1 && n.w[0] < (uint64_t)p * p) break;
        uint64_t inv = c_pinv[pi];
        uint64_t rem = 0;
        for (int i = nl - 1; i >= 0; --i) {
            uint64_t w = n.w[i];
            rem = fast_mod_p((rem << 32) | (w >> 32), p, inv);
            rem = fast_mod_p((rem << 32) | (w & 0xffffffffULL), p, inv);
        }
        if (rem == 0) {
            do {
                uint64_t r2 = 0;
                for (int i = nl - 1; i >= 0; --i) {
                    uint64_t w = n.w[i];
                    uint64_t qhi = fast_divmod_p((r2 << 32) | (w >> 32), p, inv, r2);
                    uint64_t qlo = fast_divmod_p((r2 << 32) | (w & 0xffffffffULL), p, inv, r2);
                    n.w[i] = (qhi << 32) | qlo;
                }
                while (nl > 1 && n.w[nl - 1] == 0) --nl;
                uint64_t r3 = 0;
                for (int i = nl - 1; i >= 0; --i) {
                    uint64_t w = n.w[i];
                    r3 = fast_mod_p((r3 << 32) | (w >> 32), p, inv);
                    r3 = fast_mod_p((r3 << 32) | (w & 0xffffffffULL), p, inv);
                }
                if (r3 != 0) break;
            } while (true);
            if (nl == 1 && n.w[0] <= 1) break;
        }
    }
}

// ---------------- 64-bit exact MR & Brent Pollard-rho ----------------
__device__ __forceinline__ uint64_t gcd64(uint64_t a, uint64_t b) {
    while (b) { uint64_t t = a % b; a = b; b = t; }
    return a;
}

__device__ __forceinline__ uint64_t mulmod64(uint64_t a, uint64_t b, uint64_t m) {
    return (uint64_t)(((unsigned __int128)a * b) % m);
}

__device__ __forceinline__ uint64_t powmod64(uint64_t a, uint64_t e, uint64_t m) {
    uint64_t r = 1 % m;
    a %= m;
    while (e) {
        if (e & 1) r = mulmod64(r, a, m);
        a = mulmod64(a, a, m);
        e >>= 1;
    }
    return r;
}

__device__ __noinline__ bool is_prime_u64(uint64_t n) {
    if (n < 2) return false;
    if (n == 2 || n == 3 || n == 5) return true;
    if ((n & 1) == 0 || n % 3 == 0 || n % 5 == 0) return false;
    uint64_t d = n - 1;
    int s = __ffsll((long long)d) - 1;
    d >>= s;
    const uint64_t bases[7] = {2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL};
    for (int bi = 0; bi < 7; ++bi) {
        uint64_t a = bases[bi] % n;
        if (a == 0) continue;
        uint64_t x = powmod64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (int r = 1; r < s; ++r) {
            x = mulmod64(x, x, n);
            if (x == n - 1) { comp = false; break; }
        }
        if (comp) return false;
    }
    return true;
}

__device__ __forceinline__ uint64_t rho_step_u64(uint64_t y, uint64_t c_mod, uint64_t n) {
    uint64_t sq = mulmod64(y, y, n);
    return (sq >= n - c_mod) ? (sq - (n - c_mod)) : (sq + c_mod);
}

__device__ __noinline__ uint64_t brent_rho_u64(uint64_t n, int max_steps) {
    if (n <= 2) return 0;
    if ((n & 1ULL) == 0) return 2;
    for (uint64_t c = 1; c <= 5; ++c) {
        uint64_t cm = c % n;
        uint64_t y = 2 % n, r = 1, q = 1, g = 1, ys = 0, x = 0;
        int steps = 0;
        while (g == 1 && steps < max_steps) {
            x = y;
            for (uint64_t i = 0; i < r && steps < max_steps; ++i) {
                y = rho_step_u64(y, cm, n);
                ++steps;
            }
            uint64_t k = 0;
            while (k < r && g == 1 && steps < max_steps) {
                ys = y;
                uint64_t lim = (r - k < 64ULL) ? (r - k) : 64ULL;
                for (uint64_t i = 0; i < lim; ++i) {
                    y = rho_step_u64(y, cm, n);
                    uint64_t diff = (x > y) ? (x - y) : (y - x);
                    q = mulmod64(q, diff ? diff : 1, n);
                }
                g = gcd64(q, n);
                k += lim;
                steps += (int)lim;
            }
            r <<= 1;
        }
        if (g == n) {
            do {
                ys = rho_step_u64(ys, cm, n);
                uint64_t diff = (x > ys) ? (x - ys) : (ys - x);
                g = gcd64(diff, n);
            } while (g == 1);
        }
        if (g > 1 && g < n) return g;
    }
    return 0;
}

// ---------------- Multi-limb Montgomery Arithmetic (NL = 2, 3, 4) ----------------
template <int NL>
struct Mont {
    ULimb<NL> mod;
    ULimb<NL> r1;   // R mod N
    ULimb<NL> neg1; // (N - 1) * R mod N
    uint64_t n0inv;

    __device__ void init(const ULimb<NL>& m) {
        mod = m;
        uint64_t inv = 1;
        #pragma unroll
        for (int i = 0; i < 6; ++i) inv *= 2ULL - mod.w[0] * inv;
        n0inv = -inv;

        // r1 = 2^(64*NL) mod mod
        ul_zero(r1);
        r1.w[0] = 1;
        for (int i = 0; i < NL * 64; ++i) {
            uint64_t carry = r1.w[NL - 1] >> 63;
            ul_shl1(r1);
            if (carry || ul_cmp(r1, mod) >= 0) ul_sub(r1, r1, mod);
        }
        ul_sub(neg1, mod, r1);
    }

    __device__ __forceinline__ ULimb<NL> add(const ULimb<NL>& a, const ULimb<NL>& b) const {
        ULimb<NL> r;
        uint64_t c = ul_add(r, a, b);
        if (c || ul_cmp(r, mod) >= 0) ul_sub(r, r, mod);
        return r;
    }

    __device__ __forceinline__ ULimb<NL> sub(const ULimb<NL>& a, const ULimb<NL>& b) const {
        ULimb<NL> r;
        if (ul_cmp(a, b) >= 0) {
            ul_sub(r, a, b);
        } else {
            ULimb<NL> d;
            ul_sub(d, b, a);
            ul_sub(r, mod, d);
        }
        return r;
    }

    __device__ __noinline__ ULimb<NL> mul(const ULimb<NL>& a, const ULimb<NL>& b) const {
        uint64_t t[NL + 2];
        #pragma unroll
        for (int i = 0; i < NL + 2; ++i) t[i] = 0;

        for (int i = 0; i < NL; ++i) {
            unsigned __int128 c = 0;
            #pragma unroll
            for (int j = 0; j < NL; ++j) {
                c += (unsigned __int128)a.w[j] * b.w[i] + t[j];
                t[j] = (uint64_t)c;
                c >>= 64;
            }
            c += t[NL];
            t[NL] = (uint64_t)c;
            t[NL + 1] = (uint64_t)(c >> 64);

            uint64_t m = t[0] * n0inv;
            c = (unsigned __int128)m * mod.w[0] + t[0];
            c >>= 64;
            #pragma unroll
            for (int j = 1; j < NL; ++j) {
                c += (unsigned __int128)m * mod.w[j] + t[j];
                t[j - 1] = (uint64_t)c;
                c >>= 64;
            }
            c += t[NL];
            t[NL - 1] = (uint64_t)c;
            t[NL] = t[NL + 1] + (uint64_t)(c >> 64);
        }
        ULimb<NL> res;
        #pragma unroll
        for (int i = 0; i < NL; ++i) res.w[i] = t[i];
        if (t[NL] || ul_cmp(res, mod) >= 0) ul_sub(res, res, mod);
        return res;
    }

    __device__ ULimb<NL> to_mont_small(uint32_t v) const {
        ULimb<NL> acc;
        ul_zero(acc);
        ULimb<NL> cur = r1;
        while (v) {
            if (v & 1U) acc = add(acc, cur);
            cur = add(cur, cur);
            v >>= 1;
        }
        return acc;
    }

    __device__ ULimb<NL> from_mont(const ULimb<NL>& a) const {
        ULimb<NL> one;
        ul_zero(one);
        one.w[0] = 1;
        return mul(a, one);
    }

    __device__ __noinline__ bool is_prp_base2() const {
        ULimb<NL> d = mod;
        d.w[0] -= 1; // mod is odd
        int s = ul_ctz(d);
        ul_shr(d, s);
        int dbits = ul_bits(d);

        ULimb<NL> base = add(r1, r1); // 2*R mod N
        ULimb<NL> x = r1;
        for (int i = dbits - 1; i >= 0; --i) {
            x = mul(x, x);
            if (ul_get_bit(d, i)) x = mul(x, base);
        }
        if (ul_eq(x, r1) || ul_eq(x, neg1)) return true;
        for (int r = 1; r < s; ++r) {
            x = mul(x, x);
            if (ul_eq(x, neg1)) return true;
        }
        return false;
    }

    __device__ ULimb<NL> pow_u32(ULimb<NL> base, uint32_t e) const {
        ULimb<NL> res = r1;
        while (e) {
            if (e & 1U) res = mul(res, base);
            base = mul(base, base);
            e >>= 1;
        }
        return res;
    }

    __device__ __noinline__ bool pm1(int n_primes_lim, uint32_t B1, ULimb<NL>& out_d) const {
        ULimb<NL> x = to_mont_small(3);
        // powers of 2 up to B1
        uint32_t pe2 = 2;
        while (pe2 * 2 <= B1) pe2 *= 2;
        x = pow_u32(x, pe2);

        for (int pi = 0; pi < n_primes_lim; ++pi) {
            uint32_t p = c_primes[pi];
            if (p > B1) break;
            uint32_t pe = p;
            while (pe <= B1 / p) pe *= p;
            x = pow_u32(x, pe);
            if ((pi & 31) == 31) {
                ULimb<NL> xm1 = sub(x, r1);
                ULimb<NL> g = ul_gcd(from_mont(xm1), mod);
                if (!ul_is_one(g)) {
                    if (ul_cmp(g, mod) < 0) { out_d = g; return true; }
                    return false;
                }
            }
        }
        ULimb<NL> xm1 = sub(x, r1);
        ULimb<NL> g = ul_gcd(from_mont(xm1), mod);
        if (!ul_is_one(g) && ul_cmp(g, mod) < 0) { out_d = g; return true; }
        return false;
    }

    __device__ __noinline__ bool brent_rho(int max_steps, ULimb<NL>& out_d) const {
        for (uint32_t c_val = 1; c_val <= 1; ++c_val) {
            ULimb<NL> c = to_mont_small(c_val);
            ULimb<NL> y = to_mont_small(2);
            ULimb<NL> x = y, ys = y;
            ULimb<NL> q = r1;
            int r = 1;
            int steps = 0;
            ULimb<NL> g;
            ul_zero(g); g.w[0] = 1;

            while (ul_is_one(g) && steps < max_steps) {
                x = y;
                for (int i = 0; i < r && steps < max_steps; ++i) {
                    y = add(mul(y, y), c);
                    ++steps;
                }
                int k = 0;
                while (k < r && ul_is_one(g) && steps < max_steps) {
                    ys = y;
                    int lim = (r - k < 32) ? (r - k) : 32;
                    for (int i = 0; i < lim; ++i) {
                        y = add(mul(y, y), c);
                        ULimb<NL> diff = (ul_cmp(x, y) >= 0) ? sub(x, y) : sub(y, x);
                        if (!ul_is_zero(diff)) q = mul(q, diff);
                    }
                    g = ul_gcd(from_mont(q), mod);
                    k += lim;
                    steps += lim;
                }
                r <<= 1;
            }
            if (ul_eq(g, mod)) {
                int bt = 0;
                do {
                    ys = add(mul(ys, ys), c);
                    ULimb<NL> diff = (ul_cmp(x, ys) >= 0) ? sub(x, ys) : sub(ys, x);
                    g = ul_gcd(from_mont(diff), mod);
                    ++bt;
                } while (ul_is_one(g) && bt < 64);
            }
            if (!ul_is_one(g) && ul_cmp(g, mod) < 0) {
                out_d = g;
                return true;
            }
        }
        return false;
    }

    __device__ __noinline__ void ecm_xdbl(const ULimb<NL>& Px, const ULimb<NL>& Pz,
                                           const ULimb<NL>& a24, ULimb<NL>& Rx, ULimb<NL>& Rz) const {
        ULimb<NL> u = add(Px, Pz); u = mul(u, u);
        ULimb<NL> v = sub(Px, Pz); v = mul(v, v);
        ULimb<NL> diff = sub(u, v);
        Rx = mul(u, v);
        Rz = mul(diff, add(v, mul(a24, diff)));
    }

    __device__ __noinline__ void ecm_xadd(const ULimb<NL>& Px, const ULimb<NL>& Pz,
                                           const ULimb<NL>& Qx, const ULimb<NL>& Qz,
                                           const ULimb<NL>& Dx, const ULimb<NL>& Dz,
                                           ULimb<NL>& Rx, ULimb<NL>& Rz) const {
        ULimb<NL> u = mul(sub(Px, Pz), add(Qx, Qz));
        ULimb<NL> v = mul(add(Px, Pz), sub(Qx, Qz));
        ULimb<NL> upv = add(u, v);
        ULimb<NL> umv = sub(u, v);
        Rx = mul(Dz, mul(upv, upv));
        Rz = mul(Dx, mul(umv, umv));
    }

    __device__ __noinline__ bool ecm_stage1(int n_primes_lim, uint32_t B1, int n_curves, ULimb<NL>& out_d) const {
        const uint32_t a24_seeds[6] = {17U, 29U, 43U, 61U, 79U, 101U};
        for (int ci = 0; ci < n_curves && ci < 6; ++ci) {
            ULimb<NL> a24 = to_mont_small(a24_seeds[ci]);
            ULimb<NL> X = to_mont_small(2U + (uint32_t)ci);
            ULimb<NL> Z = r1;

            for (int step = -1; step < n_primes_lim; ++step) {
                uint32_t pe;
                if (step < 0) {
                    pe = 2;
                    while (pe * 2 <= B1) pe *= 2;
                } else {
                    uint32_t pr = c_primes[step];
                    if (pr > B1) break;
                    pe = pr;
                    while (pe <= B1 / pr) pe *= pr;
                }
                if (pe <= 1) continue;
                ULimb<NL> R0x = X, R0z = Z, R1x, R1z;
                ecm_xdbl(X, Z, a24, R1x, R1z);
                int top = 31 - __clz(pe);
                for (int b = top - 1; b >= 0; --b) {
                    ULimb<NL> n0x, n0z, n1x, n1z;
                    if ((pe >> b) & 1U) {
                        ecm_xadd(R0x, R0z, R1x, R1z, X, Z, n0x, n0z);
                        ecm_xdbl(R1x, R1z, a24, n1x, n1z);
                    } else {
                        ecm_xdbl(R0x, R0z, a24, n0x, n0z);
                        ecm_xadd(R0x, R0z, R1x, R1z, X, Z, n1x, n1z);
                    }
                    R0x = n0x; R0z = n0z; R1x = n1x; R1z = n1z;
                }
                X = R0x; Z = R0z;
            }
            ULimb<NL> g = ul_gcd(from_mont(Z), mod);
            if (!ul_is_one(g) && ul_cmp(g, mod) < 0) {
                out_d = g;
                return true;
            }
        }
        return false;
    }
};

// Returns: 0 = definitely NOT smooth, 1 = smooth, 2 = maybe (unsplit composite, pass to CPU)
template <bool TRY_PM1>
__device__ __noinline__ int gpu_check_smooth(const ULimb<6>& n_in, int max_p_bits, int rho_steps, bool allow_cpu_fallback) {
    int nb0 = ul_bits(n_in);
    if (nb0 == 0) return 0;
    if (nb0 == 1) return 1;
    if (nb0 <= max_p_bits) return 1;
    if (nb0 > 256) return allow_cpu_fallback ? 2 : 0;

    ULimb<4> stk[12];
    int sp = 0;
    for (int i = 0; i < 4; ++i) stk[0].w[i] = n_in.w[i];
    sp = 1;

    while (sp > 0) {
        ULimb<4> cur = stk[--sp];
        int nb = ul_bits(cur);
        if (nb <= max_p_bits) continue;

        if (nb <= 64) {
            uint64_t v = cur.w[0];
            if (is_prime_u64(v)) return 0;
            uint64_t d = brent_rho_u64(v, (rho_steps > 16384) ? rho_steps : 16384);
            if (d == 0) return allow_cpu_fallback ? 2 : 0;
            if (sp + 2 > 12) return 2;
            ul_zero(stk[sp]); stk[sp].w[0] = d; ++sp;
            ul_zero(stk[sp]); stk[sp].w[0] = v / d; ++sp;
        } else if (nb <= 128) {
            ULimb<2> m2;
            m2.w[0] = cur.w[0]; m2.w[1] = cur.w[1];
            Mont<2> M;
            M.init(m2);
            if (M.is_prp_base2()) return 0;
            ULimb<2> d2;
            bool ok = false;
            if constexpr (TRY_PM1) ok = M.pm1(c_n_primes_2048, 1000, d2);
            if (!ok) ok = M.brent_rho(rho_steps, d2);
            if constexpr (TRY_PM1) if (!ok && max_p_bits >= 30) {
                ok = M.ecm_stage1(c_n_primes_2048, 1500U, 2, d2);
            }
            if (!ok) return (allow_cpu_fallback && max_p_bits >= 30 && nb <= 2 * max_p_bits + 32) ? 2 : 0;
            ULimb<2> q2, rem2;
            ul_divmod(m2, d2, q2, rem2);
            if (sp + 2 > 12) return 2;
            ul_zero(stk[sp]); stk[sp].w[0] = d2.w[0]; stk[sp].w[1] = d2.w[1]; ++sp;
            ul_zero(stk[sp]); stk[sp].w[0] = q2.w[0]; stk[sp].w[1] = q2.w[1]; ++sp;
        } else if (nb <= 192) {
            ULimb<3> m3;
            m3.w[0] = cur.w[0]; m3.w[1] = cur.w[1]; m3.w[2] = cur.w[2];
            Mont<3> M;
            M.init(m3);
            if (M.is_prp_base2()) return 0;
            ULimb<3> d3;
            bool ok = false;
            if constexpr (TRY_PM1) ok = M.pm1(c_n_primes_2048, 1000, d3);
            if (!ok) ok = M.brent_rho(rho_steps / 2, d3);
            if constexpr (TRY_PM1) if (!ok && max_p_bits >= 30) {
                ok = M.ecm_stage1(c_n_primes_2048, 1500U, 2, d3);
            }
            if (!ok) return (allow_cpu_fallback && max_p_bits >= 40 && nb <= 3 * max_p_bits) ? 2 : 0;
            ULimb<3> q3, rem3;
            ul_divmod(m3, d3, q3, rem3);
            if (sp + 2 > 12) return 2;
            ul_zero(stk[sp]); stk[sp].w[0] = d3.w[0]; stk[sp].w[1] = d3.w[1]; stk[sp].w[2] = d3.w[2]; ++sp;
            ul_zero(stk[sp]); stk[sp].w[0] = q3.w[0]; stk[sp].w[1] = q3.w[1]; stk[sp].w[2] = q3.w[2]; ++sp;
        } else {
            Mont<4> M;
            M.init(cur);
            if (M.is_prp_base2()) return 0;
            ULimb<4> d4;
            bool ok = false;
            if constexpr (TRY_PM1) ok = M.pm1(c_n_primes_2048, 800, d4);
            if (!ok) ok = M.brent_rho(rho_steps / 4, d4);
            if constexpr (TRY_PM1) if (!ok && max_p_bits >= 34 && nb <= 210) {
                ok = M.ecm_stage1(c_n_primes_2048, 1500U, 1, d4);
            }
            // Intentionally keep NL=4 unsplit composites on GPU-reject rather than forwarding to CPU:
            // forwarding 193..208b unsplit cofactors on f_60b_root (max_p_g=52) added +756 CPU GMP
            // checks (+3.14s) for 0 extra smooth hits on RTX 5090 benchmarks.
            if (!ok) return 0;
            ULimb<4> q4, rem4;
            ul_divmod(cur, d4, q4, rem4);
            if (sp + 2 > 12) return 2;
            stk[sp++] = d4;
            stk[sp++] = q4;
        }
    }
    return 1;
}

__device__ __forceinline__ bool compute_ab_checked(const Surv6DGPU& sv, int64_t ab[6], bool& overflow_risk) {
    overflow_risk = false;
    uint64_t g = 0;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        __int128 v128 = (__int128)sv.c0 * (__int128)c_basis[j]
                      + (__int128)sv.c1 * (__int128)c_basis[6 + j]
                      + (__int128)sv.c2 * (__int128)c_basis[12 + j]
                      + (__int128)sv.c3 * (__int128)c_basis[18 + j]
                      + (__int128)sv.c4 * (__int128)c_basis[24 + j]
                      + (__int128)sv.c5 * (__int128)c_basis[30 + j];
        if (v128 < (__int128)INT64_MIN || v128 > (__int128)INT64_MAX) {
            overflow_risk = true;
            return true;
        }
        int64_t v = (int64_t)v128;
        ab[j] = v;
        uint64_t av = (v < 0) ? (0ULL - (uint64_t)v) : (uint64_t)v;
        if (av >= (1ULL << 26)) overflow_risk = true;
        g = gcd64(g, av);
    }
    if ((ab[0] | ab[1] | ab[2]) == 0) return false;
    if ((ab[3] | ab[4] | ab[5]) == 0) return false;
    if (g > 1) return false;
    return true;
}

// Kernel 2: Exact N_f evaluation, q-division, trial division <= 2048, and GPU smoothness filter
__global__ void stage2_nf_filter_kernel(
    const Surv6DGPU* __restrict__ in_survs, uint32_t n_in,
    uint64_t q_lo, uint64_t q_hi, int q_side,
    int max_p_f_bits, int cof_f_lim,
    Surv6DGPU* __restrict__ out_nf_pass, uint32_t max_nf_out,
    uint32_t* __restrict__ d_nf_cnt)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_in) return;

    Surv6DGPU sv = in_survs[tid];
    int64_t ab[6];
    bool ovf = false;
    if (!compute_ab_checked(sv, ab, ovf)) return;
    if (ovf) {
        uint32_t pos = atomicAdd(d_nf_cnt, 1U);
        if (pos < max_nf_out) out_nf_pass[pos] = sv;
        return;
    }

    __int128 a[3] = {ab[0], ab[1], ab[2]};
    __int128 b[3] = {ab[3], ab[4], ab[5]};
    __int128 a2[3], b2[3], a4[3], b4[3], a2b2[3], f[3];
    k3_mul_i128(a2, a, a);
    k3_mul_i128(b2, b, b);
    k3_mul_i128(a4, a2, a2);
    k3_mul_i128(b4, b2, b2);
    k3_mul_i128(a2b2, a2, b2);
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        f[i] = a4[i] - 8 * a2b2[i] + 17 * b4[i];
    }
    ULimb<6> nf = k3_norm_i128(f);
    if (ul_is_zero(nf)) return;
    if (q_side == 1) {
        if (!u384_divexact_u128(nf, q_lo, q_hi)) return;
    }
    int bf = ul_bits(nf);
    int cf = bf - (int)(sv.sf >> 2);
    if (cf > cof_f_lim) return;

    u384_trial_div(nf, c_n_primes_2048);
    if (ul_bits(nf) > 185) return;

    // 2048 total steps (walk + check) matches prior cycle depth (~1000 check steps) now that
    // Mont::brent_rho counts initial-walk iterations against max_steps.
    int res = gpu_check_smooth<false>(nf, max_p_f_bits, 2048, false);
    if (res > 0) {
        uint32_t pos = atomicAdd(d_nf_cnt, 1U);
        if (pos < max_nf_out) out_nf_pass[pos] = sv;
    }
}

// Kernel 3: Exact N_g evaluation, q-division, trial division <= 8192, and GPU MR + p-1 + rho filter
__global__ void stage2_ng_filter_kernel(
    const Surv6DGPU* __restrict__ in_nf, uint32_t n_in,
    uint64_t q_lo, uint64_t q_hi, int q_side,
    int max_p_g_bits, int cof_g_lim,
    Surv6DGPU* __restrict__ out_final, uint32_t max_final_out,
    uint32_t* __restrict__ d_final_cnt)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_in) return;

    Surv6DGPU sv = in_nf[tid];
    int64_t ab[6];
    bool ovf = false;
    if (!compute_ab_checked(sv, ab, ovf)) return;
    if (ovf) {
        uint32_t pos = atomicAdd(d_final_cnt, 1U);
        if (pos < max_final_out) out_final[pos] = sv;
        return;
    }

    __int128 a[3] = {ab[0], ab[1], ab[2]};
    __int128 b[3] = {ab[3], ab[4], ab[5]};
    __int128 a2[3], b2[3], g[3];
    k3_mul_i128(a2, a, a);
    k3_mul_i128(b2, b, b);
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        g[i] = a2[i] - (__int128)M_PARAM_GPU * b2[i];
    }
    ULimb<6> ng = k3_norm_i128(g);
    if (ul_is_zero(ng)) return;
    if (q_side == 0) {
        if (!u384_divexact_u128(ng, q_lo, q_hi)) return;
    }
    int bg = ul_bits(ng);
    int cg = bg - (int)(sv.sg >> 2);
    if (cg > cof_g_lim) return;

    u384_trial_div(ng, c_n_primes_8192);
    if (ul_bits(ng) > 280) return;

    // 8000/14206 total steps (walk + check) matches prior cycle depth (~4000/6000 check steps)
    // across NL=2 (14206), NL=3 (7103), and NL=4 (3551) without halting inside the initial walk.
    int rho_steps = (max_p_g_bits <= 36) ? 8000 : 14206;
    int res = gpu_check_smooth<true>(ng, max_p_g_bits, rho_steps, true);
    if (res > 0) {
        uint32_t pos = atomicAdd(d_final_cnt, 1U);
        if (pos < max_final_out) out_final[pos] = sv;
    }
}

struct Stage2Bufs {
    std::mutex mu;
    int dev = -1;
    Surv6DGPU* d_nf_pass = nullptr;
    size_t cap_nf = 0;
    Surv6DGPU* d_final = nullptr;
    size_t cap_final = 0;
    uint32_t* d_cnts = nullptr; // [0]=nf_cnt, [1]=final_cnt

    // Omit cudaFree in static destructor to avoid shutdown-order CUDA errors.
    ~Stage2Bufs() = default;

    bool sync_device(int cur_dev) {
        if (dev == cur_dev) return true;
        if (dev >= 0) {
            if (cudaSetDevice(dev) == cudaSuccess) {
                if (d_nf_pass) cudaFree(d_nf_pass);
                if (d_final) cudaFree(d_final);
                if (d_cnts) cudaFree(d_cnts);
                (void)cudaGetLastError();
            } else {
                (void)cudaGetLastError();
            }
            if (cudaSetDevice(cur_dev) != cudaSuccess) {
                (void)cudaGetLastError();
                d_nf_pass = nullptr; cap_nf = 0;
                d_final = nullptr; cap_final = 0;
                d_cnts = nullptr;
                dev = -1;
                return false;
            }
        }
        d_nf_pass = nullptr; cap_nf = 0;
        d_final = nullptr; cap_final = 0;
        d_cnts = nullptr;
        dev = cur_dev;
        return true;
    }
};

static Stage2Bufs g_s2;

template <typename T>
static bool ensure_dev_s2(T*& ptr, size_t& cap, size_t need) {
    if (need <= cap && ptr != nullptr) return true;
    const size_t max_elems = std::numeric_limits<size_t>::max() / sizeof(T);
    if (need > max_elems) return false;
    const size_t old_cap = cap;
    if (ptr) { cudaFree(ptr); (void)cudaGetLastError(); ptr = nullptr; cap = 0; }
    const size_t grown = (old_cap <= max_elems / 2) ? (old_cap * 2) : need;
    const size_t alloc_n = std::max(need, grown);
    if (cudaMalloc(&ptr, alloc_n * sizeof(T)) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    cap = alloc_n;
    return true;
}

} // namespace

extern "C" int mnt6_cuda_stage2_filter_device(
    const Surv6DGPU* d_survs, uint32_t n_survs,
    const int64_t basis[36],
    uint64_t q_lo, uint64_t q_hi, int q_side,
    int max_p_g_bits, int max_p_f_bits,
    Surv6DGPU* h_out, int max_out,
    uint32_t* out_n_nf_pass, uint32_t* out_n_ng_pass)
{
    if (out_n_nf_pass) *out_n_nf_pass = 0;
    if (out_n_ng_pass) *out_n_ng_pass = 0;
    if (max_out < 0) return -3;
    if (n_survs == 0 || max_out == 0) return 0;
    if (q_side != 0 && q_side != 1) return -3;
    if (max_p_g_bits < 0 || max_p_f_bits < 0 || max_p_g_bits > 1000 || max_p_f_bits > 1000) return -3;
    if (!d_survs || !basis || !h_out) return -3;

    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    if (!init_primes_const(cur_dev)) return -1;
    std::lock_guard<std::mutex> lk(g_s2.mu);
    if (!g_s2.sync_device(cur_dev)) return -1;

    const uint32_t MAX_NF_PASS = std::max<uint32_t>(n_survs, 65536U);
    if (!g_s2.d_cnts) {
        if (cudaMalloc(&g_s2.d_cnts, 2 * sizeof(uint32_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            return -1;
        }
    }
    if (!ensure_dev_s2(g_s2.d_nf_pass, g_s2.cap_nf, MAX_NF_PASS)) return -1;
    if (!ensure_dev_s2(g_s2.d_final, g_s2.cap_final, (size_t)max_out)) return -1;

    if (cudaMemcpyToSymbol(c_basis, basis, 36 * sizeof(int64_t)) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    if (cudaMemset(g_s2.d_cnts, 0, 2 * sizeof(uint32_t)) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    const int cof_f_lim = max_p_f_bits * 5 + 32;
    const int cof_g_lim = max_p_g_bits * 5 + 32;

    uint32_t blk_nf = (uint32_t)(((uint64_t)n_survs + 127ULL) / 128ULL);
    stage2_nf_filter_kernel<<<blk_nf, 128>>>(
        d_survs, n_survs,
        q_lo, q_hi, q_side,
        max_p_f_bits, cof_f_lim,
        g_s2.d_nf_pass, MAX_NF_PASS,
        g_s2.d_cnts);

    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    uint32_t n_nf = 0;
    if (cudaMemcpy(&n_nf, g_s2.d_cnts, sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    if (out_n_nf_pass) *out_n_nf_pass = n_nf;
    uint32_t n_nf_run = std::min<uint32_t>(n_nf, MAX_NF_PASS);
    if (n_nf_run == 0) return 0;

    uint32_t blk_ng = (uint32_t)(((uint64_t)n_nf_run + 127ULL) / 128ULL);
    stage2_ng_filter_kernel<<<blk_ng, 128>>>(
        g_s2.d_nf_pass, n_nf_run,
        q_lo, q_hi, q_side,
        max_p_g_bits, cof_g_lim,
        g_s2.d_final, (uint32_t)max_out,
        g_s2.d_cnts + 1);

    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }

    uint32_t n_final = 0;
    if (cudaMemcpy(&n_final, g_s2.d_cnts + 1, sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    if (out_n_ng_pass) *out_n_ng_pass = n_final;
    int copy_n = (int)std::min<uint32_t>(n_final, (uint32_t)max_out);
    if (copy_n > 0) {
        if (cudaMemcpy(h_out, g_s2.d_final, (size_t)copy_n * sizeof(Surv6DGPU), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void)cudaGetLastError();
            return -1;
        }
    }
    return copy_n;
}
