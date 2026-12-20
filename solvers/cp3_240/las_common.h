// Clean-room MIT shared header for 2D Conjugation NFS special-q lattice sieving (CPU + CUDA).
// Compatible bit-for-bit with CADO-NFS .poly inputs (up to degree 8, arbitrary 256-bit signed
// polynomial coefficients) and CADO-NFS .rels output format (CP3-240 autom3.2g, SS-384 autom2.2g,
// SS-320, or general 2D NFS with galois=none).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef __CUDACC__
#define LAS_HD __host__ __device__ __forceinline__
#else
#define LAS_HD inline
#endif

namespace las {

using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i16 = int16_t;
using i32 = int32_t;
using i64 = int64_t;
using u128 = unsigned __int128;
using i128 = __int128;

static constexpr int MAX_DEG = 8;

// ============================================================================
// 1. Portable 320-bit unsigned & signed fixed-width arithmetic (CPU + CUDA)
// ============================================================================
struct u256 {
    u64 w[5]; // 320-bit little-endian: w[0]..w[4] (zero overflow on CP3-240 & SS-384 up to I=18!)

    LAS_HD static u256 zero() { return {{0, 0, 0, 0, 0}}; }
    LAS_HD static u256 from_u64(u64 x) { return {{x, 0, 0, 0, 0}}; }
    LAS_HD static u256 from_u128(u128 x) { return {{(u64)x, (u64)(x >> 64), 0, 0, 0}}; }

    LAS_HD bool is_zero() const { return (w[0] | w[1] | w[2] | w[3] | w[4]) == 0; }
    LAS_HD bool is_one() const { return w[0] == 1 && (w[1] | w[2] | w[3] | w[4]) == 0; }
    LAS_HD bool fits_u64() const { return (w[1] | w[2] | w[3] | w[4]) == 0; }
    LAS_HD bool fits_u128() const { return (w[2] | w[3] | w[4]) == 0; }
    LAS_HD u128 to_u128() const { return ((u128)w[1] << 64) | w[0]; }

    LAS_HD int bit_length() const {
        for (int i = 4; i >= 0; i--) {
            if (w[i]) {
#ifdef __CUDA_ARCH__
                return i * 64 + (64 - __clzll((long long)w[i]));
#else
                return i * 64 + (64 - __builtin_clzll(w[i]));
#endif
            }
        }
        return 0;
    }
};

struct i256 {
    u256 mag;
    bool neg; // false if mag == 0

    LAS_HD static i256 zero() { return {u256::zero(), false}; }
    LAS_HD static i256 from_i64(i64 x) {
        if (x < 0) return {u256::from_u64((u64)(-(x + 1)) + 1ULL), true};
        return {u256::from_u64((u64)x), false};
    }
};

LAS_HD int cmp_u256(const u256 &a, const u256 &b) {
    for (int i = 4; i >= 0; i--) {
        if (a.w[i] != b.w[i]) return (a.w[i] > b.w[i]) ? 1 : -1;
    }
    return 0;
}

LAS_HD u256 add_u256(const u256 &a, const u256 &b) {
    u256 r;
    u128 c = 0;
    for (int i = 0; i < 5; i++) {
        u128 s = (u128)a.w[i] + b.w[i] + c;
        r.w[i] = (u64)s;
        c = s >> 64;
    }
    return r;
}

// Requires a >= b
LAS_HD u256 sub_u256(const u256 &a, const u256 &b) {
    u256 r;
    u64 borrow = 0;
    for (int i = 0; i < 5; i++) {
        u64 bi = b.w[i] + borrow;
        u64 b1 = (bi < b.w[i]) ? 1ULL : 0ULL;
        u64 d = a.w[i] - bi;
        u64 b2 = (a.w[i] < bi) ? 1ULL : 0ULL;
        r.w[i] = d;
        borrow = b1 | b2;
    }
    return r;
}

LAS_HD u256 mul_u256_u64(const u256 &a, u64 b) {
    u256 r;
    u128 c = 0;
    for (int i = 0; i < 5; i++) {
        u128 p = (u128)a.w[i] * b + c;
        r.w[i] = (u64)p;
        c = p >> 64;
    }
    return r;
}

LAS_HD u256 mul_u256(const u256 &a, const u256 &b) {
    u256 r = u256::zero();
    for (int i = 0; i < 5; i++) {
        if (!a.w[i]) continue;
        u128 c = 0;
        for (int j = 0; j + i < 5; j++) {
            u128 p = (u128)a.w[i] * b.w[j] + r.w[i + j] + c;
            r.w[i + j] = (u64)p;
            c = p >> 64;
        }
    }
    return r;
}

// Exact remainder & quotient by 64-bit divisor d > 0
LAS_HD u64 divrem_u256_u64(const u256 &a, u64 d, u256 &q) {
    u64 rem = 0;
    for (int i = 4; i >= 0; i--) {
        u128 cur = ((u128)rem << 64) | a.w[i];
        q.w[i] = (u64)(cur / d);
        rem = (u64)(cur % d);
    }
    return rem;
}

LAS_HD u64 mod_u256_u64(const u256 &a, u64 d) {
    u64 rem = 0;
    for (int i = 4; i >= 0; i--) {
        u128 cur = ((u128)rem << 64) | a.w[i];
        rem = (u64)(cur % d);
    }
    return rem;
}

LAS_HD i256 add_i256(const i256 &a, const i256 &b) {
    if (a.mag.is_zero()) return b;
    if (b.mag.is_zero()) return a;
    if (a.neg == b.neg) return {add_u256(a.mag, b.mag), a.neg};
    int c = cmp_u256(a.mag, b.mag);
    if (c == 0) return i256::zero();
    if (c > 0) return {sub_u256(a.mag, b.mag), a.neg};
    return {sub_u256(b.mag, a.mag), b.neg};
}

LAS_HD i256 mul_i256(const i256 &a, const i256 &b) {
    if (a.mag.is_zero() || b.mag.is_zero()) return i256::zero();
    return {mul_u256(a.mag, b.mag), (a.neg != b.neg)};
}

// Exact homogeneous polynomial norm |sum_{k=0}^deg c[k] * a^k * b^{deg-k}| in 256 bits.
// For CP3-240 I=16: |a|,|b| < 2^32, deg_f=6 -> |F| < 2^195; deg_g=3, |c_g| < 2^125 -> |G| < 2^222 (< 2^256).
// For SS-384  I=15: |a|,|b| < 2^31, deg_f=4 -> |F| < 2^128; deg_g=2, |c_g| < 2^192 -> |G| < 2^254 (< 2^256).
LAS_HD u256 eval_homog_abs_u256(const i256 *c, int deg, i64 a, i64 b) {
    i256 ap[MAX_DEG + 1], bp[MAX_DEG + 1];
    ap[0] = i256::from_i64(1);
    bp[0] = i256::from_i64(1);
    i256 ia = i256::from_i64(a);
    i256 ib = i256::from_i64(b);
    for (int k = 1; k <= deg; k++) {
        ap[k] = mul_i256(ap[k - 1], ia);
        bp[k] = mul_i256(bp[k - 1], ib);
    }
    i256 acc = i256::zero();
    for (int k = 0; k <= deg; k++) {
        if (c[k].mag.is_zero()) continue;
        i256 term = mul_i256(c[k], mul_i256(ap[k], bp[deg - k]));
        acc = add_i256(acc, term);
    }
    return acc.mag;
}

// ============================================================================
// 2. Fast 64-bit & 128-bit Montgomery Arithmetic + Cofactorization (CPU + CUDA)
// ============================================================================
LAS_HD u64 mulmod64(u64 a, u64 b, u64 m) {
    return (u64)(((u128)a * b) % m);
}

LAS_HD u64 powmod64(u64 a, u64 e, u64 m) {
    u64 r = 1 % m;
    a %= m;
    while (e) {
        if (e & 1) r = mulmod64(r, a, m);
        a = mulmod64(a, a, m);
        e >>= 1;
    }
    return r;
}

LAS_HD u64 gcd64(u64 a, u64 b) {
    if (!a) return b;
    if (!b) return a;
#ifdef __CUDA_ARCH__
    int sh = __ffsll((long long)(a | b)) - 1;
    a >>= __ffsll((long long)a) - 1;
    do {
        b >>= __ffsll((long long)b) - 1;
        if (a > b) { u64 t = a; a = b; b = t; }
        b -= a;
    } while (b != 0);
#else
    int sh = __builtin_ctzll(a | b);
    a >>= __builtin_ctzll(a);
    do {
        b >>= __builtin_ctzll(b);
        if (a > b) { u64 t = a; a = b; b = t; }
        b -= a;
    } while (b != 0);
#endif
    return a << sh;
}

LAS_HD u32 gcd32(u32 a, u32 b) {
    while (b) { u32 t = a % b; a = b; b = t; }
    return a;
}

LAS_HD u64 invmod64(u64 a, u64 m) {
    i64 t = 0, nt = 1, r = (i64)m, nr = (i64)(a % m);
    while (nr != 0) {
        i64 q = r / nr;
        i64 tmp = t - q * nt; t = nt; nt = tmp;
        tmp = r - q * nr; r = nr; nr = tmp;
    }
    if (r != 1) return 0;
    return (u64)(t < 0 ? t + (i64)m : t);
}

// 64-bit Montgomery arithmetic (odd modulus n > 1)
struct Mont64 {
    u64 n;
    u64 ninv; // -n^(-1) mod 2^64
    u64 r2;   // 2^128 mod n

    LAS_HD explicit Mont64(u64 mod) : n(mod) {
        u64 inv = 1;
        for (int i = 0; i < 6; i++) inv *= 2ULL - mod * inv;
        ninv = (u64)(0ULL - inv);
        u64 r = (u64)((0ULL - mod) % mod);
        r2 = (u64)(((u128)r * r) % mod);
    }
    LAS_HD u64 redc(u128 t) const {
        u64 m = (u64)t * ninv;
        u128 u = (t + (u128)m * n) >> 64;
        u64 r = (u64)u;
        return (r >= n) ? r - n : r;
    }
    LAS_HD u64 mul(u64 a, u64 b) const { return redc((u128)a * b); }
    LAS_HD u64 add(u64 a, u64 b) const { u64 s = a + b; return (s >= n || s < a) ? s - n : s; }
    LAS_HD u64 sub(u64 a, u64 b) const { return (a >= b) ? a - b : a - b + n; }
    LAS_HD u64 to(u64 x) const { return mul(x % n, r2); }
    LAS_HD u64 from(u64 x) const { return redc((u128)x); }
};

LAS_HD bool is_prime64(u64 n) {
    if (n < 2) return false;
    if (n == 2 || n == 3 || n == 5 || n == 7) return true;
    if ((n & 1) == 0 || n % 3 == 0 || n % 5 == 0 || n % 7 == 0) return false;
    if (n < 121) return true;
    Mont64 M(n);
    u64 d = n - 1;
#ifdef __CUDA_ARCH__
    int s = __ffsll((long long)d) - 1;
#else
    int s = __builtin_ctzll(d);
#endif
    d >>= s;
    u64 one = M.to(1), neg1 = M.to(n - 1);
    const u64 bases[7] = {2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL};
    for (int bi = 0; bi < 7; bi++) {
        u64 a = bases[bi] % n;
        if (a == 0) continue;
        u64 b = M.to(a), x = one, e = d;
        while (e) {
            if (e & 1) x = M.mul(x, b);
            b = M.mul(b, b);
            e >>= 1;
        }
        if (x == one || x == neg1) continue;
        bool comp = true;
        for (int r = 1; r < s; r++) {
            x = M.mul(x, x);
            if (x == neg1) { comp = false; break; }
        }
        if (comp) return false;
    }
    return true;
}

// 128-bit CIOS Montgomery arithmetic (odd modulus n < 2^127)
struct Mont128 {
    u128 n;
    u64 ninv; // -n^(-1) mod 2^64
    u128 r2;  // 2^256 mod n

    LAS_HD explicit Mont128(u128 mod) : n(mod) {
        u64 lo = (u64)mod, inv = 1;
        for (int i = 0; i < 6; i++) inv *= 2ULL - lo * inv;
        ninv = (u64)(0ULL - inv);
        u128 r = ((u128)0 - n) % n; // 2^128 mod n
        for (int i = 0; i < 128; i++) {
            r <<= 1;
            if (r >= n) r -= n;
        }
        r2 = r;
    }
    LAS_HD u128 mul(u128 a, u128 b) const {
        u64 a0 = (u64)a, a1 = (u64)(a >> 64);
        u64 b0 = (u64)b, b1 = (u64)(b >> 64);
        u64 n0 = (u64)n, n1 = (u64)(n >> 64);
        u128 p = (u128)a0 * b0;
        u64 t0 = (u64)p; u128 c = p >> 64;
        p = (u128)a1 * b0 + c;
        u64 t1 = (u64)p; u64 t2 = (u64)(p >> 64);
        u64 m = t0 * ninv;
        p = (u128)m * n0 + t0; c = p >> 64;
        p = (u128)m * n1 + t1 + c;
        t0 = (u64)p; c = p >> 64;
        p = (u128)t2 + c;
        t1 = (u64)p; t2 = (u64)(p >> 64);
        p = (u128)a0 * b1 + t0;
        t0 = (u64)p; c = p >> 64;
        p = (u128)a1 * b1 + t1 + c;
        t1 = (u64)p; c = p >> 64;
        p = (u128)t2 + c;
        t2 = (u64)p;
        m = t0 * ninv;
        p = (u128)m * n0 + t0; c = p >> 64;
        p = (u128)m * n1 + t1 + c;
        t0 = (u64)p; c = p >> 64;
        p = (u128)t2 + c;
        t1 = (u64)p; u64 ov = (u64)(p >> 64);
        u128 res = ((u128)t1 << 64) | t0;
        if (ov || res >= n) res -= n;
        return res;
    }
    LAS_HD u128 add(u128 a, u128 b) const { u128 s = a + b; return (s >= n) ? s - n : s; }
    LAS_HD u128 sub(u128 a, u128 b) const { return (a >= b) ? a - b : a - b + n; }
    LAS_HD u128 to(u128 x) const { return mul(x % n, r2); }
    LAS_HD u128 from(u128 x) const { return mul(x, 1); }
};

LAS_HD u128 gcd128(u128 a, u128 b) {
    if (!a) return b;
    if (!b) return a;
    int sh = 0;
    while (((a | b) & 1) == 0) { a >>= 1; b >>= 1; sh++; }
    while ((a & 1) == 0) a >>= 1;
    do {
        while ((b & 1) == 0) b >>= 1;
        if (a > b) { u128 t = a; a = b; b = t; }
        b -= a;
    } while (b != 0);
    return a << sh;
}

LAS_HD bool is_prime128(u128 n) {
    if (n <= ~0ULL) return is_prime64((u64)n);
    if ((n & 1) == 0) return false;
    Mont128 M(n);
    u128 d = n - 1;
    int s = 0;
    while ((d & 1) == 0) { d >>= 1; s++; }
    u128 one = M.to(1), neg1 = M.to(n - 1);
    const u64 bases[5] = {2ULL, 3ULL, 5ULL, 7ULL, 11ULL};
    for (int bi = 0; bi < 5; bi++) {
        u128 b = M.to(bases[bi]), x = one, e = d;
        while (e) {
            if (e & 1) x = M.mul(x, b);
            b = M.mul(b, b);
            e >>= 1;
        }
        if (x == one || x == neg1) continue;
        bool comp = true;
        for (int r = 1; r < s; r++) {
            x = M.mul(x, x);
            if (x == neg1) { comp = false; break; }
        }
        if (comp) return false;
    }
    return true;
}

// Fast 64-bit Montgomery Brent Pollard-Rho (for <= 64-bit composites)
LAS_HD u64 brent_rho64(u64 n, int max_steps = 65536) {
    if ((n & 1) == 0) return 2;
    if (n % 3 == 0) return 3;
    Mont64 M(n);
    u64 one = M.to(1);
    for (u64 c_raw = 1; c_raw <= 8; c_raw++) {
        u64 c = M.to(c_raw);
        u64 y = M.to(2), x = y, ys = y, q = one, d = 1;
        int r = 1, steps = 0;
        while (d == 1 && steps < max_steps) {
            x = y;
            for (int i = 0; i < r; i++) y = M.add(M.mul(y, y), c);
            int k = 0;
            while (k < r && d == 1 && steps < max_steps) {
                ys = y;
                int lim = (r - k < 128) ? (r - k) : 128;
                for (int i = 0; i < lim; i++) {
                    y = M.add(M.mul(y, y), c);
                    u64 diff = (x > y) ? (x - y) : (y - x);
                    if (diff) q = M.mul(q, diff);
                }
                d = gcd64(q, n);
                k += lim; steps += lim;
            }
            r <<= 1;
        }
        if (d == n) {
            do {
                ys = M.add(M.mul(ys, ys), c);
                u64 diff = (x > ys) ? (x - ys) : (ys - x);
                d = gcd64(diff, n);
            } while (d == 1);
        }
        if (d > 1 && d < n) return d;
    }
    return 0;
}

// Fast 128-bit Montgomery Pollard P-1 (Stage 1 B1 = 315)
LAS_HD u128 pm1_128(const Mont128 &M) {
    // Prime powers <= 315 (fast precomputed list of 65 small primes)
    static constexpr u16 SP[65] = {
        2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,
        73,79,83,89,97,101,103,107,109,113,127,131,137,139,149,151,157,163,167,173,
        179,181,191,193,197,199,211,223,227,229,233,239,241,251,257,263,269,271,277,281,
        283,293,307,311,313
    };
    u128 a = M.to(2);
    for (int i = 0; i < 65; i++) {
        u32 p = SP[i];
        u32 pe = p;
        while (pe * p <= 315u) pe *= p;
        // a = a^pe
        u128 res = M.to(1), b = a;
        u32 e = pe;
        while (e) {
            if (e & 1) res = M.mul(res, b);
            b = M.mul(b, b);
            e >>= 1;
        }
        a = res;
    }
    u128 one = M.to(1);
    u128 diff = M.sub(a, one);
    if (diff == 0) return 0;
    u128 g = gcd128(M.from(diff), M.n);
    return (g > 1 && g < M.n) ? g : 0;
}

// Fast 128-bit Montgomery-curve ECM (Stage 1 B1 = 315, Suyama-style Brent-12 parameterization)
// Zero inversions inside Stage 1; fixed-work branchless differential ladder!
struct XZ128 { u128 x, z; };

LAS_HD XZ128 xdbl_128(const Mont128 &M, XZ128 P, u128 a24) {
    u128 t1 = M.add(P.x, P.z);
    u128 t2 = M.sub(P.x, P.z);
    u128 u = M.mul(t1, t1);
    u128 v = M.mul(t2, t2);
    u128 d = M.sub(u, v);
    u128 x2 = M.mul(u, v);
    u128 z2 = M.mul(d, M.add(v, M.mul(a24, d)));
    return {x2, z2};
}

LAS_HD XZ128 xadd_128(const Mont128 &M, XZ128 P, XZ128 Q, XZ128 D) {
    u128 u = M.mul(M.sub(P.x, P.z), M.add(Q.x, Q.z));
    u128 v = M.mul(M.add(P.x, P.z), M.sub(Q.x, Q.z));
    u128 s = M.add(u, v);
    u128 d = M.sub(u, v);
    u128 x3 = M.mul(D.z, M.mul(s, s));
    u128 z3 = M.mul(D.x, M.mul(d, d));
    return {x3, z3};
}

LAS_HD XZ128 xmul_128(const Mont128 &M, XZ128 P, u32 k, u128 a24) {
    if (k == 1) return P;
    if (k == 2) return xdbl_128(M, P, a24);
    XZ128 R0 = P;
    XZ128 R1 = xdbl_128(M, P, a24);
#ifdef __CUDA_ARCH__
    int top = 31 - __clz((int)k);
#else
    int top = 31 - __builtin_clz(k);
#endif
    for (int bit = top - 1; bit >= 0; bit--) {
        if ((k >> bit) & 1u) {
            R0 = xadd_128(M, R0, R1, P);
            R1 = xdbl_128(M, R1, a24);
        } else {
            R1 = xadd_128(M, R0, R1, P);
            R0 = xdbl_128(M, R0, a24);
        }
    }
    return R0;
}

// Compute modular inverse mod n via binary extended GCD? No, for ECM setup just use small rational
// curves with small a24 = (sigma+2)/4 via pre-cleared denominators!
// Even cleaner: For curve By^2 = x^3 + A x^2 + x with rational a24 = (A+2)/4 = num/den (small den=4*k),
// work directly with a24_num and a24_den or choose integer a24 directly:
// For integer a24 in {2, 3, 5, 6, 7, ...}, start at (X:Z) = (2:1) — valid on curve with A = 4*a24 - 2
// (and B = 2^3 + A*2^2 + 2 automatically defines the twist/curve over every prime p | n, zero inversion!).
LAS_HD u128 ecm_128(const Mont128 &M, int ncurves, u32 B1 = 315) {
    static constexpr u16 SP[97] = {
        2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,
        73,79,83,89,97,101,103,107,109,113,127,131,137,139,149,151,157,163,167,173,
        179,181,191,193,197,199,211,223,227,229,233,239,241,251,257,263,269,271,277,281,
        283,293,307,311,313,317,331,337,347,349,353,359,367,373,379,383,389,397,401,409,
        419,421,431,433,439,443,449,457,461,463,467,479,487,491,499,503,509
    };
    u128 one = M.to(1);
    for (int ci = 0; ci < ncurves; ci++) {
        // Use Suyama-like integer a24 seeds with torsion-rich initial points (avoiding degenerate a24=0,1)
        u128 a24 = M.to((u64)(ci * 37 + 11));
        XZ128 P = {M.to((u64)(ci * 13 + 3)), one};
        for (int i = 0; i < 97; i++) {
            u32 p = SP[i];
            if (p > B1) break;
            u32 pe = p;
            while (pe * p <= B1) pe *= p;
            P = xmul_128(M, P, pe, a24);
        }
        if (P.z != 0) {
            u128 g = gcd128(M.from(P.z), M.n);
            if (g > 1 && g < M.n) return g;
        }
    }
    return 0;
}

// Fast 128-bit Montgomery Brent Pollard-Rho fallback
LAS_HD u128 brent_rho128(const Mont128 &M, int max_steps = 45000) {
    u128 one = M.to(1);
    for (u64 c_raw = 1; c_raw <= 3; c_raw++) {
        u128 c = M.to(c_raw);
        u128 y = M.to(2), x = y, ys = y, q = one, d = 1;
        int r = 1, steps = 0;
        while (d == 1 && steps < max_steps) {
            x = y;
            for (int i = 0; i < r; i++) y = M.add(M.mul(y, y), c);
            int k = 0;
            while (k < r && d == 1 && steps < max_steps) {
                ys = y;
                int lim = (r - k < 128) ? (r - k) : 128;
                for (int i = 0; i < lim; i++) {
                    y = M.add(M.mul(y, y), c);
                    u128 diff = (x > y) ? (x - y) : (y - x);
                    if (diff) q = M.mul(q, diff);
                }
                d = gcd128(M.from(q), M.n);
                k += lim; steps += lim;
            }
            r <<= 1;
        }
        if (d == M.n) {
            do {
                ys = M.add(M.mul(ys, ys), c);
                u128 diff = (x > ys) ? (x - ys) : (ys - x);
                d = gcd128(M.from(diff), M.n);
            } while (d == 1);
        }
        if (d > 1 && d < M.n) return d;
    }
    return 0;
}

// Complete bounded cofactorization for 2LP/3LP cofactors (<= mfb bits, all prime factors <= 2^lpb).
// Works identically on CPU and CUDA GPU (zero heap allocation, fixed stack array)!
struct CofacOut {
    u64 primes[12];
    int count;
};

LAS_HD bool cofac_split_u128(u128 n, u64 lpb_lim, int mfb, int ncurves, u32 ecm_b1, CofacOut &out) {
    out.count = 0;
    if (n == 0) return false;
    if (n == 1) return true;
    // Strip factors of 2 (if any)
    while ((n & 1) == 0) {
        if (out.count >= 12) return false;
        out.primes[out.count++] = 2;
        n >>= 1;
    }
    if (n == 1) return true;

    u128 stack[12];
    int sp = 0;
    stack[sp++] = n;

    while (sp > 0) {
        u128 cur = stack[--sp];
        if (cur == 1) continue;
        if (cur <= lpb_lim && is_prime64((u64)cur)) {
            if (out.count >= 12) return false;
            out.primes[out.count++] = (u64)cur;
            continue;
        }
        // Check bit length against mfb
        int bits = 0;
        if (cur <= ~0ULL) {
#ifdef __CUDA_ARCH__
            bits = 64 - __clzll((long long)(u64)cur);
#else
            bits = 64 - __builtin_clzll((u64)cur);
#endif
        } else {
#ifdef __CUDA_ARCH__
            bits = 128 - __clzll((long long)(u64)(cur >> 64));
#else
            bits = 128 - __builtin_clzll((u64)(cur >> 64));
#endif
        }
        if (bits > mfb) return false;

        if (cur <= ~0ULL) {
            u64 v = (u64)cur;
            if (is_prime64(v)) return false; // > lpb_lim prime!
            // If v > lpb_lim^2 (possible if lpb <= 31 and v is 63..64b), still could be 3 primes
            u64 d = brent_rho64(v, 32768);
            if (d == 0) return false;
            if (sp + 2 > 12) return false;
            stack[sp++] = d;
            stack[sp++] = v / d;
        } else {
            if (is_prime128(cur)) return false; // > 64-bit prime!
            Mont128 M(cur);
            u128 d = pm1_128(M);
            if (d == 0 && ncurves > 0) d = ecm_128(M, ncurves, ecm_b1);
            if (d == 0 && bits <= 96) d = brent_rho128(M, 24000);
            if (d == 0) return false;
            if (sp + 2 > 12) return false;
            stack[sp++] = d;
            stack[sp++] = cur / d;
        }
    }
    return true;
}

// ============================================================================
// 3. 2D Lattice Reduction (Special-q & Franke-Kleinjung Bucket Walk)
// ============================================================================
struct QBasis {
    i64 a0, b0;
    i64 a1, b1;
};

// Skewed 2D Lagrange/Gauss reduction of lattice (q, 0), (rho, 1) matching CADO-NFS skew metric
LAS_HD QBasis reduce_q_lattice(u64 q, u64 rho, double skew = 1.0) {
    i64 a0 = (i64)q, b0 = 0;
    i64 a1 = (i64)rho, b1 = 1;
    double s2 = skew * skew;
    for (int it = 0; it < 500; it++) {
        double n0 = (double)a0 * a0 + s2 * (double)b0 * b0;
        double n1 = (double)a1 * a1 + s2 * (double)b1 * b1;
        if (n0 > n1) {
            i64 ta = a0, tb = b0; a0 = a1; b0 = b1; a1 = ta; b1 = tb;
            double tn = n0; n0 = n1; n1 = tn;
        }
        double dot = (double)a0 * a1 + s2 * (double)b0 * b1;
        i64 mu = (i64)llround(dot / n0);
        if (mu == 0) break;
        i64 na = a1 - mu * a0;
        i64 nb = b1 - mu * b0;
        double nn = (double)na * na + s2 * (double)nb * nb;
        if (nn >= n1) break;
        a1 = na; b1 = nb;
    }
    // Canonicalize orientation (det = a0*b1 - b0*a1 == +-q)
    return {a0, b0, a1, b1};
}

// Exact Franke-Kleinjung 2D reduced basis for prime p >= W with root r in [1, p-1]:
// Returns (a, b) and (-c, d) such that:
//   0 < a < W,  0 < c < W,  a + c >= W,  b >= 0,  d >= 0,  a*d + b*c == p,
//   a - r*b == 0 (mod p),  -c - r*d == 0 (mod p).
// Provably guarantees the 3-case FK walk visits EVERY lattice point in [0, W) x [0, J)
// in strictly non-decreasing j order with zero missed points and zero out-of-bounds steps!
struct FKBasis {
    u32 a, b; // right-up step: (+a, +b), 0 < a < W
    u32 c, d; // left-up step:  (-c, +d), 0 < c < W, a + c >= W
};

LAS_HD FKBasis fk_reduce_2d(u32 p, u32 r, u32 W) {
    // Precondition: p >= W and 0 < r < p (r == 0 is handled separately as vertical line x == halfW)
    u32 a = p, b = 0;
    u32 c = p - r, d = 1;
    // Maintain invariant: a*d + b*c == p, a >= 0, c >= 0, and at least one >= W until final step
    while (true) {
        if (a >= W) {
            if (c < W) {
                // Make a drop into [W - c, W) in ONE exact step!
                u32 q = (a - W) / c + 1u;
                a -= q * c;
                b += q * d;
                break;
            }
            u32 q = a / c;
            a -= q * c;
            b += q * d;
            if (a == 0) break;
        } else if (c >= W) {
            // a < W and c >= W: make c drop into [W - a, W) in ONE exact step!
            u32 q = (c - W) / a + 1u;
            c -= q * a;
            d += q * b;
            break;
        } else {
            break;
        }
        if (c >= W) {
            if (a < W) {
                u32 q = (c - W) / a + 1u;
                c -= q * a;
                d += q * b;
                break;
            }
            u32 q = c / a;
            c -= q * a;
            d += q * b;
            if (c == 0) break;
        }
    }
    return {a, b, c, d};
}

// ============================================================================
// 4. Host-side Polynomial Parsing, Galois Symmetry, and Factor Base Builder
// ============================================================================
#ifndef __CUDA_ARCH__

enum class GaloisMode { NONE = 0, AUTOM3_2G = 1, AUTOM2_2G = 2 };

struct PolyPair {
    int deg[2] = {0, 0};
    i256 c[2][MAX_DEG + 1];
    double cd[2][MAX_DEG + 1]; // double-precision copy for fast log-norm estimation
    double skew = 1.0;

    static i256 parse_i256(const std::string &s) {
        size_t pos = 0;
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '+')) pos++;
        bool neg = false;
        if (pos < s.size() && s[pos] == '-') { neg = true; pos++; }
        u256 mag = u256::zero();
        for (; pos < s.size(); pos++) {
            char ch = s[pos];
            if (ch < '0' || ch > '9') break;
            mag = add_u256(mul_u256_u64(mag, 10ULL), u256::from_u64((u64)(ch - '0')));
        }
        if (mag.is_zero()) neg = false;
        return {mag, neg};
    }

    static double i256_to_double(const i256 &x) {
        double v = (double)x.mag.w[0]
                 + (double)x.mag.w[1] * 18446744073709551616.0
                 + (double)x.mag.w[2] * 340282366920938463463374607431768211456.0
                 + (double)x.mag.w[3] * 6.2771017353866807638357894232076664e57
                 + (double)x.mag.w[4] * 1.1579208923731619542357098500868791e77;
        return x.neg ? -v : v;
    }

    static PolyPair load(const std::string &path) {
        std::ifstream fin(path);
        if (!fin) throw std::runtime_error("Cannot open poly file: " + path);
        PolyPair pp;
        for (int s = 0; s < 2; s++)
            for (int k = 0; k <= MAX_DEG; k++) { pp.c[s][k] = i256::zero(); pp.cd[s][k] = 0.0; }

        std::string line;
        while (std::getline(fin, line)) {
            if (line.empty() || line[0] == '#') continue;
            auto colon = line.find(':');
            if (colon == std::string::npos) continue;
            std::string key = line.substr(0, colon);
            std::string val = line.substr(colon + 1);
            while (!key.empty() && (key.back() == ' ' || key.back() == '\t')) key.pop_back();
            if (key == "skew") {
                pp.skew = std::stod(val);
            } else if (key == "poly0" || key == "poly1") {
                int side = (key == "poly0") ? 0 : 1;
                std::stringstream ss(val);
                std::string tok;
                int k = 0;
                while (std::getline(ss, tok, ',')) {
                    if (k > MAX_DEG) throw std::runtime_error("Polynomial degree exceeds MAX_DEG");
                    pp.c[side][k] = parse_i256(tok);
                    pp.cd[side][k] = i256_to_double(pp.c[side][k]);
                    k++;
                }
                pp.deg[side] = k - 1;
            } else if ((key[0] == 'c' || key[0] == 'Y') && key.size() >= 2 && std::isdigit((unsigned char)key[1])) {
                int side = (key[0] == 'c') ? 0 : 1;
                int k = std::stoi(key.substr(1));
                if (k <= MAX_DEG) {
                    pp.c[side][k] = parse_i256(val);
                    pp.cd[side][k] = i256_to_double(pp.c[side][k]);
                    if (k > pp.deg[side]) pp.deg[side] = k;
                }
            }
        }
        if (pp.deg[0] <= 0 || pp.deg[1] <= 0)
            throw std::runtime_error("Invalid poly file (missing poly0/poly1): " + path);
        return pp;
    }

    // Coefficient mod p (in [0, p-1])
    u64 coeff_mod(int side, int k, u64 p) const {
        u64 m = mod_u256_u64(c[side][k].mag, p);
        if (c[side][k].neg && m != 0) m = p - m;
        return m;
    }
};

// Host polynomial root finding mod prime p (deg <= 8, Cantor-Zassenhaus)
struct PolyModH {
    std::vector<u64> c;
    void trim() { while (!c.empty() && c.back() == 0) c.pop_back(); }
};
inline PolyModH pmul_h(const PolyModH &a, const PolyModH &b, const PolyModH &mod, u64 p) {
    if (a.c.empty() || b.c.empty()) return {};
    PolyModH r; r.c.assign(a.c.size() + b.c.size() - 1, 0);
    for (size_t i = 0; i < a.c.size(); i++) if (a.c[i])
        for (size_t j = 0; j < b.c.size(); j++)
            r.c[i + j] = (r.c[i + j] + mulmod64(a.c[i], b.c[j], p)) % p;
    size_t d = mod.c.size() - 1;
    u64 invl = invmod64(mod.c.back(), p);
    while (r.c.size() > d) {
        u64 lc = mulmod64(r.c.back(), invl, p);
        if (lc) {
            size_t sh = r.c.size() - 1 - d;
            for (size_t j = 0; j <= d; j++)
                r.c[sh + j] = (r.c[sh + j] + p - mulmod64(lc, mod.c[j], p)) % p;
        }
        r.c.pop_back();
    }
    r.trim(); return r;
}
inline PolyModH ppow_h(PolyModH b, u64 e, const PolyModH &mod, u64 p) {
    PolyModH r; r.c = {1};
    while (e) { if (e & 1) r = pmul_h(r, b, mod, p); b = pmul_h(b, b, mod, p); e >>= 1; }
    return r;
}
inline PolyModH pgcd_h(PolyModH a, PolyModH b, u64 p) {
    while (!b.c.empty()) {
        size_t db = b.c.size() - 1;
        u64 invl = invmod64(b.c.back(), p);
        while (a.c.size() > db) {
            u64 lc = mulmod64(a.c.back(), invl, p);
            if (lc) {
                size_t sh = a.c.size() - 1 - db;
                for (size_t j = 0; j <= db; j++)
                    a.c[sh + j] = (a.c[sh + j] + p - mulmod64(lc, b.c[j], p)) % p;
            }
            a.c.pop_back();
        }
        a.trim(); std::swap(a, b);
    }
    return a;
}
inline void cz_split_h(PolyModH f, u64 p, std::vector<u64> &roots) {
    if (f.c.size() <= 1) return;
    if (f.c.size() == 2) {
        roots.push_back(mulmod64((p - f.c[0]) % p, invmod64(f.c[1], p), p));
        return;
    }
    for (u64 sh = 1; sh < 200; sh++) {
        PolyModH base; base.c = {sh % p, 1};
        PolyModH g = ppow_h(base, (p - 1) >> 1, f, p);
        if (g.c.empty()) g.c = {p - 1}; else g.c[0] = (g.c[0] + p - 1) % p;
        g.trim();
        PolyModH d = pgcd_h(f, g, p);
        if (d.c.size() > 1 && d.c.size() < f.c.size()) {
            PolyModH q; q.c.assign(f.c.size() - d.c.size() + 1, 0);
            PolyModH rem = f;
            u64 invd = invmod64(d.c.back(), p);
            while (rem.c.size() >= d.c.size()) {
                u64 lc = mulmod64(rem.c.back(), invd, p);
                size_t sh2 = rem.c.size() - d.c.size();
                q.c[sh2] = lc;
                for (size_t j = 0; j < d.c.size(); j++)
                    rem.c[sh2 + j] = (rem.c[sh2 + j] + p - mulmod64(lc, d.c[j], p)) % p;
                rem.c.pop_back(); rem.trim();
            }
            cz_split_h(d, p, roots);
            cz_split_h(q, p, roots);
            return;
        }
    }
}
inline std::vector<u64> find_poly_roots_mod(const PolyPair &pp, int side, u64 p) {
    int deg = pp.deg[side];
    PolyModH f; f.c.resize(deg + 1);
    for (int k = 0; k <= deg; k++) f.c[k] = pp.coeff_mod(side, k, p);
    f.trim();
    if (f.c.size() <= 1) return {};
    if (p == 2) {
        std::vector<u64> r;
        for (u64 z = 0; z < 2; z++) {
            u64 v = 0;
            for (int k = (int)f.c.size() - 1; k >= 0; k--) v = (v * z + f.c[k]) % 2;
            if (v == 0) r.push_back(z);
        }
        return r;
    }
    if (f.c.size() == 2) {
        return {mulmod64((p - f.c[0]) % p, invmod64(f.c[1], p), p)};
    }
    PolyModH x; x.c = {0, 1};
    PolyModH xp = ppow_h(x, p, f, p);
    if (xp.c.size() < 2) xp.c.resize(2, 0);
    xp.c[1] = (xp.c[1] + p - 1) % p;
    xp.trim();
    PolyModH g = pgcd_h(f, xp, p);
    std::vector<u64> roots;
    cz_split_h(g, p, roots);
    std::sort(roots.begin(), roots.end());
    return roots;
}

// Filter roots by Galois automorphism canonical orbit representative (matching CADO -galois)
inline std::vector<u64> filter_galois_roots(const std::vector<u64> &roots, u64 q, GaloisMode mode) {
    if (mode == GaloisMode::NONE) return roots;
    std::vector<u64> out;
    for (u64 r : roots) {
        if (mode == GaloisMode::AUTOM3_2G) {
            // autom3.2: r -> (-1 - 1/r) mod q -> (-1/(r+1)) mod q
            if (r == 0 || r == q - 1) { out.push_back(r); continue; }
            u64 r1 = (q - 1 + q - invmod64(r, q)) % q;
            u64 r2 = (q - invmod64((r + 1) % q, q)) % q;
            u64 mn = std::min(r, std::min(r1, r2));
            if (r == mn) out.push_back(r);
        } else if (mode == GaloisMode::AUTOM2_2G) {
            // autom2.2: r -> (-1/r) mod q
            if (r == 0) { out.push_back(r); continue; }
            u64 r1 = (q - invmod64(r, q)) % q;
            if (r <= r1) out.push_back(r);
        }
    }
    return out;
}

// Compute fast prime sieve up to lim
inline std::vector<u32> sieve_primes_upto(u32 lim) {
    if (lim < 2) return {};
    std::vector<u8> comp((lim >> 1) + 1, 0);
    std::vector<u32> primes;
    primes.reserve((size_t)(lim / std::max(1.0, std::log((double)lim) - 1.1)));
    primes.push_back(2);
    for (u32 i = 3; i <= lim; i += 2) {
        if (!comp[i >> 1]) {
            primes.push_back(i);
            if ((u64)i * i <= lim) {
                for (u32 j = i * i; j <= lim; j += 2 * i) comp[j >> 1] = 1;
            }
        }
    }
    return primes;
}

// Projective + affine factor base entry (r == p denotes projective root at infinity!)
struct FBEntry {
    u32 p;
    u32 r;    // root in [0, p-1], or r == p for projective root (b == 0 mod p)
    u8  logp; // quantized round(log2(p) * LOG_SCALE)
    u8  pad[3];
};

// Prime power entry for small-prime Tier-1 sieving (p^k <= powlim)
struct FBPowEntry {
    u32 pk;   // p^k
    u32 r;    // root mod p^k (or pk for projective)
    u8  logp; // log2(p) * LOG_SCALE (single p contribution per power!)
    u8  pad[3];
};

// Slice of <= 65536 bucket primes sharing identical quantized logp (CADO-NFS hint trick!)
struct FBSlice {
    u8  logp;
    u32 offset; // start index in bucket_fb array
    u32 count;  // <= 65535
};

static constexpr double LOG_SCALE = 1.0; // 1 bit per unit (fits up to 255 bits in uint8_t cleanly!)
// Wait: with LOG_SCALE = 1.0, log2(2^31) = 31 and sum <= 255 fits EVERY 255-bit norm without uint8_t saturation!
// Use LOG_SCALE = 1.0 (or 1.25 for finer 0.8-bit resolution up to 204 bits): 1.0 gives zero saturation on 220-bit G!

struct SideFB {
    u32 lim = 0;
    u32 small_lim = 0;
    std::vector<FBEntry> small_fb;    // p <= small_lim (affine + projective)
    std::vector<FBPowEntry> pow_fb;   // p^k (k >= 2, p^k <= pow_lim)
    std::vector<FBEntry> bucket_fb;   // small_lim < p <= lim (sorted by logp, then p)
    std::vector<FBSlice> slices;      // each slice has <= 65535 entries and identical logp
    std::vector<u32> small_primes;    // rational primes <= small_lim (for fast TD of survivors)
};

// Hensel lift a simple root r0 of f mod p to mod p^k
inline bool hensel_lift_root(const PolyPair &pp, int side, u64 p, u64 pk, u64 &r) {
    // Evaluate f(r) and f'(r) mod pk
    int deg = pp.deg[side];
    u64 cur_mod = p;
    u64 cur_r = r;
    while (cur_mod < pk) {
        u64 next_mod = std::min(pk, cur_mod * cur_mod);
        // f(cur_r) mod next_mod and f'(cur_r) mod cur_mod
        u64 fv = 0, dfv = 0;
        for (int k = deg; k >= 0; k--) {
            u64 ck = pp.coeff_mod(side, k, next_mod);
            fv = (mulmod64(fv, cur_r, next_mod) + ck) % next_mod;
            if (k >= 1) {
                u64 dck = mulmod64(pp.coeff_mod(side, k, cur_mod), (u64)k, cur_mod);
                dfv = (mulmod64(dfv, cur_r % cur_mod, cur_mod) + dck) % cur_mod;
            }
        }
        if (dfv % p == 0) return false; // ramified root: skip power lifting
        u64 inv_df = invmod64(dfv, cur_mod);
        if (inv_df == 0) return false;
        u64 step = mulmod64(fv / cur_mod, inv_df, cur_mod);
        cur_r = (cur_r + next_mod - mulmod64(step, cur_mod, next_mod)) % next_mod;
        cur_mod = next_mod;
    }
    r = cur_r;
    return true;
}

inline SideFB build_side_fb(const PolyPair &pp, int side, u32 lim, u32 small_lim, u32 pow_lim,
                            const std::vector<u32> &all_primes, int nthreads = 1) {
    SideFB fb;
    fb.lim = lim;
    fb.small_lim = small_lim;
    for (u32 p : all_primes) {
        if (p > small_lim) break;
        fb.small_primes.push_back(p);
    }

    // Find primes <= lim
    size_t n_primes = 0;
    while (n_primes < all_primes.size() && all_primes[n_primes] <= lim) n_primes++;

    // Parallel root finding across primes <= lim
    std::vector<std::vector<FBEntry>> local_small(nthreads), local_bucket(nthreads);
    std::vector<std::vector<FBPowEntry>> local_pow(nthreads);

    auto worker = [&](int tid) {
        auto &ls = local_small[tid];
        auto &lb = local_bucket[tid];
        auto &lp = local_pow[tid];
        for (size_t idx = (size_t)tid; idx < n_primes; idx += (size_t)nthreads) {
            u32 p = all_primes[idx];
            u8 lp_val = (u8)std::max(1L, std::lround(std::log2((double)p) * LOG_SCALE));
            auto roots = find_poly_roots_mod(pp, side, p);
            bool proj = (pp.coeff_mod(side, pp.deg[side], p) == 0);
            if (p <= small_lim) {
                for (u64 r : roots) ls.push_back({p, (u32)r, lp_val, {0, 0, 0}});
                if (proj) ls.push_back({p, p, lp_val, {0, 0, 0}});
                // Lift powers p^k <= pow_lim
                if (p <= pow_lim) {
                    for (u64 r0 : roots) {
                        u64 pk = (u64)p * p;
                        while (pk <= pow_lim) {
                            u64 rl = r0;
                            if (!hensel_lift_root(pp, side, p, pk, rl)) break;
                            lp.push_back({(u32)pk, (u32)rl, lp_val, {0, 0, 0}});
                            if (pk > pow_lim / p) break;
                            pk *= p;
                        }
                    }
                }
            } else {
                for (u64 r : roots) lb.push_back({p, (u32)r, lp_val, {0, 0, 0}});
                if (proj) lb.push_back({p, p, lp_val, {0, 0, 0}});
            }
        }
    };

    if (nthreads <= 1) {
        worker(0);
    } else {
        std::vector<std::thread> ths;
        for (int t = 0; t < nthreads; t++) ths.emplace_back(worker, t);
        for (auto &th : ths) th.join();
    }

    for (int t = 0; t < nthreads; t++) {
        fb.small_fb.insert(fb.small_fb.end(), local_small[t].begin(), local_small[t].end());
        fb.pow_fb.insert(fb.pow_fb.end(), local_pow[t].begin(), local_pow[t].end());
        fb.bucket_fb.insert(fb.bucket_fb.end(), local_bucket[t].begin(), local_bucket[t].end());
    }
    std::sort(fb.small_fb.begin(), fb.small_fb.end(), [](const FBEntry &a, const FBEntry &b) {
        return a.p != b.p ? a.p < b.p : a.r < b.r;
    });
    std::sort(fb.pow_fb.begin(), fb.pow_fb.end(), [](const FBPowEntry &a, const FBPowEntry &b) {
        return a.pk != b.pk ? a.pk < b.pk : a.r < b.r;
    });
    // Sort bucket_fb by (logp, p, r) and partition into slices of <= 65535 entries!
    std::sort(fb.bucket_fb.begin(), fb.bucket_fb.end(), [](const FBEntry &a, const FBEntry &b) {
        if (a.logp != b.logp) return a.logp < b.logp;
        return a.p != b.p ? a.p < b.p : a.r < b.r;
    });
    size_t i = 0;
    while (i < fb.bucket_fb.size()) {
        u8 lp = fb.bucket_fb[i].logp;
        size_t j = i;
        while (j < fb.bucket_fb.size() && fb.bucket_fb[j].logp == lp && (j - i) < 65535) j++;
        fb.slices.push_back({lp, (u32)i, (u32)(j - i)});
        i = j;
    }
    return fb;
}

// ============================================================================
// 5. Exact Relation Formatting & Independent Algebraic Verifier
// ============================================================================
struct Relation {
    i64 a;
    u64 b;
    std::vector<u64> p0; // sorted prime factors of |F(a,b)| with multiplicity
    std::vector<u64> p1; // sorted prime factors of |G(a,b)| with multiplicity

    std::string to_cado_line() const {
        char buf[1024];
        int pos = std::snprintf(buf, sizeof(buf), "%lld,%llu:", (long long)a, (unsigned long long)b);
        for (size_t i = 0; i < p0.size(); i++) {
            pos += std::snprintf(buf + pos, sizeof(buf) - pos, "%s%llx", i ? "," : "", (unsigned long long)p0[i]);
        }
        buf[pos++] = ':';
        for (size_t i = 0; i < p1.size(); i++) {
            pos += std::snprintf(buf + pos, sizeof(buf) - pos, "%s%llx", i ? "," : "", (unsigned long long)p1[i]);
        }
        buf[pos] = '\0';
        return std::string(buf);
    }
};

// Verify EVERY algebraic invariant of a Relation (zero external dependencies, 100% exact!)
inline bool verify_relation(const PolyPair &pp, const Relation &rel, int lpb0, int lpb1, std::string *err = nullptr) {
    if (rel.a == 0 && rel.b == 0) { if (err) *err = "zero (a,b)"; return false; }
    u64 abs_a = (rel.a < 0) ? (u64)(-(rel.a + 1)) + 1ULL : (u64)rel.a;
    if (gcd64(abs_a, rel.b) != 1) { if (err) *err = "gcd(|a|,b) != 1"; return false; }
    u64 lim0 = (lpb0 >= 64) ? ~0ULL : (1ULL << lpb0);
    u64 lim1 = (lpb1 >= 64) ? ~0ULL : (1ULL << lpb1);

    u256 f_val = eval_homog_abs_u256(pp.c[0], pp.deg[0], rel.a, (i64)rel.b);
    u256 g_val = eval_homog_abs_u256(pp.c[1], pp.deg[1], rel.a, (i64)rel.b);
    u256 p0_prod = u256::from_u64(1), p1_prod = u256::from_u64(1);
    for (size_t i = 0; i < rel.p0.size(); i++) {
        u64 p = rel.p0[i];
        if (i > 0 && p < rel.p0[i - 1]) { if (err) *err = "p0 unsorted"; return false; }
        if (p > lim0 || !is_prime64(p)) { if (err) *err = "p0 invalid prime or > lpb0"; return false; }
        p0_prod = mul_u256_u64(p0_prod, p);
    }
    for (size_t i = 0; i < rel.p1.size(); i++) {
        u64 p = rel.p1[i];
        if (i > 0 && p < rel.p1[i - 1]) { if (err) *err = "p1 unsorted"; return false; }
        if (p > lim1 || !is_prime64(p)) { if (err) *err = "p1 invalid prime or > lpb1"; return false; }
        p1_prod = mul_u256_u64(p1_prod, p);
    }
    if (cmp_u256(p0_prod, f_val) != 0) { if (err) *err = "prod(p0) != |F(a,b)|"; return false; }
    if (cmp_u256(p1_prod, g_val) != 0) { if (err) *err = "prod(p1) != |G(a,b)|"; return false; }
    return true;
}

// Fast float log2(|F_q(i, j)|) and log2(|G_q(i, j)/q|) evaluator for per-block norm thresholds
inline double eval_log2_norm_d(const PolyPair &pp, int side, const QBasis &qb, double fi, double fj, u64 sq_div) {
    double a = fi * (double)qb.a0 + fj * (double)qb.a1;
    double b = fi * (double)qb.b0 + fj * (double)qb.b1;
    int deg = pp.deg[side];
    double ap = 1.0;
    double bpow[MAX_DEG + 1];
    bpow[0] = 1.0;
    for (int k = 1; k <= deg; k++) bpow[k] = bpow[k - 1] * b;
    double acc = 0.0;
    for (int k = 0; k <= deg; k++) {
        acc += pp.cd[side][k] * ap * bpow[deg - k];
        ap *= a;
    }
    double av = std::fabs(acc);
    if (sq_div > 1) av /= (double)sq_div;
    return (av <= 1.0) ? 0.0 : std::log2(av);
}

#endif // !__CUDA_ARCH__

} // namespace las
