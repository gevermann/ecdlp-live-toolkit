// Clean-room MIT shared header for 2D Conjugation NFS special-q lattice sieving (CPU + CUDA).
// Compatible bit-for-bit with CADO-NFS .poly inputs (poly0/poly1 and classic Y0..Yd/c0..cd up to
// degree 8, 320-bit exact homogeneous norms covering CP3-240, SS-384, SS-512 up to I=18) and
// CADO-NFS .rels output format (CP3-240 autom3.2g, SS-384 autom2.2g / autom2-neg, or galois=none).
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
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
#define LAS_UNROLL _Pragma("unroll")
#else
#define LAS_HD inline
#if defined(__clang__)
#define LAS_UNROLL _Pragma("unroll")
#else
#define LAS_UNROLL
#endif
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
    u64 w[5]; // 320-bit little-endian: w[0]..w[4]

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

LAS_HD bool mul_u256_u64_checked(const u256 &a, u64 b, u256 &out) {
    u128 c = 0;
    for (int i = 0; i < 5; i++) {
        u128 p = (u128)a.w[i] * b + c;
        out.w[i] = (u64)p;
        c = p >> 64;
    }
    return (c == 0);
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

// Exact odd inverse mod 2^64 via Newton-Raphson (5 multiplies, zero divisions)
LAS_HD u64 inv_mod_2_64(u64 p) {
    u64 inv = p; // exact mod 8 for odd p
    inv *= 2ULL - p * inv;
    inv *= 2ULL - p * inv;
    inv *= 2ULL - p * inv;
    inv *= 2ULL - p * inv;
    inv *= 2ULL - p * inv;
    return inv;
}

// Fast Hensel exact division of u256 by odd p >= 3 using pinv = p^{-1} mod 2^64.
// Returns true and updates val = val / p iff p | val; otherwise returns false and leaves val unchanged.
LAS_HD bool divexact_u256_odd(u256 &val, u64 p, u64 pinv) {
    if (val.is_zero() || (p & 1ULL) == 0 || p == 1ULL) return false;
    int top = 4;
    while (top > 0 && val.w[top] == 0) top--;
    u64 q0[5];
    u64 borrow = 0;
    for (int i = 0; i <= top; i++) {
        u64 vi = val.w[i];
        u64 sub = vi - borrow;
        u64 b1 = (vi < borrow) ? 1ULL : 0ULL;
        u64 qi = sub * pinv;
        q0[i] = qi;
        u64 hi = (u64)(((u128)qi * p) >> 64);
        borrow = hi + b1;
    }
    if (borrow != 0) return false;
    for (int i = 0; i <= top; i++) val.w[i] = q0[i];
    return true;
}

// Strip all factors of 2 from u256, returning multiplicity (returns 0 if val == 0)
LAS_HD int strip_pow2_u256(u256 &val) {
    if (val.is_zero()) return 0;
    int total = 0;
    while (val.w[0] == 0) {
        val.w[0] = val.w[1];
        val.w[1] = val.w[2];
        val.w[2] = val.w[3];
        val.w[3] = val.w[4];
        val.w[4] = 0;
        total += 64;
    }
#ifdef __CUDA_ARCH__
    int sh = __ffsll((long long)val.w[0]) - 1;
#else
    int sh = __builtin_ctzll(val.w[0]);
#endif
    if (sh > 0) {
        int rsh = 64 - sh;
        val.w[0] = (val.w[0] >> sh) | (val.w[1] << rsh);
        val.w[1] = (val.w[1] >> sh) | (val.w[2] << rsh);
        val.w[2] = (val.w[2] >> sh) | (val.w[3] << rsh);
        val.w[3] = (val.w[3] >> sh) | (val.w[4] << rsh);
        val.w[4] = (val.w[4] >> sh);
        total += sh;
    }
    return total;
}

// Exact remainder & quotient by 64-bit divisor d > 0 (fast 32-bit divisor path avoids __udivti3)
LAS_HD u64 divrem_u256_u64(const u256 &a, u64 d, u256 &q) {
    if (d <= 0xffffffffULL) {
        u64 rem = 0;
        for (int i = 4; i >= 0; i--) {
            u64 hi32 = a.w[i] >> 32;
            u64 lo32 = a.w[i] & 0xffffffffULL;
            u64 cur1 = (rem << 32) | hi32;
            u64 q1 = cur1 / d;
            rem = cur1 - q1 * d;
            u64 cur0 = (rem << 32) | lo32;
            u64 q0 = cur0 / d;
            rem = cur0 - q0 * d;
            q.w[i] = (q1 << 32) | q0;
        }
        return rem;
    }
    u64 rem = 0;
    for (int i = 4; i >= 0; i--) {
        u128 cur = ((u128)rem << 64) | a.w[i];
        q.w[i] = (u64)(cur / d);
        rem = (u64)(cur % d);
    }
    return rem;
}

LAS_HD u64 mod_u256_u64(const u256 &a, u64 d) {
    if (d <= 0xffffffffULL) {
        u64 rem = 0;
        for (int i = 4; i >= 0; i--) {
            rem = ((rem << 32) | (a.w[i] >> 32)) % d;
            rem = ((rem << 32) | (a.w[i] & 0xffffffffULL)) % d;
        }
        return rem;
    }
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

// Exact homogeneous polynomial norm |sum_{k=0}^deg c[k] * a^k * b^{deg-k}| in 320 bits.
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
// 2. Fast Barrett / 64-bit & 128-bit Montgomery Arithmetic + Cofactorization
// ============================================================================
// Exact Barrett modulo for ANY u64 x and ANY u32 p >= 2 using precomputed inv = (~0ULL) / p
LAS_HD u32 fast_mod64(u64 x, u32 p, u64 inv) {
    u64 q = (u64)(((u128)x * inv) >> 64);
    u64 r = x - q * (u64)p;
    if (r >= (u64)p) r -= (u64)p;
    return (u32)r;
}

LAS_HD u32 fast_mod_i64(i64 v, u32 p, u64 inv) {
    if (v >= 0) return fast_mod64((u64)v, p, inv);
    u64 av = (u64)(-(v + 1)) + 1ULL;
    u32 r = fast_mod64(av, p, inv);
    return r ? (p - r) : 0u;
}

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
    if (!a) return b;
    if (!b) return a;
#ifdef __CUDA_ARCH__
    int sh = __ffs((int)(a | b)) - 1;
    a >>= __ffs((int)a) - 1;
    do {
        b >>= __ffs((int)b) - 1;
        if (a > b) { u32 t = a; a = b; b = t; }
        b -= a;
    } while (b != 0);
#else
    int sh = __builtin_ctz(a | b);
    a >>= __builtin_ctz(a);
    do {
        b >>= __builtin_ctz(b);
        if (a > b) { u32 t = a; a = b; b = t; }
        b -= a;
    } while (b != 0);
#endif
    return a << sh;
}

LAS_HD u64 invmod64(u64 a, u64 m) {
    if (m <= 1ULL) return 0;
    u64 r0 = m, r1 = a % m;
    i128 t0 = 0, t1 = 1;
    while (r1 != 0) {
        u64 q = r0 / r1;
        u64 nr = r0 - q * r1;
        i128 nt = t0 - (i128)q * t1;
        r0 = r1; r1 = nr;
        t0 = t1; t1 = nt;
    }
    if (r0 != 1ULL) return 0;
    return (u64)(t0 < 0 ? t0 + (i128)m : t0);
}

// 4-way branchless active-masked Euclidean modular inverse for 32-bit moduli m[k] >= 2 (CPU ILP)
LAS_HD void invmod32_euclid_4x_masked(const u32 a[4], const u32 m[4], u32 out[4]) {
    u32 r0[4] = {m[0], m[1], m[2], m[3]};
    u32 r1[4] = {a[0], a[1], a[2], a[3]};
    i64 t0[4] = {0, 0, 0, 0};
    i64 t1[4] = {1, 1, 1, 1};
    while (r1[0] | r1[1] | r1[2] | r1[3]) {
        for (int k = 0; k < 4; k++) {
            u32 d = r1[k];
            u32 div = d ? d : 1u;
            u32 q = d ? (r0[k] / div) : 0u;
            u32 nr = r0[k] - q * d;
            i64 nt = t0[k] - (i64)q * t1[k];
            r0[k] = d ? d : r0[k];
            r1[k] = d ? nr : 0u;
            t0[k] = d ? t1[k] : t0[k];
            t1[k] = d ? nt : t1[k];
        }
    }
    for (int k = 0; k < 4; k++) {
        out[k] = (r0[k] == 1) ? (u32)(t0[k] < 0 ? t0[k] + (i64)m[k] : t0[k]) : 0u;
    }
}

// Unsigned binary modular inverse for odd n < 2^64 and 0 < a < n.
// Returns a^(-1) mod n if gcd(a, n) == 1, else 0 and sets out_gcd = gcd(a, n).
LAS_HD u64 invmod64_odd(u64 a, u64 n, u64 &out_gcd) {
    if (a == 0) { out_gcd = n; return 0; }
    u64 u = a, v = n;
    u64 x1 = 1, x2 = 0;
    u64 half_n = (n >> 1) + 1ULL;
    while (u != 1 && v != 1) {
        while ((u & 1) == 0) {
            u >>= 1;
            x1 = (x1 & 1) ? ((x1 >> 1) + half_n) : (x1 >> 1);
        }
        while ((v & 1) == 0) {
            v >>= 1;
            x2 = (x2 & 1) ? ((x2 >> 1) + half_n) : (x2 >> 1);
        }
        if (u >= v) {
            u -= v;
            x1 = (x1 >= x2) ? (x1 - x2) : (x1 + (n - x2));
            if (u == 0) { out_gcd = v; return 0; }
        } else {
            v -= u;
            x2 = (x2 >= x1) ? (x2 - x1) : (x2 + (n - x1));
            if (v == 0) { out_gcd = u; return 0; }
        }
    }
    out_gcd = 1;
    return (u == 1) ? x1 : x2;
}

// Unsigned binary modular inverse for odd n < 2^127 and 0 < a < n.
LAS_HD u128 invmod128_odd(u128 a, u128 n, u128 &out_gcd) {
    if (a == 0) { out_gcd = n; return 0; }
    u128 u = a, v = n;
    u128 x1 = 1, x2 = 0;
    u128 half_n = (n >> 1) + 1;
    while (u != 1 && v != 1) {
        while ((u & 1) == 0) {
            u >>= 1;
            x1 = (x1 & 1) ? ((x1 >> 1) + half_n) : (x1 >> 1);
        }
        while ((v & 1) == 0) {
            v >>= 1;
            x2 = (x2 & 1) ? ((x2 >> 1) + half_n) : (x2 >> 1);
        }
        if (u >= v) {
            u -= v;
            x1 = (x1 >= x2) ? (x1 - x2) : (x1 + (n - x2));
            if (u == 0) { out_gcd = v; return 0; }
        } else {
            v -= u;
            x2 = (x2 >= x1) ? (x2 - x1) : (x2 + (n - x1));
            if (v == 0) { out_gcd = u; return 0; }
        }
    }
    out_gcd = 1;
    return (u == 1) ? x1 : x2;
}

// 64-bit Montgomery arithmetic (overflow-free for ALL odd moduli n in [3, 2^64 - 1])
struct Mont64 {
    using Uint = u64;
    u64 n;
    u64 ninv; // -n^(-1) mod 2^64
    u64 one;  // 2^64 mod n
    u64 r2;   // 2^128 mod n

    LAS_HD explicit Mont64(u64 mod, bool need_r2 = true) : n(mod) {
        u64 inv = inv_mod_2_64(mod);
        ninv = (u64)(0ULL - inv);
        one = (u64)((0ULL - mod) % mod);
        r2 = need_r2 ? (u64)(((u128)one * one) % mod) : 0ULL;
    }
    LAS_HD u64 redc(u128 t) const {
        u64 t_lo = (u64)t;
        u64 m = t_lo * ninv;
        u128 mn = (u128)m * n;
        u128 s = (u128)(u64)(t >> 64) + (u64)(mn >> 64) + (t_lo != 0 ? 1ULL : 0ULL);
        if (s >= n) s -= n;
        return (u64)s;
    }
    LAS_HD u64 mul(u64 a, u64 b) const { return redc((u128)a * b); }
    LAS_HD u64 sqr(u64 a) const { return redc((u128)a * a); }
    LAS_HD u64 add(u64 a, u64 b) const { u64 s = a + b; return (s >= n || s < a) ? s - n : s; }
    LAS_HD u64 sub(u64 a, u64 b) const { return (a >= b) ? a - b : a - b + n; }
    LAS_HD u64 to(u64 x) const { return mul((x >= n) ? (x % n) : x, r2); }
    LAS_HD u64 from(u64 x) const { return redc((u128)x); }
    LAS_HD u64 gcd_n(u64 x) const { return gcd64(x, n); }
    LAS_HD u64 inv_mont(u64 x_m, u64 &out_g) const {
        u64 inv_raw = invmod64_odd(x_m, n, out_g);
        if (inv_raw == 0) return 0;
        return mul(mul(inv_raw, r2), r2);
    }
};

// Fast 1-base strong-PRP (base a=2, left-to-right binary exp, ZERO r2 setup)
LAS_HD bool is_prp64_base2(u64 n) {
    if (n < 2) return false;
    if (n == 2 || n == 3 || n == 5 || n == 7) return true;
    if ((n & 1) == 0 || n % 3 == 0 || n % 5 == 0 || n % 7 == 0) return false;
    if (n < 121) return true;
    Mont64 M(n, false);
    u64 d = n - 1;
#ifdef __CUDA_ARCH__
    int s = __ffsll((long long)d) - 1;
    d >>= s;
    int top = 63 - __clzll((long long)d);
#else
    int s = __builtin_ctzll(d);
    d >>= s;
    int top = 63 - __builtin_clzll(d);
#endif
    u64 one = M.one, neg1 = n - one;
    u64 x = M.add(one, one);
    for (int bit = top - 1; bit >= 0; bit--) {
        x = M.sqr(x);
        if ((d >> bit) & 1ULL) x = M.add(x, x);
    }
    if (x == one || x == neg1) return true;
    for (int r = 1; r < s; r++) {
        x = M.sqr(x);
        if (x == neg1) return true;
    }
    return false;
}

LAS_HD bool is_prime64(u64 n) {
    if (n < 2) return false;
    if (n == 2 || n == 3 || n == 5 || n == 7) return true;
    if ((n & 1) == 0 || n % 3 == 0 || n % 5 == 0 || n % 7 == 0) return false;
    if (n < 121) return true;
    if (!is_prp64_base2(n)) return false;
    Mont64 M(n, true);
    u64 d = n - 1;
#ifdef __CUDA_ARCH__
    int s = __ffsll((long long)d) - 1;
#else
    int s = __builtin_ctzll(d);
#endif
    d >>= s;
    u64 one = M.one, neg1 = n - one;
    if (n < 4759123141ULL) {
        const u64 bases3[2] = {7ULL, 61ULL};
        for (int bi = 0; bi < 2; bi++) {
            u64 a = bases3[bi] % n;
            if (a == 0) continue;
            u64 b = M.to(a), x = one, e = d;
            while (e) {
                if (e & 1) x = M.mul(x, b);
                b = M.sqr(b);
                e >>= 1;
            }
            if (x == one || x == neg1) continue;
            bool comp = true;
            for (int r = 1; r < s; r++) {
                x = M.sqr(x);
                if (x == neg1) { comp = false; break; }
            }
            if (comp) return false;
        }
        return true;
    }
    const u64 bases6[6] = {325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL};
    for (int bi = 0; bi < 6; bi++) {
        u64 a = bases6[bi] % n;
        if (a == 0) continue;
        u64 b = M.to(a), x = one, e = d;
        while (e) {
            if (e & 1) x = M.mul(x, b);
            b = M.sqr(b);
            e >>= 1;
        }
        if (x == one || x == neg1) continue;
        bool comp = true;
        for (int r = 1; r < s; r++) {
            x = M.sqr(x);
            if (x == neg1) { comp = false; break; }
        }
        if (comp) return false;
    }
    return true;
}

LAS_HD int ctz64(u64 x) {
    if (!x) return 64;
#ifdef __CUDA_ARCH__
    return __ffsll((long long)x) - 1;
#else
    return __builtin_ctzll(x);
#endif
}

LAS_HD int ctz128(u128 x) {
    u64 lo = (u64)x;
#ifdef __CUDA_ARCH__
    return lo ? (__ffsll((long long)lo) - 1) : (64 + __ffsll((long long)(u64)(x >> 64)) - 1);
#else
    return lo ? __builtin_ctzll(lo) : (64 + __builtin_ctzll((u64)(x >> 64)));
#endif
}

LAS_HD int bitlen128(u128 x) {
    u64 hi = (u64)(x >> 64);
    if (hi) {
#ifdef __CUDA_ARCH__
        return 128 - __clzll((long long)hi);
#else
        return 128 - __builtin_clzll(hi);
#endif
    }
    u64 lo = (u64)x;
    if (!lo) return 0;
#ifdef __CUDA_ARCH__
    return 64 - __clzll((long long)lo);
#else
    return 64 - __builtin_clzll(lo);
#endif
}

LAS_HD u128 gcd128(u128 a, u128 b) {
    if (!a) return b;
    if (!b) return a;
    int sh = ctz128(a | b);
    a >>= ctz128(a);
    do {
        b >>= ctz128(b);
        if (a > b) { u128 t = a; a = b; b = t; }
        if (b <= ~0ULL) return (u128)gcd64((u64)a, (u64)b) << sh;
        b -= a;
    } while (b != 0);
    return a << sh;
}

// 128-bit CIOS Montgomery arithmetic (requires odd modulus n in [3, 2^127 - 1])
struct Mont128 {
    using Uint = u128;
    u128 n;
    u64 ninv; // -n^(-1) mod 2^64
    u128 one; // 2^128 mod n
    u128 r2;  // 2^256 mod n

    LAS_HD explicit Mont128(u128 mod, bool need_r2 = true) : n(mod) {
        u64 inv = inv_mod_2_64((u64)mod);
        ninv = (u64)(0ULL - inv);
        int b = bitlen128(mod); // 2..127 (strict precondition: mod < 2^127!)
        u128 r = (b >= 128) ? ((u128)0 - mod) : (((u128)1 << b) - mod);
        for (int i = b; i < 128; i++) {
            r <<= 1;
            if (r >= mod) r -= mod;
        }
        one = r;
        if (need_r2) {
            u128 t = add(one, one);
            t = add(t, t); // 2^2 * R
            t = sqr(t);    // 2^4 * R
            t = sqr(t);    // 2^8 * R
            t = sqr(t);    // 2^16 * R
            t = sqr(t);    // 2^32 * R
            t = sqr(t);    // 2^64 * R
            r2 = sqr(t);   // 2^128 * R = 2^256 mod n
        } else {
            r2 = 0;
        }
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
    LAS_HD u128 sqr(u128 a) const {
        u64 a0 = (u64)a, a1 = (u64)(a >> 64);
        u64 n0 = (u64)n, n1 = (u64)(n >> 64);
        u128 p00 = (u128)a0 * a0;
        u128 p01 = (u128)a0 * a1;
        u128 p11 = (u128)a1 * a1;
        u64 t0 = (u64)p00;
        u128 s1 = (p00 >> 64) + (u64)p01 + (u64)p01;
        u64 t1 = (u64)s1;
        u128 s2 = (s1 >> 64) + (p01 >> 64) + (p01 >> 64) + (u64)p11;
        u64 t2 = (u64)s2;
        u64 t3 = (u64)((s2 >> 64) + (p11 >> 64));

        u64 m = t0 * ninv;
        u128 p = (u128)m * n0 + t0; u128 c = p >> 64;
        p = (u128)m * n1 + t1 + c; t1 = (u64)p; c = p >> 64;
        p = (u128)t2 + c; t2 = (u64)p; c = p >> 64;
        t3 += (u64)c;

        m = t1 * ninv;
        p = (u128)m * n0 + t1; c = p >> 64;
        p = (u128)m * n1 + t2 + c; t2 = (u64)p; c = p >> 64;
        p = (u128)t3 + c; t3 = (u64)p; u64 ov = (u64)(p >> 64);
        u128 res = ((u128)t3 << 64) | t2;
        if (ov || res >= n) res -= n;
        return res;
    }
    LAS_HD u128 add(u128 a, u128 b) const { u128 s = a + b; return (s >= n || s < a) ? s - n : s; }
    LAS_HD u128 sub(u128 a, u128 b) const { return (a >= b) ? a - b : a - b + n; }
    LAS_HD u128 to(u128 x) const { return mul((x >= n) ? (x % n) : x, r2); }
    LAS_HD u128 from(u128 x) const {
        u64 t0 = (u64)x, t1 = (u64)(x >> 64);
        u64 n0 = (u64)n, n1 = (u64)(n >> 64);
        u64 m = t0 * ninv;
        u128 p = (u128)m * n0 + t0; u128 c = p >> 64;
        p = (u128)m * n1 + t1 + c;
        t0 = (u64)p; t1 = (u64)(p >> 64);
        m = t0 * ninv;
        p = (u128)m * n0 + t0; c = p >> 64;
        p = (u128)m * n1 + t1 + c;
        t0 = (u64)p; t1 = (u64)(p >> 64);
        u128 res = ((u128)t1 << 64) | t0;
        if (res >= n) res -= n;
        return res;
    }
    LAS_HD u128 gcd_n(u128 x) const { return gcd128(x, n); }
    LAS_HD u128 inv_mont(u128 x_m, u128 &out_g) const {
        u128 inv_raw = invmod128_odd(x_m, n, out_g);
        if (inv_raw == 0) return 0;
        return mul(mul(inv_raw, r2), r2);
    }
};

// 32-bit odd Hensel inverse: a^(-1) mod 2^32
LAS_HD u32 inv_mod_2_32(u32 a) {
    u32 x = a;
    x *= 2u - a * x;
    x *= 2u - a * x;
    x *= 2u - a * x;
    x *= 2u - a * x;
    return x;
}

// 96-bit unsigned integer (3 x 32-bit limbs) for ultra-fast GPU/CPU Montgomery cofactorization (mfb <= 96)
struct u96 {
    u32 w[3];
    u96() = default;
    LAS_HD u96(u32 v) : w{v, 0u, 0u} {}
    LAS_HD static u96 zero() { return u96(0u); }
    LAS_HD static u96 from_u64(u64 x) { u96 r; r.w[0] = (u32)x; r.w[1] = (u32)(x >> 32); r.w[2] = 0u; return r; }
    LAS_HD static u96 from_u128(u128 x) { u96 r; r.w[0] = (u32)x; r.w[1] = (u32)(x >> 32); r.w[2] = (u32)(x >> 64); return r; }
    LAS_HD u128 to_u128() const { return (u128)w[0] | ((u128)w[1] << 32) | ((u128)w[2] << 64); }
    LAS_HD bool is_zero() const { return (w[0] | w[1] | w[2]) == 0u; }
    LAS_HD bool operator==(const u96 &o) const { return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2]; }
    LAS_HD bool operator!=(const u96 &o) const { return !(*this == o); }
    LAS_HD bool operator==(u32 v) const { return w[2] == 0u && w[1] == 0u && w[0] == v; }
    LAS_HD bool operator!=(u32 v) const { return !(*this == v); }
    LAS_HD bool operator>(u32 v) const { return w[2] != 0u || w[1] != 0u || w[0] > v; }
    LAS_HD bool operator<(const u96 &o) const {
        if (w[2] != o.w[2]) return w[2] < o.w[2];
        if (w[1] != o.w[1]) return w[1] < o.w[1];
        return w[0] < o.w[0];
    }
    LAS_HD bool operator>=(const u96 &o) const { return !(*this < o); }
};

LAS_HD int bitlen96(const u96 &x) {
    if (x.w[2]) {
#ifdef __CUDA_ARCH__
        return 96 - __clz((int)x.w[2]);
#else
        return 96 - __builtin_clz(x.w[2]);
#endif
    }
    if (x.w[1]) {
#ifdef __CUDA_ARCH__
        return 64 - __clz((int)x.w[1]);
#else
        return 64 - __builtin_clz(x.w[1]);
#endif
    }
    if (x.w[0]) {
#ifdef __CUDA_ARCH__
        return 32 - __clz((int)x.w[0]);
#else
        return 32 - __builtin_clz(x.w[0]);
#endif
    }
    return 0;
}

// 96-bit 3-limb CIOS Montgomery arithmetic (requires odd modulus n in [3, 2^96 - 1]).
// Uses inline PTX mad.lo.cc/madc.hi.cc on CUDA (18 32-bit mads/mul, 0 stack, ~64-80 regs!).
struct Mont96 {
    using Uint = u96;
    u96 n;
    u32 ninv; // -n^(-1) mod 2^32
    u96 one;  // 2^96 mod n
    u96 r2;   // 2^192 mod n

    LAS_HD explicit Mont96(u96 mod, bool need_r2 = true) : n(mod) {
        ninv = 0u - inv_mod_2_32(mod.w[0]);
        int b = bitlen96(mod); // 2..96
        u96 r;
        if (b >= 96) {
            // 2^96 - mod
            u64 bw = (u64)0u - (u64)mod.w[0];
            r.w[0] = (u32)bw;
            bw = (u64)0u - (u64)mod.w[1] - ((bw >> 63) & 1u);
            r.w[1] = (u32)bw;
            bw = (u64)0u - (u64)mod.w[2] - ((bw >> 63) & 1u);
            r.w[2] = (u32)bw;
        } else {
            u128 m128 = mod.to_u128();
            u128 r128 = ((u128)1 << b) - m128;
            for (int i = b; i < 96; i++) {
                r128 <<= 1;
                if (r128 >= m128) r128 -= m128;
            }
            r = u96::from_u128(r128);
        }
        one = r;
        if (need_r2) {
            // 2^3 * R -> 5 squarings -> 2^96 * R = 2^192 mod n!
            u96 t = add(one, one);
            t = add(t, t);
            t = add(t, t); // 2^3 * R
            t = sqr(t);    // 2^6 * R
            t = sqr(t);    // 2^12 * R
            t = sqr(t);    // 2^24 * R
            t = sqr(t);    // 2^48 * R
            r2 = sqr(t);   // 2^96 * R = 2^192 mod n
        } else {
            r2 = u96::zero();
        }
    }

    LAS_HD u96 add(u96 a, u96 b) const {
#if defined(__NVCC__) && defined(__CUDA_ARCH__)
        u32 s0, s1, s2, c;
        asm("add.cc.u32  %0, %4, %7;\n\t"
            "addc.cc.u32 %1, %5, %8;\n\t"
            "addc.cc.u32 %2, %6, %9;\n\t"
            "addc.u32    %3, 0, 0;\n\t"
            : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=r"(c)
            : "r"(a.w[0]), "r"(a.w[1]), "r"(a.w[2]),
              "r"(b.w[0]), "r"(b.w[1]), "r"(b.w[2]));
        u32 d0, d1, d2, bw;
        asm("sub.cc.u32  %0, %4, %7;\n\t"
            "subc.cc.u32 %1, %5, %8;\n\t"
            "subc.cc.u32 %2, %6, %9;\n\t"
            "subc.u32    %3, 0, 0;\n\t"
            : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=r"(bw)
            : "r"(s0), "r"(s1), "r"(s2),
              "r"(n.w[0]), "r"(n.w[1]), "r"(n.w[2]));
        u96 res;
        bool use_d = (c != 0u || bw == 0u);
        res.w[0] = use_d ? d0 : s0;
        res.w[1] = use_d ? d1 : s1;
        res.w[2] = use_d ? d2 : s2;
        return res;
#else
        u64 s0 = (u64)a.w[0] + b.w[0];
        u64 s1 = (s0 >> 32) + (u64)a.w[1] + b.w[1];
        u64 s2 = (s1 >> 32) + (u64)a.w[2] + b.w[2];
        u32 c = (u32)(s2 >> 32);
        u96 s; s.w[0] = (u32)s0; s.w[1] = (u32)s1; s.w[2] = (u32)s2;
        if (c || s >= n) {
            u64 d0 = (u64)s.w[0] - n.w[0];
            u64 d1 = (u64)s.w[1] - n.w[1] - ((d0 >> 63) & 1u);
            u64 d2 = (u64)s.w[2] - n.w[2] - ((d1 >> 63) & 1u);
            s.w[0] = (u32)d0; s.w[1] = (u32)d1; s.w[2] = (u32)d2;
        }
        return s;
#endif
    }

    LAS_HD u96 sub(u96 a, u96 b) const {
#if defined(__NVCC__) && defined(__CUDA_ARCH__)
        u32 d0, d1, d2, bw;
        asm("sub.cc.u32  %0, %4, %7;\n\t"
            "subc.cc.u32 %1, %5, %8;\n\t"
            "subc.cc.u32 %2, %6, %9;\n\t"
            "subc.u32    %3, 0, 0;\n\t"
            : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=r"(bw)
            : "r"(a.w[0]), "r"(a.w[1]), "r"(a.w[2]),
              "r"(b.w[0]), "r"(b.w[1]), "r"(b.w[2]));
        u32 m0 = n.w[0] & bw, m1 = n.w[1] & bw, m2 = n.w[2] & bw;
        asm("add.cc.u32  %0, %0, %3;\n\t"
            "addc.cc.u32 %1, %1, %4;\n\t"
            "addc.u32    %2, %2, %5;\n\t"
            : "+&r"(d0), "+&r"(d1), "+&r"(d2)
            : "r"(m0), "r"(m1), "r"(m2));
        u96 res; res.w[0] = d0; res.w[1] = d1; res.w[2] = d2;
        return res;
#else
        u64 d0 = (u64)a.w[0] - b.w[0];
        u64 d1 = (u64)a.w[1] - b.w[1] - ((d0 >> 63) & 1u);
        u64 d2 = (u64)a.w[2] - b.w[2] - ((d1 >> 63) & 1u);
        u96 r; r.w[0] = (u32)d0; r.w[1] = (u32)d1; r.w[2] = (u32)d2;
        if ((d2 >> 63) & 1u) {
            u64 s0 = (u64)r.w[0] + n.w[0];
            u64 s1 = (s0 >> 32) + (u64)r.w[1] + n.w[1];
            u64 s2 = (s1 >> 32) + (u64)r.w[2] + n.w[2];
            r.w[0] = (u32)s0; r.w[1] = (u32)s1; r.w[2] = (u32)s2;
        }
        return r;
#endif
    }

    // Divide x by 2 mod odd n (1 cycle!)
    LAS_HD u96 halve(u96 x) const {
        u32 carry = 0u;
        if (x.w[0] & 1u) {
            u64 s0 = (u64)x.w[0] + n.w[0];
            u64 s1 = (s0 >> 32) + (u64)x.w[1] + n.w[1];
            u64 s2 = (s1 >> 32) + (u64)x.w[2] + n.w[2];
            x.w[0] = (u32)s0; x.w[1] = (u32)s1; x.w[2] = (u32)s2;
            carry = (u32)(s2 >> 32);
        }
        u96 r;
        r.w[0] = (x.w[0] >> 1) | (x.w[1] << 31);
        r.w[1] = (x.w[1] >> 1) | (x.w[2] << 31);
        r.w[2] = (x.w[2] >> 1) | (carry << 31);
        return r;
    }

    LAS_HD u96 mul(u96 a, u96 b) const {
        const u32 b0 = b.w[0], b1 = b.w[1], b2 = b.w[2];
        const u32 n0 = n.w[0], n1 = n.w[1], n2 = n.w[2];
        u32 t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u;
#if defined(__NVCC__) && defined(__CUDA_ARCH__)
        #pragma unroll
        for (int i = 0; i < 3; i++) {
            u32 ai = a.w[i];
            u32 t4 = 0u;
            asm("mad.lo.cc.u32  %0, %5, %6, %0;\n\t"
                "madc.lo.cc.u32 %1, %5, %7, %1;\n\t"
                "madc.lo.cc.u32 %2, %5, %8, %2;\n\t"
                "addc.cc.u32    %3, %3, 0;\n\t"
                "addc.u32       %4, %4, 0;\n\t"
                "mad.hi.cc.u32  %1, %5, %6, %1;\n\t"
                "madc.hi.cc.u32 %2, %5, %7, %2;\n\t"
                "madc.hi.cc.u32 %3, %5, %8, %3;\n\t"
                "addc.u32       %4, %4, 0;\n\t"
                : "+&r"(t0), "+&r"(t1), "+&r"(t2), "+&r"(t3), "+&r"(t4)
                : "r"(ai), "r"(b0), "r"(b1), "r"(b2));
            u32 m = t0 * ninv;
            asm("mad.lo.cc.u32  %0, %5, %6, %0;\n\t"
                "madc.lo.cc.u32 %1, %5, %7, %1;\n\t"
                "madc.lo.cc.u32 %2, %5, %8, %2;\n\t"
                "addc.cc.u32    %3, %3, 0;\n\t"
                "addc.u32       %4, %4, 0;\n\t"
                "mad.hi.cc.u32  %0, %5, %6, %1;\n\t"
                "madc.hi.cc.u32 %1, %5, %7, %2;\n\t"
                "madc.hi.cc.u32 %2, %5, %8, %3;\n\t"
                "addc.u32       %3, %4, 0;\n\t"
                : "+&r"(t0), "+&r"(t1), "+&r"(t2), "+&r"(t3), "+&r"(t4)
                : "r"(m), "r"(n0), "r"(n1), "r"(n2));
        }
        u32 d0, d1, d2, bw;
        asm("sub.cc.u32  %0, %4, %7;\n\t"
            "subc.cc.u32 %1, %5, %8;\n\t"
            "subc.cc.u32 %2, %6, %9;\n\t"
            "subc.u32    %3, 0, 0;\n\t"
            : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=r"(bw)
            : "r"(t0), "r"(t1), "r"(t2), "r"(n0), "r"(n1), "r"(n2));
        u96 res;
        bool use_d = (t3 != 0u || bw == 0u);
        res.w[0] = use_d ? d0 : t0;
        res.w[1] = use_d ? d1 : t1;
        res.w[2] = use_d ? d2 : t2;
        return res;
#else
        for (int i = 0; i < 3; i++) {
            u32 ai = a.w[i];
            u64 acc = (u64)t0 + (u64)ai * b0;
            t0 = (u32)acc;
            acc = (acc >> 32) + (u64)t1 + (u64)ai * b1;
            t1 = (u32)acc;
            acc = (acc >> 32) + (u64)t2 + (u64)ai * b2;
            t2 = (u32)acc;
            acc = (acc >> 32) + (u64)t3;
            t3 = (u32)acc;
            u32 t4 = (u32)(acc >> 32);

            u32 m = t0 * ninv;
            acc = (u64)t0 + (u64)m * n0;
            acc = (acc >> 32) + (u64)t1 + (u64)m * n1;
            t0 = (u32)acc;
            acc = (acc >> 32) + (u64)t2 + (u64)m * n2;
            t1 = (u32)acc;
            acc = (acc >> 32) + (u64)t3;
            t2 = (u32)acc;
            t3 = t4 + (u32)(acc >> 32);
        }
        u96 res; res.w[0] = t0; res.w[1] = t1; res.w[2] = t2;
        if (t3 || res >= n) {
            u64 d0 = (u64)res.w[0] - n0;
            u64 d1 = (u64)res.w[1] - n1 - ((d0 >> 63) & 1u);
            u64 d2 = (u64)res.w[2] - n2 - ((d1 >> 63) & 1u);
            res.w[0] = (u32)d0; res.w[1] = (u32)d1; res.w[2] = (u32)d2;
        }
        return res;
#endif
    }

    LAS_HD u96 sqr(u96 a) const { return mul(a, a); }
    LAS_HD u96 to(u64 x) const {
        u96 v = u96::from_u64(x);
        if (v >= n) v = u96::from_u128((u128)x % n.to_u128());
        return mul(v, r2);
    }
    LAS_HD u96 to_u96(u96 x) const { return mul(x, r2); }
    LAS_HD u96 from(u96 x) const { return mul(x, u96(1u)); }
    LAS_HD u96 gcd_n(u96 x) const { return u96::from_u128(gcd128(x.to_u128(), n.to_u128())); }
};

// Ultra-fast 1-base strong-PRP for odd integers < 2^127
LAS_HD bool is_prp128_base2(u128 n) {
    if (n <= ~0ULL) return is_prp64_base2((u64)n);
    if ((n & 1) == 0 || (n >> 127) != 0) return false;
    Mont128 M(n, false);
    u128 d = n - 1;
    int s = ctz128(d);
    d >>= s;
    int top = bitlen128(d) - 1;
    u128 one = M.one, neg1 = n - one;
    u128 x = M.add(one, one);
    for (int bit = top - 1; bit >= 0; bit--) {
        x = M.sqr(x);
        if ((d >> bit) & 1) x = M.add(x, x);
    }
    if (x == one || x == neg1) return true;
    for (int r = 1; r < s; r++) {
        x = M.sqr(x);
        if (x == neg1) return true;
    }
    return false;
}

LAS_HD bool is_prime128(u128 n) {
    if (n <= ~0ULL) return is_prime64((u64)n);
    if ((n & 1) == 0 || (n >> 127) != 0) return false;
    if (!is_prp128_base2(n)) return false;
    Mont128 M(n, true);
    u128 d = n - 1;
    int s = ctz128(d);
    d >>= s;
    u128 one = M.one, neg1 = n - one;
    const u64 bases[4] = {3ULL, 5ULL, 7ULL, 11ULL};
    for (int bi = 0; bi < 4; bi++) {
        u128 b = M.to(bases[bi]), x = one, e = d;
        while (e) {
            if (e & 1) x = M.mul(x, b);
            b = M.sqr(b);
            e >>= 1;
        }
        if (x == one || x == neg1) continue;
        bool comp = true;
        for (int r = 1; r < s; r++) {
            x = M.sqr(x);
            if (x == neg1) { comp = false; break; }
        }
        if (comp) return false;
    }
    return true;
}

// ============================================================================
// Shared Small-Prime & D=30 Stage-2 Tables (Host + CUDA __constant__ memory!)
// ============================================================================
#define LAS_COFAC_SP_INIT {                                                                 \
    2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,                                \
    73,79,83,89,97,101,103,107,109,113,127,131,137,139,149,151,157,163,167,173,             \
    179,181,191,193,197,199,211,223,227,229,233,239,241,251,257,263,269,271,277,281,        \
    283,293,307,311,313,317,331,337,347,349,353,359,367,373,379,383,389,397,401,409,        \
    419,421,431,433,439,443,449,457,461,463,467,479,487,491,499,503,509                     \
}

#define LAS_SYM_MASK_D30_INIT {                                                             \
    0x0e,0x0f,0x0f,0x0f,0x0e,0x0f,0x0f,0x0d,0x0f,0x0f,0x0e,0x0b,0x0f,0x07,0x0d,             \
    0x0f,0x0f,0x0f,0x03,0x0b,0x0b,0x0d,0x0b,0x0f,0x0f,0x07,0x06,0x0d,0x0d,0x0e,             \
    0x0e,0x07,0x0e,0x0b,0x0f,0x0d,0x0e,0x0b,0x0c,0x07,0x0b,0x0b,0x05,0x0f,0x0b,             \
    0x04,0x0b,0x0d,0x0f,0x0d,0x0f,0x0b,0x07,0x06,0x0f,0x0a,0x0c,0x0d,0x0b,0x0e,             \
    0x0d,0x03,0x0f,0x0d,0x0e,0x01,0x0b,0x0f,0x0d,0x0f,0x0d,0x0f,0x03,0x0c,0x0b,             \
    0x0f,0x0f,0x09,0x07,0x0f,0x07,0x0e,0x0b,0x08,0x05,0x07,0x0d,0x07,0x02,0x0f,             \
    0x0f,0x05,0x06,0x0f,0x09,0x0f,0x03,0x0b,0x09,0x0b,0x05,0x06,0x07,0x07,0x05,             \
    0x08,0x0f,0x07,0x0c,0x0d,0x0b,0x0f,0x0d,0x01,0x0a,0x0f,0x0c,0x07,0x0f,0x0d,             \
    0x0a,0x0b,0x0d,0x0f,0x0f,0x04,0x0d,0x0e,0x0e,0x06,0x06,0x0f,0x0a,0x0d,0x0b,             \
    0x03,0x0f,0x05,0x0f,0x0e,0x05,0x0d,0x0f,0x03,0x02,0x0f,0x06,0x0d,0x07,0x0e              \
}

#define LAS_PM1_MASK_D30_INIT {                                                             \
    0xfe,0xdf,0xef,0x7e,0xb6,0xdb,0x3d,0xf9,0xd5,0x4f,0x1e,0xf3,0xea,0xa6,0xed,             \
    0x9e,0xe6,0x0c,0xd3,0xd3,0x3b,0xdd,0x59,0xa5,0x6a,0x67,0x92,0xbd,0x78,0x1e,             \
    0xa6,0x56,0x56,0xe3,0xad,0x2d,0xde,0x2a,0x4c,0x55,0xd9,0xa3,0xf0,0x9f,0x03,             \
    0x54,0xa1,0xf8,0x2e,0xfd,0x44,0xe9,0x66,0xf6,0x13,0x3a,0xb8,0x4c,0x2b,0x3a,             \
    0x45,0x11,0xbf,0x54,0x8c,0xc1,0x7a,0xb3,0xc8,0xbc,0x8c,0x4f,0x21,0x58,0x71,             \
    0x71,0x9b,0xc1,0x17,0xef,0x54,0x96,0x1a,0x08,0xe5,0x83,0x8c,0x46,0x72,0xfb,             \
    0xae,0x65,0x92,0x8f,0x58,0x87,0xd2,0x92,0xd8,0x81,0x65,0x26,0xe3,0xa0,0x11,             \
    0x38,0xc7,0x26,0x3c,0x81,0xeb,0x99,0x8d,0x51,0x88,0x3e,0x24,0xf3,0x33,0x4d,             \
    0x5a,0x8b,0x1c,0xa7,0x2a,0xb4,0x58,0x4c,0x4e,0x26,0xf6,0x19,0x82,0xdc,0x83,             \
    0xc3,0x2c,0xf1,0x38,0x02,0xb5,0xcd,0xcd,0x02,0xb2,0x4a,0x94,0x0c,0x57,0x4c              \
}

static constexpr u16 H_COFAC_SP[97] = LAS_COFAC_SP_INIT;
static constexpr u8  H_SYM_MASK_D30[150] = LAS_SYM_MASK_D30_INIT;
static constexpr u8  H_PM1_MASK_D30[150] = LAS_PM1_MASK_D30_INIT;

#ifdef __CUDACC__
static __device__ __constant__ const u16 D_COFAC_SP[97] = LAS_COFAC_SP_INIT;
static __device__ __constant__ const u8  D_SYM_MASK_D30[150] = LAS_SYM_MASK_D30_INIT;
static __device__ __constant__ const u8  D_PM1_MASK_D30[150] = LAS_PM1_MASK_D30_INIT;
#endif

#undef LAS_COFAC_SP_INIT
#undef LAS_SYM_MASK_D30_INIT
#undef LAS_PM1_MASK_D30_INIT

LAS_HD u16 cofac_sp(int i) {
#ifdef __CUDA_ARCH__
    return D_COFAC_SP[i];
#else
    return H_COFAC_SP[i];
#endif
}
LAS_HD u8 sym_mask_d30(u32 m) {
#ifdef __CUDA_ARCH__
    return D_SYM_MASK_D30[m];
#else
    return H_SYM_MASK_D30[m];
#endif
}
LAS_HD u8 pm1_mask_d30(u32 m) {
#ifdef __CUDA_ARCH__
    return D_PM1_MASK_D30[m];
#else
    return H_PM1_MASK_D30[m];
#endif
}

// Templated Montgomery P-1 Stage 1 + Stage 2 (D=30 wheel, zero inversions, per-block backtrack)
template <typename MontT>
LAS_HD typename MontT::Uint pm1_stage12(const MontT &M, u32 B1, u32 B2) {
    using U = typename MontT::Uint;
    U one = M.one;
    U a = M.add(one, one);
    for (u32 pe = 2; pe <= B1; pe <<= 1) a = M.sqr(a);
    for (int i = 1; i < 97; i++) {
        u32 p = cofac_sp(i);
        if (p > B1) break;
        u32 pe = p;
        while (pe <= B1 / p) pe *= p;
        U res = one, b = a;
        u32 e = pe;
        while (e) {
            if (e & 1u) res = M.mul(res, b);
            b = M.sqr(b);
            e >>= 1;
        }
        a = res;
    }
    U diff = M.sub(a, one);
    if (diff != 0) {
        U g = M.gcd_n(M.from(diff));
        if (g > 1 && g < M.n) return g;
    } else {
        return 0;
    }
    if (B2 <= B1) return 0;

    U a2 = M.sqr(a);
    U a4 = M.sqr(a2);
    U a6 = M.mul(a4, a2);
    U a7 = M.mul(a6, a);
    U a11 = M.mul(a7, a4);
    U a13 = M.mul(a11, a2);
    U a17 = M.mul(a13, a4);
    U a19 = M.mul(a17, a2);
    U a23 = M.mul(a19, a4);
    U a29 = M.mul(a23, a6);
    U a30 = M.mul(a29, a);
    const U S[8] = {a29, a23, a19, a17, a13, a11, a7, a};

    u32 m_min = (B1 / 30u) + 1u;
    u32 m_max = (B2 + 29u) / 30u;
    if (m_max > 150u) m_max = 150u;
    if (m_min > m_max) return 0;

    U G = one, bp = a30;
    u32 em = m_min;
    while (em) {
        if (em & 1u) G = M.mul(G, bp);
        bp = M.sqr(bp);
        em >>= 1;
    }
    U acc = one;
    for (u32 m = m_min; m <= m_max; m++) {
        u8 mask = pm1_mask_d30(m - 1u);
        U prev_acc = acc;
        LAS_UNROLL
        for (int j = 0; j < 8; j++) {
            if ((mask >> j) & 1u) acc = M.mul(acc, M.sub(G, S[j]));
        }
        if (acc == 0) {
            U g = M.gcd_n(M.from(prev_acc));
            if (g > 1 && g < M.n) return g;
            LAS_UNROLL
            for (int j = 0; j < 8; j++) {
                if ((mask >> j) & 1u) {
                    U g2 = M.gcd_n(M.from(M.sub(G, S[j])));
                    if (g2 > 1 && g2 < M.n) return g2;
                }
            }
            return 0;
        }
        G = M.mul(G, a30);
    }
    U g = M.gcd_n(M.from(acc));
    return (g > 1 && g < M.n) ? g : 0;
}

// Lucas chain V_k(P, 1) mod n in Montgomery form
template <typename MontT>
LAS_HD typename MontT::Uint lucas_v(const MontT &M, typename MontT::Uint P, u32 k, typename MontT::Uint two) {
    using U = typename MontT::Uint;
    if (k == 0) return two;
    if (k == 1) return P;
    if (k == 2) return M.sub(M.sqr(P), two);
    U v0 = P;
    U v1 = M.sub(M.sqr(P), two);
#ifdef __CUDA_ARCH__
    int top = 31 - __clz((int)k);
#else
    int top = 31 - __builtin_clz(k);
#endif
    for (int bit = top - 1; bit >= 0; bit--) {
        if ((k >> bit) & 1u) {
            v0 = M.sub(M.mul(v0, v1), P);
            v1 = M.sub(M.sqr(v1), two);
        } else {
            v1 = M.sub(M.mul(v0, v1), P);
            v0 = M.sub(M.sqr(v0), two);
        }
    }
    return v0;
}

// Templated Williams P+1 Stage 1 + Stage 2 (D=30 symmetric wheel, ZERO inversions, per-block backtrack)
template <typename MontT>
LAS_HD typename MontT::Uint pp1_stage12(const MontT &M, u64 P0_raw, u32 B1, u32 B2) {
    using U = typename MontT::Uint;
    U one = M.one;
    U two = M.add(one, one);
    U P = M.to(P0_raw);
    for (u32 pe = 2; pe <= B1; pe <<= 1) P = M.sub(M.sqr(P), two);
    for (int i = 1; i < 97; i++) {
        u32 p = cofac_sp(i);
        if (p > B1) break;
        u32 pe = p;
        while (pe <= B1 / p) pe *= p;
        P = lucas_v(M, P, pe, two);
    }
    U diff = M.sub(P, two);
    if (diff != 0) {
        U g = M.gcd_n(M.from(diff));
        if (g > 1 && g < M.n) return g;
    } else {
        return 0;
    }
    if (B2 <= B1) return 0;

    U v1 = P;
    U v2 = M.sub(M.sqr(v1), two);
    U v3 = M.sub(M.mul(v2, v1), v1);
    U v4 = M.sub(M.sqr(v2), two);
    U v6 = M.sub(M.sqr(v3), two);
    U v7 = M.sub(M.mul(v4, v3), v1);
    U v11 = M.sub(M.mul(v7, v4), v3);
    U v13 = M.sub(M.mul(v7, v6), v1);
    U v15 = M.sub(M.mul(v13, v2), v11);
    U v30 = M.sub(M.sqr(v15), two);
    const U Vr[4] = {v1, v7, v11, v13};

    u32 m_min = (B1 + 17u) / 30u;
    if (m_min < 1u) m_min = 1u;
    u32 m_max = (B2 + 13u) / 30u;
    if (m_max >= 150u) m_max = 149u;
    if (m_min > m_max) return 0;

    U G_prev = lucas_v(M, v30, m_min - 1u, two);
    U G_cur = lucas_v(M, v30, m_min, two);
    U acc = one;
    for (u32 m = m_min; m <= m_max; m++) {
        u8 mask = sym_mask_d30(m);
        U prev_acc = acc;
        LAS_UNROLL
        for (int j = 0; j < 4; j++) {
            if ((mask >> j) & 1u) acc = M.mul(acc, M.sub(G_cur, Vr[j]));
        }
        if (acc == 0) {
            U g = M.gcd_n(M.from(prev_acc));
            if (g > 1 && g < M.n) return g;
            LAS_UNROLL
            for (int j = 0; j < 4; j++) {
                if ((mask >> j) & 1u) {
                    U g2 = M.gcd_n(M.from(M.sub(G_cur, Vr[j])));
                    if (g2 > 1 && g2 < M.n) return g2;
                }
            }
            return 0;
        }
        U G_next = M.sub(M.mul(G_cur, v30), G_prev);
        G_prev = G_cur;
        G_cur = G_next;
    }
    U g = M.gcd_n(M.from(acc));
    return (g > 1 && g < M.n) ? g : 0;
}

// Templated Montgomery-curve XZ differential ladder + Suyama Torsion-12 ECM (Stage 1 + Stage 2)
template <typename UintT>
struct XZ { UintT x, z; };

template <typename MontT>
LAS_HD XZ<typename MontT::Uint> xdbl(const MontT &M, XZ<typename MontT::Uint> P, typename MontT::Uint a24) {
    using U = typename MontT::Uint;
    U t1 = M.add(P.x, P.z);
    U t2 = M.sub(P.x, P.z);
    U u = M.sqr(t1);
    U v = M.sqr(t2);
    U d = M.sub(u, v);
    U x2 = M.mul(u, v);
    U z2 = M.mul(d, M.add(v, M.mul(a24, d)));
    return {x2, z2};
}

template <typename MontT>
LAS_HD XZ<typename MontT::Uint> xadd(const MontT &M, XZ<typename MontT::Uint> P, XZ<typename MontT::Uint> Q, XZ<typename MontT::Uint> D) {
    using U = typename MontT::Uint;
    U u = M.mul(M.sub(P.x, P.z), M.add(Q.x, Q.z));
    U v = M.mul(M.add(P.x, P.z), M.sub(Q.x, Q.z));
    U s = M.add(u, v);
    U d = M.sub(u, v);
    U x3 = M.mul(D.z, M.sqr(s));
    U z3 = M.mul(D.x, M.sqr(d));
    return {x3, z3};
}

template <typename MontT>
LAS_HD XZ<typename MontT::Uint> xmul(const MontT &M, XZ<typename MontT::Uint> P, u32 k, typename MontT::Uint a24) {
    if (k == 1) return P;
    if (k == 2) return xdbl(M, P, a24);
    if (k == 3) return xadd(M, xdbl(M, P, a24), P, P);
    if (k == 5) {
        XZ<typename MontT::Uint> P2 = xdbl(M, P, a24);
        XZ<typename MontT::Uint> P3 = xadd(M, P2, P, P);
        return xadd(M, P3, P2, P);
    }
    XZ<typename MontT::Uint> R0 = P;
    XZ<typename MontT::Uint> R1 = xdbl(M, P, a24);
#ifdef __CUDA_ARCH__
    int top = 31 - __clz((int)k);
#else
    int top = 31 - __builtin_clz(k);
#endif
    for (int bit = top - 1; bit >= 0; bit--) {
        if ((k >> bit) & 1u) {
            R0 = xadd(M, R0, R1, P);
            R1 = xdbl(M, R1, a24);
        } else {
            R1 = xadd(M, R0, R1, P);
            R0 = xdbl(M, R0, a24);
        }
    }
    return R0;
}

// Single Suyama Torsion-12 curve (12 | #E(F_p)): Stage 1 (B1) + Stage 2 (D=30, B2)
template <typename MontT>
LAS_HD typename MontT::Uint ecm_suyama_curve(const MontT &M, u64 sigma, u32 B1, u32 B2) {
    using U = typename MontT::Uint;
    U sig = M.to(sigma);
    U u = M.sub(M.sqr(sig), M.to(5ULL));
    U v = M.add(sig, sig); v = M.add(v, v);
    U u2 = M.sqr(u), u3 = M.mul(u2, u);
    U v2 = M.sqr(v), v3 = M.mul(v2, v);
    U vu = M.sub(v, u);
    U vu3 = M.mul(M.sqr(vu), vu);
    U u3v = M.mul(u3, v);
    U den = M.add(u3v, u3v); den = M.add(den, den); den = M.add(den, den); den = M.add(den, den);
    U g = 0;
    U inv_den = M.inv_mont(den, g);
    if (inv_den == 0) return (g > 1 && g < M.n) ? g : 0;
    U t3u_v = M.add(M.add(M.add(u, u), u), v);
    U a24 = M.mul(M.mul(vu3, t3u_v), inv_den);
    XZ<U> P = {u3, v3};

    for (u32 pe = 2; pe <= B1; pe <<= 1) P = xdbl(M, P, a24);
    for (int i = 1; i < 97; i++) {
        u32 p = cofac_sp(i);
        if (p > B1) break;
        u32 pe = p;
        while (pe <= B1 / p) pe *= p;
        P = xmul(M, P, pe, a24);
    }
    if (P.z == 0) return 0;
    g = M.gcd_n(M.from(P.z));
    if (g > 1 && g < M.n) return g;
    if (B2 <= B1) return 0;

    XZ<U> Q1 = P;
    XZ<U> Q2 = xdbl(M, Q1, a24);
    XZ<U> Q3 = xadd(M, Q2, Q1, Q1);
    XZ<U> Q4 = xdbl(M, Q2, a24);
    XZ<U> Q6 = xdbl(M, Q3, a24);
    XZ<U> Q7 = xadd(M, Q4, Q3, Q1);
    XZ<U> Q11 = xadd(M, Q7, Q4, Q3);
    XZ<U> Q13 = xadd(M, Q7, Q6, Q1);
    XZ<U> Q15 = xadd(M, Q13, Q2, Q11);
    XZ<U> Q30 = xdbl(M, Q15, a24);

    U z0 = Q1.z, z1 = Q7.z, z2 = Q11.z, z3 = Q13.z;
    U p01 = M.mul(z0, z1);
    U p23 = M.mul(z2, z3);
    U pall = M.mul(p01, p23);
    U inv_all = M.inv_mont(pall, g);
    if (inv_all == 0) return (g > 1 && g < M.n) ? g : 0;
    U inv01 = M.mul(inv_all, p23);
    U inv23 = M.mul(inv_all, p01);
    const U xr[4] = {
        M.mul(Q1.x,  M.mul(inv01, z1)),
        M.mul(Q7.x,  M.mul(inv01, z0)),
        M.mul(Q11.x, M.mul(inv23, z3)),
        M.mul(Q13.x, M.mul(inv23, z2))
    };

    u32 m_min = (B1 + 17u) / 30u;
    if (m_min < 2u) m_min = 2u;
    u32 m_max = (B2 + 13u) / 30u;
    if (m_max >= 150u) m_max = 149u;
    if (m_min > m_max) return 0;

    XZ<U> G_prev = xmul(M, Q30, m_min - 1u, a24);
    XZ<U> G_cur = xmul(M, Q30, m_min, a24);
    U acc = M.one;
    for (u32 m = m_min; m <= m_max; m++) {
        u8 mask = sym_mask_d30(m);
        U prev_acc = acc;
        for (int j = 0; j < 4; j++) {
            if ((mask >> j) & 1u) {
                acc = M.mul(acc, M.sub(G_cur.x, M.mul(G_cur.z, xr[j])));
            }
        }
        if (acc == 0) {
            g = M.gcd_n(M.from(prev_acc));
            if (g > 1 && g < M.n) return g;
            for (int j = 0; j < 4; j++) {
                if ((mask >> j) & 1u) {
                    U g2 = M.gcd_n(M.from(M.sub(G_cur.x, M.mul(G_cur.z, xr[j]))));
                    if (g2 > 1 && g2 < M.n) return g2;
                }
            }
            return 0;
        }
        XZ<U> G_next = xadd(M, G_cur, Q30, G_prev);
        G_prev = G_cur;
        G_cur = G_next;
    }
    g = M.gcd_n(M.from(acc));
    return (g > 1 && g < M.n) ? g : 0;
}

// Fast zero-invmod96 Suyama Torsion-12 ECM curve on 3-limb Mont96!
// - Curve a24 = (v-u)^3*(3u+v) / (16*u^3*v) computed via 64-bit Euclid + 3-mul Hensel exact div (ZERO 96-bit GCD!).
// - Stage 1 multiplies prime powers sequentially (faster on 3^5, 5^3 with fast xmul3/xmul5).
// - Stage 2 uses projective Gx*Qjz - Gz*Qjx in scalar registers (ZERO Stage-2 inversion, ZERO stack arrays!).
// Returns smaller nontrivial factor g_small = min(g, n/g) (< 2^48 <= u64!), or 0 if not split.
LAS_HD u64 ecm_suyama_curve_96(const Mont96 &M, u64 sigma, u32 B1, u32 B2) {
    if (sigma < 6ULL || sigma > 150ULL) sigma = 6ULL + (sigma % 145ULL);
    // 1. Exact small-integer Suyama rational a24 = -abs_num / (2^tz * d_odd)
    // For all sigma in [6, 150]: u_u = sigma^2 - 5 > v_u = 4*sigma, abs_num < 2^60, den_raw < 2^57.
    const u64 u_u = sigma * sigma - 5ULL;
    const u64 v_u = 4ULL * sigma;
    const u64 uv = u_u - v_u; // u - v > 0 for all sigma >= 6
    const u64 abs_num = uv * uv * uv * (3ULL * u_u + v_u);
    const u64 den_raw = 16ULL * u_u * u_u * u_u * v_u;
    const u64 g_nd = gcd64(abs_num, den_raw);
    const u64 num_u = abs_num / g_nd;
    const u64 den_u = den_raw / g_nd;
    const int tz = ctz64(den_u);
    const u64 d_odd = den_u >> tz;

    // Check gcd(n, d_odd) and compute d_odd^(-1) mod n via 64-bit Euclid + 3-step Hensel div!
    u96 inv_d_m = M.one;
    if (d_odd > 1ULL) {
        u64 r;
        if (d_odd <= 0xffffffffULL) {
            r = (u64)M.n.w[2] % d_odd;
            r = ((r << 32) | (u64)M.n.w[1]) % d_odd;
            r = ((r << 32) | (u64)M.n.w[0]) % d_odd;
        } else {
            r = (u64)(M.n.to_u128() % (u128)d_odd);
        }
        u64 g = gcd64(r, d_odd);
        if (g > 1ULL) {
            u128 n128 = M.n.to_u128();
            if ((u128)g < n128) {
                u128 q = n128 / (u128)g;
                return (u64)(((u128)g <= q) ? (u128)g : q);
            }
            return 0ULL;
        }
        u64 inv_r = invmod64(r, d_odd);
        if (inv_r == 0ULL) return 0ULL;
        u64 k = d_odd - inv_r;
        // Low 96 bits of (k * n + 1) divided by odd d_odd via 3x32-bit Hensel exact division
        u128 kn = ((u128)k * M.n.to_u128() + 1) & (((u128)1 << 96) - 1);
        u32 di32 = inv_mod_2_32((u32)d_odd);
        u32 q0 = (u32)kn * di32;
        kn = (kn - (u128)q0 * (u128)d_odd) >> 32;
        u32 q1 = (u32)kn * di32;
        kn = (kn - (u128)q1 * (u128)d_odd) >> 32;
        u32 q2 = (u32)kn * di32;
        u96 inv_d; inv_d.w[0] = q0; inv_d.w[1] = q1; inv_d.w[2] = q2;
        inv_d_m = M.to_u96(inv_d);
    }

    u96 num_m = M.to(num_u);
    if (!num_m.is_zero()) num_m = M.sub(u96::zero(), num_m);
    u96 a24 = M.mul(num_m, inv_d_m);
    for (int t = 0; t < tz; t++) a24 = M.halve(a24);

    // Starting point P = (u^3 : v^3)
    u96 um = M.to(u_u);
    u96 vm = M.to(v_u);
    XZ<u96> P = {M.mul(M.sqr(um), um), M.mul(M.sqr(vm), vm)};

    // 2. Stage 1 (B1): sequential prime powers
    for (u32 pe = 2u; pe <= B1; pe <<= 1) P = xdbl(M, P, a24);
    for (int i = 1; i < 97; i++) {
        u32 p = cofac_sp(i);
        if (p > B1) break;
        u32 pe = p;
        for (;;) {
            P = xmul(M, P, p, a24);
            if (pe > B1 / p) break;
            pe *= p;
        }
    }
    if (P.z.is_zero()) return 0ULL;
    u128 n128 = M.n.to_u128();
    u128 g = gcd128(M.from(P.z).to_u128(), n128);
    if (g > 1 && g < n128) {
        u128 q = n128 / g;
        return (u64)((g <= q) ? g : q);
    }
    if (B2 <= B1) return 0ULL;

    // 3. Stage 2 (D=30 symmetric wheel, ZERO inversion, ZERO stack arrays!)
    XZ<u96> Q1  = P;
    XZ<u96> Q2  = xdbl(M, Q1, a24);
    XZ<u96> Q3  = xadd(M, Q2, Q1, Q1);
    XZ<u96> Q4  = xdbl(M, Q2, a24);
    XZ<u96> Q6  = xdbl(M, Q3, a24);
    XZ<u96> Q7  = xadd(M, Q4, Q3, Q1);
    XZ<u96> Q11 = xadd(M, Q7, Q4, Q3);
    XZ<u96> Q13 = xadd(M, Q7, Q6, Q1);
    XZ<u96> Q15 = xadd(M, Q13, Q2, Q11);
    XZ<u96> Q30 = xdbl(M, Q15, a24);

    // Shared-denominator baby-step rescaling adapted from kyleaskine/cuda-sieve
    // (CC0 1.0, bench/cofac.cuh mz_ecm_stage2_pass):
    //   bx_k = Q_k.x * prod_{j != k} Q_j.z,   bz = prod_j Q_j.z.
    // Hoisting gx = G_cur.x * bz cuts each selected baby step from 2 muls to 1 mul,
    // drops live baby-step state from 8 to 5 u96 registers, and pre-absorbs all 4 Q_k.z
    // into acc with zero inversions.
    u96 z1_7   = M.mul(Q1.z,  Q7.z);
    u96 z11_13 = M.mul(Q11.z, Q13.z);
    u96 bz     = M.mul(z1_7,  z11_13);
    if (bz.is_zero()) {
        g = gcd128(M.from(Q1.z).to_u128(), n128);
        if (g > 1 && g < n128) { u128 q = n128 / g; return (u64)((g <= q) ? g : q); }
        g = gcd128(M.from(Q7.z).to_u128(), n128);
        if (g > 1 && g < n128) { u128 q = n128 / g; return (u64)((g <= q) ? g : q); }
        g = gcd128(M.from(Q11.z).to_u128(), n128);
        if (g > 1 && g < n128) { u128 q = n128 / g; return (u64)((g <= q) ? g : q); }
        g = gcd128(M.from(Q13.z).to_u128(), n128);
        if (g > 1 && g < n128) { u128 q = n128 / g; return (u64)((g <= q) ? g : q); }
        return 0ULL;
    }
    u96 bx1  = M.mul(Q1.x,  M.mul(Q7.z,  z11_13));
    u96 bx7  = M.mul(Q7.x,  M.mul(Q1.z,  z11_13));
    u96 bx11 = M.mul(Q11.x, M.mul(Q13.z, z1_7));
    u96 bx13 = M.mul(Q13.x, M.mul(Q11.z, z1_7));
    u96 acc  = bz;

    u32 m_min = (B1 + 17u) / 30u;
    if (m_min < 2u) m_min = 2u;
    u32 m_max = (B2 + 13u) / 30u;
    if (m_max >= 150u) m_max = 149u;
    if (m_min <= m_max) {
        XZ<u96> G_prev = xmul(M, Q30, m_min - 1u, a24);
        XZ<u96> G_cur  = xmul(M, Q30, m_min, a24);

        for (u32 m = m_min; m <= m_max; m++) {
            u8 mask = sym_mask_d30(m);
            if (mask) {
                u96 prev_acc = acc;
                u96 gx = M.mul(G_cur.x, bz);
                if (mask & 1u) acc = M.mul(acc, M.sub(gx, M.mul(G_cur.z, bx1)));
                if (mask & 2u) acc = M.mul(acc, M.sub(gx, M.mul(G_cur.z, bx7)));
                if (mask & 4u) acc = M.mul(acc, M.sub(gx, M.mul(G_cur.z, bx11)));
                if (mask & 8u) acc = M.mul(acc, M.sub(gx, M.mul(G_cur.z, bx13)));
                if (acc.is_zero()) {
                    g = gcd128(M.from(prev_acc).to_u128(), n128);
                    if (g > 1 && g < n128) { u128 q = n128 / g; return (u64)((g <= q) ? g : q); }
                    if (mask & 1u) { g = gcd128(M.from(M.sub(gx, M.mul(G_cur.z, bx1))).to_u128(),  n128); if (g > 1 && g < n128) { u128 q = n128 / g; return (u64)((g <= q) ? g : q); } }
                    if (mask & 2u) { g = gcd128(M.from(M.sub(gx, M.mul(G_cur.z, bx7))).to_u128(),  n128); if (g > 1 && g < n128) { u128 q = n128 / g; return (u64)((g <= q) ? g : q); } }
                    if (mask & 4u) { g = gcd128(M.from(M.sub(gx, M.mul(G_cur.z, bx11))).to_u128(), n128); if (g > 1 && g < n128) { u128 q = n128 / g; return (u64)((g <= q) ? g : q); } }
                    if (mask & 8u) { g = gcd128(M.from(M.sub(gx, M.mul(G_cur.z, bx13))).to_u128(), n128); if (g > 1 && g < n128) { u128 q = n128 / g; return (u64)((g <= q) ? g : q); } }
                    return 0ULL;
                }
            }
            XZ<u96> G_next = xadd(M, G_cur, Q30, G_prev);
            G_prev = G_cur;
            G_cur = G_next;
        }
    }
    g = gcd128(M.from(acc).to_u128(), n128);
    if (g > 1 && g < n128) {
        u128 q = n128 / g;
        return (u64)((g <= q) ? g : q);
    }
    return 0ULL;
}

// Fast exact integer square roots (overflow-safe across full u64 / u128 ranges)
LAS_HD u64 isqrt64(u64 x) {
    if (x == 0) return 0;
    u64 r = (u64)sqrt((double)x);
    if (r == 0) r = 1;
    r = (u64)(((u128)r + (u128)(x / r)) >> 1);
    while (r < 0xffffffffULL && (u128)(r + 1) * (r + 1) <= x) r++;
    while ((u128)r * r > x) r--;
    return r;
}

LAS_HD u64 isqrt128(u128 x) {
    if (x == 0) return 0;
    const u128 max_sq = (u128)0xffffffffffffffffULL * (u128)0xffffffffffffffffULL;
    if (x >= max_sq) return 0xffffffffffffffffULL;
    double sd = sqrt((double)x);
    u64 r = (sd >= 18446744073709551616.0) ? 0xffffffffffffffffULL : (u64)sd;
    if (r == 0) r = 1;
    r = (u64)(((u128)r + x / r) >> 1);
    r = (u64)(((u128)r + x / r) >> 1);
    while (r < 0xffffffffffffffffULL && (u128)(r + 1) * (r + 1) <= x) r++;
    while ((u128)r * r > x) r--;
    return r;
}

// Fast 64-bit Shanks SQUFOF (CUDA-safe: non-static local const tables)
LAS_HD u64 squfof64(u64 n) {
    u64 s = isqrt64(n);
    if (s * s == n) return s;
    const u32 MULTS[10] = {1, 3, 5, 7, 11, 15, 21, 33, 35, 55};
    constexpr u64 QR64 = 0x0202021202030213ULL;
    for (int mi = 0; mi < 10; mi++) {
        u128 D = (u128)n * MULTS[mi];
        u64 S = isqrt128(D);
        u64 Q0 = 1, P1 = S;
        u64 Q1 = (u64)(D - (u128)S * S);
        if (Q1 == 0) {
            u64 g = gcd64(n, S);
            if (g > 1 && g < n) return g;
            continue;
        }
        u32 B = 3u * (u32)isqrt64(2ULL * S);
        if (B < 2000u) B = 2000u;
        if (B > 16000u) B = 16000u;
        for (u32 i = 1; i <= B; i++) {
            u64 b = (S + P1) / Q1;
            u64 P2 = b * Q1 - P1;
            u64 Q2 = Q0 + b * (P1 - P2);
            if (Q2 <= 1) {
                if (Q2 == 0) {
                    u64 g = gcd64(n, P2);
                    if (g > 1 && g < n) return g;
                }
                break;
            }
            if ((i & 1u) != 0 && ((QR64 >> (Q2 & 63u)) & 1ULL)) {
                u64 r = isqrt64(Q2);
                if (r * r == Q2) {
                    u64 b0 = (S - P2) / r;
                    u64 rp0 = b0 * r + P2;
                    u64 rq0 = r;
                    u64 rq1 = (u64)((D - (u128)rp0 * rp0) / r);
                    for (int ri = 0; ri < 65536 && rq1 != 0; ri++) {
                        u64 rb = (S + rp0) / rq1;
                        u64 rp1 = rb * rq1 - rp0;
                        u64 rq2 = rq0 + rb * (rp0 - rp1);
                        if (rp1 == rp0) {
                            u64 g = gcd64(n, rq1);
                            if (g > 1 && g < n) return g;
                            break;
                        }
                        rp0 = rp1; rq0 = rq1; rq1 = rq2;
                    }
                }
            }
            Q0 = Q1; Q1 = Q2; P1 = P2;
        }
    }
    return 0;
}

// Fast 64-bit Montgomery Brent Pollard-Rho (compact emergency fallback)
LAS_HD u64 brent_rho64(u64 n, int max_steps = 8192) {
    if ((n & 1) == 0) return 2;
    if (n % 3 == 0) return 3;
    Mont64 M(n, true);
    u64 one = M.one;
    for (u64 c_raw = 1; c_raw <= 4; c_raw++) {
        u64 c = M.to(c_raw);
        u64 y = M.to(2), x = y, ys = y, q = one, d = 1;
        int r = 1, steps = 0;
        while (d == 1 && steps < max_steps) {
            x = y;
            for (int i = 0; i < r; i++) y = M.add(M.sqr(y), c);
            int k = 0;
            while (k < r && d == 1 && steps < max_steps) {
                ys = y;
                int lim = (r - k < 128) ? (r - k) : 128;
                for (int i = 0; i < lim; i++) {
                    y = M.add(M.sqr(y), c);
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
                ys = M.add(M.sqr(ys), c);
                u64 diff = (x > ys) ? (x - ys) : (ys - x);
                d = gcd64(diff, n);
            } while (d == 1);
        }
        if (d > 1 && d < n) return d;
    }
    return 0;
}

// Fast 64-bit composite splitter: P-1 (St1+2) -> P+1 (St1+2) -> SQUFOF64 -> Suyama ECM -> Rho64
LAS_HD u64 split_composite64(u64 v) {
    Mont64 M(v, true);
    u64 d = pm1_stage12(M, 105u, 1260u);
    if (d) return d;
    d = pp1_stage12(M, 6ULL, 105u, 1260u);
    if (d) return d;
    d = squfof64(v);
    if (d) return d;
    d = ecm_suyama_curve(M, 11ULL, 105u, 1260u);
    if (d) return d;
    return brent_rho64(v, 8192);
}

// Staged 128-bit composite splitter: P-1 (St1+2) -> P+1 (St1+2) -> Staged Suyama ECM (St1+2)
LAS_HD u128 split_composite128(u128 cur, int bits, int lpb, int ncurves, u32 ecm_b1) {
    Mont128 M(cur, true);
    u128 d = pm1_stage12(M, 210u, 2100u);
    if (d) return d;
    d = pp1_stage12(M, 6ULL, 210u, 2100u);
    if (d) return d;

    int max_c = ncurves;
    if (bits > 2 * lpb) {
        if (bits <= 76) { if (max_c > 4) max_c = 4; }
        else if (bits <= 84) { if (max_c > 6) max_c = 6; }
    }
    const u64 SIGMAS[24] = {
        11, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17,
        18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29
    };
    u32 hi_b1 = (ecm_b1 < 105u) ? 105u : ((ecm_b1 > 509u) ? 509u : ecm_b1);
    for (int ci = 0; ci < max_c; ci++) {
        u64 sigma = (ci < 24) ? SIGMAS[ci] : (u64)(ci + 6);
        u32 b1, b2;
        if (ci < 2)      { b1 = 105u; b2 = 1260u; }
        else if (ci < 5) { b1 = (hi_b1 < 160u) ? hi_b1 : 160u; b2 = 2100u; }
        else             { b1 = (hi_b1 < 256u) ? hi_b1 : 256u; b2 = 3150u; }
        d = ecm_suyama_curve(M, sigma, b1, b2);
        if (d) return d;
    }
    return 0;
}

// Complete bounded cofactorization for 2LP/3LP cofactors (<= min(mfb, 127) bits, all primes <= 2^lpb).
// ALWAYS calls is_prime64() before accepting any prime factor into out.primes (impossible to emit composites!).
// Optional min_p > 1 enables O(1) dead-zone rejections ONLY when cur > lpb_lim.
struct CofacOut {
    u64 primes[12];
    int count;
};

// Compact 64-bit-only bounded cofactorization (zero Mont128 registers; ALWAYS calls is_prime64!)
LAS_HD bool cofac_split_u64(u64 n, u64 lpb_lim, u64 min_p,
                            u64 *out_primes, u8 &out_count, u8 max_out) {
    if (n == 0) return false;
    while ((n & 1ULL) == 0) {
        if (lpb_lim < 2ULL || out_count >= max_out) return false;
        out_primes[out_count++] = 2ULL;
        n >>= 1;
    }
    if (n == 1) return true;
    const u128 min_p2 = (min_p > 1ULL) ? ((u128)min_p * min_p) : 0;
    const u128 lpb2   = (u128)lpb_lim * lpb_lim;
    const u128 min_p3 = (min_p > 1ULL && min_p < (1ULL << 42)) ? (min_p2 * min_p) : 0;

    u64 stack[12];
    int sp = 0;
    stack[sp++] = n;
    while (sp > 0) {
        u64 cur = stack[--sp];
        if (cur == 1) continue;
        if (cur <= lpb_lim) {
            if (is_prime64(cur)) {
                if (out_count >= max_out) return false;
                out_primes[out_count++] = cur;
                continue;
            }
        } else {
            if (min_p2 > 0 && (u128)cur < min_p2) return false;
            if (min_p3 > 0 && (u128)cur > lpb2 && (u128)cur < min_p3) return false;
            if (is_prp64_base2(cur)) return false;
        }
        u64 d = split_composite64(cur);
        if (d <= 1 || d >= cur) return false;
        u64 q = cur / d;
        u64 a = (d <= q) ? d : q;
        u64 b = (d <= q) ? q : d;
        if (b > lpb_lim) {
            if (min_p2 > 0 && (u128)b < min_p2) return false;
            if (min_p3 > 0 && (u128)b > lpb2 && (u128)b < min_p3) return false;
            if (is_prp64_base2(b)) return false;
        }
        if (a > lpb_lim) {
            if (min_p2 > 0 && (u128)a < min_p2) return false;
            if (min_p3 > 0 && (u128)a > lpb2 && (u128)a < min_p3) return false;
            if (is_prp64_base2(a)) return false;
        }
        bool b_done = false, a_done = false;
        if (b <= lpb_lim && is_prime64(b)) {
            if (out_count >= max_out) return false;
            out_primes[out_count++] = b;
            b_done = true;
        }
        if (a <= lpb_lim && is_prime64(a)) {
            if (out_count >= max_out) return false;
            out_primes[out_count++] = a;
            a_done = true;
        }
        if (!b_done) { if (sp >= 12) return false; stack[sp++] = b; }
        if (!a_done) { if (sp >= 12) return false; stack[sp++] = a; }
    }
    return true;
}

LAS_HD bool cofac_split_u128(u128 n, u64 lpb_lim, int mfb, int ncurves, u32 ecm_b1,
                             CofacOut &out, u64 min_p = 1ULL) {
    out.count = 0;
    if (n == 0) return false;
    if (n == 1) return true;
    while ((n & 1) == 0) {
        if (lpb_lim < 2ULL || out.count >= 12) return false;
        out.primes[out.count++] = 2;
        n >>= 1;
    }
    if (n == 1) return true;

    const int max_bits = (mfb < 127) ? mfb : 127;
    int lpb = (lpb_lim <= 1ULL) ? 1 : (64 -
#ifdef __CUDA_ARCH__
        __clzll((long long)(lpb_lim - 1ULL))
#else
        __builtin_clzll(lpb_lim - 1ULL)
#endif
    );
    const u128 min_p2 = (min_p > 1ULL) ? ((u128)min_p * min_p) : 0;
    const u128 lpb2   = (u128)lpb_lim * lpb_lim;
    const u128 min_p3 = (min_p > 1ULL && min_p < (1ULL << 42)) ? (min_p2 * min_p) : 0;

    u128 stack[12];
    int sp = 0;
    stack[sp++] = n;

    while (sp > 0) {
        u128 cur = stack[--sp];
        if (cur == 1) continue;
        if (cur <= lpb_lim) {
            // ALWAYS verify primality before accepting into out.primes!
            if (is_prime64((u64)cur)) {
                if (out.count >= 12) return false;
                out.primes[out.count++] = (u64)cur;
                continue;
            }
        } else {
            if (min_p2 > 0 && cur < min_p2) return false;
            if (min_p3 > 0 && cur > lpb2 && cur < min_p3) return false;
        }
        int bits = bitlen128(cur);
        if (bits > max_bits) return false;

        u128 d = 0;
        if (cur <= ~0ULL) {
            u64 v = (u64)cur;
            if (v > lpb_lim && is_prp64_base2(v)) return false;
            d = split_composite64(v);
        } else {
            if (is_prp128_base2(cur)) return false;
            d = split_composite128(cur, bits, lpb, ncurves, ecm_b1);
        }
        if (d == 0 || d == cur) return false;
        u128 q = cur / d;
        u128 a = (d <= q) ? d : q;
        u128 b = (d <= q) ? q : d;
        if (b > lpb_lim) {
            if (min_p2 > 0 && b < min_p2) return false;
            if (min_p3 > 0 && b > lpb2 && b < min_p3) return false;
            bool bp = (b <= ~0ULL) ? is_prp64_base2((u64)b) : is_prp128_base2(b);
            if (bp) return false;
        }
        if (a > lpb_lim) {
            if (min_p2 > 0 && a < min_p2) return false;
            if (min_p3 > 0 && a > lpb2 && a < min_p3) return false;
            bool ap = (a <= ~0ULL) ? is_prp64_base2((u64)a) : is_prp128_base2(a);
            if (ap) return false;
        }
        bool b_done = false, a_done = false;
        if (b <= lpb_lim && is_prime64((u64)b)) {
            if (out.count >= 12) return false;
            out.primes[out.count++] = (u64)b;
            b_done = true;
        }
        if (a <= lpb_lim && is_prime64((u64)a)) {
            if (out.count >= 12) return false;
            out.primes[out.count++] = (u64)a;
            a_done = true;
        }
        if (!b_done) {
            if (sp >= 12) return false;
            stack[sp++] = b;
        }
        if (!a_done) {
            if (sp >= 12) return false;
            stack[sp++] = a;
        }
    }
    return true;
}

// ============================================================================
// 3. 2D Lattice Reduction, Exact Real-Root Valley Slopes, & Fast Log2
// ============================================================================
struct QBasis {
    i64 a0, b0;
    i64 a1, b1;
};

// Skewed 2D Lagrange/Gauss reduction of lattice (q, 0), (rho, 1) matching CADO-NFS skew metric.
// When rho == q (projective root inf), initializes the exact q | b lattice (1, 0), (0, q).
// Uses exact i128 arithmetic for skew == 1.0 (and scaled i128 fixed-point for general skew when
// coordinates fit safely), avoiding 53-bit double precision loss for q > 2^26.5 (including arm64
// where long double == double).
LAS_HD QBasis reduce_q_lattice(u64 q, u64 rho, double skew = 1.0) {
    i64 a0 = (rho == q) ? 1LL : (i64)q;
    i64 b0 = 0LL;
    i64 a1 = (rho == q) ? 0LL : (i64)rho;
    i64 b1 = (rho == q) ? (i64)q : 1LL;
    if (skew == 1.0) {
        for (int it = 0; it < 500; it++) {
            i128 n0 = (i128)a0 * a0 + (i128)b0 * b0;
            i128 n1 = (i128)a1 * a1 + (i128)b1 * b1;
            if (n0 > n1) {
                i64 ta = a0, tb = b0; a0 = a1; b0 = b1; a1 = ta; b1 = tb;
                i128 tn = n0; n0 = n1; n1 = tn;
            }
            if (n0 == 0) break;
            i128 dot = (i128)a0 * a1 + (i128)b0 * b1;
            i128 half_n0 = n0 >> 1;
            i64 mu = (dot >= 0) ? (i64)((dot + half_n0) / n0) : -(i64)((-dot + half_n0) / n0);
            if (mu == 0) break;
            i64 na = a1 - mu * a0;
            i64 nb = b1 - mu * b0;
            i128 nn = (i128)na * na + (i128)nb * nb;
            if (nn >= n1) break;
            a1 = na; b1 = nb;
        }
        return {a0, b0, a1, b1};
    }
    long double s2 = (long double)skew * (long double)skew;
    if (q < (1ULL << 45) && s2 >= (long double)1e-4 && s2 <= (long double)64.0) {
        // Exact 24-bit fractional fixed-point i128: (a^2 << 24) + s2_fp * b^2 < 2^122 < 2^127
        const i128 s2_fp = (i128)llround((double)s2 * (double)(1ULL << 24));
        for (int it = 0; it < 500; it++) {
            i128 n0 = (((i128)a0 * a0) << 24) + s2_fp * ((i128)b0 * b0);
            i128 n1 = (((i128)a1 * a1) << 24) + s2_fp * ((i128)b1 * b1);
            if (n0 > n1) {
                i64 ta = a0, tb = b0; a0 = a1; b0 = b1; a1 = ta; b1 = tb;
                i128 tn = n0; n0 = n1; n1 = tn;
            }
            if (n0 == 0) break;
            i128 dot = (((i128)a0 * a1) << 24) + s2_fp * ((i128)b0 * b1);
            i128 half_n0 = n0 >> 1;
            i64 mu = (dot >= 0) ? (i64)((dot + half_n0) / n0) : -(i64)((-dot + half_n0) / n0);
            if (mu == 0) break;
            i64 na = a1 - mu * a0;
            i64 nb = b1 - mu * b0;
            i128 nn = (((i128)na * na) << 24) + s2_fp * ((i128)nb * nb);
            if (nn >= n1) break;
            a1 = na; b1 = nb;
        }
        return {a0, b0, a1, b1};
    }
    for (int it = 0; it < 500; it++) {
        long double n0 = (long double)a0 * a0 + s2 * (long double)b0 * b0;
        long double n1 = (long double)a1 * a1 + s2 * (long double)b1 * b1;
        if (n0 > n1) {
            i64 ta = a0, tb = b0; a0 = a1; b0 = b1; a1 = ta; b1 = tb;
            long double tn = n0; n0 = n1; n1 = tn;
        }
        if (n0 == 0.0L) break;
        long double dot = (long double)a0 * a1 + s2 * (long double)b0 * b1;
        i64 mu = (i64)llround(dot / n0);
        if (mu == 0) break;
        i64 na = a1 - mu * a0;
        i64 nb = b1 - mu * b0;
        long double nn = (long double)na * na + s2 * (long double)nb * nb;
        if (nn >= n1) break;
        a1 = na; b1 = nb;
    }
    return {a0, b0, a1, b1};
}

struct FKBasis {
    u32 a, b;
    u32 c, d;
};

LAS_HD FKBasis fk_reduce_2d(u32 p, u32 r, u32 W) {
    u32 a = p, b = 0;
    u32 c = p - r, d = 1;
    while (c >= W) {
        u32 q = a / c;
        a -= q * c;
        b += q * d;
        if (a < W) {
            if (a == 0) return {a, b, c, d};
            q = (c - W) / a + 1u;
            c -= q * a;
            d += q * b;
            return {a, b, c, d};
        }
        q = c / a;
        c -= q * a;
        d += q * b;
    }
    if (c != 0 && a >= W) {
        u32 q = (a - W) / c + 1u;
        a -= q * c;
        b += q * d;
    }
    return {a, b, c, d};
}

LAS_HD void fk_reduce_4x_masked(const u32 p[4], const u32 r[4], u32 W, FKBasis out[4]) {
    u32 a[4], b[4], c[4], d[4];
    for (int k = 0; k < 4; k++) {
        a[k] = p[k]; b[k] = 0; c[k] = p[k] - r[k]; d[k] = 1;
    }
    while (((a[0] >= W) & (c[0] >= W)) | ((a[1] >= W) & (c[1] >= W)) |
           ((a[2] >= W) & (c[2] >= W)) | ((a[3] >= W) & (c[3] >= W))) {
        for (int k = 0; k < 4; k++) {
            bool act = (a[k] >= W) && (c[k] >= W);
            u32 q = act ? (a[k] / c[k]) : 0u;
            a[k] -= q * c[k];
            b[k] += q * d[k];
        }
        for (int k = 0; k < 4; k++) {
            bool act = (a[k] >= W) && (c[k] >= W);
            u32 q = act ? (c[k] / a[k]) : 0u;
            c[k] -= q * a[k];
            d[k] += q * b[k];
        }
    }
    for (int k = 0; k < 4; k++) {
        if (a[k] >= W && c[k] != 0) {
            u32 q = (a[k] - W) / c[k] + 1u;
            a[k] -= q * c[k];
            b[k] += q * d[k];
        } else if (c[k] >= W && a[k] != 0) {
            u32 q = (c[k] - W) / a[k] + 1u;
            c[k] -= q * a[k];
            d[k] += q * b[k];
        }
        out[k] = {a[k], b[k], c[k], d[k]};
    }
}

// Ultra-fast IEEE-754 bit-cast log2(x) for positive finite double x > 0 (max error < 0.005 bits)
LAS_HD double fast_log2_pos(double x) {
    if (x <= 1.0) return 0.0;
#ifdef __CUDA_ARCH__
    return log2(x);
#else
    u64 bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    int exp = (int)((bits >> 52) & 0x7ffULL) - 1023;
    u64 mbits = (bits & 0x000fffffffffffffULL) | 0x3ff0000000000000ULL;
    double m = 0.0;
    std::memcpy(&m, &mbits, sizeof(m));
    double frac = ((-0.34484843 * m) + 2.02466578) * m - 1.67487759;
    return (double)exp + frac;
#endif
}

// Fast division-free signed homogeneous polynomial evaluation F(a, b) in double precision
LAS_HD double eval_homog_signed_d(const double *cd, int deg, double a, double b) {
    if (b == 0.0) {
        double ap = 1.0;
        for (int k = 0; k < deg; k++) ap *= a;
        return cd[deg] * ap;
    }
    double acc = cd[deg];
    double bp = 1.0;
    for (int k = deg - 1; k >= 0; k--) {
        bp *= b;
        acc = acc * a + cd[k] * bp;
    }
    return acc;
}

// Precomputed real roots & local extrema slopes u = i/j of H(u) = F(u*a0 + a1, u*b0 + b1)
// Guarantees EXACT minimum norm on every 32-pt segment [i0, i1] for ALL j >= 1 (zero missed root valleys!).
struct PolyValleys {
    double roots[MAX_DEG];    // real roots u of H(u) = 0 -> norm vanishes at i = j * u
    double extrema[MAX_DEG];  // real roots v of H'(v) = 0 -> local norm valleys at i = j * v
    u8 n_roots;
    u8 n_extrema;
};

// ============================================================================
// 4. Shared Factor Base Data Structures (Host + Device)
// ============================================================================
struct FBEntry {
    u32 p;
    u32 r;    // root in [0, p-1], or r == p for projective root (b == 0 mod p)
    u8  logp;
    u8  pad[3];
};

struct FBPowEntry {
    u32 pk;
    u32 r;
    u8  logp;
    u8  pad[3];
};

struct FBSlice {
    u8  logp;
    u32 offset;
    u32 count; // <= 65535
};

struct FBPrimeGroup {
    u32 p;
    u64 fast_inv;
    u32 entry_offset;
    u16 local_id0;
    u8  n_roots;
    u8  pad;
};

static constexpr double LOG_SCALE = 1.0;

// ============================================================================
// 5. Host-Only Utilities (Note: NO #ifndef __CUDA_ARCH__ so nvcc device pass
//    sees all host declarations cleanly during cudafe++ parsing!)
// ============================================================================
inline double eval_poly1d_d(const double *c, int deg, double x) {
    double acc = c[deg];
    for (int k = deg - 1; k >= 0; k--) acc = acc * x + c[k];
    return acc;
}

// Exact recursive Rolle-theorem real root isolator for degree <= MAX_DEG (0 complex numbers, machine precision!)
inline int find_real_roots_1d(const double *c, int deg, double out_roots[MAX_DEG]) {
    while (deg > 0 && std::fabs(c[deg]) <= 1e-300) deg--;
    if (deg <= 0) return 0;
    if (deg == 1) {
        out_roots[0] = -c[0] / c[1];
        return 1;
    }
    // Cauchy bound: all real roots lie strictly inside (-R, R)
    double lc = std::fabs(c[deg]);
    double max_ratio = 0.0;
    for (int k = 0; k < deg; k++) {
        double r = std::fabs(c[k]) / lc;
        if (r > max_ratio) max_ratio = r;
    }
    double R = 1.0 + max_ratio;
    if (!std::isfinite(R) || R > 1e30) R = 1e30;

    double dc[MAX_DEG];
    for (int k = 1; k <= deg; k++) dc[k - 1] = c[k] * (double)k;
    double crit[MAX_DEG];
    int n_crit = find_real_roots_1d(dc, deg - 1, crit);

    double pts[MAX_DEG + 2];
    int n_pts = 0;
    pts[n_pts++] = -R;
    for (int i = 0; i < n_crit; i++) {
        if (crit[i] > -R && crit[i] < R) pts[n_pts++] = crit[i];
    }
    pts[n_pts++] = R;

    int nr = 0;
    for (int i = 0; i + 1 < n_pts && nr < MAX_DEG; i++) {
        double lo = pts[i], hi = pts[i + 1];
        double vlo = eval_poly1d_d(c, deg, lo);
        double vhi = eval_poly1d_d(c, deg, hi);
        if (vlo == 0.0) {
            if (nr == 0 || std::fabs(lo - out_roots[nr - 1]) > 1e-11) out_roots[nr++] = lo;
            continue;
        }
        if (i + 2 == n_pts && vhi == 0.0) {
            if (nr == 0 || std::fabs(hi - out_roots[nr - 1]) > 1e-11) out_roots[nr++] = hi;
            continue;
        }
        if ((vlo < 0.0) != (vhi < 0.0)) {
            double a = lo, b = hi, va = vlo;
            for (int it = 0; it < 256; it++) {
                double mid = 0.5 * a + 0.5 * b;
                if (mid == a || mid == b) break;
                double vm = eval_poly1d_d(c, deg, mid);
                if (vm == 0.0) { a = b = mid; break; }
                if ((va < 0.0) != (vm < 0.0)) { b = mid; }
                else { a = mid; va = vm; }
            }
            double root = 0.5 * a + 0.5 * b;
            if (nr == 0 || std::fabs(root - out_roots[nr - 1]) > 1e-11) out_roots[nr++] = root;
        } else if (i > 0) {
            // Check tangential even-multiplicity root right at critical point lo
            double scale = lc * std::pow(std::max(1.0, std::fabs(lo)), deg);
            if (std::fabs(vlo) <= 1e-12 * scale) {
                if (nr == 0 || std::fabs(lo - out_roots[nr - 1]) > 1e-11) out_roots[nr++] = lo;
            }
        }
    }
    return nr;
}

// Compute exact real roots & local extrema of H(u) = F(u*a0 + a1, u*b0 + b1) once per special-q!
inline PolyValleys compute_poly_valleys(const double *cd, int deg, const QBasis &qb) {
    PolyValleys pv{};
    // Pre-scale cd[0..deg] and (a0,a1,b0,b1) independently (homogeneity leaves all roots & extrema invariant)
    double cmax = 0.0;
    for (int k = 0; k <= deg; k++) cmax = std::max(cmax, std::fabs(cd[k]));
    double qmax = std::max({std::fabs((double)qb.a0), std::fabs((double)qb.a1),
                            std::fabs((double)qb.b0), std::fabs((double)qb.b1)});
    if (!std::isfinite(cmax) || cmax <= 0.0 || !std::isfinite(qmax) || qmax <= 0.0) return pv;

    double sc[MAX_DEG + 1];
    double inv_c = 1.0 / cmax;
    for (int k = 0; k <= deg; k++) sc[k] = cd[k] * inv_c;
    double inv_q = 1.0 / qmax;
    double da0 = (double)qb.a0 * inv_q, da1 = (double)qb.a1 * inv_q;
    double db0 = (double)qb.b0 * inv_q, db1 = (double)qb.b1 * inv_q;

    // Expand scaled H(u) = sum_{k=0}^deg sc[k] * (da0*u + da1)^k * (db0*u + db1)^{deg-k}
    double h[MAX_DEG + 1] = {};
    double ap[MAX_DEG + 1][MAX_DEG + 1] = {};
    double bp[MAX_DEG + 1][MAX_DEG + 1] = {};
    ap[0][0] = 1.0;
    bp[0][0] = 1.0;
    for (int k = 1; k <= deg; k++) {
        for (int m = 0; m < k; m++) {
            ap[k][m]     += ap[k - 1][m] * da1;
            ap[k][m + 1] += ap[k - 1][m] * da0;
            bp[k][m]     += bp[k - 1][m] * db1;
            bp[k][m + 1] += bp[k - 1][m] * db0;
        }
    }
    for (int k = 0; k <= deg; k++) {
        if (sc[k] == 0.0) continue;
        int bk = deg - k;
        for (int i = 0; i <= k; i++) {
            for (int j = 0; j <= bk; j++) {
                h[i + j] += sc[k] * ap[k][i] * bp[bk][j];
            }
        }
    }
    // Scale H(u) by max coeff so root finding has full dynamic range
    double mx = 0.0;
    for (int k = 0; k <= deg; k++) mx = std::max(mx, std::fabs(h[k]));
    if (!std::isfinite(mx) || mx <= 0.0) return pv;
    double inv_mx = 1.0 / mx;
    for (int k = 0; k <= deg; k++) h[k] *= inv_mx;

    pv.n_roots = (u8)find_real_roots_1d(h, deg, pv.roots);
    double dh[MAX_DEG];
    for (int k = 1; k <= deg; k++) dh[k - 1] = h[k] * (double)k;
    pv.n_extrema = (u8)find_real_roots_1d(dh, deg - 1, pv.extrema);
    return pv;
}

// Note: cp3_240's historical "autom2.2g" implements x -> -1/x (NOT upstream CADO-NFS autom2.2).
// "autom2-neg" implements x -> -x (equivalent to upstream CADO-NFS -galois autom2.2).
enum class GaloisMode { NONE = 0, AUTOM3_2G = 1, AUTOM2_2G = 2, AUTOM2_NEG = 3 };

struct PolyPair {
    int deg[2] = {0, 0};
    i256 c[2][MAX_DEG + 1];
    double cd[2][MAX_DEG + 1];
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
            u256 prod;
            if (!mul_u256_u64_checked(mag, 10ULL, prod)) {
                throw std::runtime_error("Polynomial coefficient overflows 320-bit i256: " + s);
            }
            u256 next_mag = add_u256(prod, u256::from_u64((u64)(ch - '0')));
            if (cmp_u256(next_mag, prod) < 0) {
                throw std::runtime_error("Polynomial coefficient overflows 320-bit i256: " + s);
            }
            mag = next_mag;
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

    static PolyPair load_stream(std::istream &fin, const std::string &label = "<stream>") {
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
                // CADO-NFS convention: RATIONAL_SIDE = 0 = Y0..Yd, ALGEBRAIC_SIDE = 1 = c0..cd!
                int side = (key[0] == 'Y') ? 0 : 1;
                int k = std::stoi(key.substr(1));
                if (k > MAX_DEG) throw std::runtime_error("Polynomial degree exceeds MAX_DEG");
                pp.c[side][k] = parse_i256(val);
                pp.cd[side][k] = i256_to_double(pp.c[side][k]);
                if (k > pp.deg[side]) pp.deg[side] = k;
            }
        }
        // Trim any trailing zero leading coefficients
        for (int s = 0; s < 2; s++) {
            while (pp.deg[s] > 0 && pp.c[s][pp.deg[s]].mag.is_zero()) pp.deg[s]--;
        }
        if (pp.deg[0] <= 0 || pp.deg[1] <= 0)
            throw std::runtime_error("Invalid poly file (missing poly0/poly1 or Y/c): " + label);
        return pp;
    }

    static PolyPair load(const std::string &path) {
        std::ifstream fin(path);
        if (!fin) throw std::runtime_error("Cannot open poly file: " + path);
        return load_stream(fin, path);
    }

    u64 coeff_mod(int side, int k, u64 p) const {
        u64 m = mod_u256_u64(c[side][k].mag, p);
        if (c[side][k].neg && m != 0) m = p - m;
        return m;
    }

    bool is_content_prime(int side, u64 p) const {
        for (int k = 0; k <= deg[side]; k++) {
            if (coeff_mod(side, k, p) != 0) return false;
        }
        return true;
    }
};

// Host polynomial root finding mod prime p (deg <= 8, Cantor-Zassenhaus)
struct PolyModH {
    std::vector<u64> c;
    void trim() { while (!c.empty() && c.back() == 0) c.pop_back(); }
};
inline u64 addmod64(u64 a, u64 b, u64 p) { return (a >= p - b) ? (a - (p - b)) : (a + b); }
inline u64 submod64(u64 a, u64 b, u64 p) { return (a >= b) ? (a - b) : (a + (p - b)); }

inline PolyModH pmul_h(const PolyModH &a, const PolyModH &b, const PolyModH &mod, u64 p) {
    if (a.c.empty() || b.c.empty()) return {};
    PolyModH r; r.c.assign(a.c.size() + b.c.size() - 1, 0);
    for (size_t i = 0; i < a.c.size(); i++) if (a.c[i])
        for (size_t j = 0; j < b.c.size(); j++)
            r.c[i + j] = addmod64(r.c[i + j], mulmod64(a.c[i], b.c[j], p), p);
    size_t d = mod.c.size() - 1;
    u64 invl = invmod64(mod.c.back(), p);
    while (r.c.size() > d) {
        u64 lc = mulmod64(r.c.back(), invl, p);
        if (lc) {
            size_t sh = r.c.size() - 1 - d;
            for (size_t j = 0; j <= d; j++)
                r.c[sh + j] = submod64(r.c[sh + j], mulmod64(lc, mod.c[j], p), p);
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
                    a.c[sh + j] = submod64(a.c[sh + j], mulmod64(lc, b.c[j], p), p);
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
        roots.push_back(mulmod64(submod64(0, f.c[0], p), invmod64(f.c[1], p), p));
        return;
    }
    for (u64 sh = 1; sh < 200; sh++) {
        PolyModH base; base.c = {sh % p, 1};
        PolyModH g = ppow_h(base, (p - 1) >> 1, f, p);
        if (g.c.empty()) g.c = {p - 1}; else g.c[0] = submod64(g.c[0], 1, p);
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
                    rem.c[sh2 + j] = submod64(rem.c[sh2 + j], mulmod64(lc, d.c[j], p), p);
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
        return {mulmod64(submod64(0, f.c[0], p), invmod64(f.c[1], p), p)};
    }
    PolyModH x; x.c = {0, 1};
    PolyModH xp = ppow_h(x, p, f, p);
    if (xp.c.size() < 2) xp.c.resize(2, 0);
    xp.c[1] = submod64(xp.c[1], 1, p);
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
    bool has_zero = (!roots.empty() && roots[0] == 0);
    std::vector<u64> out;
    for (u64 r : roots) {
        if (mode == GaloisMode::AUTOM3_2G) {
            // Orbit of 0 under x -> -1 - 1/x is {0, inf, q-1}; canonical representative is 0!
            if (r == 0) { out.push_back(r); continue; }
            if (r == q - 1) { if (!has_zero) out.push_back(r); continue; }
            u64 r1 = submod64(q - 1, invmod64(r, q), q);
            u64 r2 = submod64(0, invmod64(addmod64(r, 1, q), q), q);
            u64 mn = std::min(r, std::min(r1, r2));
            if (r == mn) out.push_back(r);
        } else if (mode == GaloisMode::AUTOM2_2G) {
            if (r == 0) { out.push_back(r); continue; }
            u64 r1 = submod64(0, invmod64(r, q), q);
            if (r <= r1) out.push_back(r);
        } else if (mode == GaloisMode::AUTOM2_NEG) {
            // Order-2 automorphism x -> -x (upstream CADO-NFS autom2.2): canonical rep is min(r, q - r); 0 and inf (q) map to themselves.
            if (r == 0 || r == q) { out.push_back(r); continue; }
            u64 r1 = q - r;
            if (r <= r1) out.push_back(r);
        }
    }
    return out;
}

// Fixed points of x -> -x on P^1(F_q): 0, inf (represented by q), and r=1 when q=2.
LAS_HD bool is_autom2_neg_fixed_sq(u64 q, u64 rho) {
    return rho == 0 || rho == q || (q == 2 && rho == 1);
}

// Exact check whether normalized twin (-a, b_val) (or its negation (a, -b_val)) lies in [-halfW, halfW) x [1, J).
// Ensures a < 0 suppression on AUTOM2_NEG fixed-point special-q's emits 0 duplicates AND drops 0 boundary relations (e.g. i == -halfW or q==2, rho==1).
LAS_HD bool autom2_neg_point_in_box(const QBasis &qb, u32 halfW, u32 J, i64 ta, i64 tb) {
    i128 det = (i128)qb.a0 * (i128)qb.b1 - (i128)qb.a1 * (i128)qb.b0;
    if (det == 0) return false;
    i128 num_i = (i128)ta * (i128)qb.b1 - (i128)tb * (i128)qb.a1;
    i128 num_j = (i128)qb.a0 * (i128)tb - (i128)qb.b0 * (i128)ta;
    if (det < 0) { det = -det; num_i = -num_i; num_j = -num_j; }
    // Check bounds before i128 mod (avoids expensive div/mod on out-of-box points; safe for halfW,J < 2^31, det < 2^63).
    if (num_i < -(i128)halfW * det || num_i >= (i128)halfW * det) return false;
    if (num_j < det || num_j >= (i128)J * det) return false;
    return (num_i % det == 0) && (num_j % det == 0);
}

LAS_HD bool autom2_neg_twin_in_box(const QBasis &qb, u32 halfW, u32 J, i64 a, i64 b_val) {
    return autom2_neg_point_in_box(qb, halfW, J, -a, b_val) ||
           autom2_neg_point_in_box(qb, halfW, J, a, -b_val);
}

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

struct SideFB {
    u32 lim = 0;
    u32 small_lim = 0;
    std::vector<FBEntry> small_fb;
    std::vector<FBPowEntry> pow_fb;
    std::vector<FBEntry> bucket_fb;
    std::vector<FBSlice> slices;
    std::vector<FBPrimeGroup> groups;
    std::vector<u32> slice_group_off;
    std::vector<u32> small_primes;
    std::vector<u32> content_primes;
    double expected_hits_per_pt = 0.0;
};

inline bool hensel_lift_root(const PolyPair &pp, int side, u64 p, u64 pk, u64 &r) {
    int deg = pp.deg[side];
    u64 cur_mod = p;
    u64 cur_r = r;
    while (cur_mod < pk) {
        u64 next_mod = std::min(pk, cur_mod * cur_mod);
        u64 fv = 0, dfv = 0;
        for (int k = deg; k >= 0; k--) {
            u64 ck = pp.coeff_mod(side, k, next_mod);
            fv = (mulmod64(fv, cur_r, next_mod) + ck) % next_mod;
            if (k >= 1) {
                u64 dck = mulmod64(pp.coeff_mod(side, k, cur_mod), (u64)k, cur_mod);
                dfv = (mulmod64(dfv, cur_r % cur_mod, cur_mod) + dck) % cur_mod;
            }
        }
        if (dfv % p == 0) return false;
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
                            const std::vector<u32> &all_primes, int nthreads = 1,
                            double log_scale = LOG_SCALE) {
    SideFB fb;
    fb.lim = lim;
    fb.small_lim = small_lim;
    for (u32 p : all_primes) {
        if (p > small_lim) break;
        fb.small_primes.push_back(p);
    }

    size_t n_primes = 0;
    while (n_primes < all_primes.size() && all_primes[n_primes] <= lim) n_primes++;

    std::vector<std::vector<FBEntry>> local_small(nthreads), local_bucket(nthreads);
    std::vector<std::vector<FBPowEntry>> local_pow(nthreads);
    std::vector<std::vector<u32>> local_content(nthreads);

    auto worker = [&](int tid) {
        auto &ls = local_small[tid];
        auto &lb = local_bucket[tid];
        auto &lp = local_pow[tid];
        auto &lc = local_content[tid];
        for (size_t idx = (size_t)tid; idx < n_primes; idx += (size_t)nthreads) {
            u32 p = all_primes[idx];
            if (pp.is_content_prime(side, p)) {
                lc.push_back(p);
                continue;
            }
            u8 lp_val = (u8)std::max(1L, std::lround(std::log2((double)p) * log_scale));
            auto roots = find_poly_roots_mod(pp, side, p);
            bool proj = (pp.coeff_mod(side, pp.deg[side], p) == 0);
            if (p <= small_lim) {
                for (u64 r : roots) ls.push_back({p, (u32)r, lp_val, {0, 0, 0}});
                if (proj) ls.push_back({p, p, lp_val, {0, 0, 0}});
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
        fb.content_primes.insert(fb.content_primes.end(), local_content[t].begin(), local_content[t].end());
    }
    std::sort(fb.content_primes.begin(), fb.content_primes.end());
    std::sort(fb.small_fb.begin(), fb.small_fb.end(), [](const FBEntry &a, const FBEntry &b) {
        return a.p != b.p ? a.p < b.p : a.r < b.r;
    });
    std::sort(fb.pow_fb.begin(), fb.pow_fb.end(), [](const FBPowEntry &a, const FBPowEntry &b) {
        return a.pk != b.pk ? a.pk < b.pk : a.r < b.r;
    });
    std::sort(fb.bucket_fb.begin(), fb.bucket_fb.end(), [](const FBEntry &a, const FBEntry &b) {
        if (a.logp != b.logp) return a.logp < b.logp;
        return a.p != b.p ? a.p < b.p : a.r < b.r;
    });

    double hpp = 0.0;
    for (const auto &e : fb.bucket_fb) hpp += 1.0 / (double)e.p;
    fb.expected_hits_per_pt = hpp;

    size_t i = 0;
    fb.slice_group_off.push_back(0);
    while (i < fb.bucket_fb.size()) {
        u8 lp = fb.bucket_fb[i].logp;
        size_t j = i;
        while (j < fb.bucket_fb.size() && fb.bucket_fb[j].logp == lp) {
            size_t nxt = j + 1;
            while (nxt < fb.bucket_fb.size() && fb.bucket_fb[nxt].logp == lp &&
                   fb.bucket_fb[nxt].p == fb.bucket_fb[j].p) {
                nxt++;
            }
            if (nxt - i > 65535 && j > i) break;
            j = nxt;
        }
        u32 sl_off = (u32)i;
        u32 sl_cnt = (u32)(j - i);
        fb.slices.push_back({lp, sl_off, sl_cnt});

        size_t g = i;
        while (g < j) {
            u32 p = fb.bucket_fb[g].p;
            size_t gn = g + 1;
            while (gn < j && fb.bucket_fb[gn].p == p) gn++;
            fb.groups.push_back({p, (~0ULL) / (u64)p, (u32)g, (u16)(g - i), (u8)(gn - g), 0});
            g = gn;
        }
        fb.slice_group_off.push_back((u32)fb.groups.size());
        i = j;
    }
    return fb;
}

// ============================================================================
// 6. Exact Relation Formatting & Independent Algebraic Verifier
// ============================================================================
struct Relation {
    i64 a;
    u64 b;
    std::vector<u64> p0;
    std::vector<u64> p1;

    std::string to_cado_line() const {
        std::string out;
        out.reserve(160);
        char tmp[48];
        int n = std::snprintf(tmp, sizeof(tmp), "%lld,%llu:", (long long)a, (unsigned long long)b);
        out.append(tmp, (size_t)n);
        for (size_t i = 0; i < p0.size(); i++) {
            n = std::snprintf(tmp, sizeof(tmp), "%s%llx", i ? "," : "", (unsigned long long)p0[i]);
            out.append(tmp, (size_t)n);
        }
        out.push_back(':');
        for (size_t i = 0; i < p1.size(); i++) {
            n = std::snprintf(tmp, sizeof(tmp), "%s%llx", i ? "," : "", (unsigned long long)p1[i]);
            out.append(tmp, (size_t)n);
        }
        return out;
    }
};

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
        if (!mul_u256_u64_checked(p0_prod, p, p0_prod)) { if (err) *err = "p0 product overflowed 320 bits"; return false; }
    }
    for (size_t i = 0; i < rel.p1.size(); i++) {
        u64 p = rel.p1[i];
        if (i > 0 && p < rel.p1[i - 1]) { if (err) *err = "p1 unsorted"; return false; }
        if (p > lim1 || !is_prime64(p)) { if (err) *err = "p1 invalid prime or > lpb1"; return false; }
        if (!mul_u256_u64_checked(p1_prod, p, p1_prod)) { if (err) *err = "p1 product overflowed 320 bits"; return false; }
    }
    if (cmp_u256(p0_prod, f_val) != 0) { if (err) *err = "prod(p0) != |F(a,b)|"; return false; }
    if (cmp_u256(p1_prod, g_val) != 0) { if (err) *err = "prod(p1) != |G(a,b)|"; return false; }
    return true;
}

inline double eval_log2_norm_d(const PolyPair &pp, int side, const QBasis &qb, double fi, double fj, u64 sq_div) {
    double a = fi * (double)qb.a0 + fj * (double)qb.a1;
    double b = fi * (double)qb.b0 + fj * (double)qb.b1;
    double av = std::fabs(eval_homog_signed_d(pp.cd[side], pp.deg[side], a, b));
    if (sq_div > 1) av /= (double)sq_div;
    return (av <= 1.0) ? 0.0 : fast_log2_pos(av);
}

// Shared helper: compute J safely without double->u32 UB
inline u32 compute_J_safe(const QBasis &qb, int logI, double skew) {
    u32 halfW = 1u << (logI - 1);
    double s2 = skew * skew;
    double n0 = (double)qb.a0 * qb.a0 + s2 * (double)qb.b0 * qb.b0;
    double n1 = (double)qb.a1 * qb.a1 + s2 * (double)qb.b1 * qb.b1;
    if (n1 <= 0.0) return halfW;
    double scaled = std::sqrt(n0 / n1) * 1.15;
    if (scaled >= 1.0) return halfW;
    u32 J = (u32)std::floor((double)halfW * scaled);
    if (J < 64u) J = std::min(halfW, 64u);
    return J;
}

// Shared helper: triangle-inequality mathematical upper bound on log2(|F(a,b)|) over [-halfW, halfW) x [0, J)
inline double max_log2_norm_upper_bound(const PolyPair &pp, int side, const QBasis &qb, u32 halfW, u32 J) {
    double A = (double)halfW * std::fabs((double)qb.a0) + (double)J * std::fabs((double)qb.a1);
    double B = (double)halfW * std::fabs((double)qb.b0) + (double)J * std::fabs((double)qb.b1);
    int deg = pp.deg[side];
    double ap = 1.0;
    double bpow[MAX_DEG + 1];
    bpow[0] = 1.0;
    for (int k = 1; k <= deg; k++) bpow[k] = bpow[k - 1] * B;
    double sum = 0.0;
    for (int k = 0; k <= deg; k++) {
        double ck = std::fabs(pp.cd[side][k]);
        if (ck > 0.0) sum += ck * ap * bpow[deg - k];
        ap *= A;
    }
    return (sum <= 1.0) ? 0.0 : fast_log2_pos(sum);
}

// Shared helper: overflow-safe small prime/power transform (uses unsigned mulmod64, zero i64 overflow!)
// Returns: 1 = normal (r_lat set), 0 = horizontal (c0==0, c1!=0), 2 = always (c0==0, c1==0), -1 = non-coprime
inline int transform_small_root_mod(u32 m, u32 r, const QBasis &qb, u32 &r_lat) {
    auto mod_i64_u = [](i64 v, u64 mu) -> u64 {
        if (v >= 0) return (u64)v % mu;
        u64 av = (u64)(-(v + 1)) + 1ULL;
        u64 rem = av % mu;
        return rem ? (mu - rem) : 0ULL;
    };
    u64 mu = (u64)m;
    u64 c0, c1;
    if (r == m) {
        c0 = mod_i64_u(qb.b0, mu);
        c1 = mod_i64_u(qb.b1, mu);
    } else {
        u64 a0m = mod_i64_u(qb.a0, mu), b0m = mod_i64_u(qb.b0, mu);
        u64 a1m = mod_i64_u(qb.a1, mu), b1m = mod_i64_u(qb.b1, mu);
        u64 rb0 = mulmod64((u64)r, b0m, mu);
        c0 = (a0m >= rb0) ? (a0m - rb0) : (a0m + (mu - rb0));
        u64 rb1 = mulmod64((u64)r, b1m, mu);
        c1 = (a1m >= rb1) ? (a1m - rb1) : (a1m + (mu - rb1));
    }
    if (c0 == 0) return (c1 != 0) ? 0 : 2;
    u64 inv_c0 = invmod64(c0, mu);
    if (inv_c0 == 0) return -1;
    u64 neg_c1 = c1 ? (mu - c1) : 0ULL;
    r_lat = (u32)mulmod64(neg_c1, inv_c0, mu);
    return 1;
}

} // namespace las
