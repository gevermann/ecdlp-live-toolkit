// Clean-room MIT 192-bit (3 x 64b) Montgomery cofactorization fallback for CPU sieving.
// Extends las_cpu.cpp beyond the 127-bit u128 ceiling up to 191 bits (unlocking SS-384
// I=14..17 sieving where degree-2 f1 cofactors exceed 127 bits).
// Reuses las_common.h's templated pm1_stage12, pp1_stage12, and ecm_suyama_curve directly.
#pragma once

#include "las_common.h"

namespace las {

struct u192 {
    u64 w[3];
    u192() = default;
    constexpr u192(u64 lo) : w{lo, 0ULL, 0ULL} {}
    constexpr u192(u64 w0, u64 w1, u64 w2) : w{w0, w1, w2} {}

    static constexpr u192 zero() { return {0ULL, 0ULL, 0ULL}; }
    static u192 from_u128(u128 x) { return {(u64)x, (u64)(x >> 64), 0ULL}; }
    static u192 from_u256(const u256 &x) { return {x.w[0], x.w[1], x.w[2]}; }
    bool fits_u128() const { return w[2] == 0ULL; }
    bool fits_u127() const { return w[2] == 0ULL && (w[1] >> 63) == 0ULL; }
    u128 to_u128() const { return ((u128)w[1] << 64) | (u128)w[0]; }
    bool is_zero() const { return (w[0] | w[1] | w[2]) == 0ULL; }
    bool is_odd() const { return (w[0] & 1ULL) != 0ULL; }

    int bit_length() const {
        for (int i = 2; i >= 0; --i) {
            if (w[i]) return i * 64 + (64 - __builtin_clzll(w[i]));
        }
        return 0;
    }

    int ctz() const {
        for (int i = 0; i < 3; ++i) {
            if (w[i]) return i * 64 + __builtin_ctzll(w[i]);
        }
        return 192;
    }

    void shr1() {
        w[0] = (w[0] >> 1) | (w[1] << 63);
        w[1] = (w[1] >> 1) | (w[2] << 63);
        w[2] >>= 1;
    }

    void shr_k(int k) {
        while (k >= 64) { w[0] = w[1]; w[1] = w[2]; w[2] = 0ULL; k -= 64; }
        if (k > 0) {
            w[0] = (w[0] >> k) | (w[1] << (64 - k));
            w[1] = (w[1] >> k) | (w[2] << (64 - k));
            w[2] >>= k;
        }
    }

    void shl1() {
        w[2] = (w[2] << 1) | (w[1] >> 63);
        w[1] = (w[1] << 1) | (w[0] >> 63);
        w[0] <<= 1;
    }

    bool operator==(const u192 &o) const { return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2]; }
    bool operator!=(const u192 &o) const { return !(*this == o); }
    bool operator==(u64 v) const { return w[2] == 0ULL && w[1] == 0ULL && w[0] == v; }
    bool operator!=(u64 v) const { return !(*this == v); }
    bool operator>(u64 v) const { return w[2] != 0ULL || w[1] != 0ULL || w[0] > v; }
    bool operator<(const u192 &o) const {
        if (w[2] != o.w[2]) return w[2] < o.w[2];
        if (w[1] != o.w[1]) return w[1] < o.w[1];
        return w[0] < o.w[0];
    }
    bool operator>=(const u192 &o) const { return !(*this < o); }
    bool operator<=(const u192 &o) const { return !(o < *this); }
    bool operator>(const u192 &o) const { return o < *this; }
};

inline u192 sub_u192(const u192 &a, const u192 &b) {
    u192 r;
    u64 bw = 0ULL;
    for (int i = 0; i < 3; ++i) {
        u64 bi = b.w[i] + bw;
        u64 b1 = (bi < b.w[i]) ? 1ULL : 0ULL;
        u64 d = a.w[i] - bi;
        u64 b2 = (a.w[i] < bi) ? 1ULL : 0ULL;
        r.w[i] = d;
        bw = b1 | b2;
    }
    return r;
}

inline u192 add_u192(const u192 &a, const u192 &b, u64 &cout) {
    u192 r;
    u128 c = 0;
    for (int i = 0; i < 3; ++i) {
        u128 s = (u128)a.w[i] + b.w[i] + c;
        r.w[i] = (u64)s;
        c = s >> 64;
    }
    cout = (u64)c;
    return r;
}

// Requires b != 0
inline u192 divmod_u192(const u192 &a, const u192 &b, u192 &rem_out) {
    u192 q = u192::zero(), r = u192::zero();
    for (int bit = a.bit_length() - 1; bit >= 0; --bit) {
        bool r_top = (r.w[2] >> 63) != 0ULL;
        r.shl1();
        if ((a.w[bit >> 6] >> (bit & 63)) & 1ULL) r.w[0] |= 1ULL;
        if (r_top || r >= b) {
            r = sub_u192(r, b);
            q.w[bit >> 6] |= (1ULL << (bit & 63));
        }
    }
    rem_out = r;
    return q;
}

inline u192 gcd_u192(u192 a, u192 b) {
    if (a.is_zero()) return b;
    if (b.is_zero()) return a;
    int sh = std::min(a.ctz(), b.ctz());
    a.shr_k(a.ctz());
    for (;;) {
        b.shr_k(b.ctz());
        if (a > b) std::swap(a, b);
        b = sub_u192(b, a);
        if (b.is_zero()) break;
    }
    for (int i = 0; i < sh; ++i) a.shl1();
    return a;
}

inline u192 invmod192_odd(u192 a, const u192 &n, u192 &out_gcd) {
    if (a.is_zero()) { out_gcd = n; return u192::zero(); }
    u192 u = a, v = n;
    u192 x1(1ULL), x2(0ULL);
    u192 half_n = n; half_n.shr1();
    u64 c = 0;
    half_n = add_u192(half_n, u192(1ULL), c); // exact (n+1)/2 for odd n < 2^192
    auto halve_mod = [&](u192 &x) {
        bool odd = x.is_odd();
        x.shr1();
        if (odd) {
            u64 co = 0;
            x = add_u192(x, half_n, co); // <= (n-1)/2 + (n+1)/2 == n
            if (co || x >= n) x = sub_u192(x, n);
        }
    };
    while (!(u == 1ULL) && !(v == 1ULL)) {
        while (!u.is_odd()) { u.shr1(); halve_mod(x1); }
        while (!v.is_odd()) { v.shr1(); halve_mod(x2); }
        if (u >= v) {
            u = sub_u192(u, v);
            if (x1 >= x2) x1 = sub_u192(x1, x2);
            else { u64 co = 0; x1 = add_u192(x1, sub_u192(n, x2), co); }
            if (u.is_zero()) { out_gcd = v; return u192::zero(); }
        } else {
            v = sub_u192(v, u);
            if (x2 >= x1) x2 = sub_u192(x2, x1);
            else { u64 co = 0; x2 = add_u192(x2, sub_u192(n, x1), co); }
            if (v.is_zero()) { out_gcd = u; return u192::zero(); }
        }
    }
    out_gcd = u192(1ULL);
    return (u == 1ULL) ? x1 : x2;
}

// Overflow-proof 3-limb (192-bit) CIOS Montgomery arithmetic for ANY odd n in [3, 2^192).
struct Mont192 {
    using Uint = u192;
    u192 n;
    u64 ninv; // -n^(-1) mod 2^64
    u192 one; // 2^192 mod n
    u192 r2;  // 2^384 mod n

    explicit Mont192(const u192 &mod, bool need_r2 = true) : n(mod) {
        ninv = 0ULL - inv_mod_2_64(mod.w[0]);
        u192 cur(1ULL);
        for (int b = 0; b < 192; ++b) cur = add(cur, cur);
        one = cur;
        if (need_r2) {
            for (int b = 0; b < 192; ++b) cur = add(cur, cur);
            r2 = cur;
        } else {
            r2 = u192::zero();
        }
    }

    u192 add(const u192 &a, const u192 &b) const {
        u64 c = 0;
        u192 s = add_u192(a, b, c);
        if (c || s >= n) s = sub_u192(s, n);
        return s;
    }

    u192 sub(const u192 &a, const u192 &b) const {
        if (a >= b) return sub_u192(a, b);
        u64 c = 0;
        return add_u192(sub_u192(n, b), a, c);
    }

    u192 mul(const u192 &a, const u192 &b) const {
        u64 t[5] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
        for (int i = 0; i < 3; ++i) {
            const u64 ai = a.w[i];
            u64 carry = 0ULL;
            for (int j = 0; j < 3; ++j) {
                u128 p = (u128)ai * b.w[j] + t[j] + carry;
                t[j] = (u64)p;
                carry = (u64)(p >> 64);
            }
            u128 top = (u128)t[3] + carry;
            t[3] = (u64)top;
            t[4] += (u64)(top >> 64);

            const u64 m = t[0] * ninv;
            u128 rp = (u128)m * n.w[0] + t[0];
            carry = (u64)(rp >> 64);
            for (int j = 1; j < 3; ++j) {
                u128 p = (u128)m * n.w[j] + t[j] + carry;
                t[j - 1] = (u64)p;
                carry = (u64)(p >> 64);
            }
            u128 top2 = (u128)t[3] + carry;
            t[2] = (u64)top2;
            t[3] = t[4] + (u64)(top2 >> 64);
            t[4] = 0ULL;
        }
        u192 res{t[0], t[1], t[2]};
        if (t[3] || res >= n) res = sub_u192(res, n);
        return res;
    }

    u192 sqr(const u192 &a) const { return mul(a, a); }
    u192 to(const u192 &x) const {
        u192 r = x;
        if (r >= n) {
            u192 rem;
            (void)divmod_u192(r, n, rem);
            r = rem;
        }
        return mul(r, r2);
    }
    u192 from(const u192 &x) const { return mul(x, u192(1ULL)); }
    u192 gcd_n(const u192 &x) const { return gcd_u192(x, n); }
    u192 inv_mont(const u192 &x_m, u192 &out_g) const {
        u192 inv_raw = invmod192_odd(x_m, n, out_g);
        if (inv_raw.is_zero()) return u192::zero();
        return mul(mul(inv_raw, r2), r2);
    }
};

inline bool is_prp192_base2(const u192 &n) {
    if (!n.is_odd() || n < u192(3ULL)) return false;
    u192 d = sub_u192(n, u192(1ULL));
    int s = d.ctz();
    d.shr_k(s);
    Mont192 M(n, false);
    u192 x = M.one;
    u192 b = M.add(M.one, M.one);
    const int dlen = d.bit_length();
    for (int bit = 0; bit < dlen; ++bit) {
        if ((d.w[bit >> 6] >> (bit & 63)) & 1ULL) x = M.mul(x, b);
        if (bit + 1 < dlen) b = M.sqr(b);
    }
    u192 nm1 = M.sub(u192::zero(), M.one);
    if (x == M.one || x == nm1) return true;
    for (int r = 1; r < s; ++r) {
        x = M.sqr(x);
        if (x == nm1) return true;
    }
    return false;
}

inline u192 split_composite192(const u192 &cur, int ncurves, u32 ecm_b1) {
    Mont192 M(cur, true);
    u192 d = pm1_stage12(M, 210u, 2100u);
    if (d > 1ULL && d < cur) return d;
    d = pp1_stage12(M, 6ULL, 210u, 2100u);
    if (d > 1ULL && d < cur) return d;

    static const u64 SIGMAS[24] = {
        11, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17,
        18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29
    };
    const u32 hi_b1 = (ecm_b1 < 105u) ? 105u : ((ecm_b1 > 509u) ? 509u : ecm_b1);
    const int max_c = (ncurves <= 0) ? 0 : std::max(ncurves, 8);
    for (int ci = 0; ci < max_c; ++ci) {
        const u64 sigma = (ci < 24) ? SIGMAS[ci] : (u64)(ci + 6);
        const u32 b1 = (ci < 2) ? 105u : ((ci < 5) ? std::min(hi_b1, 160u) : hi_b1);
        const u32 b2 = (ci < 2) ? 1260u : ((ci < 5) ? 2100u : 3150u);
        d = ecm_suyama_curve(M, sigma, b1, b2);
        if (d > 1ULL && d < cur) return d;
    }
    return u192::zero();
}

// Bounded cofactorization for odd/even remainders up to min(mfb, 191) bits (all prime factors <= lpb_lim).
// Delegates every factor <= 127 bits straight to cofac_split_u128; ALWAYS verifies primes <= lpb_lim!
inline bool cofac_split_u192(const u256 &val, u64 lpb_lim, int mfb, int ncurves, u32 ecm_b1,
                             CofacOut &out, u64 min_p = 1ULL, bool skip_initial_prp = false) {
    out.count = 0;
    if (val.is_zero()) return false;
    if (val.is_one()) return true;
    if (val.bit_length() <= 127 && val.fits_u128()) {
        return cofac_split_u128(val.to_u128(), lpb_lim, mfb, ncurves, ecm_b1, out, min_p);
    }
    const int max_bits = std::min(mfb, 191);
    if (val.bit_length() > max_bits || (val.w[3] | val.w[4]) != 0ULL) return false;

    u192 n = u192::from_u256(val);
    while (!n.is_odd()) {
        if (lpb_lim < 2ULL || out.count >= 12) return false;
        out.primes[out.count++] = 2ULL;
        n.shr1();
        skip_initial_prp = false;
    }
    if (n == 1ULL) return true;
    if (n.bit_length() <= 127 && n.fits_u127()) {
        CofacOut sub;
        if (!cofac_split_u128(n.to_u128(), lpb_lim, mfb, ncurves, ecm_b1, sub, min_p)) return false;
        if (out.count + sub.count > 12) return false;
        for (int i = 0; i < sub.count; ++i) out.primes[out.count++] = sub.primes[i];
        return true;
    }

    // Dead-zone check: if n < min_p^3 and n > lpb_lim^2, n cannot factor into primes in [min_p, lpb_lim].
    if (min_p > 1ULL && n.bit_length() > 127) {
        u128 mp2 = (u128)min_p * min_p;
        u256 mp3 = mul_u256_u64(u256::from_u128(mp2), min_p);
        u256 n256 = {{n.w[0], n.w[1], n.w[2], 0ULL, 0ULL}};
        if (cmp_u256(n256, mp3) < 0) {
            // Only possible if n is a 2-prime product (both primes <= lpb_lim => n <= lpb_lim^2)
            u256 lpb2 = mul_u256_u64(u256::from_u64(lpb_lim), lpb_lim);
            if (cmp_u256(n256, lpb2) > 0) return false;
        }
    }

    u192 stack[12];
    int sp = 0;
    stack[sp++] = n;
    bool first_iter = true;
    while (sp > 0) {
        u192 cur = stack[--sp];
        if (cur == 1ULL) continue;
        if (cur.fits_u127()) {
            CofacOut sub;
            if (!cofac_split_u128(cur.to_u128(), lpb_lim, 127, ncurves, ecm_b1, sub, min_p)) return false;
            if (out.count + sub.count > 12) return false;
            for (int i = 0; i < sub.count; ++i) out.primes[out.count++] = sub.primes[i];
            continue;
        }
        // cur > 2^127 >> lpb_lim: if probable prime, reject immediately
        if (!(first_iter && skip_initial_prp) && is_prp192_base2(cur)) return false;
        first_iter = false;
        u192 d = split_composite192(cur, ncurves, ecm_b1);
        if (d <= u192(1ULL) || d >= cur) return false;
        u192 rem;
        u192 q = divmod_u192(cur, d, rem);
        if (!rem.is_zero()) return false;
        if (sp + 2 > 12) return false;
        // Process smaller factor first (fails faster if > lpb_lim)
        if (d <= q) { stack[sp++] = q; stack[sp++] = d; }
        else        { stack[sp++] = d; stack[sp++] = q; }
    }
    return true;
}

} // namespace las
