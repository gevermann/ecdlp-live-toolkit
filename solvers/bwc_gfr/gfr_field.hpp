// Clean-room MIT GF(r) Montgomery arithmetic for odd primes r < 2^128.
// Portable __host__ __device__ implementation covering pairing-friendly / NFS
// DLP subgroup orders such as cp3-240 (118-bit), mnt6-124 (124-bit), and
// mnt4-126 (126-bit).
#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#ifdef __CUDACC__
#define BWC_HD __host__ __device__ __forceinline__
#else
#define BWC_HD inline
#endif

namespace bwc_gfr {

struct U128 {
    uint64_t lo;
    uint64_t hi;

    BWC_HD static U128 zero() { return {0ULL, 0ULL}; }
    BWC_HD static U128 one() { return {1ULL, 0ULL}; }
    BWC_HD bool is_zero() const { return (lo | hi) == 0ULL; }
    BWC_HD bool is_one() const { return lo == 1ULL && hi == 0ULL; }
    BWC_HD bool eq(const U128& o) const { return lo == o.lo && hi == o.hi; }

    BWC_HD static int cmp(const U128& a, const U128& b) {
        if (a.hi != b.hi) return a.hi < b.hi ? -1 : 1;
        if (a.lo != b.lo) return a.lo < b.lo ? -1 : 1;
        return 0;
    }

    static U128 from_u64(uint64_t x) { return {x, 0ULL}; }

    static U128 from_hex(const std::string& raw) {
        std::string s = raw;
        if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s = s.substr(2);
        // Strip underscores / whitespace
        std::string clean;
        for (char c : s) {
            if (c == '_' || c == ' ' || c == '\t') continue;
            clean.push_back(c);
        }
        if (clean.empty()) throw std::invalid_argument("from_hex: empty string");
        U128 out = zero();
        for (char c : clean) {
            uint64_t d = 0;
            if (c >= '0' && c <= '9') d = static_cast<uint64_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<uint64_t>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') d = static_cast<uint64_t>(10 + c - 'A');
            else throw std::invalid_argument("from_hex: invalid hex char");
            if (out.hi >> 60) throw std::overflow_error("from_hex: exceeds 128 bits");
            out.hi = (out.hi << 4) | (out.lo >> 60);
            out.lo = (out.lo << 4) | d;
        }
        return out;
    }

    std::string to_hex() const {
        static constexpr char HEX[] = "0123456789abcdef";
        if (is_zero()) return "0x0";
        std::string out;
        bool started = false;
        for (int shift = 124; shift >= 0; shift -= 4) {
            uint64_t limb = (shift >= 64) ? (hi >> (shift - 64)) : (lo >> shift);
            unsigned d = static_cast<unsigned>(limb & 0xfULL);
            if (!started && d == 0) continue;
            started = true;
            out.push_back(HEX[d]);
        }
        return "0x" + out;
    }
};

BWC_HD void mul64x64(uint64_t a, uint64_t b, uint64_t& lo, uint64_t& hi) {
#ifdef __CUDA_ARCH__
    lo = a * b;
    hi = __umul64hi(a, b);
#else
    unsigned __int128 p = static_cast<unsigned __int128>(a) * b;
    lo = static_cast<uint64_t>(p);
    hi = static_cast<uint64_t>(p >> 64);
#endif
}

BWC_HD uint64_t addc64(uint64_t a, uint64_t b, uint64_t cin, uint64_t& cout) {
    uint64_t s1 = a + b;
    uint64_t c1 = (s1 < a) ? 1ULL : 0ULL;
    uint64_t s2 = s1 + cin;
    uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
    cout = c1 + c2;
    return s2;
}

BWC_HD uint64_t subb64(uint64_t a, uint64_t b, uint64_t bin, uint64_t& bout) {
    uint64_t d1 = a - b;
    uint64_t b1 = (a < b) ? 1ULL : 0ULL;
    uint64_t d2 = d1 - bin;
    uint64_t b2 = (d1 < bin) ? 1ULL : 0ULL;
    bout = b1 + b2;
    return d2;
}

struct MontCtx128 {
    U128 mod;     // odd modulus r < 2^128, r >= 3
    uint64_t inv; // -r^(-1) mod 2^64
    U128 one;     // R mod r = 2^128 mod r
    U128 r2;      // R^2 mod r = 2^256 mod r

    static MontCtx128 make(const U128& m) {
        if (m.hi == 0 && m.lo < 3) throw std::invalid_argument("MontCtx128: modulus must be >= 3");
        if ((m.lo & 1ULL) == 0ULL) throw std::invalid_argument("MontCtx128: modulus must be odd");
        MontCtx128 ctx{};
        ctx.mod = m;
        // Newton iteration for m.lo^(-1) mod 2^64
        uint64_t x = 1ULL;
        for (int i = 0; i < 6; ++i) x *= (2ULL - m.lo * x);
        ctx.inv = 0ULL - x;

        // Compute R mod m = 2^128 mod m by subtracting m from 2^128 once, then doubling 0x...
        // Simply compute 2^k mod m via 256 doublings (runs once per field).
        U128 cur = U128::one();
        for (int b = 0; b < 128; ++b) cur = ctx.add(cur, cur);
        ctx.one = cur;
        for (int b = 0; b < 128; ++b) cur = ctx.add(cur, cur);
        ctx.r2 = cur;
        return ctx;
    }

    BWC_HD U128 add(const U128& a, const U128& b) const {
        uint64_t c = 0;
        uint64_t lo = addc64(a.lo, b.lo, 0, c);
        uint64_t hi = addc64(a.hi, b.hi, c, c);
        if (c || U128::cmp({lo, hi}, mod) >= 0) {
            uint64_t bw = 0;
            lo = subb64(lo, mod.lo, 0, bw);
            hi = subb64(hi, mod.hi, bw, bw);
        }
        return {lo, hi};
    }

    BWC_HD U128 sub(const U128& a, const U128& b) const {
        uint64_t bw = 0;
        uint64_t lo = subb64(a.lo, b.lo, 0, bw);
        uint64_t hi = subb64(a.hi, b.hi, bw, bw);
        if (bw) {
            uint64_t c = 0;
            lo = addc64(lo, mod.lo, 0, c);
            hi = addc64(hi, mod.hi, c, c);
        }
        return {lo, hi};
    }

    BWC_HD U128 neg(const U128& a) const {
        if (a.is_zero()) return a;
        uint64_t bw = 0;
        uint64_t lo = subb64(mod.lo, a.lo, 0, bw);
        uint64_t hi = subb64(mod.hi, a.hi, bw, bw);
        return {lo, hi};
    }

    // Overflow-proof 2-limb CIOS Montgomery multiplication for ANY odd r < 2^128.
    // Tracks the extra carry word (t2, t3) so even r = 2^128 - 159 never wraps.
    BWC_HD U128 mul(const U128& a, const U128& b) const {
        uint64_t t0 = 0, t1 = 0, t2 = 0;

        // Iteration 0 (a.lo) and Iteration 1 (a.hi)
        for (int i = 0; i < 2; ++i) {
            const uint64_t ai = (i == 0) ? a.lo : a.hi;
            uint64_t p_lo, p_hi, c = 0, c2 = 0, t3 = 0;

            mul64x64(ai, b.lo, p_lo, p_hi);
            t0 = addc64(t0, p_lo, 0, c);
            c = addc64(p_hi, 0, c, c2); // c2 == 0 since p_hi <= 2^64-2

            mul64x64(ai, b.hi, p_lo, p_hi);
            uint64_t s1 = addc64(p_lo, c, 0, c2);
            uint64_t s1_hi = p_hi + c2; // <= 2^64 - 1
            t1 = addc64(t1, s1, 0, c);
            uint64_t add_top = addc64(s1_hi, 0, c, c2);
            t2 = addc64(t2, add_top, 0, t3);
            t3 += c2;

            // Montgomery reduction step: m = t0 * (-r^-1) mod 2^64
            const uint64_t m = t0 * inv;
            uint64_t m_lo, m_hi;
            mul64x64(m, mod.lo, m_lo, m_hi);
            uint64_t z0 = addc64(t0, m_lo, 0, c);
            (void)z0; // guaranteed 0
            c = addc64(m_hi, 0, c, c2);

            mul64x64(m, mod.hi, m_lo, m_hi);
            uint64_t r1 = addc64(m_lo, c, 0, c2);
            uint64_t r1_hi = m_hi + c2;
            t0 = addc64(t1, r1, 0, c);
            uint64_t add_top2 = addc64(r1_hi, 0, c, c2);
            t1 = addc64(t2, add_top2, 0, c);
            t2 = t3 + c + c2; // <= 1 always after shift by 64 since t < 2r
        }

        if (t2 || U128::cmp({t0, t1}, mod) >= 0) {
            uint64_t bw = 0;
            t0 = subb64(t0, mod.lo, 0, bw);
            t1 = subb64(t1, mod.hi, bw, bw);
        }
        return {t0, t1};
    }

    // Accepts any x in [0, 2^128): after one conditional subtract, mul(r, r2) still
    // produces exact Montgomery form because r2 < mod keeps the CIOS intermediate < 2*mod.
    BWC_HD U128 to_mont(const U128& x) const {
        U128 r = x;
        if (U128::cmp(r, mod) >= 0) {
            uint64_t bw = 0;
            r.lo = subb64(r.lo, mod.lo, 0, bw);
            r.hi = subb64(r.hi, mod.hi, bw, bw);
        }
        return mul(r, r2);
    }

    BWC_HD U128 from_mont(const U128& x) const { return mul(x, U128::one()); }

    BWC_HD U128 from_i64_mont(int64_t v) const {
        if (v == 0) return U128::zero();
        uint64_t mag = (v < 0) ? (0ULL - static_cast<uint64_t>(v)) : static_cast<uint64_t>(v);
        U128 m = to_mont({mag, 0ULL});
        return (v < 0) ? neg(m) : m;
    }

    // Small signed-weight multiply-accumulate: acc += val * x (in Montgomery form).
    // Fast-path skips Montgomery multiply completely for the common NFS weights +-1, +-2, 0.
    BWC_HD U128 mac_i32(const U128& acc, int32_t val, const U128& x) const {
        if (val == 1) return add(acc, x);
        if (val == -1) return sub(acc, x);
        if (val == 2) return add(acc, add(x, x));
        if (val == -2) return sub(acc, add(x, x));
        if (val == 0) return acc;
        return add(acc, mul(x, from_i64_mont(static_cast<int64_t>(val))));
    }

    BWC_HD U128 pow(U128 base, const U128& exp) const {
        U128 res = one;
        if (exp.hi == 0ULL) {
            uint64_t e = exp.lo;
            while (e) {
                if (e & 1ULL) res = mul(res, base);
                e >>= 1;
                if (e) base = mul(base, base);
            }
            return res;
        }
        uint64_t e0 = exp.lo;
        for (int b = 0; b < 64; ++b) {
            if (e0 & 1ULL) res = mul(res, base);
            base = mul(base, base);
            e0 >>= 1;
        }
        uint64_t e1 = exp.hi;
        while (e1) {
            if (e1 & 1ULL) res = mul(res, base);
            e1 >>= 1;
            if (e1) base = mul(base, base);
        }
        return res;
    }

    BWC_HD U128 inv_mod(const U128& x) const {
        // Fermat inverse x^(mod - 2) mod mod (assumes prime mod, x != 0)
        uint64_t bw = 0;
        U128 e;
        e.lo = subb64(mod.lo, 2ULL, 0, bw);
        e.hi = subb64(mod.hi, 0ULL, bw, bw);
        return pow(x, e);
    }
};

} // namespace bwc_gfr
