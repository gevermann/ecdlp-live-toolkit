#include "mont_ecm.hpp"
// Fast C++20 + GMP + pthreads Stage 5a/5b Descent Engine for MNT6-124 (Raullen tower).
// Clean extern "C" ABI so Phase 4 RTX 5090 CUDA can drop into mnt6_stage5b_search directly.

#include <gmp.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>
#ifdef USE_CUDA
#include "descent_sieve_cuda.h"
#endif

using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i16 = int16_t;
using i64 = int64_t;
using u128 = unsigned __int128;
using i128 = __int128;

static constexpr u64 M_PARAM = 4405882775696979190ULL;

// ---------------- MNT6HT01 mmap table ----------------
struct Slot {
    u32 ell;
    u32 r_a;
    u32 r_z;
    u32 side;
    u64 vlog_lo;
    u64 vlog_hi;
};
static_assert(sizeof(Slot) == 32, "Slot must be 32 bytes");

struct ExtraKey {
    u64 ell, r_a, r_z;
    u32 side;
    bool operator==(const ExtraKey& o) const {
        return side == o.side && ell == o.ell && r_a == o.r_a && r_z == o.r_z;
    }
};
struct ExtraKeyHash {
    size_t operator()(const ExtraKey& k) const {
        u64 h = k.ell * 0x9e3779b97f4a7c15ULL ^ (k.r_a * 0xbf58476d1ce4e5b9ULL);
        h ^= (k.r_z * 0x94d049bb133111ebULL) ^ u64(k.side);
        return size_t(h ^ (h >> 31));
    }
};

static int g_fb_fd = -1;
static const u8* g_fb_mm = nullptr;
static size_t g_fb_len = 0;
static u64 g_fb_mask = 0;
static const Slot* g_fb_slots = nullptr;
static std::mutex g_extra_mu;
static std::unordered_set<ExtraKey, ExtraKeyHash> g_extra_known;

static inline u64 splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline u64 hash_key_ht(u32 side, u32 ell, u32 r_a, u32 r_z) {
    u64 k0 = (u64(ell) << 32) | u64(r_a);
    u64 k1 = (u64(r_z) << 1) | u64(side & 1U);
    return splitmix64(k0 ^ splitmix64(k1));
}

static inline u64 mulmod64(u64 a, u64 b, u64 m) {
    return u64((u128(a) * u128(b)) % u128(m));
}

static inline u64 powmod64(u64 a, u64 e, u64 m) {
    u64 r = 1 % m;
    a %= m;
    while (e) {
        if (e & 1) r = mulmod64(r, a, m);
        a = mulmod64(a, a, m);
        e >>= 1;
    }
    return r;
}

static inline u64 u64_abs(i64 x) {
    return (x < 0) ? (0ULL - u64(x)) : u64(x);
}

static inline u64 mod_i64_u64(i64 x, u64 p) {
    if (x >= 0) return u64(x) % p;
    u64 r = (0ULL - u64(x)) % p;
    return (r == 0) ? 0ULL : (p - r);
}

static inline void canon_c6_u64(u64 ell, u64 wl, u64 rl, u64& out_wl, u64& out_rl) {
    if (ell == 0) { out_wl = 0; out_rl = 0; return; }
    u64 cw = wl % ell, cz = rl % ell;
    u64 bw = cw, bz = cz;
    const u128 ell128 = u128(ell);
    for (int j = 1; j < 6; ++j) {
        // Phi(w, z) = (1 - w - w^2, -z) mod ell
        u64 w2 = mulmod64(cw, cw, ell);
        u64 s = u64((u128(cw) + u128(w2)) % ell128);
        cw = u64((u128(1) + ell128 - u128(s)) % ell128);
        cz = (cz == 0) ? 0 : (ell - cz);
        if (cw < bw || (cw == bw && cz < bz)) {
            bw = cw;
            bz = cz;
        }
    }
    out_wl = bw;
    out_rl = bz;
}

static bool fb_has_canonical_u64(u32 side, u64 ell, u64 cw, u64 cz) {
    if (g_fb_slots && ell > 0 && ell <= 0xFFFFFFFFULL) {
        u32 e32 = u32(ell), w32 = u32(cw), z32 = u32(cz);
        u64 idx = hash_key_ht(side, e32, w32, z32) & g_fb_mask;
        for (u64 step = 0; step <= g_fb_mask; ++step) {
            const Slot& s = g_fb_slots[idx];
            if (s.ell == 0) break;
            if (s.ell == e32 && s.r_a == w32 && s.r_z == z32 && s.side == side) return true;
            idx = (idx + 1) & g_fb_mask;
        }
    }
    if (!g_extra_known.empty()) {
        // Caller holds no lock; extra_known is only mutated between search calls.
        if (g_extra_known.count(ExtraKey{ell, cw, cz, side}) > 0) return true;
    }
    return false;
}

// ---------------- Precomputed small primes & sieve ideals ----------------
struct SieveIdeal {
    u32 ell;
    u32 wl;
    u32 w2;
    u32 rl;
    u16 logw;
};

static std::vector<u32> g_small_primes;   // primes up to 65536
static std::vector<SieveIdeal> g_sieve_g; // split g-ideals ell <= 4096
static std::vector<SieveIdeal> g_sieve_f; // split f-ideals ell <= 4096
static std::once_flag g_init_flag;

static void init_tables() {
    std::call_once(g_init_flag, []() {
        const u32 LIM = 65536;
        std::vector<u8> comp(LIM + 1, 0);
        for (u32 i = 2; i * i <= LIM; ++i)
            if (!comp[i])
                for (u32 j = i * i; j <= LIM; j += i) comp[j] = 1;
        for (u32 i = 2; i <= LIM; ++i)
            if (!comp[i]) g_small_primes.push_back(i);

        const u32 B_SIEVE_G = 65536;
        const u32 B_SIEVE_F = 65536;
        for (u32 ell : g_small_primes) {
            if (ell > B_SIEVE_G) break;
            if (ell % 7 != 1 && ell % 7 != 6) continue;
            std::vector<u32> w_roots;
            for (u32 w = 0; w < ell; ++w) {
                u64 v = (u64(w) * w % ell * w + u64(w) * w + ell - (2ULL * w % ell) + ell - 1) % ell;
                if (v == 0) w_roots.push_back(w);
            }
            if (w_roots.size() != 3) continue;
            u16 lw = u16(std::lround(std::log2(double(ell)) * 4.0));

            // g-side: Z^2 == M mod ell
            u32 m_mod = u32(M_PARAM % ell);
            if (ell <= B_SIEVE_G && m_mod != 0) {
                for (u32 r = 1; r < ell; ++r) {
                    if ((u64(r) * r) % ell == m_mod) {
                        for (u32 w : w_roots) {
                            g_sieve_g.push_back(SieveIdeal{ell, w, u32((u64(w) * w) % ell), r, lw});
                        }
                    }
                }
            }
            // f-side: Z^4 - 8 Z^2 + 17 == 0 mod ell
            if (ell > B_SIEVE_F) continue;
            for (u32 r = 0; r < ell; ++r) {
                u64 r2 = (u64(r) * r) % ell;
                u64 fv = (r2 * r2 + ell - (8ULL * r2 % ell) + 17) % ell;
                if (fv == 0) {
                    for (u32 w : w_roots) {
                        g_sieve_f.push_back(SieveIdeal{ell, w, u32((u64(w) * w) % ell), r, lw});
                    }
                }
            }
        }
    });
}

// ---------------- GMP K_3 / K_g / K_f norms ----------------
struct MpzTmp {
    mpz_t a[3], b[3], a2[3], b2[3], a4[3], b4[3], a2b2[3], g[3], f[3];
    mpz_t ng, nf, t0, t1, t2, t3, t4, r[9], d0, d1, d2;
    mpz_t cof, qm, rem;
    MpzTmp() {
        for (int i = 0; i < 3; ++i) {
            mpz_init(a[i]); mpz_init(b[i]); mpz_init(a2[i]); mpz_init(b2[i]);
            mpz_init(a4[i]); mpz_init(b4[i]); mpz_init(a2b2[i]); mpz_init(g[i]); mpz_init(f[i]);
        }
        for (int i = 0; i < 9; ++i) mpz_init(r[i]);
        mpz_init(ng); mpz_init(nf); mpz_init(t0); mpz_init(t1); mpz_init(t2);
        mpz_init(t3); mpz_init(t4); mpz_init(d0); mpz_init(d1); mpz_init(d2);
        mpz_init(cof); mpz_init(qm); mpz_init(rem);
    }
    ~MpzTmp() {
        for (int i = 0; i < 3; ++i) {
            mpz_clear(a[i]); mpz_clear(b[i]); mpz_clear(a2[i]); mpz_clear(b2[i]);
            mpz_clear(a4[i]); mpz_clear(b4[i]); mpz_clear(a2b2[i]); mpz_clear(g[i]); mpz_clear(f[i]);
        }
        for (int i = 0; i < 9; ++i) mpz_clear(r[i]);
        mpz_clear(ng); mpz_clear(nf); mpz_clear(t0); mpz_clear(t1); mpz_clear(t2);
        mpz_clear(t3); mpz_clear(t4); mpz_clear(d0); mpz_clear(d1); mpz_clear(d2);
        mpz_clear(cof); mpz_clear(qm); mpz_clear(rem);
    }
};

static inline void k3_mul_mpz(mpz_t out[3], const mpz_t u[3], const mpz_t v[3], MpzTmp& W) {
    mpz_mul(W.t0, u[0], v[0]);
    mpz_mul(W.t1, u[0], v[1]); mpz_addmul(W.t1, u[1], v[0]);
    mpz_mul(W.t2, u[0], v[2]); mpz_addmul(W.t2, u[1], v[1]); mpz_addmul(W.t2, u[2], v[0]);
    mpz_mul(W.t3, u[1], v[2]); mpz_addmul(W.t3, u[2], v[1]);
    mpz_mul(W.t4, u[2], v[2]);
    // out0 = t0 + t3 - t4
    mpz_add(out[0], W.t0, W.t3); mpz_sub(out[0], out[0], W.t4);
    // out1 = t1 + 2*t3 - t4
    mpz_addmul_ui(W.t1, W.t3, 2); mpz_sub(out[1], W.t1, W.t4);
    // out2 = t2 - t3 + 3*t4
    mpz_sub(out[2], W.t2, W.t3); mpz_addmul_ui(out[2], W.t4, 3);
}

static inline void k3_norm_mpz(mpz_t out, const mpz_t c[3], MpzTmp& W) {
    // r0 = (c0, c1, c2)
    // r1 = (c2, c0 + 2*c2, c1 - c2)
    // r2 = (c1 - c2, 2*c1 - c2, c0 - c1 + 3*c2)
    mpz_set(W.r[0], c[0]); mpz_set(W.r[1], c[1]); mpz_set(W.r[2], c[2]);
    mpz_set(W.r[3], c[2]);
    mpz_set(W.r[4], c[0]); mpz_addmul_ui(W.r[4], c[2], 2);
    mpz_sub(W.r[5], c[1], c[2]);
    mpz_set(W.r[6], W.r[5]);
    mpz_mul_ui(W.r[7], c[1], 2); mpz_sub(W.r[7], W.r[7], c[2]);
    mpz_sub(W.r[8], c[0], c[1]); mpz_addmul_ui(W.r[8], c[2], 3);

    // d0 = r4*r8 - r5*r7
    mpz_mul(W.d0, W.r[4], W.r[8]); mpz_submul(W.d0, W.r[5], W.r[7]);
    // d1 = r3*r8 - r5*r6
    mpz_mul(W.d1, W.r[3], W.r[8]); mpz_submul(W.d1, W.r[5], W.r[6]);
    // d2 = r3*r7 - r4*r6
    mpz_mul(W.d2, W.r[3], W.r[7]); mpz_submul(W.d2, W.r[4], W.r[6]);

    mpz_mul(out, W.r[0], W.d0);
    mpz_submul(out, W.r[1], W.d1);
    mpz_addmul(out, W.r[2], W.d2);
    mpz_abs(out, out);
}

static inline void eval_ng_mpz(mpz_t ng, MpzTmp& W) {
    k3_mul_mpz(W.a2, W.a, W.a, W);
    k3_mul_mpz(W.b2, W.b, W.b, W);
    for (int i = 0; i < 3; ++i) {
        mpz_set(W.g[i], W.a2[i]);
        mpz_submul_ui(W.g[i], W.b2[i], M_PARAM);
    }
    k3_norm_mpz(ng, W.g, W);
}

static inline void eval_nf_from_sq_mpz(mpz_t nf, MpzTmp& W) {
    k3_mul_mpz(W.a4, W.a2, W.a2, W);
    k3_mul_mpz(W.b4, W.b2, W.b2, W);
    k3_mul_mpz(W.a2b2, W.a2, W.b2, W);
    for (int i = 0; i < 3; ++i) {
        mpz_set(W.f[i], W.a4[i]);
        mpz_submul_ui(W.f[i], W.a2b2[i], 8);
        mpz_addmul_ui(W.f[i], W.b4[i], 17);
    }
    k3_norm_mpz(nf, W.f, W);
}

// ---------------- Fast native + GMP cofactor factorization ----------------
static inline u64 gcd64(u64 a, u64 b) {
    while (b) { u64 t = a % b; a = b; b = t; }
    return a;
}

static bool is_prime_u64(u64 n) {
    if (n < 2) return false;
    static constexpr u64 small[] = {2,3,5,7,11,13,17,19,23,29,31,37};
    for (u64 p : small) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    u64 d = n - 1;
    int s = __builtin_ctzll(d);
    d >>= s;
    static constexpr u64 bases[] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
    for (u64 a : bases) {
        if (a % n == 0) continue;
        u64 x = powmod64(a, d, n);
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

static u64 brent_rho_u64(u64 n, int max_steps) {
    if ((n & 1ULL) == 0) return 2;
    for (u64 c = 1; c <= 2; ++c) {
        u64 y = 2, r = 1, q = 1, g = 1, x = 0, ys = 0;
        int steps = 0;
        while (g == 1 && steps < max_steps) {
            x = y;
            for (u64 i = 0; i < r; ++i) y = u64((u128(mulmod64(y, y, n)) + c) % u128(n));
            u64 k = 0;
            while (k < r && g == 1 && steps < max_steps) {
                ys = y;
                u64 m = std::min<u64>(128, r - k);
                for (u64 i = 0; i < m; ++i) {
                    y = u64((u128(mulmod64(y, y, n)) + c) % u128(n));
                    u64 diff = (x > y) ? (x - y) : (y - x);
                    q = mulmod64(q, diff, n);
                }
                g = gcd64(q, n);
                k += m;
                steps += int(m);
            }
            r <<= 1;
        }
        if (g == n) {
            do {
                ys = u64((u128(mulmod64(ys, ys, n)) + c) % u128(n));
                u64 diff = (x > ys) ? (x - ys) : (ys - x);
                g = gcd64(diff, n);
            } while (g == 1);
        }
        if (g > 1 && g < n) return g;
    }
    return 0;
}

static bool brent_rho_mpz(mpz_t out, const mpz_t n, int max_steps) {
    mpz_t x, y, ys, q, g, diff;
    mpz_init(x); mpz_init(y); mpz_init(ys); mpz_init(q); mpz_init(g); mpz_init(diff);
    bool found = false;
    const u64 c_lim = (max_steps <= 2000) ? 1ULL : 2ULL;
    for (u64 c = 1; c <= c_lim && !found; ++c) {
        mpz_set_ui(y, 2);
        mpz_set_ui(q, 1);
        mpz_set_ui(g, 1);
        u64 r = 1;
        int steps = 0;
        while (mpz_cmp_ui(g, 1) == 0 && steps < max_steps) {
            mpz_set(x, y);
            for (u64 i = 0; i < r; ++i) {
                mpz_mul(y, y, y); mpz_add_ui(y, y, c); mpz_mod(y, y, n);
            }
            u64 k = 0;
            while (k < r && mpz_cmp_ui(g, 1) == 0 && steps < max_steps) {
                mpz_set(ys, y);
                u64 m = std::min<u64>(128, r - k);
                for (u64 i = 0; i < m; ++i) {
                    mpz_mul(y, y, y); mpz_add_ui(y, y, c); mpz_mod(y, y, n);
                    mpz_sub(diff, x, y); mpz_abs(diff, diff);
                    mpz_mul(q, q, diff); mpz_mod(q, q, n);
                }
                mpz_gcd(g, q, n);
                k += m;
                steps += int(m);
            }
            r <<= 1;
        }
        if (mpz_cmp(g, n) == 0) {
            do {
                mpz_mul(ys, ys, ys); mpz_add_ui(ys, ys, c); mpz_mod(ys, ys, n);
                mpz_sub(diff, x, ys); mpz_abs(diff, diff);
                mpz_gcd(g, diff, n);
            } while (mpz_cmp_ui(g, 1) == 0);
        }
        if (mpz_cmp_ui(g, 1) > 0 && mpz_cmp(g, n) < 0) {
            mpz_set(out, g);
            found = true;
        }
    }
    mpz_clear(x); mpz_clear(y); mpz_clear(ys); mpz_clear(q); mpz_clear(g); mpz_clear(diff);
    return found;
}

static bool pollard_pm1_mpz(mpz_t out, const mpz_t n, u32 B1) {
    mpz_t a, g;
    mpz_init_set_ui(a, 2);
    mpz_init(g);
    int cnt = 0;
    bool found = false;
    for (u32 p : g_small_primes) {
        if (p > B1) break;
        u64 pe = p;
        while (pe * p <= B1) pe *= p;
        mpz_powm_ui(a, a, pe, n);
        if ((++cnt & 31) == 0) {
            mpz_sub_ui(g, a, 1);
            mpz_gcd(g, g, n);
            if (mpz_cmp_ui(g, 1) > 0 && mpz_cmp(g, n) < 0) {
                mpz_set(out, g);
                found = true;
                break;
            }
            if (mpz_cmp(g, n) == 0) break;
        }
    }
    if (!found) {
        mpz_sub_ui(g, a, 1);
        mpz_gcd(g, g, n);
        if (mpz_cmp_ui(g, 1) > 0 && mpz_cmp(g, n) < 0) {
            mpz_set(out, g);
            found = true;
        }
    }
    mpz_clear(a); mpz_clear(g);
    return found;
}

// Factor n completely into primes <= 2^max_p_bits.
// Appends (prime_mpz_str or u128) into out_primes (sorted ascending).
namespace kf_stage5a { bool ecm_stage1_mpz(mpz_t out, const mpz_t n, u32 B1, int n_curves); }
static bool factor_smooth_rec(const mpz_t n, int max_p_bits, int rho_steps, bool try_pm1,
                              std::vector<u128>& out_primes) {
    if (mpz_cmp_ui(n, 1) <= 0) return true;
    size_t bits = mpz_sizeinbase(n, 2);
    if (bits <= 64) {
        u64 v = mpz_get_ui(n);
        if (is_prime_u64(v)) {
            if (int(64 - __builtin_clzll(v)) > max_p_bits) return false;
            out_primes.push_back(u128(v));
            return true;
        }
        u64 d = brent_rho_u64(v, std::max(rho_steps, 65536));
        if (d == 0) return false;
        mpz_t a, b;
        mpz_init_set_ui(a, d);
        mpz_init_set_ui(b, v / d);
        bool ok = factor_smooth_rec(a, max_p_bits, rho_steps, false, out_primes) &&
                  factor_smooth_rec(b, max_p_bits, rho_steps, false, out_primes);
        mpz_clear(a); mpz_clear(b);
        return ok;
    }
    if (mpz_probab_prime_p(n, 25) > 0) {
        if (int(bits) > max_p_bits || bits > 120) return false;
        u64 lo = mpz_get_ui(n);
        mpz_t hi_z; mpz_init(hi_z);
        mpz_tdiv_q_2exp(hi_z, n, 64);
        u64 hi = mpz_get_ui(hi_z);
        mpz_clear(hi_z);
        out_primes.push_back((u128(hi) << 64) | u128(lo));
        return true;
    }
    mpz_t d, q;
    mpz_init(d); mpz_init(q);
    bool split = false;
    if (!split) {
        int eff_steps = try_pm1 ? rho_steps : ((bits > 120) ? std::min(rho_steps, 3000) : rho_steps);
        split = brent_rho_mpz(d, n, eff_steps);
    }
    if (!split && try_pm1 && bits > 72 && bits <= 210) {
        split = pollard_pm1_mpz(d, n, 1000);
    }
    if (!split && try_pm1 && max_p_bits >= 30 && bits > 72 && bits <= 210) {
        if (max_p_bits <= 35) split = kf_stage5a::ecm_stage1_mpz(d, n, 1500, 2);
        else if (max_p_bits <= 42) split = kf_stage5a::ecm_stage1_mpz(d, n, 2500, 4);
        else split = kf_stage5a::ecm_stage1_mpz(d, n, 4000, 6);
    }
    if (!split) {
        mpz_clear(d); mpz_clear(q);
        return false;
    }
    mpz_divexact(q, n, d);
    bool ok = factor_smooth_rec(d, max_p_bits, rho_steps, try_pm1, out_primes) &&
              factor_smooth_rec(q, max_p_bits, rho_steps, try_pm1, out_primes);
    mpz_clear(d); mpz_clear(q);
    return ok;
}

static bool factor_smooth_full(const mpz_t n_in, int max_p_bits, int trial_lim, int rho_steps,
                               bool try_pm1, std::vector<std::pair<u128, int>>& out_pe,
                               int max_cof_bits = 0) {
    out_pe.clear();
    if (mpz_sgn(n_in) == 0) return false;
    mpz_t n;
    mpz_init(n);
    mpz_abs(n, n_in);
    // Fast trial division
    for (u32 p : g_small_primes) {
        if (int(p) > trial_lim) break;
        if (mpz_divisible_ui_p(n, p)) {
            int e = 0;
            do { mpz_divexact_ui(n, n, p); ++e; } while (mpz_divisible_ui_p(n, p));
            out_pe.push_back({u128(p), e});
            if (mpz_cmp_ui(n, 1) == 0) { mpz_clear(n); return true; }
        }
    }
    if (max_cof_bits > 0 && int(mpz_sizeinbase(n, 2)) > max_cof_bits) {
        mpz_clear(n);
        return false;
    }
    std::vector<u128> big;
    bool ok = factor_smooth_rec(n, max_p_bits, rho_steps, try_pm1, big);
    mpz_clear(n);
    if (!ok) return false;
    if (!big.empty()) {
        std::sort(big.begin(), big.end());
        for (size_t i = 0; i < big.size(); ) {
            size_t j = i + 1;
            while (j < big.size() && big[j] == big[i]) ++j;
            out_pe.push_back({big[i], int(j - i)});
            i = j;
        }
    }
    return true;
}

// Fast root-finding mod 64-bit prime ell for checking whether an ideal is in FB table
static u64 sqrt_mod64(u64 a, u64 p) {
    a %= p;
    if (a == 0) return 0;
    if (powmod64(a, (p - 1) >> 1, p) != 1) return ~0ULL;
    if ((p & 3ULL) == 3) return powmod64(a, (p + 1) >> 2, p);
    // Tonelli-Shanks
    u64 q = p - 1;
    int s = __builtin_ctzll(q);
    q >>= s;
    u64 z = 2;
    while (powmod64(z, (p - 1) >> 1, p) != p - 1) ++z;
    int m = s;
    u64 c = powmod64(z, q, p);
    u64 t = powmod64(a, q, p);
    u64 r = powmod64(a, (q + 1) >> 1, p);
    while (t != 1) {
        int i = 1;
        u64 tt = mulmod64(t, t, p);
        while (tt != 1) { tt = mulmod64(tt, tt, p); ++i; }
        u64 b = powmod64(c, 1ULL << (m - i - 1), p);
        m = i;
        c = mulmod64(b, b, p);
        t = mulmod64(t, c, p);
        r = mulmod64(r, b, p);
    }
    return r;
}

// Find roots of h(w) = w^3 + w^2 - 2w - 1 == 0 mod p (p % 7 in {1, 6}) via Cantor-Zassenhaus in F_p[x]/(h)
static bool find_h_roots_u64(u64 p, u64 out_w[3]) {
    if (p % 7 != 1 && p % 7 != 6) return false;
    // Poly mod h(x) = x^3 + x^2 - 2x - 1
    struct P3 { u64 c[3]; };
    const u128 p128 = u128(p);
    auto mul3 = [&](P3 a, P3 b) -> P3 {
        u128 t0 = mulmod64(a.c[0], b.c[0], p);
        u128 t1 = (u128(mulmod64(a.c[0], b.c[1], p)) + mulmod64(a.c[1], b.c[0], p)) % p128;
        u128 t2 = (u128(mulmod64(a.c[0], b.c[2], p)) + mulmod64(a.c[1], b.c[1], p) + mulmod64(a.c[2], b.c[0], p)) % p128;
        u128 t3 = (u128(mulmod64(a.c[1], b.c[2], p)) + mulmod64(a.c[2], b.c[1], p)) % p128;
        u128 t4 = mulmod64(a.c[2], b.c[2], p);
        // x^3 = -x^2 + 2x + 1, x^4 = 3x^2 - x - 1
        u64 r0 = u64((t0 + t3 + p128 - t4) % p128);
        u64 r1 = u64((t1 + 2 * t3 + p128 - t4) % p128);
        u64 r2 = u64((t2 + p128 - t3 + 3 * t4) % p128);
        return P3{{r0, r1, r2}};
    };
    auto pow3 = [&](P3 a, u64 e) -> P3 {
        P3 r{{1, 0, 0}};
        while (e) {
            if (e & 1) r = mul3(r, a);
            a = mul3(a, a);
            e >>= 1;
        }
        return r;
    };
    // Poly gcd in F_p[x]
    auto poly_gcd = [&](std::vector<u64> a, std::vector<u64> b) {
        auto trim = [&](std::vector<u64>& v) { while (!v.empty() && v.back() == 0) v.pop_back(); };
        trim(a); trim(b);
        while (!b.empty()) {
            u64 inv = powmod64(b.back(), p - 2, p);
            while (a.size() >= b.size()) {
                size_t d = a.size() - b.size();
                u64 f = mulmod64(a.back(), inv, p);
                for (size_t i = 0; i < b.size(); ++i)
                    a[d + i] = u64((u128(a[d + i]) + p128 - mulmod64(f, b[i], p)) % p128);
                trim(a);
            }
            std::swap(a, b);
        }
        return a;
    };
    std::vector<u64> H = {p - 1, p - 2, 1, 1};
    u64 w0 = ~0ULL;
    for (u64 a = 0; a < 40 && w0 == ~0ULL; ++a) {
        P3 base{{a % p, 1, 0}};
        P3 pw = pow3(base, (p - 1) >> 1);
        pw.c[0] = (pw.c[0] == 0) ? (p - 1) : (pw.c[0] - 1);
        auto g = poly_gcd(H, {pw.c[0], pw.c[1], pw.c[2]});
        if (g.size() == 2) {
            w0 = mulmod64((p - g[0]) % p, powmod64(g[1], p - 2, p), p);
        } else if (g.size() == 3) {
            // H / g is linear: since sum of roots = -1, root = -1 - (-g[1]/g[2]) = g[1]/g[2] - 1
            u64 s = mulmod64(g[1], powmod64(g[2], p - 2, p), p);
            w0 = (s == 0) ? (p - 1) : (s - 1);
        }
    }
    if (w0 == ~0ULL) return false;
    // Other two roots via C_3 automorphism sigma(w) = w^2 - 2!
    u64 w1 = u64((u128(mulmod64(w0, w0, p)) + p128 - 2) % p128);
    u64 w2 = u64((u128(mulmod64(w1, w1, p)) + p128 - 2) % p128);
    out_w[0] = w0; out_w[1] = w1; out_w[2] = w2;
    return true;
}

static inline int bit_length_u128(u128 v) {
    if (v == 0) return 0;
    u64 hi = u64(v >> 64);
    return hi ? (128 - __builtin_clzll(hi)) : (64 - __builtin_clzll(u64(v)));
}

// Check ideal validity & count missing ideals for a candidate (a, b) with factored N_g / N_f.
// Returns -1 if invalid (e.g. non-zero-vlog inert/degree-2 f-side prime), else n_missing.
static inline bool child_allowed_u128(u32 parent_side, u128 parent_q, u32 child_side, u128 child_q) {
    if (parent_q == 0 || child_q == 0) return false;
    if (child_side == parent_side) {
        if (child_q < parent_q) return true;
        // small parents: allow a missing same-side child up to 2 bits larger (depth/visiting caps prevent loops)
        return parent_q < (u128(1) << 34) && child_q < (parent_q << 2);
    }
    int pqb = bit_length_u128(parent_q);
    int cqb = bit_length_u128(child_q);
    if (parent_side == 1) return cqb <= std::max(37, pqb + 3);
    return cqb <= ((pqb <= 35) ? std::min(pqb - 2, 31) : (pqb - 4));
}

static int check_side_ideals(u32 side, const i64 a[3], const i64 b[3],
                             const std::vector<std::pair<u128, int>>& pe,
                             u64& out_max_miss, u32 parent_side, u128 parent_q) {
    int n_miss = 0;
    for (const auto& [p128, exp] : pe) {
        if (p128 > u128(0xFFFFFFFFFFFFFFFFULL)) {
            // > 64-bit prime: check p % 7 (and p % 4 == 1 on f-side to avoid non-free conjugate quadratics)
            u64 p7 = u64(p128 % 7);
            if (p7 != 1 && p7 != 6) continue; // inert in K_3 -> vlog == 0
            if (side == 1 && (u64(p128) & 3ULL) != 1ULL) return -1;
            if (!child_allowed_u128(parent_side, parent_q, side, p128)) return -1;
            ++n_miss;
            out_max_miss = ~0ULL;
            continue;
        }
        u64 p = u64(p128);
        const u128 p_mod = u128(p);
        if (p % 7 != 1 && p % 7 != 6) continue; // inert or ramified (7) in K_3 -> vlog == 0
        if (side == 0) {
            u64 mm = M_PARAM % p;
            if (mm == 0 || powmod64(mm, (p - 1) >> 1, p) != 1) continue; // ramified or degree-2 in K_g -> vlog == 0
            u64 r0 = sqrt_mod64(mm, p);
            u64 r_roots[2] = {r0, p - r0};
            u64 w_roots[3];
            if (!find_h_roots_u64(p, w_roots)) return -1;
            int hits = 0;
            for (int iw = 0; iw < 3; ++iw) {
                u64 wl = w_roots[iw];
                u64 w2 = mulmod64(wl, wl, p);
                auto eval3 = [&](const i64 c[3]) -> u64 {
                    u64 c0 = mod_i64_u64(c[0], p);
                    u64 c1 = mod_i64_u64(c[1], p);
                    u64 c2 = mod_i64_u64(c[2], p);
                    return u64((u128(c0) + mulmod64(c1, wl, p) + mulmod64(c2, w2, p)) % p_mod);
                };
                u64 av = eval3(a), bv = eval3(b);
                for (int ir = 0; ir < 2; ++ir) {
                    if (u64((u128(av) + mulmod64(bv, r_roots[ir], p)) % p_mod) == 0) {
                        ++hits;
                        u64 cw, cz;
                        canon_c6_u64(p, wl, r_roots[ir], cw, cz);
                        if (!fb_has_canonical_u64(0, p, cw, cz)) {
                            if (!child_allowed_u128(parent_side, parent_q, 0, p128)) return -1;
                            ++n_miss;
                            if (p > out_max_miss) out_max_miss = p;
                        }
                    }
                }
            }
            if (hits == 0) return -1;
        } else {
            // f-side: Z^4 - 8 Z^2 + 17 == 0 mod p -> (Z^2 - 4)^2 == -1 mod p
            // Roots exist iff -1 is a QR (p % 4 == 1) and (4 +- sqrt(-1)) is a QR mod p.
            u64 r_roots[4];
            int nr = 0;
            if ((p & 3ULL) == 1) {
                u64 im = sqrt_mod64(p - 1, p);
                for (int s = 0; s < 2; ++s) {
                    u64 c = (s == 0) ? u64((u128(4) + im) % p_mod) : u64((u128(4) + p_mod - im) % p_mod);
                    u64 rt = sqrt_mod64(c, p);
                    if (rt != ~0ULL) {
                        r_roots[nr++] = rt;
                        if (rt != 0) r_roots[nr++] = p - rt;
                    }
                }
            }
            if (nr == 0) {
                // Check if f(Z) factors into (Z^2 - c1)(Z^2 - c2) (both fixed by Z -> -Z => vlog == 0):
                // That happens iff p % 4 == 1 and neither 4 +- i is a square (Z^2 - c is fixed by Z -> -Z),
                // OR f(Z) is irreducible of degree 4 (also fixed by Z -> -Z!).
                // Only reject if p % 4 == 3 and 17 is a square mod p? Wait: if (Z^2 + sZ + t)(Z^2 - sZ + t)
                // then t^2 = 17 and 2t - s^2 = -8 => s^2 = 2t + 8. If that happens, degree-2 ideals are NOT fixed by Z -> -Z!
                // Safe rule: reject any f-side prime with nr == 0 (tiny hit rate loss, 100% mathematically safe!).
                return -1;
            }
            u64 w_roots[3];
            if (!find_h_roots_u64(p, w_roots)) return -1;
            int hits = 0;
            for (int iw = 0; iw < 3; ++iw) {
                u64 wl = w_roots[iw];
                u64 w2 = mulmod64(wl, wl, p);
                auto eval3 = [&](const i64 c[3]) -> u64 {
                    u64 c0 = mod_i64_u64(c[0], p);
                    u64 c1 = mod_i64_u64(c[1], p);
                    u64 c2 = mod_i64_u64(c[2], p);
                    return u64((u128(c0) + mulmod64(c1, wl, p) + mulmod64(c2, w2, p)) % p_mod);
                };
                u64 av = eval3(a), bv = eval3(b);
                for (int ir = 0; ir < nr; ++ir) {
                    if (u64((u128(av) + mulmod64(bv, r_roots[ir], p)) % p_mod) == 0) {
                        ++hits;
                        u64 cw, cz;
                        canon_c6_u64(p, wl, r_roots[ir], cw, cz);
                        if (!fb_has_canonical_u64(1, p, cw, cz)) {
                            if (!child_allowed_u128(parent_side, parent_q, 1, p128)) return -1;
                            ++n_miss;
                            if (p > out_max_miss) out_max_miss = p;
                        }
                    }
                }
            }
            if (hits == 0) return -1;
        }
    }
    return n_miss;
}

static std::string u128_to_str(u128 v) {
    if (v == 0) return "0";
    std::string s;
    while (v > 0) { s.push_back(char('0' + int(v % 10))); v /= 10; }
    std::reverse(s.begin(), s.end());
    return s;
}

// ---------------- Extern "C" API ----------------
extern "C" {

int mnt6_fb_open(const char* path) {
    try {
        init_tables();
        if (g_fb_mm) { munmap((void*)g_fb_mm, g_fb_len); g_fb_mm = nullptr; }
        if (g_fb_fd >= 0) { close(g_fb_fd); g_fb_fd = -1; }
        g_fb_slots = nullptr;
        g_fb_mask = 0;
        g_fb_len = 0;
        if (!path || path[0] == '\0') return -1;
        g_fb_fd = open(path, O_RDONLY);
        if (g_fb_fd < 0) return -1;
        struct stat st{};
        if (fstat(g_fb_fd, &st) != 0 || st.st_size < 4096) { close(g_fb_fd); g_fb_fd = -1; return -2; }
        g_fb_len = size_t(st.st_size);
        void* p = mmap(nullptr, g_fb_len, PROT_READ, MAP_SHARED, g_fb_fd, 0);
        if (p == MAP_FAILED) { close(g_fb_fd); g_fb_fd = -1; g_fb_len = 0; return -3; }
        g_fb_mm = static_cast<const u8*>(p);
        u32 version = 0, n_sm = 0;
        u64 n_known = 0, n_slots = 0, r_lo = 0, r_hi = 0;
        std::memcpy(&version, g_fb_mm + 8, 4);
        std::memcpy(&n_sm, g_fb_mm + 12, 4);
        std::memcpy(&n_known, g_fb_mm + 16, 8);
        std::memcpy(&n_slots, g_fb_mm + 24, 8);
        std::memcpy(&r_lo, g_fb_mm + 48, 8);
        std::memcpy(&r_hi, g_fb_mm + 56, 8);
        const bool bad_hdr = (std::memcmp(g_fb_mm, "MNT6HT01", 8) != 0) ||
                             (version != 1) || (n_sm != 3) ||
                             (r_lo != 0x6e64e13b4e5969b7ULL) ||
                             (r_hi != 0x0e9a93c834234c24ULL) ||
                             (n_slots == 0) || ((n_slots & (n_slots - 1)) != 0) ||
                             (n_known >= n_slots) ||
                             (n_slots > (g_fb_len - 4096) / sizeof(Slot)) ||
                             (g_fb_len != 4096 + size_t(n_slots) * sizeof(Slot));
        if (bad_hdr) {
            munmap(p, g_fb_len);
            g_fb_mm = nullptr;
            close(g_fb_fd);
            g_fb_fd = -1;
            g_fb_len = 0;
            return -4;
        }
        g_fb_mask = n_slots - 1;
        g_fb_slots = reinterpret_cast<const Slot*>(g_fb_mm + 4096);
        return 0;
    } catch (...) {
        return -99;
    }
}

void mnt6_fb_close() {
    if (g_fb_mm) { munmap((void*)g_fb_mm, g_fb_len); g_fb_mm = nullptr; }
    if (g_fb_fd >= 0) { close(g_fb_fd); g_fb_fd = -1; }
    g_fb_slots = nullptr;
    g_fb_mask = 0;
    g_fb_len = 0;
}

void mnt6_fb_add_extra(u32 side, u64 ell, u64 wl, u64 rl) {
    if (ell == 0) return;
    try {
        u64 cw, cz;
        canon_c6_u64(ell, wl, rl, cw, cz);
        std::lock_guard<std::mutex> lk(g_extra_mu);
        g_extra_known.insert(ExtraKey{ell, cw, cz, side});
    } catch (...) {
    }
}

void mnt6_fb_clear_extra() {
    std::lock_guard<std::mutex> lk(g_extra_mu);
    g_extra_known.clear();
}

int mnt6_factor_str(const char* num_str, int max_p_bits, int rho_steps, char* out_buf, int out_len) {
    if (!num_str || !out_buf || out_len <= 0) return -1;
    try {
        init_tables();
        mpz_t n;
        mpz_init(n);
        if (mpz_set_str(n, num_str, 10) != 0) { mpz_clear(n); return -1; }
        std::vector<std::pair<u128, int>> pe;
        bool ok = factor_smooth_full(n, max_p_bits, 65536, rho_steps, true, pe);
        mpz_clear(n);
        if (!ok) return 0;
        std::string s;
        for (size_t i = 0; i < pe.size(); ++i) {
            if (i) s.push_back(' ');
            s += u128_to_str(pe[i].first);
            s.push_back(':');
            s += std::to_string(pe[i].second);
        }
        if (int(s.size()) + 1 > out_len) return -2;
        std::memcpy(out_buf, s.c_str(), s.size() + 1);
        return 1;
    } catch (...) {
        return -99;
    }
}

// Stage 5a parallel torus lattice smoothness search.
// basis_str: 36 space-separated decimal integers B[0][0..5] .. B[5][0..5].
int mnt6_stage5a_search(const char* basis_str, const int H[6], int thresh_g_bits,
                        int max_p_bits, int n_threads, int max_ms,
                        char* out_ab_buf, int out_ab_len,
                        char* out_fac_buf, int out_fac_len) {
    init_tables();
    mpz_t B[6][6];
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) mpz_init(B[i][j]);
    {
        std::istringstream iss(basis_str);
        std::string tok;
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 6; ++j) {
                if (!(iss >> tok) || mpz_set_str(B[i][j], tok.c_str(), 10) != 0) {
                    for (int ii = 0; ii < 6; ++ii)
                        for (int jj = 0; jj < 6; ++jj) mpz_clear(B[ii][jj]);
                    return -1;
                }
            }
    }

    // Project g_sieve_g onto 6D Stage-5a basis B[0..5]
    struct Proj5a { u32 ell; u16 logw; u32 step[6]; };
    std::vector<Proj5a> proj_g;
    if (thresh_g_bits > 0) {
        proj_g.reserve(g_sieve_g.size());
        for (const auto& id : g_sieve_g) {
            u32 ell = id.ell;
            u32 r[6];
            for (int v = 0; v < 6; ++v) {
                u64 b0 = mpz_fdiv_ui(B[v][0], ell);
                u64 b1 = mpz_fdiv_ui(B[v][1], ell);
                u64 b2 = mpz_fdiv_ui(B[v][2], ell);
                u64 b3 = mpz_fdiv_ui(B[v][3], ell);
                u64 b4 = mpz_fdiv_ui(B[v][4], ell);
                u64 b5 = mpz_fdiv_ui(B[v][5], ell);
                u64 av = (b0 + b1 * id.wl + b2 * id.w2) % ell;
                u64 bv = (b3 + b4 * id.wl + b5 * id.w2) % ell;
                r[v] = u32((av + bv * id.rl) % ell);
            }
            if (r[0] == 0) continue;
            u32 inv0 = u32(powmod64(r[0], ell - 2, ell));
            u32 neg_inv0 = (ell - inv0) % ell;
            Proj5a pi{};
            pi.ell = ell; pi.logw = id.logw;
            for (int v = 1; v < 6; ++v) pi.step[v] = u32((u64(r[v]) * neg_inv0) % ell);
            proj_g.push_back(pi);
        }
    }
    const int H0 = H[0];
    const int L0 = 2 * H0 + 1;
    const int thresh_g = thresh_g_bits * 4;

    // Build list of outer (c1..c5) tuples
    struct Outer { int c[5]; };
    std::vector<Outer> outers;
    for (int c5 = 0; c5 <= H[5]; ++c5)
      for (int c4 = -H[4]; c4 <= H[4]; ++c4)
        for (int c3 = -H[3]; c3 <= H[3]; ++c3)
          for (int c2 = -H[2]; c2 <= H[2]; ++c2)
            for (int c1 = -H[1]; c1 <= H[1]; ++c1) {
                // Half-space deduplication (v and -v give same norm)
                int first = 0;
                int arr[5] = {c5, c4, c3, c2, c1};
                for (int k = 0; k < 5; ++k) if (arr[k] != 0) { first = arr[k]; break; }
                if (first < 0) continue;
                outers.push_back(Outer{{c1, c2, c3, c4, c5}});
            }

    if (n_threads < 1) n_threads = 1;
    if (n_threads > 28) n_threads = 28;
    std::atomic<size_t> next_idx{0};
    std::atomic<bool> found{false};
    std::mutex res_mu;
    std::string best_ab, best_fac;
    auto t_start = std::chrono::steady_clock::now();

    auto worker = [&]() {
        MpzTmp W;
        mpz_t base[6];
        for (int j = 0; j < 6; ++j) mpz_init(base[j]);
        std::vector<std::pair<u128, int>> pe;

        while (!found.load(std::memory_order_relaxed)) {
            if (max_ms > 0) {
                auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t_start).count();
                if (dt >= max_ms) break;
            }
            size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= outers.size()) break;
            const auto& o = outers[idx];
            bool all_zero = (o.c[0]==0 && o.c[1]==0 && o.c[2]==0 && o.c[3]==0 && o.c[4]==0);

            for (int j = 0; j < 6; ++j) {
                mpz_set_ui(base[j], 0);
                for (int k = 0; k < 5; ++k) {
                    if (o.c[k] > 0) mpz_addmul_ui(base[j], B[k + 1][j], u64(o.c[k]));
                    else if (o.c[k] < 0) mpz_submul_ui(base[j], B[k + 1][j], u64(-o.c[k]));
                }
            }

            std::vector<u16> sg(L0, 0);
            if (thresh_g > 0) {
                for (const auto& pi : proj_g) {
                    u32 ell = pi.ell;
                    u64 root = 0;
                    for (int k = 0; k < 5; ++k) {
                        i64 ck = o.c[k];
                        if (ck > 0) root += u64(ck) * pi.step[k + 1];
                        else if (ck < 0) root += u64(ell - u32((-ck) % ell)) * pi.step[k + 1];
                    }
                    u32 r0 = u32((root + u64(H0)) % ell);
                    u16 lw = pi.logw;
                    for (int pos = int(r0); pos < L0; pos += int(ell)) sg[pos] += lw;
                }
            }

            int pos_lo = all_zero ? (H0 + 1) : 0;
            for (int pos = pos_lo; pos < L0 && !found.load(std::memory_order_relaxed); ++pos) {
                if (int(sg[pos]) < thresh_g) continue;
                int c0 = pos - H0;
                for (int j = 0; j < 3; ++j) {
                    mpz_set(W.a[j], base[j]);
                    mpz_set(W.b[j], base[j + 3]);
                    if (c0 > 0) {
                        mpz_addmul_ui(W.a[j], B[0][j], u64(c0));
                        mpz_addmul_ui(W.b[j], B[0][j + 3], u64(c0));
                    } else if (c0 < 0) {
                        mpz_submul_ui(W.a[j], B[0][j], u64(-c0));
                        mpz_submul_ui(W.b[j], B[0][j + 3], u64(-c0));
                    }
                }
                if (mpz_sgn(W.b[0]) == 0 && mpz_sgn(W.b[1]) == 0 && mpz_sgn(W.b[2]) == 0) continue;

                eval_ng_mpz(W.ng, W);
                if (mpz_sgn(W.ng) == 0) continue;

                // Trial div up to 65536; only run pm1+rho if cofactor <= 340 bits
                if (!factor_smooth_full(W.ng, max_p_bits, 65536, 25000, true, pe, 420)) continue;

                // Found a max_p_bits-smooth N_g!
                std::lock_guard<std::mutex> lk(res_mu);
                if (!found.load()) {
                    std::string sab, sfac;
                    for (int j = 0; j < 3; ++j) {
                        char* cs = mpz_get_str(nullptr, 10, W.a[j]);
                        if (j) sab.push_back(' ');
                        sab += cs; free(cs);
                    }
                    for (int j = 0; j < 3; ++j) {
                        char* cs = mpz_get_str(nullptr, 10, W.b[j]);
                        sab.push_back(' ');
                        sab += cs; free(cs);
                    }
                    for (size_t i = 0; i < pe.size(); ++i) {
                        if (i) sfac.push_back(' ');
                        sfac += u128_to_str(pe[i].first) + ":" + std::to_string(pe[i].second);
                    }
                    best_ab = std::move(sab);
                    best_fac = std::move(sfac);
                    found.store(true);
                }
            }
        }
        for (int j = 0; j < 6; ++j) mpz_clear(base[j]);
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker);
    for (auto& th : ths) th.join();

    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) mpz_clear(B[i][j]);

    if (!found.load()) return 0;
    if (int(best_ab.size()) + 1 > out_ab_len || int(best_fac.size()) + 1 > out_fac_len) return -2;
    std::memcpy(out_ab_buf, best_ab.c_str(), best_ab.size() + 1);
    std::memcpy(out_fac_buf, best_fac.c_str(), best_fac.size() + 1);
    return 1;
}

// Stage 5b 6D special-q line-sieve + exact GMP smoothness verification.
int mnt6_stage5b_search(u32 q_side, u64 q_lo, u64 q_hi,
                        const i64 basis[36], const int H[6],
                        int thresh_g, int thresh_f,
                        int max_p_g_bits, int max_p_f_bits,
                        int max_missing, int max_cands,
                        int n_threads, int max_ms,
                        i64* out_ab, int* out_n_miss, u64* out_max_miss) {
    if (!basis || !H || !out_ab || !out_n_miss || !out_max_miss) return -1;
    if (q_side > 1 || max_cands <= 0 || (q_lo == 0 && q_hi == 0)) return -1;
    for (int k = 0; k < 6; ++k) {
        if (H[k] < 0 || H[k] > 4096) return -1;
    }
    try {
    init_tables();
    struct ProjIdeal {
        u32 ell;
        u16 logw;
        u32 step[6]; // r_j * (-r_0^{-1}) mod ell for j=1..5; step[0] == 0 means r_0 == 0 (skip)
        u8  has_inv0;
    };
    auto build_proj = [&](const std::vector<SieveIdeal>& src) {
        std::vector<ProjIdeal> dst;
        dst.reserve(src.size());
        for (const auto& id : src) {
            u32 ell = id.ell;
            u32 r[6];
            for (int v = 0; v < 6; ++v) {
                const i64* bv = basis + v * 6;
                auto m32 = [&](i64 x) -> u64 { i64 m = x % i64(ell); return u64(m < 0 ? m + i64(ell) : m); };
                u64 av = (m32(bv[0]) + m32(bv[1]) * id.wl + m32(bv[2]) * id.w2) % ell;
                u64 bvv = (m32(bv[3]) + m32(bv[4]) * id.wl + m32(bv[5]) * id.w2) % ell;
                r[v] = u32((av + bvv * id.rl) % ell);
            }
            if (r[0] == 0) continue; // constant along c0 line (rare, ignore in line sieve)
            u32 inv0 = u32(powmod64(r[0], ell - 2, ell));
            u32 neg_inv0 = (ell - inv0) % ell;
            ProjIdeal pi{};
            pi.ell = ell;
            pi.logw = id.logw;
            pi.has_inv0 = 1;
            pi.step[0] = 0;
            for (int v = 1; v < 6; ++v) pi.step[v] = u32((u64(r[v]) * neg_inv0) % ell);
            dst.push_back(pi);
        }
        return dst;
    };
    auto proj_g = build_proj(g_sieve_g);
    auto proj_f = build_proj(g_sieve_f);

    struct Outer4 { int c[4]; }; // c2, c3, c4, c5
    std::vector<Outer4> outers;
    for (int c5 = 0; c5 <= H[5]; ++c5)
      for (int c4 = -H[4]; c4 <= H[4]; ++c4)
        for (int c3 = -H[3]; c3 <= H[3]; ++c3)
          for (int c2 = -H[2]; c2 <= H[2]; ++c2) {
              int first = 0;
              int arr[4] = {c5, c4, c3, c2};
              for (int k = 0; k < 4; ++k) if (arr[k] != 0) { first = arr[k]; break; }
              if (first < 0) continue;
              outers.push_back(Outer4{{c2, c3, c4, c5}});
          }
    std::sort(outers.begin(), outers.end(), [](const Outer4& a, const Outer4& b) {
        int da = a.c[0]*a.c[0] + a.c[1]*a.c[1] + 2*a.c[2]*a.c[2] + 3*a.c[3]*a.c[3];
        int db = b.c[0]*b.c[0] + b.c[1]*b.c[1] + 2*b.c[2]*b.c[2] + 3*b.c[3]*b.c[3];
        return da < db;
    });

    if (n_threads < 1) n_threads = 1;
    if (n_threads > 28) n_threads = 28;
    const int H0 = H[0];
    const int L0 = 2 * H0 + 1;

    struct Cand {
        i64 ab[6];
        int n_miss;
        u64 max_miss;
    };
    std::vector<Cand> cands;
    std::mutex cands_mu;
    std::atomic<size_t> next_idx{0};
    std::atomic<bool> stop_flag{false};
    std::atomic<u64> cnt_pts{0}, cnt_surv{0}, cnt_qdiv{0}, cnt_nf{0}, cnt_mf{0}, cnt_ng{0}, cnt_mg{0};
    auto t_start = std::chrono::steady_clock::now();

#ifdef USE_CUDA
    {
        const int H1 = H[1];
        const int L1 = 2 * H1 + 1;
        const int SLICE = L1 * L0;
        const int pad = H[1] + H[2] + H[3] + H[4] + H[5] + 2;
        if (!std::getenv("MNT6_NO_CUDA") && mnt6_cuda_available() && SLICE <= 12288 && pad <= 512) {
            std::vector<ProjIdealGPU> pg_gpu;
            pg_gpu.reserve(proj_g.size());
            for (const auto& pi : proj_g) {
                ProjIdealGPU g{};
                g.ell = pi.ell;
                g.magic = u32((1ULL << 32) / u64(pi.ell));
                g.logw = u32(pi.logw);
                g.st1 = pi.step[1];
                g.st2 = pi.step[2];
                g.st3 = pi.step[3];
                g.st4 = pi.step[4];
                g.st5 = pi.step[5];
                pg_gpu.push_back(g);
            }
            std::vector<ProjIdealGPU> pf_gpu;
            pf_gpu.reserve(proj_f.size());
            for (const auto& pi : proj_f) {
                ProjIdealGPU f{};
                f.ell = pi.ell;
                f.magic = u32((1ULL << 32) / u64(pi.ell));
                f.logw = u32(pi.logw) << 16;
                f.st1 = pi.step[1];
                f.st2 = pi.step[2];
                f.st3 = pi.step[3];
                f.st4 = pi.step[4];
                f.st5 = pi.step[5];
                pf_gpu.push_back(f);
            }
            std::vector<Outer4GPU> outers_gpu;
            outers_gpu.reserve(outers.size());
            for (const auto& o : outers) {
                outers_gpu.push_back(Outer4GPU{i16(o.c[0]), i16(o.c[1]), i16(o.c[2]), i16(o.c[3])});
            }

            constexpr int MAX_SURV = 4000000;
            static std::mutex s_surv_mu;
            static std::vector<Surv6DGPU> s_raw_survs;
            static std::vector<Surv6DGPU> s_sorted_survs;
            std::lock_guard<std::mutex> surv_lk(s_surv_mu);
            if ((int)s_raw_survs.size() < MAX_SURV) s_raw_survs.resize(MAX_SURV);

            const u32 tg4 = u32(std::max(0, thresh_g) * 4);
            const u32 tf4 = u32(std::max(0, thresh_f) * 4);
            const char* env_s2 = std::getenv("MNT6_GPU_STAGE2");
            const bool use_gpu_s2 = !(env_s2 && env_s2[0] == '0');
            u32 raw_total = 0, gpu_nf_pass = 0, gpu_ng_pass = 0;
            auto t_gpu0 = std::chrono::steady_clock::now();

            if (use_gpu_s2) {
                constexpr int MAX_GPU_FINAL = 1048576;
                int n_final = mnt6_cuda_stage5b_sieve_and_filter(
                    pg_gpu.data(), (int)pg_gpu.size(),
                    pf_gpu.data(), (int)pf_gpu.size(),
                    outers_gpu.data(), (int)outers_gpu.size(),
                    H0, H1, pad, tg4, tf4,
                    basis, q_lo, q_hi, q_side,
                    max_p_g_bits, max_p_f_bits,
                    s_raw_survs.data(), MAX_GPU_FINAL,
                    &raw_total, &gpu_nf_pass, &gpu_ng_pass);
                auto t_gpu1 = std::chrono::steady_clock::now();
                const long long gpu_elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_gpu1 - t_start).count();
                const long long verify_budget_ms = (max_ms > 0) ? std::max<long long>(0, static_cast<long long>(max_ms) - gpu_elapsed_ms) : 0;
                if (max_ms > 0 && verify_budget_ms == 0) return 0;
                if (n_final >= 0) {
                    std::atomic<int> next_f{0};
                    std::atomic<u64> cnt_checked{0};
                    auto verify_worker = [&]() {
                        MpzTmp W;
                        mpz_set_ui(W.qm, q_hi);
                        mpz_mul_2exp(W.qm, W.qm, 64);
                        mpz_add_ui(W.qm, W.qm, q_lo);
                        std::vector<std::pair<u128, int>> pe_g, pe_f;
                        const u128 q128 = (u128(q_hi) << 64) | u128(q_lo);
                        while (!stop_flag.load(std::memory_order_relaxed)) {
                            int idx = next_f.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= n_final) break;
                            if (verify_budget_ms > 0 && idx > 0 && (idx & 31) == 0) {
                                auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - t_gpu1).count();
                                if (dt >= verify_budget_ms) { stop_flag.store(true); break; }
                            }
                            cnt_checked.fetch_add(1, std::memory_order_relaxed);
                            const Surv6DGPU& sv = s_raw_survs[idx];
                            i64 ab[6];
                            for (int j = 0; j < 6; ++j) {
                                ab[j] = i64(sv.c0) * basis[j]
                                      + i64(sv.c1) * basis[6 + j]
                                      + i64(sv.c2) * basis[12 + j]
                                      + i64(sv.c3) * basis[18 + j]
                                      + i64(sv.c4) * basis[24 + j]
                                      + i64(sv.c5) * basis[30 + j];
                            }
                            if (ab[3] == 0 && ab[4] == 0 && ab[5] == 0) continue;
                            if (ab[0] == 0 && ab[1] == 0 && ab[2] == 0) continue;
                            {
                                u64 g = 0;
                                for (int j = 0; j < 6; ++j) g = std::gcd(g, u64_abs(ab[j]));
                                if (g > 1) continue;
                            }
                            for (int j = 0; j < 3; ++j) {
                                mpz_set_si(W.a[j], ab[j]);
                                mpz_set_si(W.b[j], ab[j + 3]);
                            }
                            eval_ng_mpz(W.ng, W);
                            if (mpz_sgn(W.ng) == 0) continue;
                            if (q_side == 0) {
                                if (!mpz_divisible_p(W.ng, W.qm)) continue;
                                mpz_divexact(W.ng, W.ng, W.qm);
                            }
                            eval_nf_from_sq_mpz(W.nf, W);
                            if (mpz_sgn(W.nf) == 0) continue;
                            if (q_side == 1) {
                                if (!mpz_divisible_p(W.nf, W.qm)) continue;
                                mpz_divexact(W.nf, W.nf, W.qm);
                            }
                            cnt_qdiv.fetch_add(1, std::memory_order_relaxed);
                            if (!factor_smooth_full(W.nf, max_p_f_bits, 2048, 1000, false, pe_f, 185)) continue;
                            cnt_nf.fetch_add(1, std::memory_order_relaxed);
                            u64 max_m = 0;
                            int mf = check_side_ideals(1, ab, ab + 3, pe_f, max_m, q_side, q128);
                            if (mf < 0 || mf > max_missing) continue;
                            cnt_mf.fetch_add(1, std::memory_order_relaxed);

                            int ng_rho = (max_p_g_bits <= 36) ? 16000 : 24000;
                            if (!factor_smooth_full(W.ng, max_p_g_bits, 8192, ng_rho, true, pe_g, 280)) continue;
                            cnt_ng.fetch_add(1, std::memory_order_relaxed);
                            int mg = check_side_ideals(0, ab, ab + 3, pe_g, max_m, q_side, q128);
                            if (mg < 0 || mf + mg > max_missing) continue;
                            cnt_mg.fetch_add(1, std::memory_order_relaxed);

                            Cand cd{};
                            std::memcpy(cd.ab, ab, 6 * sizeof(i64));
                            cd.n_miss = mf + mg;
                            cd.max_miss = max_m;

                            std::lock_guard<std::mutex> lk(cands_mu);
                            bool dup = false;
                            if (cd.max_miss != 0 && cd.max_miss != ~0ULL) {
                                for (const auto& ex : cands) {
                                    if (ex.max_miss == cd.max_miss && ex.n_miss == cd.n_miss) { dup = true; break; }
                                }
                            }
                            if (!dup) {
                                cands.push_back(cd);
                                if (cd.n_miss == 0 || int(cands.size()) >= max_cands) {
                                    stop_flag.store(true);
                                }
                            }
                        }
                    };
                    int nt_v = std::min(n_threads, std::max(1, n_final));
                    std::vector<std::thread> ths;
                    for (int t = 0; t < nt_v; ++t) ths.emplace_back(verify_worker);
                    for (auto& th : ths) th.join();

                    auto t_post1 = std::chrono::steady_clock::now();
                    if (std::getenv("MNT6_DEBUG")) {
                        double gpu_ms = std::chrono::duration<double, std::milli>(t_gpu1 - t_gpu0).count();
                        double post_ms = std::chrono::duration<double, std::milli>(t_post1 - t_gpu1).count();
                        std::fprintf(stderr,
                            "[5b GPU-S2 funnel] gpu_s1+s2=%.1fms cpu_ver=%.1fms raw_surv=%u gpu_nf=%u gpu_ng=%u cpu_chk=%llu nf_sm=%llu mf_ok=%llu ng_sm=%llu mg_ok=%llu\n",
                            gpu_ms, post_ms, raw_total, gpu_nf_pass, gpu_ng_pass,
                            (unsigned long long)cnt_checked.load(),
                            (unsigned long long)cnt_nf.load(),
                            (unsigned long long)cnt_mf.load(),
                            (unsigned long long)cnt_ng.load(),
                            (unsigned long long)cnt_mg.load());
                    }

                    std::sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) {
                        if (x.n_miss != y.n_miss) return x.n_miss < y.n_miss;
                        return x.max_miss < y.max_miss;
                    });
                    int n_ret = std::min<int>(int(cands.size()), max_cands);
                    for (int i = 0; i < n_ret; ++i) {
                        std::memcpy(out_ab + i * 6, cands[i].ab, 6 * sizeof(i64));
                        out_n_miss[i] = cands[i].n_miss;
                        out_max_miss[i] = cands[i].max_miss;
                    }
                    return n_ret;
                }
            }

            int n_surv = mnt6_cuda_stage5b_sieve(
                pg_gpu.data(), (int)pg_gpu.size(),
                pf_gpu.data(), (int)pf_gpu.size(),
                outers_gpu.data(), (int)outers_gpu.size(),
                H0, H1, pad, tg4, tf4,
                s_raw_survs.data(), MAX_SURV, &raw_total);
            auto t_gpu1 = std::chrono::steady_clock::now();

            if (n_surv >= 0) {
                // Stage 1 (parallel, ~30-60ms): evaluate exact norms & cofactor bit lengths for ALL GPU survivors,
                // rank by exact Dickman-weighted cofactor ratio (cof_g/max_p_g + 0.75*cof_f/max_p_f) ascending!
                struct RankedSurv {
                    i64 ab[6];
                    u16 prio;
                    u16 cof_g;
                };
                std::vector<std::vector<RankedSurv>> tl_ranked(n_threads);
                std::atomic<int> next_s1{0};
                std::atomic<u64> cnt_checked{0};
                const int cof_g_lim = max_p_g_bits * 5 + 32;
                const int cof_f_lim = max_p_f_bits * 5 + 32;

                auto stage1_worker = [&](int tid) {
                    MpzTmp W;
                    mpz_set_ui(W.qm, q_hi);
                    mpz_mul_2exp(W.qm, W.qm, 64);
                    mpz_add_ui(W.qm, W.qm, q_lo);
                    auto& out = tl_ranked[tid];
                    out.reserve(std::min(n_surv / n_threads + 256, 65536));
                    constexpr int CHUNK = 256;
                    while (true) {
                        int a0 = next_s1.fetch_add(CHUNK, std::memory_order_relaxed);
                        if (a0 >= n_surv) break;
                        int a1 = std::min(a0 + CHUNK, n_surv);
                        for (int idx = a0; idx < a1; ++idx) {
                            const Surv6DGPU& sv = s_raw_survs[idx];
                            i64 ab[6];
                            for (int j = 0; j < 6; ++j) {
                                ab[j] = i64(sv.c0) * basis[j]
                                      + i64(sv.c1) * basis[6 + j]
                                      + i64(sv.c2) * basis[12 + j]
                                      + i64(sv.c3) * basis[18 + j]
                                      + i64(sv.c4) * basis[24 + j]
                                      + i64(sv.c5) * basis[30 + j];
                            }
                            if (ab[3] == 0 && ab[4] == 0 && ab[5] == 0) continue;
                            if (ab[0] == 0 && ab[1] == 0 && ab[2] == 0) continue;
                            {
                                u64 g = 0;
                                for (int j = 0; j < 6; ++j) g = std::gcd(g, u64_abs(ab[j]));
                                if (g > 1) continue;
                            }
                            for (int j = 0; j < 3; ++j) {
                                mpz_set_si(W.a[j], ab[j]);
                                mpz_set_si(W.b[j], ab[j + 3]);
                            }
                            eval_ng_mpz(W.ng, W);
                            if (mpz_sgn(W.ng) == 0) continue;
                            if (q_side == 0) {
                                if (!mpz_divisible_p(W.ng, W.qm)) continue;
                                mpz_divexact(W.ng, W.ng, W.qm);
                            }
                            int bg = int(mpz_sizeinbase(W.ng, 2));
                            int cg = bg - int(sv.sg >> 2);
                            if (cg < 0) cg = 0;
                            if (cg > cof_g_lim) continue;

                            eval_nf_from_sq_mpz(W.nf, W);
                            if (mpz_sgn(W.nf) == 0) continue;
                            if (q_side == 1) {
                                if (!mpz_divisible_p(W.nf, W.qm)) continue;
                                mpz_divexact(W.nf, W.nf, W.qm);
                            }
                            int bf = int(mpz_sizeinbase(W.nf, 2));
                            int cf = bf - int(sv.sf >> 2);
                            if (cf < 0) cf = 0;
                            if (cf > cof_f_lim) continue;

                            // Exact Dickman-weighted priority (lower = exponentially smoother!)
                            int pr = (cg * 192) / std::max(1, max_p_g_bits)
                                   + (cf * 64) / std::max(1, max_p_f_bits);
                            if (pr > 65535) pr = 65535;
                            RankedSurv rs;
                            std::memcpy(rs.ab, ab, sizeof(ab));
                            rs.prio = u16(pr);
                            rs.cof_g = u16(cg);
                            out.push_back(rs);
                        }
                    }
                };
                {
                    std::vector<std::thread> ths1;
                    for (int t = 0; t < n_threads; ++t) ths1.emplace_back(stage1_worker, t);
                    for (auto& th : ths1) th.join();
                }

                size_t total_ranked = 0;
                for (const auto& v : tl_ranked) total_ranked += v.size();
                std::vector<RankedSurv> ranked;
                ranked.reserve(total_ranked);
                for (auto& v : tl_ranked) {
                    ranked.insert(ranked.end(), v.begin(), v.end());
                    v.clear();
                }
                // Keep & sort top 120,000 best-cofactor survivors ascending by prio!
                const size_t keep_n = std::min<size_t>(ranked.size(), 450000);
                if (keep_n < ranked.size()) {
                    std::nth_element(ranked.begin(), ranked.begin() + keep_n, ranked.end(),
                        [](const RankedSurv& a, const RankedSurv& b) { return a.prio < b.prio; });
                    ranked.resize(keep_n);
                }
                std::sort(ranked.begin(), ranked.end(),
                    [](const RankedSurv& a, const RankedSurv& b) { return a.prio < b.prio; });

                // Stage 2 (parallel): factor best-cofactor survivors first!
                std::atomic<size_t> next_sv{0};
                auto gpu_worker = [&]() {
                    MpzTmp W;
                    mpz_set_ui(W.qm, q_hi);
                    mpz_mul_2exp(W.qm, W.qm, 64);
                    mpz_add_ui(W.qm, W.qm, q_lo);
                    std::vector<std::pair<u128, int>> pe_g, pe_f;
                    const u128 q128 = (u128(q_hi) << 64) | u128(q_lo);
                    constexpr size_t CHUNK = 32;

                    while (!stop_flag.load(std::memory_order_relaxed)) {
                        if (max_ms > 0) {
                            auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t_start).count();
                            if (dt >= max_ms) break;
                        }
                        size_t i0 = next_sv.fetch_add(CHUNK, std::memory_order_relaxed);
                        if (i0 >= ranked.size()) break;
                        size_t i1 = std::min(i0 + CHUNK, ranked.size());
                        for (size_t idx = i0; idx < i1; ++idx) {
                            if (stop_flag.load(std::memory_order_relaxed)) break;
                            cnt_checked.fetch_add(1, std::memory_order_relaxed);
                            const i64* ab = ranked[idx].ab;
                            for (int j = 0; j < 3; ++j) {
                                mpz_set_si(W.a[j], ab[j]);
                                mpz_set_si(W.b[j], ab[j + 3]);
                            }
                            eval_ng_mpz(W.ng, W);
                            eval_nf_from_sq_mpz(W.nf, W);
                            if (q_side == 1) mpz_divexact(W.nf, W.nf, W.qm);

                            cnt_qdiv.fetch_add(1, std::memory_order_relaxed);
                            if (!factor_smooth_full(W.nf, max_p_f_bits, 2048, 1000, false, pe_f, 185)) continue;
                            cnt_nf.fetch_add(1, std::memory_order_relaxed);
                            u64 max_m = 0;
                            int mf = check_side_ideals(1, ab, ab + 3, pe_f, max_m, q_side, q128);
                            if (mf < 0 || mf > max_missing) continue;
                            cnt_mf.fetch_add(1, std::memory_order_relaxed);

                            if (q_side == 0) mpz_divexact(W.ng, W.ng, W.qm);
                            int ng_rho = (max_p_g_bits <= 36) ? 16000 : 24000;
                            if (!factor_smooth_full(W.ng, max_p_g_bits, 8192, ng_rho, true, pe_g, 280)) continue;
                            cnt_ng.fetch_add(1, std::memory_order_relaxed);
                            int mg = check_side_ideals(0, ab, ab + 3, pe_g, max_m, q_side, q128);
                            if (mg < 0 || mf + mg > max_missing) continue;
                            cnt_mg.fetch_add(1, std::memory_order_relaxed);

                            Cand cd{};
                            std::memcpy(cd.ab, ab, 6 * sizeof(i64));
                            cd.n_miss = mf + mg;
                            cd.max_miss = max_m;

                            std::lock_guard<std::mutex> lk(cands_mu);
                            bool dup = false;
                            if (cd.max_miss != 0 && cd.max_miss != ~0ULL) {
                                for (const auto& ex : cands) {
                                    if (ex.max_miss == cd.max_miss && ex.n_miss == cd.n_miss) { dup = true; break; }
                                }
                            }
                            if (!dup) {
                                cands.push_back(cd);
                                if (cd.n_miss == 0 || int(cands.size()) >= max_cands) {
                                    stop_flag.store(true);
                                }
                            }
                        }
                    }
                };

                std::vector<std::thread> ths;
                for (int t = 0; t < n_threads; ++t) ths.emplace_back(gpu_worker);
                for (auto& th : ths) th.join();

                auto t_post1 = std::chrono::steady_clock::now();
                if (std::getenv("MNT6_DEBUG")) {
                    double gpu_ms = std::chrono::duration<double, std::milli>(t_gpu1 - t_gpu0).count();
                    double post_ms = std::chrono::duration<double, std::milli>(t_post1 - t_gpu1).count();
                    std::fprintf(stderr,
                        "[5b GPU funnel] gpu=%.1fms post=%.1fms raw_surv=%u checked=%llu qdiv=%llu nf_sm=%llu mf_ok=%llu ng_sm=%llu mg_ok=%llu (proj_g=%zu proj_f=%zu)\n",
                        gpu_ms, post_ms, raw_total, (unsigned long long)cnt_checked.load(),
                        (unsigned long long)cnt_qdiv.load(), (unsigned long long)cnt_nf.load(),
                        (unsigned long long)cnt_mf.load(), (unsigned long long)cnt_ng.load(),
                        (unsigned long long)cnt_mg.load(), proj_g.size(), proj_f.size());
                }

                std::sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) {
                    if (x.n_miss != y.n_miss) return x.n_miss < y.n_miss;
                    return x.max_miss < y.max_miss;
                });
                int n_ret = std::min<int>(int(cands.size()), max_cands);
                for (int i = 0; i < n_ret; ++i) {
                    std::memcpy(out_ab + i * 6, cands[i].ab, 6 * sizeof(i64));
                    out_n_miss[i] = cands[i].n_miss;
                    out_max_miss[i] = cands[i].max_miss;
                }
                return n_ret;
            }
        }
    }
#endif

    auto worker = [&]() {
        MpzTmp W;
        // Build q_mpz = (q_hi << 64) | q_lo
        mpz_set_ui(W.qm, q_hi);
        mpz_mul_2exp(W.qm, W.qm, 64);
        mpz_add_ui(W.qm, W.qm, q_lo);

        const int H1 = H[1];
        const int L1 = 2 * H1 + 1;
        const int SLICE = L1 * L0;
        std::vector<u16> sg(SLICE), sf(SLICE);
        std::vector<std::pair<u128, int>> pe_g, pe_f;
        const int tg4 = thresh_g * 4, tf4 = thresh_f * 4;

        while (!stop_flag.load(std::memory_order_relaxed)) {
            if (max_ms > 0) {
                auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t_start).count();
                if (dt >= max_ms) break;
            }
            size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= outers.size()) break;
            const auto& o = outers[idx];
            bool o4_zero = (o.c[0]==0 && o.c[1]==0 && o.c[2]==0 && o.c[3]==0);

            std::memset(sg.data(), 0, SLICE * sizeof(u16));
            if (tf4 > 0) std::memset(sf.data(), 0, SLICE * sizeof(u16));

            if (tg4 > 0) {
                for (const auto& pi : proj_g) {
                    u32 ell = pi.ell;
                    u64 root = u64(H0);
                    for (int k = 0; k < 4; ++k) {
                        i64 ck = o.c[k];
                        if (ck > 0) root += u64(ck) * pi.step[k + 2];
                        else if (ck < 0) root += u64(ell - u32((-ck) % ell)) * pi.step[k + 2];
                    }
                    // Start at c1 = -H1
                    u64 neg_h1 = (ell - u32(H1 % int(ell))) % ell;
                    u32 r0 = u32((root + neg_h1 * pi.step[1]) % ell);
                    u32 st1 = pi.step[1];
                    u16 lw = pi.logw;
                    u16* row = sg.data();
                    for (int i1 = 0; i1 < L1; ++i1, row += L0) {
                        for (int pos = int(r0); pos < L0; pos += int(ell)) row[pos] += lw;
                        r0 += st1;
                        if (r0 >= ell) r0 -= ell;
                    }
                }
            }
            if (tf4 > 0) {
                for (const auto& pi : proj_f) {
                    u32 ell = pi.ell;
                    u64 root = u64(H0);
                    for (int k = 0; k < 4; ++k) {
                        i64 ck = o.c[k];
                        if (ck > 0) root += u64(ck) * pi.step[k + 2];
                        else if (ck < 0) root += u64(ell - u32((-ck) % ell)) * pi.step[k + 2];
                    }
                    u64 neg_h1 = (ell - u32(H1 % int(ell))) % ell;
                    u32 r0 = u32((root + neg_h1 * pi.step[1]) % ell);
                    u32 st1 = pi.step[1];
                    u16 lw = pi.logw;
                    u16* row = sf.data();
                    for (int i1 = 0; i1 < L1; ++i1, row += L0) {
                        for (int pos = int(r0); pos < L0; pos += int(ell)) row[pos] += lw;
                        r0 += st1;
                        if (r0 >= ell) r0 -= ell;
                    }
                }
            }

            i64 base4[6] = {0,0,0,0,0,0};
            for (int k = 0; k < 4; ++k) {
                if (o.c[k] == 0) continue;
                const i64* bv = basis + (k + 2) * 6;
                for (int j = 0; j < 6; ++j) base4[j] += i64(o.c[k]) * bv[j];
            }

            int i1_lo = o4_zero ? H1 : 0;
            for (int i1 = i1_lo; i1 < L1 && !stop_flag.load(std::memory_order_relaxed); ++i1) {
                int c1 = i1 - H1;
                i64 base_ab[6];
                for (int j = 0; j < 6; ++j) base_ab[j] = base4[j] + i64(c1) * basis[6 + j];
                const u16* row_g = sg.data() + i1 * L0;
                const u16* row_f = sf.data() + i1 * L0;
                int pos_lo = (o4_zero && c1 == 0) ? (H0 + 1) : 0;
                cnt_pts.fetch_add(u64(L0 - pos_lo), std::memory_order_relaxed);
                for (int pos = pos_lo; pos < L0; ++pos) {
                    if (int(row_g[pos]) < tg4 || (tf4 > 0 && int(row_f[pos]) < tf4)) continue;
                    cnt_surv.fetch_add(1, std::memory_order_relaxed);
                    if (stop_flag.load(std::memory_order_relaxed)) break;
                    int c0 = pos - H0;
                    i64 ab[6];
                    for (int j = 0; j < 6; ++j) ab[j] = base_ab[j] + i64(c0) * basis[j];
                if (ab[3] == 0 && ab[4] == 0 && ab[5] == 0) continue;
                if (ab[0] == 0 && ab[1] == 0 && ab[2] == 0) continue;
                {
                    u64 g = 0;
                    for (int j = 0; j < 6; ++j) g = std::gcd(g, u64_abs(ab[j]));
                    if (g > 1) continue;
                }

                for (int j = 0; j < 3; ++j) {
                    mpz_set_si(W.a[j], ab[j]);
                    mpz_set_si(W.b[j], ab[j + 3]);
                }
                eval_ng_mpz(W.ng, W);
                if (mpz_sgn(W.ng) == 0) continue;
                if (q_side == 0) {
                    if (!mpz_divisible_p(W.ng, W.qm)) continue;
                    mpz_divexact(W.ng, W.ng, W.qm);
                }
                // Check cheaper side first: f-side is usually smaller!
                eval_nf_from_sq_mpz(W.nf, W);
                if (mpz_sgn(W.nf) == 0) continue;
                if (q_side == 1) {
                    if (!mpz_divisible_p(W.nf, W.qm)) continue;
                    mpz_divexact(W.nf, W.nf, W.qm);
                }

                cnt_qdiv.fetch_add(1, std::memory_order_relaxed);
                if (!factor_smooth_full(W.nf, max_p_f_bits, 4096, 2000, false, pe_f, 185)) continue;
                cnt_nf.fetch_add(1, std::memory_order_relaxed);
                u64 max_m = 0;
                const u128 q128 = (u128(q_hi) << 64) | u128(q_lo);
                int mf = check_side_ideals(1, ab, ab + 3, pe_f, max_m, q_side, q128);
                if (mf < 0 || mf > max_missing) continue;
                cnt_mf.fetch_add(1, std::memory_order_relaxed);

                if (!factor_smooth_full(W.ng, max_p_g_bits, 65536, 24000, true, pe_g, 280)) continue;
                cnt_ng.fetch_add(1, std::memory_order_relaxed);
                int mg = check_side_ideals(0, ab, ab + 3, pe_g, max_m, q_side, q128);
                if (mg < 0 || mf + mg > max_missing) continue;
                cnt_mg.fetch_add(1, std::memory_order_relaxed);

                Cand cd{};
                std::memcpy(cd.ab, ab, sizeof(ab));
                cd.n_miss = mf + mg;
                cd.max_miss = max_m;

                std::lock_guard<std::mutex> lk(cands_mu);
                bool dup = false;
                if (cd.max_miss != 0 && cd.max_miss != ~0ULL) {
                    for (const auto& ex : cands) {
                        if (ex.max_miss == cd.max_miss && ex.n_miss == cd.n_miss) { dup = true; break; }
                    }
                }
                if (!dup) {
                    cands.push_back(cd);
                    if (cd.n_miss == 0 || int(cands.size()) >= max_cands) {
                        stop_flag.store(true);
                    }
                }
                }
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker);
    for (auto& th : ths) th.join();

    if (std::getenv("MNT6_DEBUG")) {
        std::fprintf(stderr, "[5b funnel] pts=%llu surv=%llu qdiv=%llu nf_sm=%llu mf_ok=%llu ng_sm=%llu mg_ok=%llu (proj_g=%zu proj_f=%zu)\n",
            (unsigned long long)cnt_pts.load(), (unsigned long long)cnt_surv.load(),
            (unsigned long long)cnt_qdiv.load(), (unsigned long long)cnt_nf.load(),
            (unsigned long long)cnt_mf.load(), (unsigned long long)cnt_ng.load(),
            (unsigned long long)cnt_mg.load(), proj_g.size(), proj_f.size());
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) {
        if (x.n_miss != y.n_miss) return x.n_miss < y.n_miss;
        return x.max_miss < y.max_miss;
    });
    int n_ret = std::min<int>(int(cands.size()), max_cands);
    for (int i = 0; i < n_ret; ++i) {
        std::memcpy(out_ab + i * 6, cands[i].ab, 6 * sizeof(i64));
        out_n_miss[i] = cands[i].n_miss;
        out_max_miss[i] = cands[i].max_miss;
    }
    return n_ret;
    } catch (...) {
        return -99;
    }
}

} // extern "C"

// ---------------- Stage 5a K_f (deg-3, ~385-bit norm) + Montgomery ECM + Fast 12D LLL ----------------
namespace kf_stage5a {

// Montgomery curve ECM (Stage 1, B1) in GMP mpz_t — peels 40-65 bit prime factors in ~1-3 ms!
struct MPoint { mpz_t X, Z; MPoint() { mpz_init(X); mpz_init(Z); } ~MPoint() { mpz_clear(X); mpz_clear(Z); } };

static void xdbl(MPoint& R, const MPoint& P, const mpz_t A24, const mpz_t n,
                 mpz_t t1, mpz_t t2, mpz_t t3, mpz_t t4) {
    mpz_add(t1, P.X, P.Z); mpz_mul(t1, t1, t1); mpz_mod(t1, t1, n); // (X+Z)^2
    mpz_sub(t2, P.X, P.Z); mpz_mul(t2, t2, t2); mpz_mod(t2, t2, n); // (X-Z)^2
    mpz_sub(t3, t1, t2); if (mpz_sgn(t3) < 0) mpz_add(t3, t3, n);   // 4XZ
    mpz_mul(R.X, t1, t2); mpz_mod(R.X, R.X, n);
    mpz_mul(t4, A24, t3); mpz_add(t4, t4, t2); mpz_mod(t4, t4, n);
    mpz_mul(R.Z, t3, t4); mpz_mod(R.Z, R.Z, n);
}

static void xadd(MPoint& R, const MPoint& P, const MPoint& Q, const MPoint& D, const mpz_t n,
                 mpz_t t1, mpz_t t2, mpz_t t3, mpz_t t4) {
    mpz_add(t1, P.X, P.Z);
    mpz_sub(t2, Q.X, Q.Z);
    mpz_mul(t3, t1, t2); mpz_mod(t3, t3, n); // (Xp+Zp)(Xq-Zq)
    mpz_sub(t1, P.X, P.Z);
    mpz_add(t2, Q.X, Q.Z);
    mpz_mul(t4, t1, t2); mpz_mod(t4, t4, n); // (Xp-Zp)(Xq+Zq)
    mpz_add(t1, t3, t4); mpz_mul(t1, t1, t1); mpz_mod(t1, t1, n);
    mpz_sub(t2, t3, t4); mpz_mul(t2, t2, t2); mpz_mod(t2, t2, n);
    mpz_mul(R.X, D.Z, t1); mpz_mod(R.X, R.X, n);
    mpz_mul(R.Z, D.X, t2); mpz_mod(R.Z, R.Z, n);
}

static void mont_ladder(MPoint& P, u64 k, const mpz_t A24, const mpz_t n,
                        MPoint& R0, MPoint& R1, MPoint& T,
                        mpz_t t1, mpz_t t2, mpz_t t3, mpz_t t4) {
    if (k <= 1) return;
    mpz_set(R0.X, P.X); mpz_set(R0.Z, P.Z);
    xdbl(R1, P, A24, n, t1, t2, t3, t4);
    int top = 63 - __builtin_clzll(k);
    for (int bit = top - 1; bit >= 0; --bit) {
        if ((k >> bit) & 1ULL) {
            xadd(T, R0, R1, P, n, t1, t2, t3, t4);
            xdbl(R1, R1, A24, n, t1, t2, t3, t4);
            mpz_swap(R0.X, T.X); mpz_swap(R0.Z, T.Z);
        } else {
            xadd(T, R0, R1, P, n, t1, t2, t3, t4);
            xdbl(R0, R0, A24, n, t1, t2, t3, t4);
            mpz_swap(R1.X, T.X); mpz_swap(R1.Z, T.Z);
        }
    }
    mpz_swap(P.X, R0.X); mpz_swap(P.Z, R0.Z);
}

bool ecm_stage1_mpz(mpz_t out, const mpz_t n, u32 B1, int n_curves) {
    mpz_t sig, u, v, A24, num, den, g, t1, t2, t3, t4;
    mpz_init(sig); mpz_init(u); mpz_init(v); mpz_init(A24);
    mpz_init(num); mpz_init(den); mpz_init(g);
    mpz_init(t1); mpz_init(t2); mpz_init(t3); mpz_init(t4);
    MPoint P, R0, R1, T;
    bool found = false;

    for (int ci = 0; ci < n_curves && !found; ++ci) {
        // Suyama parameterization sigma = 6 + ci*17
        mpz_set_ui(sig, u64(6 + ci * 17));
        mpz_mul(u, sig, sig); mpz_sub_ui(u, u, 5); mpz_mod(u, u, n);
        mpz_mul_ui(v, sig, 4); mpz_mod(v, v, n);
        // X0 = u^3, Z0 = v^3
        mpz_mul(t1, u, u); mpz_mod(t1, t1, n); mpz_mul(P.X, t1, u); mpz_mod(P.X, P.X, n);
        mpz_mul(t2, v, v); mpz_mod(t2, t2, n); mpz_mul(P.Z, t2, v); mpz_mod(P.Z, P.Z, n);
        // A24 = (v - u)^3 * (3u + v) / (16 * u^3 * v) mod n
        mpz_sub(t3, v, u); if (mpz_sgn(t3) < 0) mpz_add(t3, t3, n);
        mpz_mul(t4, t3, t3); mpz_mod(t4, t4, n); mpz_mul(t4, t4, t3); mpz_mod(t4, t4, n);
        mpz_mul_ui(t1, u, 3); mpz_add(t1, t1, v); mpz_mod(t1, t1, n);
        mpz_mul(num, t4, t1); mpz_mod(num, num, n);
        mpz_mul_ui(den, P.X, 16); mpz_mul(den, den, v); mpz_mod(den, den, n);
        if (!mpz_invert(t1, den, n)) {
            mpz_gcd(g, den, n);
            if (mpz_cmp_ui(g, 1) > 0 && mpz_cmp(g, n) < 0) { mpz_set(out, g); found = true; break; }
            continue;
        }
        mpz_mul(A24, num, t1); mpz_mod(A24, A24, n);

        int cnt = 0;
        for (u32 p : g_small_primes) {
            if (p > B1) break;
            u64 pe = p;
            while (pe * p <= B1) pe *= p;
            mont_ladder(P, pe, A24, n, R0, R1, T, t1, t2, t3, t4);
            if ((++cnt & 31) == 0) {
                mpz_gcd(g, P.Z, n);
                if (mpz_cmp_ui(g, 1) > 0) {
                    if (mpz_cmp(g, n) < 0) { mpz_set(out, g); found = true; }
                    break;
                }
            }
        }
        if (!found) {
            mpz_gcd(g, P.Z, n);
            if (mpz_cmp_ui(g, 1) > 0 && mpz_cmp(g, n) < 0) { mpz_set(out, g); found = true; }
        }
        // Stage 2 (standard Montgomery BSGS with step D=210, B2 = 25 * B1) when B1 >= 4000
        if (!found && B1 >= 4000 && u64(B1) <= UINT32_MAX / 25ULL) {
            const u32 D = 210;
            const u64 B2 = u64(B1) * 25ULL;
            // Precompute baby steps k*P for odd k <= D/2 coprime to 210 (24 values)
            // First compute 2*P, then step by 2*P up to 105*P
            MPoint P2, cur, prev, nxt, Q, Qprev, Qnxt;
            xdbl(P2, P, A24, n, t1, t2, t3, t4);
            // Store X_j, Z_j for j = 1, 3, ..., 105 (index j/2)
            mpz_t bX[53], bZ[53];
            for (int i = 0; i < 53; ++i) { mpz_init(bX[i]); mpz_init(bZ[i]); }
            mpz_set(bX[0], P.X); mpz_set(bZ[0], P.Z);
            // 3*P = xadd(P2, P, P)
            xadd(cur, P2, P, P, n, t1, t2, t3, t4);
            mpz_set(bX[1], cur.X); mpz_set(bZ[1], cur.Z);
            mpz_set(prev.X, P.X); mpz_set(prev.Z, P.Z);
            for (int i = 2; i < 53; ++i) {
                xadd(nxt, cur, P2, prev, n, t1, t2, t3, t4);
                mpz_set(bX[i], nxt.X); mpz_set(bZ[i], nxt.Z);
                mpz_swap(prev.X, cur.X); mpz_swap(prev.Z, cur.Z);
                mpz_swap(cur.X, nxt.X); mpz_swap(cur.Z, nxt.Z);
            }
            // Giant step G = D * P
            MPoint GP;
            mpz_set(GP.X, P.X); mpz_set(GP.Z, P.Z);
            mont_ladder(GP, D, A24, n, R0, R1, T, t1, t2, t3, t4);
            // Start giant step at m0 = ((B1 / D) * D)
            u32 m0 = (B1 / D); if (m0 < 1) m0 = 1;
            mpz_set(Qprev.X, GP.X); mpz_set(Qprev.Z, GP.Z);
            if (m0 > 1) mont_ladder(Qprev, m0 - 1, A24, n, R0, R1, T, t1, t2, t3, t4);
            mpz_set(Q.X, GP.X); mpz_set(Q.Z, GP.Z);
            mont_ladder(Q, m0, A24, n, R0, R1, T, t1, t2, t3, t4);

            mpz_t prod; mpz_init_set_ui(prod, 1);
            // Iterate giant steps m*D from m0*D up to B2
            int gcnt = 0;
            for (u64 m = m0; m * D <= B2 + D / 2; ++m) {
                // Accumulate (X_Q * Z_b - Z_Q * X_b) for coprime offsets j in [1..105]
                for (int j = 1; j <= 105; j += 2) {
                    if (j % 3 == 0 || j % 5 == 0 || j % 7 == 0) continue;
                    int bi = j >> 1;
                    mpz_mul(t1, Q.X, bZ[bi]);
                    mpz_mul(t2, Q.Z, bX[bi]);
                    mpz_sub(t1, t1, t2);
                    mpz_mul(prod, prod, t1);
                    mpz_mod(prod, prod, n);
                }
                if ((++gcnt & 15) == 0) {
                    mpz_gcd(g, prod, n);
                    if (mpz_cmp_ui(g, 1) > 0) {
                        if (mpz_cmp(g, n) < 0) { mpz_set(out, g); found = true; }
                        break;
                    }
                    mpz_set_ui(prod, 1);
                }
                // Advance Q -> Q + GP
                xadd(Qnxt, Q, GP, Qprev, n, t1, t2, t3, t4);
                mpz_swap(Qprev.X, Q.X); mpz_swap(Qprev.Z, Q.Z);
                mpz_swap(Q.X, Qnxt.X); mpz_swap(Q.Z, Qnxt.Z);
            }
            if (!found) {
                mpz_gcd(g, prod, n);
                if (mpz_cmp_ui(g, 1) > 0 && mpz_cmp(g, n) < 0) { mpz_set(out, g); found = true; }
            }
            mpz_clear(prod);
            for (int i = 0; i < 53; ++i) { mpz_clear(bX[i]); mpz_clear(bZ[i]); }
        }
    }
    mpz_clear(sig); mpz_clear(u); mpz_clear(v); mpz_clear(A24);
    mpz_clear(num); mpz_clear(den); mpz_clear(g);
    mpz_clear(t1); mpz_clear(t2); mpz_clear(t3); mpz_clear(t4);
    return found;
}

static inline bool prime_ok_split_u64(u64 p) {
    u64 p7 = p % 7;
    if (p7 != 1 && p7 != 6) return true;
    return (p & 3) == 1;
}
static inline bool prime_ok_split_u128(u128 p) {
    u64 p7 = u64(p % 7);
    if (p7 != 1 && p7 != 6) return true;
    return (u64(p) & 3) == 1;
}
static inline bool mpz_is_bad_prime(const mpz_t z, int max_p_bits) {
    size_t b = mpz_sizeinbase(z, 2);
    if (b <= 64) {
        u64 v = mpz_get_ui(z);
        if (!is_prime_u64(v)) return false;
        if (int(64 - __builtin_clzll(v)) > max_p_bits) return true;
        return !prime_ok_split_u64(v);
    }
    if (mpz_probab_prime_p(z, 25) > 0) {
        if (int(b) > max_p_bits || b > 120) return true;
        u64 lo = mpz_get_ui(z);
        mpz_t hi_z; mpz_init(hi_z); mpz_tdiv_q_2exp(hi_z, z, 64);
        u64 hi = mpz_get_ui(hi_z); mpz_clear(hi_z);
        return !prime_ok_split_u128((u128(hi) << 64) | u128(lo));
    }
    return false;
}

static bool factor_smooth_ecm_rec(const mpz_t n, int max_p_bits, int rho_steps, int ecm_B1, int ecm_curves,
                                  std::vector<u128>& out_primes) {
    if (mpz_cmp_ui(n, 1) <= 0) return true;
    size_t bits = mpz_sizeinbase(n, 2);
    if (bits <= 64) {
        u64 v = mpz_get_ui(n);
        if (is_prime_u64(v)) {
            if (int(64 - __builtin_clzll(v)) > max_p_bits) return false;
            if (!prime_ok_split_u64(v)) return false;
            out_primes.push_back(u128(v));
            return true;
        }
        u64 d = brent_rho_u64(v, 65536);
        if (d == 0) return false;
        u64 q = v / d;
        if (d > q) std::swap(d, q);
        mpz_t a, b; mpz_init_set_ui(a, d); mpz_init_set_ui(b, q);
        bool ok = factor_smooth_ecm_rec(a, max_p_bits, rho_steps, ecm_B1, ecm_curves, out_primes) &&
                  factor_smooth_ecm_rec(b, max_p_bits, rho_steps, ecm_B1, ecm_curves, out_primes);
        mpz_clear(a); mpz_clear(b);
        return ok;
    }
    if (mpz_probab_prime_p(n, 25) > 0) {
        if (int(bits) > max_p_bits || bits > 120) return false;
        u64 lo = mpz_get_ui(n);
        mpz_t hi_z; mpz_init(hi_z); mpz_tdiv_q_2exp(hi_z, n, 64);
        u64 hi = mpz_get_ui(hi_z); mpz_clear(hi_z);
        u128 p128 = (u128(hi) << 64) | u128(lo);
        if (!prime_ok_split_u128(p128)) return false;
        out_primes.push_back(p128);
        return true;
    }
    mpz_t d, q; mpz_init(d); mpz_init(q);
    bool split = false;
    bool use_mont = (bits <= 384) && mpz_odd_p(n);
    int rsteps = (bits > 150) ? std::min(rho_steps, 2000) : ((bits > 110) ? std::min(rho_steps, 3000) : std::min(rho_steps, 12000));
    if (use_mont) {
        split = mont_ecm::brent_rho_dispatch(d, n, rsteps);
        if (!split && bits > 70)
            split = mont_ecm::pollard_pm1_dispatch(d, n, 4000, 60000, g_small_primes);
        if (!split && ecm_curves > 0 && bits > 64) {
            if (bits > 300) {
                // Fast Rho + p-1 filter only on >300b cofactors
            } else if (bits > 250) {
                split = mont_ecm::ecm_mont_dispatch(d, n, 2000, 50000, 3, 0, g_small_primes);
            } else if (bits > 180) {
                split = mont_ecm::ecm_mont_dispatch(d, n, 4000, 100000, 6, 0, g_small_primes);
            } else {
                u32 b1 = (ecm_B1 > 6000) ? u32(ecm_B1) : 6000u;
                u32 b2 = (u64(b1) <= UINT32_MAX / 25ULL) ? (b1 * 25u) : UINT32_MAX;
                int nc = (ecm_curves > 8) ? ecm_curves : 8;
                split = mont_ecm::ecm_mont_dispatch(d, n, b1, b2, nc, 0, g_small_primes);
            }
        }
    } else {
        split = brent_rho_mpz(d, n, rsteps);
        if (!split && bits > 70 && bits <= 395) split = pollard_pm1_mpz(d, n, 4000);
        if (!split && ecm_curves > 0 && bits > 70 && bits <= 250) split = ecm_stage1_mpz(d, n, u32(ecm_B1), ecm_curves);
    }
    if (!split) { mpz_clear(d); mpz_clear(q); return false; }
    mpz_divexact(q, n, d);
    if (mpz_is_bad_prime(d, max_p_bits) || mpz_is_bad_prime(q, max_p_bits)) {
        mpz_clear(d); mpz_clear(q); return false;
    }
    if (mpz_cmp(d, q) > 0) mpz_swap(d, q);
    bool ok = factor_smooth_ecm_rec(d, max_p_bits, rho_steps, ecm_B1, ecm_curves, out_primes) &&
              factor_smooth_ecm_rec(q, max_p_bits, rho_steps, ecm_B1, ecm_curves, out_primes);
    mpz_clear(d); mpz_clear(q);
    return ok;
}

// Exact N_{K_f/Q}(u0 + u1*Z + u2*Z^2 + u3*Z^3) in GMP
static void eval_nf_deg3_mpz(mpz_t out, const mpz_t u[4][3], MpzTmp& W) {
    mpz_t u00[3], u02[3], u22[3], u11[3], u13[3], u33[3], A[3], B[3], AA[3], AB[3], BB[3], res[3];
    for (int i = 0; i < 3; ++i) {
        mpz_init(u00[i]); mpz_init(u02[i]); mpz_init(u22[i]);
        mpz_init(u11[i]); mpz_init(u13[i]); mpz_init(u33[i]);
        mpz_init(A[i]); mpz_init(B[i]); mpz_init(AA[i]); mpz_init(AB[i]); mpz_init(BB[i]); mpz_init(res[i]);
    }
    k3_mul_mpz(u00, u[0], u[0], W);
    k3_mul_mpz(u02, u[0], u[2], W);
    k3_mul_mpz(u22, u[2], u[2], W);
    k3_mul_mpz(u11, u[1], u[1], W);
    k3_mul_mpz(u13, u[1], u[3], W);
    k3_mul_mpz(u33, u[3], u[3], W);
    for (int i = 0; i < 3; ++i) {
        // A = u00 - 17*u22 + 34*u13 + 136*u33
        mpz_set(A[i], u00[i]);
        mpz_submul_ui(A[i], u22[i], 17);
        mpz_addmul_ui(A[i], u13[i], 34);
        mpz_addmul_ui(A[i], u33[i], 136);
        // B = 2*u02 + 8*u22 - u11 - 16*u13 - 47*u33
        mpz_mul_ui(B[i], u02[i], 2);
        mpz_addmul_ui(B[i], u22[i], 8);
        mpz_sub(B[i], B[i], u11[i]);
        mpz_submul_ui(B[i], u13[i], 16);
        mpz_submul_ui(B[i], u33[i], 47);
    }
    k3_mul_mpz(AA, A, A, W);
    k3_mul_mpz(AB, A, B, W);
    k3_mul_mpz(BB, B, B, W);
    for (int i = 0; i < 3; ++i) {
        mpz_set(res[i], AA[i]);
        mpz_addmul_ui(res[i], AB[i], 8);
        mpz_addmul_ui(res[i], BB[i], 17);
    }
    k3_norm_mpz(out, res, W);
    for (int i = 0; i < 3; ++i) {
        mpz_clear(u00[i]); mpz_clear(u02[i]); mpz_clear(u22[i]);
        mpz_clear(u11[i]); mpz_clear(u13[i]); mpz_clear(u33[i]);
        mpz_clear(A[i]); mpz_clear(B[i]); mpz_clear(AA[i]); mpz_clear(AB[i]); mpz_clear(BB[i]); mpz_clear(res[i]);
    }
}

} // namespace kf_stage5a

extern "C" {

// Fast C++ 12D floating-point-GS + exact-GMP LLL (~5ms instead of 24s in Python!).
// in_str: 144 space-separated decimal integers (12x12 row-major).
// out_buf: 144 space-separated decimal integers (LLL-reduced 12x12 row-major).
int mnt6_lll12(const char* in_str, char* out_buf, int out_len) {
    constexpr int N = 12;
    mpz_t B[N][N];
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) mpz_init(B[i][j]);
    {
        std::istringstream iss(in_str);
        std::string tok;
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) {
                if (!(iss >> tok) || mpz_set_str(B[i][j], tok.c_str(), 10) != 0) {
                    for (int ii = 0; ii < N; ++ii)
                        for (int jj = 0; jj < N; ++jj) mpz_clear(B[ii][jj]);
                    return -1;
                }
            }
    }

    const mp_bitcnt_t PREC = 320;
    mpf_t bd[N][N], gs[N][N], mu[N][N], norm2[N], dot, tmp, rhs, lhs, half, delta;
    for (int i = 0; i < N; ++i) {
        mpf_init2(norm2[i], PREC);
        for (int j = 0; j < N; ++j) {
            mpf_init2(bd[i][j], PREC);
            mpf_init2(gs[i][j], PREC);
            mpf_init2(mu[i][j], PREC);
        }
    }
    mpf_init2(dot, PREC); mpf_init2(tmp, PREC); mpf_init2(rhs, PREC); mpf_init2(lhs, PREC);
    mpf_init2(half, PREC); mpf_set_d(half, 0.5);
    mpf_init2(delta, PREC); mpf_set_d(delta, 0.99);

    auto compute_gs_row = [&](int i) {
        for (int j = 0; j < N; ++j) {
            mpf_set_z(bd[i][j], B[i][j]);
            mpf_set(gs[i][j], bd[i][j]);
        }
        for (int r = 0; r < i; ++r) {
            mpf_set_ui(dot, 0);
            for (int j = 0; j < N; ++j) {
                mpf_mul(tmp, bd[i][j], gs[r][j]);
                mpf_add(dot, dot, tmp);
            }
            if (mpf_sgn(norm2[r]) > 0) mpf_div(mu[i][r], dot, norm2[r]);
            else mpf_set_ui(mu[i][r], 0);
            for (int j = 0; j < N; ++j) {
                mpf_mul(tmp, mu[i][r], gs[r][j]);
                mpf_sub(gs[i][j], gs[i][j], tmp);
            }
        }
        mpf_set_ui(norm2[i], 0);
        for (int j = 0; j < N; ++j) {
            mpf_mul(tmp, gs[i][j], gs[i][j]);
            mpf_add(norm2[i], norm2[i], tmp);
        }
    };

    int gs_valid = 0;
    auto ensure_gs = [&](int upto) {
        while (gs_valid <= upto) {
            compute_gs_row(gs_valid);
            ++gs_valid;
        }
    };

    mpz_t qz; mpz_init(qz);
    mpf_t qf; mpf_init2(qf, PREC);
    int k = 1, iters = 0;
    while (k < N && iters < 20000) {
        ++iters;
        ensure_gs(k);
        bool reduced = false;
        for (int j = k - 1; j >= 0; --j) {
            mpf_abs(tmp, mu[k][j]);
            if (mpf_cmp(tmp, half) > 0) {
                if (mpf_sgn(mu[k][j]) >= 0) {
                    mpf_add(tmp, mu[k][j], half);
                    mpf_floor(tmp, tmp);
                } else {
                    mpf_sub(tmp, mu[k][j], half);
                    mpf_ceil(tmp, tmp);
                }
                mpz_set_f(qz, tmp);
                if (mpz_sgn(qz) != 0) {
                    for (int c = 0; c < N; ++c) mpz_submul(B[k][c], qz, B[j][c]);
                    mpf_set_z(qf, qz);
                    mpf_sub(mu[k][j], mu[k][j], qf);
                    for (int l = 0; l < j; ++l) {
                        mpf_mul(tmp, qf, mu[j][l]);
                        mpf_sub(mu[k][l], mu[k][l], tmp);
                    }
                    reduced = true;
                }
            }
        }
        if (reduced) compute_gs_row(k);
        mpf_mul(tmp, mu[k][k - 1], mu[k][k - 1]);
        mpf_sub(rhs, delta, tmp);
        mpf_mul(rhs, rhs, norm2[k - 1]);
        if (mpf_cmp(norm2[k], rhs) >= 0) {
            ++k;
        } else {
            for (int c = 0; c < N; ++c) mpz_swap(B[k][c], B[k - 1][c]);
            if (gs_valid > k - 1) gs_valid = k - 1;
            k = std::max(1, k - 1);
        }
    }
    mpf_clear(qf);
    mpz_clear(qz);
    mpf_clear(dot); mpf_clear(tmp); mpf_clear(rhs); mpf_clear(lhs); mpf_clear(half); mpf_clear(delta);
    for (int i = 0; i < N; ++i) {
        mpf_clear(norm2[i]);
        for (int j = 0; j < N; ++j) { mpf_clear(bd[i][j]); mpf_clear(gs[i][j]); mpf_clear(mu[i][j]); }
    }

    std::string out;
    out.reserve(4096);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            if (i || j) out.push_back(' ');
            char* s = mpz_get_str(nullptr, 10, B[i][j]);
            out += s; free(s);
        }
    }
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) mpz_clear(B[i][j]);
    if (int(out.size()) + 1 > out_len) return -2;
    std::memcpy(out_buf, out.c_str(), out.size() + 1);
    return 0;
}

// Stage 5a K_f degree-3 2D-slice sieve + Montgomery ECM smoothness search (~385-bit norms!).
// basis6x12: 6 shortest vectors (each 12 int64_t coords: u0[3], u1[3], u2[3], u3[3]).
int mnt6_stage5a_kf_search(const i64 basis[72], const int H[6], int thresh_f_bits,
                           int max_p_bits, int ecm_B1, int ecm_curves,
                           int n_threads, int max_ms,
                           i64 out_u[12], char* out_fac_buf, int out_fac_len) {
    init_tables();
    struct ProjF { u32 ell; u16 logw; u32 step[6]; };
    std::vector<ProjF> proj_f;
    const int tf4 = thresh_f_bits * 4;
    if (tf4 > 0) {
        proj_f.reserve(g_sieve_f.size());
        for (const auto& id : g_sieve_f) {
            u32 ell = id.ell;
            u32 rl = id.rl;
            u32 rl2 = u32((u64(rl) * rl) % ell);
            u32 rl3 = u32((u64(rl2) * rl) % ell);
            u32 r[6];
            for (int v = 0; v < 6; ++v) {
                const i64* bv = basis + v * 12;
                auto eval_u = [&](int off) -> u64 {
                    auto m32 = [&](i64 x) -> u64 { i64 m = x % i64(ell); return u64(m < 0 ? m + i64(ell) : m); };
                    return (m32(bv[off]) + m32(bv[off + 1]) * id.wl + m32(bv[off + 2]) * id.w2) % ell;
                };
                u64 val = (eval_u(0) + eval_u(3) * rl + eval_u(6) * rl2 + eval_u(9) * rl3) % ell;
                r[v] = u32(val);
            }
            if (r[0] == 0) continue;
            u32 inv0 = u32(powmod64(r[0], ell - 2, ell));
            u32 neg_inv0 = (ell - inv0) % ell;
            ProjF pi{};
            pi.ell = ell; pi.logw = id.logw;
            for (int v = 1; v < 6; ++v) pi.step[v] = u32((u64(r[v]) * neg_inv0) % ell);
            proj_f.push_back(pi);
        }
    }

    struct Outer4 { int c[4]; };
    std::vector<Outer4> outers;
    for (int c5 = 0; c5 <= H[5]; ++c5)
      for (int c4 = -H[4]; c4 <= H[4]; ++c4)
        for (int c3 = -H[3]; c3 <= H[3]; ++c3)
          for (int c2 = -H[2]; c2 <= H[2]; ++c2) {
              int first = 0;
              int arr[4] = {c5, c4, c3, c2};
              for (int k = 0; k < 4; ++k) if (arr[k] != 0) { first = arr[k]; break; }
              if (first < 0) continue;
              outers.push_back(Outer4{{c2, c3, c4, c5}});
          }

    if (n_threads < 1) n_threads = 1;
    if (n_threads > 28) n_threads = 28;
    const int H0 = H[0], L0 = 2 * H0 + 1;
    const int H1 = H[1], L1 = 2 * H1 + 1;
    const int SLICE = L1 * L0;

    std::atomic<size_t> next_idx{0};
    std::atomic<bool> found{false};
    std::atomic<u64> c_pts{0}, c_surv{0}, c_cof{0}, c_fac{0}, c_spl{0};
    std::mutex res_mu;
    i64 best_u[12] = {};
    std::string best_fac;
    auto t_start = std::chrono::steady_clock::now();

    auto worker = [&]() {
        MpzTmp W;
        mpz_t um[4][3], nf;
        mpz_init(nf);
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 3; ++j) mpz_init(um[i][j]);
        std::vector<u16> sf(SLICE);

        while (!found.load(std::memory_order_relaxed)) {
            if (max_ms > 0) {
                auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t_start).count();
                if (dt >= max_ms) break;
            }
            size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= outers.size()) break;
            const auto& o = outers[idx];
            bool o4_zero = (o.c[0]==0 && o.c[1]==0 && o.c[2]==0 && o.c[3]==0);

            std::memset(sf.data(), 0, SLICE * sizeof(u16));
            if (tf4 > 0) {
                for (const auto& pi : proj_f) {
                    u32 ell = pi.ell;
                    u64 root = u64(H0);
                    for (int k = 0; k < 4; ++k) {
                        i64 ck = o.c[k];
                        if (ck > 0) root += u64(ck) * pi.step[k + 2];
                        else if (ck < 0) root += u64(ell - u32((-ck) % ell)) * pi.step[k + 2];
                    }
                    u64 neg_h1 = (ell - u32(H1 % int(ell))) % ell;
                    u32 r0 = u32((root + neg_h1 * pi.step[1]) % ell);
                    u32 st1 = pi.step[1];
                    u16 lw = pi.logw;
                    u16* row = sf.data();
                    for (int i1 = 0; i1 < L1; ++i1, row += L0) {
                        for (int pos = int(r0); pos < L0; pos += int(ell)) row[pos] += lw;
                        r0 += st1;
                        if (r0 >= ell) r0 -= ell;
                    }
                }
            }

            i64 base4[12] = {};
            for (int k = 0; k < 4; ++k) {
                if (o.c[k] == 0) continue;
                const i64* bv = basis + (k + 2) * 12;
                for (int j = 0; j < 12; ++j) base4[j] += i64(o.c[k]) * bv[j];
            }

            int i1_lo = o4_zero ? H1 : 0;
            for (int i1 = i1_lo; i1 < L1 && !found.load(std::memory_order_relaxed); ++i1) {
                int c1 = i1 - H1;
                i64 base_u[12];
                for (int j = 0; j < 12; ++j) base_u[j] = base4[j] + i64(c1) * basis[12 + j];
                const u16* row_f = sf.data() + i1 * L0;
                int pos_lo = (o4_zero && c1 == 0) ? (H0 + 1) : 0;
                for (int pos = pos_lo; pos < L0 && !found.load(std::memory_order_relaxed); ++pos) {
                    c_pts.fetch_add(1, std::memory_order_relaxed);
                    if (int(row_f[pos]) < tf4) continue;
                    c_surv.fetch_add(1, std::memory_order_relaxed);
                    int c0 = pos - H0;
                    i64 uv[12];
                    for (int j = 0; j < 12; ++j) uv[j] = base_u[j] + i64(c0) * basis[j];
                    for (int i = 0; i < 4; ++i)
                        for (int j = 0; j < 3; ++j) mpz_set_si(um[i][j], uv[i * 3 + j]);
                    kf_stage5a::eval_nf_deg3_mpz(nf, um, W);
                    if (mpz_sgn(nf) == 0) continue;

                    // Trial div up to 65536
                    std::vector<std::pair<u128, int>> pe;
                    for (u32 p : g_small_primes) {
                        if (mpz_divisible_ui_p(nf, p)) {
                            int e = 0;
                            do { mpz_divexact_ui(nf, nf, p); ++e; } while (mpz_divisible_ui_p(nf, p));
                            pe.push_back({u128(p), e});
                            if (mpz_cmp_ui(nf, 1) == 0) break;
                        }
                    }
                    // Only invoke ECM if remaining cofactor <= 320 bits (promising!)
                    if (mpz_sizeinbase(nf, 2) > 415) continue;
                    c_cof.fetch_add(1, std::memory_order_relaxed);
                    std::vector<u128> big;
                    if (!kf_stage5a::factor_smooth_ecm_rec(nf, max_p_bits, 12000, ecm_B1, ecm_curves, big)) continue;
                    c_fac.fetch_add(1, std::memory_order_relaxed);

                    std::sort(big.begin(), big.end());
                    for (size_t i = 0; i < big.size(); ) {
                        size_t j = i + 1;
                        while (j < big.size() && big[j] == big[i]) ++j;
                        pe.push_back({big[i], int(j - i)});
                        i = j;
                    }
                    // Quick check: reject any f-side prime with p % 7 in {1,6} and p % 4 == 3 (unsplit degree-2!)
                    bool ok_split = true;
                    for (const auto& [p128, e] : pe) {
                        u64 p7 = u64(p128 % 7);
                        if (p7 != 1 && p7 != 6) continue;
                        if (u64(p128 & 3) != 1) { ok_split = false; break; }
                    }
                    if (!ok_split) continue;
                    c_spl.fetch_add(1, std::memory_order_relaxed);

                    std::lock_guard<std::mutex> lk(res_mu);
                    if (!found.load()) {
                        std::memcpy(best_u, uv, sizeof(uv));
                        std::string sfac;
                        for (size_t i = 0; i < pe.size(); ++i) {
                            if (i) sfac.push_back(' ');
                            sfac += u128_to_str(pe[i].first) + ":" + std::to_string(pe[i].second);
                        }
                        best_fac = std::move(sfac);
                        found.store(true);
                    }
                }
            }
        }
        mpz_clear(nf);
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 3; ++j) mpz_clear(um[i][j]);
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker);
    for (auto& th : ths) th.join();

    if (std::getenv("MNT6_DEBUG")) {
        std::fprintf(stderr, "[5a_kf funnel] pts=%llu surv=%llu cof_ok=%llu fac_ok=%llu spl_ok=%llu\n",
            (unsigned long long)c_pts.load(), (unsigned long long)c_surv.load(),
            (unsigned long long)c_cof.load(), (unsigned long long)c_fac.load(),
            (unsigned long long)c_spl.load());
    }
    if (!found.load()) return 0;
    if (int(best_fac.size()) + 1 > out_fac_len) return -2;
    std::memcpy(out_u, best_u, sizeof(best_u));
    std::memcpy(out_fac_buf, best_fac.c_str(), best_fac.size() + 1);
    return 1;
}

} // extern "C"

// ---------------- Bernstein Batch Smoothness (P_1M) for Ultra-Fast Stage 5a K_f ----------------
namespace kf_bernstein {
static mpz_t g_pb_1m;
static std::once_flag g_pb_flag;

static void init_pb_1m() {
    std::call_once(g_pb_flag, []() {
        const u32 LIM = 4194304;
        std::vector<u8> comp(LIM + 1, 0);
        for (u32 i = 2; i * i <= LIM; ++i)
            if (!comp[i]) for (u32 j = i * i; j <= LIM; j += i) comp[j] = 1;
        std::vector<mpz_t*> lvl;
        u64 acc = 1;
        for (u32 p = 2; p <= LIM; ++p) {
            if (comp[p]) continue;
            // Include only primes that can divide N_f: all p <= 65536 or p%7 in {1,6} & p%4==1 (plus all small)
            if (p > 4096 && ((p % 7 != 1 && p % 7 != 6) || (p & 3) != 1)) continue;
            if (acc <= (1ULL << 62) / p) {
                acc *= p;
            } else {
                mpz_t* z = new mpz_t[1]; mpz_init_set_ui(*z, acc);
                lvl.push_back(z);
                acc = p;
            }
        }
        if (acc > 1) { mpz_t* z = new mpz_t[1]; mpz_init_set_ui(*z, acc); lvl.push_back(z); }
        while (lvl.size() > 1) {
            std::vector<mpz_t*> nxt;
            nxt.reserve((lvl.size() + 1) / 2);
            for (size_t i = 0; i < lvl.size(); i += 2) {
                mpz_t* z = new mpz_t[1]; mpz_init(*z);
                if (i + 1 < lvl.size()) mpz_mul(*z, *lvl[i], *lvl[i + 1]);
                else mpz_set(*z, *lvl[i]);
                nxt.push_back(z);
            }
            for (auto* z : lvl) { mpz_clear(*z); delete[] z; }
            lvl.swap(nxt);
        }
        mpz_init_set(g_pb_1m, *lvl[0]);
        mpz_clear(*lvl[0]); delete[] lvl[0];
    });
}

// Given batch of mpz_t norms, divide out all factors in g_pb_1m (primes <= 1M) in O(M log^2 M).
static void batch_peel_1m(std::vector<mpz_t*>& xs) {
    size_t m = xs.size();
    if (m == 0) return;
    std::vector<std::vector<mpz_t*>> tree;
    tree.push_back(std::vector<mpz_t*>(m));
    for (size_t i = 0; i < m; ++i) {
        mpz_t* z = new mpz_t[1];
        mpz_init_set(*z, *xs[i]);
        if (mpz_cmp_ui(*z, 2) < 0) mpz_set_ui(*z, 1);
        tree[0][i] = z;
    }
    while (tree.back().size() > 1) {
        const auto& prev = tree.back();
        size_t pn = prev.size();
        std::vector<mpz_t*> nxt((pn + 1) / 2);
        for (size_t i = 0; i < pn; i += 2) {
            mpz_t* z = new mpz_t[1]; mpz_init(*z);
            if (i + 1 < pn) mpz_mul(*z, *prev[i], *prev[i + 1]);
            else mpz_set(*z, *prev[i]);
            nxt[i / 2] = z;
        }
        tree.push_back(std::move(nxt));
    }
    std::vector<mpz_t*> rems(1);
    rems[0] = new mpz_t[1]; mpz_init(*rems[0]);
    mpz_mod(*rems[0], g_pb_1m, *tree.back()[0]);
    for (int lvl = int(tree.size()) - 2; lvl >= 0; --lvl) {
        const auto& cur = tree[lvl];
        std::vector<mpz_t*> nrems(cur.size());
        for (size_t i = 0; i < cur.size(); ++i) {
            mpz_t* r = new mpz_t[1]; mpz_init(*r);
            mpz_mod(*r, *rems[i >> 1], *cur[i]);
            nrems[i] = r;
        }
        for (auto* p : rems) { mpz_clear(*p); delete[] p; }
        rems.swap(nrems);
    }
    mpz_t g; mpz_init(g);
    for (size_t i = 0; i < m; ++i) {
        if (mpz_cmp_ui(*xs[i], 1) <= 0) continue;
        for (int it = 0; it < 3; ++it) {
            mpz_gcd(g, *xs[i], *rems[i]);
            if (mpz_cmp_ui(g, 1) <= 0) break;
            while (mpz_cmp_ui(g, 1) > 0) {
                mpz_divexact(*xs[i], *xs[i], g);
                mpz_gcd(g, *xs[i], g);
            }
        }
    }
    mpz_clear(g);
    for (auto* p : rems) { mpz_clear(*p); delete[] p; }
    for (auto& lvl : tree) for (auto* p : lvl) { mpz_clear(*p); delete[] p; }
}
} // namespace kf_bernstein

extern "C" {
// Ultra-fast Stage 5a K_f search: sieve < 16384 -> Bernstein P_1M batch peel -> cof <= cof_lim_bits -> ECM!
int mnt6_stage5a_kf_bernstein(const i64 basis[72], const int H[6], int thresh_f_bits,
                              int cof_lim_bits, int max_p_bits, int ecm_B1, int ecm_curves,
                              int n_threads, int max_ms,
                              i64 out_u[12], char* out_fac_buf, int out_fac_len) {
    init_tables();
    kf_bernstein::init_pb_1m();
    struct ProjF { u32 ell; u16 logw; u32 step[6]; };
    std::vector<ProjF> proj_f;
    const int tf4 = thresh_f_bits * 4;
    if (tf4 > 0) {
        proj_f.reserve(g_sieve_f.size());
        for (const auto& id : g_sieve_f) {
            u32 ell = id.ell, rl = id.rl;
            u32 rl2 = u32((u64(rl) * rl) % ell), rl3 = u32((u64(rl2) * rl) % ell);
            u32 r[6];
            for (int v = 0; v < 6; ++v) {
                const i64* bv = basis + v * 12;
                auto eval_u = [&](int off) -> u64 {
                    auto m32 = [&](i64 x) -> u64 { i64 m = x % i64(ell); return u64(m < 0 ? m + i64(ell) : m); };
                    return (m32(bv[off]) + m32(bv[off + 1]) * id.wl + m32(bv[off + 2]) * id.w2) % ell;
                };
                r[v] = u32((eval_u(0) + eval_u(3) * rl + eval_u(6) * rl2 + eval_u(9) * rl3) % ell);
            }
            if (r[0] == 0) continue;
            u32 neg_inv0 = (ell - u32(powmod64(r[0], ell - 2, ell))) % ell;
            ProjF pi{}; pi.ell = ell; pi.logw = id.logw;
            for (int v = 1; v < 6; ++v) pi.step[v] = u32((u64(r[v]) * neg_inv0) % ell);
            proj_f.push_back(pi);
        }
    }

    struct Outer4 { int c[4]; };
    std::vector<Outer4> outers;
    for (int c5 = 0; c5 <= H[5]; ++c5)
      for (int c4 = -H[4]; c4 <= H[4]; ++c4)
        for (int c3 = -H[3]; c3 <= H[3]; ++c3)
          for (int c2 = -H[2]; c2 <= H[2]; ++c2) {
              int first = 0, arr[4] = {c5, c4, c3, c2};
              for (int k = 0; k < 4; ++k) if (arr[k] != 0) { first = arr[k]; break; }
              if (first < 0) continue;
              outers.push_back(Outer4{{c2, c3, c4, c5}});
          }

    if (n_threads < 1) n_threads = 1;
    if (n_threads > 28) n_threads = 28;
    const int H0 = H[0], L0 = 2 * H0 + 1;
    const int H1 = H[1], L1 = 2 * H1 + 1;
    const int SLICE = L1 * L0;

    std::atomic<size_t> next_idx{0};
    std::atomic<bool> found{false};
    std::atomic<u64> c_pts{0}, c_surv{0}, c_cof{0}, c_fac{0}, c_spl{0};
    std::mutex res_mu;
    i64 best_u[12] = {};
    std::string best_fac;
    auto t_start = std::chrono::steady_clock::now();

    auto worker = [&]() {
        MpzTmp W;
        mpz_t um[4][3], nf_orig;
        mpz_init(nf_orig);
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 3; ++j) mpz_init(um[i][j]);
        std::vector<u16> sf(SLICE);

        struct CandU { i64 uv[12]; };
        std::vector<CandU> batch_u;
        std::vector<mpz_t*> batch_x;
        batch_u.reserve(512); batch_x.reserve(512);

        auto flush_batch = [&]() {
            if (batch_u.empty() || found.load(std::memory_order_relaxed)) {
                for (auto* z : batch_x) { mpz_clear(*z); delete[] z; }
                batch_u.clear(); batch_x.clear();
                return;
            }
            kf_bernstein::batch_peel_1m(batch_x);
            for (size_t bi = 0; bi < batch_u.size() && !found.load(std::memory_order_relaxed); ++bi) {
                size_t bl = mpz_sizeinbase(*batch_x[bi], 2);
                if (int(bl) > cof_lim_bits) continue;
                c_cof.fetch_add(1, std::memory_order_relaxed);
                std::vector<u128> big;
                if (!kf_stage5a::factor_smooth_ecm_rec(*batch_x[bi], max_p_bits, 16000, ecm_B1, ecm_curves, big)) continue;
                c_fac.fetch_add(1, std::memory_order_relaxed);

                // Re-evaluate full N_f(u) and factor completely (small <= 1M part + big)
                const i64* uv = batch_u[bi].uv;
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 3; ++j) mpz_set_si(um[i][j], uv[i * 3 + j]);
                kf_stage5a::eval_nf_deg3_mpz(nf_orig, um, W);
                std::vector<std::pair<u128, int>> pe;
                for (u128 bp : big) {
                    mpz_t pm; mpz_init_set_ui(pm, u64(bp >> 64)); mpz_mul_2exp(pm, pm, 64); mpz_add_ui(pm, pm, u64(bp));
                    if (mpz_divisible_p(nf_orig, pm)) {
                        int e = 0;
                        do { mpz_divexact(nf_orig, nf_orig, pm); ++e; } while (mpz_divisible_p(nf_orig, pm));
                        pe.push_back({bp, e});
                    }
                    mpz_clear(pm);
                }
                // Remaining nf_orig is 100% <= 1M-smooth! Factor cleanly with trial div + rho.
                for (u32 p : g_small_primes) {
                    if (mpz_divisible_ui_p(nf_orig, p)) {
                        int e = 0;
                        do { mpz_divexact_ui(nf_orig, nf_orig, p); ++e; } while (mpz_divisible_ui_p(nf_orig, p));
                        pe.push_back({u128(p), e});
                        if (mpz_cmp_ui(nf_orig, 1) == 0) break;
                    }
                }
                if (mpz_cmp_ui(nf_orig, 1) > 0) {
                    std::vector<u128> med;
                    if (!kf_stage5a::factor_smooth_ecm_rec(nf_orig, 23, 65536, 0, 0, med)) continue;
                    std::sort(med.begin(), med.end());
                    for (size_t i = 0; i < med.size(); ) {
                        size_t j = i + 1; while (j < med.size() && med[j] == med[i]) ++j;
                        pe.push_back({med[i], int(j - i)});
                        i = j;
                    }
                }
                std::sort(pe.begin(), pe.end());
                // Merge any duplicates
                std::vector<std::pair<u128, int>> merged;
                for (auto& kv : pe) {
                    if (!merged.empty() && merged.back().first == kv.first) merged.back().second += kv.second;
                    else merged.push_back(kv);
                }
                // Reject any p % 7 in {1,6} with p % 4 == 3 (unsplit degree-2 on f-side)
                bool ok_split = true;
                for (const auto& [p128, e] : merged) {
                    u64 p7 = u64(p128 % 7);
                    if (p7 != 1 && p7 != 6) continue;
                    if (u64(p128 & 3) != 1) { ok_split = false; break; }
                }
                if (!ok_split) continue;
                c_spl.fetch_add(1, std::memory_order_relaxed);
                std::lock_guard<std::mutex> lk(res_mu);
                if (!found.load()) {
                    std::memcpy(best_u, uv, sizeof(best_u));
                    std::string sfac;
                    for (size_t i = 0; i < merged.size(); ++i) {
                        if (i) sfac.push_back(' ');
                        sfac += u128_to_str(merged[i].first) + ":" + std::to_string(merged[i].second);
                    }
                    best_fac = std::move(sfac);
                    found.store(true);
                }
            }
            for (auto* z : batch_x) { mpz_clear(*z); delete[] z; }
            batch_u.clear(); batch_x.clear();
        };

        while (!found.load(std::memory_order_relaxed)) {
            if (max_ms > 0) {
                auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t_start).count();
                if (dt >= max_ms) break;
            }
            size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= outers.size()) break;
            const auto& o = outers[idx];
            bool o4_zero = (o.c[0]==0 && o.c[1]==0 && o.c[2]==0 && o.c[3]==0);

            std::memset(sf.data(), 0, SLICE * sizeof(u16));
            if (tf4 > 0) {
                for (const auto& pi : proj_f) {
                    u32 ell = pi.ell;
                    u64 root = u64(H0);
                    for (int k = 0; k < 4; ++k) {
                        i64 ck = o.c[k];
                        if (ck > 0) root += u64(ck) * pi.step[k + 2];
                        else if (ck < 0) root += u64(ell - u32((-ck) % ell)) * pi.step[k + 2];
                    }
                    u64 neg_h1 = (ell - u32(H1 % int(ell))) % ell;
                    u32 r0 = u32((root + neg_h1 * pi.step[1]) % ell);
                    u32 st1 = pi.step[1]; u16 lw = pi.logw;
                    u16* row = sf.data();
                    for (int i1 = 0; i1 < L1; ++i1, row += L0) {
                        for (int pos = int(r0); pos < L0; pos += int(ell)) row[pos] += lw;
                        r0 += st1; if (r0 >= ell) r0 -= ell;
                    }
                }
            }

            i64 base4[12] = {};
            for (int k = 0; k < 4; ++k) {
                if (o.c[k] == 0) continue;
                const i64* bv = basis + (k + 2) * 12;
                for (int j = 0; j < 12; ++j) base4[j] += i64(o.c[k]) * bv[j];
            }

            int i1_lo = o4_zero ? H1 : 0;
            for (int i1 = i1_lo; i1 < L1 && !found.load(std::memory_order_relaxed); ++i1) {
                int c1 = i1 - H1;
                i64 base_u[12];
                for (int j = 0; j < 12; ++j) base_u[j] = base4[j] + i64(c1) * basis[12 + j];
                const u16* row_f = sf.data() + i1 * L0;
                int pos_lo = (o4_zero && c1 == 0) ? (H0 + 1) : 0;
                for (int pos = pos_lo; pos < L0 && !found.load(std::memory_order_relaxed); ++pos) {
                    c_pts.fetch_add(1, std::memory_order_relaxed);
                    if (int(row_f[pos]) < tf4) continue;
                    c_surv.fetch_add(1, std::memory_order_relaxed);
                    int c0 = pos - H0;
                    CandU cu;
                    for (int j = 0; j < 12; ++j) cu.uv[j] = base_u[j] + i64(c0) * basis[j];
                    for (int i = 0; i < 4; ++i)
                        for (int j = 0; j < 3; ++j) mpz_set_si(um[i][j], cu.uv[i * 3 + j]);
                    mpz_t* zv = new mpz_t[1]; mpz_init(*zv);
                    kf_stage5a::eval_nf_deg3_mpz(*zv, um, W);
                    if (mpz_sgn(*zv) == 0) { mpz_clear(*zv); delete[] zv; continue; }
                    batch_u.push_back(cu);
                    batch_x.push_back(zv);
                    if (batch_u.size() >= 256) flush_batch();
                }
            }
        }
        flush_batch();
        mpz_clear(nf_orig);
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 3; ++j) mpz_clear(um[i][j]);
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker);
    for (auto& th : ths) th.join();

    if (std::getenv("MNT6_DEBUG")) {
        std::fprintf(stderr, "[5a_bern funnel] pts=%llu surv=%llu cof_ok=%llu fac_ok=%llu spl_ok=%llu\n",
            (unsigned long long)c_pts.load(), (unsigned long long)c_surv.load(),
            (unsigned long long)c_cof.load(), (unsigned long long)c_fac.load(),
            (unsigned long long)c_spl.load());
    }
    if (!found.load()) return 0;
    if (int(best_fac.size()) + 1 > out_fac_len) return -2;
    std::memcpy(out_u, best_u, sizeof(best_u));
    std::memcpy(out_fac_buf, best_fac.c_str(), best_fac.size() + 1);
    return 1;
}
} // extern "C"

// ---------------- Parallel 28-thread 12D LLL + Ultra-Short Ball (<=400b N_f) + Bernstein P_1M ----------------
extern "C" {
int mnt6_stage5a_kf_shortball_batch(const char* bases_str, int n_bases,
                                    int cof_lim_bits, int max_p_bits, int ecm_B1, int ecm_curves,
                                    int n_threads,
                                    int* out_base_idx, i64 out_u[12], char* out_fac_buf, int out_fac_len) {
    if (!bases_str || !out_base_idx || !out_u || !out_fac_buf || n_bases < 0 || out_fac_len <= 0) return -1;
    try {
    init_tables();
    kf_bernstein::init_pb_1m();
    // Parse n_bases * 144 decimal integers
    std::vector<std::string> base_strs(n_bases);
    {
        std::istringstream iss(bases_str);
        std::string tok;
        for (int b = 0; b < n_bases; ++b) {
            std::string s;
            s.reserve(2048);
            for (int k = 0; k < 144; ++k) {
                if (!(iss >> tok)) return -1;
                if (k) s.push_back(' ');
                s += tok;
            }
            base_strs[b] = std::move(s);
        }
    }

    if (n_threads < 1) n_threads = 1;
    if (n_threads > 28) n_threads = 28;
    std::atomic<int> next_b{0};
    std::atomic<bool> found{false};
    std::atomic<u64> c_pts{0}, c_cof{0}, c_fac{0}, c_spl{0};
    std::atomic<int> min_cof_b{999};
    std::mutex res_mu;
    int best_bi = -1;
    int best_max_p = 999;
    int best_n_big = 999;
    int best_n_gt35 = 999;
    int best_sum_big = 1 << 30;
    // Easy win (2026-12-23): by default scan the WHOLE batch and return the best split by
    // (max_p, #primes >35b, sum of bits of >31b primes, n_big) instead of stopping at the first split
    // (which could be a 61-63b split while a <=60b split sat later in the same batch).
    // MNT6_5A_FIRST_HIT=1 restores the old first-hit behaviour.
    const char* env_fh = std::getenv("MNT6_5A_FIRST_HIT");
    const bool first_hit = env_fh && env_fh[0] == '1';
    std::atomic<bool> stop_scan{false};
    const char* env_stop = std::getenv("MNT6_5A_STOP_BITS");
    const int stop_bits = env_stop ? int(std::clamp<long>(std::strtol(env_stop, nullptr, 10), 0, 1024)) : 0;  // >0: may stop early once best max_p <= stop_bits
    i64 best_u[12] = {};
    std::string best_fac;

    auto worker = [&]() {
        MpzTmp W;
        mpz_t um[4][3], nf_orig;
        mpz_init(nf_orig);
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 3; ++j) mpz_init(um[i][j]);
        char lll_out[16384];

        while (!stop_scan.load(std::memory_order_relaxed) && !(first_hit && found.load(std::memory_order_relaxed))) {
            int bi = next_b.fetch_add(1, std::memory_order_relaxed);
            if (bi >= n_bases) break;
            if (mnt6_lll12(base_strs[bi].c_str(), lll_out, sizeof(lll_out)) != 0) continue;
            i64 red[12][12];
            bool parse_ok = true;
            {
                std::istringstream iss(lll_out);
                for (int i = 0; i < 12 && parse_ok; ++i)
                    for (int j = 0; j < 12 && parse_ok; ++j) {
                        if (!(iss >> red[i][j]) || u64_abs(red[i][j]) > (1ULL << 42)) parse_ok = false;
                    }
            }
            if (!parse_ok) continue;

            // Generate ultra-short vectors:
            // 12 singles + 132 pairs (red[i] +- red[j]) + 880 triples (red[i] +- red[j] +- red[k]) = 1,024 vectors (~385..402b N_f!)
            struct CandU { i64 uv[12]; };
            std::vector<CandU> batch_u;
            std::vector<mpz_t*> batch_x;
            batch_u.reserve(1050); batch_x.reserve(1050);

            auto push_u = [&](const i64 uv[12]) {
                bool odd_nz = false;
                for (int j = 3; j < 6; ++j) if (uv[j] != 0) odd_nz = true;
                for (int j = 9; j < 12; ++j) if (uv[j] != 0) odd_nz = true;
                if (!odd_nz) return;
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 3; ++j) mpz_set_si(um[i][j], uv[i * 3 + j]);
                mpz_t* zv = new mpz_t[1]; mpz_init(*zv);
                kf_stage5a::eval_nf_deg3_mpz(*zv, um, W);
                if (mpz_sgn(*zv) == 0) { mpz_clear(*zv); delete[] zv; return; }
                CandU cu; std::memcpy(cu.uv, uv, sizeof(cu.uv));
                batch_u.push_back(cu);
                batch_x.push_back(zv);
            };

            i64 uv[12];
            for (int i = 0; i < 12; ++i) push_u(red[i]);
            for (int i = 0; i < 12; ++i)
                for (int j = i + 1; j < 12; ++j)
                    for (int s1 : {1, -1}) {
                        for (int c = 0; c < 12; ++c) uv[c] = red[i][c] + s1 * red[j][c];
                        push_u(uv);
                    }
            for (int i = 0; i < 12; ++i)
                for (int j = i + 1; j < 12; ++j)
                    for (int k = j + 1; k < 12; ++k)
                        for (int s1 : {1, -1})
                            for (int s2 : {1, -1}) {
                                for (int c = 0; c < 12; ++c) uv[c] = red[i][c] + s1 * red[j][c] + s2 * red[k][c];
                                push_u(uv);
                            }

            c_pts.fetch_add(batch_u.size(), std::memory_order_relaxed);
            kf_bernstein::batch_peel_1m(batch_x);

            for (size_t idx = 0; idx < batch_u.size() && !stop_scan.load(std::memory_order_relaxed) && !(first_hit && found.load(std::memory_order_relaxed)); ++idx) {
                int bl = int(mpz_sizeinbase(*batch_x[idx], 2));
                int cur_min = min_cof_b.load(std::memory_order_relaxed);
                while (bl < cur_min && !min_cof_b.compare_exchange_weak(cur_min, bl)) {}
                if (bl > cof_lim_bits) continue;
                c_cof.fetch_add(1, std::memory_order_relaxed);
                std::vector<u128> big;
                bool fok = kf_stage5a::factor_smooth_ecm_rec(*batch_x[idx], max_p_bits, 20000, ecm_B1, ecm_curves, big);
                if (std::getenv("MNT6_TRACE") && bl <= 285) {
                    std::fprintf(stderr, "  [trace] cof=%db fok=%d n_peeled=%zu max_peeled=%db\n",
                        bl, int(fok), big.size(), big.empty() ? 0 : int(128 - __builtin_clzll(u64(big.back()>>64) ? u64(big.back()>>64) : u64(big.back())) - (u64(big.back()>>64) ? 0 : 64)));
                }
                if (!fok) continue;
                c_fac.fetch_add(1, std::memory_order_relaxed);

                // Re-evaluate full N_f(u) and factor completely
                const i64* bu = batch_u[idx].uv;
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 3; ++j) mpz_set_si(um[i][j], bu[i * 3 + j]);
                kf_stage5a::eval_nf_deg3_mpz(nf_orig, um, W);
                std::vector<std::pair<u128, int>> pe;
                for (u128 bp : big) {
                    mpz_t pm; mpz_init_set_ui(pm, u64(bp >> 64)); mpz_mul_2exp(pm, pm, 64); mpz_add_ui(pm, pm, u64(bp));
                    if (mpz_divisible_p(nf_orig, pm)) {
                        int e = 0;
                        do { mpz_divexact(nf_orig, nf_orig, pm); ++e; } while (mpz_divisible_p(nf_orig, pm));
                        pe.push_back({bp, e});
                    }
                    mpz_clear(pm);
                }
                for (u32 p : g_small_primes) {
                    if (mpz_divisible_ui_p(nf_orig, p)) {
                        int e = 0;
                        do { mpz_divexact_ui(nf_orig, nf_orig, p); ++e; } while (mpz_divisible_ui_p(nf_orig, p));
                        pe.push_back({u128(p), e});
                        if (mpz_cmp_ui(nf_orig, 1) == 0) break;
                    }
                }
                if (mpz_cmp_ui(nf_orig, 1) > 0) {
                    std::vector<u128> med;
                    if (!kf_stage5a::factor_smooth_ecm_rec(nf_orig, 23, 65536, 0, 0, med)) continue;
                    std::sort(med.begin(), med.end());
                    for (size_t i = 0; i < med.size(); ) {
                        size_t j = i + 1; while (j < med.size() && med[j] == med[i]) ++j;
                        pe.push_back({med[i], int(j - i)});
                        i = j;
                    }
                }
                std::sort(pe.begin(), pe.end());
                std::vector<std::pair<u128, int>> merged;
                for (auto& kv : pe) {
                    if (!merged.empty() && merged.back().first == kv.first) merged.back().second += kv.second;
                    else merged.push_back(kv);
                }
                bool ok_split = true;
                for (const auto& [p128, e] : merged) {
                    u64 p7 = u64(p128 % 7);
                    if (p7 != 1 && p7 != 6) continue;
                    if (u64(p128 & 3) != 1) { ok_split = false; break; }
                }
                if (!ok_split) continue;
                c_spl.fetch_add(1, std::memory_order_relaxed);
                int cand_max_p = 0, cand_n_big = 0, cand_n_gt35 = 0, cand_sum_big = 0;
                for (const auto& [p128, e] : merged) {
                    u64 hi = u64(p128 >> 64), lo = u64(p128);
                    int pb = hi ? (128 - __builtin_clzll(hi)) : (64 - __builtin_clzll(lo));
                    if (pb > cand_max_p) cand_max_p = pb;
                    if (pb > 31) { ++cand_n_big; cand_sum_big += pb; }
                    if (pb > 35) ++cand_n_gt35;
                }
                std::lock_guard<std::mutex> lk(res_mu);
                bool better;
                if (!found.load()) better = true;
                else if (cand_max_p != best_max_p) better = cand_max_p < best_max_p;
                else if (cand_n_gt35 != best_n_gt35) better = cand_n_gt35 < best_n_gt35;
                else if (cand_sum_big != best_sum_big) better = cand_sum_big < best_sum_big;
                else better = cand_n_big < best_n_big;
                if (better) {
                    best_n_gt35 = cand_n_gt35;
                    best_sum_big = cand_sum_big;
                    best_bi = bi;
                    best_max_p = cand_max_p;
                    best_n_big = cand_n_big;
                    std::memcpy(best_u, bu, sizeof(best_u));
                    std::string sfac;
                    for (size_t i = 0; i < merged.size(); ++i) {
                        if (i) sfac.push_back(' ');
                        sfac += u128_to_str(merged[i].first) + ":" + std::to_string(merged[i].second);
                    }
                    best_fac = std::move(sfac);
                    found.store(true);
                }
                if (stop_bits > 0 && best_max_p <= stop_bits) stop_scan.store(true);
            }
            for (auto* z : batch_x) { mpz_clear(*z); delete[] z; }
        }
        mpz_clear(nf_orig);
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 3; ++j) mpz_clear(um[i][j]);
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker);
    for (auto& th : ths) th.join();

    if (std::getenv("MNT6_DEBUG")) {
        std::fprintf(stderr, "[5a_ball] bases=%d pts=%llu min_cof=%db cof_ok=%llu fac_ok=%llu spl_ok=%llu\n",
            n_bases, (unsigned long long)c_pts.load(), min_cof_b.load(),
            (unsigned long long)c_cof.load(), (unsigned long long)c_fac.load(),
            (unsigned long long)c_spl.load());
    }
    if (!found.load()) return 0;
    if (int(best_fac.size()) + 1 > out_fac_len) return -2;
    *out_base_idx = best_bi;
    std::memcpy(out_u, best_u, sizeof(best_u));
    std::memcpy(out_fac_buf, best_fac.c_str(), best_fac.size() + 1);
    return 1;
    } catch (...) {
        return -99;
    }
}
} // extern "C"
