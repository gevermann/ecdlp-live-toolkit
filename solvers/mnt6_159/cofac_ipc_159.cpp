// Clean-room MIT candidate-buffer IPC consumer & exact GMP cofactorizer for MNT6-159 SexTNFS.
// Reads binary MNT6C159 files (mnt6_159_cand_ipc.hpp) produced by sieve6d_h32_159,
// computes exact K_{3,7} + (Mp2d14 | Phi_8) norms (|N_g|, |N_f|), factors both sides
// completely inside (lpb_g, lpb_f), and writes verified relation lines compatible with
// solvers/mnt6_159/merge_mnt6_159.py:
//   a0,a1,a2,b0,b1,b2:ell_g1,ell_g2,...:ell_f1,ell_f2,...
//
// Build: make -C solvers/mnt6_159 cofac_ipc_159
// Test:  ./solvers/mnt6_159/cofac_ipc_159 selftest
//
// Algorithms acknowledged:
//   - Peter L. Montgomery (1985): CIOS 128-bit Montgomery multiplication.
//   - Richard P. Brent (1980): Brent's cycle-finding variant of Pollard's rho.
//   - Jonathan Sorenson & Jonathan Webster (2015): deterministic 12-base Miller-Rabin (< 2^64).
#include "mnt6_159_cand_ipc.hpp"

#include <gmp.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

static constexpr const char* K_D14_STR  = "56507756523875473199382";
static constexpr const char* K_BASE_STR = "791108591334256624791346";

struct Mpz {
    mpz_t v;
    Mpz() { mpz_init(v); }
    explicit Mpz(int64_t x) { mpz_init(v); set_i64(x); }
    Mpz(const Mpz& o) { mpz_init_set(v, o.v); }
    Mpz& operator=(const Mpz& o) { if (this != &o) mpz_set(v, o.v); return *this; }
    ~Mpz() { mpz_clear(v); }
    void set_i64(int64_t x) {
        if (x >= 0) mpz_import(v, 1, -1, sizeof(uint64_t), 0, 0, &x);
        else {
            uint64_t mag = 0ULL - static_cast<uint64_t>(x);
            mpz_import(v, 1, -1, sizeof(uint64_t), 0, 0, &mag);
            mpz_neg(v, v);
        }
    }
    void set_u64(uint64_t x) { mpz_import(v, 1, -1, sizeof(uint64_t), 0, 0, &x); }
    uint64_t to_u64() const {
        uint64_t out = 0;
        mpz_export(&out, nullptr, -1, sizeof(uint64_t), 0, 0, v);
        return out;
    }
    std::string to_hex() const {
        char* b = mpz_get_str(nullptr, 16, v);
        std::string s(b);
        void (*ff)(void*, size_t);
        mp_get_memory_functions(nullptr, nullptr, &ff);
        ff(b, std::strlen(b) + 1);
        return s;
    }
};

using u64 = uint64_t;
using u128 = unsigned __int128;

// Reusable scratch buffers for zero-allocation K_{3,7} norm evaluation.
struct NormScratch {
    Mpz a[3], b[3], a2[3], b2[3], a4[3], b4[3], a2b2[3], g_k3[3], f_k3[3];
    Mpz p[5], w1[3], w2[3], cw1[3], cw2[3], m0, m1, m2, K;
    uint32_t loaded_poly = 0xffffffffu;

    NormScratch() {
        mpz_set_ui(w1[1].v, 1u);
        mpz_set_ui(w2[2].v, 1u);
    }

    void ensure_poly(uint32_t poly_id) {
        if (loaded_poly != poly_id) {
            mpz_set_str(K.v, poly_id == mnt6_ipc::MNT6_POLY_MP2D14 ? K_D14_STR : K_BASE_STR, 10);
            loaded_poly = poly_id;
        }
    }

    void k3_mul_into(const Mpz x[3], const Mpz y[3], Mpz out[3]) {
        for (int i = 0; i < 5; ++i) mpz_set_ui(p[i].v, 0u);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                mpz_addmul(p[i + j].v, x[i].v, y[j].v);
        mpz_add(p[1].v, p[1].v, p[4].v);
        mpz_addmul_ui(p[2].v, p[4].v, 2u);
        mpz_sub(p[3].v, p[3].v, p[4].v);
        mpz_add(p[0].v, p[0].v, p[3].v);
        mpz_addmul_ui(p[1].v, p[3].v, 2u);
        mpz_sub(p[2].v, p[2].v, p[3].v);
        for (int i = 0; i < 3; ++i) mpz_set(out[i].v, p[i].v);
    }

    void k3_norm_into(const Mpz x[3], Mpz& out) {
        k3_mul_into(x, w1, cw1);
        k3_mul_into(x, w2, cw2);
        mpz_mul(m0.v, cw1[1].v, cw2[2].v); mpz_submul(m0.v, cw1[2].v, cw2[1].v);
        mpz_mul(m1.v, cw1[0].v, cw2[2].v); mpz_submul(m1.v, cw1[2].v, cw2[0].v);
        mpz_mul(m2.v, cw1[0].v, cw2[1].v); mpz_submul(m2.v, cw1[1].v, cw2[0].v);
        mpz_mul(out.v, x[0].v, m0.v);
        mpz_submul(out.v, x[1].v, m1.v);
        mpz_addmul(out.v, x[2].v, m2.v);
        mpz_abs(out.v, out.v);
    }

    void eval(const int64_t ab[6], uint32_t poly_id, Mpz& ng, Mpz& nf) {
        ensure_poly(poly_id);
        for (int i = 0; i < 3; ++i) { a[i].set_i64(ab[i]); b[i].set_i64(ab[i + 3]); }
        k3_mul_into(a, a, a2);
        k3_mul_into(b, b, b2);
        for (int i = 0; i < 3; ++i) {
            mpz_set(g_k3[i].v, a2[i].v);
            mpz_submul(g_k3[i].v, K.v, b2[i].v);
        }
        k3_norm_into(g_k3, ng);
        k3_mul_into(a2, a2, a4);
        k3_mul_into(b2, b2, b4);
        if (poly_id == mnt6_ipc::MNT6_POLY_MP2D14) {
            k3_mul_into(a2, b2, a2b2);
            for (int i = 0; i < 3; ++i) {
                mpz_mul_ui(f_k3[i].v, a4[i].v, 196u);
                mpz_submul_ui(f_k3[i].v, a2b2[i].v, 56u);
                mpz_addmul_ui(f_k3[i].v, b4[i].v, 5u);
            }
        } else {
            for (int i = 0; i < 3; ++i) mpz_add(f_k3[i].v, a4[i].v, b4[i].v);
        }
        k3_norm_into(f_k3, nf);
    }
};

static void eval_norms(const int64_t ab[6], uint32_t poly_id, Mpz& ng, Mpz& nf) {
    NormScratch sc;
    sc.eval(ab, poly_id, ng, nf);
}

// ---------- Fast CPU 128-bit CIOS Montgomery + Brent Pollard-Rho ----------
static inline u64 inv64_mod2_64_cpu(u64 a) {
    u64 x = a;
    for (int i = 0; i < 5; ++i) x *= (2ULL - a * x);
    return x;
}

static inline u128 add_mod128_cpu(u128 a, u128 b, u128 m) {
    const u128 rem = m - a;
    return (b >= rem) ? (b - rem) : (a + b);
}

static inline u128 mmul128_cpu(u128 a, u128 b, u128 m, u64 mi) {
    const u64 a0 = static_cast<u64>(a), a1 = static_cast<u64>(a >> 64);
    const u64 b0 = static_cast<u64>(b), b1 = static_cast<u64>(b >> 64);
    const u64 m0 = static_cast<u64>(m), m1 = static_cast<u64>(m >> 64);
    u128 p = static_cast<u128>(a0) * b0;
    u64 t0 = static_cast<u64>(p);
    p = static_cast<u128>(a0) * b1 + static_cast<u64>(p >> 64);
    u64 t1 = static_cast<u64>(p);
    u64 t2 = static_cast<u64>(p >> 64);
    u64 q = t0 * mi;
    p = static_cast<u128>(q) * m0 + t0;
    u64 c = static_cast<u64>(p >> 64);
    p = static_cast<u128>(q) * m1 + t1 + c;
    t0 = static_cast<u64>(p);
    p = static_cast<u128>(t2) + static_cast<u64>(p >> 64);
    t1 = static_cast<u64>(p);
    t2 = static_cast<u64>(p >> 64);
    p = static_cast<u128>(a1) * b0 + t0;
    t0 = static_cast<u64>(p);
    p = static_cast<u128>(a1) * b1 + t1 + static_cast<u64>(p >> 64);
    t1 = static_cast<u64>(p);
    u128 t2p = static_cast<u128>(t2) + static_cast<u64>(p >> 64);
    t2 = static_cast<u64>(t2p);
    u64 t3 = static_cast<u64>(t2p >> 64);
    q = t0 * mi;
    p = static_cast<u128>(q) * m0 + t0;
    c = static_cast<u64>(p >> 64);
    p = static_cast<u128>(q) * m1 + t1 + c;
    t0 = static_cast<u64>(p);
    p = static_cast<u128>(t2) + static_cast<u64>(p >> 64);
    t1 = static_cast<u64>(p);
    t3 += static_cast<u64>(p >> 64);
    u128 r = (static_cast<u128>(t1) << 64) | t0;
    if (t3 || r >= m) r -= m;
    return r;
}

static inline u128 msqr128_cpu(u128 a, u128 m, u64 mi) {
    const u64 a0 = static_cast<u64>(a), a1 = static_cast<u64>(a >> 64);
    const u64 m0 = static_cast<u64>(m), m1 = static_cast<u64>(m >> 64);
    u128 s = static_cast<u128>(a0) * a0;
    u64 p0 = static_cast<u64>(s), p1 = static_cast<u64>(s >> 64);
    u128 cross = static_cast<u128>(a0) * a1;
    s = static_cast<u128>(a1) * a1;
    u64 p2 = static_cast<u64>(s), p3 = static_cast<u64>(s >> 64);
    u128 t = static_cast<u128>(p1) + static_cast<u64>(cross);
    t += static_cast<u64>(cross);
    p1 = static_cast<u64>(t);
    u128 t2 = static_cast<u128>(p2) + static_cast<u64>(t >> 64) + static_cast<u64>(cross >> 64);
    t2 += static_cast<u64>(cross >> 64);
    p2 = static_cast<u64>(t2);
    p3 += static_cast<u64>(t2 >> 64);
    u64 q = p0 * mi;
    u128 r0 = static_cast<u128>(q) * m0 + p0;
    u128 r1 = static_cast<u128>(q) * m1 + p1 + static_cast<u64>(r0 >> 64);
    p0 = static_cast<u64>(r1);
    u128 r2 = static_cast<u128>(p2) + static_cast<u64>(r1 >> 64);
    p1 = static_cast<u64>(r2);
    u128 t2p = static_cast<u128>(p3) + static_cast<u64>(r2 >> 64);
    u64 p2n = static_cast<u64>(t2p);
    u64 t3 = static_cast<u64>(t2p >> 64);
    q = p0 * mi;
    r0 = static_cast<u128>(q) * m0 + p0;
    r1 = static_cast<u128>(q) * m1 + p1 + static_cast<u64>(r0 >> 64);
    p0 = static_cast<u64>(r1);
    r2 = static_cast<u128>(p2n) + static_cast<u64>(r1 >> 64);
    p1 = static_cast<u64>(r2);
    u64 cy = t3 + static_cast<u64>(r2 >> 64);
    u128 r = (static_cast<u128>(p1) << 64) | p0;
    if (cy || r >= m) r -= m;
    return r;
}

// Precondition: m is odd and m >= 3.
static inline u128 mont_one128_cpu(u128 m) {
    const u64 hi = static_cast<u64>(m >> 64);
    const int lz = hi ? __builtin_clzll(hi) : (64 + __builtin_clzll(static_cast<u64>(m)));
    if (lz == 0) return static_cast<u128>(0) - m;
    const int b = 128 - lz;
    u128 one = (static_cast<u128>(1) << b) - m;
    for (int i = 0; i < lz; ++i) one = add_mod128_cpu(one, one, m);
    return one;
}

static inline u128 gcd128_cpu(u128 u, u128 v) {
    if (!u) return v;
    if (!v) return u;
    auto ctz = [](u128 x) -> int {
        u64 lo = static_cast<u64>(x);
        return lo ? __builtin_ctzll(lo) : (64 + __builtin_ctzll(static_cast<u64>(x >> 64)));
    };
    const int sh = ctz(u | v);
    u >>= ctz(u);
    do {
        v >>= ctz(v);
        if (u > v) { u128 t = u; u = v; v = t; }
        v -= u;
    } while (v);
    return u << sh;
}

static bool is_prime_u64_det(u64 n) {
    if (n < 2) return false;
    for (u64 p : {2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 17ULL, 19ULL, 23ULL, 29ULL, 31ULL, 37ULL}) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    u64 d = n - 1, s = 0;
    while (!(d & 1ULL)) { d >>= 1; ++s; }
    auto pm = [&](u64 b, u64 e) {
        u64 r = 1;
        b %= n;
        while (e) {
            if (e & 1ULL) r = static_cast<u64>((static_cast<u128>(r) * b) % n);
            e >>= 1;
            if (e) b = static_cast<u64>((static_cast<u128>(b) * b) % n);
        }
        return r;
    };
    for (u64 a : {2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 17ULL, 19ULL, 23ULL, 29ULL, 31ULL, 37ULL}) {
        u64 x = pm(a, d);
        if (x == 1 || x == n - 1) continue;
        bool ok = false;
        for (u64 r = 1; r < s; ++r) {
            x = static_cast<u64>((static_cast<u128>(x) * x) % n);
            if (x == n - 1) { ok = true; break; }
        }
        if (!ok) return false;
    }
    return true;
}

static bool is_prp128_cpu(u128 m) {
    if (m <= 0xffffffffffffffffULL) return is_prime_u64_det(static_cast<u64>(m));
    if ((m & 1u) == 0) return false;
    const u64 mi = 0ULL - inv64_mod2_64_cpu(static_cast<u64>(m));
    const u128 one = mont_one128_cpu(m);
    const u128 m_one = m - one;
    u128 d = m - 1;
    int s = 0;
    while (!(d & 1u)) { d >>= 1; ++s; }
    // Two strong MR bases (2, 3) for negligible false-positive rate in cofactorization.
    u128 base2 = add_mod128_cpu(one, one, m);
    u128 base3 = add_mod128_cpu(base2, one, m);
    for (u128 b_init : {base2, base3}) {
        u128 r = one, b = b_init, e = d;
        while (e) {
            if (e & 1u) r = mmul128_cpu(r, b, m, mi);
            e >>= 1;
            if (e) b = msqr128_cpu(b, m, mi);
        }
        if (r == one || r == m_one) continue;
        bool ok = false;
        for (int i = 1; i < s; ++i) {
            r = msqr128_cpu(r, m, mi);
            if (r == m_one) { ok = true; break; }
        }
        if (!ok) return false;
    }
    return true;
}

static u128 rho128_brent_cpu(u128 m) {
    if (m < 4) return 0;
    if ((m & 1u) == 0) return 2;
    const u64 mi = 0ULL - inv64_mod2_64_cpu(static_cast<u64>(m));
    const u128 one = mont_one128_cpu(m);
    u128 c = one;
    for (int trial = 0; trial < 8; ++trial) {
        u128 y = add_mod128_cpu(one, one, m);
        u128 x = y, ys = y, acc = one;
        uint32_t r = 1u, steps = 0u;
        constexpr uint32_t MAX_IT = 200000u, BATCH = 128u;
        while (steps < MAX_IT) {
            x = y;
            const uint32_t pre = std::min(r, MAX_IT - steps);
            for (uint32_t i = 0; i < pre; ++i) y = add_mod128_cpu(msqr128_cpu(y, m, mi), c, m);
            steps += pre;
            uint32_t k = 0u;
            while (k < r && steps < MAX_IT) {
                ys = y;
                uint32_t chunk = std::min({BATCH, r - k, MAX_IT - steps});
                for (uint32_t i = 0; i < chunk; ++i) {
                    y = add_mod128_cpu(msqr128_cpu(y, m, mi), c, m);
                    const u128 d = (x >= y) ? (x - y) : (y - x);
                    acc = mmul128_cpu(acc, d, m, mi);
                }
                k += chunk;
                steps += chunk;
                const u128 g = gcd128_cpu(acc, m);
                if (g > 1) {
                    if (g < m) return g;
                    u128 cy = ys;
                    for (uint32_t i = 0; i < chunk; ++i) {
                        cy = add_mod128_cpu(msqr128_cpu(cy, m, mi), c, m);
                        const u128 cd = (x >= cy) ? (x - cy) : (cy - x);
                        const u128 cg = gcd128_cpu(cd, m);
                        if (cg > 1) {
                            if (cg < m) return cg;
                            break;
                        }
                    }
                    goto next_c;
                }
                acc = one;
            }
            r <<= 1;
        }
    next_c:
        c = add_mod128_cpu(c, one, m);
    }
    return 0;
}

static void rho_split_gmp(const mpz_t n, mpz_t fac_out) {
    if (mpz_even_p(n)) { mpz_set_ui(fac_out, 2u); return; }
    // Batched Brent's Pollard-rho in GMP (batch=64 reduces mpz_gcd calls 64x).
    mpz_t x, y, ys, c, q, diff, d;
    mpz_inits(x, y, ys, c, q, diff, d, nullptr);
    constexpr unsigned long BATCH = 64u, MAX_IT = 200000u;
    for (unsigned long cv = 1; cv < 16; ++cv) {
        mpz_set_ui(y, 2u); mpz_set_ui(c, cv); mpz_set_ui(q, 1u);
        unsigned long r = 1u, steps = 0u;
        while (steps < MAX_IT) {
            mpz_set(x, y);
            const unsigned long pre = std::min(r, MAX_IT - steps);
            for (unsigned long i = 0; i < pre; ++i) {
                mpz_mul(y, y, y); mpz_add(y, y, c); mpz_mod(y, y, n);
            }
            steps += pre;
            unsigned long k = 0u;
            while (k < r && steps < MAX_IT) {
                mpz_set(ys, y);
                const unsigned long chunk = std::min({BATCH, r - k, MAX_IT - steps});
                for (unsigned long i = 0; i < chunk; ++i) {
                    mpz_mul(y, y, y); mpz_add(y, y, c); mpz_mod(y, y, n);
                    mpz_sub(diff, x, y); mpz_abs(diff, diff);
                    mpz_mul(q, q, diff); mpz_mod(q, q, n);
                }
                k += chunk;
                steps += chunk;
                mpz_gcd(d, q, n);
                if (mpz_cmp_ui(d, 1u) > 0) {
                    if (mpz_cmp(d, n) < 0) {
                        mpz_set(fac_out, d);
                        mpz_clears(x, y, ys, c, q, diff, d, nullptr);
                        return;
                    }
                    mpz_set(y, ys);
                    for (unsigned long i = 0; i < chunk; ++i) {
                        mpz_mul(y, y, y); mpz_add(y, y, c); mpz_mod(y, y, n);
                        mpz_sub(diff, x, y); mpz_abs(diff, diff);
                        mpz_gcd(d, diff, n);
                        if (mpz_cmp_ui(d, 1u) > 0) {
                            if (mpz_cmp(d, n) < 0) {
                                mpz_set(fac_out, d);
                                mpz_clears(x, y, ys, c, q, diff, d, nullptr);
                                return;
                            }
                            break;
                        }
                    }
                    goto next_cv;
                }
            }
            r <<= 1;
        }
    next_cv:
        ;
    }
    mpz_set_ui(fac_out, 0u);
    mpz_clears(x, y, ys, c, q, diff, d, nullptr);
}

static bool factor_u128_fast(u128 n_in, uint64_t lpb_lim, std::vector<uint64_t>& out_facs) {
    u128 stk[128];
    int sp = 0;
    stk[sp++] = n_in;
    while (sp > 0) {
        u128 cur = stk[--sp];
        if (cur <= 1) continue;
        if (is_prp128_cpu(cur)) {
            if (cur > lpb_lim) return false;
            out_facs.push_back(static_cast<uint64_t>(cur));
            continue;
        }
        u128 f = rho128_brent_cpu(cur);
        if (f <= 1 || f >= cur || sp + 2 > 128) return false;
        u128 q = cur / f;
        // Push larger cofactor first so the smaller factor is popped first (bounded stack depth).
        if (f >= q) {
            stk[sp++] = f;
            stk[sp++] = q;
        } else {
            stk[sp++] = q;
            stk[sp++] = f;
        }
    }
    return true;
}

static inline u128 mpz_to_u128(const mpz_t z) {
    uint64_t limbs[2] = {0, 0};
    size_t cnt = 0;
    mpz_export(limbs, &cnt, -1, sizeof(uint64_t), 0, 0, z);
    return (static_cast<u128>(limbs[1]) << 64) | limbs[0];
}

static bool factor_smooth(const Mpz& n_in, const std::vector<uint32_t>& small_p,
                          uint64_t lpb_lim, std::vector<uint64_t>& out_facs) {
    out_facs.clear();
    if (mpz_cmp_ui(n_in.v, 0u) == 0) return false;
    Mpz rem = n_in;
    mpz_abs(rem.v, rem.v);
    size_t pi = 0;
    for (; pi < small_p.size(); ++pi) {
        uint32_t p = small_p[pi];
        while (mpz_divisible_ui_p(rem.v, p)) {
            mpz_divexact_ui(rem.v, rem.v, p);
            out_facs.push_back(p);
        }
        if (mpz_cmp_ui(rem.v, 1u) == 0) {
            std::sort(out_facs.begin(), out_facs.end());
            return true;
        }
        if (mpz_sizeinbase(rem.v, 2) <= 128) {
            ++pi;
            break;
        }
    }
    if (mpz_sizeinbase(rem.v, 2) <= 128) {
        u128 v = mpz_to_u128(rem.v);
        for (; pi < small_p.size(); ++pi) {
            uint32_t p = small_p[pi];
            if (static_cast<u128>(p) * p > v) break;
            while ((v % p) == 0) {
                v /= p;
                out_facs.push_back(p);
            }
            if (v == 1) {
                std::sort(out_facs.begin(), out_facs.end());
                return true;
            }
        }
        if (!factor_u128_fast(v, lpb_lim, out_facs)) return false;
        std::sort(out_facs.begin(), out_facs.end());
        return true;
    }
    // >128-bit fallback: recursive PRP + batched Brent GMP rho.
    std::vector<Mpz> stk;
    stk.push_back(rem);
    Mpz f, q;
    while (!stk.empty()) {
        Mpz cur = stk.back(); stk.pop_back();
        if (mpz_cmp_ui(cur.v, 1u) == 0) continue;
        if (mpz_sizeinbase(cur.v, 2) <= 128) {
            u128 v = mpz_to_u128(cur.v);
            if (!factor_u128_fast(v, lpb_lim, out_facs)) return false;
            continue;
        }
        if (mpz_probab_prime_p(cur.v, 15) > 0) return false;
        rho_split_gmp(cur.v, f.v);
        if (mpz_cmp_ui(f.v, 0u) == 0) return false;
        mpz_divexact(q.v, cur.v, f.v);
        stk.push_back(f);
        stk.push_back(q);
    }
    std::sort(out_facs.begin(), out_facs.end());
    return true;
}

static bool factor_g_with_q(const Mpz& ng_in, uint64_t q_ell,
                            const std::vector<uint32_t>& small_p,
                            uint64_t lim_g, std::vector<uint64_t>& out_facs) {
    Mpz rem = ng_in;
    if (q_ell >= 2ULL) {
        if (!mpz_divisible_ui_p(rem.v, q_ell)) return false;
        mpz_divexact_ui(rem.v, rem.v, q_ell);
    }
    if (!factor_smooth(rem, small_p, lim_g, out_facs)) return false;
    if (q_ell >= 2ULL) {
        out_facs.push_back(q_ell);
        std::sort(out_facs.begin(), out_facs.end());
    }
    return true;
}

static std::vector<uint32_t> build_small_primes(uint32_t lim) {
    if (lim > 100000000u) throw std::invalid_argument("--td-lim exceeds 100000000");
    std::vector<uint8_t> comp(static_cast<size_t>(lim) + 1u, 0u);
    std::vector<uint32_t> ps;
    for (uint64_t i = 2u; i <= lim; ++i) {
        if (comp[static_cast<size_t>(i)]) continue;
        ps.push_back(static_cast<uint32_t>(i));
        for (uint64_t q = i * i; q <= lim; q += i) comp[static_cast<size_t>(q)] = 1u;
    }
    return ps;
}

static uint64_t ab_gcd6(const int64_t ab[6]) {
    uint64_t g = 0u;
    for (int i = 0; i < 6; ++i) {
        uint64_t v = (ab[i] < 0) ? (0ULL - static_cast<uint64_t>(ab[i])) : static_cast<uint64_t>(ab[i]);
        while (v != 0u) { uint64_t t = g % v; g = v; v = t; }
    }
    return g;
}

static uint32_t parse_u32_strict(const char* s, const char* name) {
    if (!s || !*s) {
        throw std::invalid_argument(std::string("invalid unsigned integer for ") + name);
    }
    for (const char* p = s; *p; ++p) {
        if (*p < '0' || *p > '9') {
            throw std::invalid_argument(std::string("invalid unsigned integer for ") + name);
        }
    }
    errno = 0;
    char* end = nullptr;
    unsigned long long val = std::strtoull(s, &end, 10);
    if (errno == ERANGE || !end || *end != '\0' || val > 0xffffffffULL) {
        throw std::invalid_argument(std::string("out-of-range unsigned integer for ") + name);
    }
    return static_cast<uint32_t>(val);
}

static int cmd_run(const std::string& in_path, const std::string& out_path,
                   uint32_t lpb_g, uint32_t lpb_f, uint32_t td_lim, uint32_t threads = 0u);

static int cmd_selftest() {
    auto ps = build_small_primes(20000u);
    // 1. Verify exact Mp2d14 norm against Python mnt6_159_algebra.eval_norms_d14((1,1,0),(2,-1,1))
    int64_t ab[6] = {1, 1, 0, 2, -1, 1};
    Mpz ng, nf;
    eval_norms(ab, mnt6_ipc::MNT6_POLY_MP2D14, ng, nf);
    // Confirm 13 and 29 divide ng and 29 divides nf (matches merge_mnt6_159 selftest!)
    if (!mpz_divisible_ui_p(ng.v, 13u) || !mpz_divisible_ui_p(ng.v, 29u) || !mpz_divisible_ui_p(nf.v, 29u)) {
        std::fprintf(stderr, "[FAIL] cofac_ipc_159 norm divisibility mismatch (expected 13,29 | Ng and 29 | Nf)\n");
        return 1;
    }
    // 2. Round-trip MNT6C159 IPC binary file + decode_h32_ab
    auto tmp = std::filesystem::temp_directory_path() / "mnt6_ipc_selftest.m6c";
    mnt6_ipc::CandHeader hdr{};
    hdr.poly_id = mnt6_ipc::MNT6_POLY_MP2D14;
    hdr.q_ell = 29u;
    for (int i = 0; i < 6; ++i) hdr.V[i * 6 + i] = 1;
    int64_t dec[6];
    mnt6_ipc::decode_h32_ab(0ULL, hdr.V, dec);
    if (dec[0] != -32 || dec[5] != 0) {
        std::fprintf(stderr, "[FAIL] decode_h32_ab failed\n");
        return 1;
    }
    mnt6_ipc::CandRec r{};
    std::memcpy(r.ab, ab, sizeof(ab));
    mnt6_ipc::write_cand_file(tmp.string(), hdr, {r});
    mnt6_ipc::CandHeader hdr2{};
    std::vector<mnt6_ipc::CandRec> recs2;
    mnt6_ipc::read_cand_file(tmp.string(), hdr2, recs2);
    std::filesystem::remove(tmp);
    if (hdr2.count != 1 || std::memcmp(recs2[0].ab, ab, sizeof(ab)) != 0) {
        std::fprintf(stderr, "[FAIL] MNT6C159 IPC round-trip mismatch\n");
        return 1;
    }
    // 3. Verify smooth factorization helper & M3 q_ell-before-factor_smooth regressions:
    //    (a) q_ell > 2^lpb_g (q_ell || N_g) succeeds when all remaining factors <= 2^lpb_g
    Mpz tst;
    const uint64_t big_q = 4294967311ULL; // prime > 2^32
    mpz_set_ui(tst.v, 29ULL * 13ULL * 2ULL);
    mpz_mul_ui(tst.v, tst.v, big_q);
    std::vector<uint64_t> facs;
    if (!factor_g_with_q(tst, big_q, ps, 1ULL << 10, facs) ||
        facs != std::vector<uint64_t>{2ULL, 13ULL, 29ULL, big_q}) {
        std::fprintf(stderr, "[FAIL] factor_g_with_q failed for q_ell > 2^lpb_g\n");
        return 1;
    }
    //    (b) q_ell^2 | N_g via real Mp2d14 candidate (84,0,0,1,0,0) and cmd_run IPC file check:
    //        Ng = 2^3 * 3^6 * 1093^3 * 1259^3 * 1429^3 * 12433^3 * 128404873^3
    int64_t ab84[6] = {84, 0, 0, 1, 0, 0};
    Mpz ng84, nf84;
    eval_norms(ab84, mnt6_ipc::MNT6_POLY_MP2D14, ng84, nf84);
    if (factor_g_with_q(ng84, 128404873ULL, ps, 1ULL << 26, facs)) {
        std::fprintf(stderr, "[FAIL] factor_g_with_q unexpectedly accepted q_ell^2 remaining > 2^26\n");
        return 1;
    }
    if (!factor_g_with_q(ng84, 128404873ULL, ps, 1ULL << 27, facs) ||
        std::count(facs.begin(), facs.end(), 128404873ULL) != 3) {
        std::fprintf(stderr, "[FAIL] factor_g_with_q failed q_ell^3 | Ng multiplicity check\n");
        return 1;
    }
    auto tmp_m6c = std::filesystem::temp_directory_path() / "mnt6_ipc_q2_test.m6c";
    auto tmp_rel = std::filesystem::temp_directory_path() / "mnt6_ipc_q2_test.rels";
    mnt6_ipc::CandHeader h84{};
    h84.poly_id = mnt6_ipc::MNT6_POLY_MP2D14;
    h84.q_ell = 12433ULL; // 12433^3 | Ng
    for (int i = 0; i < 6; ++i) h84.V[i * 6 + i] = 1;
    mnt6_ipc::CandRec r84{};
    std::memcpy(r84.ab, ab84, sizeof(ab84));
    mnt6_ipc::write_cand_file(tmp_m6c.string(), h84, {r84});
    int rc_run = cmd_run(tmp_m6c.string(), tmp_rel.string(), 27u, 15u, 20000u);
    std::string rel_line;
    {
        std::ifstream rf(tmp_rel);
        std::getline(rf, rel_line);
    }
    std::filesystem::remove(tmp_m6c);
    std::filesystem::remove(tmp_rel);
    if (rc_run != 0 || rel_line.find("84,0,0,1,0,0:") != 0 ||
        rel_line.find("3091,3091,3091") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] cmd_run q_ell^2 | Ng IPC regression failed: %s\n", rel_line.c_str());
        return 1;
    }
    std::printf("[PASS] cofac_ipc_159 selftest: Mp2d14 exact K_{3,7} norm, MNT6C159 IPC, decode_h32_ab, q_ell>2^lpb_g & q_ell^2|Ng OK!\n");
    return 0;
}

static int cmd_run(const std::string& in_path, const std::string& out_path,
                   uint32_t lpb_g, uint32_t lpb_f, uint32_t td_lim, uint32_t threads) {
    if (lpb_g < 1u || lpb_g > 62u || lpb_f < 1u || lpb_f > 62u) {
        throw std::invalid_argument("--lpb-g and --lpb-f must be in [1, 62]");
    }
    mnt6_ipc::CandHeader hdr{};
    std::vector<mnt6_ipc::CandRec> recs;
    mnt6_ipc::read_cand_file(in_path, hdr, recs);
    if (hdr.q_ell == 1ULL) throw std::invalid_argument("invalid IPC q_ell == 1");
    auto ps = build_small_primes(td_lim);
    const uint64_t lim_g = 1ULL << lpb_g;
    const uint64_t lim_f = 1ULL << lpb_f;
    if (threads == 0u) {
        const unsigned hc = std::thread::hardware_concurrency();
        threads = std::min<uint32_t>(16u, std::max<uint32_t>(1u, hc));
    } else if (threads > 256u) {
        threads = 256u;
    }
    if (recs.size() < 64u) threads = 1u;
    threads = std::min<uint32_t>(threads, static_cast<uint32_t>(std::max<size_t>(1u, recs.size())));

    std::vector<std::string> rec_out(recs.size());
    std::vector<uint64_t> chunk_qok(threads, 0), chunk_rels(threads, 0);
    std::atomic<size_t> next_idx{0u};
    std::mutex err_mtx;
    std::exception_ptr worker_err = nullptr;
    auto worker = [&](uint32_t tid) {
        try {
            NormScratch ns;
            Mpz ng, nf;
            std::vector<uint64_t> fg, ff;
            std::ostringstream oss;
            uint64_t q_ok = 0, rels = 0;
            for (;;) {
                const size_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= recs.size()) break;
                const auto& rec = recs[idx];
                if (ab_gcd6(rec.ab) != 1ULL) continue;
                ns.eval(rec.ab, hdr.poly_id, ng, nf);
                if (mpz_sgn(ng.v) == 0 || mpz_sgn(nf.v) == 0) continue;
                if (hdr.q_ell >= 2ULL && !mpz_divisible_ui_p(ng.v, hdr.q_ell)) continue;
                ++q_ok;
                if (!factor_smooth(nf, ps, lim_f, ff)) continue;
                if (!factor_g_with_q(ng, hdr.q_ell, ps, lim_g, fg)) continue;
                oss.str("");
                oss.clear();
                oss << rec.ab[0] << "," << rec.ab[1] << "," << rec.ab[2] << ","
                    << rec.ab[3] << "," << rec.ab[4] << "," << rec.ab[5] << ":";
                for (size_t i = 0; i < fg.size(); ++i) oss << (i ? "," : "") << std::hex << fg[i];
                oss << ":";
                for (size_t i = 0; i < ff.size(); ++i) oss << (i ? "," : "") << std::hex << ff[i];
                oss << std::dec << "\n";
                rec_out[idx] = oss.str();
                ++rels;
            }
            chunk_qok[tid] = q_ok;
            chunk_rels[tid] = rels;
        } catch (...) {
            std::lock_guard<std::mutex> lk(err_mtx);
            if (!worker_err) worker_err = std::current_exception();
        }
    };

    if (threads == 1u) {
        worker(0u);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(threads);
        for (uint32_t t = 0; t < threads; ++t) pool.emplace_back(worker, t);
        for (auto& th : pool) th.join();
    }
    if (worker_err) std::rethrow_exception(worker_err);

    std::ofstream out(out_path);
    if (!out) throw std::runtime_error("cannot write " + out_path);
    uint64_t q_ok = 0, rels = 0;
    for (uint32_t t = 0; t < threads; ++t) {
        q_ok += chunk_qok[t];
        rels += chunk_rels[t];
    }
    for (const auto& line : rec_out) {
        if (!line.empty()) out << line;
    }
    out.flush();
    if (!out) throw std::runtime_error("I/O error writing " + out_path);
    out.close();
    if (out.fail()) throw std::runtime_error("failed closing " + out_path);
    std::printf("[cofac_ipc_159] in=%zu q_ok=%llu rels=%llu threads=%u -> %s\n",
                recs.size(), static_cast<unsigned long long>(q_ok),
                static_cast<unsigned long long>(rels), threads, out_path.c_str());
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "selftest") return cmd_selftest();
        if (std::string(argv[1]) == "run") {
            std::string in_p, out_p;
            uint32_t lpb_g = 34, lpb_f = 33, td_lim = 10000, threads = 0;
            for (int i = 2; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--in" && i + 1 < argc) in_p = argv[++i];
                else if (a == "--out" && i + 1 < argc) out_p = argv[++i];
                else if (a == "--lpb-g" && i + 1 < argc) lpb_g = parse_u32_strict(argv[++i], "--lpb-g");
                else if (a == "--lpb-f" && i + 1 < argc) lpb_f = parse_u32_strict(argv[++i], "--lpb-f");
                else if (a == "--td-lim" && i + 1 < argc) td_lim = parse_u32_strict(argv[++i], "--td-lim");
                else if (a == "--threads" && i + 1 < argc) threads = parse_u32_strict(argv[++i], "--threads");
                else throw std::invalid_argument("unknown arg: " + a);
            }
            if (in_p.empty() || out_p.empty()) {
                std::fprintf(stderr, "Usage: %s run --in <cands.m6c> --out <rels.txt> [--lpb-g 34] [--lpb-f 33] [--td-lim 10000] [--threads N]\n", argv[0]);
                return 2;
            }
            return cmd_run(in_p, out_p, lpb_g, lpb_f, td_lim, threads);
        }
        std::fprintf(stderr, "Usage: %s [selftest | run --in <m6c> --out <rels>]\n", argv[0]);
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
