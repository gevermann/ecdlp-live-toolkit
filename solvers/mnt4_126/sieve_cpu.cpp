// Clean-room MIT multi-threaded CPU Phase-B descent helpers for MNT4-126 STNFS:
//   1. stage5a_search: 12-core balanced 4D LLL over F_{p^4} to find a smooth g-side split
//   2. stage5b_sieve:  12-core 4D special-q line-sieve over (i0, i1, i2, i3) for descent
//
// Build:
//   clang++ -O3 -std=c++20 -mcpu=native -pthread -shared -fPIC sieve_cpu.cpp -o libsieve_mnt4.dylib
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <numeric>
#ifdef USE_GMP
#include <gmp.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i64 = int64_t;
using u128 = unsigned __int128;
using i128 = __int128;

// MNT4-126 constants
static constexpr u128 P_MOD = ((u128)0x33596ba8606bb014ULL << 64) | 0xd1f9f66e65d97751ULL;
static constexpr i64 X_PARAM = -8261653936315654576LL;

// ---------------- 126-bit F_p / F_{p^2} / F_{p^4} arithmetic (for Stage 5A) ----------------
static inline u128 fp_add(u128 a, u128 b) { u128 s = a + b; return s >= P_MOD ? s - P_MOD : s; }
static inline u128 fp_sub(u128 a, u128 b) { return a >= b ? a - b : a + P_MOD - b; }
static inline u128 fp_neg(u128 a) { return a ? P_MOD - a : 0; }
static inline u128 fp_mul(u128 a, u128 b) {
    u64 a0 = (u64)a, a1 = (u64)(a >> 64);
    u64 b0 = (u64)b, b1 = (u64)(b >> 64);
    u128 p0 = (u128)a0 * b0, p1 = (u128)a0 * b1, p2 = (u128)a1 * b0, p3 = (u128)a1 * b1;
    u128 mid = (p0 >> 64) + (u64)p1 + (u64)p2;
    u128 lo = (u64)p0 | (mid << 64);
    u128 hi = p3 + (p1 >> 64) + (p2 >> 64) + (mid >> 64);
    u128 rem = hi;
    while (rem >= P_MOD) rem -= P_MOD;
    for (int i = 127; i >= 0; i--) {
        rem <<= 1;
        if ((lo >> i) & 1u) rem |= 1u;
        if (rem >= P_MOD) rem -= P_MOD;
    }
    return rem;
}
static u128 fp_pow(u128 a, u128 e) {
    u128 r = 1;
    while (e) { if (e & 1u) r = fp_mul(r, a); a = fp_mul(a, a); e >>= 1; }
    return r;
}
static inline u128 fp_inv(u128 a) { return fp_pow(a, P_MOD - 2); }
struct Fp2 { u128 c0, c1; };
static inline Fp2 fp2_add(Fp2 a, Fp2 b) { return {fp_add(a.c0, b.c0), fp_add(a.c1, b.c1)}; }
static inline Fp2 fp2_mul(Fp2 a, Fp2 b) {
    u128 t0 = fp_mul(a.c0, b.c0), t1 = fp_mul(a.c1, b.c1);
    u128 t2 = fp_mul(fp_add(a.c0, a.c1), fp_add(b.c0, b.c1));
    u128 t1_7 = fp_add(fp_add(fp_add(t1, t1), fp_add(t1, t1)), fp_add(fp_add(t1, t1), t1));
    return {fp_add(t0, t1_7), fp_sub(t2, t0)};
}
static inline Fp2 fp2_conj(Fp2 a) { return {fp_add(a.c0, a.c1), fp_neg(a.c1)}; }
static inline Fp2 fp2_inv(Fp2 a) {
    u128 a00 = fp_mul(a.c0, a.c0), a01 = fp_mul(a.c0, a.c1), a11 = fp_mul(a.c1, a.c1);
    u128 a11_7 = fp_add(fp_add(fp_add(a11, a11), fp_add(a11, a11)), fp_add(fp_add(a11, a11), a11));
    u128 in = fp_inv(fp_sub(fp_add(a00, a01), a11_7));
    Fp2 c = fp2_conj(a);
    return {fp_mul(c.c0, in), fp_mul(c.c1, in)};
}
struct Fp4 { Fp2 u0, u1; };
static inline Fp4 fp4_mul(Fp4 a, Fp4 b, Fp2 xtau) {
    return {fp2_add(fp2_mul(a.u0, b.u0), fp2_mul(fp2_mul(a.u1, b.u1), xtau)),
            fp2_add(fp2_mul(a.u0, b.u1), fp2_mul(a.u1, b.u0))};
}

// Exact 8D Minkowski embedding of L_f = Q(w, x) in R^8 (4 complex conjugate pairs)
static double g_emb[8][8];
static std::once_flag g_emb_once;

static void init_minkowski_emb() {
    std::call_once(g_emb_once, []() {
    double s29 = std::sqrt(29.0);
    double ws[2] = {0.5 * (1.0 + s29), 0.5 * (1.0 - s29)};
    double s3_2 = 0.5 * std::sqrt(3.0);
    // For each K2 embedding k in {0,1}: tau_k = 17 - 5*w_k > 0.
    // Roots of x^4 + tau_k x^2 + tau_k^2 = 0 are +-sqrt(tau_k)*exp(+-i*pi/3), +-sqrt(tau_k)*exp(+-2i*pi/3).
    // Two non-conjugate roots per k: r+ = sqrt(tau_k)*(0.5 + i*sqrt(3)/2), r- = sqrt(tau_k)*(-0.5 + i*sqrt(3)/2).
    int row = 0;
    for (int k = 0; k < 2; k++) {
        double w = ws[k];
        double st = std::sqrt(17.0 - 5.0 * w);
        double xr[2] = {0.5 * st, -0.5 * st};
        double xi[2] = {s3_2 * st, s3_2 * st};
        for (int s = 0; s < 2; s++) {
            double pr = 1.0, pi = 0.0;
            for (int j = 0; j < 4; j++) {
                g_emb[row][2 * j] = pr;
                g_emb[row][2 * j + 1] = pr * w;
                g_emb[row + 1][2 * j] = pi;
                g_emb[row + 1][2 * j + 1] = pi * w;
                double npr = pr * xr[s] - pi * xi[s];
                double npi = pr * xi[s] + pi * xr[s];
                pr = npr; pi = npi;
            }
            row += 2;
        }
    }
    });
}

// Fast 8D LLL on 128-bit integer basis using exact Minkowski embedding of L_f
static void lll_8d(i128 B[8][8]) {
    double E[8][8], Bo[8][8], mu[8][8], Bn[8];
    auto emb_row = [&](int i) {
        double bd[8];
        for (int m = 0; m < 8; m++) bd[m] = (double)B[i][m];
        for (int t = 0; t < 8; t++) {
            double s = 0.0;
            for (int m = 0; m < 8; m++) s += g_emb[t][m] * bd[m];
            E[i][t] = s;
        }
    };
    auto gs_one = [&](int i) {
        double v[8];
        for (int t = 0; t < 8; t++) v[t] = E[i][t];
        for (int j = 0; j < i; j++) {
            double dp = 0.0;
            for (int t = 0; t < 8; t++) dp += v[t] * Bo[j][t];
            double m = dp / Bn[j]; mu[i][j] = m;
            for (int t = 0; t < 8; t++) v[t] -= m * Bo[j][t];
        }
        double nrm = 1e-30;
        for (int t = 0; t < 8; t++) { Bo[i][t] = v[t]; nrm += v[t] * v[t]; }
        Bn[i] = nrm;
    };
    for (int pass = 0; pass < 4; pass++) {
        for (int i = 0; i < 8; i++) emb_row(i);
        gs_one(0);
        int gs_valid = 0;
        int k = 1, iter = 0, changes = 0;
        while (k < 8 && iter < 1500) {
            iter++;
            while (gs_valid < k) { gs_valid++; gs_one(gs_valid); }
            for (int j = k - 1; j >= 0; j--) {
                if (std::fabs(mu[k][j]) > 0.501) {
                    double m = mu[k][j];
                    if (m > 1e28) m = 1e28; else if (m < -1e28) m = -1e28;
                    i128 qr = (i128)std::nearbyint(m);
                    if (qr != 0) {
                        double qd = (double)qr;
                        for (int t = 0; t < 8; t++) B[k][t] -= qr * B[j][t];
                        if (pass <= 1 || std::fabs(qd) > 1e3) {
                            emb_row(k);
                            gs_one(k);
                        } else {
                            for (int t = 0; t < 8; t++) E[k][t] -= qd * E[j][t];
                            mu[k][j] -= qd;
                            for (int i = 0; i < j; i++) mu[k][i] -= qd * mu[j][i];
                        }
                        changes++;
                    }
                }
            }
            if (Bn[k] >= (0.90 - mu[k][k-1]*mu[k][k-1]) * Bn[k-1]) {
                k++;
            } else {
                for (int t = 0; t < 8; t++) { std::swap(B[k][t], B[k-1][t]); std::swap(E[k][t], E[k-1][t]); }
                gs_valid = k - 2;
                if (gs_valid < 0) { gs_one(0); gs_valid = 0; }
                changes++;
                k = (k > 1) ? k - 1 : 1;
            }
        }
        if (pass >= 1 && changes == 0) break;
    }
}

static std::vector<u32> g_sp_primes;
static std::vector<float> g_sp_log2;

static std::once_flag g_sp_once;

static void init_sp_primes() {
    std::call_once(g_sp_once, []() {
    const u32 LIM = 4096;
    std::vector<u8> is_p(LIM + 1, 1);
    is_p[0] = is_p[1] = 0;
    for (u32 i = 2; i * i <= LIM; i++)
        if (is_p[i]) for (u32 j = i * i; j <= LIM; j += i) is_p[j] = 0;
    std::vector<u32> sp_p;
    std::vector<float> sp_l;
    for (u32 p = 2; p <= LIM; p++) {
        if (!is_p[p]) continue;
        sp_p.push_back(p);
        sp_l.push_back(std::log2f((float)p));
    }
    g_sp_primes.swap(sp_p);
    g_sp_log2.swap(sp_l);
    });
}

static inline float score_nf_deg3(const i64 v[8], float &out_norm_bits) {
    // Estimate log2(N_f(u)) in double
    auto k2m = [](double a0, double a1, double b0, double b1, double &r0, double &r1) {
        r0 = a0*b0 + 7.0*a1*b1; r1 = a0*b1 + a1*b0 + a1*b1;
    };
    double c00, c01, a02_0, a02_1, a11_0, a11_1, c10, c11, a22_0, a22_1, a13_0, a13_1, c20, c21, c30, c31;
    k2m((double)v[0], (double)v[1], (double)v[0], (double)v[1], c00, c01);
    k2m((double)v[0], (double)v[1], (double)v[4], (double)v[5], a02_0, a02_1);
    k2m((double)v[2], (double)v[3], (double)v[2], (double)v[3], a11_0, a11_1);
    c10 = 2.0*a02_0 - a11_0; c11 = 2.0*a02_1 - a11_1;
    k2m((double)v[4], (double)v[5], (double)v[4], (double)v[5], a22_0, a22_1);
    k2m((double)v[2], (double)v[3], (double)v[6], (double)v[7], a13_0, a13_1);
    c20 = a22_0 - 2.0*a13_0; c21 = a22_1 - 2.0*a13_1;
    k2m((double)v[6], (double)v[7], (double)v[6], (double)v[7], c30, c31);
    c30 = -c30; c31 = -c31;
    // tau = (17, -5), tau2 = (464, -145), tau3 = (12963, -4060)
    double t2c20, t2c21, t3c30, t3c31, tc20, tc21;
    k2m(c20, c21, 464.0, -145.0, t2c20, t2c21);
    k2m(c30, c31, 12963.0, -4060.0, t3c30, t3c31);
    k2m(c20, c21, 17.0, -5.0, tc20, tc21);
    double p00 = c00 - t2c20 + t3c30, p01 = c01 - t2c21 + t3c31;
    double p10 = c10 - tc20, p11 = c11 - tc21;
    double pp00, pp01, p01m0, p01m1, tp010, tp011, pp10, pp11, t2p10, t2p11;
    k2m(p00, p01, p00, p01, pp00, pp01);
    k2m(p00, p01, p10, p11, p01m0, p01m1);
    k2m(p01m0, p01m1, 17.0, -5.0, tp010, tp011);
    k2m(p10, p11, p10, p11, pp10, pp11);
    k2m(pp10, pp11, 464.0, -145.0, t2p10, t2p11);
    double n0 = pp00 - tp010 + t2p10, n1 = pp01 - tp011 + t2p11;
    double nf = std::fabs(n0*n0 + n0*n1 - 7.0*n1*n1);
    if (nf < 2.0) { out_norm_bits = 999.0f; return 0.0f; }
    out_norm_bits = (float)std::log2(nf);
    if (out_norm_bits > 278.0f) return 0.0f;

    auto eval_mod = [&](u32 p) -> u32 {
        auto mpos = [&](i64 x) -> u64 { i64 r = x % (i64)p; return (u64)(r < 0 ? r + p : r); };
        auto km = [&](u64 a0, u64 a1, u64 b0, u64 b1, u64 &r0, u64 &r1) {
            r0 = (a0*b0 + 7ULL*a1*b1) % p; r1 = (a0*b1 + a1*b0 + a1*b1) % p;
        };
        u64 a[8]; for (int i = 0; i < 8; i++) a[i] = mpos(v[i]);
        u64 c00, c01, t0, t1, t2, t3, c10, c11, c20, c21, c30, c31;
        km(a[0], a[1], a[0], a[1], c00, c01);
        km(a[0], a[1], a[4], a[5], t0, t1); km(a[2], a[3], a[2], a[3], t2, t3);
        c10 = (2*t0 + p - t2) % p; c11 = (2*t1 + p - t3) % p;
        km(a[4], a[5], a[4], a[5], t0, t1); km(a[2], a[3], a[6], a[7], t2, t3);
        c20 = (t0 + 2*(p - t2)) % p; c21 = (t1 + 2*(p - t3)) % p;
        km(a[6], a[7], a[6], a[7], t0, t1);
        c30 = (p - t0) % p; c31 = (p - t1) % p;
        u64 tau0 = 17 % p, tau1 = (p - (5 % p)) % p;
        u64 tau20 = 464 % p, tau21 = (p - (145 % p)) % p;
        u64 tau30 = 12963 % p, tau31 = (p - (4060 % p)) % p;
        u64 u0, u1, w0, w1, z0, z1;
        km(c20, c21, tau20, tau21, u0, u1);
        km(c30, c31, tau30, tau31, w0, w1);
        km(c20, c21, tau0, tau1, z0, z1);
        u64 p00 = (c00 + p - u0 + w0) % p, p01 = (c01 + p - u1 + w1) % p;
        u64 p10 = (c10 + p - z0) % p, p11 = (c11 + p - z1) % p;
        km(p00, p01, p00, p01, t0, t1);
        km(p00, p01, p10, p11, u0, u1); km(u0, u1, tau0, tau1, w0, w1);
        km(p10, p11, p10, p11, u0, u1); km(u0, u1, tau20, tau21, z0, z1);
        u64 n0 = (t0 + p - w0 + z0) % p, n1 = (t1 + p - w1 + z1) % p;
        return (u32)((n0*n0 + n0*n1 + (u64)(p - (7 % p))*n1*n1) % p);
    };

    float sbits = 0.0f;
    size_t np1 = std::min<size_t>(80, g_sp_primes.size());
    for (size_t i = 0; i < np1; i++) if (eval_mod(g_sp_primes[i]) == 0u) sbits += g_sp_log2[i];
    if (out_norm_bits - sbits > 258.0f) return sbits;
    for (size_t i = np1; i < g_sp_primes.size(); i++) if (eval_mod(g_sp_primes[i]) == 0u) sbits += g_sp_log2[i];
    return sbits;
}

// Multi-threaded Stage-5A 8D LLL degree-3 f-side candidate generator.
// Output per candidate is 10 int64s: step, tid, v[0..7]
extern "C" int mnt4_stage5a_batch(const u64 *h_starts, const u64 *gamma_u64, int nthreads,
                                  int trials_per_thread, float max_rem_bits, int max_out, i64 *out_buf) {
    init_sp_primes();
    init_minkowski_emb();
    auto ld128 = [](const u64 *p) -> u128 { return (u128)p[0] | ((u128)p[1] << 64); };
    Fp4 gamma = {{ld128(gamma_u64), ld128(gamma_u64 + 2)}, {ld128(gamma_u64 + 4), ld128(gamma_u64 + 6)}};
    u128 absx = (u128)(-X_PARAM);
    Fp2 xtau = {fp_neg(fp_mul(absx, 17)), fp_mul(absx, 5)};
    Fp2 neg_xt = {fp_neg(xtau.c0), fp_neg(xtau.c1)};
    auto mul_w = [](Fp2 a) -> Fp2 {
        u128 a1_7 = fp_add(fp_add(fp_add(a.c1, a.c1), fp_add(a.c1, a.c1)), fp_add(fp_add(a.c1, a.c1), a.c1));
        return {a1_7, fp_add(a.c0, a.c1)};
    };
    Fp2 w_neg_xt = mul_w(neg_xt);

    struct Hit5A { float rem; i64 step, tid, v[8]; };
    std::vector<std::vector<Hit5A>> per_thr(nthreads);

    auto worker = [&](int tid) {
        const u64 *hp = h_starts + tid * 8;
        Fp4 cur = {{ld128(hp), ld128(hp + 2)}, {ld128(hp + 4), ld128(hp + 6)}};
        auto &loc = per_thr[tid];
        for (int step = 0; step < trials_per_thread; step++) {
            if (cur.u1.c0 != 0 || cur.u1.c1 != 0) {
                Fp2 mu = fp2_mul(cur.u0, fp2_inv(cur.u1));
                Fp2 w_mu = mul_w(mu);
                Fp2 mx = fp2_mul(mu, xtau);
                Fp2 w_mx = mul_w(mx);
                Fp2 cols[6] = {mu, w_mu, neg_xt, w_neg_xt, mx, w_mx};
                i128 B[8][8];
                std::memset(B, 0, sizeof(B));
                B[0][0] = (i128)P_MOD; B[1][1] = (i128)P_MOD;
                for (int c = 0; c < 6; c++) {
                    B[2 + c][0] = (i128)cols[c].c0;
                    B[2 + c][1] = (i128)cols[c].c1;
                    B[2 + c][2 + c] = 1;
                }
                lll_8d(B);
                i64 rows[6][8];
                int nrows = 0;
                for (int r = 0; r < 6; r++) {
                    bool ok64 = true;
                    for (int t = 0; t < 8; t++) {
                        if (B[r][t] > (i128)1000000000000000LL || B[r][t] < (i128)-1000000000000000LL) { ok64 = false; break; }
                        rows[nrows][t] = (i64)B[r][t];
                    }
                    if (ok64) nrows++;
                }
                auto test_vec = [&](const i64 v[8]) {
                    if ((v[2]|v[3]|v[6]|v[7]) == 0) return;
                    float nbits = 0.0f;
                    float sbits = score_nf_deg3(v, nbits);
                    float rem = nbits - sbits;
                    if (rem <= max_rem_bits) {
                        Hit5A h; h.rem = rem; h.step = step; h.tid = tid;
                        for (int t = 0; t < 8; t++) h.v[t] = v[t];
                        loc.push_back(h);
                    }
                };
                for (int r = 0; r < nrows; r++) test_vec(rows[r]);
                int nc2 = std::min(nrows, 4);
                for (int i = 0; i < nc2; i++) {
                    for (int j = i + 1; j < nc2; j++) {
                        i64 vp[8], vm[8];
                        for (int t = 0; t < 8; t++) { vp[t] = rows[i][t] + rows[j][t]; vm[t] = rows[i][t] - rows[j][t]; }
                        test_vec(vp);
                        test_vec(vm);
                    }
                }
            }
            cur = fp4_mul(cur, gamma, xtau);
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; t++) ths.emplace_back(worker, t);
    for (auto &t : ths) t.join();

    std::vector<Hit5A> all;
    for (auto &v : per_thr) all.insert(all.end(), v.begin(), v.end());
    std::sort(all.begin(), all.end(), [](const Hit5A &a, const Hit5A &b) { return a.rem < b.rem; });
    int n = std::min((int)all.size(), max_out);
    for (int i = 0; i < n; i++) {
        i64 *o = out_buf + i * 10;
        o[0] = all[i].step; o[1] = all[i].tid;
        for (int t = 0; t < 8; t++) o[2 + t] = all[i].v[t];
    }
    return n;
}

static inline u128 mul_mod128(u128 a, u128 b, u128 m) {
    if (m <= 0xFFFFFFFFFFFFFFFFULL) return ((u128)(u64)a * (u64)b) % m;
    u128 res = 0;
    a %= m;
    while (b) {
        if (b & 1) { res += a; if (res >= m) res -= m; }
        a <<= 1; if (a >= m) a -= m;
        b >>= 1;
    }
    return res;
}

static inline u128 gcd128(u128 a, u128 b) {
    while (b) { u128 t = a % b; a = b; b = t; }
    return a;
}

extern "C" int mnt4_pollard_rho128(u64 n_lo, u64 n_hi, u32 max_steps, u64 *f_lo, u64 *f_hi) {
    u128 n = (u128)n_lo | ((u128)n_hi << 64);
    if (n <= 3) return 0;
    if ((n & 1) == 0) { *f_lo = 2; *f_hi = 0; return 1; }
    static const u64 seeds[3] = {1, 3, 5};
    int nseeds = (max_steps <= 25000) ? 1 : 3;
    for (int si = 0; si < nseeds; si++) {
        u128 c = seeds[si];
        u128 x = 2, y = 2, d = 1, q = 1, ys = 2;
        u32 r = 1, steps = 0;
        u32 lim = (si == 0) ? max_steps : (max_steps / 2);
        while (d == 1 && steps < lim) {
            x = y;
            for (u32 i = 0; i < r && steps < lim; i++, steps++) {
                y = mul_mod128(y, y, n) + c;
                if (y >= n) y -= n;
            }
            u32 k = 0;
            while (k < r && d == 1 && steps < lim) {
                ys = y;
                u32 lm = std::min<u32>(128, r - k);
                for (u32 i = 0; i < lm; i++) {
                    y = mul_mod128(y, y, n) + c;
                    if (y >= n) y -= n;
                    u128 diff = x > y ? (x - y) : (y - x);
                    q = mul_mod128(q, diff, n);
                }
                d = gcd128(q, n);
                k += lm;
                steps += lm;
            }
            r <<= 1;
        }
        if (d == n) {
            d = 1;
            for (u32 bt = 0; bt < 256u && d == 1; bt++) {
                ys = mul_mod128(ys, ys, n) + c;
                if (ys >= n) ys -= n;
                u128 diff = x > ys ? (x - ys) : (ys - x);
                d = gcd128(diff, n);
            }
        }
        if (d > 1 && d < n) {
            *f_lo = (u64)d;
            *f_hi = (u64)(d >> 64);
            return 1;
        }
    }
    return 0;
}

static inline bool is_zero256(const u64 a[4]) { return (a[0] | a[1] | a[2] | a[3]) == 0; }
static inline bool is_one256(const u64 a[4]) { return a[0] == 1 && (a[1] | a[2] | a[3]) == 0; }
static inline bool eq256(const u64 a[4], const u64 b[4]) {
    return a[0] == b[0] && a[1] == b[1] && a[2] == b[2] && a[3] == b[3];
}
static inline bool ge256(const u64 a[4], const u64 b[4]) {
    for (int i = 3; i >= 0; i--) { if (a[i] != b[i]) return a[i] > b[i]; }
    return true;
}
static inline void sub256(const u64 a[4], const u64 b[4], u64 r[4]) {
    u64 borrow = 0;
    for (int i = 0; i < 4; i++) {
        u128 d = (u128)a[i] - b[i] - borrow;
        r[i] = (u64)d;
        borrow = (d >> 127) & 1;
    }
}
static inline void add_u64_mod256(u64 a[4], u64 c, const u64 n[4]) {
    u128 s = (u128)a[0] + c;
    a[0] = (u64)s;
    u64 carry = (u64)(s >> 64);
    for (int i = 1; i < 4 && carry; i++) {
        s = (u128)a[i] + carry;
        a[i] = (u64)s;
        carry = (u64)(s >> 64);
    }
    if (carry || ge256(a, n)) sub256(a, n, a);
}
static inline void shr256(u64 a[4], int k) {
    if (k <= 0) return;
    int w = k >> 6, b = k & 63;
    if (w >= 4) { a[0] = a[1] = a[2] = a[3] = 0; return; }
    for (int i = 0; i < 4 - w; i++) {
        u64 lo = a[i + w] >> b;
        u64 hi = (b && i + w + 1 < 4) ? (a[i + w + 1] << (64 - b)) : 0;
        a[i] = lo | hi;
    }
    for (int i = 4 - w; i < 4; i++) a[i] = 0;
}
static inline int ctz256(const u64 a[4]) {
    for (int i = 0; i < 4; i++) if (a[i]) return i * 64 + __builtin_ctzll(a[i]);
    return 256;
}
static void gcd256(const u64 a_in[4], const u64 b_in[4], u64 out[4]) {
    u64 u[4] = {a_in[0], a_in[1], a_in[2], a_in[3]};
    u64 v[4] = {b_in[0], b_in[1], b_in[2], b_in[3]};
    if (is_zero256(u)) { for (int i = 0; i < 4; i++) out[i] = v[i]; return; }
    if (is_zero256(v)) { for (int i = 0; i < 4; i++) out[i] = u[i]; return; }
    int su = ctz256(u), sv = ctz256(v);
    int shift = su < sv ? su : sv;
    shr256(u, su);
    shr256(v, sv);
    while (true) {
        if (eq256(u, v)) break;
        if (ge256(u, v)) { sub256(u, v, u); shr256(u, ctz256(u)); }
        else { sub256(v, u, v); shr256(v, ctz256(v)); }
    }
    // shift left by shift (normally 0 since n is odd)
    for (int i = 0; i < 4; i++) out[i] = u[i];
    if (shift > 0) {
        int w = shift >> 6, b = shift & 63;
        for (int i = 3; i >= 0; i--) {
            u64 hi = (i - w >= 0) ? (out[i - w] << b) : 0;
            u64 lo = (b && i - w - 1 >= 0) ? (out[i - w - 1] >> (64 - b)) : 0;
            out[i] = hi | lo;
        }
    }
}
static inline void mont_mul256(const u64 a[4], const u64 b[4], const u64 n[4], u64 n0inv, u64 r[4]) {
    u64 t[5] = {0, 0, 0, 0, 0};
    for (int i = 0; i < 4; i++) {
        u128 c = 0;
        for (int j = 0; j < 4; j++) {
            u128 v = (u128)a[j] * b[i] + t[j] + c;
            t[j] = (u64)v;
            c = v >> 64;
        }
        u128 s = (u128)t[4] + c;
        t[4] = (u64)s;
        u64 m = t[0] * n0inv;
        u128 v0 = (u128)m * n[0] + t[0];
        c = v0 >> 64;
        for (int j = 1; j < 4; j++) {
            u128 v = (u128)m * n[j] + t[j] + c;
            t[j - 1] = (u64)v;
            c = v >> 64;
        }
        u128 v4 = (u128)t[4] + c;
        t[3] = (u64)v4;
        t[4] = (u64)(v4 >> 64);
    }
    if (t[4] || ge256(t, n)) sub256(t, n, r);
    else for (int i = 0; i < 4; i++) r[i] = t[i];
}

// Fast 2-limb (<= 126-bit) odd composite Brent Pollard-rho in Montgomery form
static inline void mont_mul128(const u64 a[2], const u64 b[2], const u64 n[2], u64 n0inv, u64 r[2]) {
    u64 t[3] = {0, 0, 0};
    for (int i = 0; i < 2; i++) {
        u128 v0 = (u128)a[0] * b[i] + t[0];
        t[0] = (u64)v0;
        u128 v1 = (u128)a[1] * b[i] + t[1] + (v0 >> 64);
        t[1] = (u64)v1;
        u128 s = (u128)t[2] + (v1 >> 64);
        t[2] = (u64)s;
        u64 m = t[0] * n0inv;
        u128 w0 = (u128)m * n[0] + t[0];
        u128 w1 = (u128)m * n[1] + t[1] + (w0 >> 64);
        t[0] = (u64)w1;
        u128 w2 = (u128)t[2] + (w1 >> 64);
        t[1] = (u64)w2;
        t[2] = (u64)(w2 >> 64);
    }
    if (t[2] || t[1] > n[1] || (t[1] == n[1] && t[0] >= n[0])) {
        u128 d0 = (u128)t[0] - n[0];
        r[0] = (u64)d0;
        r[1] = t[1] - n[1] - (u64)(d0 >> 127);
    } else {
        r[0] = t[0]; r[1] = t[1];
    }
}

static int pollard_rho128_mont(u128 n_in, u32 max_steps, u128 &f_out) {
    if ((n_in & 1) == 0) { f_out = 2; return 1; }
    u64 n[2] = {(u64)n_in, (u64)(n_in >> 64)};
    if (n[1] >= (1ULL << 62)) return 0;
    u64 inv = 1;
    for (int i = 0; i < 6; i++) inv *= 2ULL - n[0] * inv;
    u64 n0inv = (u64)(0ULL - inv);
    auto add_c = [&](u64 a[2], u64 c) {
        u128 s0 = (u128)a[0] + c;
        a[0] = (u64)s0;
        a[1] += (u64)(s0 >> 64);
        if (a[1] > n[1] || (a[1] == n[1] && a[0] >= n[0])) {
            u128 d0 = (u128)a[0] - n[0];
            a[0] = (u64)d0;
            a[1] -= n[1] + (u64)(d0 >> 127);
        }
    };
    u64 x[2] = {2, 0}, y[2] = {2, 0}, ys[2] = {2, 0}, q[2] = {1, 0}, diff[2];
    u128 d = 1;
    u32 r = 1, steps = 0;
    while (d == 1 && steps < max_steps) {
        x[0] = y[0]; x[1] = y[1];
        for (u32 i = 0; i < r && steps < max_steps; i++, steps++) {
            mont_mul128(y, y, n, n0inv, y);
            add_c(y, 1);
        }
        u32 k = 0;
        while (k < r && d == 1 && steps < max_steps) {
            ys[0] = y[0]; ys[1] = y[1];
            u32 lm = std::min<u32>(128, r - k);
            for (u32 i = 0; i < lm; i++) {
                mont_mul128(y, y, n, n0inv, y);
                add_c(y, 1);
                u128 xu = (u128)x[0] | ((u128)x[1] << 64);
                u128 yu = (u128)y[0] | ((u128)y[1] << 64);
                u128 df = xu > yu ? (xu - yu) : (yu - xu);
                diff[0] = (u64)df; diff[1] = (u64)(df >> 64);
                mont_mul128(q, diff, n, n0inv, q);
            }
            u128 qu = (u128)q[0] | ((u128)q[1] << 64);
            d = gcd128(qu, n_in);
            k += lm;
            steps += lm;
        }
        r <<= 1;
    }
    if (d == n_in) {
        d = 1;
        for (u32 bt = 0; bt < 256u && d == 1; bt++) {
            mont_mul128(ys, ys, n, n0inv, ys);
            add_c(ys, 1);
            u128 xu = (u128)x[0] | ((u128)x[1] << 64);
            u128 yu = (u128)ys[0] | ((u128)ys[1] << 64);
            u128 df = xu > yu ? (xu - yu) : (yu - xu);
            d = gcd128(df, n_in);
        }
    }
    if (d > 1 && d < n_in) { f_out = d; return 1; }
    return 0;
}

// Fast 4-limb (<= 254-bit) odd composite Brent Pollard-rho in Montgomery form
extern "C" int mnt4_pollard_rho256(const u64 n_in[4], u32 max_steps, u64 f_out[4]) {
    u64 n[4] = {n_in[0], n_in[1], n_in[2], n_in[3]};
    if ((n[0] & 1) == 0) { f_out[0] = 2; f_out[1] = f_out[2] = f_out[3] = 0; return 1; }
    if (n[3] >= (1ULL << 62)) return 0;
    u64 inv = 1;
    for (int i = 0; i < 6; i++) inv *= 2ULL - n[0] * inv;
    u64 n0inv = (u64)(0ULL - inv);
    // Single seed is strictly optimal per step (birthday probability is quadratic in steps)
    u64 c = 1;
    u64 x[4] = {2, 0, 0, 0}, y[4] = {2, 0, 0, 0}, ys[4] = {2, 0, 0, 0};
    u64 q[4] = {1, 0, 0, 0}, d[4] = {1, 0, 0, 0}, diff[4];
    u32 r = 1, steps = 0;
    while (is_one256(d) && steps < max_steps) {
        for (int i = 0; i < 4; i++) x[i] = y[i];
        for (u32 i = 0; i < r && steps < max_steps; i++, steps++) {
            mont_mul256(y, y, n, n0inv, y);
            add_u64_mod256(y, c, n);
        }
        u32 k = 0;
        while (k < r && is_one256(d) && steps < max_steps) {
            for (int i = 0; i < 4; i++) ys[i] = y[i];
            u32 lm = std::min<u32>(128, r - k);
            for (u32 i = 0; i < lm; i++) {
                mont_mul256(y, y, n, n0inv, y);
                add_u64_mod256(y, c, n);
                if (ge256(x, y)) sub256(x, y, diff);
                else sub256(y, x, diff);
                mont_mul256(q, diff, n, n0inv, q);
            }
            gcd256(q, n, d);
            k += lm;
            steps += lm;
        }
        r <<= 1;
    }
    if (eq256(d, n)) {
        d[0] = 1; d[1] = d[2] = d[3] = 0;
        for (u32 bt = 0; bt < 256u && is_one256(d); bt++) {
            mont_mul256(ys, ys, n, n0inv, ys);
            add_u64_mod256(ys, c, n);
            if (ge256(x, ys)) sub256(x, ys, diff);
            else sub256(ys, x, diff);
            gcd256(diff, n, d);
        }
    }
    if (!is_zero256(d) && !is_one256(d) && !eq256(d, n)) {
        for (int i = 0; i < 4; i++) f_out[i] = d[i];
        return 1;
    }
    return 0;
}

// ---------------- Fast 4D Special-q Lattice Siever ----------------
struct IdealSieve {
    u32 ell;
    u32 wl;
    u32 rx;
    u8 lg;
    u8 side; // 0 = g, 1 = f
};

static inline u64 mulmod64(u64 a, u64 b, u64 m) { return (u64)(((u128)a * b) % m); }
static u64 powmod64(u64 a, u64 e, u64 m) {
    u64 r = 1; a %= m;
    while (e) { if (e & 1) r = mulmod64(r, a, m); a = mulmod64(a, a, m); e >>= 1; }
    return r;
}
static i64 sqrt_mod64(u64 a, u64 p) {
    a %= p; if (a == 0) return 0; if (p == 2) return (i64)a;
    if (powmod64(a, (p - 1) >> 1, p) != 1) return -1;
    if ((p & 3) == 3) return (i64)powmod64(a, (p + 1) >> 2, p);
    u64 q = p - 1, s = 0; while ((q & 1) == 0) { q >>= 1; s++; }
    u64 z = 2; while (powmod64(z, (p - 1) >> 1, p) != p - 1) z++;
    u64 m = s, c = powmod64(z, q, p), t = powmod64(a, q, p), r = powmod64(a, (q + 1) >> 1, p);
    while (t != 1) {
        u64 tt = t, i = 0; while (tt != 1) { tt = mulmod64(tt, tt, p); i++; }
        u64 b = powmod64(c, 1ULL << (m - i - 1), p);
        m = i; c = mulmod64(b, b, p); t = mulmod64(t, c, p); r = mulmod64(r, b, p);
    }
    return (i64)r;
}
static inline u32 modinv32(u32 a, u32 m) {
    i64 t = 0, nt = 1, r = (i64)m, nr = (i64)a;
    while (nr != 0) { i64 q = r / nr; i64 tmp = t - q * nt; t = nt; nt = tmp; tmp = r - q * nr; r = nr; nr = tmp; }
    return (u32)(t < 0 ? t + (i64)m : t);
}
static inline u32 mod_pos32(i64 a, u32 m) {
    i64 r = a % (i64)m; return (u32)(r < 0 ? r + (i64)m : r);
}

static std::vector<IdealSieve> g_small_g, g_small_f;

static std::once_flag g_sieve_once;

extern "C" void mnt4_sieve_init(u32 max_p) {
    if (max_p > 32768u) max_p = 32768u; // guard u16 sieve accumulators against wraparound
    std::call_once(g_sieve_once, [max_p]() {
    std::vector<IdealSieve> sg, sf;
    std::vector<u8> is_p(max_p + 1, 1);
    is_p[0] = is_p[1] = 0;
    for (u32 i = 2; (u64)i * i <= max_p; i++)
        if (is_p[i]) for (u32 j = i * i; j <= max_p; j += i) is_p[j] = 0;

    for (u32 ell = 5; ell <= max_p; ell++) {
        if (!is_p[ell] || ell == 13 || ell == 29) continue;
        if (powmod64(29 % ell, (ell - 1) >> 1, ell) != 1) continue;
        i64 s29 = sqrt_mod64(29, ell);
        if (s29 < 0) continue;
        u64 inv2 = (ell + 1) >> 1;
        u32 w_roots[2] = {
            (u32)(((1ULL + (u64)s29) * inv2) % ell),
            (u32)((ell + 1ULL - (((1ULL + (u64)s29) * inv2) % ell)) % ell)
        };
        u8 lg = (u8)std::max(1, (int)std::round(std::log2((double)ell)));
        for (int wi = 0; wi < 2; wi++) {
            u32 wl = w_roots[wi];
            u32 tl = mod_pos32(17LL - 5LL * (i64)wl, ell);
            // g-side: rx^2 = X_PARAM * tl (mod ell)
            u64 rhs_g = ((u64)mod_pos32(X_PARAM, ell) * tl) % ell;
            i64 rg = sqrt_mod64(rhs_g, ell);
            if (rg > 0) {
                sg.push_back({ell, wl, (u32)rg, lg, 0});
                sg.push_back({ell, wl, (u32)(ell - (u32)rg), lg, 0});
            }
            // f-side: rx^4 + tl*rx^2 + tl^2 = 0 -> (rx^2)^2 + tl*(rx^2) + tl^2 = 0 -> disc = -3*tl^2
            u64 neg3 = (ell - 3 % ell) % ell;
            i64 s3 = sqrt_mod64(neg3, ell);
            if (s3 > 0) {
                for (int sgn = 0; sgn < 2; sgn++) {
                    u64 num = (sgn == 0) ? ((ell - 1ULL + (u64)s3) % ell) : ((ell - 1ULL + ell - (u64)s3) % ell);
                    u64 y = (((num * inv2) % ell) * tl) % ell;
                    i64 rf = sqrt_mod64(y, ell);
                    if (rf > 0) {
                        sf.push_back({ell, wl, (u32)rf, lg, 1});
                        sf.push_back({ell, wl, (u32)(ell - (u32)rf), lg, 1});
                    }
                }
            }
        }
    }
    g_small_g.swap(sg);
    g_small_f.swap(sf);
    });
}

struct ProjIdeal { u32 ell, s1, s2, s3, lg; };

#if defined(__APPLE__) && defined(USE_METAL)
extern "C" int mnt4_metal_sieve4d_available();
extern "C" int mnt4_metal_sieve_4d(const i64 *B_flat,
                                   const ProjIdeal *pg, int n_pg,
                                   const ProjIdeal *pf, int n_pf,
                                   int H0, int H1, int H2, int H3,
                                   int thresh_g, int thresh_f,
                                   int max_out, i64 *out_coords);
#endif
#ifdef USE_CUDA
extern "C" int mnt4_cuda_sieve4d_available();
extern "C" int mnt4_cuda_sieve_4d(const i64 *B_flat,
                                  const ProjIdeal *pg, int n_pg,
                                  const ProjIdeal *pf, int n_pf,
                                  int H0, int H1, int H2, int H3,
                                  int thresh_g, int thresh_f,
                                  int max_out, i64 *out_coords);
extern "C" int mnt4_cuda_rho128_available();
extern "C" int mnt4_cuda_rho128_batch(const u64 *n_lo, const u64 *n_hi, int count, u32 max_steps,
                                      u64 *f_lo, u64 *f_hi, u8 *ok);
#endif

static std::vector<ProjIdeal> project_ideals(const std::vector<IdealSieve> &src, const i64 B[4][4]) {
    std::vector<ProjIdeal> out;
    out.reserve(src.size());
    for (const auto &id : src) {
        u32 ell = id.ell;
        u32 A[4];
        for (int k = 0; k < 4; k++) {
            u64 v0 = (mod_pos32(B[k][0], ell) + (u64)mod_pos32(B[k][1], ell) * id.wl) % ell;
            u64 v1 = (mod_pos32(B[k][2], ell) + (u64)mod_pos32(B[k][3], ell) * id.wl) % ell;
            A[k] = (u32)((v0 + v1 * id.rx) % ell);
        }
        if (A[0] == 0) continue;
        u32 inv0 = modinv32(A[0], ell);
        out.push_back({
            ell,
            (u32)(((u64)(ell - A[1]) * inv0) % ell),
            (u32)(((u64)(ell - A[2]) * inv0) % ell),
            (u32)(((u64)(ell - A[3]) * inv0) % ell),
            id.lg
        });
    }
    return out;
}

// Multi-threaded 4D line sieve over i0 in [-H0, H0-1], i1 in [-H1, H1-1], i2 in [-H2, H2-1], i3 in [0, H3-1].
// Writes top-scoring survivors (c0, c1, d0, d1) into out_coords (4 * max_out int64s) and returns count.
extern "C" int mnt4_sieve_4d(const i64 *B_flat, int H0, int H1, int H2, int H3,
                             int thresh_g, int thresh_f, int max_out, int nthreads, i64 *out_coords) {
    if (!B_flat || H0 <= 0 || H0 > 1073741823 || H1 <= 0 || H2 < 0 || H3 < 0 || max_out < 0 ||
        (max_out > 0 && !out_coords)) {
        return -1;
    }
    if (max_out == 0 || H3 == 0) return 0;
    if (g_small_g.empty()) mnt4_sieve_init(32768);
    i64 B[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) B[i][j] = B_flat[i * 4 + j];

    auto pg = project_ideals(g_small_g, B);
    auto pf = project_ideals(g_small_f, B);

#if defined(__APPLE__) && defined(USE_METAL)
    if (mnt4_metal_sieve4d_available() == 1 && H0 <= 512 && pg.size() <= 4096) {
        int gpu_n = mnt4_metal_sieve_4d(B_flat, pg.data(), (int)pg.size(), pf.data(), (int)pf.size(),
                                        H0, H1, H2, H3, thresh_g, thresh_f, max_out, out_coords);
        if (gpu_n >= 0) return gpu_n;
    }
#endif
#ifdef USE_CUDA
    if (mnt4_cuda_sieve4d_available() == 1 && H0 <= 512 && pg.size() <= 4096) {
        int gpu_n = mnt4_cuda_sieve_4d(B_flat, pg.data(), (int)pg.size(), pf.data(), (int)pf.size(),
                                       H0, H1, H2, H3, thresh_g, thresh_f, max_out, out_coords);
        if (gpu_n >= 0) return gpu_n;
    }
#endif

    if (nthreads <= 0) nthreads = (int)std::max(1u, std::thread::hardware_concurrency());
    int L0 = 2 * H0;
    std::vector<ProjIdeal> pg_s, pg_m;
    pg_s.reserve(pg.size());
    pg_m.reserve(pg.size());
    for (const auto &sp : pg) {
        if ((int)sp.ell < L0) pg_s.push_back(sp);
        else pg_m.push_back(sp);
    }
    struct Cand { int score; double ng_d, nf_d; i64 c0, c1, d0, d1; };
    std::vector<std::vector<Cand>> per_thr(nthreads);

    auto worker = [&](int tid) {
        std::vector<u16> sg(L0), sf(L0);
        std::vector<u32> idx_s(pg_s.size()), idx_m(pg_m.size());
        std::vector<u32> idx_f(thresh_f > 0 ? pf.size() : 0);
        auto &loc = per_thr[tid];
        u16 *sgd = sg.data();
        u16 *sfd = sf.data();
        const size_t n_s = pg_s.size(), n_m = pg_m.size(), n_pf = idx_f.size();
        for (int i3 = tid; i3 < H3; i3 += nthreads) {
            for (int i2 = -H2; i2 < H2; i2++) {
                if (i3 == 0 && i2 < 0) continue;
                int i1_start = (i3 == 0 && i2 == 0) ? 0 : -H1;
                for (size_t k = 0; k < n_s; k++) {
                    const auto &sp = pg_s[k];
                    i64 r = (i64)sp.s1 * i1_start + (i64)sp.s2 * i2 + (i64)sp.s3 * i3 + H0;
                    i64 rem = r % (i64)sp.ell;
                    if (rem < 0) rem += (i64)sp.ell;
                    idx_s[k] = (u32)rem;
                }
                for (size_t k = 0; k < n_m; k++) {
                    const auto &sp = pg_m[k];
                    i64 r = (i64)sp.s1 * i1_start + (i64)sp.s2 * i2 + (i64)sp.s3 * i3 + H0;
                    i64 rem = r % (i64)sp.ell;
                    if (rem < 0) rem += (i64)sp.ell;
                    idx_m[k] = (u32)rem;
                }
                int i1_f = i1_start;
                for (size_t k = 0; k < n_pf; k++) {
                    const auto &sp = pf[k];
                    i64 r = (i64)sp.s1 * i1_start + (i64)sp.s2 * i2 + (i64)sp.s3 * i3 + H0;
                    i64 rem = r % (i64)sp.ell;
                    if (rem < 0) rem += (i64)sp.ell;
                    idx_f[k] = (u32)rem;
                }
                for (int i1 = i1_start; i1 < H1; i1++) {
                    std::memset(sgd, 0, (size_t)L0 * sizeof(u16));
                    for (size_t k = 0; k < n_s; k++) {
                        const auto &sp = pg_s[k];
                        u32 idx = idx_s[k];
                        u32 ell = sp.ell;
                        u16 lg = sp.lg;
                        for (int pos = (int)idx; pos < L0; pos += (int)ell) sgd[pos] += lg;
                        idx += sp.s1;
                        if (idx >= ell) idx -= ell;
                        idx_s[k] = idx;
                    }
                    for (size_t k = 0; k < n_m; k++) {
                        const auto &sp = pg_m[k];
                        u32 idx = idx_m[k];
                        if ((int)idx < L0) sgd[idx] += sp.lg;
                        idx += sp.s1;
                        if (idx >= sp.ell) idx -= sp.ell;
                        idx_m[k] = idx;
                    }
                    // Quick check if any i0 clears thresh_g before sieving f-side
                    u16 max_g = 0;
                    for (int pos = 0; pos < L0; pos++) if (sgd[pos] > max_g) max_g = sgd[pos];
                    if ((int)max_g < thresh_g) continue;

                    if (thresh_f > 0) {
                        std::memset(sfd, 0, (size_t)L0 * sizeof(u16));
                        int di = i1 - i1_f;
                        if (di == 0) {
                            for (size_t k = 0; k < n_pf; k++) {
                                const auto &sp = pf[k];
                                u16 lg = sp.lg;
                                for (int pos = (int)idx_f[k]; pos < L0; pos += (int)sp.ell) sfd[pos] += lg;
                            }
                        } else if (di <= 4) {
                            for (size_t k = 0; k < n_pf; k++) {
                                const auto &sp = pf[k];
                                u32 ell = sp.ell, idx = idx_f[k], s1 = sp.s1;
                                for (int st = 0; st < di; st++) {
                                    idx += s1;
                                    if (idx >= ell) idx -= ell;
                                }
                                idx_f[k] = idx;
                                u16 lg = sp.lg;
                                for (int pos = (int)idx; pos < L0; pos += (int)ell) sfd[pos] += lg;
                            }
                        } else {
                            for (size_t k = 0; k < n_pf; k++) {
                                const auto &sp = pf[k];
                                u32 ell = sp.ell;
                                u32 idx = (u32)(((u64)idx_f[k] + (u64)di * (u64)sp.s1) % ell);
                                idx_f[k] = idx;
                                u16 lg = sp.lg;
                                for (int pos = (int)idx; pos < L0; pos += (int)ell) sfd[pos] += lg;
                            }
                        }
                        i1_f = i1;
                    }
                    for (int pos = 0; pos < L0; pos++) {
                        if (sg[pos] >= thresh_g && (thresh_f <= 0 || sf[pos] >= thresh_f)) {
                            int i0 = pos - H0;
                            if (i0 == 0 && i1 == 0 && i2 == 0 && i3 == 0) continue;
                            if (std::gcd(std::gcd(std::abs(i0), std::abs(i1)), std::gcd(std::abs(i2), std::abs(i3))) != 1) continue;
                            i64 c0 = i0 * B[0][0] + i1 * B[1][0] + i2 * B[2][0] + i3 * B[3][0];
                            i64 c1 = i0 * B[0][1] + i1 * B[1][1] + i2 * B[2][1] + i3 * B[3][1];
                            i64 d0 = i0 * B[0][2] + i1 * B[1][2] + i2 * B[2][2] + i3 * B[3][2];
                            i64 d1 = i0 * B[0][3] + i1 * B[1][3] + i2 * B[2][3] + i3 * B[3][3];
                            if (d0 == 0 && d1 == 0) continue;
                            i64 nc2 = c0*c0 + c0*c1 - 7*c1*c1; if (nc2 < 0) nc2 = -nc2;
                            i64 nd2 = d0*d0 + d0*d1 - 7*d1*d1; if (nd2 < 0) nd2 = -nd2;
                            i64 det = c0*d1 - c1*d0; if (det < 0) det = -det;
                            i64 g = std::gcd(std::gcd(nc2, nd2), det);
                            if (g > 1) {
                                while ((g & 1) == 0) g >>= 1;
                                while (g % 3 == 0) g /= 3;
                                while (g % 29 == 0) g /= 29;
                                if (g > 1) continue;
                            }
                            double a02_0 = (double)c0*c0 + 7.0*(double)c1*c1;
                            double a02_1 = 2.0*(double)c0*c1 + (double)c1*c1;
                            double a12_0 = (double)d0*d0 + 7.0*(double)d1*d1;
                            double a12_1 = 2.0*(double)d0*d1 + (double)d1*d1;
                            double t0 = 17.0*a12_0 - 35.0*a12_1;
                            double t1 = 12.0*a12_1 - 5.0*a12_0;
                            double g0 = a02_0 - (double)X_PARAM * t0;
                            double g1 = a02_1 - (double)X_PARAM * t1;
                            double ng_d = std::fabs(g0*g0 + g0*g1 - 7.0*g1*g1);
                            double a4_0 = a02_0*a02_0 + 7.0*a02_1*a02_1;
                            double a4_1 = 2.0*a02_0*a02_1 + a02_1*a02_1;
                            double m0 = a02_0*t0 + 7.0*a02_1*t1;
                            double m1 = a02_0*t1 + a02_1*t0 + a02_1*t1;
                            double t2_0 = t0*t0 + 7.0*t1*t1;
                            double t2_1 = 2.0*t0*t1 + t1*t1;
                            double f0 = a4_0 + m0 + t2_0;
                            double f1 = a4_1 + m1 + t2_1;
                            double nf_d = std::fabs(f0*f0 + f0*f1 - 7.0*f1*f1);
                            int pen = (int)(std::log2(ng_d + 1.0) + std::log2(nf_d + 1.0));
                            int sc = (int)sg[pos] + (thresh_f > 0 ? (int)sf[pos] : 0) - pen;
                            loc.push_back({sc, ng_d, nf_d, c0, c1, d0, d1});
                        }
                    }
                }
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; t++) ths.emplace_back(worker, t);
    for (auto &t : ths) t.join();

    std::vector<Cand> all;
    for (auto &v : per_thr) all.insert(all.end(), v.begin(), v.end());
    std::sort(all.begin(), all.end(), [](const Cand &a, const Cand &b) {
        if (a.ng_d != b.ng_d) return a.ng_d < b.ng_d;
        if (a.nf_d != b.nf_d) return a.nf_d < b.nf_d;
        return a.score > b.score;
    });
    std::vector<Cand> uniq;
    uniq.reserve(all.size());
    for (size_t i = 0; i < all.size(); i++) {
        if (!uniq.empty()) {
            const auto &p = uniq.back();
            if (std::fabs(all[i].ng_d - p.ng_d) <= 1e-6 * (all[i].ng_d + 1.0) &&
                std::fabs(all[i].nf_d - p.nf_d) <= 1e-6 * (all[i].nf_d + 1.0)) {
                if (all[i].score > p.score) uniq.back() = all[i];
                continue;
            }
        }
        uniq.push_back(all[i]);
    }
    std::sort(uniq.begin(), uniq.end(), [](const Cand &a, const Cand &b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.ng_d != b.ng_d) return a.ng_d < b.ng_d;
        return a.nf_d < b.nf_d;
    });
    int n = 0;
    for (size_t i = 0; i < uniq.size() && n < max_out; i++) {
        out_coords[n * 4 + 0] = uniq[i].c0;
        out_coords[n * 4 + 1] = uniq[i].c1;
        out_coords[n * 4 + 2] = uniq[i].d0;
        out_coords[n * 4 + 3] = uniq[i].d1;
        n++;
    }
    return n;
}

static inline u64 divmod_u256_u64(const u64 a[4], u64 d, u64 q[4]) {
    u64 rem = 0;
    for (int i = 3; i >= 0; i--) {
        u128 cur = ((u128)rem << 64) | a[i];
        q[i] = (u64)(cur / d);
        rem = (u64)(cur % d);
    }
    return rem;
}

static inline void mul_u128_u256(u128 a, u128 b, u64 r[4]) {
    u64 a0 = (u64)a, a1 = (u64)(a >> 64);
    u64 b0 = (u64)b, b1 = (u64)(b >> 64);
    u128 p00 = (u128)a0 * b0;
    u128 p01 = (u128)a0 * b1;
    u128 p10 = (u128)a1 * b0;
    u128 p11 = (u128)a1 * b1;
    r[0] = (u64)p00;
    u128 mid = (p00 >> 64) + (u64)p01 + (u64)p10;
    r[1] = (u64)mid;
    u128 hi = (mid >> 64) + (p01 >> 64) + (p10 >> 64) + (u64)p11;
    r[2] = (u64)hi;
    r[3] = (u64)((hi >> 64) + (p11 >> 64));
}

static inline void add256(const u64 a[4], const u64 b[4], u64 r[4]) {
    u64 c = 0;
    for (int i = 0; i < 4; i++) {
        u128 s = (u128)a[i] + b[i] + c;
        r[i] = (u64)s;
        c = (u64)(s >> 64);
    }
}

static inline void eval_k2_norm_u256(i128 x, i128 y, u64 out[4]) {
    // |x^2 + x*y - 7*y^2|
    u128 ax = x < 0 ? (u128)(-x) : (u128)x;
    u128 ay = y < 0 ? (u128)(-y) : (u128)y;
    u64 x2[4], y2[4], xy[4], pos[4], neg[4];
    mul_u128_u256(ax, ax, x2);
    mul_u128_u256(ay, ay, y2);
    mul_u128_u256(ax, ay, xy);
    // 7 * y2
    u64 c = 0;
    for (int i = 0; i < 4; i++) {
        u128 v = (u128)y2[i] * 7 + c;
        neg[i] = (u64)v;
        c = (u64)(v >> 64);
    }
    bool xy_neg = (x < 0) != (y < 0);
    if (!xy_neg) {
        add256(x2, xy, pos);
    } else {
        for (int i = 0; i < 4; i++) pos[i] = x2[i];
        add256(neg, xy, neg);
    }
    if (ge256(pos, neg)) sub256(pos, neg, out);
    else sub256(neg, pos, out);
}

#ifdef USE_GMP
static void eval_norms_u256_gmp(i64 c0, i64 c1, i64 d0, i64 d1, u64 ng[4], u64 nf[4]) {
    auto set_i64 = [](mpz_t out, i64 v) {
        if (v >= 0) {
            u64 uv = (u64)v;
            mpz_import(out, 1, -1, sizeof(u64), 0, 0, &uv);
        } else {
            u64 uv = 0ULL - (u64)v;
            mpz_import(out, 1, -1, sizeof(u64), 0, 0, &uv);
            mpz_neg(out, out);
        }
    };
    auto k2m = [](const mpz_t a0, const mpz_t a1, const mpz_t b0, const mpz_t b1,
                  mpz_t r0, mpz_t r1, mpz_t t1, mpz_t t2) {
        mpz_mul(t1, a0, b0);
        mpz_mul(t2, a1, b1);
        mpz_mul_ui(t2, t2, 7);
        mpz_add(r0, t1, t2);
        mpz_mul(t1, a0, b1);
        mpz_mul(t2, a1, b0);
        mpz_add(t1, t1, t2);
        mpz_mul(t2, a1, b1);
        mpz_add(r1, t1, t2);
    };
    auto k2norm = [](const mpz_t x, const mpz_t y, mpz_t out, mpz_t t1, mpz_t t2) {
        mpz_mul(t1, x, x);
        mpz_mul(t2, x, y);
        mpz_add(t1, t1, t2);
        mpz_mul(t2, y, y);
        mpz_mul_ui(t2, t2, 7);
        mpz_sub(out, t1, t2);
        mpz_abs(out, out);
    };
    mpz_t mc0, mc1, md0, md1, a02_0, a02_1, a12_0, a12_1, t0, t1, g0, g1;
    mpz_t a4_0, a4_1, m0, m1, t2_0, t2_1, f0, f1, xp, tmp1, tmp2, zng, znf;
    mpz_inits(mc0, mc1, md0, md1, a02_0, a02_1, a12_0, a12_1, t0, t1, g0, g1,
              a4_0, a4_1, m0, m1, t2_0, t2_1, f0, f1, xp, tmp1, tmp2, zng, znf, NULL);
    set_i64(mc0, c0); set_i64(mc1, c1); set_i64(md0, d0); set_i64(md1, d1);
    set_i64(xp, X_PARAM);
    k2m(mc0, mc1, mc0, mc1, a02_0, a02_1, tmp1, tmp2);
    k2m(md0, md1, md0, md1, a12_0, a12_1, tmp1, tmp2);
    mpz_mul_ui(tmp1, a12_0, 17); mpz_mul_ui(tmp2, a12_1, 35); mpz_sub(t0, tmp1, tmp2);
    mpz_mul_ui(tmp1, a12_1, 12); mpz_mul_ui(tmp2, a12_0, 5); mpz_sub(t1, tmp1, tmp2);
    mpz_mul(tmp1, xp, t0); mpz_sub(g0, a02_0, tmp1);
    mpz_mul(tmp1, xp, t1); mpz_sub(g1, a02_1, tmp1);
    k2norm(g0, g1, zng, tmp1, tmp2);
    k2m(a02_0, a02_1, a02_0, a02_1, a4_0, a4_1, tmp1, tmp2);
    k2m(a02_0, a02_1, t0, t1, m0, m1, tmp1, tmp2);
    k2m(t0, t1, t0, t1, t2_0, t2_1, tmp1, tmp2);
    mpz_add(f0, a4_0, m0); mpz_add(f0, f0, t2_0);
    mpz_add(f1, a4_1, m1); mpz_add(f1, f1, t2_1);
    k2norm(f0, f1, znf, tmp1, tmp2);
    auto exp256 = [](const mpz_t z, u64 out[4]) {
        out[0] = out[1] = out[2] = out[3] = 0;
        if (mpz_sizeinbase(z, 2) <= 256) {
            size_t cnt = 0;
            mpz_export(out, &cnt, -1, sizeof(u64), 0, 0, z);
        } else {
            out[3] = 1ULL << 62;
        }
    };
    exp256(zng, ng);
    exp256(znf, nf);
    mpz_clears(mc0, mc1, md0, md1, a02_0, a02_1, a12_0, a12_1, t0, t1, g0, g1,
               a4_0, a4_1, m0, m1, t2_0, t2_1, f0, f1, xp, tmp1, tmp2, zng, znf, NULL);
}
#endif

static inline void eval_norms_u256(i64 c0, i64 c1, i64 d0, i64 d1, u64 ng[4], u64 nf[4]) {
    auto uabs64 = [](i64 x) -> u64 { return x < 0 ? (0ULL - (u64)x) : (u64)x; };
    if ((uabs64(c0) | uabs64(c1) | uabs64(d0) | uabs64(d1)) >= (1ULL << 26)) {
#ifdef USE_GMP
        eval_norms_u256_gmp(c0, c1, d0, d1, ng, nf);
#else
        ng[0] = ng[1] = ng[2] = 0; ng[3] = 1ULL << 62;
        nf[0] = nf[1] = nf[2] = 0; nf[3] = 1ULL << 62;
#endif
        return;
    }
    i128 a02_0 = (i128)c0*c0 + (i128)7*c1*c1;
    i128 a02_1 = (i128)2*c0*c1 + (i128)c1*c1;
    i128 a12_0 = (i128)d0*d0 + (i128)7*d1*d1;
    i128 a12_1 = (i128)2*d0*d1 + (i128)d1*d1;
    i128 t0 = 17*a12_0 - 35*a12_1;
    i128 t1 = 17*a12_1 - 5*a12_0 - 5*a12_1;
    i128 g0 = a02_0 - (i128)X_PARAM * t0;
    i128 g1 = a02_1 - (i128)X_PARAM * t1;
    eval_k2_norm_u256(g0, g1, ng);
    i128 a4_0 = a02_0*a02_0 + 7*a02_1*a02_1;
    i128 a4_1 = 2*a02_0*a02_1 + a02_1*a02_1;
    i128 m0 = a02_0*t0 + 7*a02_1*t1;
    i128 m1 = a02_0*t1 + a02_1*t0 + a02_1*t1;
    i128 t2_0 = t0*t0 + 7*t1*t1;
    i128 t2_1 = 2*t0*t1 + t1*t1;
    eval_k2_norm_u256(a4_0 + m0 + t2_0, a4_1 + m1 + t2_1, nf);
}

extern "C" void mnt4_eval_norms_u256(i64 c0, i64 c1, i64 d0, i64 d1, u64 out_ng[4], u64 out_nf[4]) {
    eval_norms_u256(c0, c1, d0, d1, out_ng, out_nf);
}

static inline bool is_prime_u64(u64 n) {
    if (n < 2) return false;
    static const u64 sp[12] = {2,3,5,7,11,13,17,19,23,29,31,37};
    for (u64 p : sp) { if (n == p) return true; if (n % p == 0) return false; }
    u64 d = n - 1; int s = __builtin_ctzll(d); d >>= s;
    static const u64 bases[7] = {2, 325, 9375, 28178, 450775, 9780504, 1795265022};
    for (u64 a : bases) {
        if (a % n == 0) continue;
        u64 x = 1, b = a % n, e = d;
        while (e) { if (e & 1) x = (u64)(((u128)x * b) % n); b = (u64)(((u128)b * b) % n); e >>= 1; }
        if (x == 1 || x == n - 1) continue;
        bool comp = true;
        for (int r = 1; r < s; r++) { x = (u64)(((u128)x * x) % n); if (x == n - 1) { comp = false; break; } }
        if (comp) return false;
    }
    return true;
}

static inline void mont_pow256(const u64 base[4], const u64 exp[4], const u64 n[4], u64 n0inv, const u64 one_m[4], u64 out[4]) {
    u64 res[4] = {one_m[0], one_m[1], one_m[2], one_m[3]};
    u64 b[4] = {base[0], base[1], base[2], base[3]};
    int top = 3;
    while (top >= 0 && exp[top] == 0) top--;
    for (int i = 0; i <= top; i++) {
        u64 w = exp[i];
        int bits = (i == top) ? (64 - __builtin_clzll(w)) : 64;
        for (int k = 0; k < bits; k++) {
            if (w & 1) mont_mul256(res, b, n, n0inv, res);
            mont_mul256(b, b, n, n0inv, b);
            w >>= 1;
        }
    }
    for (int i = 0; i < 4; i++) out[i] = res[i];
}

static bool is_prime_u256(const u64 n[4]) {
    if ((n[1] | n[2] | n[3]) == 0) return is_prime_u64(n[0]);
    if ((n[0] & 1) == 0) return false;
    if (n[3] >= (1ULL << 62)) return false;
    u64 inv = 1;
    for (int i = 0; i < 6; i++) inv *= 2ULL - n[0] * inv;
    u64 n0inv = (u64)(0ULL - inv);
    // Compute R mod n = 2^256 mod n and R^2 mod n
    u64 rmod[4] = {1, 0, 0, 0};
    for (int i = 0; i < 256; i++) {
        u64 c = 0;
        for (int j = 0; j < 4; j++) { u64 nc = rmod[j] >> 63; rmod[j] = (rmod[j] << 1) | c; c = nc; }
        if (c || ge256(rmod, n)) sub256(rmod, n, rmod);
    }
    u64 r2mod[4] = {rmod[0], rmod[1], rmod[2], rmod[3]};
    for (int i = 0; i < 256; i++) {
        u64 c = 0;
        for (int j = 0; j < 4; j++) { u64 nc = r2mod[j] >> 63; r2mod[j] = (r2mod[j] << 1) | c; c = nc; }
        if (c || ge256(r2mod, n)) sub256(r2mod, n, r2mod);
    }
    u64 nm1[4] = {n[0] - 1, n[1], n[2], n[3]};
    u64 nm1_m[4]; sub256(n, rmod, nm1_m);
    int s = ctz256(nm1);
    u64 d[4] = {nm1[0], nm1[1], nm1[2], nm1[3]};
    shr256(d, s);
    // Base-2 Miller-Rabin is sufficient for >64-bit numbers here (max_p <= 2^45 < 2^64,
    // so any >64-bit probable prime is rejected immediately; 1-base is 3x faster).
    u64 a_raw[4] = {2, 0, 0, 0}, a_m[4], x[4];
    mont_mul256(a_raw, r2mod, n, n0inv, a_m);
    mont_pow256(a_m, d, n, n0inv, rmod, x);
    if (eq256(x, rmod) || eq256(x, nm1_m)) return true;
    for (int r = 1; r < s; r++) {
        mont_mul256(x, x, n, n0inv, x);
        if (eq256(x, nm1_m)) return true;
    }
    return false;
}

static inline int bitlen256(const u64 a[4]) {
    for (int i = 3; i >= 0; i--) if (a[i]) return i * 64 + (64 - __builtin_clzll(a[i]));
    return 0;
}

static void div_u256(const u64 a[4], const u64 b[4], u64 q[4]) {
    q[0] = q[1] = q[2] = q[3] = 0;
    if ((b[1] | b[2] | b[3]) == 0) { divmod_u256_u64(a, b[0], q); return; }
    u64 r[4] = {0, 0, 0, 0};
    int bl = bitlen256(a);
    for (int i = bl - 1; i >= 0; i--) {
        u64 c = (a[i >> 6] >> (i & 63)) & 1;
        for (int j = 0; j < 4; j++) { u64 nc = r[j] >> 63; r[j] = (r[j] << 1) | c; c = nc; }
        if (c || ge256(r, b)) { sub256(r, b, r); q[i >> 6] |= (1ULL << (i & 63)); }
    }
}

static inline bool is_f_deg1_split(u64 p) {
    if (p % 6 != 1) return false;
    if (powmod64(29 % p, (p - 1) >> 1, p) != 1) return false;
    i64 s29 = sqrt_mod64(29, p);
    if (s29 < 0) return false;
    u64 inv2 = (p + 1) >> 1;
    u64 w0 = mulmod64((1ULL + (u64)s29) % p, inv2, p);
    u64 w1 = (p + 1ULL - w0) % p;
    i64 s3 = sqrt_mod64(p - 3, p);
    if (s3 <= 0) return false;
    u64 om0 = mulmod64((p - 1ULL + (u64)s3) % p, inv2, p);
    u64 om1 = mulmod64((p - 1ULL + p - (u64)s3) % p, inv2, p);
    u64 ws[2] = {w0, w1};
    for (int wi = 0; wi < 2; wi++) {
        u64 w = ws[wi];
        u64 tl = (u64)(((u128)17 + (u128)5 * (p - w)) % p);
        if (powmod64(mulmod64(om0, tl, p), (p - 1) >> 1, p) == 1 ||
            powmod64(mulmod64(om1, tl, p), (p - 1) >> 1, p) == 1) return true;
    }
    return false;
}

static bool is_smooth_u256(u64 v[4], u64 max_p, int side, u32 rho_steps, int max_cof_bits = 253, bool do_td = true, u32 rho256_cap = 0) {
    if (is_zero256(v)) return false;
    u64 tmp[4];
    if (do_td) {
        for (u32 p : g_sp_primes) {
            if (p > max_p) break;
            while (divmod_u256_u64(v, p, tmp) == 0) { for (int i = 0; i < 4; i++) v[i] = tmp[i]; }
        }
    }
    if (side == 0) {
        static const u64 fg[3] = {13331, 52883, 56341039};
        for (u64 p : fg) {
            while (divmod_u256_u64(v, p, tmp) == 0) { for (int i = 0; i < 4; i++) v[i] = tmp[i]; }
        }
    }
    if (is_one256(v)) return true;
    if (bitlen256(v) > max_cof_bits) return false;
    u64 stk[16][4];
    int sp = 0;
    for (int i = 0; i < 4; i++) stk[0][i] = v[i];
    sp = 1;
    while (sp > 0) {
        u64 n[4];
        sp--;
        for (int i = 0; i < 4; i++) n[i] = stk[sp][i];
        if (is_one256(n)) continue;
        if (is_prime_u256(n)) {
            if ((n[1] | n[2] | n[3]) != 0 || n[0] > max_p) return false;
            if (side == 1 && n[0] > 65536 && !is_f_deg1_split(n[0])) return false;
            continue;
        }
        int bl = bitlen256(n);
        if (bl > 253) return false;
        u64 f[4] = {0, 0, 0, 0};
        int ok = 0;
        if (bl <= 63) {
            u64 flo = 0, fhi = 0;
            ok = mnt4_pollard_rho128(n[0], 0, rho_steps, &flo, &fhi);
            f[0] = flo;
        } else if (bl <= 126) {
            u128 nu = (u128)n[0] | ((u128)n[1] << 64);
            u128 fu = 0;
            ok = pollard_rho128_mont(nu, rho_steps, fu);
            f[0] = (u64)fu; f[1] = (u64)(fu >> 64);
        } else {
            u32 r256 = (rho256_cap > 0 && rho256_cap < rho_steps) ? rho256_cap : rho_steps;
            ok = mnt4_pollard_rho256(n, r256, f);
        }
        if (!ok) return false;
        u64 qv[4];
        div_u256(n, f, qv);
        if (sp + 2 > 16) return false;
        for (int i = 0; i < 4; i++) { stk[sp][i] = f[i]; stk[sp + 1][i] = qv[i]; }
        sp += 2;
    }
    return true;
}

static inline bool is_g_deg1_split(u64 p) {
    if (p <= 29) return true;
    if (powmod64(29 % p, (p - 1) >> 1, p) != 1) return false;
    i64 s29 = sqrt_mod64(29, p);
    if (s29 < 0) return false;
    u64 inv2 = (p + 1) >> 1;
    u64 w0 = mulmod64((1ULL + (u64)s29) % p, inv2, p);
    u64 w1 = (p + 1ULL - w0) % p;
    i64 xm = X_PARAM % (i64)p;
    u64 xp = (u64)(xm < 0 ? xm + (i64)p : xm);
    u64 ws[2] = {w0, w1};
    for (int wi = 0; wi < 2; wi++) {
        u64 tl = (u64)(((u128)17 + (u128)5 * (p - ws[wi])) % p);
        u64 val = mulmod64(xp, tl, p);
        if (val == 0 || powmod64(val, (p - 1) >> 1, p) == 1) return true;
    }
    return false;
}

#ifdef USE_GMP
static mpz_t g_pb_f5b, g_pb_g5b;
static constexpr u64 PB_1M_LIM = 1048576ULL;
static std::once_flag g_pb_5b_1m_once;
static void build_prod_tree(const std::vector<u32> &ps, mpz_t out) {
    std::vector<mpz_t*> lvl;
    lvl.reserve((ps.size() + 1) / 2);
    for (size_t i = 0; i < ps.size(); i += 2) {
        mpz_t *z = new mpz_t[1];
        mpz_init_set_ui(*z, ps[i]);
        if (i + 1 < ps.size()) mpz_mul_ui(*z, *z, ps[i + 1]);
        lvl.push_back(z);
    }
    while (lvl.size() > 1) {
        std::vector<mpz_t*> nxt;
        nxt.reserve((lvl.size() + 1) / 2);
        for (size_t i = 0; i < lvl.size(); i += 2) {
            if (i + 1 < lvl.size()) {
                mpz_mul(*lvl[i], *lvl[i], *lvl[i + 1]);
                mpz_clear(*lvl[i + 1]); delete[] lvl[i + 1];
            }
            nxt.push_back(lvl[i]);
        }
        lvl.swap(nxt);
    }
    mpz_init_set(out, *lvl[0]);
    mpz_clear(*lvl[0]); delete[] lvl[0];
}
static void init_pb_5b_1m() {
    std::call_once(g_pb_5b_1m_once, []() {
        const u32 LIM = (u32)PB_1M_LIM;
        std::vector<u8> is_p(LIM + 1, 1);
        is_p[0] = is_p[1] = 0;
        for (u32 i = 2; i * i <= LIM; i++)
            if (is_p[i]) for (u32 j = i * i; j <= LIM; j += i) is_p[j] = 0;
        std::vector<u32> pf, pg;
        pf.reserve(25000);
        pg.reserve(45000);
        for (u32 p = 2; p <= LIM; p++) {
            if (!is_p[p]) continue;
            if (p <= 16384) {
                pf.push_back(p);
                pg.push_back(p);
            } else {
                if (is_f_deg1_split(p)) pf.push_back(p);
                if (is_g_deg1_split(p)) pg.push_back(p);
            }
        }
        // Deliberately outside the sieve range [2..LIM]: 56341039 is a fixed prime factor of |X_PARAM|
        // that frequently divides g-side norms, so including it in g_pb_g5b strips it in O(1).
        pg.push_back(56341039u);
        build_prod_tree(pf, g_pb_f5b);
        build_prod_tree(pg, g_pb_g5b);
    });
}

struct Bernstein5BPool {
    struct MpzBox { mpz_t z; MpzBox() { mpz_init(z); } ~MpzBox() { mpz_clear(z); } MpzBox(const MpzBox&) = delete; };
    size_t cap = 0;
    std::unique_ptr<MpzBox[]> tree, ra, rb;
    mpz_t x, g;
    Bernstein5BPool() { mpz_inits(x, g, NULL); }
    ~Bernstein5BPool() { mpz_clears(x, g, NULL); }
    void ensure(size_t m) {
        if (m <= cap) return;
        cap = m;
        tree = std::make_unique<MpzBox[]>(2 * m + 16);
        ra = std::make_unique<MpzBox[]>(m + 4);
        rb = std::make_unique<MpzBox[]>(m + 4);
    }
};

static void bernstein_strip_pb(std::vector<std::array<u64, 4>> &vals, const mpz_t pb, Bernstein5BPool &pool) {
    size_t m = vals.size();
    if (m == 0) return;
    pool.ensure(m);
    auto *tree = pool.tree.get();
    std::vector<size_t> lo, ll;
    lo.reserve(16); ll.reserve(16);
    lo.push_back(0); ll.push_back(m);
    for (size_t i = 0; i < m; i++) {
        mpz_import(tree[i].z, 4, -1, sizeof(u64), 0, 0, vals[i].data());
        if (mpz_cmp_ui(tree[i].z, 2) < 0) mpz_set_ui(tree[i].z, 1);
    }
    size_t pos = m;
    while (ll.back() > 1) {
        size_t po = lo.back(), pn = ll.back(), nn = (pn + 1) >> 1;
        lo.push_back(pos); ll.push_back(nn);
        for (size_t i = 0; i < pn; i += 2) {
            if (i + 1 < pn) mpz_mul(tree[pos + (i >> 1)].z, tree[po + i].z, tree[po + i + 1].z);
            else mpz_set(tree[pos + (i >> 1)].z, tree[po + i].z);
        }
        pos += nn;
    }
    auto *cr = pool.ra.get(), *nr = pool.rb.get();
    mpz_mod(cr[0].z, pb, tree[lo.back()].z);
    for (int lvl = (int)lo.size() - 2; lvl >= 0; lvl--) {
        size_t off = lo[lvl], len = ll[lvl];
        for (size_t i = 0; i < len; i++) mpz_mod(nr[i].z, cr[i >> 1].z, tree[off + i].z);
        std::swap(cr, nr);
    }
    for (size_t i = 0; i < m; i++) {
        mpz_set(pool.x, tree[i].z);
        if (mpz_cmp_ui(pool.x, 1) > 0) {
            mpz_gcd(pool.g, pool.x, cr[i].z);
            while (mpz_cmp_ui(pool.g, 1) > 0) {
                mpz_divexact(pool.x, pool.x, pool.g);
                mpz_gcd(pool.g, pool.x, pool.g);
            }
        }
        vals[i] = {0, 0, 0, 0};
        size_t cnt = 0;
        if (mpz_sizeinbase(pool.x, 2) <= 256) {
            mpz_export(vals[i].data(), &cnt, -1, sizeof(u64), 0, 0, pool.x);
        } else {
            vals[i] = {0, 0, 0, 1ULL << 62}; // sentinel > max_cb
        }
    }
}
#endif

// Lock-free atomic flat open-addressed hash set of known (side, ell) primes from the loaded log table.
// Used by mnt4_filter_5b_batch to rank smooth relations by (est_missing, max_missing_p)
// and early-exit once multiple 0-missing hits are found without truncating good hits behind junk.
static std::unique_ptr<std::atomic<u64>[]> g_known_ell_ht;
static std::atomic<u64> g_known_ell_mask{0};
static std::mutex g_known_ell_mtx;

static inline u64 hash_sell(u64 key) {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    key *= 0xc4ceb9fe1a85ec53ULL;
    key ^= key >> 33;
    return key;
}

static inline bool known_ell_contains(int side, u64 ell) {
    if (ell < 1000000ULL) return true; // all primes < 1M are in the base table
    u64 mask = g_known_ell_mask.load(std::memory_order_acquire);
    if (mask == 0 || ell > 0xFFFFFFFFULL) return false;
    const std::atomic<u64> *ht = g_known_ell_ht.get();
    if (!ht) return false;
    u64 key = (((u64)(side & 1) + 1ULL) << 32) | ell; // non-zero key
    u64 pos = hash_sell(key) & mask;
    for (u64 step = 0; step < 64ULL; step++) {
        u64 cur = ht[pos].load(std::memory_order_relaxed);
        if (cur == 0ULL) return false;
        if (cur == key) return true;
        pos = (pos + 1ULL) & mask;
    }
    return false;
}

extern "C" void mnt4_set_known_primes(const u8 *sides, const u32 *ells, int n) {
    std::lock_guard<std::mutex> lk(g_known_ell_mtx);
    if (n <= 0) {
        g_known_ell_mask.store(0, std::memory_order_release);
        g_known_ell_ht.reset();
        return;
    }
    // Size power-of-2 table at >= 3x unique entries (cap 8M slots = 64 MB)
    u64 cap = 1ULL << 18;
    while (cap < (u64)n * 3ULL && cap < (1ULL << 23)) cap <<= 1;
    auto ht = std::make_unique<std::atomic<u64>[]>(cap);
    for (u64 i = 0; i < cap; i++) ht[i].store(0ULL, std::memory_order_relaxed);
    u64 mask = cap - 1ULL;
    for (int i = 0; i < n; i++) {
        if (ells[i] < 1000000u) continue;
        u64 key = (((u64)(sides[i] & 1) + 1ULL) << 32) | (u64)ells[i];
        u64 pos = hash_sell(key) & mask;
        for (u64 step = 0; step < 64ULL; step++) {
            u64 cur = ht[pos].load(std::memory_order_relaxed);
            if (cur == 0ULL || cur == key) {
                ht[pos].store(key, std::memory_order_relaxed);
                break;
            }
            pos = (pos + 1ULL) & mask;
        }
    }
    g_known_ell_mask.store(0, std::memory_order_release);
    g_known_ell_ht = std::move(ht);
    g_known_ell_mask.store(mask, std::memory_order_release);
}

extern "C" void mnt4_add_known_prime(int side, u32 ell) {
    if (ell < 1000000u) return;
    std::lock_guard<std::mutex> lk(g_known_ell_mtx);
    u64 mask = g_known_ell_mask.load(std::memory_order_acquire);
    std::atomic<u64> *ht = g_known_ell_ht.get();
    if (mask == 0 || !ht) return;
    u64 key = (((u64)(side & 1) + 1ULL) << 32) | (u64)ell;
    u64 pos = hash_sell(key) & mask;
    for (u64 step = 0; step < 64ULL; step++) {
        u64 cur = ht[pos].load(std::memory_order_relaxed);
        if (cur == 0ULL || cur == key) {
            ht[pos].store(key, std::memory_order_relaxed);
            return;
        }
        pos = (pos + 1ULL) & mask;
    }
}

// Factor a <=cof_lim-bit cofactor (already stripped of <1M primes) into primes <= max_p,
// accumulating missing-prime count and max missing prime against g_known_ell_ht.
[[maybe_unused]] static bool smooth_and_score_u256(const u64 n_in[4], u64 max_p, int side, u32 rho_steps, int max_cof_bits,
                                  int &miss_cnt, u64 &max_miss_p, u32 rho256_cap = 0) {
    u64 n[4] = {n_in[0], n_in[1], n_in[2], n_in[3]};
    if (is_zero256(n)) return false;
    if (is_one256(n)) return true;
    int bl = bitlen256(n);
    if (bl > max_cof_bits) return false;
    u64 stack[16][4];
    int sp = 0;
    for (int i = 0; i < 4; i++) stack[sp][i] = n[i];
    sp++;
    while (sp > 0) {
        sp--;
        u64 cur[4] = {stack[sp][0], stack[sp][1], stack[sp][2], stack[sp][3]};
        if (is_one256(cur)) continue;
        if (is_prime_u256(cur)) {
            if ((cur[1] | cur[2] | cur[3]) != 0 || cur[0] > max_p) return false;
            if (side == 1 && cur[0] > 65536ULL && !is_f_deg1_split(cur[0])) return false;
            if (!known_ell_contains(side, cur[0])) {
                miss_cnt++;
                if (cur[0] > max_miss_p) max_miss_p = cur[0];
            }
            continue;
        }
        int cbl = bitlen256(cur);
        if (cbl <= 63) {
            u64 flo = 0, fhi = 0;
            if (!mnt4_pollard_rho128(cur[0], 0, rho_steps, &flo, &fhi)) return false;
            if (flo <= 1ULL || flo == cur[0]) return false;
            u64 fac[4] = {flo, 0, 0, 0}, quot[4];
            div_u256(cur, fac, quot);
            if (sp + 2 > 16) return false;
            for (int i = 0; i < 4; i++) stack[sp][i] = fac[i];
            sp++;
            for (int i = 0; i < 4; i++) stack[sp][i] = quot[i];
            sp++;
        } else if (cbl <= 126) {
            u128 nu = (u128)cur[0] | ((u128)cur[1] << 64);
            u128 fu = 0;
            if (!pollard_rho128_mont(nu, rho_steps, fu)) return false;
            if (fu <= 1 || fu == nu) return false;
            u64 fac[4] = {(u64)fu, (u64)(fu >> 64), 0, 0}, quot[4];
            div_u256(cur, fac, quot);
            if (sp + 2 > 16) return false;
            for (int i = 0; i < 4; i++) stack[sp][i] = fac[i];
            sp++;
            for (int i = 0; i < 4; i++) stack[sp][i] = quot[i];
            sp++;
        } else {
            u64 fac[4] = {0, 0, 0, 0}, quot[4];
            u32 r256 = (rho256_cap > 0 && rho256_cap < rho_steps) ? rho256_cap : rho_steps;
            if (!mnt4_pollard_rho256(cur, r256, fac)) return false;
            if (is_one256(fac) || (fac[0] == cur[0] && fac[1] == cur[1] && fac[2] == cur[2] && fac[3] == cur[3])) return false;
            div_u256(cur, fac, quot);
            if (sp + 2 > 16) return false;
            for (int i = 0; i < 4; i++) stack[sp][i] = fac[i];
            sp++;
            for (int i = 0; i < 4; i++) stack[sp][i] = quot[i];
            sp++;
        }
    }
    return true;
}

extern "C" int mnt4_filter_5b_batch(const i64 *in_coords, int nc, int side, u64 q, u64 max_p_f, u64 max_p_g,
                                    u32 rho_steps, int max_hits, int nthreads, i64 *out_coords) {
    init_sp_primes();
#ifdef USE_GMP
    init_pb_5b_1m();
#endif
    if (nthreads <= 0) nthreads = (int)std::max(1u, std::thread::hardware_concurrency());
#if defined(USE_GMP) && defined(USE_CUDA)
    if (mnt4_cuda_rho128_available() == 1 && max_p_f >= PB_1M_LIM && max_p_g >= PB_1M_LIM && nc >= 256) {
        // Production callers pass nc <= 8192 (max_out <= 8192); cap batches at FUSED_BATCH_NC=16384
        // so all <=126-bit f+g cofactors fit in one ~16ms RTX 5090 launch while bounding GPU memory
        // and ranking hits by (est_missing, max_missing_p) with immediate 0-missing early exit.
        struct Surv5B { int idx; u64 nf[4]; u64 ng[4]; int miss_pre; u64 max_mp_pre; };
        struct RankedHit { int idx; int miss; u64 max_mp; };
        int pf_bits = max_p_f ? (64 - __builtin_clzll(max_p_f)) : 32;
        int pg_bits = max_p_g ? (64 - __builtin_clzll(max_p_g)) : 32;
        int cof_f = std::min(185, 4 * pf_bits + 8);
        int cof_g = std::min(185, 4 * pg_bits + 8);
        const bool use_ranking = (g_known_ell_mask.load(std::memory_order_acquire) != 0 && max_hits > 0);
        std::vector<RankedHit> ranked_out;
        int zero_miss_cnt = 0;
        constexpr int FUSED_BATCH_NC = 16384;

        for (int b_start = 0; b_start < nc && zero_miss_cnt < 2 && (use_ranking || max_hits <= 0 || (int)ranked_out.size() < max_hits); b_start += FUSED_BATCH_NC) {
        int b_end = std::min(b_start + FUSED_BATCH_NC, nc);
        std::vector<std::vector<Surv5B>> per_surv(nthreads);
        std::vector<std::vector<RankedHit>> per_done(nthreads);
        std::atomic<int> next_i{b_start};
        auto pre_worker = [&](int tid) {
            constexpr int CHUNK = 256;
            Bernstein5BPool bpool;
            bpool.ensure(CHUNK);
            std::vector<int> c_idx;
            std::vector<std::array<u64, 4>> c_nf, c_ng;
            c_idx.reserve(CHUNK); c_nf.reserve(CHUNK); c_ng.reserve(CHUNK);
            auto &surv = per_surv[tid];
            auto &done = per_done[tid];
            while (true) {
                int base = next_i.fetch_add(CHUNK, std::memory_order_relaxed);
                if (base >= b_end) break;
                int end = std::min(base + CHUNK, b_end);
                c_idx.clear(); c_nf.clear(); c_ng.clear();
                for (int idx = base; idx < end; idx++) {
                    i64 c0 = in_coords[idx*4], c1 = in_coords[idx*4+1], d0 = in_coords[idx*4+2], d1 = in_coords[idx*4+3];
                    u64 ng[4], nf[4], tmp[4];
                    eval_norms_u256(c0, c1, d0, d1, ng, nf);
                    if (q > 1) {
                        if (side == 1) {
                            if (divmod_u256_u64(nf, q, tmp) != 0) continue;
                            for (int i = 0; i < 4; i++) nf[i] = tmp[i];
                        } else {
                            if (divmod_u256_u64(ng, q, tmp) != 0) continue;
                            for (int i = 0; i < 4; i++) ng[i] = tmp[i];
                        }
                    }
                    c_idx.push_back(idx);
                    c_nf.push_back({nf[0], nf[1], nf[2], nf[3]});
                    c_ng.push_back({ng[0], ng[1], ng[2], ng[3]});
                }
                if (c_idx.empty()) continue;
                bernstein_strip_pb(c_nf, g_pb_f5b, bpool);
                std::vector<int> g_idx, f_miss;
                std::vector<u64> f_mmp;
                std::vector<std::array<u64, 4>> g_vals, f_keep;
                g_idx.reserve(c_idx.size()); f_miss.reserve(c_idx.size()); f_mmp.reserve(c_idx.size());
                g_vals.reserve(c_idx.size()); f_keep.reserve(c_idx.size());
                for (size_t i = 0; i < c_idx.size(); i++) {
                    u64 nf_v[4] = {c_nf[i][0], c_nf[i][1], c_nf[i][2], c_nf[i][3]};
                    if (is_zero256(nf_v) || bitlen256(nf_v) > cof_f) continue;
                    int fm = 0; u64 fmmp = 0;
                    if (!is_one256(nf_v) && is_prime_u256(nf_v)) {
                        if ((nf_v[1] | nf_v[2] | nf_v[3]) != 0 || nf_v[0] > max_p_f) continue;
                        if (nf_v[0] > 65536 && !is_f_deg1_split(nf_v[0])) continue;
                        if (use_ranking && !known_ell_contains(1, nf_v[0])) { fm = 1; fmmp = nf_v[0]; }
                        nf_v[0] = 1; nf_v[1] = nf_v[2] = nf_v[3] = 0;
                    }
                    g_idx.push_back(c_idx[i]);
                    f_miss.push_back(fm);
                    f_mmp.push_back(fmmp);
                    g_vals.push_back(c_ng[i]);
                    f_keep.push_back({nf_v[0], nf_v[1], nf_v[2], nf_v[3]});
                }
                if (g_idx.empty()) continue;
                bernstein_strip_pb(g_vals, g_pb_g5b, bpool);
                for (size_t i = 0; i < g_idx.size(); i++) {
                    u64 ng_v[4] = {g_vals[i][0], g_vals[i][1], g_vals[i][2], g_vals[i][3]};
                    if (is_zero256(ng_v) || bitlen256(ng_v) > cof_g) continue;
                    int mm = f_miss[i]; u64 mmp = f_mmp[i];
                    if (!is_one256(ng_v) && is_prime_u256(ng_v)) {
                        if ((ng_v[1] | ng_v[2] | ng_v[3]) != 0 || ng_v[0] > max_p_g) continue;
                        if (use_ranking && !known_ell_contains(0, ng_v[0])) { mm++; if (ng_v[0] > mmp) mmp = ng_v[0]; }
                        ng_v[0] = 1; ng_v[1] = ng_v[2] = ng_v[3] = 0;
                    }
                    u64 nf_v[4] = {f_keep[i][0], f_keep[i][1], f_keep[i][2], f_keep[i][3]};
                    if (is_one256(nf_v) && is_one256(ng_v)) {
                        done.push_back({g_idx[i], mm, mmp});
                    } else {
                        Surv5B s;
                        s.idx = g_idx[i];
                        s.miss_pre = mm;
                        s.max_mp_pre = mmp;
                        for (int k = 0; k < 4; k++) { s.nf[k] = nf_v[k]; s.ng[k] = ng_v[k]; }
                        surv.push_back(s);
                    }
                }
            }
        };
        std::vector<std::thread> ths;
        for (int t = 0; t < nthreads; t++) ths.emplace_back(pre_worker, t);
        for (auto &t : ths) t.join();

        for (const auto &v : per_done) {
            for (const auto &rh : v) {
                ranked_out.push_back(rh);
                if (use_ranking && rh.miss == 0) zero_miss_cnt++;
            }
        }
        std::vector<Surv5B> all_surv;
        for (const auto &v : per_surv) all_surv.insert(all_surv.end(), v.begin(), v.end());
        std::sort(all_surv.begin(), all_surv.end(), [](const Surv5B &a, const Surv5B &b) { return a.idx < b.idx; });

        int rank_cap = use_ranking ? std::max(max_hits * 2, 32) : max_hits;
        if (zero_miss_cnt < 2 && !all_surv.empty() && (rank_cap <= 0 || (int)ranked_out.size() < rank_cap)) {
            size_t ns = all_surv.size();
            std::vector<int> f_slot(ns, -1), g_slot(ns, -1);
            std::vector<u64> n_lo, n_hi;
            n_lo.reserve(ns * 2);
            n_hi.reserve(ns * 2);
            for (size_t i = 0; i < ns; i++) {
                const auto &s = all_surv[i];
                if (!is_one256(s.nf) && bitlen256(s.nf) <= 126) {
                    f_slot[i] = (int)n_lo.size();
                    n_lo.push_back(s.nf[0]); n_hi.push_back(s.nf[1]);
                }
                if (!is_one256(s.ng) && bitlen256(s.ng) <= 126) {
                    g_slot[i] = (int)n_lo.size();
                    n_lo.push_back(s.ng[0]); n_hi.push_back(s.ng[1]);
                }
            }

            int gn = (int)n_lo.size();
            std::vector<u64> f_lo(gn), f_hi(gn);
            std::vector<u8> ok(gn, 0);
            bool gpu_ran = false;
            if (gn > 0) {
                int rc = mnt4_cuda_rho128_batch(n_lo.data(), n_hi.data(), gn, rho_steps, f_lo.data(), f_hi.data(), ok.data());
                gpu_ran = (rc == gn);
            }

            std::atomic<int> thits{(int)ranked_out.size()};
            std::atomic<int> zhits{zero_miss_cnt};
            int nt_v = std::min(nthreads, std::max(1, (int)ns / 8));
            std::vector<std::vector<RankedHit>> v_done(nt_v);
            auto ver_fused = [&](int tid) {
                auto &ld = v_done[tid];
                for (size_t i = tid; i < ns && zhits.load(std::memory_order_relaxed) < 2 && (rank_cap <= 0 || thits.load(std::memory_order_relaxed) < rank_cap); i += nt_v) {
                    const auto &s = all_surv[i];
                    int fs = f_slot[i], gs = g_slot[i];
                    if (gpu_ran) {
                        if (fs >= 0 && !ok[fs]) continue;
                        if (gs >= 0 && !ok[gs]) continue;
                    }
                    int mm = s.miss_pre;
                    u64 mmp = s.max_mp_pre;
                    // Verify f-side
                    if (!is_one256(s.nf)) {
                        if (gpu_ran && fs >= 0) {
                            u64 fv[4] = {f_lo[fs], f_hi[fs], 0, 0}, qv[4];
                            div_u256(s.nf, fv, qv);
                            if (use_ranking) {
                                if (!smooth_and_score_u256(fv, max_p_f, 1, rho_steps, cof_f, mm, mmp)) continue;
                                if (!smooth_and_score_u256(qv, max_p_f, 1, rho_steps, cof_f, mm, mmp)) continue;
                            } else {
                                if (!is_smooth_u256(fv, max_p_f, 1, rho_steps, cof_f, false)) continue;
                                if (!is_smooth_u256(qv, max_p_f, 1, rho_steps, cof_f, false)) continue;
                            }
                        } else {
                            u64 nf_v[4] = {s.nf[0], s.nf[1], s.nf[2], s.nf[3]};
                            if (use_ranking) {
                                if (!smooth_and_score_u256(nf_v, max_p_f, 1, rho_steps, cof_f, mm, mmp, 2048u)) continue;
                            } else {
                                if (!is_smooth_u256(nf_v, max_p_f, 1, rho_steps, cof_f, false, 2048u)) continue;
                            }
                        }
                    }
                    // Verify g-side
                    if (!is_one256(s.ng)) {
                        if (gpu_ran && gs >= 0) {
                            u64 fv[4] = {f_lo[gs], f_hi[gs], 0, 0}, qv[4];
                            div_u256(s.ng, fv, qv);
                            if (use_ranking) {
                                if (!smooth_and_score_u256(fv, max_p_g, 0, rho_steps, cof_g, mm, mmp)) continue;
                                if (!smooth_and_score_u256(qv, max_p_g, 0, rho_steps, cof_g, mm, mmp)) continue;
                            } else {
                                if (!is_smooth_u256(fv, max_p_g, 0, rho_steps, cof_g, false)) continue;
                                if (!is_smooth_u256(qv, max_p_g, 0, rho_steps, cof_g, false)) continue;
                            }
                        } else {
                            u64 ng_v[4] = {s.ng[0], s.ng[1], s.ng[2], s.ng[3]};
                            if (use_ranking) {
                                if (!smooth_and_score_u256(ng_v, max_p_g, 0, rho_steps, cof_g, mm, mmp, 2048u)) continue;
                            } else {
                                if (!is_smooth_u256(ng_v, max_p_g, 0, rho_steps, cof_g, false, 2048u)) continue;
                            }
                        }
                    }
                    ld.push_back({s.idx, mm, mmp});
                    thits.fetch_add(1, std::memory_order_relaxed);
                    if (use_ranking && mm == 0) zhits.fetch_add(1, std::memory_order_relaxed);
                }
            };
            if (nt_v == 1) {
                ver_fused(0);
            } else {
                std::vector<std::thread> vths;
                for (int t = 0; t < nt_v; t++) vths.emplace_back(ver_fused, t);
                for (auto &t : vths) t.join();
            }
            for (const auto &v : v_done) ranked_out.insert(ranked_out.end(), v.begin(), v.end());
            zero_miss_cnt = zhits.load();
        }
        }

        if (use_ranking) {
            std::sort(ranked_out.begin(), ranked_out.end(), [](const RankedHit &a, const RankedHit &b) {
                if (a.miss != b.miss) return a.miss < b.miss;
                if (a.max_mp != b.max_mp) return a.max_mp < b.max_mp;
                return a.idx < b.idx;
            });
        } else {
            std::sort(ranked_out.begin(), ranked_out.end(), [](const RankedHit &a, const RankedHit &b) {
                return a.idx < b.idx;
            });
        }
        int out_n = 0;
        for (const auto &rh : ranked_out) {
            if (max_hits > 0 && out_n >= max_hits) break;
            for (int k = 0; k < 4; k++) out_coords[out_n*4 + k] = in_coords[rh.idx*4 + k];
            out_n++;
        }
        return out_n;
    }
#endif
    std::vector<std::vector<int>> keep(nthreads);
    std::atomic<int> total_hits{0};
    std::atomic<int> next_idx{0};
    auto worker = [&](int tid) {
        auto &loc = keep[tid];
#ifdef USE_GMP
        if (max_p_f >= PB_1M_LIM && max_p_g >= PB_1M_LIM && nc >= 64) {
            // Fast 2-stage side-specific Bernstein P_1M strip + dual-side pre-filter + score-ordered work-stealing
            constexpr int CHUNK = 256;
            Bernstein5BPool bpool;
            bpool.ensure(CHUNK);
            std::vector<int> c_idx;
            std::vector<std::array<u64, 4>> c_nf, c_ng;
            c_idx.reserve(CHUNK); c_nf.reserve(CHUNK); c_ng.reserve(CHUNK);
            int pf_bits = max_p_f ? (64 - __builtin_clzll(max_p_f)) : 32;
            int pg_bits = max_p_g ? (64 - __builtin_clzll(max_p_g)) : 32;
            int cof_f = std::min(185, 4 * pf_bits + 8);
            int cof_g = std::min(185, 4 * pg_bits + 8);
            while (max_hits <= 0 || total_hits.load(std::memory_order_relaxed) < max_hits) {
                int base = next_idx.fetch_add(CHUNK, std::memory_order_relaxed);
                if (base >= nc) break;
                int end = std::min(base + CHUNK, nc);
                c_idx.clear(); c_nf.clear(); c_ng.clear();
                for (int idx = base; idx < end; idx++) {
                    i64 c0 = in_coords[idx*4], c1 = in_coords[idx*4+1], d0 = in_coords[idx*4+2], d1 = in_coords[idx*4+3];
                    u64 ng[4], nf[4], tmp[4];
                    eval_norms_u256(c0, c1, d0, d1, ng, nf);
                    if (q > 1) {
                        if (side == 1) {
                            if (divmod_u256_u64(nf, q, tmp) != 0) continue;
                            for (int i = 0; i < 4; i++) nf[i] = tmp[i];
                        } else {
                            if (divmod_u256_u64(ng, q, tmp) != 0) continue;
                            for (int i = 0; i < 4; i++) ng[i] = tmp[i];
                        }
                    }
                    c_idx.push_back(idx);
                    c_nf.push_back({nf[0], nf[1], nf[2], nf[3]});
                    c_ng.push_back({ng[0], ng[1], ng[2], ng[3]});
                }
                if (c_idx.empty()) continue;
                bernstein_strip_pb(c_nf, g_pb_f5b, bpool);
                std::vector<int> g_idx;
                std::vector<std::array<u64, 4>> g_vals, f_keep;
                g_idx.reserve(c_idx.size()); g_vals.reserve(c_idx.size()); f_keep.reserve(c_idx.size());
                // Pass 1: cheap bitlen + single-prime rejection on f-side (ZERO Pollard-rho yet!)
                for (size_t i = 0; i < c_idx.size(); i++) {
                    u64 nf_v[4] = {c_nf[i][0], c_nf[i][1], c_nf[i][2], c_nf[i][3]};
                    if (is_zero256(nf_v)) continue;
                    int blf = bitlen256(nf_v);
                    if (blf > cof_f) continue;
                    if (!is_one256(nf_v) && is_prime_u256(nf_v)) {
                        if ((nf_v[1] | nf_v[2] | nf_v[3]) != 0 || nf_v[0] > max_p_f) continue;
                        if (nf_v[0] > 65536 && !is_f_deg1_split(nf_v[0])) continue;
                        nf_v[0] = 1; nf_v[1] = nf_v[2] = nf_v[3] = 0;
                    }
                    g_idx.push_back(c_idx[i]);
                    g_vals.push_back(c_ng[i]);
                    f_keep.push_back({nf_v[0], nf_v[1], nf_v[2], nf_v[3]});
                }
                if (g_idx.empty() || (max_hits > 0 && total_hits.load(std::memory_order_relaxed) >= max_hits)) continue;
                // Pass 2: side-specific Bernstein strip on g-side (includes 56341039)
                bernstein_strip_pb(g_vals, g_pb_g5b, bpool);
                // Pass 3: cheap bitlen + single-prime rejection on g-side, THEN Pollard-rho on smaller side first
                for (size_t i = 0; i < g_idx.size(); i++) {
                    if (max_hits > 0 && total_hits.load(std::memory_order_relaxed) >= max_hits) break;
                    u64 ng_v[4] = {g_vals[i][0], g_vals[i][1], g_vals[i][2], g_vals[i][3]};
                    if (is_zero256(ng_v)) continue;
                    int blg = bitlen256(ng_v);
                    if (blg > cof_g) continue;
                    if (!is_one256(ng_v) && is_prime_u256(ng_v)) {
                        if ((ng_v[1] | ng_v[2] | ng_v[3]) != 0 || ng_v[0] > max_p_g) continue;
                        ng_v[0] = 1; ng_v[1] = ng_v[2] = ng_v[3] = 0;
                        blg = 1;
                    }
                    u64 nf_v[4] = {f_keep[i][0], f_keep[i][1], f_keep[i][2], f_keep[i][3]};
                    int blf = bitlen256(nf_v);
                    if (blf <= blg) {
                        if (!is_one256(nf_v) && !is_smooth_u256(nf_v, max_p_f, 1, rho_steps, cof_f, false, 2048u)) continue;
                        if (!is_one256(ng_v) && !is_smooth_u256(ng_v, max_p_g, 0, rho_steps, cof_g, false, 2048u)) continue;
                    } else {
                        if (!is_one256(ng_v) && !is_smooth_u256(ng_v, max_p_g, 0, rho_steps, cof_g, false)) continue;
                        if (!is_one256(nf_v) && !is_smooth_u256(nf_v, max_p_f, 1, rho_steps, cof_f, false)) continue;
                    }
                    loc.push_back(g_idx[i]);
                    total_hits.fetch_add(1, std::memory_order_relaxed);
                }
            }
            return;
        }
#endif
        for (int idx = tid; idx < nc && (max_hits <= 0 || total_hits.load(std::memory_order_relaxed) < max_hits); idx += nthreads) {
            i64 c0 = in_coords[idx*4], c1 = in_coords[idx*4+1], d0 = in_coords[idx*4+2], d1 = in_coords[idx*4+3];
            u64 ng[4], nf[4], tmp[4];
            eval_norms_u256(c0, c1, d0, d1, ng, nf);
            if (q > 1) {
                if (side == 1) {
                    if (divmod_u256_u64(nf, q, tmp) != 0) continue;
                    for (int i = 0; i < 4; i++) nf[i] = tmp[i];
                } else {
                    if (divmod_u256_u64(ng, q, tmp) != 0) continue;
                    for (int i = 0; i < 4; i++) ng[i] = tmp[i];
                }
            }
            int max_cb = 185;
            if (!is_smooth_u256(nf, max_p_f, 1, rho_steps, max_cb)) continue;
            if (!is_smooth_u256(ng, max_p_g, 0, rho_steps, max_cb)) continue;
            loc.push_back(idx);
            total_hits.fetch_add(1, std::memory_order_relaxed);
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; t++) ths.emplace_back(worker, t);
    for (auto &t : ths) t.join();
    int out_n = 0;
    for (const auto &v : keep) {
        for (int idx : v) {
            for (int k = 0; k < 4; k++) out_coords[out_n*4 + k] = in_coords[idx*4 + k];
            out_n++;
        }
    }
    return out_n;
}

extern "C" int mnt4_filter_5b(const i64 *in_coords, int nc, int side, u64 q, u64 max_p_f, u64 max_p_g,
                              u32 rho_steps, int nthreads, i64 *out_coords) {
    return mnt4_filter_5b_batch(in_coords, nc, side, q, max_p_f, max_p_g, rho_steps, 24, nthreads, out_coords);
}

// 12-thread C++ Stage-5A smoothness filter on <= 253-bit cofactors (already trial-divided by small primes)
extern "C" int mnt4_filter_5a(const u64 *cofs_u256, int nc, u64 max_p, u32 rho_steps, int nthreads, int *out_idx) {
    init_sp_primes();
    if (nthreads <= 0) nthreads = (int)std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::vector<int>> keep(nthreads);
    auto worker = [&](int tid) {
        auto &loc = keep[tid];
        for (int idx = tid; idx < nc; idx += nthreads) {
            u64 v[4] = {cofs_u256[idx*4], cofs_u256[idx*4+1], cofs_u256[idx*4+2], cofs_u256[idx*4+3]};
            if (is_smooth_u256(v, max_p, 1, rho_steps)) loc.push_back(idx);
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; t++) ths.emplace_back(worker, t);
    for (auto &t : ths) t.join();
    int out_n = 0;
    for (const auto &v : keep) for (int idx : v) out_idx[out_n++] = idx;
    return out_n;
}

#ifdef USE_GMP
static mpz_t g_pb_262k;
static std::once_flag g_pb_once;

static void init_pb_gmp() {
    std::call_once(g_pb_once, []() {
    const u32 LIM = 8388608;
    std::vector<u8> is_p(LIM + 1, 1);
    is_p[0] = is_p[1] = 0;
    for (u32 i = 2; (u64)i * i <= LIM; i++)
        if (is_p[i]) for (u32 j = i * i; j <= LIM; j += i) is_p[j] = 0;
    std::vector<u32> ps;
    ps.reserve(150000);
    for (u32 p = 2; p <= LIM; p++) {
        if (!is_p[p]) continue;
        if (p == 2 || p == 3 || p == 13 || p == 29) { ps.push_back(p); continue; }
        if (p <= 65536 && powmod64(29 % p, (p - 1) >> 1, p) != 1) { ps.push_back(p); continue; }
        if (is_f_deg1_split(p)) ps.push_back(p);
    }
    // Product tree in GMP
    size_t n = ps.size();
    std::vector<mpz_t*> lvl;
    for (size_t i = 0; i < n; i += 2) {
        mpz_t *z = new mpz_t[1];
        mpz_init_set_ui((*z), ps[i]);
        if (i + 1 < n) mpz_mul_ui((*z), (*z), ps[i + 1]);
        lvl.push_back(z);
    }
    while (lvl.size() > 1) {
        std::vector<mpz_t*> nxt;
        for (size_t i = 0; i < lvl.size(); i += 2) {
            if (i + 1 < lvl.size()) {
                mpz_mul((*lvl[i]), (*lvl[i]), (*lvl[i + 1]));
                mpz_clear((*lvl[i + 1]));
                delete[] lvl[i + 1];
                nxt.push_back(lvl[i]);
            } else {
                nxt.push_back(lvl[i]);
            }
        }
        lvl.swap(nxt);
    }
    mpz_init_set(g_pb_262k, (*lvl[0]));
    mpz_clear((*lvl[0]));
    delete[] lvl[0];
    });
}

extern "C" void mnt4_warmup() {
    init_sp_primes();
    init_minkowski_emb();
    init_pb_5b_1m();
    init_pb_gmp();
}

static inline void k2m_mpz(const mpz_t a0, const mpz_t a1, const mpz_t b0, const mpz_t b1,
                           mpz_t r0, mpz_t r1, mpz_t t1, mpz_t t2) {
    mpz_mul(t1, a0, b0);
    mpz_mul(t2, a1, b1);
    mpz_mul_ui(t2, t2, 7);
    mpz_add(r0, t1, t2);
    mpz_mul(t1, a0, b1);
    mpz_mul(t2, a1, b0);
    mpz_add(t1, t1, t2);
    mpz_mul(t2, a1, b1);
    mpz_add(r1, t1, t2);
}

struct NfScratch {
    mpz_t a[8], c00, c01, c10, c11, c20, c21, c30, c31, t0, t1, t2, t3, u0, u1, p00, p01, p10, p11, n0, n1;
    mpz_t tau0, tau1, tau20, tau21, tau30, tau31;
    NfScratch() {
        for (int i = 0; i < 8; i++) mpz_init(a[i]);
        mpz_inits(c00, c01, c10, c11, c20, c21, c30, c31, t0, t1, t2, t3, u0, u1, p00, p01, p10, p11, n0, n1, NULL);
        mpz_init_set_si(tau0, 17); mpz_init_set_si(tau1, -5);
        mpz_init_set_si(tau20, 464); mpz_init_set_si(tau21, -145);
        mpz_init_set_si(tau30, 12963); mpz_init_set_si(tau31, -4060);
    }
    ~NfScratch() {
        for (int i = 0; i < 8; i++) mpz_clear(a[i]);
        mpz_clears(c00, c01, c10, c11, c20, c21, c30, c31, t0, t1, t2, t3, u0, u1, p00, p01, p10, p11, n0, n1,
                   tau0, tau1, tau20, tau21, tau30, tau31, NULL);
    }
};

static inline void set_mpz_i128(mpz_t out, i128 v) {
    bool neg = (v < 0);
    u128 uv = neg ? (u128)(-v) : (u128)v;
    u64 limbs[2] = {(u64)uv, (u64)(uv >> 64)};
    mpz_import(out, limbs[1] ? 2 : 1, -1, sizeof(u64), 0, 0, limbs);
    if (neg) mpz_neg(out, out);
}

static void nf_deg3_mpz(const i64 v[8], mpz_t out, NfScratch &s) {
    i64 mv = 0;
    for (int i = 0; i < 8; i++) { i64 a = v[i] < 0 ? -v[i] : v[i]; if (a > mv) mv = a; }
    if (mv < (1LL << 18)) {
        // Fast native i128 path (n0, n1 <= ~2^118 << 2^127) -> only final norm in GMP
        auto k2m = [](i128 a0, i128 a1, i128 b0, i128 b1, i128 &r0, i128 &r1) {
            r0 = a0 * b0 + 7 * a1 * b1;
            r1 = a0 * b1 + a1 * b0 + a1 * b1;
        };
        i128 c00, c01, t0, t1, u0, u1, c10, c11, c20, c21, c30, c31;
        k2m(v[0], v[1], v[0], v[1], c00, c01);
        k2m(v[0], v[1], v[4], v[5], t0, t1);
        k2m(v[2], v[3], v[2], v[3], u0, u1);
        c10 = 2 * t0 - u0; c11 = 2 * t1 - u1;
        k2m(v[4], v[5], v[4], v[5], t0, t1);
        k2m(v[2], v[3], v[6], v[7], u0, u1);
        c20 = t0 - 2 * u0; c21 = t1 - 2 * u1;
        k2m(v[6], v[7], v[6], v[7], c30, c31);
        c30 = -c30; c31 = -c31;
        k2m(c20, c21, 464, -145, t0, t1);
        k2m(c30, c31, 12963, -4060, u0, u1);
        i128 p00 = c00 - t0 + u0, p01 = c01 - t1 + u1;
        k2m(c20, c21, 17, -5, t0, t1);
        i128 p10 = c10 - t0, p11 = c11 - t1;
        i128 n0, n1;
        k2m(p00, p01, p00, p01, n0, n1);
        k2m(p00, p01, p10, p11, t0, t1);
        k2m(t0, t1, 17, -5, u0, u1);
        n0 -= u0; n1 -= u1;
        k2m(p10, p11, p10, p11, t0, t1);
        k2m(t0, t1, 464, -145, u0, u1);
        n0 += u0; n1 += u1;
        set_mpz_i128(s.n0, n0);
        set_mpz_i128(s.n1, n1);
        mpz_mul(s.t0, s.n0, s.n0);
        mpz_mul(s.t1, s.n0, s.n1);
        mpz_add(s.t0, s.t0, s.t1);
        mpz_mul(s.t1, s.n1, s.n1);
        mpz_mul_ui(s.t1, s.t1, 7);
        mpz_sub(out, s.t0, s.t1);
        mpz_abs(out, out);
        return;
    }
    for (int i = 0; i < 8; i++) mpz_set_si(s.a[i], v[i]);
    k2m_mpz(s.a[0], s.a[1], s.a[0], s.a[1], s.c00, s.c01, s.t2, s.t3);
    k2m_mpz(s.a[0], s.a[1], s.a[4], s.a[5], s.t0, s.t1, s.t2, s.t3);
    k2m_mpz(s.a[2], s.a[3], s.a[2], s.a[3], s.u0, s.u1, s.t2, s.t3);
    mpz_mul_2exp(s.t0, s.t0, 1); mpz_sub(s.c10, s.t0, s.u0);
    mpz_mul_2exp(s.t1, s.t1, 1); mpz_sub(s.c11, s.t1, s.u1);
    k2m_mpz(s.a[4], s.a[5], s.a[4], s.a[5], s.t0, s.t1, s.t2, s.t3);
    k2m_mpz(s.a[2], s.a[3], s.a[6], s.a[7], s.u0, s.u1, s.t2, s.t3);
    mpz_mul_2exp(s.u0, s.u0, 1); mpz_sub(s.c20, s.t0, s.u0);
    mpz_mul_2exp(s.u1, s.u1, 1); mpz_sub(s.c21, s.t1, s.u1);
    k2m_mpz(s.a[6], s.a[7], s.a[6], s.a[7], s.c30, s.c31, s.t2, s.t3);
    mpz_neg(s.c30, s.c30); mpz_neg(s.c31, s.c31);
    k2m_mpz(s.c20, s.c21, s.tau20, s.tau21, s.t0, s.t1, s.t2, s.t3);
    k2m_mpz(s.c30, s.c31, s.tau30, s.tau31, s.u0, s.u1, s.t2, s.t3);
    mpz_sub(s.p00, s.c00, s.t0); mpz_add(s.p00, s.p00, s.u0);
    mpz_sub(s.p01, s.c01, s.t1); mpz_add(s.p01, s.p01, s.u1);
    k2m_mpz(s.c20, s.c21, s.tau0, s.tau1, s.t0, s.t1, s.t2, s.t3);
    mpz_sub(s.p10, s.c10, s.t0); mpz_sub(s.p11, s.c11, s.t1);
    k2m_mpz(s.p00, s.p01, s.p00, s.p01, s.n0, s.n1, s.t2, s.t3);
    k2m_mpz(s.p00, s.p01, s.p10, s.p11, s.t0, s.t1, s.t2, s.t3);
    k2m_mpz(s.t0, s.t1, s.tau0, s.tau1, s.u0, s.u1, s.t2, s.t3);
    mpz_sub(s.n0, s.n0, s.u0); mpz_sub(s.n1, s.n1, s.u1);
    k2m_mpz(s.p10, s.p11, s.p10, s.p11, s.t0, s.t1, s.t2, s.t3);
    k2m_mpz(s.t0, s.t1, s.tau20, s.tau21, s.u0, s.u1, s.t2, s.t3);
    mpz_add(s.n0, s.n0, s.u0); mpz_add(s.n1, s.n1, s.u1);
    mpz_mul(s.t0, s.n0, s.n0);
    mpz_mul(s.t1, s.n0, s.n1);
    mpz_add(s.t0, s.t0, s.t1);
    mpz_mul(s.t1, s.n1, s.n1);
    mpz_mul_ui(s.t1, s.t1, 7);
    mpz_sub(out, s.t0, s.t1);
    mpz_abs(out, out);
}

static inline float approx_nf_deg3_bits(const i64 v[8]) {
    auto k2m = [](double a0, double a1, double b0, double b1, double &r0, double &r1) {
        r0 = a0*b0 + 7.0*a1*b1; r1 = a0*b1 + a1*b0 + a1*b1;
    };
    double c00, c01, a02_0, a02_1, a11_0, a11_1, c10, c11, a22_0, a22_1, a13_0, a13_1, c20, c21, c30, c31;
    k2m((double)v[0], (double)v[1], (double)v[0], (double)v[1], c00, c01);
    k2m((double)v[0], (double)v[1], (double)v[4], (double)v[5], a02_0, a02_1);
    k2m((double)v[2], (double)v[3], (double)v[2], (double)v[3], a11_0, a11_1);
    c10 = 2.0*a02_0 - a11_0; c11 = 2.0*a02_1 - a11_1;
    k2m((double)v[4], (double)v[5], (double)v[4], (double)v[5], a22_0, a22_1);
    k2m((double)v[2], (double)v[3], (double)v[6], (double)v[7], a13_0, a13_1);
    c20 = a22_0 - 2.0*a13_0; c21 = a22_1 - 2.0*a13_1;
    k2m((double)v[6], (double)v[7], (double)v[6], (double)v[7], c30, c31);
    c30 = -c30; c31 = -c31;
    double t2c20, t2c21, t3c30, t3c31, tc20, tc21;
    k2m(c20, c21, 464.0, -145.0, t2c20, t2c21);
    k2m(c30, c31, 12963.0, -4060.0, t3c30, t3c31);
    k2m(c20, c21, 17.0, -5.0, tc20, tc21);
    double p00 = c00 - t2c20 + t3c30, p01 = c01 - t2c21 + t3c31;
    double p10 = c10 - tc20, p11 = c11 - tc21;
    double pp00, pp01, p01m0, p01m1, tp010, tp011, pp10, pp11, t2p10, t2p11;
    k2m(p00, p01, p00, p01, pp00, pp01);
    k2m(p00, p01, p10, p11, p01m0, p01m1);
    k2m(p01m0, p01m1, 17.0, -5.0, tp010, tp011);
    k2m(p10, p11, p10, p11, pp10, pp11);
    k2m(pp10, pp11, 464.0, -145.0, t2p10, t2p11);
    double n0 = pp00 - tp010 + t2p10, n1 = pp01 - tp011 + t2p11;
    double nf = std::fabs(n0*n0 + n0*n1 - 7.0*n1*n1);
    return (nf < 2.0) ? 999.0f : (float)std::log2(nf);
}

// Multi-thread C++ Stage-5A with exact GMP Bernstein product/remainder tree (f-split 1M when
// max_p >= 1M, fallback to 262k otherwise) and cooperative cancellation (<5ms abort).
// Returns 1 if a max_p-smooth split is found (writing step, tid, v[0..7] into out_buf), else 0.
extern "C" int mnt4_stage5a_gmp_cancelable(const u64 *h_starts, const u64 *gamma_u64, int nthreads,
                                           int trials_per_thread, u64 max_p, i64 *out_buf,
                                           u64 *out_vecs_tested, const volatile int *cancel_flag) {
    init_sp_primes();
    init_minkowski_emb();
    const bool use_1m_pb = (max_p >= PB_1M_LIM);
    if (use_1m_pb) init_pb_5b_1m();
    else init_pb_gmp();
    auto ld128 = [](const u64 *p) -> u128 { return (u128)p[0] | ((u128)p[1] << 64); };
    Fp4 gamma = {{ld128(gamma_u64), ld128(gamma_u64 + 2)}, {ld128(gamma_u64 + 4), ld128(gamma_u64 + 6)}};
    u128 absx = (u128)(-X_PARAM);
    Fp2 xtau = {fp_neg(fp_mul(absx, 17)), fp_mul(absx, 5)};
    Fp2 neg_xt = {fp_neg(xtau.c0), fp_neg(xtau.c1)};
    auto mul_w = [](Fp2 a) -> Fp2 {
        u128 a1_7 = fp_add(fp_add(fp_add(a.c1, a.c1), fp_add(a.c1, a.c1)), fp_add(fp_add(a.c1, a.c1), a.c1));
        return {a1_7, fp_add(a.c0, a.c1)};
    };
    Fp2 w_neg_xt = mul_w(neg_xt);

    std::atomic<bool> found{false};
    auto should_stop = [&]() -> bool {
        return found.load(std::memory_order_relaxed) || (cancel_flag && *cancel_flag != 0);
    };
    std::atomic<u64> total_vecs{0};
    int pbits = max_p ? (64 - __builtin_clzll(max_p)) : 44;
    int cof_lim = std::min(166, 4 * pbits);

    auto worker = [&](int tid) {
        const u64 *hp = h_starts + tid * 8;
        Fp4 cur = {{ld128(hp), ld128(hp + 2)}, {ld128(hp + 4), ld128(hp + 6)}};
        NfScratch nf_scratch;
        struct CandV { i64 step; i64 v[8]; };
        std::vector<CandV> batch;
        batch.reserve(16448);

        // Pre-allocated flat mpz_t pool per thread (zero heap churn per flush, RAII cleanup)
        struct MpzBox { mpz_t z; MpzBox() { mpz_init(z); } ~MpzBox() { mpz_clear(z); } MpzBox(const MpzBox&) = delete; };
        constexpr size_t MAX_M = 16448;
        auto tree_pool = std::make_unique<MpzBox[]>(2 * MAX_M + 64);
        auto rem_a = std::make_unique<MpzBox[]>(MAX_M + 16);
        auto rem_b = std::make_unique<MpzBox[]>(MAX_M + 16);
        mpz_t x_tmp, g_tmp;
        mpz_inits(x_tmp, g_tmp, NULL);

        auto flush_batch = [&]() {
            size_t m = batch.size();
            if (m == 0 || should_stop()) { batch.clear(); return; }
            if (m > MAX_M) m = MAX_M;
            total_vecs.fetch_add(m, std::memory_order_relaxed);
            // Build flat product tree in GMP
            std::vector<size_t> lvl_off, lvl_len;
            lvl_off.reserve(20); lvl_len.reserve(20);
            lvl_off.push_back(0); lvl_len.push_back(m);
            for (size_t i = 0; i < m; i++) {
                nf_deg3_mpz(batch[i].v, tree_pool[i].z, nf_scratch);
                if (mpz_cmp_ui(tree_pool[i].z, 2) < 0) mpz_set_ui(tree_pool[i].z, 1);
            }
            size_t pool_pos = m;
            while (lvl_len.back() > 1) {
                size_t prev_off = lvl_off.back();
                size_t pn = lvl_len.back();
                size_t nn = (pn + 1) >> 1;
                lvl_off.push_back(pool_pos);
                lvl_len.push_back(nn);
                for (size_t i = 0; i < pn; i += 2) {
                    if (i + 1 < pn) mpz_mul(tree_pool[pool_pos + (i >> 1)].z, tree_pool[prev_off + i].z, tree_pool[prev_off + i + 1].z);
                    else mpz_set(tree_pool[pool_pos + (i >> 1)].z, tree_pool[prev_off + i].z);
                }
                pool_pos += nn;
            }
            // Remainder tree down using ping-pong rem_a / rem_b against f-split 1M (or 262k fallback) product tree
            MpzBox *cur_r = rem_a.get(), *nxt_r = rem_b.get();
            mpz_mod(cur_r[0].z, use_1m_pb ? g_pb_f5b : g_pb_262k, tree_pool[lvl_off.back()].z);
            for (int lvl = (int)lvl_off.size() - 2; lvl >= 0; lvl--) {
                size_t off = lvl_off[lvl];
                size_t len = lvl_len[lvl];
                for (size_t i = 0; i < len; i++) {
                    mpz_mod(nxt_r[i].z, cur_r[i >> 1].z, tree_pool[off + i].z);
                }
                std::swap(cur_r, nxt_r);
            }
            // Check leaves
            for (size_t i = 0; i < m && !should_stop(); i++) {
                mpz_set(x_tmp, tree_pool[i].z);
                if (mpz_cmp_ui(x_tmp, 1) <= 0) continue;
                mpz_gcd(g_tmp, x_tmp, cur_r[i].z);
                while (mpz_cmp_ui(g_tmp, 1) > 0) {
                    mpz_divexact(x_tmp, x_tmp, g_tmp);
                    mpz_gcd(g_tmp, x_tmp, g_tmp);
                }
                size_t bl = mpz_sizeinbase(x_tmp, 2);
                if ((int)bl <= cof_lim && bl <= 253) {
                    u64 cof[4] = {0, 0, 0, 0};
                    size_t cnt = 0;
                    mpz_export(cof, &cnt, -1, sizeof(u64), 0, 0, x_tmp);
                    u32 rsteps = (bl <= 126) ? 1800000u : ((bl <= 152) ? 1200000u : 700000u);
                    if (is_smooth_u256(cof, max_p, 1, rsteps, 253, false)) {
                        bool exp = false;
                        if (found.compare_exchange_strong(exp, true)) {
                            out_buf[0] = batch[i].step;
                            out_buf[1] = tid;
                            for (int t = 0; t < 8; t++) out_buf[2 + t] = batch[i].v[t];
                        }
                    }
                }
            }
            batch.clear();
        };

        // Montgomery batch inversion across 64 Fp4 steps (64x fewer fp_inv calls)
        constexpr int MB = 64;
        Fp4 curs[MB];
        u128 norms[MB], pref[MB];
        for (int base = 0; base < trials_per_thread && !should_stop(); base += MB) {
            int nb = std::min(MB, trials_per_thread - base);
            u128 acc = 1;
            for (int q = 0; q < nb; q++) {
                curs[q] = cur;
                cur = fp4_mul(cur, gamma, xtau);
                u128 a00 = fp_mul(curs[q].u1.c0, curs[q].u1.c0);
                u128 a01 = fp_mul(curs[q].u1.c0, curs[q].u1.c1);
                u128 a11 = fp_mul(curs[q].u1.c1, curs[q].u1.c1);
                u128 a11_7 = fp_add(fp_add(fp_add(a11, a11), fp_add(a11, a11)), fp_add(fp_add(a11, a11), a11));
                u128 nm = fp_sub(fp_add(a00, a01), a11_7);
                norms[q] = nm;
                pref[q] = acc;
                if (nm != 0) acc = fp_mul(acc, nm);
            }
            u128 inv_acc = fp_inv(acc);
            u128 inv_norms[MB];
            for (int q = nb - 1; q >= 0; q--) {
                if (norms[q] != 0) {
                    inv_norms[q] = fp_mul(inv_acc, pref[q]);
                    inv_acc = fp_mul(inv_acc, norms[q]);
                } else {
                    inv_norms[q] = 0;
                }
            }
            for (int q = 0; q < nb && !should_stop(); q++) {
                if (norms[q] == 0) continue;
                int step = base + q;
                Fp2 c = fp2_conj(curs[q].u1);
                Fp2 u1_inv = {fp_mul(c.c0, inv_norms[q]), fp_mul(c.c1, inv_norms[q])};
                Fp2 mu = fp2_mul(curs[q].u0, u1_inv);
                Fp2 w_mu = mul_w(mu);
                Fp2 mx = fp2_mul(mu, xtau);
                Fp2 w_mx = mul_w(mx);
                Fp2 cols[6] = {mu, w_mu, neg_xt, w_neg_xt, mx, w_mx};
                i128 B[8][8];
                std::memset(B, 0, sizeof(B));
                B[0][0] = (i128)P_MOD; B[1][1] = (i128)P_MOD;
                const u128 HALF_P = P_MOD >> 1;
                for (int col = 0; col < 6; col++) {
                    B[2 + col][0] = (cols[col].c0 > HALF_P) ? ((i128)cols[col].c0 - (i128)P_MOD) : (i128)cols[col].c0;
                    B[2 + col][1] = (cols[col].c1 > HALF_P) ? ((i128)cols[col].c1 - (i128)P_MOD) : (i128)cols[col].c1;
                    B[2 + col][2 + col] = 1;
                }
                lll_8d(B);
                i64 rows[6][8];
                int nrows = 0;
                for (int r = 0; r < 6; r++) {
                    bool ok64 = true;
                    for (int t = 0; t < 8; t++) {
                        if (B[r][t] > (i128)1000000000000000LL || B[r][t] < (i128)-1000000000000000LL) { ok64 = false; break; }
                        rows[nrows][t] = (i64)B[r][t];
                    }
                    if (ok64) nrows++;
                }
                float seen_nb[96];
                int n_seen = 0;
                auto add_v = [&](const i64 v[8]) {
                    if ((v[2]|v[3]|v[6]|v[7]) == 0) return;
                    float nbv = approx_nf_deg3_bits(v);
                    if (nbv <= 276.0f) {
                        for (int k = 0; k < n_seen; k++) {
                            if (std::fabs(nbv - seen_nb[k]) < 1e-4f) return;
                        }
                        if (n_seen < 96) seen_nb[n_seen++] = nbv;
                        CandV cv; cv.step = step;
                        for (int t = 0; t < 8; t++) cv.v[t] = v[t];
                        batch.push_back(cv);
                    }
                };
                for (int r = 0; r < nrows; r++) add_v(rows[r]);
                int nc2 = std::min(nrows, 6);
                for (int i = 0; i < nc2; i++) {
                    for (int j = i + 1; j < nc2; j++) {
                        i64 vp[8], vm[8];
                        for (int t = 0; t < 8; t++) { vp[t] = rows[i][t] + rows[j][t]; vm[t] = rows[i][t] - rows[j][t]; }
                        add_v(vp); add_v(vm);
                    }
                }
                int nc2b = std::min(nrows, 5);
                for (int i = 0; i < nc2b; i++) {
                    for (int j = 0; j < nc2b; j++) {
                        if (i == j) continue;
                        i64 vp[8], vm[8];
                        for (int t = 0; t < 8; t++) {
                            vp[t] = 2 * rows[i][t] + rows[j][t];
                            vm[t] = 2 * rows[i][t] - rows[j][t];
                        }
                        add_v(vp); add_v(vm);
                    }
                }
                int nc3 = std::min(nrows, 5);
                for (int i = 0; i < nc3; i++) {
                    for (int j = i + 1; j < nc3; j++) {
                        for (int k = j + 1; k < nc3; k++) {
                            i64 v1[8], v2[8], v3[8], v4[8];
                            for (int t = 0; t < 8; t++) {
                                v1[t] = rows[i][t] + rows[j][t] + rows[k][t];
                                v2[t] = rows[i][t] + rows[j][t] - rows[k][t];
                                v3[t] = rows[i][t] - rows[j][t] + rows[k][t];
                                v4[t] = rows[i][t] - rows[j][t] - rows[k][t];
                            }
                            add_v(v1); add_v(v2); add_v(v3); add_v(v4);
                        }
                    }
                }
                if (batch.size() >= 4096) flush_batch();
            }
        }
        flush_batch();
        mpz_clears(x_tmp, g_tmp, NULL);
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; t++) ths.emplace_back(worker, t);
    for (auto &t : ths) t.join();
    if (out_vecs_tested) *out_vecs_tested = total_vecs.load();
    return found.load() ? 1 : 0;
}

extern "C" int mnt4_stage5a_gmp(const u64 *h_starts, const u64 *gamma_u64, int nthreads,
                                int trials_per_thread, u64 max_p, i64 *out_buf, u64 *out_vecs_tested) {
    return mnt4_stage5a_gmp_cancelable(h_starts, gamma_u64, nthreads, trials_per_thread, max_p, out_buf, out_vecs_tested, nullptr);
}

// Generate (mu, w*mu, mu*xtau, w*mu*xtau) columns in parallel via Montgomery batch inversion.
// Output per trial is 16 u64s: 4 Fp2s x 2 coords x (lo, hi).
// Also writes the 2 fixed columns (neg_xt, w_neg_xt) into fixed_cols (8 u64s) if non-null.
extern "C" int mnt4_gen_cols(const u64 *h_starts, const u64 *gamma_u64, int nthreads,
                             int steps_per_thr, u64 *out_cols, u64 *fixed_cols) {
    auto ld128 = [](const u64 *p) -> u128 { return (u128)p[0] | ((u128)p[1] << 64); };
    auto st128 = [](u64 *p, u128 v) { p[0] = (u64)v; p[1] = (u64)(v >> 64); };
    Fp4 gamma = {{ld128(gamma_u64), ld128(gamma_u64 + 2)}, {ld128(gamma_u64 + 4), ld128(gamma_u64 + 6)}};
    u128 absx = (u128)(-X_PARAM);
    Fp2 xtau = {fp_neg(fp_mul(absx, 17)), fp_mul(absx, 5)};
    Fp2 neg_xt = {fp_neg(xtau.c0), fp_neg(xtau.c1)};
    auto mul_w = [](Fp2 a) -> Fp2 {
        u128 a1_7 = fp_add(fp_add(fp_add(a.c1, a.c1), fp_add(a.c1, a.c1)), fp_add(fp_add(a.c1, a.c1), a.c1));
        return {a1_7, fp_add(a.c0, a.c1)};
    };
    Fp2 w_neg_xt = mul_w(neg_xt);
    if (fixed_cols) {
        st128(fixed_cols + 0, neg_xt.c0);   st128(fixed_cols + 2, neg_xt.c1);
        st128(fixed_cols + 4, w_neg_xt.c0); st128(fixed_cols + 6, w_neg_xt.c1);
    }

    auto worker = [&](int tid) {
        const u64 *hp = h_starts + tid * 8;
        Fp4 cur = {{ld128(hp), ld128(hp + 2)}, {ld128(hp + 4), ld128(hp + 6)}};
        constexpr int MB = 64;
        Fp4 curs[MB];
        u128 norms[MB], pref[MB], inv_norms[MB];
        for (int base = 0; base < steps_per_thr; base += MB) {
            int nb = std::min(MB, steps_per_thr - base);
            u128 acc = 1;
            for (int q = 0; q < nb; q++) {
                curs[q] = cur;
                cur = fp4_mul(cur, gamma, xtau);
                u128 a00 = fp_mul(curs[q].u1.c0, curs[q].u1.c0);
                u128 a01 = fp_mul(curs[q].u1.c0, curs[q].u1.c1);
                u128 a11 = fp_mul(curs[q].u1.c1, curs[q].u1.c1);
                u128 a11_7 = fp_add(fp_add(fp_add(a11, a11), fp_add(a11, a11)), fp_add(fp_add(a11, a11), a11));
                u128 nm = fp_sub(fp_add(a00, a01), a11_7);
                norms[q] = nm;
                pref[q] = acc;
                if (nm != 0) acc = fp_mul(acc, nm);
            }
            u128 inv_acc = fp_inv(acc);
            for (int q = nb - 1; q >= 0; q--) {
                if (norms[q] != 0) {
                    inv_norms[q] = fp_mul(inv_acc, pref[q]);
                    inv_acc = fp_mul(inv_acc, norms[q]);
                } else {
                    inv_norms[q] = 0;
                }
            }
            for (int q = 0; q < nb; q++) {
                size_t gid = (size_t)tid * steps_per_thr + (size_t)(base + q);
                u64 *dst = out_cols + gid * 16;
                if (norms[q] == 0) {
                    std::memset(dst, 0, 16 * sizeof(u64));
                    continue;
                }
                Fp2 c = fp2_conj(curs[q].u1);
                Fp2 u1_inv = {fp_mul(c.c0, inv_norms[q]), fp_mul(c.c1, inv_norms[q])};
                Fp2 mu = fp2_mul(curs[q].u0, u1_inv);
                Fp2 w_mu = mul_w(mu);
                Fp2 mx = fp2_mul(mu, xtau);
                Fp2 w_mx = mul_w(mx);
                st128(dst + 0,  mu.c0);   st128(dst + 2,  mu.c1);
                st128(dst + 4,  w_mu.c0); st128(dst + 6,  w_mu.c1);
                st128(dst + 8,  mx.c0);   st128(dst + 10, mx.c1);
                st128(dst + 12, w_mx.c0); st128(dst + 14, w_mx.c1);
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; t++) ths.emplace_back(worker, t);
    for (auto &t : ths) t.join();
    return nthreads * steps_per_thr;
}

extern "C" void mnt4_warmup_5a() {
    init_sp_primes();
    init_minkowski_emb();
#ifdef USE_GMP
    init_pb_gmp();
    init_pb_5b_1m();
#endif
}

// 12-thread GMP Bernstein batch smoothness check on candidate vectors from GPU (each 9 i64s: gid, v[0..7]).
// Returns index in [0, n_vecs-1] of first max_p-smooth candidate, or -1 if none.
extern "C" int mnt4_bernstein_check(const i64 *in_vecs, int n_vecs, u64 max_p, int nthreads) {
    if (n_vecs <= 0) return -1;
    init_sp_primes();
    const bool use_1m = (max_p >= PB_1M_LIM);
    if (use_1m) init_pb_5b_1m();
    else init_pb_gmp();
    if (nthreads <= 0) nthreads = (int)std::max(1u, std::thread::hardware_concurrency());
    int pbits = max_p ? (64 - __builtin_clzll(max_p)) : 44;
    int cof_lim = std::min(166, 4 * pbits);
    std::atomic<int> hit_idx{-1};

    // Deduplicate C4 conjugates (identical 270-bit norms) before building GMP product trees (~3-4x speedup!)
    int n_uniq = 0;
    std::vector<int> uniq_idx;
    uniq_idx.reserve(n_vecs);
    {
        std::vector<std::pair<u64, int>> hashes;
        hashes.reserve(n_vecs);
        for (int i = 0; i < n_vecs; i++) {
            const i64 *v = in_vecs + (size_t)i * 9 + 1;
            // Fast norm-based hash using approx_nf_deg3_bits quantized + gid (same LLL conjugates have identical nb)
            float nb = approx_nf_deg3_bits(v);
            u64 key = ((u64)in_vecs[(size_t)i * 9] << 24) ^ (u64)std::llround((double)nb * 10000.0);
            hashes.push_back({key, i});
        }
        std::sort(hashes.begin(), hashes.end());
        for (size_t i = 0; i < hashes.size(); i++) {
            if (i == 0 || hashes[i].first != hashes[i - 1].first) {
                uniq_idx.push_back(hashes[i].second);
            }
        }
        n_uniq = (int)uniq_idx.size();
    }
    if (n_uniq <= 0) return -1;

    int chunk = (n_uniq + nthreads - 1) / nthreads;
    const mpz_t &pb = use_1m ? g_pb_f5b : g_pb_262k;
    auto worker = [&](int tid) {
        int lo = tid * chunk;
        int hi = std::min(n_uniq, lo + chunk);
        if (lo >= hi) return;
        NfScratch nf_scratch;
        const int BSZ = 2048;
        Bernstein5BPool bpool;
        bpool.ensure((size_t)std::min(BSZ, hi - lo));
        auto *tree = bpool.tree.get();
        std::vector<size_t> lvl_off, lvl_len;
        lvl_off.reserve(16);
        lvl_len.reserve(16);
        for (int b0 = lo; b0 < hi && hit_idx.load(std::memory_order_relaxed) < 0; b0 += BSZ) {
            int m = std::min(BSZ, hi - b0);
            lvl_off.clear();
            lvl_len.clear();
            lvl_off.push_back(0);
            lvl_len.push_back((size_t)m);
            for (int i = 0; i < m; i++) {
                nf_deg3_mpz(in_vecs + (size_t)uniq_idx[b0 + i] * 9 + 1, tree[i].z, nf_scratch);
                if (mpz_cmp_ui(tree[i].z, 2) < 0) mpz_set_ui(tree[i].z, 1);
            }
            size_t pos = (size_t)m;
            while (lvl_len.back() > 1) {
                size_t po = lvl_off.back(), pn = lvl_len.back(), nn = (pn + 1) >> 1;
                lvl_off.push_back(pos);
                lvl_len.push_back(nn);
                for (size_t i = 0; i < pn; i += 2) {
                    if (i + 1 < pn) mpz_mul(tree[pos + (i >> 1)].z, tree[po + i].z, tree[po + i + 1].z);
                    else mpz_set(tree[pos + (i >> 1)].z, tree[po + i].z);
                }
                pos += nn;
            }
            auto *cr = bpool.ra.get(), *nr = bpool.rb.get();
            mpz_mod(cr[0].z, pb, tree[lvl_off.back()].z);
            for (int lvl = (int)lvl_off.size() - 2; lvl >= 0; lvl--) {
                size_t off = lvl_off[lvl], len = lvl_len[lvl];
                for (size_t i = 0; i < len; i++) mpz_mod(nr[i].z, cr[i >> 1].z, tree[off + i].z);
                std::swap(cr, nr);
            }
            for (int i = 0; i < m && hit_idx.load(std::memory_order_relaxed) < 0; i++) {
                mpz_set(bpool.x, tree[i].z);
                if (mpz_cmp_ui(bpool.x, 1) <= 0) continue;
                mpz_gcd(bpool.g, bpool.x, cr[i].z);
                while (mpz_cmp_ui(bpool.g, 1) > 0) {
                    mpz_divexact(bpool.x, bpool.x, bpool.g);
                    mpz_gcd(bpool.g, bpool.x, bpool.g);
                }
                size_t bl = mpz_sizeinbase(bpool.x, 2);
                if ((int)bl <= cof_lim && bl <= 253) {
                    u64 cof[4] = {0, 0, 0, 0};
                    size_t cnt = 0;
                    mpz_export(cof, &cnt, -1, sizeof(u64), 0, 0, bpool.x);
                    u32 rsteps = (bl <= 126) ? 400000u : 250000u;
                    bool do_td = !use_1m;
                    if (is_smooth_u256(cof, max_p, 1, rsteps, 253, do_td, 131072u)) {
                        int exp = -1;
                        hit_idx.compare_exchange_strong(exp, uniq_idx[b0 + i]);
                    }
                }
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; t++) ths.emplace_back(worker, t);
    for (auto &t : ths) t.join();
    return hit_idx.load();
}

// Fast 12-thread CPU 8D LLL short-vector generator (no Bernstein), emitting (gid, v[0..7])
// with approx_nf_deg3_bits(v) <= max_nb for Apple Metal GPU batch scoring.
extern "C" int mnt4_gen_vecs(const u64 *h_starts, const u64 *gamma_u64, int nthreads,
                             int steps_per_thr, float max_nb, int max_out, i64 *out_vecs) {
    init_minkowski_emb();
    auto ld128 = [](const u64 *p) -> u128 { return (u128)p[0] | ((u128)p[1] << 64); };
    Fp4 gamma = {{ld128(gamma_u64), ld128(gamma_u64 + 2)}, {ld128(gamma_u64 + 4), ld128(gamma_u64 + 6)}};
    u128 absx = (u128)(-X_PARAM);
    Fp2 xtau = {fp_neg(fp_mul(absx, 17)), fp_mul(absx, 5)};
    Fp2 neg_xt = {fp_neg(xtau.c0), fp_neg(xtau.c1)};
    auto mul_w = [](Fp2 a) -> Fp2 {
        u128 a1_7 = fp_add(fp_add(fp_add(a.c1, a.c1), fp_add(a.c1, a.c1)), fp_add(fp_add(a.c1, a.c1), a.c1));
        return {a1_7, fp_add(a.c0, a.c1)};
    };
    Fp2 w_neg_xt = mul_w(neg_xt);
    std::atomic<int> out_cnt{0};

    auto worker = [&](int tid) {
        const u64 *hp = h_starts + tid * 8;
        Fp4 cur = {{ld128(hp), ld128(hp + 2)}, {ld128(hp + 4), ld128(hp + 6)}};
        constexpr int MB = 64;
        Fp4 curs[MB];
        u128 norms[MB], pref[MB], inv_norms[MB];
        for (int base = 0; base < steps_per_thr && out_cnt.load(std::memory_order_relaxed) < max_out; base += MB) {
            int nb = std::min(MB, steps_per_thr - base);
            u128 acc = 1;
            for (int q = 0; q < nb; q++) {
                curs[q] = cur;
                cur = fp4_mul(cur, gamma, xtau);
                u128 a00 = fp_mul(curs[q].u1.c0, curs[q].u1.c0);
                u128 a01 = fp_mul(curs[q].u1.c0, curs[q].u1.c1);
                u128 a11 = fp_mul(curs[q].u1.c1, curs[q].u1.c1);
                u128 a11_7 = fp_add(fp_add(fp_add(a11, a11), fp_add(a11, a11)), fp_add(fp_add(a11, a11), a11));
                u128 nm = fp_sub(fp_add(a00, a01), a11_7);
                norms[q] = nm;
                pref[q] = acc;
                if (nm != 0) acc = fp_mul(acc, nm);
            }
            u128 inv_acc = fp_inv(acc);
            for (int q = nb - 1; q >= 0; q--) {
                if (norms[q] != 0) {
                    inv_norms[q] = fp_mul(inv_acc, pref[q]);
                    inv_acc = fp_mul(inv_acc, norms[q]);
                } else {
                    inv_norms[q] = 0;
                }
            }
            for (int q = 0; q < nb && out_cnt.load(std::memory_order_relaxed) < max_out; q++) {
                if (norms[q] == 0) continue;
                i64 gid = (i64)tid * steps_per_thr + (base + q);
                Fp2 c = fp2_conj(curs[q].u1);
                Fp2 u1_inv = {fp_mul(c.c0, inv_norms[q]), fp_mul(c.c1, inv_norms[q])};
                Fp2 mu = fp2_mul(curs[q].u0, u1_inv);
                Fp2 w_mu = mul_w(mu);
                Fp2 mx = fp2_mul(mu, xtau);
                Fp2 w_mx = mul_w(mx);
                Fp2 cols[6] = {mu, w_mu, neg_xt, w_neg_xt, mx, w_mx};
                i128 B[8][8];
                std::memset(B, 0, sizeof(B));
                B[0][0] = (i128)P_MOD; B[1][1] = (i128)P_MOD;
                const u128 HALF_P = P_MOD >> 1;
                for (int col = 0; col < 6; col++) {
                    B[2 + col][0] = (cols[col].c0 > HALF_P) ? ((i128)cols[col].c0 - (i128)P_MOD) : (i128)cols[col].c0;
                    B[2 + col][1] = (cols[col].c1 > HALF_P) ? ((i128)cols[col].c1 - (i128)P_MOD) : (i128)cols[col].c1;
                    B[2 + col][2 + col] = 1;
                }
                lll_8d(B);
                i64 rows[6][8];
                int nrows = 0;
                for (int r = 0; r < 6; r++) {
                    bool ok64 = true;
                    for (int t = 0; t < 8; t++) {
                        if (B[r][t] > (i128)1000000000000000LL || B[r][t] < (i128)-1000000000000000LL) { ok64 = false; break; }
                        rows[nrows][t] = (i64)B[r][t];
                    }
                    if (ok64) nrows++;
                }
                float seen_nb[64];
                int n_seen = 0;
                auto add_v = [&](const i64 v[8]) {
                    if ((v[2]|v[3]|v[6]|v[7]) == 0) return;
                    float nbv = approx_nf_deg3_bits(v);
                    if (nbv <= max_nb) {
                        for (int k = 0; k < n_seen; k++) {
                            if (std::fabs(nbv - seen_nb[k]) < 1e-4f) return;
                        }
                        if (n_seen < 64) seen_nb[n_seen++] = nbv;
                        int slot = out_cnt.fetch_add(1, std::memory_order_relaxed);
                        if (slot < max_out) {
                            i64 *dst = out_vecs + (size_t)slot * 9;
                            dst[0] = gid;
                            for (int t = 0; t < 8; t++) dst[1 + t] = v[t];
                        }
                    }
                };
                for (int r = 0; r < nrows; r++) add_v(rows[r]);
                int nc2 = std::min(nrows, 5);
                for (int i = 0; i < nc2; i++) {
                    for (int j = i + 1; j < nc2; j++) {
                        i64 vp[8], vm[8];
                        for (int t = 0; t < 8; t++) { vp[t] = rows[i][t] + rows[j][t]; vm[t] = rows[i][t] - rows[j][t]; }
                        add_v(vp); add_v(vm);
                    }
                }
                int nc2b = std::min(nrows, 4);
                for (int i = 0; i < nc2b; i++) {
                    for (int j = 0; j < nc2b; j++) {
                        if (i == j) continue;
                        i64 vp[8], vm[8];
                        for (int t = 0; t < 8; t++) {
                            vp[t] = 2 * rows[i][t] + rows[j][t];
                            vm[t] = 2 * rows[i][t] - rows[j][t];
                        }
                        add_v(vp); add_v(vm);
                    }
                }
                int nc3 = std::min(nrows, 4);
                for (int i = 0; i < nc3; i++) {
                    for (int j = i + 1; j < nc3; j++) {
                        for (int k = j + 1; k < nc3; k++) {
                            i64 v1[8], v2[8], v3[8], v4[8];
                            for (int t = 0; t < 8; t++) {
                                v1[t] = rows[i][t] + rows[j][t] + rows[k][t];
                                v2[t] = rows[i][t] + rows[j][t] - rows[k][t];
                                v3[t] = rows[i][t] - rows[j][t] + rows[k][t];
                                v4[t] = rows[i][t] - rows[j][t] - rows[k][t];
                            }
                            add_v(v1); add_v(v2); add_v(v3); add_v(v4);
                        }
                    }
                }
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; t++) ths.emplace_back(worker, t);
    for (auto &t : ths) t.join();
    return std::min(out_cnt.load(), max_out);
}

// Fast 12-thread CPU 8D LLL basis generator for Metal GPU linear-combination enumeration.
// Writes (gid, rows[0..5][0..7]) = 49 int64_t per valid LLL basis into out_bases.
extern "C" int mnt4_gen_bases(const u64 *h_starts, const u64 *gamma_u64, int nthreads,
                              int steps_per_thr, int max_out, i64 *out_bases) {
    init_minkowski_emb();
    auto ld128 = [](const u64 *p) -> u128 { return (u128)p[0] | ((u128)p[1] << 64); };
    Fp4 gamma = {{ld128(gamma_u64), ld128(gamma_u64 + 2)}, {ld128(gamma_u64 + 4), ld128(gamma_u64 + 6)}};
    u128 absx = (u128)(-X_PARAM);
    Fp2 xtau = {fp_neg(fp_mul(absx, 17)), fp_mul(absx, 5)};
    Fp2 neg_xt = {fp_neg(xtau.c0), fp_neg(xtau.c1)};
    auto mul_w = [](Fp2 a) -> Fp2 {
        u128 a1_7 = fp_add(fp_add(fp_add(a.c1, a.c1), fp_add(a.c1, a.c1)), fp_add(fp_add(a.c1, a.c1), a.c1));
        return {a1_7, fp_add(a.c0, a.c1)};
    };
    Fp2 w_neg_xt = mul_w(neg_xt);
    std::atomic<int> out_cnt{0};

    auto worker = [&](int tid) {
        const u64 *hp = h_starts + tid * 8;
        Fp4 cur = {{ld128(hp), ld128(hp + 2)}, {ld128(hp + 4), ld128(hp + 6)}};
        constexpr int MB = 64;
        Fp4 curs[MB];
        u128 norms[MB], pref[MB], inv_norms[MB];
        for (int base = 0; base < steps_per_thr && out_cnt.load(std::memory_order_relaxed) < max_out; base += MB) {
            int nb = std::min(MB, steps_per_thr - base);
            u128 acc = 1;
            for (int q = 0; q < nb; q++) {
                curs[q] = cur;
                cur = fp4_mul(cur, gamma, xtau);
                u128 a00 = fp_mul(curs[q].u1.c0, curs[q].u1.c0);
                u128 a01 = fp_mul(curs[q].u1.c0, curs[q].u1.c1);
                u128 a11 = fp_mul(curs[q].u1.c1, curs[q].u1.c1);
                u128 a11_7 = fp_add(fp_add(fp_add(a11, a11), fp_add(a11, a11)), fp_add(fp_add(a11, a11), a11));
                u128 nm = fp_sub(fp_add(a00, a01), a11_7);
                norms[q] = nm;
                pref[q] = acc;
                if (nm != 0) acc = fp_mul(acc, nm);
            }
            u128 inv_acc = fp_inv(acc);
            for (int q = nb - 1; q >= 0; q--) {
                if (norms[q] != 0) {
                    inv_norms[q] = fp_mul(inv_acc, pref[q]);
                    inv_acc = fp_mul(inv_acc, norms[q]);
                } else {
                    inv_norms[q] = 0;
                }
            }
            for (int q = 0; q < nb && out_cnt.load(std::memory_order_relaxed) < max_out; q++) {
                if (norms[q] == 0) continue;
                i64 gid = (i64)tid * steps_per_thr + (base + q);
                Fp2 c = fp2_conj(curs[q].u1);
                Fp2 u1_inv = {fp_mul(c.c0, inv_norms[q]), fp_mul(c.c1, inv_norms[q])};
                Fp2 mu = fp2_mul(curs[q].u0, u1_inv);
                Fp2 w_mu = mul_w(mu);
                Fp2 mx = fp2_mul(mu, xtau);
                Fp2 w_mx = mul_w(mx);
                Fp2 cols[6] = {mu, w_mu, neg_xt, w_neg_xt, mx, w_mx};
                i128 B[8][8];
                std::memset(B, 0, sizeof(B));
                B[0][0] = (i128)P_MOD; B[1][1] = (i128)P_MOD;
                const u128 HALF_P = P_MOD >> 1;
                for (int col = 0; col < 6; col++) {
                    B[2 + col][0] = (cols[col].c0 > HALF_P) ? ((i128)cols[col].c0 - (i128)P_MOD) : (i128)cols[col].c0;
                    B[2 + col][1] = (cols[col].c1 > HALF_P) ? ((i128)cols[col].c1 - (i128)P_MOD) : (i128)cols[col].c1;
                    B[2 + col][2 + col] = 1;
                }
                lll_8d(B);
                i64 rows[6][8];
                int nrows = 0;
                for (int r = 0; r < 6; r++) {
                    bool ok64 = true;
                    for (int t = 0; t < 8; t++) {
                        if (B[r][t] > (i128)1000000000000000LL || B[r][t] < (i128)-1000000000000000LL) { ok64 = false; break; }
                        rows[nrows][t] = (i64)B[r][t];
                    }
                    if (ok64) nrows++;
                }
                if (nrows < 4) continue;
                for (int r = nrows; r < 6; r++)
                    for (int t = 0; t < 8; t++) rows[r][t] = 0;
                int slot = out_cnt.fetch_add(1, std::memory_order_relaxed);
                if (slot < max_out) {
                    i64 *dst = out_bases + (size_t)slot * 49;
                    dst[0] = gid;
                    std::memcpy(dst + 1, rows, 48 * sizeof(i64));
                }
            }
        }
    };
    std::vector<std::thread> ths;
    for (int t = 0; t < nthreads; t++) ths.emplace_back(worker, t);
    for (auto &t : ths) t.join();
    return std::min(out_cnt.load(), max_out);
}
#endif

// Fast C++ weighted 4D LLL for special-q ideal (q, w - wq, x - rq).
// Returns 1 on success (writing 16 int64s row-major into out_B), 0 on overflow fallback.
extern "C" int mnt4_lll_4d_q(u64 q, u64 wq, u64 rq, double mult, i64 *out_B) {
    const double s29 = std::sqrt(29.0);
    const double w1 = 0.5 * (1.0 + s29), w2 = 0.5 * (1.0 - s29);
    const double st1 = mult * std::sqrt(17.0 - 5.0 * w1);
    const double st2 = mult * std::sqrt(17.0 - 5.0 * w2);
    u64 wr = (u64)(((u128)wq * rq) % q);
    i128 B[4][4] = {
        {(i128)q, 0, 0, 0},
        {-(i128)wq, 1, 0, 0},
        {-(i128)rq, 0, 1, 0},
        {(wr == 0 ? (i128)0 : (i128)(q - wr) - (i128)q), 0, 0, 1}
    };
    // Ensure B[3][0] = -(wq * rq) % q in [0, q-1] -> same lattice as -(i128)wr
    B[3][0] = -(i128)wr;
    double E[4][4], Bo[4][4], mu[4][4], Bn[4];
    auto emb_row = [&](int i) {
        double v0 = (double)B[i][0], v1 = (double)B[i][1], v2 = (double)B[i][2], v3 = (double)B[i][3];
        E[i][0] = v0 + v1 * w1;
        E[i][1] = v0 + v1 * w2;
        E[i][2] = (v2 + v3 * w1) * st1;
        E[i][3] = (v2 + v3 * w2) * st2;
    };
    auto gs_all = [&]() {
        for (int i = 0; i < 4; i++) {
            emb_row(i);
            double v[4] = {E[i][0], E[i][1], E[i][2], E[i][3]};
            for (int j = 0; j < i; j++) {
                double dp = v[0]*Bo[j][0] + v[1]*Bo[j][1] + v[2]*Bo[j][2] + v[3]*Bo[j][3];
                double m = dp / Bn[j];
                mu[i][j] = m;
                for (int t = 0; t < 4; t++) v[t] -= m * Bo[j][t];
            }
            double nrm = 1e-30;
            for (int t = 0; t < 4; t++) { Bo[i][t] = v[t]; nrm += v[t] * v[t]; }
            Bn[i] = nrm;
        }
    };
    for (int pass = 0; pass < 3; pass++) {
        gs_all();
        int k = 1, iter = 0, changes = 0;
        while (k < 4 && iter < 500) {
            iter++;
            for (int j = k - 1; j >= 0; j--) {
                if (std::fabs(mu[k][j]) > 0.5001) {
                    double m = mu[k][j];
                    if (m > 1e28) m = 1e28; else if (m < -1e28) m = -1e28;
                    i128 qr = (i128)std::nearbyint(m);
                    if (qr != 0) {
                        for (int t = 0; t < 4; t++) B[k][t] -= qr * B[j][t];
                        gs_all();
                        changes++;
                    }
                }
            }
            if (Bn[k] >= (0.99 - mu[k][k - 1] * mu[k][k - 1]) * Bn[k - 1]) {
                k++;
            } else {
                for (int t = 0; t < 4; t++) std::swap(B[k][t], B[k - 1][t]);
                gs_all();
                changes++;
                k = (k > 1) ? k - 1 : 1;
            }
        }
        if (changes == 0) break;
    }
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            if (B[i][j] > (i128)1000000000000000LL || B[i][j] < (i128)-1000000000000000LL) return 0;
            out_B[i * 4 + j] = (i64)B[i][j];
        }
    }
    return 1;
}
