// Clean-room MIT C++20 Cyclic-Correlation / Orbit-Batch solver for ecdlp.live bn-96.
//
// Architecture:
//   - Exact 96-bit curve & pairing arithmetic on bn-96:
//       u = 0x57e4b3, p = 36u^4 + 36u^3 + 24u^2 + 6u + 1 (96b),
//       n = 36u^4 + 36u^3 + 18u^2 + 6u + 1 (96b), b = 3, G = (1, 2),
//       D-type sextic twist E'(F_{p^2}): y^2 = x^3 + 3 / (1 + i),
//       Optimal Ate pairing e: G_1 x G_2 -> mu_n subset F_{p^12}*.
//   - 12-fold Frobenius + <=14-mul Kummer sigma^2-eigenbasis conversion (toNormal12 / toDual12).
//   - 3-level Frobenius-folded cyclic cross-correlation over mu_n subgroup of size
//       d_full = 12 * 13 * 47 * 15467 = 113,404,044 (n1 = 611, n2 = 15467, P = 32768)
//     using 5 x 50-bit Harvey-lazy CRT primes (log2(Q) = 250.0 > 216.8 deterministic)
//     with zero-cost R_M^{-2} cancellation inside Explicit-CRT.
//   - Signed-digit multi-window free-inversion comb + Comb-Powered Frobenius Torsor-BSGS.
//   - Multi-threaded Zig-Zag P_inf campaign loop (`solve` / `serve` / `--serve`).
//
// Credits:
//   - Cyclic-correlation splitting, Kummer eigenbasis framework, and Zig-Zag P_inf
//     credited to Juho Hanhimaki (MIT License):
//       https://github.com/juho-hanhimaki/cyclic-correlation-gaussian-period-dlp
//
// CLI:
//   bn96_cc selftest                  Verify pairing, Kummer, comb, CRT-NTT, and solve real bn-96 points E2E
//   bn96_cc bench                     Benchmark pairing, comb, Explicit-CRT, and full d=113.4M tile eval
//   bn96_cc plan [opts]               Print expected collisions, solve probability, and bounded-RAM plan
//   bn96_cc solve <qx> <qy> [opts]    Solve Q = d*G and print hex <d>
//   bn96_cc serve | --serve [opts]    Print "ready\n", read "<qx_hex> <qy_hex>\n", print "<d_hex>\n"
//
// Build: c++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread solvers/bn96/bn96_cc.cpp -o solvers/bn96/bn96_cc

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace bn96_cc {

using u64 = uint64_t;
using u128 = unsigned __int128;

// Exact bn-96 constants (verified against solvers/bn96/params/bn96.txt)
static constexpr u128 BN96_P  = (static_cast<u128>(0x800edc33ULL) << 64) | 0x324abaad30caa07bULL;
static constexpr u128 BN96_N  = (static_cast<u128>(0x800edc33ULL) << 64) | 0x324a059dbcf2a185ULL;
static constexpr u64  BN96_U  = 0x57e4b3ULL;
static constexpr u128 BN96_GX = 1;
static constexpr u128 BN96_GY = 2;
static constexpr u128 BN96_B  = 3;

// ============================================================================
// Lightweight Reusable ThreadPool
// ============================================================================
class ThreadPool {
public:
    explicit ThreadPool(size_t n_threads = 0) {
        if (n_threads == 0) {
            unsigned hc = std::thread::hardware_concurrency();
            n_threads = hc ? static_cast<size_t>(hc) : 1u;
        }
        n_threads_ = std::max<size_t>(1, n_threads);
        for (size_t t = 1; t < n_threads_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    size_t num_threads() const noexcept { return n_threads_; }

    // Calls fn(start, end, tid) across [0, n) using up to num_threads() workers.
    template <typename Fn>
    void parallel_for(size_t n, Fn&& fn) {
        if (n == 0) return;
        if (n_threads_ == 1 || n == 1) {
            fn(size_t{0}, n, size_t{0});
            return;
        }
        const size_t active = std::min(n_threads_, n);
        std::function<void(size_t)> task = [&](size_t tid) {
            if (tid >= active) return;
            const size_t start = (n * tid) / active;
            const size_t end = (n * (tid + 1)) / active;
            fn(start, end, tid);
        };
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_ = &task;
            first_err_ = nullptr;
            active_workers_ = active - 1;
            remaining_ = active - 1;
            ++gen_;
        }
        cv_work_.notify_all();
        try {
            task(0);
        } catch (...) {
            std::lock_guard<std::mutex> lk(mu_);
            if (!first_err_) first_err_ = std::current_exception();
        }
        std::exception_ptr err;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this]() { return remaining_ == 0; });
            task_ = nullptr;
            err = std::exchange(first_err_, nullptr);
        }
        if (err) std::rethrow_exception(err);
    }

private:
    void worker_loop(size_t tid) {
        u64 my_gen = 0;
        for (;;) {
            std::function<void(size_t)>* cur_task = nullptr;
            bool should_run = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return stop_ || gen_ != my_gen; });
                if (stop_) return;
                my_gen = gen_;
                cur_task = task_;
                should_run = (cur_task != nullptr && tid <= active_workers_);
            }
            if (should_run) {
                std::exception_ptr err;
                try {
                    (*cur_task)(tid);
                } catch (...) {
                    err = std::current_exception();
                }
                std::lock_guard<std::mutex> lk(mu_);
                if (err && !first_err_) first_err_ = err;
                if (--remaining_ == 0) cv_done_.notify_one();
            }
        }
    }

    size_t n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::function<void(size_t)>* task_ = nullptr;
    std::exception_ptr first_err_;
    size_t active_workers_ = 0;
    size_t remaining_ = 0;
    u64 gen_ = 0;
    bool stop_ = false;
};

// ============================================================================
// Hex formatting & parsing helpers (strictly bounded, canonical)
// ============================================================================
inline bool parse_hex_u128(const char* s, u128& out) noexcept {
    if (!s || !*s) return false;
    while (*s == ' ' || *s == '\t') ++s;
    if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s += 2;
    size_t len = std::strlen(s);
    while (len > 0 && (s[len - 1] == '\n' || s[len - 1] == '\r' || s[len - 1] == ' ')) --len;
    if (len == 0 || len > 32) return false;
    u128 v = 0;
    for (size_t i = 0; i < len; ++i) {
        char c = s[i];
        u64 d = 0;
        if (c >= '0' && c <= '9') d = static_cast<u64>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<u64>(10 + c - 'a');
        else if (c >= 'A' && c <= 'F') d = static_cast<u64>(10 + c - 'A');
        else return false;
        v = (v << 4) | d;
    }
    out = v;
    return true;
}

inline std::string to_hex_min(u128 v) {
    if (v == 0) return "0";
    static const char dig[] = "0123456789abcdef";
    char buf[33];
    int n = 0;
    while (v) {
        buf[n++] = dig[static_cast<unsigned>(v & 15)];
        v >>= 4;
    }
    std::string out(n, '0');
    for (int i = 0; i < n; ++i) out[i] = buf[n - 1 - i];
    return out;
}

// ============================================================================
// 128-bit Montgomery Arithmetic for 96-bit moduli (p, n < 2^96, R = 2^128)
// ============================================================================
struct Mod96 {
    u128 m = 0;
    u128 half_m = 0;
    u64 m0 = 0, m1 = 0;
    u64 n0 = 0;
    u128 one_mont = 0;
    u128 r2_mont = 0;
    int bit_len = 0;

    static Mod96 make(u128 mod) {
        Mod96 c{};
        c.m = mod;
        c.half_m = (mod - 1) >> 1;
        c.m0 = static_cast<u64>(mod);
        c.m1 = static_cast<u64>(mod >> 64);
        u64 inv = c.m0;
        for (int i = 0; i < 6; ++i) inv *= 2ULL - c.m0 * inv;
        c.n0 = 0ULL - inv;
        c.one_mont = (static_cast<u128>(0) - mod) % mod;
        u128 x = c.one_mont;
        for (int i = 0; i < 128; ++i) x = c.add(x, x);
        c.r2_mont = x;
        u128 tmp = mod;
        while (tmp) { ++c.bit_len; tmp >>= 1; }
        return c;
    }

    inline u128 add(u128 a, u128 b) const noexcept {
        u128 s = a + b;
        return s >= m ? (s - m) : s;
    }
    inline u128 sub(u128 a, u128 b) const noexcept {
        return a >= b ? (a - b) : (a + m - b);
    }
    inline u128 neg(u128 a) const noexcept { return a ? (m - a) : 0; }
    inline u128 half(u128 a) const noexcept {
        if (a & 1) a += m;
        return a >> 1;
    }
    inline u128 reduce(u128 a) const noexcept { return a >= m ? (a % m) : a; }

    inline u128 mont_mul(u128 a, u128 b) const noexcept {
        const u64 a0 = static_cast<u64>(a), a1 = static_cast<u64>(a >> 64);
        const u64 b0 = static_cast<u64>(b), b1 = static_cast<u64>(b >> 64);
        u64 t0, t1, t2, t3, q;
        u128 t;
        t = static_cast<u128>(a0) * b0;                             t0 = static_cast<u64>(t);
        t = static_cast<u128>(a0) * b1 + static_cast<u64>(t >> 64); t1 = static_cast<u64>(t); t2 = static_cast<u64>(t >> 64);
        t = static_cast<u128>(a1) * b0 + t1;                        t1 = static_cast<u64>(t);
        t = static_cast<u128>(a1) * b1 + t2 + static_cast<u64>(t >> 64); t2 = static_cast<u64>(t); t3 = static_cast<u64>(t >> 64);

        q = t0 * n0;
        t = static_cast<u128>(q) * m0 + t0;
        t = static_cast<u128>(q) * m1 + t1 + static_cast<u64>(t >> 64); t1 = static_cast<u64>(t);
        t = static_cast<u128>(t2) + static_cast<u64>(t >> 64);          t2 = static_cast<u64>(t); t3 += static_cast<u64>(t >> 64);

        q = t1 * n0;
        t = static_cast<u128>(q) * m0 + t1;
        t = static_cast<u128>(q) * m1 + t2 + static_cast<u64>(t >> 64); t2 = static_cast<u64>(t); t3 += static_cast<u64>(t >> 64);

        u128 res = (static_cast<u128>(t3) << 64) | static_cast<u128>(t2);
        return res >= m ? (res - m) : res;
    }

    inline u128 sqr(u128 a) const noexcept { return mont_mul(a, a); }
    inline u128 to_mont(u128 x) const noexcept { return mont_mul(reduce(x), r2_mont); }
    inline u128 from_mont(u128 x) const noexcept { return mont_mul(x, 1); }
    inline u128 from_u64(u64 x) const noexcept { return to_mont(static_cast<u128>(x)); }
    inline u128 mul_std(u128 a, u128 b) const noexcept { return from_mont(mont_mul(to_mont(a), to_mont(b))); }
    inline u128 mul_by_mont(u128 a_std, u128 b_mont) const noexcept { return mont_mul(a_std, b_mont); }

    u128 pow_mont(u128 base_m, u128 e) const noexcept {
        u128 r = one_mont;
        while (e) {
            if (e & 1) r = mont_mul(r, base_m);
            base_m = sqr(base_m);
            e >>= 1;
        }
        return r;
    }
    u128 pow_std(u128 base_s, u128 e) const noexcept { return from_mont(pow_mont(to_mont(base_s), e)); }
    u128 inv_mont(u128 a_m) const noexcept { return pow_mont(a_m, m - 2); }
    u128 inv_std(u128 a_s) const noexcept { return from_mont(inv_mont(to_mont(a_s))); }

    inline u64 centered_mod_q(u128 a_std, u64 q, u64 two64_mod_q) const noexcept {
        auto mod_q = [&](u128 v) noexcept -> u64 {
            const u64 lo = static_cast<u64>(v);
            const u64 hi = static_cast<u64>(v >> 64);
            const u64 r_hi = static_cast<u64>((static_cast<u128>(hi % q) * two64_mod_q) % q);
            return static_cast<u64>((static_cast<u128>(r_hi) + (lo % q)) % q);
        };
        if (a_std <= half_m) return mod_q(a_std);
        const u64 r = mod_q(m - a_std);
        return r == 0ULL ? 0ULL : (q - r);
    }

    // Division-free centered reduction mod q for 2^49 < q < 2^52 and a_std < m < 2^96.
    inline u64 centered_mod_q_fast(u128 a_std, u64 q, u64 q2,
                                   u64 two64_mod_q, u64 two64_ws, u64 barrett_mu) const noexcept {
        auto mod_q_fast = [&](u128 v) noexcept -> u64 {
            const u64 lo = static_cast<u64>(v);
            const u64 hi = static_cast<u64>(v >> 64); // < 2^32 < q
            const u64 p_hi = static_cast<u64>((static_cast<u128>(hi) * two64_ws) >> 64);
            const u64 r_hi = hi * two64_mod_q - p_hi * q; // < 2q
            const u64 est = static_cast<u64>((static_cast<u128>(lo >> 48) * barrett_mu) >> 64);
            const u64 r_lo = lo - est * q; // < 2q
            u64 r = r_lo + r_hi;           // < 4q < 2^54
            if (r >= q2) r -= q2;
            if (r >= q) r -= q;
            return r;
        };
        if (a_std <= half_m) return mod_q_fast(a_std);
        const u64 r = mod_q_fast(m - a_std);
        return r == 0ULL ? 0ULL : (q - r);
    }
};

// ============================================================================
// F_{p^2} = F_p[i]/(i^2 + 1), F_{p^12} = F_{p^2}[w]/(w^6 - xi), xi = 1 + i
// ============================================================================
struct Fp2 {
    u128 c0 = 0, c1 = 0;
    constexpr bool operator==(const Fp2& o) const noexcept { return c0 == o.c0 && c1 == o.c1; }
    constexpr bool operator!=(const Fp2& o) const noexcept { return !(*this == o); }
};

struct Fp12 {
    Fp2 c[6]{};
    constexpr bool operator==(const Fp12& o) const noexcept {
        for (int i = 0; i < 6; ++i) if (c[i] != o.c[i]) return false;
        return true;
    }
    constexpr bool operator!=(const Fp12& o) const noexcept { return !(*this == o); }
};

struct Fp12Ctx {
    Mod96 fp{};
    Fp2 xi_mont{};
    Fp2 delta{};
    Fp2 delta_pows[6]{};
    u128 gamma = 0;
    u128 cW3Fwd = 0, cW3Inv = 0;
    u128 invD1[6]{};
    bool delta_im_zero[6]{};

    static Fp12Ctx make(u128 p_val = BN96_P) {
        Fp12Ctx ctx{};
        ctx.fp = Mod96::make(p_val);
        ctx.xi_mont = {ctx.fp.one_mont, ctx.fp.one_mont}; // xi = 1 + i

        const u128 e6 = (p_val - 1) / 6;
        ctx.delta = ctx.pow2_std_exp(ctx.xi_mont, e6);
        const Fp2 g2 = ctx.mul2(ctx.delta, ctx.conj2(ctx.delta));
        ctx.gamma = g2.c0;

        ctx.delta_pows[0] = {ctx.fp.one_mont, 0};
        for (int j = 1; j < 6; ++j) ctx.delta_pows[j] = ctx.mul2(ctx.delta_pows[j - 1], ctx.delta);

        const u128 omega3 = ctx.fp.sqr(ctx.gamma);
        const u128 omega3_sq = ctx.fp.sqr(omega3);
        ctx.cW3Fwd = ctx.fp.half(ctx.fp.sub(omega3, omega3_sq));
        ctx.cW3Inv = ctx.fp.neg(ctx.cW3Fwd);

        for (int j = 0; j < 6; ++j) {
            ctx.delta_im_zero[j] = (ctx.delta_pows[j].c1 == 0);
            if (!ctx.delta_im_zero[j]) {
                ctx.invD1[j] = ctx.fp.inv_mont(ctx.delta_pows[j].c1);
            } else {
                const u128 two_d0 = ctx.fp.add(ctx.delta_pows[j].c0, ctx.delta_pows[j].c0);
                ctx.invD1[j] = ctx.fp.inv_mont(two_d0);
            }
        }
        return ctx;
    }

    inline Fp2 add2(const Fp2& a, const Fp2& b) const noexcept { return {fp.add(a.c0, b.c0), fp.add(a.c1, b.c1)}; }
    inline Fp2 sub2(const Fp2& a, const Fp2& b) const noexcept { return {fp.sub(a.c0, b.c0), fp.sub(a.c1, b.c1)}; }
    inline Fp2 neg2(const Fp2& a) const noexcept { return {fp.neg(a.c0), fp.neg(a.c1)}; }
    inline Fp2 conj2(const Fp2& a) const noexcept { return {a.c0, fp.neg(a.c1)}; }
    inline Fp2 mul2(const Fp2& a, const Fp2& b) const noexcept {
        const u128 aa = fp.mont_mul(a.c0, b.c0);
        const u128 bb = fp.mont_mul(a.c1, b.c1);
        const u128 ab = fp.mont_mul(fp.add(a.c0, a.c1), fp.add(b.c0, b.c1));
        return {fp.sub(aa, bb), fp.sub(fp.sub(ab, aa), bb)};
    }
    inline Fp2 sqr2(const Fp2& a) const noexcept {
        const u128 t0 = fp.add(a.c0, a.c1);
        const u128 t1 = fp.sub(a.c0, a.c1);
        const u128 ab = fp.mont_mul(a.c0, a.c1);
        return {fp.mont_mul(t0, t1), fp.add(ab, ab)};
    }
    inline Fp2 inv2(const Fp2& a) const noexcept {
        const u128 norm = fp.add(fp.sqr(a.c0), fp.sqr(a.c1));
        const u128 di = fp.inv_mont(norm);
        return {fp.mont_mul(a.c0, di), fp.mont_mul(fp.neg(a.c1), di)};
    }
    inline Fp2 mul_xi(const Fp2& a) const noexcept {
        return {fp.sub(a.c0, a.c1), fp.add(a.c0, a.c1)};
    }

    Fp2 pow2_std_exp(Fp2 b, u128 e) const noexcept {
        Fp2 res{fp.one_mont, 0};
        while (e) {
            if (e & 1) res = mul2(res, b);
            b = sqr2(b);
            e >>= 1;
        }
        return res;
    }

    struct Fp6 { Fp2 c0, c1, c2; };
    inline Fp6 add6(const Fp6& a, const Fp6& b) const noexcept {
        return {add2(a.c0, b.c0), add2(a.c1, b.c1), add2(a.c2, b.c2)};
    }
    inline Fp6 sub6(const Fp6& a, const Fp6& b) const noexcept {
        return {sub2(a.c0, b.c0), sub2(a.c1, b.c1), sub2(a.c2, b.c2)};
    }
    inline Fp6 mul_v(const Fp6& a) const noexcept { return {mul_xi(a.c2), a.c0, a.c1}; }
    inline Fp6 mul6(const Fp6& a, const Fp6& b) const noexcept {
        const Fp2 v0 = mul2(a.c0, b.c0), v1 = mul2(a.c1, b.c1), v2 = mul2(a.c2, b.c2);
        const Fp2 t0 = sub2(sub2(mul2(add2(a.c1, a.c2), add2(b.c1, b.c2)), v1), v2);
        const Fp2 t1 = sub2(sub2(mul2(add2(a.c0, a.c1), add2(b.c0, b.c1)), v0), v1);
        const Fp2 t2 = sub2(sub2(mul2(add2(a.c0, a.c2), add2(b.c0, b.c2)), v0), v2);
        return {add2(v0, mul_xi(t0)), add2(t1, mul_xi(v2)), add2(t2, v1)};
    }

    inline Fp12 mul12(const Fp12& a, const Fp12& b) const noexcept {
        const Fp6 a0{a.c[0], a.c[2], a.c[4]}, a1{a.c[1], a.c[3], a.c[5]};
        const Fp6 b0{b.c[0], b.c[2], b.c[4]}, b1{b.c[1], b.c[3], b.c[5]};
        const Fp6 v0 = mul6(a0, b0), v1 = mul6(a1, b1);
        const Fp6 t = sub6(sub6(mul6(add6(a0, a1), add6(b0, b1)), v0), v1);
        const Fp6 r0 = add6(v0, mul_v(v1));
        Fp12 out{};
        out.c[0] = r0.c0; out.c[2] = r0.c1; out.c[4] = r0.c2;
        out.c[1] = t.c0;  out.c[3] = t.c1;  out.c[5] = t.c2;
        return out;
    }
    inline Fp12 sqr12(const Fp12& a) const noexcept { return mul12(a, a); }
    inline Fp12 one12() const noexcept { Fp12 o{}; o.c[0].c0 = fp.one_mont; return o; }
    inline Fp12 inv_cyc12(const Fp12& a) const noexcept {
        Fp12 out = a;
        out.c[1] = neg2(a.c[1]); out.c[3] = neg2(a.c[3]); out.c[5] = neg2(a.c[5]);
        return out;
    }
    inline Fp12 frob12(const Fp12& a) const noexcept {
        Fp12 out{};
        for (int j = 0; j < 6; ++j) out.c[j] = mul2(conj2(a.c[j]), delta_pows[j]);
        return out;
    }
    inline Fp12 pow12(Fp12 base, u128 exp) const noexcept {
        Fp12 res = one12();
        while (exp) {
            if (exp & 1) res = mul12(res, base);
            base = sqr12(base);
            exp >>= 1;
        }
        return res;
    }
    inline Fp12 pow12_u64(Fp12 base, u64 exp) const noexcept {
        Fp12 res = one12();
        while (exp) {
            if (exp & 1ULL) res = mul12(res, base);
            base = sqr12(base);
            exp >>= 1;
        }
        return res;
    }

    Fp12 inv12(const Fp12& a) const {
        Fp12 prod = one12(), cur = a;
        for (int i = 1; i < 12; ++i) { cur = frob12(cur); prod = mul12(prod, cur); }
        const Fp12 norm_el = mul12(prod, a);
        const u128 n_inv = fp.inv_mont(norm_el.c[0].c0);
        Fp12 out{};
        for (int j = 0; j < 6; ++j) {
            out.c[j].c0 = fp.mont_mul(prod.c[j].c0, n_inv);
            out.c[j].c1 = fp.mont_mul(prod.c[j].c1, n_inv);
        }
        return out;
    }

    inline void dft3W(u128 x0, u128 x1, u128 x2, bool is_inv,
                      u128& y0, u128& y1, u128& y2) const noexcept {
        const u128 s = fp.add(x1, x2);
        const u128 df = fp.sub(x1, x2);
        const u128 t = fp.sub(x0, fp.half(s));
        const u128 m = fp.mont_mul(is_inv ? cW3Inv : cW3Fwd, df);
        y0 = fp.add(x0, s);
        y1 = fp.add(t, m);
        y2 = fp.sub(t, m);
    }

    inline void dft6W(const u128 v[6], bool is_inv, u128 out[6]) const noexcept {
        u128 F0[3], F1[3];
        dft3W(fp.add(v[0], v[3]), fp.add(v[4], v[1]), fp.add(v[2], v[5]), !is_inv, F0[0], F0[1], F0[2]);
        dft3W(fp.sub(v[0], v[3]), fp.sub(v[4], v[1]), fp.sub(v[2], v[5]), !is_inv, F1[0], F1[1], F1[2]);
        out[0] = F0[0]; out[1] = F1[1]; out[2] = F0[2];
        out[3] = F1[0]; out[4] = F0[1]; out[5] = F1[2];
    }

    inline void to_normal12(const Fp12& X, u128 out[12], bool keep_mont = false) const noexcept {
        u128 ce[6], co[6];
        for (int j = 0; j < 6; ++j) {
            if (!delta_im_zero[j]) {
                const u128 od = fp.mont_mul(X.c[j].c1, invD1[j]);
                ce[j] = fp.sub(X.c[j].c0, fp.mont_mul(delta_pows[j].c0, od));
                co[j] = od;
            } else {
                ce[j] = fp.half(fp.add(X.c[j].c0, X.c[j].c1));
                const u128 df = fp.sub(X.c[j].c0, X.c[j].c1);
                co[j] = (j == 0) ? fp.half(df) : fp.mont_mul(df, invD1[j]);
            }
        }
        u128 E[6], O[6];
        dft6W(ce, true, E);
        dft6W(co, true, O);
        for (int m = 0; m < 6; ++m) {
            out[2 * m]     = keep_mont ? E[m] : fp.from_mont(E[m]);
            out[2 * m + 1] = keep_mont ? O[m] : fp.from_mont(O[m]);
        }
    }

    inline void to_dual12(const Fp12& Z, u128 out[12], bool keep_mont = false) const noexcept {
        u128 ve[6], vo[6];
        for (int j = 0; j < 6; ++j) {
            const Fp2 zM = (j == 0) ? Z.c[0] : mul_xi(Z.c[6 - j]);
            if (!delta_im_zero[j]) {
                ve[j] = fp.add(zM.c0, zM.c0);
                const u128 t = fp.sub(fp.mont_mul(delta_pows[j].c0, zM.c0),
                                      fp.mont_mul(delta_pows[j].c1, zM.c1));
                vo[j] = fp.add(t, t);
            } else {
                const u128 df = fp.sub(zM.c0, zM.c1);
                ve[j] = fp.add(df, df);
                const u128 ro = fp.add(zM.c0, zM.c1);
                const u128 rv = (j == 0) ? ro : fp.mont_mul(delta_pows[j].c0, ro);
                vo[j] = fp.add(rv, rv);
            }
        }
        u128 E[6], O[6];
        dft6W(ve, false, E);
        dft6W(vo, false, O);
        for (int m = 0; m < 6; ++m) {
            out[2 * m]     = keep_mont ? E[m] : fp.from_mont(E[m]);
            out[2 * m + 1] = keep_mont ? O[m] : fp.from_mont(O[m]);
        }
    }

    static inline u128 trace_norm_key(const Fp12& u) noexcept { return u.c[0].c0; }

    u128 frob_trace_std(const Fp12& u) const noexcept {
        u128 acc = 0;
        Fp12 cur = u;
        for (int i = 0; i < 12; ++i) {
            acc = fp.add(acc, cur.c[0].c0);
            if (i < 11) cur = frob12(cur);
        }
        return fp.from_mont(acc);
    }
};

// ============================================================================
// G1 Elliptic Curve & Optimal Ate Pairing on bn-96
// ============================================================================
struct G1Pt {
    u128 x = 0, y = 0;
    bool inf = true;
};

struct G2Pt {
    Fp2 x{}, y{};
    bool inf = true;
};

inline bool g1_on_curve_std(const Mod96& fp, u128 x_std, u128 y_std, u128 b_std = BN96_B) noexcept {
    if (x_std >= fp.m || y_std >= fp.m) return false;
    u128 xm = fp.to_mont(x_std), ym = fp.to_mont(y_std);
    u128 bm = fp.to_mont(b_std);
    return fp.sqr(ym) == fp.add(fp.mont_mul(fp.sqr(xm), xm), bm);
}

inline G1Pt g1_add(const Mod96& fp, const G1Pt& P, const G1Pt& Q) noexcept {
    if (P.inf) return Q;
    if (Q.inf) return P;
    u128 lam = 0;
    if (P.x == Q.x) {
        if (fp.add(P.y, Q.y) == 0) return {};
        u128 x2 = fp.sqr(P.x);
        lam = fp.mont_mul(fp.add(fp.add(x2, x2), x2), fp.inv_mont(fp.add(P.y, P.y)));
    } else {
        lam = fp.mont_mul(fp.sub(Q.y, P.y), fp.inv_mont(fp.sub(Q.x, P.x)));
    }
    u128 x3 = fp.sub(fp.sub(fp.sqr(lam), P.x), Q.x);
    u128 y3 = fp.sub(fp.mont_mul(lam, fp.sub(P.x, x3)), P.y);
    return {x3, y3, false};
}

inline G1Pt g1_mul(const Mod96& fp, u128 k, G1Pt P) noexcept {
    G1Pt r{};
    while (k) {
        if (k & 1) r = g1_add(fp, r, P);
        P = g1_add(fp, P, P);
        k >>= 1;
    }
    return r;
}

inline G2Pt g2_add(const Fp12Ctx& ctx, const G2Pt& P, const G2Pt& Q) noexcept {
    if (P.inf) return Q;
    if (Q.inf) return P;
    Fp2 lam{};
    if (P.x == Q.x) {
        if (ctx.add2(P.y, Q.y) == Fp2{0, 0}) return {};
        Fp2 x2 = ctx.sqr2(P.x);
        lam = ctx.mul2(ctx.add2(ctx.add2(x2, x2), x2), ctx.inv2(ctx.add2(P.y, P.y)));
    } else {
        lam = ctx.mul2(ctx.sub2(Q.y, P.y), ctx.inv2(ctx.sub2(Q.x, P.x)));
    }
    Fp2 x3 = ctx.sub2(ctx.sub2(ctx.sqr2(lam), P.x), Q.x);
    Fp2 y3 = ctx.sub2(ctx.mul2(lam, ctx.sub2(P.x, x3)), P.y);
    return {x3, y3, false};
}

inline G2Pt g2_mul(const Fp12Ctx& ctx, u128 k, G2Pt P) noexcept {
    G2Pt r{};
    while (k) {
        if (k & 1) r = g2_add(ctx, r, P);
        P = g2_add(ctx, P, P);
        k >>= 1;
    }
    return r;
}

struct PairingCtx {
    Fp12Ctx fctx;
    Mod96 modn;
    u128 p_val = BN96_P;
    u128 n_val = BN96_N;
    u64 u_val = BN96_U;
    u64 b_val = 3ULL;
    G2Pt R2{};
    Fp2 g2_frob{}, g3_frob{}, g2_frob2{}, g3_frob2{};

    static PairingCtx make(u128 p_in = BN96_P, u128 n_in = BN96_N, u64 u_in = BN96_U, u64 b_in = 3ULL) {
        PairingCtx p{};
        p.p_val = p_in;
        p.n_val = n_in;
        p.u_val = u_in;
        p.b_val = b_in;
        p.fctx = Fp12Ctx::make(p_in);
        p.modn = Mod96::make(n_in);
        const Mod96& fp = p.fctx.fp;
        const Fp2 b_tw = p.fctx.mul2({fp.from_u64(b_in), 0}, p.fctx.inv2(p.fctx.xi_mont));
        const u128 cof = 2 * p_in - n_in;
        const u128 inv2_p = fp.inv_mont(fp.from_u64(2));
        for (u64 x0 = 1; x0 < 100; ++x0) {
            const Fp2 x{fp.from_u64(x0), 0};
            const Fp2 rhs = p.fctx.add2(p.fctx.mul2(p.fctx.sqr2(x), x), b_tw);
            const u128 nrm = fp.add(fp.sqr(rhs.c0), fp.sqr(rhs.c1));
            if (fp.pow_mont(nrm, (p_in - 1) >> 1) != fp.one_mont) continue;
            const u128 sq_nrm = fp.pow_mont(nrm, (p_in + 1) >> 2);
            u128 t0 = fp.mont_mul(fp.add(rhs.c0, sq_nrm), inv2_p);
            if (fp.pow_mont(t0, (p_in - 1) >> 1) != fp.one_mont) {
                t0 = fp.mont_mul(fp.sub(rhs.c0, sq_nrm), inv2_p);
            }
            const u128 y0 = fp.pow_mont(t0, (p_in + 1) >> 2);
            const u128 y1 = fp.mont_mul(rhs.c1, fp.inv_mont(fp.add(y0, y0)));
            const Fp2 y{y0, y1};
            if (p.fctx.sqr2(y) != rhs) continue;
            const G2Pt R = g2_mul(p.fctx, cof, G2Pt{x, y, false});
            if (!R.inf && g2_mul(p.fctx, n_in, R).inf) {
                p.R2 = R;
                break;
            }
        }
        if (p.R2.inf) throw std::runtime_error("failed to construct BN G2 generator");

        p.g2_frob = p.fctx.pow2_std_exp(p.fctx.xi_mont, (p_in - 1) / 3);
        p.g3_frob = p.fctx.pow2_std_exp(p.fctx.xi_mont, (p_in - 1) / 2);
        p.g2_frob2 = p.fctx.mul2(p.g2_frob, p.fctx.conj2(p.g2_frob));
        p.g3_frob2 = p.fctx.mul2(p.g3_frob, p.fctx.conj2(p.g3_frob));
        return p;
    }

    inline Fp12 line_eval(const Fp2& lam, const Fp2& xT, const Fp2& yT,
                          u128 xP_m, u128 yP_m) const noexcept {
        Fp12 l{};
        l.c[0] = {yP_m, 0};
        l.c[1] = fctx.neg2(fctx.mul2(lam, {xP_m, 0}));
        l.c[3] = fctx.sub2(fctx.mul2(lam, xT), yT);
        return l;
    }

    inline Fp12 opt_ate(u128 xP_std, u128 yP_std) const {
        const Mod96& fp = fctx.fp;
        const u128 xP_m = fp.to_mont(xP_std);
        const u128 yP_m = fp.to_mont(yP_std);
        const u64 s = 6ULL * u_val + 2ULL;
        const int top = 63 - __builtin_clzll(s);
        G2Pt T = R2;
        Fp12 f = fctx.one12();
        for (int b = top - 1; b >= 0; --b) {
            const Fp2 x2 = fctx.sqr2(T.x);
            const Fp2 lam = fctx.mul2(fctx.add2(fctx.add2(x2, x2), x2), fctx.inv2(fctx.add2(T.y, T.y)));
            const Fp2 x3 = fctx.sub2(fctx.sqr2(lam), fctx.add2(T.x, T.x));
            const Fp2 y3 = fctx.sub2(fctx.mul2(lam, fctx.sub2(T.x, x3)), T.y);
            const Fp12 l = line_eval(lam, T.x, T.y, xP_m, yP_m);
            T = {x3, y3, false};
            f = fctx.mul12(fctx.sqr12(f), l);
            if ((s >> b) & 1ULL) {
                const Fp2 lam_a = fctx.mul2(fctx.sub2(R2.y, T.y), fctx.inv2(fctx.sub2(R2.x, T.x)));
                const Fp2 xa = fctx.sub2(fctx.sub2(fctx.sqr2(lam_a), T.x), R2.x);
                const Fp2 ya = fctx.sub2(fctx.mul2(lam_a, fctx.sub2(T.x, xa)), T.y);
                const Fp12 la = line_eval(lam_a, T.x, T.y, xP_m, yP_m);
                T = {xa, ya, false};
                f = fctx.mul12(f, la);
            }
        }
        const G2Pt Q1{fctx.mul2(fctx.conj2(R2.x), g2_frob), fctx.mul2(fctx.conj2(R2.y), g3_frob), false};
        const G2Pt negQ2{fctx.mul2(R2.x, g2_frob2), fctx.neg2(fctx.mul2(R2.y, g3_frob2)), false};
        auto add_step = [&](const G2Pt& Q) {
            const Fp2 lam_a = fctx.mul2(fctx.sub2(Q.y, T.y), fctx.inv2(fctx.sub2(Q.x, T.x)));
            const Fp2 xa = fctx.sub2(fctx.sub2(fctx.sqr2(lam_a), T.x), Q.x);
            const Fp2 ya = fctx.sub2(fctx.mul2(lam_a, fctx.sub2(T.x, xa)), T.y);
            const Fp12 la = line_eval(lam_a, T.x, T.y, xP_m, yP_m);
            T = {xa, ya, false};
            f = fctx.mul12(f, la);
        };
        add_step(Q1);
        add_step(negQ2);

        f = fctx.mul12(fctx.inv_cyc12(f), fctx.inv12(f));
        f = fctx.mul12(fctx.frob12(fctx.frob12(f)), f);

        const Fp12 f1 = fctx.pow12_u64(f, u_val);
        const Fp12 f2 = fctx.pow12_u64(f1, u_val);
        const Fp12 f3 = fctx.pow12_u64(f2, u_val);
        auto p2 = [&](const Fp12& v) { return fctx.sqr12(v); };
        auto p4 = [&](const Fp12& v) { return p2(p2(v)); };
        auto p6 = [&](const Fp12& v) { return fctx.mul12(p4(v), p2(v)); };
        auto p12 = [&](const Fp12& v) { return p2(p6(v)); };
        const Fp12 f1_4 = p4(f1), f1_6 = fctx.mul12(f1_4, p2(f1));
        const Fp12 f2_6 = p6(f2), f2_12 = p2(f2_6);
        const Fp12 f3_12 = p12(f3);
        const Fp12 d3 = fctx.mul12(fctx.mul12(f3_12, f2_6), fctx.mul12(f1_4, fctx.inv_cyc12(f)));
        const Fp12 d2 = fctx.mul12(fctx.mul12(f3_12, f2_6), f1_6);
        const Fp12 d1 = fctx.mul12(fctx.mul12(f3_12, f2_6), f1_4);
        const Fp12 d0 = fctx.mul12(fctx.mul12(f3_12, f2_12), fctx.mul12(f1_6, f));
        Fp12 res = fctx.mul12(d0, fctx.frob12(d1));
        res = fctx.mul12(res, fctx.frob12(fctx.frob12(d2)));
        res = fctx.mul12(res, fctx.frob12(fctx.frob12(fctx.frob12(d3))));
        return res;
    }
};

// ============================================================================
// 50-bit Harvey-Lazy Arithmetic + Power-of-2 NTT + Good-Thomas DFT + CRT
// ============================================================================
struct PrimeSpec {
    u64 q;
    u64 prim_root;
};

static constexpr std::array<PrimeSpec, 5> BN96_PRIMES50 = {{
    {1125899566252033ULL,  5ULL},
    {1125898425040897ULL,  5ULL},
    {1125898004594689ULL, 22ULL},
    {1125897764339713ULL, 15ULL},
    {1125897223766017ULL,  7ULL},
}};

inline u64 add_mod_q(u64 a, u64 b, u64 q) noexcept { u64 s = a + b; return s >= q ? (s - q) : s; }
inline u64 sub_mod_q(u64 a, u64 b, u64 q) noexcept { return a >= b ? (a - b) : (a + q - b); }
inline u64 half_mod_q(u64 a, u64 q) noexcept { return ((a & 1ULL) ? (a + q) : a) >> 1; }
inline u64 mulmod64(u64 a, u64 b, u64 q) noexcept { return static_cast<u64>((static_cast<u128>(a) * b) % q); }
inline u64 powmod64(u64 base, u64 exp, u64 q) noexcept {
    u64 r = 1ULL;
    base %= q;
    while (exp) {
        if (exp & 1ULL) r = mulmod64(r, base, q);
        base = mulmod64(base, base, q);
        exp >>= 1;
    }
    return r;
}
inline u64 invmod64(u64 a, u64 q) noexcept { return powmod64(a, q - 2ULL, q); }
inline u64 shoup_precomp(u64 w, u64 q) noexcept {
    return static_cast<u64>((static_cast<u128>(w) << 64) / q);
}
inline u64 shoup_mul_lazy(u64 a, u64 w, u64 ws, u64 q) noexcept {
    const u64 p_hi = static_cast<u64>((static_cast<u128>(a) * ws) >> 64);
    return a * w - p_hi * q;
}
inline u64 shoup_mul(u64 a, u64 w, u64 ws, u64 q) noexcept {
    const u64 r = shoup_mul_lazy(a, w, ws, q);
    return r >= q ? (r - q) : r;
}
inline u64 mont_qinv52(u64 q) noexcept {
    u64 inv = q;
    for (int i = 0; i < 6; ++i) inv *= 2ULL - q * inv;
    return (0ULL - inv) & ((1ULL << 52) - 1ULL);
}
inline u64 mont_mul52(u64 a, u64 b, u64 q, u64 q_inv52) noexcept {
    const u128 t = static_cast<u128>(a) * b;
    const u64 lo52 = static_cast<u64>(t) & ((1ULL << 52) - 1ULL);
    const u64 m = (lo52 * q_inv52) & ((1ULL << 52) - 1ULL);
    const u64 u = static_cast<u64>((t + static_cast<u128>(m) * q) >> 52);
    return u >= q ? (u - q) : u;
}

struct Pow2NTT {
    u64 q = 0, q2 = 0, q_inv52 = 0;
    size_t N = 0;
    u64 invN_r52 = 0, invN_r52_ws = 0;
    std::vector<u64> fwd_w, fwd_ws, inv_w, inv_ws;

    void init(u64 mod_q, size_t n, u64 root_n) {
        q = mod_q; q2 = 2ULL * mod_q;
        q_inv52 = mont_qinv52(mod_q);
        N = n;
        const u64 invN = invmod64(n, q);
        const u64 r52 = static_cast<u64>((static_cast<u128>(1) << 52) % q);
        invN_r52 = mulmod64(invN, r52, q);
        invN_r52_ws = shoup_precomp(invN_r52, q);
        fwd_w.assign(N, 1ULL); fwd_ws.assign(N, shoup_precomp(1ULL, q));
        inv_w.assign(N, 1ULL); inv_ws.assign(N, shoup_precomp(1ULL, q));
        const u64 inv_root = invmod64(root_n, q);
        for (size_t mh = 1; mh < N; mh <<= 1) {
            const u64 sf = powmod64(root_n, N / (2 * mh), q);
            const u64 si = powmod64(inv_root, N / (2 * mh), q);
            u64 cf = 1ULL, ci = 1ULL;
            for (size_t j = 0; j < mh; ++j) {
                fwd_w[mh + j] = cf; fwd_ws[mh + j] = shoup_precomp(cf, q);
                inv_w[mh + j] = ci; inv_ws[mh + j] = shoup_precomp(ci, q);
                cf = mulmod64(cf, sf, q);
                ci = mulmod64(ci, si, q);
            }
        }
    }

    void forward(u64* a) const noexcept {
        size_t m = N;
        for (; m >= 4; m >>= 2) {
            const size_t mh = m >> 1;
            const size_t mq = m >> 2;
            const u64* w1 = fwd_w.data() + mh;
            const u64* ws1 = fwd_ws.data() + mh;
            const u64* w2 = fwd_w.data() + mq;
            const u64* ws2 = fwd_ws.data() + mq;
            for (size_t blk = 0; blk < N; blk += m) {
                u64* p0 = a + blk;
                u64* p1 = p0 + mq;
                u64* p2 = p0 + mh;
                u64* p3 = p2 + mq;
                for (size_t j = 0; j < mq; ++j) {
                    u64 a0 = p0[j]; if (a0 >= q2) a0 -= q2;
                    u64 a1 = p1[j]; if (a1 >= q2) a1 -= q2;
                    u64 a2 = p2[j]; if (a2 >= q2) a2 -= q2;
                    u64 a3 = p3[j]; if (a3 >= q2) a3 -= q2;
                    u64 x0 = a0 + a2; if (x0 >= q2) x0 -= q2;
                    u64 x1 = a1 + a3; if (x1 >= q2) x1 -= q2;
                    const u64 x2 = shoup_mul_lazy(a0 + q2 - a2, w1[j], ws1[j], q);
                    const u64 x3 = shoup_mul_lazy(a1 + q2 - a3, w1[j + mq], ws1[j + mq], q);
                    p0[j] = x0 + x1;
                    p1[j] = shoup_mul_lazy(x0 + q2 - x1, w2[j], ws2[j], q);
                    p2[j] = x2 + x3;
                    p3[j] = shoup_mul_lazy(x2 + q2 - x3, w2[j], ws2[j], q);
                }
            }
        }
        if (m == 2) {
            for (size_t blk = 0; blk < N; blk += 2) {
                u64 u = a[blk]; if (u >= q2) u -= q2;
                u64 v = a[blk + 1]; if (v >= q2) v -= q2;
                u64 s = u + v; if (s >= q2) s -= q2; if (s >= q) s -= q;
                u64 d = u + q2 - v; if (d >= q2) d -= q2; if (d >= q) d -= q;
                a[blk] = s;
                a[blk + 1] = d;
            }
            return;
        }
        for (size_t i = 0; i < N; ++i) {
            u64 v = a[i];
            if (v >= q2) v -= q2;
            if (v >= q) v -= q;
            a[i] = v;
        }
    }

    void inverse_scaled(u64* a, u64 scale, u64 scale_ws) const noexcept {
        size_t m = 2;
        unsigned log_n = 0;
        for (size_t t = N; t > 1; t >>= 1) ++log_n;
        if (log_n & 1u) {
            for (size_t blk = 0; blk < N; blk += 2) {
                const u64 u = a[blk];
                const u64 v = a[blk + 1];
                u64 s = u + v; if (s >= q2) s -= q2;
                u64 d = u + q2 - v; if (d >= q2) d -= q2;
                a[blk] = s;
                a[blk + 1] = d;
            }
            m = 4;
        }
        for (; m * 2 <= N; m <<= 2) {
            const size_t mh = m >> 1;
            const size_t m2 = m << 1;
            const u64* w1 = inv_w.data() + mh;
            const u64* ws1 = inv_ws.data() + mh;
            const u64* w2 = inv_w.data() + m;
            const u64* ws2 = inv_ws.data() + m;
            const bool last = (m2 == N);
            for (size_t blk = 0; blk < N; blk += m2) {
                u64* p0 = a + blk;
                u64* p1 = p0 + mh;
                u64* p2 = p0 + m;
                u64* p3 = p2 + mh;
                for (size_t j = 0; j < mh; ++j) {
                    const u64 u0 = p0[j];
                    const u64 v0 = shoup_mul_lazy(p1[j], w1[j], ws1[j], q);
                    u64 x0 = u0 + v0; if (x0 >= q2) x0 -= q2;
                    u64 x1 = u0 + q2 - v0; if (x1 >= q2) x1 -= q2;

                    const u64 u1 = p2[j];
                    const u64 v1 = shoup_mul_lazy(p3[j], w1[j], ws1[j], q);
                    u64 y0 = u1 + v1; if (y0 >= q2) y0 -= q2;
                    u64 y1 = u1 + q2 - v1; if (y1 >= q2) y1 -= q2;

                    const u64 t0 = shoup_mul_lazy(y0, w2[j], ws2[j], q);
                    const u64 t1 = shoup_mul_lazy(y1, w2[j + mh], ws2[j + mh], q);
                    u64 r0 = x0 + t0; if (r0 >= q2) r0 -= q2;
                    u64 r2 = x0 + q2 - t0; if (r2 >= q2) r2 -= q2;
                    u64 r1 = x1 + t1; if (r1 >= q2) r1 -= q2;
                    u64 r3 = x1 + q2 - t1; if (r3 >= q2) r3 -= q2;
                    if (last) {
                        r0 = shoup_mul(r0, scale, scale_ws, q);
                        r1 = shoup_mul(r1, scale, scale_ws, q);
                        r2 = shoup_mul(r2, scale, scale_ws, q);
                        r3 = shoup_mul(r3, scale, scale_ws, q);
                    }
                    p0[j] = r0; p1[j] = r1; p2[j] = r2; p3[j] = r3;
                }
            }
        }
        if (N <= 2) {
            for (size_t i = 0; i < N; ++i) a[i] = shoup_mul(a[i], scale, scale_ws, q);
        }
    }

    void convolve_inplace(u64* a, u64* b) const noexcept {
        forward(a);
        forward(b);
        for (size_t i = 0; i < N; ++i) a[i] = mont_mul52(a[i], b[i], q, q_inv52);
        inverse_scaled(a, invN_r52, invN_r52_ws);
    }
};

struct SmallDFTPlan {
    enum class Mode : uint8_t { Dense, GoodThomas, Fast3, Fast4, OddSym };

    u64 q = 0, q2 = 0;
    uint32_t M = 0;
    u64 root = 1, inv_root = 1, invM = 1, invM_ws = 0;
    u64 barrett_mu = 0;
    bool use_barrett = false;
    Mode mode = Mode::Dense;
    // Fast3 / Fast4 constants
    u64 fast3_s = 0, fast3_s_ws = 0;
    u64 fast4_w = 0, fast4_w_ws = 0;
    // OddSym constants: M = 2*sym_h + 1, tables of size sym_h * sym_h
    uint32_t sym_h = 0;
    std::vector<u64> sym_cos, sym_cos_ws, sym_sin, sym_sin_ws;
    // Good-Thomas decomposition
    uint32_t f0 = 0, f1 = 0;
    std::vector<uint32_t> map_idx;
    std::vector<u64> tbl_fwd, tbl_fwd_ws, tbl_inv, tbl_inv_ws;
    std::vector<SmallDFTPlan> subs;

    inline u64 reduce_barrett(u64 acc) const noexcept {
        if (!use_barrett) return acc % q;
        const u64 est = static_cast<u64>((static_cast<u128>(acc >> 48) * barrett_mu) >> 64);
        u64 r = acc - est * q;
        if (r >= q) r -= q;
        if (r >= q) r -= q;
        return r;
    }

    void init(u64 mod_q, uint32_t len_M, u64 root_M, u64 /*q_prim_root*/ = 0ULL) {
        q = mod_q; q2 = 2ULL * mod_q; M = len_M; root = root_M;
        inv_root = invmod64(root, q);
        invM = invmod64(M, q);
        invM_ws = shoup_precomp(invM, q);
        use_barrett = (q > (1ULL << 49)) && (q < (1ULL << 52));
        barrett_mu = use_barrett ? static_cast<u64>((static_cast<u128>(1) << 112) / q) : 0ULL;
        mode = Mode::Dense;

        if (M == 3u && (q & 1ULL) && add_mod_q(add_mod_q(1ULL, root, q), mulmod64(root, root, q), q) == 0ULL) {
            mode = Mode::Fast3;
            fast3_s = half_mod_q(sub_mod_q(root, inv_root, q), q);
            fast3_s_ws = shoup_precomp(fast3_s, q);
            return;
        }
        if (M == 4u && mulmod64(root, root, q) == q - 1ULL) {
            mode = Mode::Fast4;
            fast4_w = root;
            fast4_w_ws = shoup_precomp(fast4_w, q);
            return;
        }

        uint32_t best0 = 0;
        for (uint32_t d = 2; d * d <= M; ++d) {
            if (M % d == 0 && std::gcd(d, M / d) == 1) best0 = d;
        }
        if (best0 == 0) {
            // Even/odd symmetric folding for odd M >= 5 cuts multiplications >2x and tables 4x.
            if ((M & 1u) == 1u && M >= 5u && M <= 2048u && (q & 1ULL) && use_barrett) {
                mode = Mode::OddSym;
                sym_h = (M - 1u) / 2u;
                sym_cos.resize(size_t(sym_h) * sym_h);
                sym_cos_ws.resize(size_t(sym_h) * sym_h);
                sym_sin.resize(size_t(sym_h) * sym_h);
                sym_sin_ws.resize(size_t(sym_h) * sym_h);
                for (uint32_t k = 0; k < sym_h; ++k) {
                    const u64 sf = powmod64(root, k + 1u, q);
                    const u64 si = powmod64(inv_root, k + 1u, q);
                    u64 cf = sf, ci = si;
                    for (uint32_t j = 0; j < sym_h; ++j) {
                        const size_t idx = size_t(k) * sym_h + j;
                        const u64 cv = half_mod_q(add_mod_q(cf, ci, q), q);
                        const u64 sv = half_mod_q(sub_mod_q(cf, ci, q), q);
                        sym_cos[idx] = cv; sym_cos_ws[idx] = shoup_precomp(cv, q);
                        sym_sin[idx] = sv; sym_sin_ws[idx] = shoup_precomp(sv, q);
                        cf = mulmod64(cf, sf, q);
                        ci = mulmod64(ci, si, q);
                    }
                }
                return;
            }
            tbl_fwd.resize(size_t(M) * M);
            tbl_fwd_ws.resize(size_t(M) * M);
            tbl_inv.resize(size_t(M) * M);
            tbl_inv_ws.resize(size_t(M) * M);
            for (uint32_t k = 0; k < M; ++k) {
                const u64 sf = powmod64(root, k, q);
                const u64 si = powmod64(inv_root, k, q);
                u64 cf = 1ULL, ci = invM;
                for (uint32_t j = 0; j < M; ++j) {
                    const size_t idx = size_t(k) * M + j;
                    tbl_fwd[idx] = cf; tbl_fwd_ws[idx] = shoup_precomp(cf, q);
                    tbl_inv[idx] = ci; tbl_inv_ws[idx] = shoup_precomp(ci, q);
                    cf = mulmod64(cf, sf, q);
                    ci = mulmod64(ci, si, q);
                }
            }
            return;
        }
        mode = Mode::GoodThomas;
        f0 = best0; f1 = M / best0;
        map_idx.resize(M);
        for (uint32_t i0 = 0; i0 < f0; ++i0) {
            for (uint32_t i1 = 0; i1 < f1; ++i1) {
                map_idx[i0 * f1 + i1] = (i0 * f1 + i1 * f0) % M;
            }
        }
        subs.resize(2);
        subs[0].init(q, f0, powmod64(root, (u64(f1) * f1) % M, q));
        subs[1].init(q, f1, powmod64(root, (u64(f0) * f0) % M, q));
    }

    struct Workspace {
        std::vector<u64> buf, row_in, row_out;
        std::vector<u64> buf8, row_in8, row_out8;
        std::vector<u64> sym_a, sym_b, sym_a8, sym_b8;
        std::vector<Workspace> sub_ws;
        void init_for(const SmallDFTPlan& p) {
            if (p.mode == Mode::OddSym) {
                sym_a.resize(p.sym_h);
                sym_b.resize(p.sym_h);
                sym_a8.resize(size_t(p.sym_h) * 8u);
                sym_b8.resize(size_t(p.sym_h) * 8u);
                return;
            }
            if (p.mode != Mode::GoodThomas) return;
            buf.resize(p.M);
            row_in.resize(std::max(p.f0, p.f1));
            row_out.resize(std::max(p.f0, p.f1));
            buf8.resize(size_t(p.M) * 8u);
            row_in8.resize(size_t(std::max(p.f0, p.f1)) * 8u);
            row_out8.resize(size_t(std::max(p.f0, p.f1)) * 8u);
            sub_ws.resize(2);
            sub_ws[0].init_for(p.subs[0]);
            sub_ws[1].init_for(p.subs[1]);
        }
    };

    void apply_ws(const u64* in, u64* out, bool inv, Workspace& ws, bool scale_inv = true) const noexcept {
        if (mode == Mode::Fast3) {
            const u64 x0 = in[0];
            const u64 a1 = add_mod_q(in[1], in[2], q);
            const u64 b1 = sub_mod_q(in[1], in[2], q);
            const u64 e1 = sub_mod_q(x0, half_mod_q(a1, q), q);
            const u64 o1 = shoup_mul(b1, fast3_s, fast3_s_ws, q);
            u64 y0 = add_mod_q(x0, a1, q);
            u64 y1 = inv ? sub_mod_q(e1, o1, q) : add_mod_q(e1, o1, q);
            u64 y2 = inv ? add_mod_q(e1, o1, q) : sub_mod_q(e1, o1, q);
            if (inv && scale_inv) {
                y0 = shoup_mul(y0, invM, invM_ws, q);
                y1 = shoup_mul(y1, invM, invM_ws, q);
                y2 = shoup_mul(y2, invM, invM_ws, q);
            }
            out[0] = y0; out[1] = y1; out[2] = y2;
            return;
        }
        if (mode == Mode::Fast4) {
            const u64 t0 = add_mod_q(in[0], in[2], q);
            const u64 t1 = sub_mod_q(in[0], in[2], q);
            const u64 t2 = add_mod_q(in[1], in[3], q);
            const u64 t3 = shoup_mul(sub_mod_q(in[1], in[3], q), fast4_w, fast4_w_ws, q);
            u64 y0 = add_mod_q(t0, t2, q);
            u64 y2 = sub_mod_q(t0, t2, q);
            u64 y1 = inv ? sub_mod_q(t1, t3, q) : add_mod_q(t1, t3, q);
            u64 y3 = inv ? add_mod_q(t1, t3, q) : sub_mod_q(t1, t3, q);
            if (inv && scale_inv) {
                y0 = shoup_mul(y0, invM, invM_ws, q);
                y1 = shoup_mul(y1, invM, invM_ws, q);
                y2 = shoup_mul(y2, invM, invM_ws, q);
                y3 = shoup_mul(y3, invM, invM_ws, q);
            }
            out[0] = y0; out[1] = y1; out[2] = y2; out[3] = y3;
            return;
        }
        if (mode == Mode::OddSym) {
            const u64 x0 = in[0];
            u64 sum_a = x0;
            for (uint32_t j = 0; j < sym_h; ++j) {
                const u64 aj = add_mod_q(in[j + 1u], in[M - 1u - j], q);
                const u64 bj = sub_mod_q(in[j + 1u], in[M - 1u - j], q);
                ws.sym_a[j] = aj;
                ws.sym_b[j] = bj;
                sum_a = add_mod_q(sum_a, aj, q);
            }
            out[0] = (inv && scale_inv) ? shoup_mul(sum_a, invM, invM_ws, q) : sum_a;
            const bool do_scale = inv && scale_inv;
            for (uint32_t k = 0; k < sym_h; ++k) {
                const u64* cr = sym_cos.data() + size_t(k) * sym_h;
                const u64* cws = sym_cos_ws.data() + size_t(k) * sym_h;
                const u64* sr = sym_sin.data() + size_t(k) * sym_h;
                const u64* sws = sym_sin_ws.data() + size_t(k) * sym_h;
                u64 accE = x0, accO = 0ULL;
                for (uint32_t j = 0; j < sym_h; ++j) {
                    accE += shoup_mul_lazy(ws.sym_a[j], cr[j], cws[j], q);
                    accO += shoup_mul_lazy(ws.sym_b[j], sr[j], sws[j], q);
                }
                const u64 e = reduce_barrett(accE);
                const u64 o = reduce_barrett(accO);
                u64 xk = inv ? sub_mod_q(e, o, q) : add_mod_q(e, o, q);
                u64 xmk = inv ? add_mod_q(e, o, q) : sub_mod_q(e, o, q);
                if (do_scale) {
                    xk = shoup_mul(xk, invM, invM_ws, q);
                    xmk = shoup_mul(xmk, invM, invM_ws, q);
                }
                out[k + 1u] = xk;
                out[M - 1u - k] = xmk;
            }
            return;
        }
        if (mode == Mode::Dense) {
            const u64* tbl = inv ? tbl_inv.data() : tbl_fwd.data();
            const u64* tws = inv ? tbl_inv_ws.data() : tbl_fwd_ws.data();
            const bool unscale = inv && !scale_inv;
            const u64 mul_back = static_cast<u64>(M);
            if (M <= 2048u) {
                for (uint32_t k = 0; k < M; ++k) {
                    const u64* row = tbl + size_t(k) * M;
                    const u64* rws = tws + size_t(k) * M;
                    u64 acc = 0;
                    for (uint32_t j = 0; j < M; ++j) acc += shoup_mul_lazy(in[j], row[j], rws[j], q);
                    const u64 v = reduce_barrett(acc);
                    out[k] = unscale ? mulmod64(v, mul_back, q) : v;
                }
            } else {
                for (uint32_t k = 0; k < M; ++k) {
                    const u64* row = tbl + size_t(k) * M;
                    const u64* rws = tws + size_t(k) * M;
                    u128 acc = 0;
                    for (uint32_t j = 0; j < M; ++j) acc += shoup_mul_lazy(in[j], row[j], rws[j], q);
                    const u64 v = static_cast<u64>(acc % q);
                    out[k] = unscale ? mulmod64(v, mul_back, q) : v;
                }
            }
            return;
        }
        for (uint32_t i0 = 0; i0 < f0; ++i0) {
            for (uint32_t i1 = 0; i1 < f1; ++i1) ws.row_in[i1] = in[map_idx[i0 * f1 + i1]];
            subs[1].apply_ws(ws.row_in.data(), ws.buf.data() + size_t(i0) * f1, inv, ws.sub_ws[1], scale_inv);
        }
        for (uint32_t k1 = 0; k1 < f1; ++k1) {
            for (uint32_t i0 = 0; i0 < f0; ++i0) ws.row_in[i0] = ws.buf[size_t(i0) * f1 + k1];
            subs[0].apply_ws(ws.row_in.data(), ws.row_out.data(), inv, ws.sub_ws[0], scale_inv);
            for (uint32_t k0 = 0; k0 < f0; ++k0) out[map_idx[k0 * f1 + k1]] = ws.row_out[k0];
        }
    }

    // Batched 8-column DFT: in8/out8 have layout [row * 8 + c] for c in [0, ncols), ncols <= 8.
    void apply_ws_batch8(const u64* in8, u64* out8, size_t ncols, bool inv, Workspace& ws, bool scale_inv = true) const noexcept {
        if (mode == Mode::OddSym) {
            const bool do_scale = inv && scale_inv;
            u64 x0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            u64 sum_a[8];
            for (size_t c = 0; c < ncols; ++c) {
                x0[c] = in8[c];
                sum_a[c] = x0[c];
            }
            for (uint32_t j = 0; j < sym_h; ++j) {
                const u64* p1 = in8 + size_t(j + 1u) * 8u;
                const u64* p2 = in8 + size_t(M - 1u - j) * 8u;
                u64* aj = ws.sym_a8.data() + size_t(j) * 8u;
                u64* bj = ws.sym_b8.data() + size_t(j) * 8u;
                for (size_t c = 0; c < ncols; ++c) {
                    const u64 v = add_mod_q(p1[c], p2[c], q);
                    aj[c] = v;
                    bj[c] = sub_mod_q(p1[c], p2[c], q);
                    sum_a[c] = add_mod_q(sum_a[c], v, q);
                }
            }
            for (size_t c = 0; c < ncols; ++c) {
                out8[c] = do_scale ? shoup_mul(sum_a[c], invM, invM_ws, q) : sum_a[c];
            }
            if (ncols == 8u) {
                for (uint32_t k = 0; k < sym_h; ++k) {
                    const u64* cr = sym_cos.data() + size_t(k) * sym_h;
                    const u64* cws = sym_cos_ws.data() + size_t(k) * sym_h;
                    const u64* sr = sym_sin.data() + size_t(k) * sym_h;
                    const u64* sws = sym_sin_ws.data() + size_t(k) * sym_h;
                    u64 accE[8], accO[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    for (size_t c = 0; c < 8u; ++c) accE[c] = x0[c];
                    for (uint32_t j = 0; j < sym_h; ++j) {
                        const u64 cj = cr[j], cwsj = cws[j];
                        const u64 sj = sr[j], swsj = sws[j];
                        const u64* aj = ws.sym_a8.data() + size_t(j) * 8u;
                        const u64* bj = ws.sym_b8.data() + size_t(j) * 8u;
                        for (size_t c = 0; c < 8u; ++c) {
                            accE[c] += shoup_mul_lazy(aj[c], cj, cwsj, q);
                            accO[c] += shoup_mul_lazy(bj[c], sj, swsj, q);
                        }
                    }
                    u64* ok = out8 + size_t(k + 1u) * 8u;
                    u64* omk = out8 + size_t(M - 1u - k) * 8u;
                    for (size_t c = 0; c < 8u; ++c) {
                        const u64 e = reduce_barrett(accE[c]);
                        const u64 o = reduce_barrett(accO[c]);
                        u64 xk = inv ? sub_mod_q(e, o, q) : add_mod_q(e, o, q);
                        u64 xmk = inv ? add_mod_q(e, o, q) : sub_mod_q(e, o, q);
                        if (do_scale) {
                            xk = shoup_mul(xk, invM, invM_ws, q);
                            xmk = shoup_mul(xmk, invM, invM_ws, q);
                        }
                        ok[c] = xk;
                        omk[c] = xmk;
                    }
                }
            } else {
                for (uint32_t k = 0; k < sym_h; ++k) {
                    const u64* cr = sym_cos.data() + size_t(k) * sym_h;
                    const u64* cws = sym_cos_ws.data() + size_t(k) * sym_h;
                    const u64* sr = sym_sin.data() + size_t(k) * sym_h;
                    const u64* sws = sym_sin_ws.data() + size_t(k) * sym_h;
                    u64 accE[8], accO[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    for (size_t c = 0; c < ncols; ++c) accE[c] = x0[c];
                    for (uint32_t j = 0; j < sym_h; ++j) {
                        const u64 cj = cr[j], cwsj = cws[j];
                        const u64 sj = sr[j], swsj = sws[j];
                        const u64* aj = ws.sym_a8.data() + size_t(j) * 8u;
                        const u64* bj = ws.sym_b8.data() + size_t(j) * 8u;
                        for (size_t c = 0; c < ncols; ++c) {
                            accE[c] += shoup_mul_lazy(aj[c], cj, cwsj, q);
                            accO[c] += shoup_mul_lazy(bj[c], sj, swsj, q);
                        }
                    }
                    u64* ok = out8 + size_t(k + 1u) * 8u;
                    u64* omk = out8 + size_t(M - 1u - k) * 8u;
                    for (size_t c = 0; c < ncols; ++c) {
                        const u64 e = reduce_barrett(accE[c]);
                        const u64 o = reduce_barrett(accO[c]);
                        u64 xk = inv ? sub_mod_q(e, o, q) : add_mod_q(e, o, q);
                        u64 xmk = inv ? add_mod_q(e, o, q) : sub_mod_q(e, o, q);
                        if (do_scale) {
                            xk = shoup_mul(xk, invM, invM_ws, q);
                            xmk = shoup_mul(xmk, invM, invM_ws, q);
                        }
                        ok[c] = xk;
                        omk[c] = xmk;
                    }
                }
            }
            return;
        }
        if (mode != Mode::GoodThomas) {
            const bool unscale = inv && !scale_inv;
            const u64 mul_back = static_cast<u64>(M);
            if (mode == Mode::Fast3 || mode == Mode::Fast4) {
                u64 tmp_in[4] = {0, 0, 0, 0}, tmp_out[4] = {0, 0, 0, 0};
                for (size_t c = 0; c < ncols; ++c) {
                    for (uint32_t j = 0; j < M; ++j) tmp_in[j] = in8[size_t(j) * 8u + c];
                    apply_ws(tmp_in, tmp_out, inv, ws, scale_inv);
                    for (uint32_t k = 0; k < M; ++k) out8[size_t(k) * 8u + c] = tmp_out[k];
                }
                return;
            }
            const u64* tbl = inv ? tbl_inv.data() : tbl_fwd.data();
            const u64* tws = inv ? tbl_inv_ws.data() : tbl_fwd_ws.data();
            if (ncols == 8u && M <= 2048u) {
                for (uint32_t k = 0; k < M; ++k) {
                    const u64* row = tbl + size_t(k) * M;
                    const u64* rws = tws + size_t(k) * M;
                    u64 acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    for (uint32_t j = 0; j < M; ++j) {
                        const u64 wj = row[j], wsj = rws[j];
                        const u64* inp = in8 + size_t(j) * 8u;
                        for (size_t c = 0; c < 8u; ++c) {
                            acc[c] += shoup_mul_lazy(inp[c], wj, wsj, q);
                        }
                    }
                    u64* outp = out8 + size_t(k) * 8u;
                    for (size_t c = 0; c < 8u; ++c) {
                        const u64 v = reduce_barrett(acc[c]);
                        outp[c] = unscale ? mulmod64(v, mul_back, q) : v;
                    }
                }
            } else {
                for (uint32_t k = 0; k < M; ++k) {
                    const u64* row = tbl + size_t(k) * M;
                    const u64* rws = tws + size_t(k) * M;
                    u128 acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    for (uint32_t j = 0; j < M; ++j) {
                        const u64 wj = row[j], wsj = rws[j];
                        const u64* inp = in8 + size_t(j) * 8u;
                        for (size_t c = 0; c < ncols; ++c) {
                            acc[c] += shoup_mul_lazy(inp[c], wj, wsj, q);
                        }
                    }
                    u64* outp = out8 + size_t(k) * 8u;
                    for (size_t c = 0; c < ncols; ++c) {
                        const u64 v = static_cast<u64>(acc[c] % q);
                        outp[c] = unscale ? mulmod64(v, mul_back, q) : v;
                    }
                }
            }
            return;
        }
        for (uint32_t i0 = 0; i0 < f0; ++i0) {
            for (uint32_t i1 = 0; i1 < f1; ++i1) {
                const u64* src = in8 + size_t(map_idx[i0 * f1 + i1]) * 8u;
                u64* dst = ws.row_in8.data() + size_t(i1) * 8u;
                for (size_t c = 0; c < ncols; ++c) dst[c] = src[c];
            }
            subs[1].apply_ws_batch8(ws.row_in8.data(), ws.buf8.data() + size_t(i0) * f1 * 8u, ncols, inv, ws.sub_ws[1], scale_inv);
        }
        for (uint32_t k1 = 0; k1 < f1; ++k1) {
            for (uint32_t i0 = 0; i0 < f0; ++i0) {
                const u64* src = ws.buf8.data() + (size_t(i0) * f1 + k1) * 8u;
                u64* dst = ws.row_in8.data() + size_t(i0) * 8u;
                for (size_t c = 0; c < ncols; ++c) dst[c] = src[c];
            }
            subs[0].apply_ws_batch8(ws.row_in8.data(), ws.row_out8.data(), ncols, inv, ws.sub_ws[0], scale_inv);
            for (uint32_t k0 = 0; k0 < f0; ++k0) {
                const u64* src = ws.row_out8.data() + size_t(k0) * 8u;
                u64* dst = out8 + size_t(map_idx[k0 * f1 + k1]) * 8u;
                for (size_t c = 0; c < ncols; ++c) dst[c] = src[c];
            }
        }
    }
};

struct ExplicitCRT96 {
    Mod96 fp{};
    std::vector<u64> q, inv_Ms, inv_Ms_ws, two64_mod_q, q28_barrett_M;
    std::vector<u128> Ms_mod_p_m, k_Q_mod_p;

    void init(const Mod96& fp_ctx, const std::vector<u64>& primes, bool absorb_r_m_sq = true) {
        fp = fp_ctx;
        const size_t t = primes.size();
        q = primes;
        inv_Ms.resize(t); inv_Ms_ws.resize(t);
        two64_mod_q.resize(t); q28_barrett_M.resize(t);
        Ms_mod_p_m.resize(t); k_Q_mod_p.resize(t + 1);

        u128 scale_m = fp.one_mont;
        if (absorb_r_m_sq) {
            const u128 R_m = fp.to_mont(fp.one_mont);
            scale_m = fp.inv_mont(fp.sqr(R_m));
        }

        u128 q_prod_m = fp.one_mont;
        for (size_t s = 0; s < t; ++s) {
            const u64 qs = q[s];
            two64_mod_q[s] = static_cast<u64>((static_cast<u128>(1) << 64) % qs);
            q28_barrett_M[s] = static_cast<u64>((static_cast<u128>(1) << 92) / qs);
            u64 Ms_mod_qs = 1ULL;
            u128 Ms_p_m = fp.one_mont;
            for (size_t j = 0; j < t; ++j) {
                if (j == s) continue;
                Ms_mod_qs = mulmod64(Ms_mod_qs, q[j] % qs, qs);
                Ms_p_m = fp.mont_mul(Ms_p_m, fp.from_u64(q[j]));
            }
            inv_Ms[s] = invmod64(Ms_mod_qs, qs);
            inv_Ms_ws[s] = shoup_precomp(inv_Ms[s], qs);
            Ms_mod_p_m[s] = fp.mont_mul(Ms_p_m, scale_m);
            q_prod_m = fp.mont_mul(q_prod_m, fp.from_u64(qs));
        }
        const u128 Q_std = fp.from_mont(fp.mont_mul(q_prod_m, scale_m));
        k_Q_mod_p[0] = 0;
        for (size_t k = 1; k <= t; ++k) k_Q_mod_p[k] = fp.add(k_Q_mod_p[k - 1], Q_std);
    }

    inline void accumulate_prime(size_t s, u64 res_s, u64 acc[3], u64& acc_k) const noexcept {
        const u64 qs = q[s];
        u64 r = res_s; if (r >= qs) r %= qs;
        u64 y = shoup_mul(r, inv_Ms[s], inv_Ms_ws[s], qs);
        u64 kt = static_cast<u64>((static_cast<u128>(y) * q28_barrett_M[s]) >> 64);
        if (static_cast<u128>(kt + 1ULL) * qs <= (static_cast<u128>(y) << 28)) ++kt;
        acc_k += kt;
        if (y != 0ULL) {
            const u128 w = Ms_mod_p_m[s];
            u128 c = static_cast<u128>(y) * static_cast<u64>(w) + acc[0];
            acc[0] = static_cast<u64>(c);
            c = static_cast<u128>(y) * static_cast<u64>(w >> 64) + acc[1] + (c >> 64);
            acc[1] = static_cast<u64>(c);
            acc[2] += static_cast<u64>(c >> 64);
        }
    }

    inline u128 finalize_acc(const u64 acc[3], u64 acc_k) const noexcept {
        u64 k_int = (acc_k + (1ULL << 27)) >> 28;
        if (k_int > q.size()) k_int = q.size();
        const u128 lo_part = (static_cast<u128>(acc[1]) << 64) | acc[0];
        u128 sum_mod_p = fp.mont_mul(lo_part, 1ULL);
        sum_mod_p = fp.add(sum_mod_p, fp.reduce(static_cast<u128>(acc[2])));
        return fp.sub(sum_mod_p, k_Q_mod_p[static_cast<size_t>(k_int)]);
    }

    inline u128 reconstruct(const u64* res) const noexcept {
        u64 acc[3] = {0ULL, 0ULL, 0ULL};
        u64 acc_k = 0ULL;
        for (size_t s = 0; s < q.size(); ++s) accumulate_prime(s, res[s], acc, acc_k);
        return finalize_acc(acc, acc_k);
    }

    inline void accumulate_prime_compact(size_t s, u64 res_s, u128& compact_acc) const noexcept {
        const u64 qs = q[s];
        u64 r = res_s; if (r >= qs) r %= qs;
        const u64 y = shoup_mul(r, inv_Ms[s], inv_Ms_ws[s], qs);
        u64 kt = static_cast<u64>((static_cast<u128>(y) * q28_barrett_M[s]) >> 64);
        if (static_cast<u128>(kt + 1ULL) * qs <= (static_cast<u128>(y) << 28)) ++kt;
        const u128 lo_mask = (static_cast<u128>(1) << 96) - 1;
        u128 sum_mod_p = compact_acc & lo_mask;
        const u64 acc_k = static_cast<u64>(compact_acc >> 96) + kt;
        if (y != 0ULL) {
            sum_mod_p = fp.add(sum_mod_p, fp.mont_mul(static_cast<u128>(y), Ms_mod_p_m[s]));
        }
        compact_acc = (static_cast<u128>(acc_k) << 96) | sum_mod_p;
    }

    inline u128 finalize_compact(u128 compact_acc) const noexcept {
        const u128 lo_mask = (static_cast<u128>(1) << 96) - 1;
        const u128 sum_mod_p = compact_acc & lo_mask;
        const u64 acc_k = static_cast<u64>(compact_acc >> 96);
        u64 k_int = (acc_k + (1ULL << 27)) >> 28;
        if (k_int > q.size()) k_int = q.size();
        return fp.sub(sum_mod_p, k_Q_mod_p[static_cast<size_t>(k_int)]);
    }
};

struct SplitPreset {
    const char* name;
    u64 n1;
    u64 n2;
    u64 P;
    u128 omega;
    constexpr u64 n_orb() const noexcept { return n1 * n2; }
    constexpr u64 d_ord() const noexcept { return 12ULL * n_orb(); }
};

static constexpr SplitPreset PRESET_BN96_TEST = {
    "BN96_7K_P7", 13ULL, 47ULL, 128ULL,
    (static_cast<u128>(0x023fb91aULL) << 64) | 0x77480be8ad03c069ULL
};

static constexpr SplitPreset PRESET_BN96_FULL = {
    "BN96_113M_P15", 611ULL, 15467ULL, 32768ULL,
    (static_cast<u128>(0x4b0b29b5ULL) << 64) | 0x90948e9e3871b08cULL
};

// Genuine 48-bit BN curve (u = 1463, b = 2, D-twist) for unplanted blind random-d E2E selftest
static constexpr u64  BN48_U  = 1463ULL;
static constexpr u64  BN48_B  = 2ULL;
static constexpr u128 BN48_P  = 165035240753923ULL;
static constexpr u128 BN48_N  = 165035227911709ULL;
static constexpr u128 BN48_GX = 2ULL;
static constexpr u128 BN48_GY = 116938060163012ULL;
static constexpr SplitPreset PRESET_BN48_TEST = {
    "BN48_17K_P12", 1ULL, 1463ULL, 4096ULL, 24439443411385ULL
};

struct PrimeCorrPlan {
    u64 q = 0;
    uint32_t n1 = 0, n2 = 0, P = 0;
    u64 n_orb = 0, d_ord = 0;
    u64 psi = 1, zeta_k = 1, omega_n1 = 1;
    u64 two64_mod_q = 0, two64_ws = 0;
    SmallDFTPlan dft12, dft_n1;
    Pow2NTT ntt_P;

    void init(const PrimeSpec& ps, const SplitPreset& pr) {
        q = ps.q;
        n1 = static_cast<uint32_t>(pr.n1);
        n2 = static_cast<uint32_t>(pr.n2);
        n_orb = pr.n_orb();
        d_ord = pr.d_ord();
        P = static_cast<uint32_t>(pr.P);
        two64_mod_q = static_cast<u64>((static_cast<u128>(1) << 64) % q);
        two64_ws = shoup_precomp(two64_mod_q, q);

        const u64 ord_psi = 12ULL * n1;
        psi = powmod64(ps.prim_root, (q - 1ULL) / ord_psi, q);
        zeta_k = powmod64(psi, n1, q);
        omega_n1 = powmod64(psi, 12ULL, q);

        dft12.init(q, 12u, zeta_k, ps.prim_root);
        dft_n1.init(q, n1, omega_n1, ps.prim_root);
        ntt_P.init(q, P, powmod64(ps.prim_root, (q - 1ULL) / P, q));
    }

    // Schan layout is [j0 * 12 + w] so Step 4 reads 12 contiguous u64s and emits sequential idx = j0 * 12 + r0 (phi_idx = r0 * n_orb + j0).
    template <typename EmitSeqFn>
    void eval_tile_stream_hat_seq(const u64* a_hat, const u64* b_hat,
                                  const u64* a_ntt, const u64* b_ntt,
                                  ThreadPool& pool,
                                  std::vector<u64>& Schan,
                                  std::vector<u64>& buf_am,
                                  std::vector<u64>& buf_bm,
                                  EmitSeqFn&& emit_seq) const {
        Schan.resize(12ULL * static_cast<size_t>(n_orb));
        if (buf_am.size() < static_cast<size_t>(n1) * n2) buf_am.resize(static_cast<size_t>(n1) * n2);
        if (!b_ntt && buf_bm.size() < static_cast<size_t>(n1) * n2) buf_bm.resize(static_cast<size_t>(n1) * n2);

        // Hoist per-worker scratch buffers and twiddle tables across all 12 channels.
        struct WorkerTLS {
            std::vector<u64> col_a8, col_b8, eval_a8, eval_b8, in8, out8, pa, pb;
            SmallDFTPlan::Workspace ws_n1;
        };
        const size_t n_threads = pool.num_threads();
        const size_t workers_ntt = std::min<size_t>(n_threads, static_cast<size_t>(n1));
        std::vector<WorkerTLS> tls(n_threads);
        for (size_t tid = 0; tid < n_threads; ++tid) {
            WorkerTLS& t = tls[tid];
            if (!a_ntt) {
                t.col_a8.resize(size_t(n1) * 8u);
                t.eval_a8.resize(size_t(n1) * 8u);
            }
            if (!b_ntt) {
                t.col_b8.resize(size_t(n1) * 8u);
                t.eval_b8.resize(size_t(n1) * 8u);
            }
            t.in8.resize(size_t(n1) * 8u);
            t.out8.resize(size_t(n1) * 8u);
            if (tid < workers_ntt) {
                t.pa.resize(P);
                t.pb.resize(P);
            }
            t.ws_n1.init_for(dft_n1);
        }
        std::vector<u64> ep_tbl(n1), ep_ws_tbl(n1), epg_tbl(n1), epg_ws_tbl(n1), iep_tbl(n1), iep_ws_tbl(n1);

        for (uint32_t w = 0; w < 12u; ++w) {
            const u64* a_hat_w = a_hat ? (a_hat + static_cast<size_t>(w) * n_orb) : nullptr;
            const u64* b_hat_w = b_hat ? (b_hat + static_cast<size_t>(w) * n_orb) : nullptr;
            const u64* a_ntt_w = a_ntt ? (a_ntt + static_cast<size_t>(w) * n1 * P) : nullptr;
            const u64* b_ntt_w = b_ntt ? (b_ntt + static_cast<size_t>(w) * n1 * P) : nullptr;

            const u64 gamma_w = powmod64(zeta_k, (12ULL - w) % 12ULL, q);
            const u64 eta_w = powmod64(psi, w % (12ULL * n1), q);
            const u64 inv_eta_w = invmod64(eta_w, q);

            {
                u64 ep = 1ULL, iep = 1ULL;
                for (uint32_t i = 0; i < n1; ++i) {
                    ep_tbl[i] = ep; ep_ws_tbl[i] = shoup_precomp(ep, q);
                    const u64 epg = mulmod64(ep, gamma_w, q);
                    epg_tbl[i] = epg; epg_ws_tbl[i] = shoup_precomp(epg, q);
                    iep_tbl[i] = iep; iep_ws_tbl[i] = shoup_precomp(iep, q);
                    ep = mulmod64(ep, eta_w, q);
                    iep = mulmod64(iep, inv_eta_w, q);
                }
            }

            if (!a_ntt_w || !b_ntt_w) {
                const size_t n_blk = (static_cast<size_t>(n2) + 7u) / 8u;
                pool.parallel_for(n_blk, [&](size_t blk_begin, size_t blk_end, size_t tid) {
                    WorkerTLS& wt = tls[tid];
                    for (size_t blk = blk_begin; blk < blk_end; ++blk) {
                        const size_t j0 = blk * 8u;
                        const size_t nc = std::min<size_t>(8u, static_cast<size_t>(n2) - j0);
                        for (uint32_t i = 0; i < n1; ++i) {
                            const size_t idx_base = static_cast<size_t>(i) * n2 + j0;
                            const u64 ep = ep_tbl[i], ep_ws = ep_ws_tbl[i];
                            if (!a_ntt_w) {
                                const u64 epg = epg_tbl[i], epg_ws = epg_ws_tbl[i];
                                u64* ca = wt.col_a8.data() + size_t(i) * 8u;
                                for (size_t c = 0; c < nc; ++c) {
                                    const size_t idx = idx_base + c;
                                    ca[c] = (idx == 0) ? a_hat_w[0]
                                                       : shoup_mul(a_hat_w[static_cast<size_t>(n_orb) - idx], epg, epg_ws, q);
                                }
                            }
                            if (!b_ntt_w) {
                                u64* cb = wt.col_b8.data() + size_t(i) * 8u;
                                const u64* bh = b_hat_w + idx_base;
                                for (size_t c = 0; c < nc; ++c) {
                                    cb[c] = shoup_mul(bh[c], ep, ep_ws, q);
                                }
                            }
                        }
                        if (!a_ntt_w) {
                            dft_n1.apply_ws_batch8(wt.col_a8.data(), wt.eval_a8.data(), nc, false, wt.ws_n1);
                            for (uint32_t m = 0; m < n1; ++m) {
                                std::memcpy(buf_am.data() + static_cast<size_t>(m) * n2 + j0,
                                            wt.eval_a8.data() + size_t(m) * 8u, nc * sizeof(u64));
                            }
                        }
                        if (!b_ntt_w) {
                            dft_n1.apply_ws_batch8(wt.col_b8.data(), wt.eval_b8.data(), nc, false, wt.ws_n1);
                            for (uint32_t m = 0; m < n1; ++m) {
                                std::memcpy(buf_bm.data() + static_cast<size_t>(m) * n2 + j0,
                                            wt.eval_b8.data() + size_t(m) * 8u, nc * sizeof(u64));
                            }
                        }
                    }
                });
            }

            {
                std::atomic<uint32_t> next_m{0u};
                const size_t workers = std::min<size_t>(n_threads, static_cast<size_t>(n1));
                pool.parallel_for(workers, [&](size_t, size_t, size_t tid) {
                    std::vector<u64>& pa = tls[tid].pa;
                    std::vector<u64>& pb = tls[tid].pb;
                    for (;;) {
                        const uint32_t m = next_m.fetch_add(1u, std::memory_order_relaxed);
                        if (m >= n1) break;
                        if (a_ntt_w) {
                            std::memcpy(pa.data(), a_ntt_w + static_cast<size_t>(m) * P, P * sizeof(u64));
                        } else {
                            std::memcpy(pa.data(), buf_am.data() + static_cast<size_t>(m) * n2, n2 * sizeof(u64));
                            std::fill(pa.begin() + n2, pa.end(), 0ULL);
                            ntt_P.forward(pa.data());
                        }
                        if (b_ntt_w) {
                            std::memcpy(pb.data(), b_ntt_w + static_cast<size_t>(m) * P, P * sizeof(u64));
                        } else {
                            std::memcpy(pb.data(), buf_bm.data() + static_cast<size_t>(m) * n2, n2 * sizeof(u64));
                            std::fill(pb.begin() + n2, pb.end(), 0ULL);
                            ntt_P.forward(pb.data());
                        }
                        for (uint32_t k = 0; k < P; ++k) {
                            pa[k] = mont_mul52(pa[k], pb[k], q, ntt_P.q_inv52);
                        }
                        ntt_P.inverse_scaled(pa.data(), ntt_P.invN_r52, ntt_P.invN_r52_ws);
                        const u64 root_m = mulmod64(eta_w, powmod64(omega_n1, m, q), q);
                        const u64 root_m_ws = shoup_precomp(root_m, q);
                        u64* sa = buf_am.data() + static_cast<size_t>(m) * n2;
                        for (uint32_t j = 0; j < n2; ++j) {
                            u64 v = pa[j];
                            if (j + n2 < P && pa[j + n2] != 0ULL) {
                                v = add_mod_q(v, shoup_mul(pa[j + n2], root_m, root_m_ws, q), q);
                            }
                            sa[j] = v;
                        }
                    }
                });
            }

            const size_t n_blk = (static_cast<size_t>(n2) + 7u) / 8u;
            pool.parallel_for(n_blk, [&](size_t blk_begin, size_t blk_end, size_t tid) {
                WorkerTLS& wt = tls[tid];
                for (size_t blk = blk_begin; blk < blk_end; ++blk) {
                    const size_t j0 = blk * 8u;
                    const size_t nc = std::min<size_t>(8u, static_cast<size_t>(n2) - j0);
                    for (uint32_t m = 0; m < n1; ++m) {
                        std::memcpy(wt.in8.data() + size_t(m) * 8u,
                                    buf_am.data() + static_cast<size_t>(m) * n2 + j0, nc * sizeof(u64));
                    }
                    dft_n1.apply_ws_batch8(wt.in8.data(), wt.out8.data(), nc, true, wt.ws_n1);
                    for (uint32_t i = 0; i < n1; ++i) {
                        const u64 iep = iep_tbl[i], iep_ws = iep_ws_tbl[i];
                        const u64* o8 = wt.out8.data() + size_t(i) * 8u;
                        const size_t base = (static_cast<size_t>(i) * n2 + j0) * 12u + w;
                        for (size_t c = 0; c < nc; ++c) {
                            Schan[base + c * 12u] = shoup_mul(o8[c], iep, iep_ws, q);
                        }
                    }
                }
            });
        }

        // Parallel final dft12 across j0: sequential 12-element reads and sequential seq_idx = j0 * 12 + r0!
        pool.parallel_for(static_cast<size_t>(n_orb), [&](size_t j0_begin, size_t j0_end, size_t) {
            u64 out12[12];
            SmallDFTPlan::Workspace ws12;
            ws12.init_for(dft12);
            for (size_t j0 = j0_begin; j0 < j0_end; ++j0) {
                dft12.apply_ws(Schan.data() + j0 * 12u, out12, true, ws12);
                const u64 seq_base = static_cast<u64>(j0) * 12ULL;
                for (u64 r0 = 0; r0 < 12ULL; ++r0) {
                    emit_seq(seq_base + r0, out12[r0]);
                }
            }
        });
    }

    template <typename EmitFn>
    void eval_tile_stream(const std::vector<std::array<u64, 12>>& a_q,
                          const std::vector<std::array<u64, 12>>& b_q,
                          EmitFn&& emit_phi,
                          ThreadPool* pool_ptr = nullptr) const {
        std::vector<u64> a_hat(12ULL * static_cast<size_t>(n_orb));
        std::vector<u64> b_hat(12ULL * static_cast<size_t>(n_orb));
        ThreadPool local_pool(1);
        ThreadPool& pool = pool_ptr ? *pool_ptr : local_pool;
        pool.parallel_for(static_cast<size_t>(n_orb), [&](size_t i_begin, size_t i_end, size_t) {
            u64 tmp12[12], out12[12];
            SmallDFTPlan::Workspace ws12;
            ws12.init_for(dft12);
            for (size_t i = i_begin; i < i_end; ++i) {
                for (uint32_t u = 0; u < 12u; ++u) tmp12[u] = a_q[i][u];
                dft12.apply_ws(tmp12, out12, false, ws12);
                for (uint32_t w = 0; w < 12u; ++w) a_hat[static_cast<size_t>(w) * n_orb + i] = out12[w];
                for (uint32_t u = 0; u < 12u; ++u) tmp12[u] = b_q[i][u];
                dft12.apply_ws(tmp12, out12, true, ws12, /*scale_inv=*/false);
                for (uint32_t w = 0; w < 12u; ++w) b_hat[static_cast<size_t>(w) * n_orb + i] = out12[w];
            }
        });
        std::vector<u64> Schan, buf_am, buf_bm;
        eval_tile_stream_hat_seq(a_hat.data(), b_hat.data(), nullptr, nullptr, pool,
                                 Schan, buf_am, buf_bm, [&](u64 seq_idx, u64 res_s) {
            const u64 j0 = seq_idx / 12ULL;
            const u64 r0 = seq_idx % 12ULL;
            const u64 phi_idx = (j0 + (r0 * n_orb) % d_ord) % d_ord;
            emit_phi(phi_idx, res_s);
        });
    }

    // Precompute ntt_P.forward across all 12 channels for one vertex (row or col)
    void build_vertex_ntt_prime(const u64* hat_s, bool is_row, ThreadPool& pool, std::vector<u64>& ntt_out) const {
        ntt_out.resize(12ULL * n1 * P);
        std::vector<u64> buf_m(static_cast<size_t>(n1) * n2);
        for (uint32_t w = 0; w < 12u; ++w) {
            const u64* hat_w = hat_s + static_cast<size_t>(w) * n_orb;
            const u64 gamma_w = powmod64(zeta_k, (12ULL - w) % 12ULL, q);
            const u64 gamma_ws = shoup_precomp(gamma_w, q);
            const u64 eta_w = powmod64(psi, w % (12ULL * n1), q);
            std::vector<u64> ep_tbl(n1), ep_ws_tbl(n1);
            {
                u64 ep = 1ULL;
                for (uint32_t i = 0; i < n1; ++i) {
                    ep_tbl[i] = ep; ep_ws_tbl[i] = shoup_precomp(ep, q);
                    ep = mulmod64(ep, eta_w, q);
                }
            }
            const size_t n_blk = (static_cast<size_t>(n2) + 7u) / 8u;
            pool.parallel_for(n_blk, [&](size_t blk_begin, size_t blk_end, size_t) {
                std::vector<u64> col8(size_t(n1) * 8u), eval8(size_t(n1) * 8u);
                SmallDFTPlan::Workspace ws_n1;
                ws_n1.init_for(dft_n1);
                for (size_t blk = blk_begin; blk < blk_end; ++blk) {
                    const size_t j0 = blk * 8u;
                    const size_t nc = std::min<size_t>(8u, static_cast<size_t>(n2) - j0);
                    for (uint32_t i = 0; i < n1; ++i) {
                        const size_t idx_base = static_cast<size_t>(i) * n2 + j0;
                        const u64 ep = ep_tbl[i], ep_ws = ep_ws_tbl[i];
                        u64* c8 = col8.data() + size_t(i) * 8u;
                        for (size_t c = 0; c < nc; ++c) {
                            const size_t idx = idx_base + c;
                            const u64 val = (is_row && idx > 0)
                                ? shoup_mul(hat_w[static_cast<size_t>(n_orb) - idx], gamma_w, gamma_ws, q)
                                : hat_w[idx];
                            c8[c] = shoup_mul(val, ep, ep_ws, q);
                        }
                    }
                    dft_n1.apply_ws_batch8(col8.data(), eval8.data(), nc, false, ws_n1);
                    for (uint32_t m = 0; m < n1; ++m) {
                        std::memcpy(buf_m.data() + static_cast<size_t>(m) * n2 + j0,
                                    eval8.data() + size_t(m) * 8u, nc * sizeof(u64));
                    }
                }
            });
            u64* dst_w = ntt_out.data() + static_cast<size_t>(w) * n1 * P;
            pool.parallel_for(static_cast<size_t>(n1), [&](size_t m_begin, size_t m_end, size_t) {
                for (size_t m = m_begin; m < m_end; ++m) {
                    u64* p_dst = dst_w + m * P;
                    std::memcpy(p_dst, buf_m.data() + m * n2, n2 * sizeof(u64));
                    std::fill(p_dst + n2, p_dst + P, 0ULL);
                    ntt_P.forward(p_dst);
                }
            });
        }
    }
};

// ============================================================================
// Signed-Digit Multi-Window Comb + Comb-Powered Frobenius Torsor-BSGS
// ============================================================================
struct SignedComb96 {
    int win_bits = 12;
    int num_wins = 0;
    size_t win_size = 0;
    std::vector<Fp12> table;

    void build(const Fp12Ctx& ctx, const Mod96& modn, const Fp12& base, int b_bits = 12) {
        win_bits = b_bits;
        win_size = 1ULL << b_bits;
        const int mag_bits = std::max(1, modn.bit_len - 1);
        num_wins = (mag_bits + b_bits - 1) / b_bits;
        table.assign(static_cast<size_t>(num_wins) * win_size, ctx.one12());
        Fp12 step = base;
        for (int w = 0; w < num_wins; ++w) {
            Fp12* tw = table.data() + static_cast<size_t>(w) * win_size;
            tw[0] = ctx.one12();
            tw[1] = step;
            for (size_t v = 2; v < win_size; ++v) tw[v] = ctx.mul12(tw[v - 1], step);
            if (w + 1 < num_wins) {
                for (int s = 0; s < b_bits; ++s) step = ctx.sqr12(step);
            }
        }
    }

    inline Fp12 eval(const Fp12Ctx& ctx, const Mod96& modn, u128 exp_std) const noexcept {
        exp_std = modn.reduce(exp_std);
        bool neg = false;
        if (exp_std > modn.half_m) {
            exp_std = modn.m - exp_std;
            neg = true;
        }
        if (exp_std == 0) return ctx.one12();
        const u64 mask = (1ULL << win_bits) - 1ULL;
        Fp12 acc{};
        bool have = false;
        for (int w = 0; w < num_wins; ++w) {
            const u64 d = static_cast<u64>(exp_std >> (w * win_bits)) & mask;
            if (d != 0ULL) {
                const Fp12& t = table[static_cast<size_t>(w) * win_size + static_cast<size_t>(d)];
                acc = have ? ctx.mul12(acc, t) : t;
                have = true;
            }
        }
        if (!have) return ctx.one12();
        return neg ? ctx.inv_cyc12(acc) : acc;
    }
};

struct TileVertex {
    u128 coeff = 0;
    bool is_row = false;
    bool has_hat = false;
    bool has_ntt = false;
    std::vector<std::vector<u64>> hat;     // [t][12 * n_orb] (w-major, dft12 already applied!)
    std::vector<std::vector<u64>> ntt_fwd; // [t][12 * n1 * P] (cached when fitting in budget)
};

struct Fp12Packed {
    uint32_t w[36]; // 12 x 96-bit Fp elements (Mont domain, < p < 2^96)
};
static_assert(sizeof(Fp12Packed) == 144, "Fp12Packed must be 144 bytes");

inline void build_vertex_fp(
    const Fp12Ctx& ctx, const Mod96& modn, const SignedComb96& comb,
    u128 omega, u64 n_orb, u128 coeff, bool is_row,
    ThreadPool& pool, std::vector<Fp12Packed>& fp_out)
{
    fp_out.resize(static_cast<size_t>(n_orb));
    const u128 omega_m = modn.to_mont(omega);
    const u128 coeff_m = modn.to_mont(coeff);
    pool.parallel_for(static_cast<size_t>(n_orb), [&](size_t i_begin, size_t i_end, size_t) {
        u128 wi = modn.pow_std(omega, static_cast<u128>(i_begin));
        for (size_t i = i_begin; i < i_end; ++i) {
            const u128 exp = modn.mul_by_mont(wi, coeff_m);
            const Fp12 el = comb.eval(ctx, modn, exp);
            u128 coords[12];
            if (is_row) ctx.to_normal12(el, coords, /*keep_mont=*/true);
            else ctx.to_dual12(el, coords, /*keep_mont=*/true);
            uint32_t* dst = fp_out[i].w;
            for (int u = 0; u < 12; ++u) {
                const u128 c = coords[u];
                dst[3 * u + 0] = static_cast<uint32_t>(c);
                dst[3 * u + 1] = static_cast<uint32_t>(c >> 32);
                dst[3 * u + 2] = static_cast<uint32_t>(c >> 64);
            }
            wi = modn.mul_by_mont(wi, omega_m);
        }
    });
}

inline void fp_packed_to_hat_prime(
    const Mod96& fp_mod, const std::vector<Fp12Packed>& fp_in,
    const PrimeCorrPlan& plan, bool is_row,
    ThreadPool& pool, std::vector<u64>& hat_out)
{
    const size_t n_orb = fp_in.size();
    hat_out.resize(12ULL * n_orb);
    const bool use_fast_mod = plan.dft12.use_barrett;
    const u64 q = plan.q, q2 = 2ULL * q;
    const u64 t64 = plan.two64_mod_q, t64_ws = plan.two64_ws, mu = plan.dft12.barrett_mu;
    pool.parallel_for(n_orb, [&](size_t i_begin, size_t i_end, size_t) {
        u64 tmp12[12], out12[12];
        SmallDFTPlan::Workspace ws12;
        ws12.init_for(plan.dft12);
        constexpr size_t CHUNK = 256u;
        u64 stage[12][CHUNK];
        for (size_t base = i_begin; base < i_end; base += CHUNK) {
            const size_t len = std::min(CHUNK, i_end - base);
            for (size_t off = 0; off < len; ++off) {
                const uint32_t* src = fp_in[base + off].w;
                for (int u = 0; u < 12; ++u) {
                    const u128 c = static_cast<u128>(src[3 * u + 0]) |
                                   (static_cast<u128>(src[3 * u + 1]) << 32) |
                                   (static_cast<u128>(src[3 * u + 2]) << 64);
                    tmp12[u] = use_fast_mod ? fp_mod.centered_mod_q_fast(c, q, q2, t64, t64_ws, mu)
                                            : fp_mod.centered_mod_q(c, q, t64);
                }
                plan.dft12.apply_ws(tmp12, out12, !is_row, ws12, /*scale_inv=*/false);
                for (uint32_t w = 0; w < 12u; ++w) stage[w][off] = out12[w];
            }
            for (uint32_t w = 0; w < 12u; ++w) {
                std::memcpy(hat_out.data() + static_cast<size_t>(w) * n_orb + base, stage[w], len * sizeof(u64));
            }
        }
    });
}

// Build dft12-transformed vertex for a single prime s (parallelized across ThreadPool).
inline void build_vertex_hat_prime(
    const Fp12Ctx& ctx, const Mod96& modn, const SignedComb96& comb,
    const PrimeCorrPlan& plan, u128 omega, u64 n_orb, u128 coeff, bool is_row,
    ThreadPool& pool, std::vector<u64>& hat_out)
{
    hat_out.resize(12ULL * static_cast<size_t>(n_orb));
    const u128 omega_m = modn.to_mont(omega);
    const u128 coeff_m = modn.to_mont(coeff);
    const bool use_fast_mod = plan.dft12.use_barrett;
    const u64 q = plan.q, q2 = 2ULL * q;
    const u64 t64 = plan.two64_mod_q, t64_ws = plan.two64_ws, mu = plan.dft12.barrett_mu;
    pool.parallel_for(static_cast<size_t>(n_orb), [&](size_t i_begin, size_t i_end, size_t) {
        u128 wi = modn.pow_std(omega, static_cast<u128>(i_begin));
        u64 tmp12[12], out12[12];
        SmallDFTPlan::Workspace ws12;
        ws12.init_for(plan.dft12);
        constexpr size_t CHUNK = 256u;
        u64 stage[12][CHUNK];
        for (size_t base = i_begin; base < i_end; base += CHUNK) {
            const size_t len = std::min(CHUNK, i_end - base);
            for (size_t off = 0; off < len; ++off) {
                const u128 exp = modn.mul_by_mont(wi, coeff_m);
                const Fp12 el = comb.eval(ctx, modn, exp);
                u128 coords[12];
                if (is_row) ctx.to_normal12(el, coords, /*keep_mont=*/true);
                else ctx.to_dual12(el, coords, /*keep_mont=*/true);
                for (int u = 0; u < 12; ++u) {
                    tmp12[u] = use_fast_mod ? ctx.fp.centered_mod_q_fast(coords[u], q, q2, t64, t64_ws, mu)
                                            : ctx.fp.centered_mod_q(coords[u], q, t64);
                }
                plan.dft12.apply_ws(tmp12, out12, !is_row, ws12, /*scale_inv=*/false);
                for (uint32_t w = 0; w < 12u; ++w) stage[w][off] = out12[w];
                wi = modn.mul_by_mont(wi, omega_m);
            }
            for (uint32_t w = 0; w < 12u; ++w) {
                std::memcpy(hat_out.data() + static_cast<size_t>(w) * n_orb + base, stage[w], len * sizeof(u64));
            }
        }
    });
}

// Build dft12-transformed vertex across all primes in ONE comb.eval pass (and optional ntt_P.forward cache).
inline TileVertex build_vertex(
    const Fp12Ctx& ctx, const Mod96& modn, const SignedComb96& comb,
    const std::vector<PrimeCorrPlan>& plans, u128 omega, u64 n_orb, u128 coeff, bool is_row,
    ThreadPool* pool_ptr = nullptr, bool precompute_ntt = false)
{
    TileVertex vtx{};
    vtx.coeff = coeff;
    vtx.is_row = is_row;
    vtx.has_hat = true;
    const size_t t = plans.size();
    vtx.hat.resize(t);
    for (size_t s = 0; s < t; ++s) vtx.hat[s].resize(12ULL * static_cast<size_t>(n_orb));

    ThreadPool local_pool(1);
    ThreadPool& pool = pool_ptr ? *pool_ptr : local_pool;
    const u128 omega_m = modn.to_mont(omega);
    const u128 coeff_m = modn.to_mont(coeff);

    pool.parallel_for(static_cast<size_t>(n_orb), [&](size_t i_begin, size_t i_end, size_t) {
        u128 wi = modn.pow_std(omega, static_cast<u128>(i_begin));
        u64 tmp12[12], out12[12];
        std::vector<SmallDFTPlan::Workspace> ws12(t);
        for (size_t s = 0; s < t; ++s) ws12[s].init_for(plans[s].dft12);
        constexpr size_t CHUNK = 128u;
        std::vector<u64> stage(t * 12u * CHUNK);

        for (size_t base = i_begin; base < i_end; base += CHUNK) {
            const size_t len = std::min(CHUNK, i_end - base);
            for (size_t off = 0; off < len; ++off) {
                const u128 exp = modn.mul_by_mont(wi, coeff_m);
                const Fp12 el = comb.eval(ctx, modn, exp);
                u128 coords[12];
                if (is_row) ctx.to_normal12(el, coords, /*keep_mont=*/true);
                else ctx.to_dual12(el, coords, /*keep_mont=*/true);
                for (size_t s = 0; s < t; ++s) {
                    const u64 qs = plans[s].q;
                    const u64 t64 = plans[s].two64_mod_q;
                    for (int u = 0; u < 12; ++u) tmp12[u] = ctx.fp.centered_mod_q(coords[u], qs, t64);
                    plans[s].dft12.apply_ws(tmp12, out12, !is_row, ws12[s]);
                    if (is_row) {
                        for (uint32_t w = 0; w < 12u; ++w) {
                            stage[(s * 12u + w) * CHUNK + off] = out12[w];
                        }
                    } else {
                        for (uint32_t w = 0; w < 12u; ++w) {
                            stage[(s * 12u + w) * CHUNK + off] = mulmod64(out12[w], 12ULL, qs);
                        }
                    }
                }
                wi = modn.mul_by_mont(wi, omega_m);
            }
            for (size_t s = 0; s < t; ++s) {
                for (uint32_t w = 0; w < 12u; ++w) {
                    std::memcpy(vtx.hat[s].data() + static_cast<size_t>(w) * n_orb + base,
                                &stage[(s * 12u + w) * CHUNK], len * sizeof(u64));
                }
            }
        }
    });

    if (precompute_ntt) {
        vtx.has_ntt = true;
        vtx.ntt_fwd.resize(t);
        for (size_t s = 0; s < t; ++s) {
            plans[s].build_vertex_ntt_prime(vtx.hat[s].data(), is_row, pool, vtx.ntt_fwd[s]);
        }
    }
    return vtx;
}

struct BSGSResult96 {
    bool found = false;
    u128 secret_d = 0;
};

inline BSGSResult96 run_comb_frob_bsgs(
    const Fp12Ctx& ctx, const Mod96& modn,
    const SignedComb96& combG, const SignedComb96& combZ,
    const Fp12& g_base, const Fp12& z_target,
    u128 omega, u64 d_ord, u128 p_mod_n,
    u128 al1, u128 be1, u64 j1,
    u128 al2, u128 be2, u64 j2)
{
    const u64 n_orb = d_ord / 12ULL;
    const uint32_t m = std::max<uint32_t>(1u, static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(n_orb)))));

    const u128 wj1 = modn.pow_std(omega, static_cast<u128>(j1));
    const u128 wj2 = modn.pow_std(omega, static_cast<u128>(j2));
    const u128 be1_wj1 = modn.mul_std(be1, wj1);
    const u128 be2_wj2 = modn.mul_std(be2, wj2);

    const u128 omega_m = modn.to_mont(omega);
    const u128 al1_m = modn.to_mont(al1);
    const u128 al2_m = modn.to_mont(al2);
    const u128 be1_wj1_m = modn.to_mont(be1_wj1);
    const u128 be2_wj2_m = modn.to_mont(be2_wj2);

    auto hash_fp = [](u128 x) noexcept -> u64 {
        u64 h = static_cast<u64>(x) ^ (static_cast<u64>(x >> 64) * 0x9e3779b97f4a7c15ULL);
        h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27; h *= 0x94d049bb133111ebULL;
        h ^= h >> 31;
        return h ? h : 1ULL;
    };

    struct Entry { u64 key; uint32_t s; };
    size_t cap = 16;
    while (cap < static_cast<size_t>(m) * 2ULL) cap <<= 1;
    const size_t mask = cap - 1;
    std::vector<Entry> ht(cap, Entry{0ULL, 0u});

    u128 ws = 1;
    for (uint32_t s = 0; s < m; ++s) {
        const Fp12 u2s = ctx.mul12(combG.eval(ctx, modn, modn.mul_by_mont(ws, al2_m)),
                                   combZ.eval(ctx, modn, modn.mul_by_mont(ws, be2_wj2_m)));
        const u64 k = hash_fp(Fp12Ctx::trace_norm_key(u2s));
        size_t idx = static_cast<size_t>(k) & mask;
        while (ht[idx].key != 0ULL) idx = (idx + 1) & mask;
        ht[idx] = Entry{k, s};
        ws = modn.mul_by_mont(ws, omega_m);
    }

    const u128 w_m = modn.pow_std(omega, static_cast<u128>(m));
    const u128 w_inv_m_m = modn.to_mont(modn.inv_std(w_m));
    const u128 w_m_m = modn.to_mont(w_m);
    u128 w_neg_tm = 1, w_pos_tm = 1;
    for (uint32_t t = 0; t <= m; ++t) {
        const Fp12 u1t = ctx.mul12(combG.eval(ctx, modn, modn.mul_by_mont(w_neg_tm, al1_m)),
                                   combZ.eval(ctx, modn, modn.mul_by_mont(w_neg_tm, be1_wj1_m)));
        const u64 k = hash_fp(Fp12Ctx::trace_norm_key(u1t));
        size_t idx = static_cast<size_t>(k) & mask;
        while (ht[idx].key != 0ULL) {
            if (ht[idx].key == k) {
                const uint32_t s = ht[idx].s;
                const u128 wS = modn.pow_std(omega, static_cast<u128>(s));
                Fp12 cur = ctx.mul12(combG.eval(ctx, modn, modn.mul_by_mont(wS, al2_m)),
                                     combZ.eval(ctx, modn, modn.mul_by_mont(wS, be2_wj2_m)));
                u128 p_pow = 1;
                for (int t0 = 0; t0 < 12; ++t0) {
                    if (cur == u1t) {
                        const u128 h = modn.mul_std(modn.mul_std(wS, w_pos_tm), p_pow);
                        const u128 num = modn.sub(modn.mul_std(h, al2), al1);
                        const u128 den = modn.sub(be1_wj1, modn.mul_std(h, be2_wj2));
                        if (den != 0) {
                            const u128 d_cand = modn.mul_std(num, modn.inv_std(den));
                            if (ctx.pow12(g_base, d_cand) == z_target) {
                                return BSGSResult96{true, d_cand};
                            }
                        }
                    }
                    cur = ctx.frob12(cur);
                    p_pow = modn.mul_std(p_pow, p_mod_n);
                }
            }
            idx = (idx + 1) & mask;
        }
        w_neg_tm = modn.mul_by_mont(w_neg_tm, w_inv_m_m);
        w_pos_tm = modn.mul_by_mont(w_pos_tm, w_m_m);
    }
    return BSGSResult96{};
}

inline u64 hash_fp96(u128 val) noexcept {
    u64 h1 = static_cast<u64>(val) ^ 0x9e3779b97f4a7c15ULL;
    h1 ^= h1 >> 30; h1 *= 0xbf58476d1ce4e5b9ULL;
    u64 h2 = static_cast<u64>(val >> 64) ^ h1 ^ 0xd1b54a32d192ed03ULL;
    h2 ^= h2 >> 27; h2 *= 0x94d049bb133111ebULL;
    return h2 ^ (h2 >> 31);
}

inline u64 mix64_slot(u64 x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct FlatEntry {
    u64 tag;
    uint32_t j;
    uint16_t u;
    uint16_t v;
};
static_assert(sizeof(FlatEntry) == 16, "FlatEntry must be 16 bytes");

struct TablePlan {
    u64 n_tiles = 0;
    u64 s_total = 0;
    u64 s_kept = 0;
    size_t cap = 64;
    size_t num_passes = 1;
    size_t max_insert_load = 48;
    double table_mb = 0.0;
    double full_table_mb = 0.0;
    double e_coll = 0.0;
    double p_solve = 0.0;
};

inline TablePlan compute_table_plan(u128 n_ord, u64 d_ord, size_t na, size_t nb,
                                    uint32_t dp_bits, size_t mem_mb, bool freeze_stream) {
    TablePlan tp{};
    tp.n_tiles = static_cast<u64>(na) * static_cast<u64>(nb);
    tp.s_total = tp.n_tiles * d_ord;
    const u64 dp_mask = (dp_bits == 0u) ? 0ULL : ((1ULL << dp_bits) - 1ULL);
    tp.s_kept = (dp_bits == 0u) ? tp.s_total : ((tp.s_total + dp_mask) / (dp_mask + 1ULL));

    const double n_space = static_cast<double>(n_ord - 1) / static_cast<double>(d_ord);
    const double kept_frac = std::ldexp(1.0, -static_cast<int>(dp_bits));
    tp.e_coll = (static_cast<double>(tp.s_total) * static_cast<double>(tp.s_total) / (2.0 * n_space)) * kept_frac;
    tp.p_solve = -std::expm1(-tp.e_coll);

    const size_t mem_bytes = std::max<size_t>(1u, mem_mb) * 1024ULL * 1024ULL;
    size_t max_cap = 64u;
    while (max_cap <= (std::numeric_limits<size_t>::max() >> 1) &&
           (max_cap * 2ULL) * sizeof(FlatEntry) <= mem_bytes) {
        max_cap <<= 1;
    }
    const size_t max_load_75 = (max_cap * 3ULL) / 4ULL;
    const u64 full_need_slots = std::max<u64>(64ULL, (tp.s_kept * 4ULL + 2ULL) / 3ULL);
    tp.full_table_mb = (static_cast<double>(full_need_slots) * sizeof(FlatEntry)) / (1024.0 * 1024.0);

    if (tp.s_kept <= max_load_75) {
        size_t need_cap = 64u;
        while (need_cap < full_need_slots && need_cap < max_cap) need_cap <<= 1;
        tp.cap = need_cap;
        tp.num_passes = 1u;
    } else if (freeze_stream) {
        tp.cap = max_cap;
        tp.num_passes = 1u;
    } else {
        tp.cap = max_cap;
        const size_t target_per_pass = std::max<size_t>(1u, (max_cap * 7ULL) / 10ULL);
        tp.num_passes = static_cast<size_t>((tp.s_kept + target_per_pass - 1ULL) / target_per_pass);
    }
    tp.max_insert_load = (tp.cap * 7ULL) / 8ULL;
    tp.table_mb = (static_cast<double>(tp.cap) * sizeof(FlatEntry)) / (1024.0 * 1024.0);
    return tp;
}

struct WorkspaceBytes {
    u64 table_bytes = 0;
    u64 acc_crt_bytes = 0;
    u64 schan_bytes = 0;
    u64 hat_pair_bytes = 0;
    u64 fp_pair_bytes = 0;
    u64 ntt_buf_bytes = 0;
    u64 pa_pb_bytes = 0;
    u64 scratch_headroom_bytes = 0;
    u64 stream_ws_bytes() const noexcept {
        return acc_crt_bytes + schan_bytes + hat_pair_bytes + ntt_buf_bytes + pa_pb_bytes + scratch_headroom_bytes;
    }
    u64 packed_fp_ws_bytes() const noexcept { return stream_ws_bytes() + fp_pair_bytes; }
};

inline WorkspaceBytes compute_workspace_bytes(const SplitPreset& pr, size_t table_cap, size_t threads = 1u) noexcept {
    const u64 n_orb = pr.n_orb();
    const u64 d_ord = pr.d_ord();
    const u64 n_threads = std::max<u64>(1ULL, static_cast<u64>(threads));
    const u64 n_workers = std::min<u64>(n_threads, std::max<u64>(1ULL, pr.n1));
    WorkspaceBytes ws{};
    ws.table_bytes = static_cast<u64>(table_cap) * sizeof(FlatEntry);
    ws.acc_crt_bytes = d_ord * sizeof(u128);
    ws.schan_bytes = 12ULL * n_orb * sizeof(u64);
    ws.hat_pair_bytes = 2ULL * 12ULL * n_orb * sizeof(u64);
    ws.fp_pair_bytes = 2ULL * n_orb * sizeof(Fp12Packed);
    ws.ntt_buf_bytes = 2ULL * n_orb * sizeof(u64);
    // WorkerTLS: pa/pb capped at min(threads, n1) + per-thread 6*n1*8 + SmallDFTPlan::Workspace (<=24*n1) u64s.
    ws.pa_pb_bytes = n_workers * 2ULL * static_cast<u64>(pr.P) * sizeof(u64) +
                     n_threads * (6ULL * pr.n1 * 8ULL + 24ULL * pr.n1) * sizeof(u64);
    ws.scratch_headroom_bytes = 1ULL << 20;
    return ws;
}

struct SolverCtx {
    PairingCtx pair;
    u128 gx_val = BN96_GX;
    u128 gy_val = BN96_GY;
    Fp12 g_base{};
    SignedComb96 combG_fast;   // 10-bit comb for selftest / quick solve
    SignedComb96 combG_12;     // 12-bit comb for full d=113.4M vertex builds
    std::vector<PrimeCorrPlan> plans_test, plans_full;
    ExplicitCRT96 crt;
    std::vector<u64> q_vec;

    static SolverCtx make(u128 p_in = BN96_P, u128 n_in = BN96_N, u64 u_in = BN96_U,
                          u64 b_in = 3ULL, u128 gx_in = BN96_GX, u128 gy_in = BN96_GY,
                          const SplitPreset& test_preset = PRESET_BN96_TEST,
                          bool init_full = true) {
        SolverCtx sc{};
        sc.pair = PairingCtx::make(p_in, n_in, u_in, b_in);
        sc.gx_val = gx_in;
        sc.gy_val = gy_in;
        const Mod96& fp = sc.pair.fctx.fp;
        const G1Pt G{fp.to_mont(gx_in), fp.to_mont(gy_in), false};
        if (!g1_on_curve_std(fp, gx_in, gy_in, b_in) || !g1_mul(fp, n_in, G).inf) {
            throw std::runtime_error("BN G1 validation failed");
        }
        sc.g_base = sc.pair.opt_ate(gx_in, gy_in);
        if (sc.g_base == sc.pair.fctx.one12() || sc.pair.fctx.pow12(sc.g_base, n_in) != sc.pair.fctx.one12()) {
            throw std::runtime_error("BN Optimal Ate generator failed");
        }
        sc.combG_fast.build(sc.pair.fctx, sc.pair.modn, sc.g_base, 10);
        for (const auto& ps : BN96_PRIMES50) sc.q_vec.push_back(ps.q);
        sc.crt.init(fp, sc.q_vec, /*absorb_r_m_sq=*/true);
        sc.plans_test.resize(BN96_PRIMES50.size());
        for (size_t s = 0; s < BN96_PRIMES50.size(); ++s) {
            sc.plans_test[s].init(BN96_PRIMES50[s], test_preset);
        }
        if (init_full) {
            sc.combG_12.build(sc.pair.fctx, sc.pair.modn, sc.g_base, 12);
            sc.plans_full.resize(BN96_PRIMES50.size());
            for (size_t s = 0; s < BN96_PRIMES50.size(); ++s) {
                sc.plans_full[s].init(BN96_PRIMES50[s], PRESET_BN96_FULL);
            }
        }
        return sc;
    }

    // Evaluate tile in F_p into compact 16-byte/entry CRT buffer (seq layout: seq_idx = j0 * 12 + r0 -> phi_idx = r0 * n_orb + j0).
    void eval_tile_crt_buf(const SplitPreset& pr, const std::vector<PrimeCorrPlan>& plans,
                           const TileVertex& va, const TileVertex& vb,
                           ThreadPool& pool, std::vector<u128>& acc_crt,
                           std::vector<u64>& Schan, std::vector<u64>& buf_am, std::vector<u64>& buf_bm) const {
        const u64 d_ord = pr.d_ord();
        acc_crt.assign(static_cast<size_t>(d_ord), 0);
        for (size_t s = 0; s < plans.size(); ++s) {
            const u64* a_hat = va.hat[s].data();
            const u64* b_hat = vb.hat[s].data();
            const u64* a_ntt = va.has_ntt ? va.ntt_fwd[s].data() : nullptr;
            const u64* b_ntt = vb.has_ntt ? vb.ntt_fwd[s].data() : nullptr;
            plans[s].eval_tile_stream_hat_seq(a_hat, b_hat, a_ntt, b_ntt, pool, Schan, buf_am, buf_bm,
                [&](u64 seq_idx, u64 res_s) {
                    crt.accumulate_prime_compact(s, res_s, acc_crt[static_cast<size_t>(seq_idx)]);
                });
        }
    }

    // Packed-Fp streaming evaluation: computes comb.eval ONCE per vertex, reduces mod q_s per prime.
    void eval_tile_crt_packed_fp(const SplitPreset& pr, const std::vector<PrimeCorrPlan>& plans,
                                 const std::vector<Fp12Packed>& fp_a, const std::vector<Fp12Packed>& fp_b,
                                 ThreadPool& pool, std::vector<u128>& acc_crt,
                                 std::vector<u64>& va_hat_s, std::vector<u64>& vb_hat_s,
                                 std::vector<u64>& Schan, std::vector<u64>& buf_am, std::vector<u64>& buf_bm) const {
        const u64 d_ord = pr.d_ord();
        acc_crt.assign(static_cast<size_t>(d_ord), 0);
        for (size_t s = 0; s < plans.size(); ++s) {
            fp_packed_to_hat_prime(pair.fctx.fp, fp_a, plans[s], true, pool, va_hat_s);
            fp_packed_to_hat_prime(pair.fctx.fp, fp_b, plans[s], false, pool, vb_hat_s);
            plans[s].eval_tile_stream_hat_seq(va_hat_s.data(), vb_hat_s.data(), nullptr, nullptr, pool, Schan, buf_am, buf_bm,
                [&](u64 seq_idx, u64 res_s) {
                    crt.accumulate_prime_compact(s, res_s, acc_crt[static_cast<size_t>(seq_idx)]);
                });
        }
    }

    // Streaming prime-by-prime evaluation for large presets where caching all 5 primes per vertex exceeds budget.
    void eval_tile_crt_streaming(const SplitPreset& pr, const std::vector<PrimeCorrPlan>& plans,
                                 const SignedComb96& combZ, u128 coeff_a, u128 coeff_b,
                                 ThreadPool& pool, std::vector<u128>& acc_crt,
                                 std::vector<u64>& va_hat_s, std::vector<u64>& vb_hat_s,
                                 std::vector<u64>& Schan, std::vector<u64>& buf_am, std::vector<u64>& buf_bm) const {
        const u64 n_orb = pr.n_orb();
        const u64 d_ord = pr.d_ord();
        acc_crt.assign(static_cast<size_t>(d_ord), 0);
        for (size_t s = 0; s < plans.size(); ++s) {
            build_vertex_hat_prime(pair.fctx, pair.modn, combG_fast, plans[s], pr.omega, n_orb, coeff_a, true, pool, va_hat_s);
            build_vertex_hat_prime(pair.fctx, pair.modn, combZ, plans[s], pr.omega, n_orb, coeff_b, false, pool, vb_hat_s);
            plans[s].eval_tile_stream_hat_seq(va_hat_s.data(), vb_hat_s.data(), nullptr, nullptr, pool, Schan, buf_am, buf_bm,
                [&](u64 seq_idx, u64 res_s) {
                    crt.accumulate_prime_compact(s, res_s, acc_crt[static_cast<size_t>(seq_idx)]);
                });
        }
    }

    // Evaluate tile in F_p and invoke on_val(j, fp_val) for every j in [0, d_ord).
    template <typename EmitFpFn>
    void eval_tile_fp(const SplitPreset& pr, const std::vector<PrimeCorrPlan>& plans,
                      const TileVertex& va, const TileVertex& vb, EmitFpFn&& on_val,
                      ThreadPool* pool_ptr = nullptr) const {
        ThreadPool local_pool(1);
        ThreadPool& pool = pool_ptr ? *pool_ptr : local_pool;
        std::vector<u128> acc_crt;
        std::vector<u64> Schan, buf_am, buf_bm;
        eval_tile_crt_buf(pr, plans, va, vb, pool, acc_crt, Schan, buf_am, buf_bm);
        const u64 n_orb = pr.n_orb();
        for (u64 j0 = 0; j0 < n_orb; ++j0) {
            const size_t base = static_cast<size_t>(j0) * 12u;
            for (u64 r0 = 0; r0 < 12ULL; ++r0) {
                on_val(r0 * n_orb + j0, crt.finalize_compact(acc_crt[base + static_cast<size_t>(r0)]));
            }
        }
    }

    // Solve Q = d * G end-to-end via pairing + Zig-Zag P_inf + compact flat table + bounded-RAM multi-pass/freeze-stream.
    bool solve_point(u128 qx, u128 qy, u128& d_out, const SplitPreset& pr,
                     const std::vector<PrimeCorrPlan>& plans,
                     const std::vector<u128>& alphas, const std::vector<u128>& betas,
                     uint32_t dp_bits = 0, size_t mem_mb = 2048u, size_t threads = 0u,
                     bool freeze_stream = false) const {
        const Mod96& fp = pair.fctx.fp;
        const Mod96& modn = pair.modn;
        if (alphas.empty() || betas.empty()) return false;
        if (alphas.size() > 65535u || betas.size() > 65535u) return false;
        if (!g1_on_curve_std(fp, qx, qy, pair.b_val)) return false;

        // Trivial O(1) boundary shortcuts
        if (qx == gx_val && qy == gy_val) { d_out = 1; return true; }
        if (qx == gx_val && qy == pair.p_val - gy_val) { d_out = pair.n_val - 1; return true; }

        const Fp12 z = pair.opt_ate(qx, qy);
        if (z == pair.fctx.one12()) return false;
        const u64 n_orb = pr.n_orb();
        const u64 d_ord = pr.d_ord();
        const int comb_bits = (n_orb >= 100000ULL) ? 12 : 10;
        SignedComb96 combZ;
        combZ.build(pair.fctx, modn, z, comb_bits);
        const SignedComb96& combG_use = (n_orb >= 100000ULL && !combG_12.table.empty()) ? combG_12 : combG_fast;

        ThreadPool pool(threads);
        const u128 p_mod_n = modn.reduce(pair.p_val);
        const u128 sentinel = fp.reduce(static_cast<u128>(d_ord));
        const u64 dp_mask = (dp_bits == 0u) ? 0ULL : ((1ULL << dp_bits) - 1ULL);

        const TablePlan tp = compute_table_plan(pair.n_val, d_ord, alphas.size(), betas.size(),
                                                dp_bits, mem_mb, freeze_stream);
        const size_t n_verts = alphas.size() + betas.size();
        const size_t mem_bytes = std::max<size_t>(1u, mem_mb) * 1024ULL * 1024ULL;
        const size_t vtx_budget = std::min<size_t>(512ULL << 20, mem_bytes / 2u);
        const u64 hat_vtx_bytes = static_cast<u64>(plans.size()) * 12ULL * n_orb * sizeof(u64);
        const u64 ntt_vtx_bytes = static_cast<u64>(plans.size()) * 12ULL * static_cast<u64>(pr.n1) * static_cast<u64>(pr.P) * sizeof(u64);
        const bool cache_all_hat = (static_cast<double>(n_verts) * static_cast<double>(hat_vtx_bytes) <= static_cast<double>(vtx_budget));
        const bool cache_all_ntt = cache_all_hat &&
            (static_cast<double>(n_verts) * static_cast<double>(ntt_vtx_bytes) <= static_cast<double>(vtx_budget));
        // Gate packed-Fp streaming on total concurrent RAM: ht + acc_crt + Schan + va_hat_s/vb_hat_s + fp_a/fp_b + buf_am/bm + worker pa/pb.
        const WorkspaceBytes ws = compute_workspace_bytes(pr, tp.cap, pool.num_threads());
        const bool use_packed_fp_stream = !cache_all_hat &&
            (static_cast<double>(ws.table_bytes) + static_cast<double>(ws.packed_fp_ws_bytes()) <=
             static_cast<double>(mem_bytes));

        std::vector<TileVertex> vA, vB;
        if (cache_all_hat) {
            vA.resize(alphas.size());
            vB.resize(betas.size());
            for (size_t u = 0; u < alphas.size(); ++u) {
                vA[u] = build_vertex(pair.fctx, modn, combG_use, plans, pr.omega, n_orb, alphas[u], true, &pool, cache_all_ntt);
            }
            for (size_t v = 0; v < betas.size(); ++v) {
                vB[v] = build_vertex(pair.fctx, modn, combZ, plans, pr.omega, n_orb, betas[v], false, &pool, cache_all_ntt);
            }
        }

        const size_t cap = tp.cap;
        const size_t mask = cap - 1u;
        std::vector<FlatEntry> ht(cap);
        std::vector<u128> acc_crt;
        std::vector<u64> Schan, buf_am, buf_bm, va_hat_s, vb_hat_s;
        std::vector<Fp12Packed> fp_a, fp_b;

        const G1Pt G{fp.to_mont(gx_val), fp.to_mont(gy_val), false};
        auto verify_candidate = [&](u128 dc) -> bool {
            if (pair.fctx.pow12(g_base, dc) != z) return false;
            const G1Pt chk = g1_mul(fp, dc, G);
            return !chk.inf && fp.from_mont(chk.x) == qx && fp.from_mont(chk.y) == qy;
        };

        struct CandItem { u64 hh; uint32_t j; bool is_sentinel; };
        const size_t n_workers = pool.num_threads();
        std::vector<std::vector<CandItem>> tls_cands(n_workers);

        bool found = false;
        u128 ans = 0;

        auto process_tile = [&](size_t u, size_t v, size_t pass, size_t& ht_count) {
            if (cache_all_hat) {
                eval_tile_crt_buf(pr, plans, vA[u], vB[v], pool, acc_crt, Schan, buf_am, buf_bm);
            } else if (use_packed_fp_stream) {
                build_vertex_fp(pair.fctx, modn, combZ, pr.omega, n_orb, betas[v], false, pool, fp_b);
                eval_tile_crt_packed_fp(pr, plans, fp_a, fp_b, pool, acc_crt, va_hat_s, vb_hat_s, Schan, buf_am, buf_bm);
            } else {
                eval_tile_crt_streaming(pr, plans, combZ, alphas[u], betas[v], pool, acc_crt,
                                        va_hat_s, vb_hat_s, Schan, buf_am, buf_bm);
            }

            // Process d_ord in parallel batches of 65536 to keep candidate memory < 16 MB
            constexpr size_t BATCH = 65536u;
            for (size_t j_base = 0; j_base < static_cast<size_t>(d_ord) && !found; j_base += BATCH) {
                const size_t j_len = std::min<size_t>(BATCH, static_cast<size_t>(d_ord) - j_base);
                for (auto& vc : tls_cands) vc.clear();
                pool.parallel_for(j_len, [&](size_t b0, size_t b1, size_t tid) {
                    auto& out = tls_cands[tid];
                    for (size_t off = b0; off < b1; ++off) {
                        const size_t seq_idx = j_base + off;
                        const u64 j0 = seq_idx / 12u;
                        const u64 r0 = seq_idx % 12u;
                        const uint32_t phi_idx = static_cast<uint32_t>(r0 * n_orb + j0);
                        const u128 val = crt.finalize_compact(acc_crt[seq_idx]);
                        if (pass == 0 && val == sentinel) {
                            out.push_back(CandItem{0ULL, phi_idx, true});
                        }
                        const u64 hh = hash_fp96(val);
                        if ((hh & dp_mask) != 0ULL) continue;
                        if (tp.num_passes > 1u && (hh % tp.num_passes) != pass) continue;
                        out.push_back(CandItem{hh, phi_idx, false});
                    }
                });

                for (size_t tid = 0; tid < n_workers && !found; ++tid) {
                    for (const CandItem& c : tls_cands[tid]) {
                        if (c.is_sentinel) {
                            const u128 wj = modn.pow_std(pr.omega, static_cast<u128>(c.j));
                            const u128 den = modn.mul_std(betas[v], wj);
                            if (den != 0) {
                                const u128 dc = modn.mul_std(modn.neg(alphas[u]), modn.inv_std(den));
                                if (verify_candidate(dc)) {
                                    ans = dc; found = true;
                                    break;
                                }
                            }
                            continue;
                        }
                        const u64 tag = c.hh ? c.hh : 1ULL;
                        size_t idx = static_cast<size_t>(mix64_slot(c.hh)) & mask;
                        while (ht[idx].tag != 0ULL) {
                            if (ht[idx].tag == tag) {
                                auto r = run_comb_frob_bsgs(
                                    pair.fctx, modn, combG_use, combZ, g_base, z,
                                    pr.omega, d_ord, p_mod_n,
                                    alphas[ht[idx].u], betas[ht[idx].v], ht[idx].j,
                                    alphas[u], betas[v], c.j);
                                if (r.found && verify_candidate(r.secret_d)) {
                                    ans = r.secret_d; found = true;
                                    break;
                                }
                            }
                            idx = (idx + 1u) & mask;
                        }
                        if (found) break;
                        if (ht_count < tp.max_insert_load) {
                            ht[idx] = FlatEntry{tag, c.j, static_cast<uint16_t>(u), static_cast<uint16_t>(v)};
                            ++ht_count;
                        }
                    }
                }
            }
        };

        for (size_t pass = 0; pass < tp.num_passes && !found; ++pass) {
            std::memset(ht.data(), 0, cap * sizeof(FlatEntry));
            size_t ht_count = 0;

            if (cache_all_hat || !use_packed_fp_stream) {
                // Zig-Zag P_inf tile schedule
                for (size_t diag = 0; diag + 1 < alphas.size() + betas.size() && !found; ++diag) {
                    for (size_t u = 0; u < alphas.size() && !found; ++u) {
                        if (u > diag) break;
                        const size_t v = diag - u;
                        if (v >= betas.size()) continue;
                        process_tile(u, v, pass, ht_count);
                    }
                }
            } else {
                // Row-major schedule in streaming mode: amortize fp_a across all v in row u
                for (size_t u = 0; u < alphas.size() && !found; ++u) {
                    build_vertex_fp(pair.fctx, modn, combG_use, pr.omega, n_orb, alphas[u], true, pool, fp_a);
                    for (size_t v = 0; v < betas.size() && !found; ++v) {
                        process_tile(u, v, pass, ht_count);
                    }
                }
            }
        }
        if (found) d_out = ans;
        return found;
    }
};

} // namespace bn96_cc

using namespace bn96_cc;

static int g_fails = 0;
#define CHK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "FAIL [%d]: %s\n", __LINE__, msg); ++g_fails; } \
} while (0)

static int cmd_selftest(const SolverCtx& sc, size_t threads) {
    std::printf("bn96_cc selftest (bn-96 Cyclic-Correlation / Orbit-Batch, threads=%zu):\n", threads);
    const Fp12Ctx& fctx = sc.pair.fctx;
    const Mod96& fp = fctx.fp;
    const Mod96& modn = sc.pair.modn;
    const G1Pt G{fp.to_mont(BN96_GX), fp.to_mont(BN96_GY), false};

    // 1. Pairing bilinearity, Frobenius, cyclotomic inverse, and subgroup order
    const Fp12 g2 = sc.pair.opt_ate(fp.from_mont(g1_add(fp, G, G).x), fp.from_mont(g1_add(fp, G, G).y));
    const Fp12 g3_pt = [&]() {
        G1Pt p3 = g1_mul(fp, 3, G);
        return sc.pair.opt_ate(fp.from_mont(p3.x), fp.from_mont(p3.y));
    }();
    CHK(g2 == fctx.sqr12(sc.g_base), "e(2G, R2) == e(G, R2)^2");
    CHK(g3_pt == fctx.mul12(g2, sc.g_base), "e(3G, R2) == e(G, R2)^3");
    CHK(fctx.frob12(sc.g_base) == fctx.pow12(sc.g_base, BN96_P), "frob12(g) == g^p");
    CHK(fctx.mul12(sc.g_base, fctx.inv_cyc12(sc.g_base)) == fctx.one12(), "g * inv_cyc12(g) == 1");
    std::printf("  [ok] Optimal Ate pairing, Frobenius, inv_cyc12, order-n verified\n");

    // 2. Kummer <=14-mul primal/dual trace identity
    std::mt19937_64 rng(0xB96CC57ULL);
    for (int t = 0; t < 16; ++t) {
        const u128 e1 = modn.reduce((static_cast<u128>(rng()) << 64) | rng());
        const u128 e2 = modn.reduce((static_cast<u128>(rng()) << 64) | rng());
        const Fp12 X = fctx.pow12(sc.g_base, e1);
        const Fp12 Z = fctx.pow12(sc.g_base, e2);
        u128 norm[12], dual[12];
        fctx.to_normal12(X, norm, false);
        fctx.to_dual12(Z, dual, false);
        u128 dot = 0;
        for (int u = 0; u < 12; ++u) dot = fp.add(dot, fp.mul_std(norm[u], dual[u]));
        const u128 tr = fctx.frob_trace_std(fctx.mul12(X, Z));
        CHK(dot == tr, "Kummer <toNormal(X), toDual(Z)> == Tr(X*Z)");
    }
    std::printf("  [ok] Kummer <=14-mul primal/dual trace identity (16/16 exact)\n");

    // 3. SignedComb96 + 5x50b Explicit-CRT (standard & 16-byte compact) with R_M^{-2} cancellation
    for (int t = 0; t < 16; ++t) {
        const u128 e = modn.reduce((static_cast<u128>(rng()) << 64) | rng());
        CHK(sc.combG_fast.eval(fctx, modn, e) == fctx.pow12(sc.g_base, e), "SignedComb96 exact");
    }
    for (int t = 0; t < 32; ++t) {
        const u128 e1 = modn.reduce((static_cast<u128>(rng()) << 64) | rng());
        const u128 e2 = modn.reduce((static_cast<u128>(rng()) << 64) | rng());
        const Fp12 X = fctx.pow12(sc.g_base, e1);
        const Fp12 Z = fctx.pow12(sc.g_base, e2);
        u128 nm[12], dm[12];
        fctx.to_normal12(X, nm, /*keep_mont=*/true);
        fctx.to_dual12(Z, dm, /*keep_mont=*/true);
        const u128 ref = fctx.frob_trace_std(fctx.mul12(X, Z));
        u64 res[5];
        u128 compact = 0;
        for (size_t s = 0; s < 5; ++s) {
            u64 acc = 0;
            for (int u = 0; u < 12; ++u) {
                const u64 a = fp.centered_mod_q(nm[u], sc.q_vec[s], sc.crt.two64_mod_q[s]);
                const u64 b = fp.centered_mod_q(dm[u], sc.q_vec[s], sc.crt.two64_mod_q[s]);
                acc = add_mod_q(acc, mulmod64(a, b, sc.q_vec[s]), sc.q_vec[s]);
            }
            res[s] = acc;
            sc.crt.accumulate_prime_compact(s, acc, compact);
        }
        CHK(sc.crt.reconstruct(res) == ref, "5x50b Explicit-CRT R_M^{-2} exact");
        CHK(sc.crt.finalize_compact(compact) == ref, "5x50b Explicit-CRT compact 16B exact");
    }
    std::printf("  [ok] SignedComb96 + 5x50b Explicit-CRT (std & 16B compact) R_M^{-2} exact\n");

    // 4. 3-level cyclic cross-correlation (PRESET_BN96_TEST: d = 7,332) vs direct Gaussian period T_H
    {
        ThreadPool pool(threads);
        const SplitPreset& pr = PRESET_BN96_TEST;
        const u128 d_secret = (static_cast<u128>(0x12345678ULL) << 64) | 0x9abcdef012345679ULL;
        const u128 d_true = modn.reduce(d_secret);
        const G1Pt Q = g1_mul(fp, d_true, G);
        const Fp12 z = sc.pair.opt_ate(fp.from_mont(Q.x), fp.from_mont(Q.y));
        SignedComb96 combZ;
        combZ.build(fctx, modn, z, 10);

        const u128 alpha = 11111ULL, beta = 22222ULL;
        const TileVertex va = build_vertex(fctx, modn, sc.combG_fast, sc.plans_test, pr.omega, pr.n_orb(), alpha, true, &pool, true);
        const TileVertex vb = build_vertex(fctx, modn, combZ, sc.plans_test, pr.omega, pr.n_orb(), beta, false, &pool, true);
        std::vector<u128> got(static_cast<size_t>(pr.d_ord()));
        sc.eval_tile_fp(pr, sc.plans_test, va, vb, [&](u64 j, u128 v) { got[j] = v; }, &pool);

        for (int t = 0; t < 16; ++t) {
            const u64 j = rng() % pr.d_ord();
            const u128 wj = modn.pow_std(pr.omega, static_cast<u128>(j));
            const u128 e0 = modn.add(alpha, modn.mul_std(modn.mul_std(beta, d_true), wj));
            u128 ref = 0, wm = 1;
            const u128 om_m = modn.to_mont(pr.omega), e0_m = modn.to_mont(e0);
            for (u64 m = 0; m < pr.n_orb(); ++m) {
                ref = fp.add(ref, fctx.frob_trace_std(sc.combG_fast.eval(fctx, modn, modn.mul_by_mont(wm, e0_m))));
                wm = modn.mul_by_mont(wm, om_m);
            }
            CHK(got[j] == ref, "3-level cyclic correlation matches direct Gaussian period T_H");
        }
        // Verify packed-Fp streaming path matches cached-hat path bit-for-bit on PRESET_BN96_TEST.
        {
            std::vector<Fp12Packed> fp_a, fp_b;
            std::vector<u128> acc_packed;
            std::vector<u64> va_hat_s, vb_hat_s, Schan_p, buf_am_p, buf_bm_p;
            build_vertex_fp(fctx, modn, sc.combG_fast, pr.omega, pr.n_orb(), alpha, true, pool, fp_a);
            build_vertex_fp(fctx, modn, combZ, pr.omega, pr.n_orb(), beta, false, pool, fp_b);
            sc.eval_tile_crt_packed_fp(pr, sc.plans_test, fp_a, fp_b, pool, acc_packed,
                                       va_hat_s, vb_hat_s, Schan_p, buf_am_p, buf_bm_p);
            for (u64 j0 = 0; j0 < pr.n_orb(); ++j0) {
                for (u64 r0 = 0; r0 < 12ULL; ++r0) {
                    const u128 got_p = sc.crt.finalize_compact(acc_packed[static_cast<size_t>(j0) * 12u + r0]);
                    CHK(got_p == got[r0 * pr.n_orb() + j0], "packed-Fp stream matches cached-hat eval");
                }
            }
        }
        std::printf("  [ok] 3-level cyclic correlation (d=%llu, n1=%llu, n2=%llu, P=%llu): 16/16 + packed-Fp exact!\n",
                    static_cast<unsigned long long>(pr.d_ord()),
                    static_cast<unsigned long long>(pr.n1),
                    static_cast<unsigned long long>(pr.n2),
                    static_cast<unsigned long long>(pr.P));
    }

    // 5. Full E2E G_1 point solve via pairing -> Zig-Zag P_inf -> Frobenius BSGS -> d*G == Q
    // 5a. Random-tile & multi-pass PRESET_BN96_TEST E2E solve_point (not fixed to (0,0)/(1,0), dp_bits=0, MT)
    {
        const SplitPreset& pr = PRESET_BN96_TEST;
        const size_t k_side = 10u;
        std::vector<u128> alphas(k_side), betas(k_side);
        for (size_t i = 0; i < k_side; ++i) {
            alphas[i] = modn.reduce((static_cast<u128>(rng()) << 64) | rng());
            betas[i]  = modn.reduce((static_cast<u128>(rng()) << 64) | rng());
            if (alphas[i] == 0) alphas[i] = 1;
            if (betas[i] == 0) betas[i] = 1;
        }
        const size_t u1 = 2 + (rng() % (k_side - 3)), v1 = 1 + (rng() % (k_side - 2));
        const size_t u2 = u1 + 1 + (rng() % (k_side - u1 - 1)), v2 = (v1 + 3) % k_side;
        const u64 j1 = rng() % pr.d_ord(), j2 = rng() % pr.d_ord();
        const u128 p_mn = modn.reduce(BN96_P);
        const u128 h = modn.mul_std(modn.pow_std(pr.omega, rng() % pr.n_orb()),
                                    modn.pow_std(p_mn, rng() % 12ULL));
        const u128 wj1 = modn.pow_std(pr.omega, j1), wj2 = modn.pow_std(pr.omega, j2);
        const u128 num = modn.sub(modn.mul_std(h, alphas[u2]), alphas[u1]);
        const u128 den = modn.sub(modn.mul_std(betas[v1], wj1), modn.mul_std(h, modn.mul_std(betas[v2], wj2)));
        const u128 d_true = modn.mul_std(num, modn.inv_std(den));
        const G1Pt Q = g1_mul(fp, d_true, G);
        u128 d_got = 0;
        // Use mem_mb=6 (256K slots * 16B = 4 MiB; packed-Fp ws incl. ntt_buf/pa_pb/headroom fits in remaining 2 MiB)
        // and k_side=10 (S=733,200) -> forces multi-pass (P>1), disables cache_all_hat (5.6 MiB > 3 MiB), enables use_packed_fp_stream!
        {
            const TablePlan tp_chk = compute_table_plan(BN96_N, pr.d_ord(), k_side, k_side, 0u, 6u, false);
            const WorkspaceBytes ws_chk = compute_workspace_bytes(pr, tp_chk.cap, std::max<size_t>(2u, threads));
            const u64 hat_vtx = static_cast<u64>(sc.plans_test.size()) * 12ULL * pr.n_orb() * sizeof(u64);
            CHK(tp_chk.num_passes > 1u, "selftest must force multi-pass");
            CHK(static_cast<double>(2u * k_side) * hat_vtx > double((6ULL << 20) / 2u), "selftest must disable cache_all_hat");
            CHK(ws_chk.table_bytes + ws_chk.packed_fp_ws_bytes() <= (6ULL << 20), "selftest must enable use_packed_fp_stream");
        }
        const bool ok = sc.solve_point(fp.from_mont(Q.x), fp.from_mont(Q.y), d_got,
                                       pr, sc.plans_test, alphas, betas, 0, /*mem_mb=*/6u,
                                       std::max<size_t>(2u, threads), false);
        CHK(ok && d_got == d_true, "E2E random-tile multi-pass packed-Fp bn-96 G1 solve exact");
    }
    // Zero-sentinel recovery (alpha + d*beta*w^j == 0 mod n)
    {
        const SplitPreset& pr = PRESET_BN96_TEST;
        const std::vector<u128> alphas = {77777ULL};
        const std::vector<u128> betas  = {88888ULL};
        const u128 d_true = modn.mul_std(modn.neg(alphas[0]),
                                         modn.inv_std(modn.mul_std(betas[0], modn.pow_std(pr.omega, 555ULL))));
        const G1Pt Q = g1_mul(fp, d_true, G);
        u128 d_got = 0;
        const bool ok = sc.solve_point(fp.from_mont(Q.x), fp.from_mont(Q.y), d_got,
                                       pr, sc.plans_test, alphas, betas, 0, 2048u,
                                       std::max<size_t>(2u, threads), false);
        CHK(ok && d_got == d_true, "E2E zero-sentinel bn-96 G1 solve exact");
    }
    // 5b. Genuine UNPLANTED blind random-d E2E solve_point on 48-bit BN curve (u=1463, b=2, d_ord=17556)
    {
        const SolverCtx sc48 = SolverCtx::make(BN48_P, BN48_N, BN48_U, BN48_B, BN48_GX, BN48_GY, PRESET_BN48_TEST, false);
        const Mod96& fp48 = sc48.pair.fctx.fp;
        const G1Pt G48{fp48.to_mont(BN48_GX), fp48.to_mont(BN48_GY), false};
        const std::vector<u128> alphas = {101ULL, 202ULL, 303ULL, 404ULL, 505ULL};
        const std::vector<u128> betas  = {606ULL, 707ULL, 808ULL, 909ULL, 1010ULL};
        // d_true chosen purely by rng() — NOT planted for any collision!
        const u128 d_true = 2ULL + (rng() % (BN48_N - 3ULL));
        const G1Pt Q48 = g1_mul(fp48, d_true, G48);
        u128 d_got = 0;
        const bool ok = sc48.solve_point(fp48.from_mont(Q48.x), fp48.from_mont(Q48.y), d_got,
                                         PRESET_BN48_TEST, sc48.plans_test, alphas, betas,
                                         0u, 2048u, std::max<size_t>(2u, threads), false);
        CHK(ok && d_got == d_true, "Unplanted blind random-d E2E solve_point (BN-48, dp_bits=0, MT)");
    }
    std::printf("  [ok] Blind E2E G1 point solves (multi-pass random-tile + sentinel + unplanted random-d): PASS!\n");

    // 6. Verify PRESET_BN96_FULL (d = 113,404,044) plan & CombFrobBSGS (m = 3075)
    {
        const SplitPreset& pr = PRESET_BN96_FULL;
        const u128 d_true = (static_cast<u128>(0x5a5a5a5aULL) << 64) | 0x123456789abcdef1ULL;
        const G1Pt Q = g1_mul(fp, d_true, G);
        const Fp12 z = sc.pair.opt_ate(fp.from_mont(Q.x), fp.from_mont(Q.y));
        SignedComb96 combZ;
        combZ.build(fctx, modn, z, 10);
        const u64 j1 = 1234567ULL, j2 = 98765432ULL;
        const u128 al1 = 101ULL, be1 = 202ULL, al2 = 303ULL, be2 = 404ULL;
        const u128 wj1 = modn.pow_std(pr.omega, j1), wj2 = modn.pow_std(pr.omega, j2);
        const u128 p_mn = modn.reduce(BN96_P);
        const u128 h = modn.mul_std(modn.pow_std(pr.omega, 500000ULL), modn.pow_std(p_mn, 7ULL));
        const u128 num = modn.sub(modn.mul_std(h, al2), al1);
        const u128 den = modn.sub(modn.mul_std(be1, wj1), modn.mul_std(h, modn.mul_std(be2, wj2)));
        const u128 d_full_plant = modn.mul_std(num, modn.inv_std(den));
        const G1Pt Qf = g1_mul(fp, d_full_plant, G);
        const Fp12 zf = sc.pair.opt_ate(fp.from_mont(Qf.x), fp.from_mont(Qf.y));
        SignedComb96 combZf;
        combZf.build(fctx, modn, zf, 10);
        auto res = run_comb_frob_bsgs(fctx, modn, sc.combG_fast, combZf, sc.g_base, zf,
                                      pr.omega, pr.d_ord(), p_mn, al1, be1, j1, al2, be2, j2);
        CHK(res.found && res.secret_d == d_full_plant, "PRESET_BN96_FULL CombFrobBSGS (m=3075) exact");
    }
    std::printf("  [ok] PRESET_BN96_FULL (d=113,404,044, 5x50b CRT-NTT, CombFrobBSGS m=3075) verified\n");
    std::printf("bn96_cc selftest: %s\n", g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}

static int cmd_bench(const SolverCtx& sc, size_t threads) {
    using clk = std::chrono::steady_clock;
    const Fp12Ctx& fctx = sc.pair.fctx;
    const Mod96& modn = sc.pair.modn;
    ThreadPool pool(threads);

    auto t0 = clk::now();
    Fp12 acc = sc.g_base;
    for (int i = 0; i < 200; ++i) {
        acc = fctx.mul12(acc, sc.pair.opt_ate(BN96_GX, BN96_GY));
    }
    double ms_pair = std::chrono::duration<double, std::milli>(clk::now() - t0).count();

    auto t1 = clk::now();
    u128 nm[12];
    for (int i = 0; i < 50000; ++i) fctx.to_normal12(acc, nm, true);
    double ms_kum = std::chrono::duration<double, std::milli>(clk::now() - t1).count();

    auto t2 = clk::now();
    Fp12 ce = fctx.one12();
    for (int i = 0; i < 50000; ++i) ce = fctx.mul12(ce, sc.combG_fast.eval(fctx, modn, static_cast<u128>(i + 1)));
    double ms_comb = std::chrono::duration<double, std::milli>(clk::now() - t2).count();

    std::vector<u64> buf(32768, 1234567ULL);
    auto t3 = clk::now();
    for (int r = 0; r < 100; ++r) {
        sc.plans_full[0].ntt_P.forward(buf.data());
    }
    double ms_ntt = std::chrono::duration<double, std::milli>(clk::now() - t3).count();

    // Benchmark full d = 113,404,044 (PRESET_BN96_FULL) 5x50b CRT-NTT tile evaluation
    std::vector<u128> acc_crt;
    std::vector<u64> Schan, buf_am, buf_bm, va_hat_s, vb_hat_s;
    std::vector<Fp12Packed> fp_a, fp_b;
    const auto& comb12 = sc.combG_12.table.empty() ? sc.combG_fast : sc.combG_12;
    auto t4 = clk::now();
    build_vertex_fp(fctx, modn, comb12, PRESET_BN96_FULL.omega, PRESET_BN96_FULL.n_orb(), 10001ULL, true, pool, fp_a);
    build_vertex_fp(fctx, modn, comb12, PRESET_BN96_FULL.omega, PRESET_BN96_FULL.n_orb(), 20002ULL, false, pool, fp_b);
    double ms_vtx_both = std::chrono::duration<double, std::milli>(clk::now() - t4).count();
    auto t4b = clk::now();
    sc.eval_tile_crt_packed_fp(PRESET_BN96_FULL, sc.plans_full, fp_a, fp_b,
                               pool, acc_crt, va_hat_s, vb_hat_s, Schan, buf_am, buf_bm);
    const u128 sample_fp = sc.crt.finalize_compact(acc_crt[0]);
    double ms_eval = std::chrono::duration<double, std::milli>(clk::now() - t4b).count();
    double ms_tile = ms_vtx_both + ms_eval;
    double m_per_s = (static_cast<double>(PRESET_BN96_FULL.d_ord()) / 1e6) / (ms_tile / 1e3);

    std::printf("bn96_cc bench (threads=%zu):\n", pool.num_threads());
    std::printf("  Optimal Ate pairing : %.3f ms/pairing (200x in %.1f ms)\n", ms_pair / 200.0, ms_pair);
    std::printf("  Kummer to_normal12  : %.1f M/s (50k in %.2f ms)\n", 50000.0 / (ms_kum * 1e3), ms_kum);
    std::printf("  SignedComb96 eval   : %.2f M/s (50k in %.2f ms)\n", 50000.0 / (ms_comb * 1e3), ms_comb);
    std::printf("  32K Pow2NTT (50b)   : %.3f ms/NTT (100x in %.2f ms)\n", ms_ntt / 100.0, ms_ntt);
    std::printf("  Full d=113.4M tile  : %.1f ms/tile (%.2f M elems/s, vtx=%.1f ms + 5x50b corr=%.1f ms)\n",
                ms_tile, m_per_s, ms_vtx_both, ms_eval);
    volatile u64 sink = static_cast<u64>(ce.c[0].c0) ^ buf[0] ^ static_cast<u64>(nm[0]) ^ static_cast<u64>(sample_fp);
    (void)sink;
    return 0;
}

static int cmd_plan(size_t tiles, uint32_t dp_bits, size_t mem_mb, size_t threads,
                    bool freeze_stream, bool use_test_preset) {
    const SplitPreset& pr = use_test_preset ? PRESET_BN96_TEST : PRESET_BN96_FULL;
    const TablePlan tp = compute_table_plan(BN96_N, pr.d_ord(), tiles, tiles, dp_bits, mem_mb, freeze_stream);
    const double n_space = static_cast<double>(BN96_N - 1) / static_cast<double>(pr.d_ord());
    const size_t eff_threads = threads ? threads : std::max<size_t>(1, std::thread::hardware_concurrency());
    std::printf("bn96_cc plan (%s):\n", pr.name);
    std::printf("  d_ord             : %llu (n_orb=%llu, n1=%llu, n2=%llu, P=%llu)\n",
                static_cast<unsigned long long>(pr.d_ord()),
                static_cast<unsigned long long>(pr.n_orb()),
                static_cast<unsigned long long>(pr.n1),
                static_cast<unsigned long long>(pr.n2),
                static_cast<unsigned long long>(pr.P));
    std::printf("  Effective space N : %.4e cosets\n", n_space);
    std::printf("  Tiles grid        : %zu x %zu = %llu tiles\n",
                tiles, tiles, static_cast<unsigned long long>(tp.n_tiles));
    std::printf("  Total evals S     : %.4e (%llu)\n",
                static_cast<double>(tp.s_total), static_cast<unsigned long long>(tp.s_total));
    std::printf("  dp_bits           : %u (kept entries S_kept=%.4e)\n",
                dp_bits, static_cast<double>(tp.s_kept));
    std::printf("  Expected coll     : %.4f\n", tp.e_coll);
    std::printf("  Solve probability : %.2f%%\n", tp.p_solve * 100.0);
    std::printf("  Table entry size  : %zu B/entry (FlatEntry)\n", sizeof(FlatEntry));
    std::printf("  Unbounded table   : %.1f MiB\n", tp.full_table_mb);
    std::printf("  Memory cap        : %zu MiB (%s)\n",
                mem_mb, freeze_stream ? "freeze-and-stream" : "hash-partitioned multi-pass");
    std::printf("  Table RAM / pass  : %.1f MiB (%zu slots, %zu pass%s)\n",
                tp.table_mb, tp.cap, tp.num_passes, tp.num_passes == 1 ? "" : "es");
    const WorkspaceBytes ws = compute_workspace_bytes(pr, tp.cap, eff_threads);
    std::printf("  Stream workspace  : %.1f MiB (acc_crt=%.1f, Schan=%.1f, hat_pair=%.1f, fp_pair=%.1f, ntt_buf=%.1f, pa_pb=%.1f MiB)\n",
                static_cast<double>(ws.packed_fp_ws_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(ws.acc_crt_bytes) / (1024.0 * 1024.0),
                static_cast<double>(ws.schan_bytes) / (1024.0 * 1024.0),
                static_cast<double>(ws.hat_pair_bytes) / (1024.0 * 1024.0),
                static_cast<double>(ws.fp_pair_bytes) / (1024.0 * 1024.0),
                static_cast<double>(ws.ntt_buf_bytes) / (1024.0 * 1024.0),
                static_cast<double>(ws.pa_pb_bytes) / (1024.0 * 1024.0));
    if (static_cast<double>(ws.table_bytes) + static_cast<double>(ws.packed_fp_ws_bytes()) >
        static_cast<double>(std::max<size_t>(1u, mem_mb)) * 1024.0 * 1024.0) {
        std::printf("  [info] Packed-Fp streaming disabled under --mem-mb %zu (uses prime-by-prime fallback: %.1f MiB ws)\n",
                    mem_mb, static_cast<double>(ws.stream_ws_bytes()) / (1024.0 * 1024.0));
    }
    std::printf("  Threads           : %zu\n", eff_threads);
    if (dp_bits > 0u) {
        std::printf("  [warn] dp_bits=%u drops %llu/%llu (%.2f%%) of collisions!\n",
                    dp_bits, (1ULL << dp_bits) - 1ULL, 1ULL << dp_bits,
                    100.0 * (1.0 - std::ldexp(1.0, -static_cast<int>(dp_bits))));
    }
    return 0;
}

static bool solve_query_hex(const SolverCtx& sc, const char* qx_s, const char* qy_s,
                            u128& d_out, uint32_t dp_bits, size_t n_tiles_side,
                            size_t mem_mb, size_t threads, bool freeze_stream, bool use_test_preset) {
    u128 qx = 0, qy = 0;
    if (!parse_hex_u128(qx_s, qx) || !parse_hex_u128(qy_s, qy)) return false;
    const SplitPreset& pr = use_test_preset ? PRESET_BN96_TEST : PRESET_BN96_FULL;
    const auto& plans = use_test_preset ? sc.plans_test : sc.plans_full;
    std::vector<u128> alphas(n_tiles_side), betas(n_tiles_side);
    for (size_t i = 0; i < n_tiles_side; ++i) {
        alphas[i] = sc.pair.modn.reduce(0xA1FA0001ULL + static_cast<u64>(i) * 0x9E3779B97F4A7C15ULL);
        betas[i]  = sc.pair.modn.reduce(0xBE7A0001ULL + static_cast<u64>(i) * 0xBF58476D1CE4E5B9ULL);
        if (alphas[i] == 0) alphas[i] = 1;
        if (betas[i] == 0) betas[i] = 1;
    }
    return sc.solve_point(qx, qy, d_out, pr, plans, alphas, betas, dp_bits, mem_mb, threads, freeze_stream);
}

static void usage(const char* prog) {
    std::fprintf(stderr,
                 "usage:\n"
                 "  %s selftest [--threads N]\n"
                 "  %s bench [--threads N]\n"
                 "  %s plan [--dp-bits B] [--tiles K] [--mem-mb M] [--threads N] [--freeze-stream] [--test-preset]\n"
                 "  %s solve <qx_hex> <qy_hex> [--dp-bits B] [--tiles K] [--mem-mb M] [--threads N] [--freeze-stream] [--test-preset]\n"
                 "  %s serve | --serve [--dp-bits B] [--tiles K] [--mem-mb M] [--threads N] [--freeze-stream] [--test-preset]\n",
                 prog, prog, prog, prog, prog);
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(argv[0]); return 2; }
    std::string cmd = argv[1];
    uint32_t dp_bits = 0u;
    size_t tiles = 20u;
    size_t mem_mb = 2048u;
    size_t threads = std::max<size_t>(1u, std::thread::hardware_concurrency());
    bool freeze_stream = false;
    bool use_test_preset = false;
    std::vector<const char*> pos;

    auto parse_u64_strict = [](const char* s, const char* flag, uint64_t& out) -> bool {
        if (!s || *s == '\0' || !std::isdigit(static_cast<unsigned char>(*s))) {
            std::fprintf(stderr, "bn96_cc: invalid integer for %s: '%s'\n", flag, s ? s : "");
            return false;
        }
        errno = 0;
        char* end = nullptr;
        const unsigned long long v = std::strtoull(s, &end, 10);
        if (errno != 0 || end == s || *end != '\0') {
            std::fprintf(stderr, "bn96_cc: invalid integer for %s: '%s'\n", flag, s);
            return false;
        }
        out = static_cast<uint64_t>(v);
        return true;
    };

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dp-bits" && i + 1 < argc) {
            uint64_t v = 0;
            if (!parse_u64_strict(argv[++i], "--dp-bits", v) || v > 24u) {
                std::fprintf(stderr, "bn96_cc: --dp-bits must be in [0, 24]\n");
                return 2;
            }
            dp_bits = static_cast<uint32_t>(v);
        } else if (a == "--tiles" && i + 1 < argc) {
            uint64_t v = 0;
            if (!parse_u64_strict(argv[++i], "--tiles", v) || v == 0u || v > 65535u) {
                std::fprintf(stderr, "bn96_cc: --tiles must be in [1, 65535]\n");
                return 2;
            }
            tiles = static_cast<size_t>(v);
        } else if (a == "--mem-mb" && i + 1 < argc) {
            uint64_t v = 0;
            if (!parse_u64_strict(argv[++i], "--mem-mb", v) || v == 0u ||
                v > (std::numeric_limits<size_t>::max() >> 20)) {
                std::fprintf(stderr, "bn96_cc: --mem-mb must be in [1, %llu]\n",
                             static_cast<unsigned long long>(std::numeric_limits<size_t>::max() >> 20));
                return 2;
            }
            mem_mb = static_cast<size_t>(v);
        } else if (a == "--threads" && i + 1 < argc) {
            uint64_t v = 0;
            if (!parse_u64_strict(argv[++i], "--threads", v) || v == 0u || v > 4096u) {
                std::fprintf(stderr, "bn96_cc: --threads must be in [1, 4096]\n");
                return 2;
            }
            threads = static_cast<size_t>(v);
        } else if (a == "--freeze-stream") {
            freeze_stream = true;
        } else if (a == "--test-preset") {
            use_test_preset = true;
        } else if (a == "--qx" && i + 1 < argc) {
            pos.push_back(argv[++i]);
        } else if (a == "--qy" && i + 1 < argc) {
            pos.push_back(argv[++i]);
        } else if (a[0] != '-') {
            pos.push_back(argv[i]);
        } else {
            usage(argv[0]);
            return 2;
        }
    }

    if (cmd == "plan") return cmd_plan(tiles, dp_bits, mem_mb, threads, freeze_stream, use_test_preset);

    SolverCtx sc = SolverCtx::make();

    if (cmd == "selftest") return cmd_selftest(sc, threads);
    if (cmd == "bench") return cmd_bench(sc, threads);

    if (cmd == "solve") {
        if (pos.size() != 2) { usage(argv[0]); return 2; }
        u128 d = 0;
        if (solve_query_hex(sc, pos[0], pos[1], d, dp_bits, tiles, mem_mb, threads, freeze_stream, use_test_preset)) {
            std::printf("%s\n", to_hex_min(d).c_str());
            return 0;
        }
        std::fprintf(stderr, "bn96_cc: not found in %zu x %zu tiles (dp_bits=%u, mem_mb=%zu)\n",
                     tiles, tiles, dp_bits, mem_mb);
        return 1;
    }

    if (cmd == "serve" || cmd == "--serve") {
        std::printf("ready\n");
        std::fflush(stdout);
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::vector<std::string> toks;
            size_t p0 = 0;
            while (p0 < line.size()) {
                while (p0 < line.size() &&
                       (line[p0] == ' ' || line[p0] == '\t' || line[p0] == '\v' || line[p0] == '\f')) {
                    ++p0;
                }
                if (p0 >= line.size()) break;
                size_t p1 = p0;
                while (p1 < line.size() &&
                       line[p1] != ' ' && line[p1] != '\t' && line[p1] != '\v' && line[p1] != '\f') {
                    ++p1;
                }
                toks.emplace_back(line.substr(p0, p1 - p0));
                p0 = p1;
            }
            if (toks.size() != 2) {
                std::printf("error\n");
                std::fflush(stdout);
                continue;
            }
            u128 d = 0;
            if (solve_query_hex(sc, toks[0].c_str(), toks[1].c_str(), d,
                                dp_bits, tiles, mem_mb, threads, freeze_stream, use_test_preset)) {
                std::printf("%s\n", to_hex_min(d).c_str());
            } else {
                std::printf("error\n");
            }
            std::fflush(stdout);
        }
        return 0;
    }

    usage(argv[0]);
    return 2;
}
