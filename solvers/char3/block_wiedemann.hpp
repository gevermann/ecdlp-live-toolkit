#pragma once

#include "frob_rep_163.hpp"
#include "lin_alg_block.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace char3 {

// ============================================================================
// 10-Prime 60-bit NTT + Garner CRT for Polynomial Matrix Multiplication mod n
//   All 10 primes satisfy 2^59 < p_i < 2^60 and 2^20 | (p_i - 1).
//   Product > 2^599 >> 48 * 10000 * n^2 (< 2^538), so CRT is 100% EXACT!
// ============================================================================
struct Ntt60 {
    static constexpr int NUM_PRIMES = 10;
    static constexpr uint64_t PRIMES[NUM_PRIMES] = {
        1152921504577486849ULL,
        1152921504556515329ULL,
        1152921504555466753ULL,
        1152921504542883841ULL,
        1152921504508280833ULL,
        1152921504495697921ULL,
        1152921504373014529ULL,
        1152921504364625921ULL,
        1152921504282836993ULL,
        1152921504256622593ULL,
    };
    static constexpr uint64_t ROOTS[NUM_PRIMES] = {17, 3, 5, 11, 10, 14, 7, 11, 3, 7};

    // Precomputed helpers per prime
    static constexpr int MAX_LOG_CAP = 20;
    uint64_t pow2_64[NUM_PRIMES][5]{};             // 2^(64*k) mod p_i
    uint64_t mu_120[NUM_PRIMES]{};                 // floor(2^120 / p_i)
    uint64_t garner_inv[NUM_PRIMES][NUM_PRIMES]{}; // p_j^(-1) mod p_i for j < i
    uint64_t garner_inv_shoup[NUM_PRIMES][NUM_PRIMES]{};
    uint64_t inv_n_tbl[NUM_PRIMES][MAX_LOG_CAP + 1]{};
    uint64_t inv_n_shoup[NUM_PRIMES][MAX_LOG_CAP + 1]{};
    M259 prefix_2_64_mod_n[NUM_PRIMES]{};          // ((prod_{j<i} p_j) * 2^64) mod n  (standard form < n)

    // Precomputed twiddle tables up to 2^cur_max_log (supports up to 2^20 = 1,048,576)
    int cur_max_log = 15;
    std::vector<uint64_t> fwd_roots[NUM_PRIMES]; // length 1 << cur_max_log
    std::vector<uint64_t> fwd_shoup[NUM_PRIMES];
    std::vector<uint64_t> inv_roots[NUM_PRIMES];
    std::vector<uint64_t> inv_shoup[NUM_PRIMES];

    static inline uint64_t add_p(uint64_t a, uint64_t b, uint64_t p) {
        uint64_t s = a + b;
        return s >= p ? s - p : s;
    }
    static inline uint64_t sub_p(uint64_t a, uint64_t b, uint64_t p) {
        return a >= b ? a - b : a + p - b;
    }
    static inline uint64_t mul_p(uint64_t a, uint64_t b, uint64_t p) {
        return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) % p);
    }
    static inline uint64_t make_shoup(uint64_t w, uint64_t p) {
        return static_cast<uint64_t>((static_cast<unsigned __int128>(w) << 64) / p);
    }
    static inline uint64_t mul_p_shoup_lazy(uint64_t x, uint64_t w, uint64_t w_shoup, uint64_t p) {
        uint64_t q = static_cast<uint64_t>((static_cast<unsigned __int128>(x) * w_shoup) >> 64);
        return x * w - q * p; // strictly in [0, 2*p) for any x < 2^64, w < p, 2*p < 2^64
    }
    static inline uint64_t mul_p_shoup(uint64_t x, uint64_t w, uint64_t w_shoup, uint64_t p) {
        uint64_t r = mul_p_shoup_lazy(x, w, w_shoup, p);
        return r >= p ? r - p : r;
    }
    inline uint64_t barrett_u128(unsigned __int128 acc, int pi) const {
        const uint64_t p = PRIMES[pi];
        // Since p = 2^60 - delta with delta < 2^29, pow2_64[pi][1] < 2^33,
        // so t < 2^64 * 2^33 + 2^64 < 2^98 < 2^120 for any u128 acc.
        unsigned __int128 t = static_cast<unsigned __int128>(static_cast<uint64_t>(acc >> 64)) * pow2_64[pi][1]
                            + static_cast<uint64_t>(acc);
        uint64_t q = static_cast<uint64_t>(
            (static_cast<unsigned __int128>(static_cast<uint64_t>(t >> 60)) * mu_120[pi]) >> 60);
        uint64_t r = static_cast<uint64_t>(t) - q * p;
        const uint64_t p2 = p + p;
        if (r >= p2) r -= p2;
        if (r >= p) r -= p;
        return r;
    }
    static uint64_t pow_p(uint64_t a, uint64_t e, uint64_t p) {
        uint64_t r = 1;
        while (e) {
            if (e & 1) r = mul_p(r, a, p);
            a = mul_p(a, a, p);
            e >>= 1;
        }
        return r;
    }
    static uint64_t inv_p(uint64_t a, uint64_t p) { return pow_p(a, p - 2, p); }

    explicit Ntt60(const U320& n_mod, int max_log = 15) : cur_max_log(max_log) {
        CHAR3_REQUIRE(max_log >= 1 && max_log <= MAX_LOG_CAP,
                      "Ntt60: max_log must be in [1, 20]");
        for (int i = 0; i < NUM_PRIMES; ++i) {
            uint64_t p = PRIMES[i];
            mu_120[i] = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 120) / p);
            pow2_64[i][0] = 1;
            uint64_t b64 = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) % p);
            CHAR3_REQUIRE(b64 < (uint64_t(1) << 34), "Ntt60: barrett_u128 requires 2^64 mod p < 2^34");
            for (int k = 1; k < 5; ++k) pow2_64[i][k] = mul_p(pow2_64[i][k - 1], b64, p);
            for (int j = 0; j < i; ++j) {
                garner_inv[i][j] = inv_p(PRIMES[j] % p, p);
                garner_inv_shoup[i][j] = make_shoup(garner_inv[i][j], p);
            }
            for (int lg = 0; lg <= MAX_LOG_CAP; ++lg) {
                inv_n_tbl[i][lg] = inv_p((uint64_t(1) << lg) % p, p);
                inv_n_shoup[i][lg] = make_shoup(inv_n_tbl[i][lg], p);
            }

            // Build bit-ordered roots + Shoup quotients for iterative Cooley-Tukey NTT up to 2^cur_max_log
            size_t N = size_t(1) << cur_max_log;
            fwd_roots[i].assign(N, 1);
            fwd_shoup[i].assign(N, make_shoup(1, p));
            inv_roots[i].assign(N, 1);
            inv_shoup[i].assign(N, make_shoup(1, p));
            for (size_t len = 1; len < N; len <<= 1) {
                uint64_t w_f = pow_p(ROOTS[i], (p - 1) / (2 * len), p);
                uint64_t w_i = inv_p(w_f, p);
                uint64_t cf = 1, ci = 1;
                for (size_t k = 0; k < len; ++k) {
                    fwd_roots[i][len + k] = cf;
                    fwd_shoup[i][len + k] = make_shoup(cf, p);
                    inv_roots[i][len + k] = ci;
                    inv_shoup[i][len + k] = make_shoup(ci, p);
                    cf = mul_p(cf, w_f, p);
                    ci = mul_p(ci, w_i, p);
                }
            }
        }
        // prefix_2_64_mod_n[i] = (prod_{j < i} p_j) * 2^64 mod n
        U320 cur(1);
        for (int b = 0; b < 64; ++b) cur = U320::add_mod(cur, cur, n_mod);
        for (int i = 0; i < NUM_PRIMES; ++i) {
            for (int k = 0; k < 5; ++k) prefix_2_64_mod_n[i].w[k] = cur.w[k];
            cur = U320::mul_mod(cur, U320(PRIMES[i]), n_mod);
        }
    }

    inline uint64_t reduce_m259_mod_p(const M259& x, int pi) const {
        unsigned __int128 acc = static_cast<unsigned __int128>(x.w[0])
                              + static_cast<unsigned __int128>(x.w[1]) * pow2_64[pi][1]
                              + static_cast<unsigned __int128>(x.w[2]) * pow2_64[pi][2];
        uint64_t r0 = barrett_u128(acc, pi);
        acc = static_cast<unsigned __int128>(r0)
            + static_cast<unsigned __int128>(x.w[3]) * pow2_64[pi][3]
            + static_cast<unsigned __int128>(x.w[4]) * pow2_64[pi][4];
        return barrett_u128(acc, pi);
    }

    // 1-limb Montgomery multiply: (a * d60) * 2^-64 mod n, for a < n and d60 < 2^60
    static inline M259 mul_d60_redc1(const Mod259Ctx& ctx, const M259& a, uint64_t d) {
        unsigned __int128 c = static_cast<unsigned __int128>(a.w[0]) * d;
        uint64_t t0 = uint64_t(c);
        c = static_cast<unsigned __int128>(a.w[1]) * d + (c >> 64);
        uint64_t t1 = uint64_t(c);
        c = static_cast<unsigned __int128>(a.w[2]) * d + (c >> 64);
        uint64_t t2 = uint64_t(c);
        c = static_cast<unsigned __int128>(a.w[3]) * d + (c >> 64);
        uint64_t t3 = uint64_t(c);
        uint64_t t4 = a.w[4] * d + uint64_t(c >> 64);

        uint64_t m = t0 * ctx.n0_inv;
        c = static_cast<unsigned __int128>(m) * ctx.mod.w[0] + t0;
        c = static_cast<unsigned __int128>(m) * ctx.mod.w[1] + t1 + (c >> 64);
        uint64_t r0 = uint64_t(c);
        c = static_cast<unsigned __int128>(m) * ctx.mod.w[2] + t2 + (c >> 64);
        uint64_t r1 = uint64_t(c);
        c = static_cast<unsigned __int128>(m) * ctx.mod.w[3] + t3 + (c >> 64);
        uint64_t r2 = uint64_t(c);
        c = static_cast<unsigned __int128>(m) * ctx.mod.w[4] + t4 + (c >> 64);
        uint64_t r3 = uint64_t(c);
        uint64_t r4 = uint64_t(c >> 64);
        M259 res{{r0, r1, r2, r3, r4}};
        while (ctx.ge_mod(res)) res = ctx.sub_raw(res, ctx.mod);
        return res;
    }

    // Reconstruct X in [0, prod p_i) from residues r[0..9] and return X mod n (standard form < n)
    inline M259 garner_to_mod_n(const Mod259Ctx& ctx, const uint64_t r[NUM_PRIMES]) const {
        uint64_t v[NUM_PRIMES];
        for (int i = 0; i < NUM_PRIMES; ++i) {
            uint64_t pi = PRIMES[i];
            uint64_t val = r[i];
            // Compute v[i] = (...((r[i] - v[0])*p0^-1 - v[1])*p1^-1 ... - v[i-1])*p_{i-1}^-1 mod p_i
            for (int j = 0; j < i; ++j) {
                uint64_t vj = v[j] >= pi ? v[j] - pi : v[j];
                val = mul_p_shoup(sub_p(val, vj, pi), garner_inv[i][j], garner_inv_shoup[i][j], pi);
            }
            v[i] = val;
        }
        M259 acc = M259::zero();
        for (int i = 0; i < NUM_PRIMES; ++i) {
            if (v[i] != 0) {
                acc = ctx.add(acc, mul_d60_redc1(ctx, prefix_2_64_mod_n[i], v[i]));
            }
        }
        return acc;
    }

    void ntt(uint64_t* a, size_t n, int pi, bool invert) const {
        const uint64_t p = PRIMES[pi];
        const uint64_t p2 = p + p;
        const uint64_t* roots = invert ? inv_roots[pi].data() : fwd_roots[pi].data();
        const uint64_t* shoup = invert ? inv_shoup[pi].data() : fwd_shoup[pi].data();
        // Bit-reversal permutation
        for (size_t i = 1, j = 0; i < n; ++i) {
            size_t bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) std::swap(a[i], a[j]);
        }
        for (size_t len = 1; len < n; len <<= 1) {
            const uint64_t* w = roots + len;
            const uint64_t* ws = shoup + len;
            for (size_t i = 0; i < n; i += (len << 1)) {
                for (size_t j = 0; j < len; ++j) {
                    uint64_t u = a[i + j];
                    if (u >= p2) u -= p2;
                    uint64_t v = mul_p_shoup_lazy(a[i + j + len], w[j], ws[j], p);
                    a[i + j] = u + v;
                    a[i + j + len] = u + p2 - v;
                }
            }
        }
        if (invert) {
            const int lg = __builtin_ctzll(static_cast<unsigned long long>(n));
            const uint64_t inv_n = inv_n_tbl[pi][lg];
            const uint64_t inv_n_s = inv_n_shoup[pi][lg];
            for (size_t i = 0; i < n; ++i) a[i] = mul_p_shoup(a[i], inv_n, inv_n_s, p);
        } else {
            for (size_t i = 0; i < n; ++i) {
                uint64_t x = a[i];
                if (x >= p2) x -= p2;
                if (x >= p) x -= p;
                a[i] = x;
            }
        }
    }
};

// ============================================================================
// Polynomial Matrix over F_n (standard integer form [0, n))
//   Storage: coef[deg * (rows * cols) + r * cols + c]
// ============================================================================
struct PolyMat {
    int rows = 0;
    int cols = 0;
    int len = 0; // number of degree coefficients [0 .. len-1]
    std::vector<M259> data;

    PolyMat() = default;
    PolyMat(int r, int c, int l) : rows(r), cols(c), len(l), data(size_t(r) * c * l, M259::zero()) {}

    inline M259& at(int deg, int r, int c) {
        return data[(size_t(deg) * rows + r) * cols + c];
    }
    inline const M259& at(int deg, int r, int c) const {
        return data[(size_t(deg) * rows + r) * cols + c];
    }

    void trim() {
        int new_len = len;
        size_t mat_sz = size_t(rows) * cols;
        while (new_len > 0) {
            bool all_zero = true;
            const M259* slice = data.data() + size_t(new_len - 1) * mat_sz;
            for (size_t i = 0; i < mat_sz; ++i) {
                if (!slice[i].is_zero()) { all_zero = false; break; }
            }
            if (!all_zero) break;
            --new_len;
        }
        if (new_len < len) {
            len = new_len;
            data.resize(size_t(len) * mat_sz);
        }
    }
};

// Multiply A (R x K, len la) by B (K x C, len lb), returning coefficients [slice_lo .. slice_hi)
inline PolyMat poly_mat_mul_slice(
    const Mod259Ctx& ctx,
    const Ntt60& ntt,
    const PolyMat& A,
    const PolyMat& B,
    int slice_lo,
    int slice_hi,
    int nthreads = 10) {
    assert(A.cols == B.rows);
    int R = A.rows, K = A.cols, C = B.cols;
    int full_len = (A.len == 0 || B.len == 0) ? 0 : (A.len + B.len - 1);
    int out_hi = std::min(slice_hi, full_len);
    int out_len = std::max(0, out_hi - slice_lo);
    PolyMat out(R, C, out_len);
    if (out_len == 0) return out;

    // Schoolbook for tiny degrees; switch to 10-prime NTT early to avoid quadratic O(d^2) cost
    if (A.len <= 8 || B.len <= 8 || full_len <= 16) {
        // Convert A and B to Montgomery once
        std::vector<M259> Am(A.data.size()), Bm(B.data.size());
        for (size_t i = 0; i < A.data.size(); ++i) Am[i] = ctx.to_mont(A.data[i]);
        for (size_t i = 0; i < B.data.size(); ++i) Bm[i] = ctx.to_mont(B.data[i]);

        for (int d = slice_lo; d < out_hi; ++d) {
            int i_lo = std::max(0, d - (B.len - 1));
            int i_hi = std::min(A.len - 1, d);
            for (int r = 0; r < R; ++r) {
                for (int c = 0; c < C; ++c) {
                    M259 acc = M259::zero();
                    for (int i = i_lo; i <= i_hi; ++i) {
                        int j = d - i;
                        const M259* arow = Am.data() + (size_t(i) * R + r) * K;
                        const M259* bmat = Bm.data() + size_t(j) * K * C;
                        for (int k = 0; k < K; ++k) {
                            if (!arow[k].is_zero() && !bmat[k * C + c].is_zero()) {
                                acc.add_unreduced(ctx.mul(arow[k], bmat[k * C + c]));
                            }
                        }
                    }
                    // Convert Montgomery sum directly to standard form via from_mont(acc)!
                    // Wait: acc is sum of Montgomery products < 2^60 * n, so ctx.from_mont(acc) = acc * R^-1 mod n!
                    out.at(d - slice_lo, r, c) = ctx.from_mont(acc);
                }
            }
        }
        return out;
    }

    size_t n_ntt = 1;
    while (int(n_ntt) < full_len) n_ntt <<= 1;
    CHAR3_REQUIRE(n_ntt <= (size_t(1) << ntt.cur_max_log),
                  "poly_mat_mul_slice: NTT length exceeds Ntt60 table capacity");

    // Store per-prime output slices [out_len * R * C]
    const size_t slice_elems = size_t(out_len) * R * C;
    std::vector<std::vector<uint64_t>> res_mod(Ntt60::NUM_PRIMES);

    auto run_prime = [&](int pi) {
        // Transform A[r][k] of length n_ntt
        std::vector<uint64_t> At(size_t(R) * K * n_ntt, 0);
        for (int r = 0; r < R; ++r) {
            for (int k = 0; k < K; ++k) {
                uint64_t* poly = At.data() + (size_t(r) * K + k) * n_ntt;
                for (int d = 0; d < A.len; ++d) {
                    const M259& val = A.at(d, r, k);
                    if (!val.is_zero()) poly[d] = ntt.reduce_m259_mod_p(val, pi);
                }
                ntt.ntt(poly, n_ntt, pi, false);
            }
        }
        // Transform B[k][c] of length n_ntt
        std::vector<uint64_t> Bt(size_t(K) * C * n_ntt, 0);
        for (int k = 0; k < K; ++k) {
            for (int c = 0; c < C; ++c) {
                uint64_t* poly = Bt.data() + (size_t(k) * C + c) * n_ntt;
                for (int d = 0; d < B.len; ++d) {
                    const M259& val = B.at(d, k, c);
                    if (!val.is_zero()) poly[d] = ntt.reduce_m259_mod_p(val, pi);
                }
                ntt.ntt(poly, n_ntt, pi, false);
            }
        }

        // Pointwise matrix multiply: transpose to point-major in L1 blocks for cache speed!
        std::vector<uint64_t> Ct(size_t(R) * C * n_ntt, 0);
        // Transpose chunks of P_BLK = 64 evaluation points so A_blk[P_BLK][R][K] & B_blk[P_BLK][K][C] are L1-friendly!
        constexpr size_t P_BLK = 64;
        std::vector<uint64_t> Ab(P_BLK * R * K), Bb(P_BLK * K * C);
        for (size_t pt0 = 0; pt0 < n_ntt; pt0 += P_BLK) {
            size_t cnt = std::min(P_BLK, n_ntt - pt0);
            for (int r = 0; r < R; ++r) {
                for (int k = 0; k < K; ++k) {
                    const uint64_t* src = At.data() + (size_t(r) * K + k) * n_ntt + pt0;
                    for (size_t q = 0; q < cnt; ++q) Ab[(q * R + r) * K + k] = src[q];
                }
            }
            for (int k = 0; k < K; ++k) {
                for (int c = 0; c < C; ++c) {
                    const uint64_t* src = Bt.data() + (size_t(k) * C + c) * n_ntt + pt0;
                    for (size_t q = 0; q < cnt; ++q) Bb[(q * C + c) * K + k] = src[q]; // transposed B[q][c][k]!
                }
            }
            for (size_t q = 0; q < cnt; ++q) {
                for (int r = 0; r < R; ++r) {
                    const uint64_t* ar = Ab.data() + (q * R + r) * K;
                    for (int c = 0; c < C; ++c) {
                        const uint64_t* bc = Bb.data() + (q * C + c) * K;
                        unsigned __int128 acc = 0;
                        // K <= 48, p < 2^60 => K * p^2 < 48 * 2^120 < 2^126 < 2^128 (ZERO overflow!)
                        for (int k = 0; k < K; ++k) {
                            acc += static_cast<unsigned __int128>(ar[k]) * bc[k];
                        }
                        Ct[(size_t(r) * C + c) * n_ntt + pt0 + q] = ntt.barrett_u128(acc, pi);
                    }
                }
            }
        }

        // Inverse NTT and store requested slice [slice_lo .. out_hi)
        res_mod[pi].resize(slice_elems);
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
                uint64_t* poly = Ct.data() + (size_t(r) * C + c) * n_ntt;
                ntt.ntt(poly, n_ntt, pi, true);
                for (int d = 0; d < out_len; ++d) {
                    res_mod[pi][(size_t(d) * R + r) * C + c] = poly[slice_lo + d];
                }
            }
        }
    };

    int nt = std::min(std::max(1, nthreads), Ntt60::NUM_PRIMES);
    if (nt == 1 || full_len < 32) {
        for (int pi = 0; pi < Ntt60::NUM_PRIMES; ++pi) run_prime(pi);
    } else {
        std::atomic<int> next_p{0};
        std::atomic<bool> failed{false};
        std::mutex exc_mtx;
        std::exception_ptr worker_exc = nullptr;
        std::vector<std::thread> ths;
        ths.reserve(static_cast<size_t>(nt));
        ThreadJoinGuard join_guard{ths, &failed};
        for (int t = 0; t < nt; ++t) {
            ths.emplace_back([&]() {
                try {
                    while (!failed.load(std::memory_order_relaxed)) {
                        int pi = next_p.fetch_add(1, std::memory_order_relaxed);
                        if (pi >= Ntt60::NUM_PRIMES) break;
                        run_prime(pi);
                    }
                } catch (...) {
                    failed.store(true, std::memory_order_relaxed);
                    std::lock_guard<std::mutex> lk(exc_mtx);
                    if (!worker_exc) worker_exc = std::current_exception();
                }
            });
        }
        join_guard.join_all();
        if (worker_exc) std::rethrow_exception(worker_exc);
    }

    // Parallel Garner CRT reconstruction back to standard M259 mod n
    auto garner_range = [&](size_t i0, size_t i1) {
        uint64_t rvals[Ntt60::NUM_PRIMES];
        for (size_t idx = i0; idx < i1; ++idx) {
            for (int pi = 0; pi < Ntt60::NUM_PRIMES; ++pi) rvals[pi] = res_mod[pi][idx];
            out.data[idx] = ntt.garner_to_mod_n(ctx, rvals);
        }
    };
    if (nt == 1 || slice_elems < 4096) {
        garner_range(0, slice_elems);
    } else {
        std::mutex exc_mtx;
        std::exception_ptr worker_exc = nullptr;
        std::vector<std::thread> ths;
        ths.reserve(static_cast<size_t>(nt));
        ThreadJoinGuard join_guard{ths, nullptr};
        for (int t = 0; t < nt; ++t) {
            size_t i0 = (slice_elems * t) / nt;
            size_t i1 = (slice_elems * (t + 1)) / nt;
            ths.emplace_back([&, i0, i1]() {
                try {
                    garner_range(i0, i1);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(exc_mtx);
                    if (!worker_exc) worker_exc = std::current_exception();
                }
            });
        }
        join_guard.join_all();
        if (worker_exc) std::rethrow_exception(worker_exc);
    }
    return out;
}

// ============================================================================
// Giorgi-Jeannerod-Villard (2003) M-Basis & PM-Basis (Right Sigma-Basis)
//   Given E(lambda) in F_n[lambda]^{m x D} of length sigma, and shift delta[0..D-1],
//   returns (P(lambda) in F_n[lambda]^{D x D}, delta_out[0..D-1]) such that:
//     1) E(lambda) * P(lambda) == 0 (mod lambda^sigma)
//     2) deg(P_{r, c}) <= delta_out[c] - delta[r]  for all r, c
//     3) P is delta-shifted column-reduced (minimal right approximant basis)
// ============================================================================
inline std::pair<PolyMat, std::vector<int>> m_basis_base(
    const Mod259Ctx& ctx,
    const PolyMat& E_std, // m x D, len <= sigma
    int sigma,
    std::vector<int> delta) {
    const int m = E_std.rows;
    const int D = E_std.cols;

    // Work in Montgomery form inside the tiny base case (sigma <= 32)
    // R_rem[k][i][c] for k = 0..sigma-1 (initialized to E_std in Montgomery form)
    std::vector<M259> R_rem(size_t(sigma) * m * D, M259::zero());
    for (int k = 0; k < std::min(sigma, E_std.len); ++k) {
        for (int i = 0; i < m; ++i) {
            for (int c = 0; c < D; ++c) {
                const M259& v = E_std.at(k, i, c);
                if (!v.is_zero()) R_rem[(size_t(k) * m + i) * D + c] = ctx.to_mont(v);
            }
        }
    }
    // P[k][r][c] for k = 0..sigma (initialized to I_D at k = 0)
    std::vector<M259> P(size_t(sigma + 1) * D * D, M259::zero());
    for (int c = 0; c < D; ++c) P[size_t(c) * D + c] = ctx.r1;
    std::vector<int> col_deg(D, 0); // actual max polynomial degree of column c in P

    for (int t = 0; t < sigma; ++t) {
        for (int i = 0; i < m; ++i) {
            // Find pivot column p with R_rem[t][i][p] != 0 minimizing delta[p]
            int p = -1;
            for (int c = 0; c < D; ++c) {
                if (!R_rem[(size_t(t) * m + i) * D + c].is_zero()) {
                    if (p < 0 || delta[c] < delta[p]) p = c;
                }
            }
            if (p < 0) continue;

            M259 inv_piv = ctx.inv(R_rem[(size_t(t) * m + i) * D + p]);
            int p_deg = col_deg[p];

            // Eliminate all other columns c != p with R_rem[t][i][c] != 0
            for (int c = 0; c < D; ++c) {
                if (c == p) continue;
                M259 entry = R_rem[(size_t(t) * m + i) * D + c];
                if (entry.is_zero()) continue;
                M259 alpha = ctx.mul(entry, inv_piv);

                // P[:, c] -= alpha * P[:, p]
                for (int k = 0; k <= p_deg; ++k) {
                    M259* Pk = P.data() + size_t(k) * D * D;
                    for (int r = 0; r < D; ++r) {
                        M259 pv = Pk[r * D + p];
                        if (!pv.is_zero()) {
                            Pk[r * D + c] = ctx.sub(Pk[r * D + c], ctx.mul(alpha, pv));
                        }
                    }
                }
                if (p_deg > col_deg[c]) col_deg[c] = p_deg;

                // R_rem[k][:, c] -= alpha * R_rem[k][:, p] for k = t..sigma-1
                for (int k = t; k < sigma; ++k) {
                    M259* Rk = R_rem.data() + size_t(k) * m * D;
                    for (int row = 0; row < m; ++row) {
                        M259 rv = Rk[row * D + p];
                        if (!rv.is_zero()) {
                            Rk[row * D + c] = ctx.sub(Rk[row * D + c], ctx.mul(alpha, rv));
                        }
                    }
                }
            }

            // Multiply pivot column p by lambda: shift P[:, p] and R_rem[:, p] up by 1 degree!
            for (int k = p_deg + 1; k >= 1; --k) {
                M259* dst = P.data() + size_t(k) * D * D;
                const M259* src = P.data() + size_t(k - 1) * D * D;
                for (int r = 0; r < D; ++r) dst[r * D + p] = src[r * D + p];
            }
            for (int r = 0; r < D; ++r) P[r * D + p] = M259::zero();
            col_deg[p] = p_deg + 1;

            for (int k = sigma - 1; k > t; --k) {
                M259* dst = R_rem.data() + size_t(k) * m * D;
                const M259* src = R_rem.data() + size_t(k - 1) * m * D;
                for (int row = 0; row < m; ++row) dst[row * D + p] = src[row * D + p];
            }
            for (int row = 0; row < m; ++row) R_rem[(size_t(t) * m + row) * D + p] = M259::zero();
            delta[p] += 1;
        }
    }

    int max_deg = 0;
    for (int c = 0; c < D; ++c) max_deg = std::max(max_deg, col_deg[c]);
    PolyMat P_out(D, D, max_deg + 1);
    for (int k = 0; k <= max_deg; ++k) {
        const M259* Pk = P.data() + size_t(k) * D * D;
        for (int r = 0; r < D; ++r) {
            for (int c = 0; c < D; ++c) {
                if (!Pk[r * D + c].is_zero()) P_out.at(k, r, c) = ctx.from_mont(Pk[r * D + c]);
            }
        }
    }
    P_out.trim();
    return {std::move(P_out), std::move(delta)};
}

inline std::pair<PolyMat, std::vector<int>> pm_basis(
    const Mod259Ctx& ctx,
    const Ntt60& ntt,
    const PolyMat& E,
    int sigma,
    const std::vector<int>& delta,
    int nthreads = 10,
    int depth = 0) {
    if (sigma <= 32) {
        return m_basis_base(ctx, E, sigma, delta);
    }
    int h = sigma / 2;
    // Left half: E[0..h-1]
    PolyMat E_left(E.rows, E.cols, std::min(h, E.len));
    if (E_left.len > 0) {
        std::memcpy(E_left.data.data(), E.data.data(),
                    size_t(E_left.len) * E.rows * E.cols * sizeof(M259));
    }
    auto [P1, delta1] = pm_basis(ctx, ntt, E_left, h, delta, nthreads, depth + 1);
    E_left = PolyMat{}; // free immediately

    // Middle product: E_mid = (E * P1)[h .. sigma-1]
    PolyMat E_mid = poly_mat_mul_slice(ctx, ntt, E, P1, h, sigma, nthreads);

    // Right half: order sigma - h
    auto [P2, delta2] = pm_basis(ctx, ntt, E_mid, sigma - h, delta1, nthreads, depth + 1);
    E_mid = PolyMat{}; // free immediately

    // Combine P = P1 * P2 (full product)
    PolyMat P = poly_mat_mul_slice(ctx, ntt, P1, P2, 0, P1.len + P2.len - 1, nthreads);
    P.trim();

    if (depth <= 2) {
        std::printf("    [PM-Basis depth=%d] sigma=%d -> deg(P)=%d\n", depth, sigma, P.len - 1);
        std::fflush(stdout);
    }
    return {std::move(P), std::move(delta2)};
}

// ============================================================================
// Ultra-Fast Bucket-Sorted Square Matrix A = D_60 * M_sq for char3-163
//   - Works on STANDARD (non-Montgomery) M259 vectors in [0, n)
//   - Exploits 1 + c1 + c2 == 0 (mod n): ONLY 1 ctx.mul(D2, K_mont) per row!
//   - Folds 64 extra relations with random scalars into rows 0..63 for full rank
//   - Applies random 60-bit diagonal via 1-limb CIOS mul_d60_redc1 (zero overhead!)
// ============================================================================
struct SquareMatrix163 {
    static constexpr uint32_t EXTRA_ROWS = 64;
    uint32_t N = 0;
    uint32_t pinned_col = 0;

    std::vector<uint32_t> lhs_ptr; // 3*N + 1
    std::vector<uint32_t> lhs_col;
    std::vector<uint32_t> rhs_ptr; // 3*N + 1
    std::vector<uint32_t> rhs_col;

    // Folded extra rows (up to 64, folded with independent random 60-bit scalars across ALL N rows)
    uint32_t n_extra = 0;
    std::vector<uint32_t> ex_lhs_ptr; // 3*n_extra + 1
    std::vector<uint32_t> ex_lhs_col;
    std::vector<uint32_t> ex_rhs_ptr; // 3*n_extra + 1
    std::vector<uint32_t> ex_rhs_col;
    std::vector<uint64_t> s_extra60;  // random 60-bit scalar per row r in [0, N)

    std::vector<uint64_t> d60;        // random 60-bit diagonal per row
    std::vector<M259> b_base;         // original b for all R rows (standard form)
    std::vector<M259> b_A;            // RHS for A * x = b_A (standard form, sparse!)
    std::vector<std::pair<uint32_t, M259>> b_A_sparse; // nonzero entries of b_A

    M259 K_mont;      // c2 = 3^82 + 1 in Montgomery form
    M259 bias_mod;    // 512 * n
    M259 red259_lo[256];
    M259 red259_hi[64];

    static inline void add5_asm(uint64_t& a0, uint64_t& a1, uint64_t& a2, uint64_t& a3, uint64_t& a4, const uint64_t* b) {
#if defined(__aarch64__)
        uint64_t b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3], b4 = b[4];
        asm("adds %0, %0, %5\n\t"
            "adcs %1, %1, %6\n\t"
            "adcs %2, %2, %7\n\t"
            "adcs %3, %3, %8\n\t"
            "adc  %4, %4, %9\n\t"
            : "+&r"(a0), "+&r"(a1), "+&r"(a2), "+&r"(a3), "+&r"(a4)
            : "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(b4)
            : "cc");
#else
        unsigned __int128 c = static_cast<unsigned __int128>(a0) + b[0];
        a0 = uint64_t(c);
        c = (c >> 64) + a1 + b[1]; a1 = uint64_t(c);
        c = (c >> 64) + a2 + b[2]; a2 = uint64_t(c);
        c = (c >> 64) + a3 + b[3]; a3 = uint64_t(c);
        a4 += uint64_t(c >> 64) + b[4];
#endif
    }

    static inline void sub5_asm(uint64_t& a0, uint64_t& a1, uint64_t& a2, uint64_t& a3, uint64_t& a4, const uint64_t* b) {
#if defined(__aarch64__)
        uint64_t b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3], b4 = b[4];
        asm("subs %0, %0, %5\n\t"
            "sbcs %1, %1, %6\n\t"
            "sbcs %2, %2, %7\n\t"
            "sbcs %3, %3, %8\n\t"
            "sbc  %4, %4, %9\n\t"
            : "+&r"(a0), "+&r"(a1), "+&r"(a2), "+&r"(a3), "+&r"(a4)
            : "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(b4)
            : "cc");
#else
        uint64_t aa[5] = {a0, a1, a2, a3, a4};
        uint64_t br = 0;
        for (int i = 0; i < 5; ++i) {
            unsigned __int128 ai = aa[i], bi = static_cast<unsigned __int128>(b[i]) + br;
            if (ai < bi) { aa[i] = uint64_t((static_cast<unsigned __int128>(1) << 64) + ai - bi); br = 1; }
            else { aa[i] = uint64_t(ai - bi); br = 0; }
        }
        a0 = aa[0]; a1 = aa[1]; a2 = aa[2]; a3 = aa[3]; a4 = aa[4];
#endif
    }

    static inline M259 mul_u64_unreduced(const M259& a, uint64_t k) {
        M259 r;
        unsigned __int128 c = static_cast<unsigned __int128>(a.w[0]) * k;
        r.w[0] = uint64_t(c);
        c = static_cast<unsigned __int128>(a.w[1]) * k + (c >> 64); r.w[1] = uint64_t(c);
        c = static_cast<unsigned __int128>(a.w[2]) * k + (c >> 64); r.w[2] = uint64_t(c);
        c = static_cast<unsigned __int128>(a.w[3]) * k + (c >> 64); r.w[3] = uint64_t(c);
        r.w[4] = a.w[4] * k + uint64_t(c >> 64);
        return r;
    }

    inline M259 fast_reduce_259(const Mod259Ctx& ctx, M259 x) const {
        uint64_t hi = x.w[4] >> 3;
        x.w[4] &= 7ULL;
        x.add_unreduced(red259_lo[hi & 255u]);
        if (hi >= 256u) x.add_unreduced(red259_hi[hi >> 8]);
        while (ctx.ge_mod(x)) x = ctx.sub_raw(x, ctx.mod);
        return x;
    }

    void init_tables(const U320& n_mod, const U320& c2_u320, const Mod259Ctx& ctx) {
        K_mont = ctx.to_mont(c2_u320);
        bias_mod = mul_u64_unreduced(ctx.mod, 512);
        U320 p259(1);
        for (int i = 0; i < 259; ++i) p259 = U320::add_mod(p259, p259, n_mod);
        U320 cur(0);
        for (int k = 0; k < 256; ++k) {
            red259_lo[k] = M259{{cur.w[0], cur.w[1], cur.w[2], cur.w[3], cur.w[4]}};
            cur = U320::add_mod(cur, p259, n_mod);
        }
        U320 step = cur;
        cur = U320(0);
        for (int k = 0; k < 64; ++k) {
            red259_hi[k] = M259{{cur.w[0], cur.w[1], cur.w[2], cur.w[3], cur.w[4]}};
            cur = U320::add_mod(cur, step, n_mod);
        }
    }

    void build_from_relations(
        const Char3_163FrobRep& rep,
        const std::vector<Char3_163FrobRep::RawRelation>& rels,
        const Mod259Ctx& ctx,
        uint32_t pin_col = 0,
        uint64_t seed = 0x163b10cc5eedULL) {
        CHAR3_REQUIRE(rep.num_orbits >= 2 && pin_col < rep.num_orbits,
                      "SquareMatrix163: invalid pin_col");
        pinned_col = pin_col;
        N = rep.num_orbits - 1;
        CHAR3_REQUIRE(rels.size() >= N, "SquareMatrix163: need at least N relations");
        init_tables(rep.n_mod, rep.b_mult[2], ctx);

        // Verify 1 + c1 + c2 == 0 mod n
        M259 c_std[3], c81_std[3];
        M259 neg81_m = ctx.neg(ctx.to_mont_u64(81));
        for (int b = 0; b < 3; ++b) {
            c_std[b] = M259{{rep.b_mult[b].w[0], rep.b_mult[b].w[1], rep.b_mult[b].w[2],
                             rep.b_mult[b].w[3], rep.b_mult[b].w[4]}};
            c81_std[b] = ctx.mul(c_std[b], neg81_m);
        }
        CHAR3_REQUIRE(ctx.add(ctx.add(c_std[0], c_std[1]), c_std[2]).is_zero(),
                      "SquareMatrix163: 1 + c1 + c2 != 0 mod n");

        uint32_t total_R = static_cast<uint32_t>(rels.size());
        n_extra = std::min<uint32_t>({EXTRA_ROWS, total_R - N, N});
        b_base.assign(total_R, M259::zero());

        auto parse_row = [&](uint32_t r, std::vector<uint32_t> (&lb)[3], std::vector<uint32_t> (&rb)[3]) {
            const auto& rel = rels[r];
            M259 pin_acc = M259::zero();
            for (int i = 0; i < 82; ++i) {
                uint32_t a = rel.lhs_roots[i];
                int32_t oid = rep.orbit_id[a];
                if (oid < 0) continue;
                uint8_t bk = rep.orbit_bucket[a];
                if (uint32_t(oid) == pinned_col) {
                    pin_acc = ctx.add(pin_acc, c_std[bk]);
                } else {
                    uint32_t col = (uint32_t(oid) < pinned_col) ? uint32_t(oid) : (uint32_t(oid) - 1u);
                    lb[bk].push_back(col);
                }
            }
            for (int j = 0; j < 3; ++j) {
                uint32_t a = rel.rhs_roots[j];
                int32_t oid = rep.orbit_id[a];
                if (oid < 0) continue;
                uint8_t bk = rep.orbit_bucket[a];
                if (uint32_t(oid) == pinned_col) {
                    pin_acc = ctx.add(pin_acc, c81_std[bk]);
                } else {
                    uint32_t col = (uint32_t(oid) < pinned_col) ? uint32_t(oid) : (uint32_t(oid) - 1u);
                    rb[bk].push_back(col);
                }
            }
            b_base[r] = ctx.neg(pin_acc);
        };

        lhs_ptr.assign(3 * N + 1, 0);
        rhs_ptr.assign(3 * N + 1, 0);
        lhs_col.clear(); rhs_col.clear();
        lhs_col.reserve(size_t(N) * 82);
        rhs_col.reserve(size_t(N) * 3);
        std::vector<uint32_t> col_deg(N, 0);

        std::vector<uint32_t> lb[3], rb[3];
        for (uint32_t r = 0; r < N; ++r) {
            for (int b = 0; b < 3; ++b) { lb[b].clear(); rb[b].clear(); }
            parse_row(r, lb, rb);
            for (int b = 0; b < 3; ++b) {
                std::sort(lb[b].begin(), lb[b].end());
                std::sort(rb[b].begin(), rb[b].end());
                lhs_ptr[3 * r + b] = uint32_t(lhs_col.size());
                for (uint32_t c : lb[b]) { lhs_col.push_back(c); ++col_deg[c]; }
                rhs_ptr[3 * r + b] = uint32_t(rhs_col.size());
                for (uint32_t c : rb[b]) { rhs_col.push_back(c); ++col_deg[c]; }
            }
        }
        lhs_ptr[3 * N] = uint32_t(lhs_col.size());
        rhs_ptr[3 * N] = uint32_t(rhs_col.size());

        ex_lhs_ptr.assign(3 * n_extra + 1, 0);
        ex_rhs_ptr.assign(3 * n_extra + 1, 0);
        ex_lhs_col.clear(); ex_rhs_col.clear();
        for (uint32_t e = 0; e < n_extra; ++e) {
            for (int b = 0; b < 3; ++b) { lb[b].clear(); rb[b].clear(); }
            parse_row(N + e, lb, rb);
            for (int b = 0; b < 3; ++b) {
                std::sort(lb[b].begin(), lb[b].end());
                std::sort(rb[b].begin(), rb[b].end());
                ex_lhs_ptr[3 * e + b] = uint32_t(ex_lhs_col.size());
                for (uint32_t c : lb[b]) { ex_lhs_col.push_back(c); ++col_deg[c]; }
                ex_rhs_ptr[3 * e + b] = uint32_t(ex_rhs_col.size());
                for (uint32_t c : rb[b]) { ex_rhs_col.push_back(c); ++col_deg[c]; }
            }
        }
        ex_lhs_ptr[3 * n_extra] = uint32_t(ex_lhs_col.size());
        ex_rhs_ptr[3 * n_extra] = uint32_t(ex_rhs_col.size());

        for (uint32_t c = 0; c < N; ++c) {
            CHAR3_REQUIRE(col_deg[c] > 0, "SquareMatrix163: uncovered orbit column");
        }

        std::mt19937_64 rng(seed);
        d60.resize(N);
        s_extra60.resize(N);
        for (uint32_t r = 0; r < N; ++r) {
            d60[r] = (rng() & ((uint64_t(1) << 60) - 1)) | 1ULL;
            s_extra60[r] = (rng() & ((uint64_t(1) << 60) - 1)) | 1ULL;
        }

        // Build b_A[r] = d60_eff[r] * (b_base[r] + (n_extra > 0 ? s_extra60_eff[r] * b_base[N + (r % n_extra)] : 0))
        b_A.resize(N);
        b_A_sparse.clear();
        for (uint32_t r = 0; r < N; ++r) {
            M259 br = b_base[r];
            if (n_extra > 0) {
                uint32_t e = r % n_extra;
                if (!b_base[N + e].is_zero()) {
                    br = ctx.add(br, Ntt60::mul_d60_redc1(ctx, b_base[N + e], s_extra60[r]));
                }
            }
            b_A[r] = br.is_zero() ? M259::zero() : Ntt60::mul_d60_redc1(ctx, br, d60[r]);
            if (!b_A[r].is_zero()) b_A_sparse.push_back({r, b_A[r]});
        }
        CHAR3_REQUIRE(!b_A_sparse.empty(), "SquareMatrix163: pinned column produced all-zero RHS");
    }

    inline M259 eval_single_row(
        const Mod259Ctx& ctx,
        const M259* __restrict in,
        const uint32_t* __restrict lptr,
        const uint32_t* __restrict lcol,
        const uint32_t* __restrict rptr,
        const uint32_t* __restrict rcol,
        uint32_t row_idx) const {
        M259 L[3];
        uint32_t base = 3 * row_idx;
        for (int b = 0; b < 3; ++b) {
            uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0;
            uint32_t p = lptr[base + b], pe = lptr[base + b + 1];
            for (; p + 8 < pe; ++p) {
                __builtin_prefetch(in + lcol[p + 8], 0, 1);
                add5_asm(a0, a1, a2, a3, a4, in[lcol[p]].w);
            }
            for (; p < pe; ++p) {
                add5_asm(a0, a1, a2, a3, a4, in[lcol[p]].w);
            }
            L[b] = M259{{a0, a1, a2, a3, a4}};
        }
        uint64_t d0_0 = bias_mod.w[0], d0_1 = bias_mod.w[1], d0_2 = bias_mod.w[2], d0_3 = bias_mod.w[3], d0_4 = bias_mod.w[4];
        add5_asm(d0_0, d0_1, d0_2, d0_3, d0_4, L[0].w);
        sub5_asm(d0_0, d0_1, d0_2, d0_3, d0_4, L[1].w);

        uint64_t d2_0 = bias_mod.w[0], d2_1 = bias_mod.w[1], d2_2 = bias_mod.w[2], d2_3 = bias_mod.w[3], d2_4 = bias_mod.w[4];
        add5_asm(d2_0, d2_1, d2_2, d2_3, d2_4, L[2].w);
        sub5_asm(d2_0, d2_1, d2_2, d2_3, d2_4, L[1].w);

        for (int b = 0; b < 3; ++b) {
            uint32_t p = rptr[base + b], pe = rptr[base + b + 1];
            if (p < pe) {
                M259 rb = M259::zero();
                for (; p < pe; ++p) rb.add_unreduced(in[rcol[p]]);
                M259 rb81 = mul_u64_unreduced(rb, 81);
                if (b == 1) {
                    add5_asm(d0_0, d0_1, d0_2, d0_3, d0_4, rb81.w);
                    add5_asm(d2_0, d2_1, d2_2, d2_3, d2_4, rb81.w);
                } else if (b == 0) {
                    sub5_asm(d0_0, d0_1, d0_2, d0_3, d0_4, rb81.w);
                } else {
                    sub5_asm(d2_0, d2_1, d2_2, d2_3, d2_4, rb81.w);
                }
            }
        }
        M259 D0 = fast_reduce_259(ctx, M259{{d0_0, d0_1, d0_2, d0_3, d0_4}});
        M259 D2{{d2_0, d2_1, d2_2, d2_3, d2_4}};
        return ctx.add(D0, ctx.mul(D2, K_mont));
    }

    // Precompute M_extra * in (<= 64 rows, negligible cost) once per SpMV
    inline void eval_extra_rows(const Mod259Ctx& ctx, const M259* __restrict in, M259* ex_out) const {
        for (uint32_t e = 0; e < n_extra; ++e) {
            ex_out[e] = eval_single_row(ctx, in, ex_lhs_ptr.data(), ex_lhs_col.data(),
                                        ex_rhs_ptr.data(), ex_rhs_col.data(), e);
        }
    }

    // Apply A = D_60 * (M_base + S_extra * M_extra) on rows [r0, r1)
    inline void spmv_A_range(const Mod259Ctx& ctx, const M259* __restrict in, M259* __restrict out,
                             uint32_t r0, uint32_t r1, const M259* ex_pre = nullptr) const {
        M259 ex_local[EXTRA_ROWS];
        const M259* ex_ptr = ex_pre;
        if (n_extra > 0 && ex_ptr == nullptr) {
            eval_extra_rows(ctx, in, ex_local);
            ex_ptr = ex_local;
        }
        const uint32_t* lptr = lhs_ptr.data();
        const uint32_t* lcol = lhs_col.data();
        const uint32_t* rptr = rhs_ptr.data();
        const uint32_t* rcol = rhs_col.data();
        uint32_t e = (n_extra > 0) ? (r0 % n_extra) : 0;
        for (uint32_t r = r0; r < r1; ++r) {
            M259 val = eval_single_row(ctx, in, lptr, lcol, rptr, rcol, r);
            if (n_extra > 0) {
                if (!ex_ptr[e].is_zero()) {
                    val = ctx.add(val, Ntt60::mul_d60_redc1(ctx, ex_ptr[e], s_extra60[r]));
                }
                if (++e == n_extra) e = 0;
            }
            out[r] = Ntt60::mul_d60_redc1(ctx, val, d60[r]);
        }
    }

    // Verify solution x (standard form [0, n)) against ALL N + n_extra original equations M_all * x == b_base!
    uint32_t verify_all_equations(const Mod259Ctx& ctx, const std::vector<M259>& x) const {
        uint32_t bad = 0;
        for (uint32_t r = 0; r < N; ++r) {
            M259 got = eval_single_row(ctx, x.data(), lhs_ptr.data(), lhs_col.data(),
                                       rhs_ptr.data(), rhs_col.data(), r);
            if (got != b_base[r]) ++bad;
        }
        for (uint32_t e = 0; e < n_extra; ++e) {
            M259 got = eval_single_row(ctx, x.data(), ex_lhs_ptr.data(), ex_lhs_col.data(),
                                       ex_rhs_ptr.data(), ex_rhs_col.data(), e);
            if (got != b_base[N + e]) ++bad;
        }
        return bad;
    }
};

// ============================================================================
// Block Wiedemann Solver for A * x = b_A over 259-bit F_n
//   Default blocking for Apple M6 (12 cores): NW = 12, M_PROJ = 36 (D = 48)
// ============================================================================
template <int NW, int M_PROJ>
struct BlockWiedemannSolver163 {
    static constexpr int D_DIM = NW + M_PROJ;

    // Solve F0 * u = e_0 (NW x NW linear system in standard form [0, n)); returns false if singular
    static bool solve_nw_e0(
        const Mod259Ctx& ctx, const std::vector<std::vector<M259>>& F0_std, std::vector<M259>& u_out) {
        std::vector<std::vector<M259>> A(NW, std::vector<M259>(NW + 1, M259::zero()));
        for (int r = 0; r < NW; ++r) {
            for (int c = 0; c < NW; ++c) A[r][c] = ctx.to_mont(F0_std[r][c]);
            A[r][NW] = (r == 0) ? ctx.r1 : M259::zero();
        }
        for (int c = 0; c < NW; ++c) {
            int piv = -1;
            for (int r = c; r < NW; ++r) {
                if (!A[r][c].is_zero()) { piv = r; break; }
            }
            if (piv < 0) return false;
            if (piv != c) std::swap(A[c], A[piv]);
            M259 invp = ctx.inv(A[c][c]);
            for (int j = c; j <= NW; ++j) A[c][j] = ctx.mul(A[c][j], invp);
            for (int r = 0; r < NW; ++r) {
                if (r == c || A[r][c].is_zero()) continue;
                M259 f = A[r][c];
                for (int j = c; j <= NW; ++j) A[r][j] = ctx.sub(A[r][j], ctx.mul(f, A[c][j]));
            }
        }
        u_out.resize(NW);
        for (int r = 0; r < NW; ++r) u_out[r] = ctx.from_mont(A[r][NW]);
        return true;
    }

    static std::vector<U320> solve(
        const SquareMatrix163& mat,
        const Mod259Ctx& ctx,
        const U320& n_mod,
        int nthreads = 0,
        uint64_t seed = 0x163b10cc5eed9999ULL,
        bool verbose = true) {
        if (nthreads <= 0) {
            nthreads = static_cast<int>(std::thread::hardware_concurrency());
            if (nthreads <= 0) nthreads = 1;
        }
        if (nthreads > 256) nthreads = 256;
        const int nthreads_fast = nthreads;

        const uint32_t N = mat.N;
        CHAR3_REQUIRE(N >= 1, "BlockWiedemannSolver163: empty matrix");
        const int L = int((N + NW - 1) / NW + (N + M_PROJ - 1) / M_PROJ + 24);
        int req_log = 1;
        while ((size_t(1) << req_log) < size_t(2) * size_t(L)) ++req_log;
        CHAR3_REQUIRE(req_log <= Ntt60::MAX_LOG_CAP,
                      "BlockWiedemannSolver163: Krylov length exceeds 2^20 NTT limit");
        Ntt60 ntt(n_mod, req_log);

        constexpr int MAX_ATTEMPTS = 3;
        for (int attempt = 0; attempt < MAX_ATTEMPTS; ++attempt) {
            auto t_total0 = std::chrono::steady_clock::now();
            const uint64_t attempt_seed = seed + uint64_t(attempt) * 0x9e3779b97f4a7c15ULL;

            if (verbose) {
                std::printf("  [BlockWiedemann NW=%d M=%d] N=%u, Krylov L=%d (%d total SpMVs, Eval ~%u SpMVs, threads=%d%s)\n",
                            NW, M_PROJ, N, L, NW * L, (N + NW - 1) / NW, nthreads_fast,
                            attempt > 0 ? ", retry" : "");
                std::fflush(stdout);
            }

            // Choose sparse U (M_PROJ coordinate indices) and sparse V (v_0 = b_A, v_1..v_{NW-1} = 4 random entries each)
            std::mt19937_64 rng(attempt_seed);
            std::vector<uint32_t> u_idx(M_PROJ);
            if (attempt == 0 || N < static_cast<uint32_t>(M_PROJ)) {
                for (int i = 0; i < M_PROJ; ++i) {
                    u_idx[i] = uint32_t((uint64_t(i) * N) / M_PROJ);
                }
            } else {
                for (int i = 0; i < M_PROJ; ++i) {
                    uint32_t cand = 0;
                    bool dup = true;
                    while (dup) {
                        cand = uint32_t(rng() % N);
                        dup = false;
                        for (int k = 0; k < i; ++k) {
                            if (u_idx[k] == cand) { dup = true; break; }
                        }
                    }
                    u_idx[i] = cand;
                }
            }

            std::vector<std::vector<std::pair<uint32_t, M259>>> V_sparse(NW);
            V_sparse[0] = mat.b_A_sparse;
            for (int j = 1; j < NW; ++j) {
                for (int k = 0; k < 4; ++k) {
                    uint32_t idx = uint32_t(rng() % N);
                    U320 v; v.w[0] = rng(); v.w[1] = rng(); v.w[2] = rng(); v.w[3] = rng(); v.w[4] = rng() & 7ULL;
                    v = U320::mod_reduce(v, n_mod);
                    if (v.is_zero()) v.w[0] = 1;
                    V_sparse[j].push_back({idx, M259{{v.w[0], v.w[1], v.w[2], v.w[3], v.w[4]}}});
                }
            }

            // Sequence storage: S[k][i][j] stored as PolyMat E (M_PROJ x D_DIM, len L):
            //   E[k][i][j] = S_k[i][j] for j < NW
            //   E[0][i][NW + i] = n - 1 (-I_M at lambda^0!)
            PolyMat E(M_PROJ, D_DIM, L);
            M259 neg1_std = ctx.sub_raw(ctx.mod, M259{{1, 0, 0, 0, 0}});
            for (int i = 0; i < M_PROJ; ++i) E.at(0, i, NW + i) = neg1_std;

            // Reusable dynamic work-stealing SpMV runner (for Phase 1B & Step 3)
            auto run_dyn_spmv_pool = [&](int T_pool, auto&& driver) {
                std::atomic<uint32_t> next_r{0};
                std::atomic<uint64_t> epoch{0};
                std::atomic<int> done{0};
                std::atomic<bool> stop{false};
                const M259* cur_in = nullptr;
                M259* cur_out = nullptr;
                M259 cur_ex[SquareMatrix163::EXTRA_ROWS];

                auto work = [&]() {
                    constexpr uint32_t TILE = 1024;
                    const M259* ex_arg = (mat.n_extra > 0) ? cur_ex : nullptr;
                    while (true) {
                        uint32_t r0 = next_r.fetch_add(TILE, std::memory_order_relaxed);
                        if (r0 >= N) break;
                        uint32_t r1 = std::min(r0 + TILE, N);
                        mat.spmv_A_range(ctx, cur_in, cur_out, r0, r1, ex_arg);
                    }
                };

                std::vector<std::thread> ths;
                ths.reserve(static_cast<size_t>(std::max(0, T_pool - 1)));
                struct PoolGuard {
                    std::atomic<bool>& st;
                    std::atomic<uint64_t>& ep;
                    std::vector<std::thread>& workers;
                    bool joined = false;
                    void shutdown() {
                        if (joined) return;
                        joined = true;
                        st.store(true, std::memory_order_relaxed);
                        ep.fetch_add(1, std::memory_order_release);
                        for (auto& th : workers) {
                            if (th.joinable()) th.join();
                        }
                    }
                    ~PoolGuard() { shutdown(); }
                } pool_guard{stop, epoch, ths, false};

                for (int t = 1; t < T_pool; ++t) {
                    ths.emplace_back([&]() {
                        uint64_t my_ep = 0;
                        while (true) {
                            uint32_t spins = 0;
                            while (epoch.load(std::memory_order_acquire) == my_ep) {
                                cpu_relax_backoff(spins);
                            }
                            my_ep = epoch.load(std::memory_order_relaxed);
                            if (stop.load(std::memory_order_relaxed)) break;
                            work();
                            done.fetch_add(1, std::memory_order_release);
                        }
                    });
                }

                auto do_spmv = [&](const M259* in, M259* out) {
                    cur_in = in;
                    cur_out = out;
                    if (mat.n_extra > 0) mat.eval_extra_rows(ctx, in, cur_ex);
                    next_r.store(0, std::memory_order_relaxed);
                    done.store(0, std::memory_order_relaxed);
                    epoch.fetch_add(1, std::memory_order_release);
                    work();
                    uint32_t spins = 0;
                    while (done.load(std::memory_order_acquire) < T_pool - 1) {
                        cpu_relax_backoff(spins);
                    }
                };

                driver(do_spmv);
                pool_guard.shutdown();
            };

            // --------------------------------------------------------------------
            // STEP 1: Krylov sequence generation S_k = U * A^k * V (k = 0..L-1)
            //   Phase 1A: Up to min(NW, nthreads) independent barrier-free streams
            //   Phase 1B: Remaining unfinished steps run on dynamic SpMV pool
            // --------------------------------------------------------------------
            auto t_k0 = std::chrono::steady_clock::now();
            std::vector<std::vector<M259>> v_cur(NW, std::vector<M259>(N, M259::zero()));
            std::vector<std::vector<M259>> v_nxt(NW, std::vector<M259>(N, M259::zero()));
            for (int j = 0; j < NW; ++j) {
                for (const auto& [idx, val] : V_sparse[j]) {
                    v_cur[j][idx] = ctx.add(v_cur[j][idx], val);
                }
                for (int i = 0; i < M_PROJ; ++i) E.at(0, i, j) = v_cur[j][u_idx[i]];
            }

            std::vector<int> step_done(NW, 1); // k = 0 already recorded!
            std::atomic<int> seqs_finished{0};
            std::atomic<bool> stop_1a{false};
            std::atomic<uint64_t> total_steps_1a{0};
            std::atomic<int> next_seq{0};
            const int n_1a = std::min(NW, nthreads_fast);
            const int handoff_thresh = (NW >= 12 && n_1a == NW) ? (NW / 2) : NW;

            {
                std::mutex exc_mtx;
                std::exception_ptr worker_exc = nullptr;
                std::vector<std::thread> ths;
                ths.reserve(static_cast<size_t>(n_1a));
                ThreadJoinGuard join_guard{ths, &stop_1a};
                for (int t = 0; t < n_1a; ++t) {
                    ths.emplace_back([&]() {
                        try {
                            while (!stop_1a.load(std::memory_order_relaxed)) {
                                int j = next_seq.fetch_add(1, std::memory_order_relaxed);
                                if (j >= NW) break;
                                for (int k = 1; k < L; ++k) {
                                    if (stop_1a.load(std::memory_order_relaxed)) break;
                                    mat.spmv_A_range(ctx, v_cur[j].data(), v_nxt[j].data(), 0, N);
                                    std::swap(v_cur[j], v_nxt[j]);
                                    for (int i = 0; i < M_PROJ; ++i) E.at(k, i, j) = v_cur[j][u_idx[i]];
                                    step_done[j] = k + 1;
                                    uint64_t tot = total_steps_1a.fetch_add(1, std::memory_order_relaxed) + 1;
                                    if (verbose && j == 0 && (k % 1000 == 0)) {
                                        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_k0).count();
                                        double rate = tot / std::max(el, 1e-6);
                                        double rem = (double(NW) * (L - 1) - tot) / std::max(rate, 1e-6);
                                        std::printf("  [BW Step 1A] seq0=%d/%d | total=%llu/%d (%.1fs, %.1f SpMVs/s, ETA %.0fs)\n",
                                                    k, L, (unsigned long long)tot, NW * (L - 1), el, rate, rem);
                                        std::fflush(stdout);
                                    }
                                }
                                if (step_done[j] == L) {
                                    int fin = seqs_finished.fetch_add(1, std::memory_order_acq_rel) + 1;
                                    if (fin >= handoff_thresh && handoff_thresh < NW) {
                                        stop_1a.store(true, std::memory_order_relaxed);
                                    }
                                }
                            }
                        } catch (...) {
                            stop_1a.store(true, std::memory_order_relaxed);
                            std::lock_guard<std::mutex> lk(exc_mtx);
                            if (!worker_exc) worker_exc = std::current_exception();
                        }
                    });
                }
                join_guard.join_all();
                if (worker_exc) std::rethrow_exception(worker_exc);
            }

            // Phase 1B: finish any sequences with step_done[j] < L using dynamic pool
            int rem_total = 0;
            for (int j = 0; j < NW; ++j) rem_total += (L - step_done[j]);
            if (rem_total > 0) {
                if (verbose) {
                    double t1a = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_k0).count();
                    std::printf("  [BW Step 1B] Phase 1A finished in %.1fs; finishing %d remaining SpMVs on %d threads...\n",
                                t1a, rem_total, nthreads_fast);
                    std::fflush(stdout);
                }
                run_dyn_spmv_pool(nthreads_fast, [&](auto&& do_spmv) {
                    for (int j = 0; j < NW; ++j) {
                        for (int k = step_done[j]; k < L; ++k) {
                            do_spmv(v_cur[j].data(), v_nxt[j].data());
                            std::swap(v_cur[j], v_nxt[j]);
                            for (int i = 0; i < M_PROJ; ++i) E.at(k, i, j) = v_cur[j][u_idx[i]];
                        }
                        step_done[j] = L;
                    }
                });
            }
            // Free Krylov vectors before PM-Basis to keep peak RAM tiny
            v_cur.clear(); v_cur.shrink_to_fit();
            v_nxt.clear(); v_nxt.shrink_to_fit();

            double t_step1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_k0).count();
            if (verbose) {
                std::printf("  [BW Step 1 DONE] %d SpMVs in %.2fs (%.1f SpMVs/s)\n",
                            NW * (L - 1), t_step1, (NW * (L - 1)) / std::max(t_step1, 1e-6));
                std::fflush(stdout);
            }

            // --------------------------------------------------------------------
            // STEP 2: Subquadratic Matrix Berlekamp-Massey (PM-Basis + 10-prime NTT)
            // --------------------------------------------------------------------
            auto t_bm0 = std::chrono::steady_clock::now();
            std::vector<int> init_delta(D_DIM, 0);
            for (int i = NW; i < D_DIM; ++i) init_delta[i] = 1; // guarantees deg(Q) < deg(F_tilde)

            auto [P, delta_out] = pm_basis(ctx, ntt, E, L, init_delta, /*nthreads=*/nthreads_fast, 0);

            // Select the NW columns with smallest shifted degree delta_out[c]
            std::vector<int> cols(D_DIM);
            for (int c = 0; c < D_DIM; ++c) cols[c] = c;
            std::sort(cols.begin(), cols.end(), [&](int a, int b) { return delta_out[a] < delta_out[b]; });

            int d_min = delta_out[cols[0]];
            int d_max = delta_out[cols[NW - 1]];
            int d_spurious = delta_out[cols[NW]];
            if (verbose) {
                double t_bm = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_bm0).count();
                std::printf("  [BW Step 2 DONE] PM-Basis in %.2fs | generator degs=[%d..%d], first spurious=%d\n",
                            t_bm, d_min, d_max, d_spurious);
                std::fflush(stdout);
            }
            if (d_max >= d_spurious || d_max >= P.len) {
                if (verbose) std::printf("  [WARN] Generator columns not separated (d_max=%d, spurious=%d); retrying...\n", d_max, d_spurious);
                continue;
            }

            // Extract leading-coefficient matrix F0[r][c] = P[delta_c][r][cols[c]] (reversed constant term!)
            std::vector<std::vector<M259>> F0(NW, std::vector<M259>(NW, M259::zero()));
            for (int c = 0; c < NW; ++c) {
                int col = cols[c];
                int dc = delta_out[col];
                CHAR3_REQUIRE(dc >= 0 && dc < P.len, "BlockWiedemann: invalid generator column degree");
                for (int r = 0; r < NW; ++r) F0[r][c] = P.at(dc, r, col);
            }

            // Solve F0 * u = e_0, then combine g_i = sum_{c=0}^{NW-1} u[c] * f^{(c)}_i  for i = 0..d_max
            std::vector<M259> u;
            if (!solve_nw_e0(ctx, F0, u)) {
                if (verbose) std::printf("  [WARN] Leading-coefficient matrix F0 singular; retrying with fresh seed...\n");
                continue;
            }
            std::vector<M259> u_mont(NW);
            for (int c = 0; c < NW; ++c) u_mont[c] = ctx.to_mont(u[c]);

            std::vector<std::array<M259, NW>> g_poly(static_cast<size_t>(d_max) + 1);
            for (int i = 0; i <= d_max; ++i) {
                for (int r = 0; r < NW; ++r) {
                    M259 acc = M259::zero();
                    for (int c = 0; c < NW; ++c) {
                        int col = cols[c];
                        int dc = delta_out[col];
                        if (i <= dc) {
                            M259 pval = P.at(dc - i, r, col);
                            if (!pval.is_zero()) acc = ctx.add(acc, ctx.mul(pval, u_mont[c]));
                        }
                    }
                    g_poly[i][r] = acc;
                }
            }
            // Verify g_0 == e_0 = [1, 0, ..., 0]^T
            M259 one_std{{1, 0, 0, 0, 0}};
            CHAR3_REQUIRE(g_poly[0][0] == one_std, "BlockWiedemann: g_0[0] != 1");
            for (int r = 1; r < NW; ++r) {
                CHAR3_REQUIRE(g_poly[0][r].is_zero(), "BlockWiedemann: g_0[r] != 0");
            }

            // Quick algebraic sanity check: verify sum_{i=0}^{d_max} S_{r + i} * g_i == 0 for r = 0..5
            for (int r = 0; r < std::min(6, L - d_max); ++r) {
                for (int row = 0; row < M_PROJ; ++row) {
                    M259 acc = M259::zero();
                    for (int i = 0; i <= d_max; ++i) {
                        for (int j = 0; j < NW; ++j) {
                            if (!g_poly[i][j].is_zero()) {
                                acc = ctx.add(acc, ctx.mul(E.at(r + i, row, j), ctx.to_mont(g_poly[i][j])));
                            }
                        }
                    }
                    CHAR3_REQUIRE(acc.is_zero(), "BlockWiedemann: generator failed Hankel check S*g == 0");
                }
            }
            if (verbose) {
                std::printf("  [PASS] Verified g_0 == e_0 and Hankel check sum S_{r+i}*g_i == 0!\n");
                std::fflush(stdout);
            }

            // --------------------------------------------------------------------
            // STEP 3: Horner Evaluation x = -sum_{i=1}^{d_max} A^{i-1} * (V * g_i)
            // --------------------------------------------------------------------
            auto t_ev0 = std::chrono::steady_clock::now();
            std::vector<M259> x_cur(N, M259::zero()), x_nxt(N, M259::zero());

            auto add_Vg = [&](std::vector<M259>& vec, int deg_i) {
                for (int j = 0; j < NW; ++j) {
                    M259 gj = g_poly[deg_i][j];
                    if (gj.is_zero()) continue;
                    M259 gj_m = ctx.to_mont(gj);
                    for (const auto& [idx, val] : V_sparse[j]) {
                        vec[idx] = ctx.add(vec[idx], ctx.mul(val, gj_m));
                    }
                }
            };

            if (d_max > 0) {
                add_Vg(x_cur, d_max);
                if (d_max > 1) {
                    run_dyn_spmv_pool(nthreads_fast, [&](auto&& do_spmv) {
                        for (int i = d_max - 1; i >= 1; --i) {
                            do_spmv(x_cur.data(), x_nxt.data());
                            std::swap(x_cur, x_nxt);
                            add_Vg(x_cur, i);
                            if (verbose && ((d_max - i) % 1500 == 0)) {
                                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ev0).count();
                                std::printf("  [BW Step 3] Horner %d / %d (%.1fs, %.1f SpMVs/s)\n",
                                            d_max - i, d_max - 1, el, (d_max - i) / std::max(el, 1e-6));
                                std::fflush(stdout);
                            }
                        }
                    });
                }
                // Negate: A * (-x_cur) == V * g_0 == b_A
                for (uint32_t c = 0; c < N; ++c) x_cur[c] = ctx.neg(x_cur[c]);
            }

            double t_ev = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ev0).count();
            double t_all = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_total0).count();
            if (verbose) {
                std::printf("  [BW Step 3 DONE] Horner eval in %.2fs (%.1f SpMVs/s) | TOTAL WALL: %.2fs\n",
                            t_ev, std::max(0, d_max - 1) / std::max(t_ev, 1e-6), t_all);
                std::fflush(stdout);
            }

            // Verify ALL N + n_extra original equations M_all * x == b_base mod n
            uint32_t bad = mat.verify_all_equations(ctx, x_cur);
            if (bad != 0) {
                std::printf("  [WARN] Block Wiedemann attempt %d failed %u / %u equations; retrying...\n",
                            attempt + 1, bad, N + mat.n_extra);
                continue;
            }
            if (verbose) {
                std::printf("  [PASS] Verified ALL %u original matrix equations M_all * x == b mod 259-bit n!\n",
                            N + mat.n_extra);
                std::fflush(stdout);
            }

            std::vector<U320> full_logs(N + 1);
            for (uint32_t oid = 0; oid <= N; ++oid) {
                if (oid == mat.pinned_col) {
                    full_logs[oid] = U320(1);
                } else {
                    uint32_t col = (oid < mat.pinned_col) ? oid : (oid - 1u);
                    U320 uval;
                    for (int k = 0; k < 5; ++k) uval.w[k] = x_cur[col].w[k];
                    full_logs[oid] = uval;
                }
            }
            return full_logs;
        }
        throw std::runtime_error("BlockWiedemannSolver163: failed to solve system after all retry attempts");
    }
};

} // namespace char3
