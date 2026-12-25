#pragma once

#include "frob_rep.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace char3 {

// ============================================================================
// Fast 3-limb Montgomery arithmetic modulo 151-bit prime n (char3-97)
//   R = 2^192, n < 2^151 => 41 spare top bits!
//   Supports unreduced inputs a < 2^191 directly in mont_mul(a, b) (for b < n)!
// ============================================================================
struct M151 {
    uint64_t w[3]{};

    static constexpr M151 zero() { return M151{{0, 0, 0}}; }
    bool is_zero() const { return (w[0] | w[1] | w[2]) == 0; }
    bool operator==(const M151& o) const { return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2]; }
    bool operator!=(const M151& o) const { return !(*this == o); }

    // Unreduced 192-bit addition (safe for up to 2^40 summands < n!)
    inline void add_unreduced(const M151& o) {
        unsigned __int128 c = static_cast<unsigned __int128>(w[0]) + o.w[0];
        w[0] = static_cast<uint64_t>(c);
        c = (c >> 64) + w[1] + o.w[1];
        w[1] = static_cast<uint64_t>(c);
        w[2] += static_cast<uint64_t>(c >> 64) + o.w[2];
    }

    // Unreduced 192-bit subtraction (requires *this >= o)
    inline void sub_unreduced(const M151& o) {
        unsigned __int128 b0 = static_cast<unsigned __int128>(w[0]) - o.w[0];
        w[0] = static_cast<uint64_t>(b0);
        uint64_t br = static_cast<uint64_t>(b0 >> 127);
        unsigned __int128 b1 = static_cast<unsigned __int128>(w[1]) - o.w[1] - br;
        w[1] = static_cast<uint64_t>(b1);
        br = static_cast<uint64_t>(b1 >> 127);
        w[2] -= o.w[2] + br;
    }

    static inline M151 mul_u64_unreduced(const M151& a, uint64_t k) {
        M151 r;
        unsigned __int128 c = static_cast<unsigned __int128>(a.w[0]) * k;
        r.w[0] = static_cast<uint64_t>(c);
        c = static_cast<unsigned __int128>(a.w[1]) * k + (c >> 64);
        r.w[1] = static_cast<uint64_t>(c);
        r.w[2] = a.w[2] * k + static_cast<uint64_t>(c >> 64);
        return r;
    }
};

struct Mod151Ctx {
    M151 mod;        // n
    uint64_t n0_inv; // -n^(-1) mod 2^64
    M151 r1;         // R mod n
    M151 r2;         // R^2 mod n

    explicit Mod151Ctx(const U320& n_u320) {
        assert(n_u320.w[3] == 0 && n_u320.w[4] == 0);
        assert(n_u320.bit_length() <= 155);
        mod.w[0] = n_u320.w[0];
        mod.w[1] = n_u320.w[1];
        mod.w[2] = n_u320.w[2];

        // Compute -n^(-1) mod 2^64 via Newton's method
        uint64_t inv = 1;
        for (int i = 0; i < 6; ++i) inv *= 2u - mod.w[0] * inv;
        n0_inv = ~inv + 1u; // -inv mod 2^64
        assert(n0_inv * mod.w[0] == ~uint64_t(0)); // == -1 mod 2^64

        // Compute R = 2^192 mod n and R^2 = 2^384 mod n
        U320 cur(1);
        for (int i = 0; i < 192; ++i) cur = U320::add_mod(cur, cur, n_u320);
        r1 = {{cur.w[0], cur.w[1], cur.w[2]}};
        for (int i = 0; i < 192; ++i) cur = U320::add_mod(cur, cur, n_u320);
        r2 = {{cur.w[0], cur.w[1], cur.w[2]}};
    }

    inline bool ge_mod(const M151& a) const {
        if (a.w[2] != mod.w[2]) return a.w[2] > mod.w[2];
        if (a.w[1] != mod.w[1]) return a.w[1] > mod.w[1];
        return a.w[0] >= mod.w[0];
    }

    inline M151 sub_raw(const M151& a, const M151& b) const {
        M151 r;
        uint64_t br = 0;
        for (int i = 0; i < 3; ++i) {
            unsigned __int128 ai = a.w[i];
            unsigned __int128 bi = static_cast<unsigned __int128>(b.w[i]) + br;
            if (ai < bi) {
                r.w[i] = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) + ai - bi);
                br = 1;
            } else {
                r.w[i] = static_cast<uint64_t>(ai - bi);
                br = 0;
            }
        }
        return r;
    }

    inline M151 add(const M151& a, const M151& b) const {
        M151 r = a;
        r.add_unreduced(b);
        if (ge_mod(r)) r = sub_raw(r, mod);
        return r;
    }

    inline M151 sub(const M151& a, const M151& b) const {
        if (a.w[2] > b.w[2] ||
            (a.w[2] == b.w[2] && (a.w[1] > b.w[1] || (a.w[1] == b.w[1] && a.w[0] >= b.w[0])))) {
            return sub_raw(a, b);
        }
        M151 t = a;
        t.add_unreduced(mod);
        return sub_raw(t, b);
    }

    inline M151 neg(const M151& a) const {
        if (a.is_zero()) return a;
        return sub_raw(mod, a);
    }

    // CIOS 3-limb Montgomery multiplication: computes a * b * R^(-1) mod n
    // Valid for ANY a < 2^191 and b < n (since (a*b + m*n)/R < 2n)!
    inline M151 mul(const M151& a, const M151& b) const {
        uint64_t t[4] = {0, 0, 0, 0};
        for (int i = 0; i < 3; ++i) {
            unsigned __int128 c = 0;
            uint64_t bi = b.w[i];
            c = static_cast<unsigned __int128>(a.w[0]) * bi + t[0];
            t[0] = static_cast<uint64_t>(c);
            c = static_cast<unsigned __int128>(a.w[1]) * bi + t[1] + (c >> 64);
            t[1] = static_cast<uint64_t>(c);
            c = static_cast<unsigned __int128>(a.w[2]) * bi + t[2] + (c >> 64);
            t[2] = static_cast<uint64_t>(c);
            uint64_t t3_hi = static_cast<uint64_t>(c >> 64) + t[3];

            uint64_t m = t[0] * n0_inv;
            c = static_cast<unsigned __int128>(m) * mod.w[0] + t[0];
            c = static_cast<unsigned __int128>(m) * mod.w[1] + t[1] + (c >> 64);
            t[0] = static_cast<uint64_t>(c);
            c = static_cast<unsigned __int128>(m) * mod.w[2] + t[2] + (c >> 64);
            t[1] = static_cast<uint64_t>(c);
            c = static_cast<unsigned __int128>(t3_hi) + (c >> 64);
            t[2] = static_cast<uint64_t>(c);
            t[3] = static_cast<uint64_t>(c >> 64);
        }
        M151 res{{t[0], t[1], t[2]}};
        if (t[3] || ge_mod(res)) res = sub_raw(res, mod);
        return res;
    }

    inline M151 to_mont(const M151& a) const { return mul(a, r2); }
    inline M151 to_mont_u64(uint64_t v) const { return mul(M151{{v, 0, 0}}, r2); }
    inline M151 to_mont(const U320& a) const { return mul(M151{{a.w[0], a.w[1], a.w[2]}}, r2); }

    inline M151 from_mont(const M151& a) const { return mul(a, M151{{1, 0, 0}}); }
    inline U320 to_u320(const M151& a) const {
        M151 s = from_mont(a);
        U320 r;
        r.w[0] = s.w[0]; r.w[1] = s.w[1]; r.w[2] = s.w[2];
        return r;
    }

    M151 pow(M151 base, const U320& exp) const {
        M151 res = r1;
        int bits = exp.bit_length();
        for (int i = bits - 1; i >= 0; --i) {
            res = mul(res, res);
            if (exp.get_bit(i)) res = mul(res, base);
        }
        return res;
    }

    M151 inv(const M151& a) const {
        assert(!a.is_zero());
        U320 n_u;
        n_u.w[0] = mod.w[0]; n_u.w[1] = mod.w[1]; n_u.w[2] = mod.w[2];
        return pow(a, U320::sub(n_u, U320(2)));
    }
};

// ============================================================================
// Galois-Folded Sparse Matrix with Add-Only 3-Bucket SpMV (Forward & Transpose)
//
// Each packed entry encodes:
//   bits [31..3]: column index (for CSR) or row index (for CSC)
//   bits [2..1] : bucket in {0, 1, 2} (multipliers 1, c1=3^97, c2=3^194)
//   bit  [0]    : sign (0 => +, 1 => -)
// ============================================================================
struct FoldedSparseMatrix {
    uint32_t nrows = 0;
    uint32_t ncols = 0; // = num_orbits - 1 (column 0 is pinned to x_0 = 1 and moved to RHS b!)
    uint32_t pinned_col = 0;

    // CSR for forward M_1 * v (separated into LHS weight +-1 and RHS weight -+81)
    std::vector<uint32_t> lhs_row_ptr;
    std::vector<uint32_t> lhs_entries;
    std::vector<uint32_t> rhs_row_ptr;
    std::vector<uint32_t> rhs_entries;

    // CSC for transpose M_1^T * u (separated into LHS weight +-1 and RHS weight -+81)
    std::vector<uint32_t> lhs_col_ptr;
    std::vector<uint32_t> lhs_csc;
    std::vector<uint32_t> rhs_col_ptr;
    std::vector<uint32_t> rhs_csc;

    // RHS vector b = -M[:, pinned_col] (in Montgomery form)
    std::vector<M151> b_vec;

    // Bucket multipliers in Montgomery form:
    //   c_mont[0..2] = {1, c1, c2} * R mod n
    //   c81_mont[0..2] = {-81, -81*c1, -81*c2} * R mod n
    M151 c_mont[3];
    M151 c81_mont[3];
    M151 fwd_bias_mod{};
    M151 tr_bias_mod{};
    M151 red151_lo[256]{};
    M151 red151_mid[256]{};

    inline M151 fast_reduce_151(const Mod151Ctx& ctx, M151 x) const {
        uint64_t hi = x.w[2] >> 23;
        if (__builtin_expect(hi >= 65536ULL, 0)) {
            return ctx.mul(x, ctx.r1);
        }
        x.w[2] &= (uint64_t(1) << 23) - 1;
        x.add_unreduced(red151_lo[hi & 255u]);
        x.add_unreduced(red151_mid[hi >> 8]);
        while (ctx.ge_mod(x)) x = ctx.sub_raw(x, ctx.mod);
        return x;
    }

    static inline uint32_t pack_entry(uint32_t idx, uint8_t bucket, int8_t sign) {
        return (idx << 3) | (static_cast<uint32_t>(bucket & 3u) << 1) | (sign < 0 ? 1u : 0u);
    }

    void build_from_relations(
        const Char3_97FrobRep& rep,
        const std::vector<Char3_97FrobRep::RawRelation>& rels,
        const Mod151Ctx& ctx,
        uint32_t pin_col = 0) {
        CHAR3_REQUIRE(rep.num_orbits >= 2 && pin_col < rep.num_orbits,
                      "char3-97: invalid pin_col for relation matrix");
        CHAR3_REQUIRE(!rels.empty(), "char3-97: empty relation set");
        pinned_col = pin_col;
        nrows = static_cast<uint32_t>(rels.size());
        ncols = rep.num_orbits - 1;

        c_mont[0] = ctx.r1;
        c_mont[1] = ctx.to_mont(rep.c1_mod_n);
        c_mont[2] = ctx.to_mont(rep.c2_mod_n);
        M151 neg81 = ctx.neg(ctx.to_mont_u64(81));
        for (int b = 0; b < 3; ++b) c81_mont[b] = ctx.mul(neg81, c_mont[b]);
        CHAR3_REQUIRE(ctx.sub(ctx.add(c_mont[0], c_mont[2]), c_mont[1]).is_zero(),
                      "char3-97: expected 1 - c1 + c2 == 0 mod n");
        fwd_bias_mod = M151::mul_u64_unreduced(ctx.mod, 512);
        {
            U320 p151(1);
            for (int i = 0; i < 151; ++i) p151 = U320::add_mod(p151, p151, rep.n_mod);
            U320 cur(0);
            for (int k = 0; k < 256; ++k) {
                red151_lo[k] = M151{{cur.w[0], cur.w[1], cur.w[2]}};
                cur = U320::add_mod(cur, p151, rep.n_mod);
            }
            U320 step = cur;
            cur = U320(0);
            for (int k = 0; k < 256; ++k) {
                red151_mid[k] = M151{{cur.w[0], cur.w[1], cur.w[2]}};
                cur = U320::add_mod(cur, step, rep.n_mod);
            }
        }

        lhs_row_ptr.assign(nrows + 1, 0);
        rhs_row_ptr.assign(nrows + 1, 0);
        lhs_entries.clear();
        rhs_entries.clear();
        lhs_entries.reserve(size_t(nrows) * 82);
        rhs_entries.reserve(size_t(nrows) * 3);
        b_vec.assign(nrows, M151::zero());

        std::vector<uint32_t> lhs_col_cnt(ncols, 0);
        std::vector<uint32_t> rhs_col_cnt(ncols, 0);

        for (uint32_t r = 0; r < nrows; ++r) {
            const auto& rel = rels[r];
            lhs_row_ptr[r] = static_cast<uint32_t>(lhs_entries.size());
            rhs_row_ptr[r] = static_cast<uint32_t>(rhs_entries.size());

            M151 pin_acc = M151::zero();
            // LHS: +1 * log(X - r_i)
            for (int i = 0; i < 82; ++i) {
                uint32_t a = rel.lhs_roots[i];
                int32_t oid = rep.orbit_id[a];
                if (oid < 0) continue; // log == 0 mod n
                uint8_t bk = rep.orbit_bucket[a];
                int8_t sg = rep.orbit_sign[a];
                if (static_cast<uint32_t>(oid) == pinned_col) {
                    M151 term = (sg > 0) ? c_mont[bk] : ctx.neg(c_mont[bk]);
                    pin_acc = ctx.add(pin_acc, term);
                } else {
                    uint32_t col = (static_cast<uint32_t>(oid) < pinned_col)
                                       ? static_cast<uint32_t>(oid)
                                       : (static_cast<uint32_t>(oid) - 1u);
                    lhs_entries.push_back(pack_entry(col, bk, sg));
                    ++lhs_col_cnt[col];
                }
            }
            // RHS: -81 * log(X - beta_j^(1/81))
            for (int j = 0; j < 3; ++j) {
                uint32_t a = rel.rhs_roots[j];
                int32_t oid = rep.orbit_id[a];
                if (oid < 0) continue;
                uint8_t bk = rep.orbit_bucket[a];
                int8_t sg = rep.orbit_sign[a];
                if (static_cast<uint32_t>(oid) == pinned_col) {
                    M151 term = (sg > 0) ? c81_mont[bk] : ctx.neg(c81_mont[bk]);
                    pin_acc = ctx.add(pin_acc, term);
                } else {
                    uint32_t col = (static_cast<uint32_t>(oid) < pinned_col)
                                       ? static_cast<uint32_t>(oid)
                                       : (static_cast<uint32_t>(oid) - 1u);
                    rhs_entries.push_back(pack_entry(col, bk, sg));
                    ++rhs_col_cnt[col];
                }
            }
            b_vec[r] = ctx.neg(pin_acc); // M_1 * x = -M[:, pin_col] * 1
        }
        lhs_row_ptr[nrows] = static_cast<uint32_t>(lhs_entries.size());
        rhs_row_ptr[nrows] = static_cast<uint32_t>(rhs_entries.size());

        // Check every column has at least 1 entry and b_vec is nonzero
        uint32_t min_deg = UINT32_MAX;
        uint64_t max_tr_neg = 0;
        for (uint32_t c = 0; c < ncols; ++c) {
            uint32_t deg = lhs_col_cnt[c] + rhs_col_cnt[c];
            if (deg < min_deg) min_deg = deg;
            uint64_t wdeg = uint64_t(lhs_col_cnt[c]) + 81ULL * uint64_t(rhs_col_cnt[c]);
            if (wdeg > max_tr_neg) max_tr_neg = wdeg;
        }
        CHAR3_REQUIRE(min_deg > 0, "char3-97: uncovered orbit column in relation matrix");
        CHAR3_REQUIRE(max_tr_neg < (uint64_t(1) << 35), "char3-97: column degree exceeds bias headroom");
        tr_bias_mod = M151::mul_u64_unreduced(ctx.mod, max_tr_neg + 16);
        bool b_nonzero = false;
        for (const auto& bv : b_vec) {
            if (!bv.is_zero()) { b_nonzero = true; break; }
        }
        CHAR3_REQUIRE(b_nonzero, "char3-97: pinned column produced all-zero RHS");

        // Build CSC transpose
        lhs_col_ptr.assign(ncols + 1, 0);
        rhs_col_ptr.assign(ncols + 1, 0);
        for (uint32_t c = 0; c < ncols; ++c) {
            lhs_col_ptr[c + 1] = lhs_col_ptr[c] + lhs_col_cnt[c];
            rhs_col_ptr[c + 1] = rhs_col_ptr[c] + rhs_col_cnt[c];
        }
        lhs_csc.resize(lhs_entries.size());
        rhs_csc.resize(rhs_entries.size());
        auto lhs_cur = lhs_col_ptr;
        auto rhs_cur = rhs_col_ptr;
        for (uint32_t r = 0; r < nrows; ++r) {
            for (uint32_t p = lhs_row_ptr[r]; p < lhs_row_ptr[r + 1]; ++p) {
                uint32_t e = lhs_entries[p];
                uint32_t col = e >> 3;
                uint32_t meta = e & 7u;
                lhs_csc[lhs_cur[col]++] = (r << 3) | meta;
            }
            for (uint32_t p = rhs_row_ptr[r]; p < rhs_row_ptr[r + 1]; ++p) {
                uint32_t e = rhs_entries[p];
                uint32_t col = e >> 3;
                uint32_t meta = e & 7u;
                rhs_csc[rhs_cur[col]++] = (r << 3) | meta;
            }
        }
    }

    // Forward chunk: compute out[r] = (M_1 * v)[r] for r in [r0, r1)
    // Uses 1 - c1 + c2 == 0 mod n (c2 == c1 - 1) to fold 6 buckets into 1 Montgomery mul + 1 fast_reduce_151!
    inline void spmv_fwd_range(
        const Mod151Ctx& ctx, const M151* v, M151* out, uint32_t r0, uint32_t r1) const {
        for (uint32_t r = r0; r < r1; ++r) {
            M151 lpos[3] = {}, lneg[3] = {};
            for (uint32_t p = lhs_row_ptr[r], pe = lhs_row_ptr[r + 1]; p < pe; ++p) {
                uint32_t e = lhs_entries[p];
                uint32_t col = e >> 3;
                uint32_t bk = (e >> 1) & 3u;
                if (e & 1u) lneg[bk].add_unreduced(v[col]);
                else lpos[bk].add_unreduced(v[col]);
            }
            M151 d0 = lpos[0];
            d0.add_unreduced(lneg[2]);
            d0.add_unreduced(fwd_bias_mod);
            M151 n0 = lneg[0];
            n0.add_unreduced(lpos[2]);

            M151 d1 = lpos[1];
            d1.add_unreduced(lpos[2]);
            d1.add_unreduced(fwd_bias_mod);
            M151 n1 = lneg[1];
            n1.add_unreduced(lneg[2]);

            uint32_t rp = rhs_row_ptr[r], rpe = rhs_row_ptr[r + 1];
            if (rp < rpe) {
                M151 rpos[3] = {}, rneg[3] = {};
                for (; rp < rpe; ++rp) {
                    uint32_t e = rhs_entries[rp];
                    uint32_t col = e >> 3;
                    uint32_t bk = (e >> 1) & 3u;
                    if (e & 1u) rneg[bk].add_unreduced(v[col]);
                    else rpos[bk].add_unreduced(v[col]);
                }
                M151 rp20 = rpos[2]; rp20.add_unreduced(rneg[0]);
                M151 rn02 = rpos[0]; rn02.add_unreduced(rneg[2]);
                d0.add_unreduced(M151::mul_u64_unreduced(rp20, 81));
                n0.add_unreduced(M151::mul_u64_unreduced(rn02, 81));

                M151 rn12 = rneg[1]; rn12.add_unreduced(rneg[2]);
                M151 rp12 = rpos[1]; rp12.add_unreduced(rpos[2]);
                d1.add_unreduced(M151::mul_u64_unreduced(rn12, 81));
                n1.add_unreduced(M151::mul_u64_unreduced(rp12, 81));
            }
            d0.sub_unreduced(n0);
            d1.sub_unreduced(n1);
            out[r] = ctx.add(fast_reduce_151(ctx, d0), ctx.mul(d1, c_mont[1]));
        }
    }

    // Transpose chunk: compute out[c] = (M_1^T * u)[c] for c in [c0, c1)
    // where u_scaled[r] = {u[r], c1*u[r], c2*u[r]} (already multiplied by diagonal D[r]!)
    inline void spmv_tr_range(
        const Mod151Ctx& ctx,
        const M151* u_scaled, // length 3 * nrows: u_scaled[3*r + bk]
        M151* out,
        uint32_t c0,
        uint32_t c1) const {
        for (uint32_t c = c0; c < c1; ++c) {
            M151 acc_pos = tr_bias_mod, acc_neg = M151::zero();
            for (uint32_t p = lhs_col_ptr[c], pe = lhs_col_ptr[c + 1]; p < pe; ++p) {
                uint32_t e = lhs_csc[p];
                uint32_t r = e >> 3;
                uint32_t bk = (e >> 1) & 3u;
                if (e & 1u) acc_neg.add_unreduced(u_scaled[3 * r + bk]);
                else acc_pos.add_unreduced(u_scaled[3 * r + bk]);
            }
            uint32_t rp = rhs_col_ptr[c], rpe = rhs_col_ptr[c + 1];
            if (rp < rpe) {
                M151 rpos = M151::zero(), rneg = M151::zero();
                for (; rp < rpe; ++rp) {
                    uint32_t e = rhs_csc[rp];
                    uint32_t r = e >> 3;
                    uint32_t bk = (e >> 1) & 3u;
                    if (e & 1u) rneg.add_unreduced(u_scaled[3 * r + bk]);
                    else rpos.add_unreduced(u_scaled[3 * r + bk]);
                }
                acc_pos.add_unreduced(M151::mul_u64_unreduced(rneg, 81));
                acc_neg.add_unreduced(M151::mul_u64_unreduced(rpos, 81));
            }
            acc_pos.sub_unreduced(acc_neg);
            out[c] = fast_reduce_151(ctx, acc_pos);
        }
    }
};

// ============================================================================
// Multi-threaded Conjugate Gradient solver for (M_1^T D M_1) x = M_1^T D b mod n
// ============================================================================
struct ParallelCGSolver {
    static std::vector<U320> solve(
        const FoldedSparseMatrix& mat,
        const Mod151Ctx& ctx,
        int nthreads = 0,
        uint64_t seed = 0x5eed123456789abcULL,
        bool verbose = true) {
        if (nthreads <= 0) {
            nthreads = static_cast<int>(std::thread::hardware_concurrency());
            if (nthreads < 1) nthreads = 1;
            if (nthreads > 10) nthreads = 10; // avoid oversubscribing E-cores / barrier contention
        }

        const uint32_t R = mat.nrows;
        const uint32_t N = mat.ncols;

        // Random diagonal preconditioner D[r] in F_n^*
        std::mt19937_64 rng(seed);
        std::vector<M151> D(R);
        for (uint32_t r = 0; r < R; ++r) {
            U320 dv;
            dv.w[0] = rng();
            dv.w[1] = rng();
            dv.w[2] = rng() & ((uint64_t(1) << 20) - 1);
            if (dv.is_zero()) dv.w[0] = 1;
            D[r] = ctx.to_mont(dv);
        }

        // Buffers
        std::vector<M151> x(N, M151::zero());
        std::vector<M151> r_vec(N, M151::zero());
        std::vector<M151> p_vec(N, M151::zero());
        std::vector<M151> q_vec(N, M151::zero());
        std::vector<M151> tmp_r(R, M151::zero());
        std::vector<M151> u_scaled(size_t(3) * R, M151::zero());

        // Compute y = M_1^T D b
        for (uint32_t r = 0; r < R; ++r) {
            M151 db = ctx.mul(D[r], mat.b_vec[r]);
            u_scaled[3 * r + 0] = db;
            u_scaled[3 * r + 1] = ctx.mul(db, mat.c_mont[1]);
            u_scaled[3 * r + 2] = ctx.sub(u_scaled[3 * r + 1], db);
        }
        mat.spmv_tr_range(ctx, u_scaled.data(), r_vec.data(), 0, N);
        p_vec = r_vec;

        // Worker pool with low-latency atomic spin/yield barrier
        enum class Phase : int { IDLE = 0, FWD = 1, TR = 2, UPDATE_XR = 3, UPDATE_P = 4, STOP = 5 };
        std::atomic<uint64_t> epoch{0};
        std::atomic<int> phase{static_cast<int>(Phase::IDLE)};
        std::atomic<int> done_cnt{0};

        // Shared scalars for vector updates
        M151 cur_alpha{}, cur_beta{};
        std::vector<M151> partial_dot(nthreads, M151::zero());

        auto worker_fn = [&](int tid) {
            uint32_t r0 = (uint64_t(R) * tid) / nthreads;
            uint32_t r1 = (uint64_t(R) * (tid + 1)) / nthreads;
            uint32_t c0 = (uint64_t(N) * tid) / nthreads;
            uint32_t c1 = (uint64_t(N) * (tid + 1)) / nthreads;

            uint64_t my_epoch = 0;
            while (true) {
                uint32_t spins = 0;
                while (epoch.load(std::memory_order_acquire) == my_epoch) {
                    cpu_relax_backoff(spins);
                }
                my_epoch = epoch.load(std::memory_order_relaxed);
                Phase ph = static_cast<Phase>(phase.load(std::memory_order_relaxed));
                if (ph == Phase::STOP) break;

                if (ph == Phase::FWD) {
                    mat.spmv_fwd_range(ctx, p_vec.data(), tmp_r.data(), r0, r1);
                    for (uint32_t r = r0; r < r1; ++r) {
                        M151 du = ctx.mul(D[r], tmp_r[r]);
                        u_scaled[3 * r + 0] = du;
                        u_scaled[3 * r + 1] = ctx.mul(du, mat.c_mont[1]);
                        u_scaled[3 * r + 2] = ctx.sub(u_scaled[3 * r + 1], du);
                    }
                } else if (ph == Phase::TR) {
                    mat.spmv_tr_range(ctx, u_scaled.data(), q_vec.data(), c0, c1);
                    M151 acc = M151::zero();
                    for (uint32_t c = c0; c < c1; ++c) {
                        acc.add_unreduced(ctx.mul(p_vec[c], q_vec[c]));
                    }
                    partial_dot[tid] = ctx.mul(acc, ctx.r1);
                } else if (ph == Phase::UPDATE_XR) {
                    M151 acc = M151::zero();
                    M151 a = cur_alpha;
                    for (uint32_t c = c0; c < c1; ++c) {
                        x[c] = ctx.add(x[c], ctx.mul(a, p_vec[c]));
                        M151 rc = ctx.sub(r_vec[c], ctx.mul(a, q_vec[c]));
                        r_vec[c] = rc;
                        acc.add_unreduced(ctx.mul(rc, rc));
                    }
                    partial_dot[tid] = ctx.mul(acc, ctx.r1);
                } else if (ph == Phase::UPDATE_P) {
                    M151 b = cur_beta;
                    for (uint32_t c = c0; c < c1; ++c) {
                        p_vec[c] = ctx.add(r_vec[c], ctx.mul(b, p_vec[c]));
                    }
                }

                done_cnt.fetch_add(1, std::memory_order_release);
            }
        };

        std::vector<std::thread> threads;
        threads.reserve(nthreads - 1);
        struct WorkerGuard {
            std::atomic<int>& ph;
            std::atomic<uint64_t>& ep;
            std::vector<std::thread>& ths;
            bool stopped = false;
            void stop() {
                if (stopped) return;
                stopped = true;
                ph.store(static_cast<int>(Phase::STOP), std::memory_order_relaxed);
                ep.fetch_add(1, std::memory_order_release);
                for (auto& th : ths) {
                    if (th.joinable()) th.join();
                }
            }
            ~WorkerGuard() { stop(); }
        } worker_guard{phase, epoch, threads, false};
        for (int t = 1; t < nthreads; ++t) threads.emplace_back(worker_fn, t);

        auto run_phase = [&](Phase ph) {
            done_cnt.store(0, std::memory_order_relaxed);
            phase.store(static_cast<int>(ph), std::memory_order_relaxed);
            epoch.fetch_add(1, std::memory_order_release);
            // Main thread executes tid = 0 work
            uint32_t r0 = 0, r1 = R / nthreads;
            uint32_t c0 = 0, c1 = N / nthreads;
            if (ph == Phase::FWD) {
                mat.spmv_fwd_range(ctx, p_vec.data(), tmp_r.data(), r0, r1);
                for (uint32_t r = r0; r < r1; ++r) {
                    M151 du = ctx.mul(D[r], tmp_r[r]);
                    u_scaled[3 * r + 0] = du;
                    u_scaled[3 * r + 1] = ctx.mul(du, mat.c_mont[1]);
                    u_scaled[3 * r + 2] = ctx.sub(u_scaled[3 * r + 1], du);
                }
            } else if (ph == Phase::TR) {
                mat.spmv_tr_range(ctx, u_scaled.data(), q_vec.data(), c0, c1);
                M151 acc = M151::zero();
                for (uint32_t c = c0; c < c1; ++c) acc.add_unreduced(ctx.mul(p_vec[c], q_vec[c]));
                partial_dot[0] = ctx.mul(acc, ctx.r1);
            } else if (ph == Phase::UPDATE_XR) {
                M151 acc = M151::zero();
                M151 a = cur_alpha;
                for (uint32_t c = c0; c < c1; ++c) {
                    x[c] = ctx.add(x[c], ctx.mul(a, p_vec[c]));
                    M151 rc = ctx.sub(r_vec[c], ctx.mul(a, q_vec[c]));
                    r_vec[c] = rc;
                    acc.add_unreduced(ctx.mul(rc, rc));
                }
                partial_dot[0] = ctx.mul(acc, ctx.r1);
            } else if (ph == Phase::UPDATE_P) {
                M151 b = cur_beta;
                for (uint32_t c = c0; c < c1; ++c) {
                    p_vec[c] = ctx.add(r_vec[c], ctx.mul(b, p_vec[c]));
                }
            }
            uint32_t spins = 0;
            while (done_cnt.load(std::memory_order_acquire) < nthreads - 1) {
                cpu_relax_backoff(spins);
            }
        };

        // Initial rho = r_vec^T r_vec
        M151 rho = M151::zero();
        for (uint32_t c = 0; c < N; ++c) rho = ctx.add(rho, ctx.mul(r_vec[c], r_vec[c]));

        auto t_start = std::chrono::steady_clock::now();
        uint32_t max_iters = N + 4;
        uint32_t it = 0;
        for (; it < max_iters; ++it) {
            if (rho.is_zero()) break;
            run_phase(Phase::FWD);
            run_phase(Phase::TR);

            M151 delta = M151::zero();
            for (int t = 0; t < nthreads; ++t) delta = ctx.add(delta, partial_dot[t]);
            CHAR3_REQUIRE(!delta.is_zero(),
                          "char3-97 CG: self-orthogonal breakdown; retry with different seed");

            cur_alpha = ctx.mul(rho, ctx.inv(delta));
            run_phase(Phase::UPDATE_XR);

            M151 rho_new = M151::zero();
            for (int t = 0; t < nthreads; ++t) rho_new = ctx.add(rho_new, partial_dot[t]);

            if (rho_new.is_zero()) {
                ++it;
                break;
            }
            cur_beta = ctx.mul(rho_new, ctx.inv(rho));
            rho = rho_new;
            run_phase(Phase::UPDATE_P);

            if (verbose && ((it + 1) % 2000 == 0 || it == 0)) {
                double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                double rate = (it + 1) / std::max(elapsed, 1e-6);
                double eta = (N > it + 1) ? ((N - (it + 1)) / std::max(rate, 1e-6)) : 0.0;
                std::printf("  [CG] iter %5u / %u  (%.1fs elapsed, %.0f it/s, ETA %.1fs)\n",
                            it + 1, N, elapsed, rate, eta);
                std::fflush(stdout);
            }
        }

        // Shutdown workers
        worker_guard.stop();

        if (verbose) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            std::printf("  [CG] Converged in %u iterations (%.2fs wall, %d threads)\n", it, elapsed, nthreads);
        }

        // Verify exact residual M_1 * x == b
        mat.spmv_fwd_range(ctx, x.data(), tmp_r.data(), 0, R);
        uint32_t bad_rows = 0;
        for (uint32_t r = 0; r < R; ++r) {
            if (tmp_r[r] != mat.b_vec[r]) ++bad_rows;
        }
        CHAR3_REQUIRE(bad_rows == 0, "char3-97 CG solution failed M_1 * x == b verification");
        if (verbose) std::printf("  [PASS] Verified all %u matrix equations M_1 * x == b mod n!\n", R);

        // Reconstruct full num_orbits vector (inserting x[pinned_col] = 1)
        std::vector<U320> full_logs(N + 1);
        for (uint32_t oid = 0; oid <= N; ++oid) {
            if (oid == mat.pinned_col) {
                full_logs[oid] = U320(1);
            } else {
                uint32_t col = (oid < mat.pinned_col) ? oid : (oid - 1u);
                full_logs[oid] = ctx.to_u320(x[col]);
            }
        }
        return full_logs;
    }
};

// ============================================================================
// Factor-base log lookup + binary persistence
// ============================================================================
struct FactorBaseTable {
    static_assert(std::endian::native == std::endian::little,
                  "FactorBaseTable binary format assumes little-endian host");
    static constexpr uint32_t MAGIC = 0x43334642u; // LE bytes "BF3C" ("C3FB" big-endian)
    static constexpr uint32_t VERSION = 1;

    uint32_t num_orbits = 0;
    U320 n_mod;
    std::vector<U320> orbit_logs; // length num_orbits

    // Return log(X - a) mod n for any a in GF(3^12)
    U320 log_linear(const Char3_97FrobRep& rep, uint32_t a) const {
        int32_t oid = rep.orbit_id[a];
        if (oid < 0) return U320(0);
        U320 base = orbit_logs[oid];
        uint8_t bk = rep.orbit_bucket[a];
        int8_t sg = rep.orbit_sign[a];
        U320 v = base;
        if (bk == 1) v = U320::mul_mod(v, rep.c1_mod_n, n_mod);
        else if (bk == 2) v = U320::mul_mod(v, rep.c2_mod_n, n_mod);
        if (sg < 0 && !v.is_zero()) v = U320::sub(n_mod, v);
        return v;
    }

    // Verify a RawRelation against the factor-base logs mod n
    bool verify_relation(const Char3_97FrobRep& rep, const Char3_97FrobRep::RawRelation& rel) const {
        U320 lhs(0);
        for (int i = 0; i < 82; ++i) {
            lhs = U320::add_mod(lhs, log_linear(rep, rel.lhs_roots[i]), n_mod);
        }
        U320 rhs(0);
        for (int j = 0; j < 3; ++j) {
            rhs = U320::add_mod(rhs, log_linear(rep, rel.rhs_roots[j]), n_mod);
        }
        rhs = U320::mul_mod(rhs, U320(81), n_mod);
        return lhs == rhs;
    }

    std::string fingerprint_hex() const {
        Sha256 h;
        uint32_t hdr[3] = {MAGIC, VERSION, num_orbits};
        h.update(reinterpret_cast<const uint8_t*>(hdr), sizeof(hdr));
        h.update(reinterpret_cast<const uint8_t*>(n_mod.w.data()), sizeof(n_mod.w));
        for (const auto& v : orbit_logs) {
            h.update(reinterpret_cast<const uint8_t*>(v.w.data()), sizeof(v.w));
        }
        auto d = h.digest();
        static constexpr char HEX[] = "0123456789abcdef";
        std::string s;
        s.reserve(64);
        for (uint8_t b : d) {
            s.push_back(HEX[b >> 4]);
            s.push_back(HEX[b & 0xf]);
        }
        return s;
    }

    bool save(const std::string& path) const {
        if (orbit_logs.size() != num_orbits || n_mod.is_zero()) return false;
        std::string tmp_path = make_unique_tmp_path(path);
        {
            std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
            if (!out) return false;
            uint32_t hdr[3] = {MAGIC, VERSION, num_orbits};
            out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
            out.write(reinterpret_cast<const char*>(n_mod.w.data()), sizeof(n_mod.w));
            for (const auto& v : orbit_logs) {
                out.write(reinterpret_cast<const char*>(v.w.data()), sizeof(v.w));
            }
            out.flush();
            out.close();
            if (!out) {
                std::remove(tmp_path.c_str());
                return false;
            }
        }
        if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
            std::remove(tmp_path.c_str());
            return false;
        }
        return true;
    }

    bool load(const std::string& path) {
        num_orbits = 0;
        n_mod = U320(0);
        orbit_logs.clear();

        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) return false;
        const std::streamoff file_size = in.tellg();
        if (file_size < static_cast<std::streamoff>(sizeof(uint32_t) * 3 + sizeof(U320::w))) {
            return false;
        }
        in.seekg(0, std::ios::beg);

        uint32_t hdr[3] = {};
        in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (!in || hdr[0] != MAGIC || hdr[1] != VERSION) return false;
        const uint32_t n_orb = hdr[2];
        if (n_orb == 0 || n_orb > GF3_12::Q) return false;

        const uint64_t expected_size =
            sizeof(hdr) + sizeof(n_mod.w) + uint64_t(n_orb) * sizeof(U320::w);
        if (static_cast<uint64_t>(file_size) != expected_size) return false;

        U320 mod_in(0);
        in.read(reinterpret_cast<char*>(mod_in.w.data()), sizeof(mod_in.w));
        if (!in || mod_in.is_zero()) return false;

        std::vector<U320> logs(n_orb);
        for (uint32_t i = 0; i < n_orb; ++i) {
            in.read(reinterpret_cast<char*>(logs[i].w.data()), sizeof(logs[i].w));
            if (!in || logs[i] >= mod_in) return false;
        }
        if (in.peek() != std::char_traits<char>::eof()) return false;

        num_orbits = n_orb;
        n_mod = mod_in;
        orbit_logs = std::move(logs);
        return true;
    }
};

} // namespace char3
