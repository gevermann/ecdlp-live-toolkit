#pragma once

#include "frob_rep_163.hpp"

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
#include <utility>
#include <vector>

namespace char3 {

// ============================================================================
// Fast 5-limb Montgomery arithmetic modulo 259-bit prime n (char3-163)
//   R = 2^320, n < 2^259 => 61 SPARE TOP BITS!
//   Supports unreduced inputs a < 2^319 directly in mont_mul(a, b) (for b < n)!
// ============================================================================
struct M259 {
    uint64_t w[5]{};

    static constexpr M259 zero() { return M259{{0, 0, 0, 0, 0}}; }
    bool is_zero() const { return (w[0] | w[1] | w[2] | w[3] | w[4]) == 0; }
    bool operator==(const M259& o) const {
        return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2] && w[3] == o.w[3] && w[4] == o.w[4];
    }
    bool operator!=(const M259& o) const { return !(*this == o); }

    // Unreduced 320-bit addition (safe for up to 2^60 summands < n!)
    inline void add_unreduced(const M259& o) {
        unsigned __int128 c = static_cast<unsigned __int128>(w[0]) + o.w[0];
        w[0] = static_cast<uint64_t>(c);
        c = (c >> 64) + w[1] + o.w[1];
        w[1] = static_cast<uint64_t>(c);
        c = (c >> 64) + w[2] + o.w[2];
        w[2] = static_cast<uint64_t>(c);
        c = (c >> 64) + w[3] + o.w[3];
        w[3] = static_cast<uint64_t>(c);
        w[4] += static_cast<uint64_t>(c >> 64) + o.w[4];
    }

    // Unreduced 320-bit subtraction (requires *this >= o)
    inline void sub_unreduced(const M259& o) {
        unsigned __int128 b0 = static_cast<unsigned __int128>(w[0]) - o.w[0];
        w[0] = static_cast<uint64_t>(b0);
        uint64_t br = static_cast<uint64_t>(b0 >> 127);
        unsigned __int128 b1 = static_cast<unsigned __int128>(w[1]) - o.w[1] - br;
        w[1] = static_cast<uint64_t>(b1);
        br = static_cast<uint64_t>(b1 >> 127);
        unsigned __int128 b2 = static_cast<unsigned __int128>(w[2]) - o.w[2] - br;
        w[2] = static_cast<uint64_t>(b2);
        br = static_cast<uint64_t>(b2 >> 127);
        unsigned __int128 b3 = static_cast<unsigned __int128>(w[3]) - o.w[3] - br;
        w[3] = static_cast<uint64_t>(b3);
        br = static_cast<uint64_t>(b3 >> 127);
        w[4] -= o.w[4] + br;
    }

    static inline M259 mul_u64_unreduced(const M259& a, uint64_t k) {
        M259 r;
        unsigned __int128 c = static_cast<unsigned __int128>(a.w[0]) * k;
        r.w[0] = static_cast<uint64_t>(c);
        c = static_cast<unsigned __int128>(a.w[1]) * k + (c >> 64);
        r.w[1] = static_cast<uint64_t>(c);
        c = static_cast<unsigned __int128>(a.w[2]) * k + (c >> 64);
        r.w[2] = static_cast<uint64_t>(c);
        c = static_cast<unsigned __int128>(a.w[3]) * k + (c >> 64);
        r.w[3] = static_cast<uint64_t>(c);
        r.w[4] = a.w[4] * k + static_cast<uint64_t>(c >> 64);
        return r;
    }
};

struct Mod259Ctx {
    M259 mod;
    uint64_t n0_inv; // -n^(-1) mod 2^64
    M259 r1;         // 2^320 mod n
    M259 r2;         // 2^640 mod n

    explicit Mod259Ctx(const U320& n_u320) {
        CHAR3_REQUIRE(n_u320.bit_length() >= 2 && n_u320.bit_length() <= 259,
                      "Mod259Ctx: modulus bit length must be in [2, 259]");
        CHAR3_REQUIRE((n_u320.w[0] & 1ULL) == 1ULL, "Mod259Ctx: modulus must be odd");
        for (int i = 0; i < 5; ++i) mod.w[i] = n_u320.w[i];

        uint64_t inv = 1;
        for (int i = 0; i < 6; ++i) inv *= 2u - mod.w[0] * inv;
        n0_inv = ~inv + 1u;
        CHAR3_REQUIRE(n0_inv * mod.w[0] == ~uint64_t(0), "Mod259Ctx: invalid n0_inv");

        U320 cur(1);
        for (int i = 0; i < 320; ++i) cur = U320::add_mod(cur, cur, n_u320);
        for (int i = 0; i < 5; ++i) r1.w[i] = cur.w[i];
        for (int i = 0; i < 320; ++i) cur = U320::add_mod(cur, cur, n_u320);
        for (int i = 0; i < 5; ++i) r2.w[i] = cur.w[i];
    }

    inline bool ge_mod(const M259& a) const {
        for (int i = 4; i >= 0; --i) {
            if (a.w[i] != mod.w[i]) return a.w[i] > mod.w[i];
        }
        return true;
    }

    inline M259 sub_raw(const M259& a, const M259& b) const {
        M259 r;
        uint64_t br = 0;
        for (int i = 0; i < 5; ++i) {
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

    inline M259 add(const M259& a, const M259& b) const {
        M259 r = a;
        r.add_unreduced(b);
        if (ge_mod(r)) r = sub_raw(r, mod);
        return r;
    }

    inline M259 sub(const M259& a, const M259& b) const {
        for (int i = 4; i >= 0; --i) {
            if (a.w[i] != b.w[i]) {
                if (a.w[i] > b.w[i]) return sub_raw(a, b);
                M259 t = a;
                t.add_unreduced(mod);
                return sub_raw(t, b);
            }
        }
        return M259::zero();
    }

    inline M259 neg(const M259& a) const {
        if (a.is_zero()) return a;
        return sub_raw(mod, a);
    }

    // CIOS 5-limb Montgomery multiplication: computes a * b * R^(-1) mod n
    // Valid for ANY a < 2^319 and b < n!
    inline M259 mul(const M259& a, const M259& b) const {
        uint64_t t[6] = {0, 0, 0, 0, 0, 0};
        for (int i = 0; i < 5; ++i) {
            uint64_t bi = b.w[i];
            unsigned __int128 c = static_cast<unsigned __int128>(a.w[0]) * bi + t[0];
            t[0] = static_cast<uint64_t>(c);
            c = static_cast<unsigned __int128>(a.w[1]) * bi + t[1] + (c >> 64);
            t[1] = static_cast<uint64_t>(c);
            c = static_cast<unsigned __int128>(a.w[2]) * bi + t[2] + (c >> 64);
            t[2] = static_cast<uint64_t>(c);
            c = static_cast<unsigned __int128>(a.w[3]) * bi + t[3] + (c >> 64);
            t[3] = static_cast<uint64_t>(c);
            c = static_cast<unsigned __int128>(a.w[4]) * bi + t[4] + (c >> 64);
            t[4] = static_cast<uint64_t>(c);
            uint64_t t5_hi = static_cast<uint64_t>(c >> 64) + t[5];

            uint64_t m = t[0] * n0_inv;
            c = static_cast<unsigned __int128>(m) * mod.w[0] + t[0];
            c = static_cast<unsigned __int128>(m) * mod.w[1] + t[1] + (c >> 64);
            t[0] = static_cast<uint64_t>(c);
            c = static_cast<unsigned __int128>(m) * mod.w[2] + t[2] + (c >> 64);
            t[1] = static_cast<uint64_t>(c);
            c = static_cast<unsigned __int128>(m) * mod.w[3] + t[3] + (c >> 64);
            t[2] = static_cast<uint64_t>(c);
            c = static_cast<unsigned __int128>(m) * mod.w[4] + t[4] + (c >> 64);
            t[3] = static_cast<uint64_t>(c);
            c = static_cast<unsigned __int128>(t5_hi) + (c >> 64);
            t[4] = static_cast<uint64_t>(c);
            t[5] = static_cast<uint64_t>(c >> 64);
        }
        M259 res{{t[0], t[1], t[2], t[3], t[4]}};
        if (t[5] || ge_mod(res)) res = sub_raw(res, mod);
        return res;
    }

    inline M259 to_mont(const M259& a) const { return mul(a, r2); }
    inline M259 to_mont_u64(uint64_t v) const { return mul(M259{{v, 0, 0, 0, 0}}, r2); }
    inline M259 to_mont(const U320& a) const {
        M259 m{{a.w[0], a.w[1], a.w[2], a.w[3], a.w[4]}};
        return mul(m, r2);
    }
    inline M259 from_mont(const M259& a) const { return mul(a, M259{{1, 0, 0, 0, 0}}); }
    inline U320 to_u320(const M259& a) const {
        M259 s = from_mont(a);
        U320 r;
        for (int i = 0; i < 5; ++i) r.w[i] = s.w[i];
        return r;
    }

    M259 pow(M259 base, const U320& exp) const {
        M259 res = r1;
        int bits = exp.bit_length();
        for (int i = bits - 1; i >= 0; --i) {
            res = mul(res, res);
            if (exp.get_bit(i)) res = mul(res, base);
        }
        return res;
    }

    M259 inv(const M259& a) const {
        assert(!a.is_zero());
        U320 n_u;
        for (int i = 0; i < 5; ++i) n_u.w[i] = mod.w[i];
        return pow(a, U320::sub(n_u, U320(2)));
    }
};

// ============================================================================
// Branchless 3-Bucket Add-Only Folded Sparse Matrix for char3-163
//   All signs are +1! Packed entry = (idx << 2) | (bk & 3u)
//   ZERO u_scaled array: both forward and transpose accumulate 3 buckets directly!
// ============================================================================
struct FoldedSparseMatrix163 {
    uint32_t nrows = 0;
    uint32_t ncols = 0;
    uint32_t pinned_col = 0;

    std::vector<uint32_t> lhs_row_ptr;
    std::vector<uint32_t> lhs_entries;
    std::vector<uint32_t> rhs_row_ptr;
    std::vector<uint32_t> rhs_entries;

    std::vector<uint32_t> lhs_col_ptr;
    std::vector<uint32_t> lhs_csc;
    std::vector<uint32_t> rhs_col_ptr;
    std::vector<uint32_t> rhs_csc;

    std::vector<M259> b_vec;
    M259 c_mont[3];
    M259 c81_mont[3];
    M259 fwd_bias_mod{};
    M259 tr_bias_mod{};
    M259 red259_lo[256]{};
    M259 red259_mid[256]{};

    inline M259 fast_reduce_259(const Mod259Ctx& ctx, M259 x) const {
        uint64_t hi = x.w[4] >> 3;
        if (__builtin_expect(hi >= 65536ULL, 0)) {
            return ctx.mul(x, ctx.r1);
        }
        x.w[4] &= 7ULL;
        x.add_unreduced(red259_lo[hi & 255u]);
        x.add_unreduced(red259_mid[hi >> 8]);
        while (ctx.ge_mod(x)) x = ctx.sub_raw(x, ctx.mod);
        return x;
    }

    static inline uint32_t pack_entry(uint32_t idx, uint8_t bk) {
        return (idx << 2) | (static_cast<uint32_t>(bk) & 3u);
    }

    void build_from_relations(
        const Char3_163FrobRep& rep,
        const std::vector<Char3_163FrobRep::RawRelation>& rels,
        const Mod259Ctx& ctx,
        uint32_t pin_col = 0) {
        CHAR3_REQUIRE(rep.num_orbits >= 2 && pin_col < rep.num_orbits,
                      "char3-163: invalid pin_col for relation matrix");
        CHAR3_REQUIRE(!rels.empty(), "char3-163: empty relation set");
        pinned_col = pin_col;
        nrows = static_cast<uint32_t>(rels.size());
        ncols = rep.num_orbits - 1;

        M259 neg81 = ctx.neg(ctx.to_mont_u64(81));
        for (int b = 0; b < 3; ++b) {
            c_mont[b] = ctx.to_mont(rep.b_mult[b]);
            c81_mont[b] = ctx.mul(neg81, c_mont[b]);
        }
        CHAR3_REQUIRE(ctx.add(ctx.add(c_mont[0], c_mont[1]), c_mont[2]).is_zero(),
                      "char3-163: expected 1 + c1 + c2 == 0 mod n");
        fwd_bias_mod = M259::mul_u64_unreduced(ctx.mod, 512);
        {
            U320 p259(1);
            for (int i = 0; i < 259; ++i) p259 = U320::add_mod(p259, p259, rep.n_mod);
            U320 cur(0);
            for (int k = 0; k < 256; ++k) {
                red259_lo[k] = M259{{cur.w[0], cur.w[1], cur.w[2], cur.w[3], cur.w[4]}};
                cur = U320::add_mod(cur, p259, rep.n_mod);
            }
            U320 step = cur;
            cur = U320(0);
            for (int k = 0; k < 256; ++k) {
                red259_mid[k] = M259{{cur.w[0], cur.w[1], cur.w[2], cur.w[3], cur.w[4]}};
                cur = U320::add_mod(cur, step, rep.n_mod);
            }
        }

        lhs_row_ptr.assign(nrows + 1, 0);
        rhs_row_ptr.assign(nrows + 1, 0);
        lhs_entries.clear();
        rhs_entries.clear();
        lhs_entries.reserve(size_t(nrows) * 82);
        rhs_entries.reserve(size_t(nrows) * 3);
        b_vec.assign(nrows, M259::zero());

        std::vector<uint32_t> lhs_col_cnt(ncols, 0);
        std::vector<uint32_t> rhs_col_cnt(ncols, 0);

        for (uint32_t r = 0; r < nrows; ++r) {
            const auto& rel = rels[r];
            lhs_row_ptr[r] = static_cast<uint32_t>(lhs_entries.size());
            rhs_row_ptr[r] = static_cast<uint32_t>(rhs_entries.size());
            M259 pin_acc = M259::zero();

            for (int i = 0; i < 82; ++i) {
                uint32_t a = rel.lhs_roots[i];
                int32_t oid = rep.orbit_id[a];
                if (oid < 0) continue;
                uint8_t bk = rep.orbit_bucket[a];
                if (static_cast<uint32_t>(oid) == pinned_col) {
                    pin_acc = ctx.add(pin_acc, c_mont[bk]);
                } else {
                    uint32_t col = (static_cast<uint32_t>(oid) < pinned_col)
                                       ? static_cast<uint32_t>(oid)
                                       : (static_cast<uint32_t>(oid) - 1u);
                    lhs_entries.push_back(pack_entry(col, bk));
                    ++lhs_col_cnt[col];
                }
            }
            for (int j = 0; j < 3; ++j) {
                uint32_t a = rel.rhs_roots[j];
                int32_t oid = rep.orbit_id[a];
                if (oid < 0) continue;
                uint8_t bk = rep.orbit_bucket[a];
                if (static_cast<uint32_t>(oid) == pinned_col) {
                    pin_acc = ctx.add(pin_acc, c81_mont[bk]);
                } else {
                    uint32_t col = (static_cast<uint32_t>(oid) < pinned_col)
                                       ? static_cast<uint32_t>(oid)
                                       : (static_cast<uint32_t>(oid) - 1u);
                    rhs_entries.push_back(pack_entry(col, bk));
                    ++rhs_col_cnt[col];
                }
            }
            b_vec[r] = ctx.neg(pin_acc);
        }
        lhs_row_ptr[nrows] = static_cast<uint32_t>(lhs_entries.size());
        rhs_row_ptr[nrows] = static_cast<uint32_t>(rhs_entries.size());

        uint32_t min_deg = UINT32_MAX;
        uint64_t max_tr_neg = 0;
        for (uint32_t c = 0; c < ncols; ++c) {
            uint32_t deg = lhs_col_cnt[c] + rhs_col_cnt[c];
            if (deg < min_deg) min_deg = deg;
            uint64_t wdeg = uint64_t(lhs_col_cnt[c]) + 81ULL * uint64_t(rhs_col_cnt[c]);
            if (wdeg > max_tr_neg) max_tr_neg = wdeg;
        }
        CHAR3_REQUIRE(min_deg > 0, "char3-163: uncovered orbit column in relation matrix");
        CHAR3_REQUIRE(max_tr_neg < (uint64_t(1) << 40), "char3-163: column degree exceeds bias headroom");
        tr_bias_mod = M259::mul_u64_unreduced(ctx.mod, max_tr_neg + 16);
        bool b_nonzero = false;
        for (const auto& bv : b_vec) {
            if (!bv.is_zero()) { b_nonzero = true; break; }
        }
        CHAR3_REQUIRE(b_nonzero, "char3-163: pinned column produced all-zero RHS");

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
                lhs_csc[lhs_cur[e >> 2]++] = (r << 2) | (e & 3u);
            }
            for (uint32_t p = rhs_row_ptr[r]; p < rhs_row_ptr[r + 1]; ++p) {
                uint32_t e = rhs_entries[p];
                rhs_csc[rhs_cur[e >> 2]++] = (r << 2) | (e & 3u);
            }
        }
    }

    // Block forward SpMV + fused diagonal D scaling: out[r][0..B-1] = D[r] * (M_1 * P)[r][0..B-1]
    // Uses 1 + c1 + c2 == 0 mod n (c1 == -1 - c2) to fold 6 buckets into 1 Montgomery mul (+ optional dr mul)!
    template <int B>
    inline void block_fwd_D_range(
        const Mod259Ctx& ctx,
        const M259* P,     // ncols * B
        const M259* D,     // nrows (if nullptr, skip D scaling)
        M259* out,         // nrows * B
        uint32_t r0,
        uint32_t r1) const {
        for (uint32_t r = r0; r < r1; ++r) {
            M259 lpos[3][B]{};
            for (uint32_t p = lhs_row_ptr[r], pe = lhs_row_ptr[r + 1]; p < pe; ++p) {
                uint32_t e = lhs_entries[p];
                const M259* prow = P + size_t(e >> 2) * B;
                M259* dst = lpos[e & 3u];
                for (int j = 0; j < B; ++j) dst[j].add_unreduced(prow[j]);
            }
            uint32_t rp = rhs_row_ptr[r], rpe = rhs_row_ptr[r + 1];
            M259 rpos[3][B];
            if (rp < rpe) {
                for (int b = 0; b < 3; ++b) {
                    for (int j = 0; j < B; ++j) rpos[b][j] = M259::zero();
                }
                for (; rp < rpe; ++rp) {
                    uint32_t e = rhs_entries[rp];
                    const M259* prow = P + size_t(e >> 2) * B;
                    M259* dst = rpos[e & 3u];
                    for (int j = 0; j < B; ++j) dst[j].add_unreduced(prow[j]);
                }
            }
            M259* orow = out + size_t(r) * B;
            const bool has_rhs = (rhs_row_ptr[r] < rpe);
            M259 dr = D ? D[r] : ctx.r1;
            for (int j = 0; j < B; ++j) {
                M259 d0 = lpos[0][j]; d0.add_unreduced(fwd_bias_mod);
                M259 d2 = lpos[2][j]; d2.add_unreduced(fwd_bias_mod);
                M259 n0 = lpos[1][j];
                M259 n2 = lpos[1][j];
                if (has_rhs) {
                    M259 r1_81 = M259::mul_u64_unreduced(rpos[1][j], 81);
                    d0.add_unreduced(r1_81);
                    d2.add_unreduced(r1_81);
                    n0.add_unreduced(M259::mul_u64_unreduced(rpos[0][j], 81));
                    n2.add_unreduced(M259::mul_u64_unreduced(rpos[2][j], 81));
                }
                d0.sub_unreduced(n0);
                d2.sub_unreduced(n2);
                M259 acc = ctx.add(fast_reduce_259(ctx, d0), ctx.mul(d2, c_mont[2]));
                orow[j] = D ? ctx.mul(dr, acc) : acc;
            }
        }
    }

    // Block transpose SpMV (ZERO u_scaled array!): out[c][0..B-1] = (M_1^T * U)[c][0..B-1]
    template <int B>
    inline void block_tr_range(
        const Mod259Ctx& ctx,
        const M259* U,     // nrows * B
        M259* out,         // ncols * B
        uint32_t c0,
        uint32_t c1) const {
        for (uint32_t c = c0; c < c1; ++c) {
            M259 lpos[3][B]{};
            for (uint32_t p = lhs_col_ptr[c], pe = lhs_col_ptr[c + 1]; p < pe; ++p) {
                uint32_t e = lhs_csc[p];
                const M259* urow = U + size_t(e >> 2) * B;
                M259* dst = lpos[e & 3u];
                for (int j = 0; j < B; ++j) dst[j].add_unreduced(urow[j]);
            }
            uint32_t rp = rhs_col_ptr[c], rpe = rhs_col_ptr[c + 1];
            M259 rpos[3][B];
            if (rp < rpe) {
                for (int b = 0; b < 3; ++b) {
                    for (int j = 0; j < B; ++j) rpos[b][j] = M259::zero();
                }
                for (; rp < rpe; ++rp) {
                    uint32_t e = rhs_csc[rp];
                    const M259* urow = U + size_t(e >> 2) * B;
                    M259* dst = rpos[e & 3u];
                    for (int j = 0; j < B; ++j) dst[j].add_unreduced(urow[j]);
                }
            }
            M259* orow = out + size_t(c) * B;
            const bool has_rhs = (rhs_col_ptr[c] < rpe);
            for (int j = 0; j < B; ++j) {
                M259 d0 = lpos[0][j]; d0.add_unreduced(tr_bias_mod);
                M259 d2 = lpos[2][j]; d2.add_unreduced(tr_bias_mod);
                M259 n0 = lpos[1][j];
                M259 n2 = lpos[1][j];
                if (has_rhs) {
                    M259 r1_81 = M259::mul_u64_unreduced(rpos[1][j], 81);
                    d0.add_unreduced(r1_81);
                    d2.add_unreduced(r1_81);
                    n0.add_unreduced(M259::mul_u64_unreduced(rpos[0][j], 81));
                    n2.add_unreduced(M259::mul_u64_unreduced(rpos[2][j], 81));
                }
                d0.sub_unreduced(n0);
                d2.sub_unreduced(n2);
                orow[j] = ctx.add(fast_reduce_259(ctx, d0), ctx.mul(d2, c_mont[2]));
            }
        }
    }
};

// ============================================================================
// Multi-threaded Block Conjugate Gradient Solver (B = 8 or 16) over F_n
//   Solves (M_1^T D M_1) X = M_1^T D [b | rand_{B-1}] in ceil(N / B) iterations!
// ============================================================================
template <int B>
struct BlockCGSolver {
    // Solve Delta * alpha = RHS for symmetric B x B matrix Delta of rank r <= B.
    // Returns rank r. When r == B, exact inverse; when r < B (final partial block!),
    // solves the nonsingular r x r principal submatrix on pivot indices and zeros non-pivot rows!
    static int solve_sym_BxB(
        const Mod259Ctx& ctx, const M259 A_in[B][B], const M259 rhs_in[B][B], M259 sol_out[B][B]) {
        M259 a[B][B];
        for (int i = 0; i < B; ++i) {
            for (int j = 0; j < B; ++j) {
                a[i][j] = A_in[i][j];
                sol_out[i][j] = M259::zero();
            }
        }
        int pivs[B];
        int rank = 0;
        // Find maximal nonsingular principal submatrix via symmetric 1x1 / 2x2 pivoting
        bool used[B] = {};
        while (rank < B) {
            int p = -1;
            for (int i = 0; i < B; ++i) {
                if (!used[i] && !a[i][i].is_zero()) { p = i; break; }
            }
            if (p >= 0) {
                used[p] = true;
                pivs[rank++] = p;
                M259 invp = ctx.inv(a[p][p]);
                for (int r = 0; r < B; ++r) {
                    if (used[r] || a[r][p].is_zero()) continue;
                    M259 f = ctx.mul(a[r][p], invp);
                    for (int j = 0; j < B; ++j) {
                        if (!used[j]) a[r][j] = ctx.sub(a[r][j], ctx.mul(f, a[p][j]));
                    }
                }
            } else {
                // Symmetric hyperbolic 2x2 pivot [[0, c], [c, 0]] when all remaining diagonals are zero
                int p1 = -1, p2 = -1;
                for (int i = 0; i < B && p1 < 0; ++i) {
                    if (used[i]) continue;
                    for (int j = i + 1; j < B; ++j) {
                        if (!used[j] && !a[i][j].is_zero()) { p1 = i; p2 = j; break; }
                    }
                }
                if (p1 < 0) break;
                used[p1] = true;
                used[p2] = true;
                pivs[rank++] = p1;
                pivs[rank++] = p2;
                M259 invc = ctx.inv(a[p1][p2]);
                for (int r = 0; r < B; ++r) {
                    if (used[r]) continue;
                    M259 f1 = ctx.mul(a[r][p2], invc);
                    M259 f2 = ctx.mul(a[r][p1], invc);
                    if (f1.is_zero() && f2.is_zero()) continue;
                    for (int j = 0; j < B; ++j) {
                        if (used[j]) continue;
                        M259 sub_v = ctx.add(ctx.mul(f1, a[p1][j]), ctx.mul(f2, a[p2][j]));
                        a[r][j] = ctx.sub(a[r][j], sub_v);
                    }
                }
            }
        }
        // Clean standard Gauss-Jordan on the rank x rank nonsingular submatrix indexed by pivs[0..rank-1]
        M259 subA[B][B], subR[B][B];
        for (int i = 0; i < rank; ++i) {
            for (int j = 0; j < rank; ++j) subA[i][j] = A_in[pivs[i]][pivs[j]];
            for (int j = 0; j < B; ++j) subR[i][j] = rhs_in[pivs[i]][j];
        }
        for (int c = 0; c < rank; ++c) {
            int piv = -1;
            for (int r = c; r < rank; ++r) {
                if (!subA[r][c].is_zero()) { piv = r; break; }
            }
            CHAR3_REQUIRE(piv >= 0, "BlockCG::solve_sym_BxB: principal submatrix unexpectedly singular");
            if (piv != c) {
                for (int j = c; j < rank; ++j) std::swap(subA[c][j], subA[piv][j]);
                for (int j = 0; j < B; ++j) std::swap(subR[c][j], subR[piv][j]);
            }
            M259 invp = ctx.inv(subA[c][c]);
            for (int j = c; j < rank; ++j) subA[c][j] = ctx.mul(subA[c][j], invp);
            for (int j = 0; j < B; ++j) subR[c][j] = ctx.mul(subR[c][j], invp);
            for (int r = 0; r < rank; ++r) {
                if (r == c || subA[r][c].is_zero()) continue;
                M259 f = subA[r][c];
                for (int j = c; j < rank; ++j) subA[r][j] = ctx.sub(subA[r][j], ctx.mul(f, subA[c][j]));
                for (int j = 0; j < B; ++j) subR[r][j] = ctx.sub(subR[r][j], ctx.mul(f, subR[c][j]));
            }
        }
        for (int i = 0; i < rank; ++i) {
            for (int j = 0; j < B; ++j) sol_out[pivs[i]][j] = subR[i][j];
        }
        return rank;
    }

    // Solve (M_1^T D M_1) X = Y; max_iters_override > 0 runs a benchmark slice without verifying
    static std::vector<U320> solve(
        const FoldedSparseMatrix163& mat,
        const Mod259Ctx& ctx,
        int nthreads = 0,
        uint64_t seed = 0x163b10cc5eed1234ULL,
        bool verbose = true,
        uint32_t max_iters_override = 0) {
        if (nthreads <= 0) {
            nthreads = static_cast<int>(std::thread::hardware_concurrency());
            if (nthreads < 1) nthreads = 1;
            if (nthreads > 10) nthreads = 10;
        }

        const uint32_t R = mat.nrows;
        const uint32_t N = mat.ncols;
        const uint32_t expected_iters = (N + B - 1) / B;

        U320 n_u320;
        for (int i = 0; i < 5; ++i) n_u320.w[i] = ctx.mod.w[i];
        std::mt19937_64 rng(seed);
        auto rand_m259 = [&]() -> M259 {
            U320 v;
            v.w[0] = rng(); v.w[1] = rng(); v.w[2] = rng(); v.w[3] = rng();
            v.w[4] = rng() & 7ULL;
            v = U320::mod_reduce(v, n_u320);
            if (v.is_zero()) v.w[0] = 1;
            return ctx.to_mont(v);
        };

        std::vector<M259> D(R);
        for (uint32_t r = 0; r < R; ++r) D[r] = rand_m259();

        // Build initial RHS block Y_row[R][B]: col 0 = D[r] * b_vec[r], cols 1..B-1 = random
        std::vector<M259> U_buf(size_t(R) * B, M259::zero());
        for (uint32_t r = 0; r < R; ++r) {
            U_buf[size_t(r) * B + 0] = ctx.mul(D[r], mat.b_vec[r]);
            for (int j = 1; j < B; ++j) U_buf[size_t(r) * B + j] = rand_m259();
        }

        std::vector<M259> X(size_t(N) * B, M259::zero());
        std::vector<M259> R_mat(size_t(N) * B, M259::zero());
        std::vector<M259> P_mat(size_t(N) * B, M259::zero());
        std::vector<M259> Q_mat(size_t(N) * B, M259::zero());

        // R_mat = M_1^T * U_buf
        mat.block_tr_range<B>(ctx, U_buf.data(), R_mat.data(), 0, N);
        P_mat = R_mat;

        // Shared Block CG state
        M259 cur_alpha[B][B]{}, cur_beta[B][B]{};
        struct alignas(64) ThreadGram {
            M259 g[B][B]{};
            uint64_t col0_nz = 0;
        };
        std::vector<ThreadGram> tgram(nthreads);

        enum class Phase : int { IDLE = 0, FWD = 1, TR = 2, UPDATE_XR = 3, UPDATE_P = 4, STOP = 5 };
        std::atomic<uint64_t> epoch{0};
        std::atomic<int> phase{static_cast<int>(Phase::IDLE)};
        std::atomic<int> done_cnt{0};

        auto exec_chunk = [&](int tid, Phase ph) {
            uint32_t r0 = (uint64_t(R) * tid) / nthreads;
            uint32_t r1 = (uint64_t(R) * (tid + 1)) / nthreads;
            uint32_t c0 = (uint64_t(N) * tid) / nthreads;
            uint32_t c1 = (uint64_t(N) * (tid + 1)) / nthreads;

            if (ph == Phase::FWD) {
                mat.block_fwd_D_range<B>(ctx, P_mat.data(), D.data(), U_buf.data(), r0, r1);
            } else if (ph == Phase::TR) {
                mat.block_tr_range<B>(ctx, U_buf.data(), Q_mat.data(), c0, c1);
                M259 loc[B][B]{};
                for (uint32_t c = c0; c < c1; ++c) {
                    const M259* pr = P_mat.data() + size_t(c) * B;
                    const M259* qr = Q_mat.data() + size_t(c) * B;
                    for (int i = 0; i < B; ++i) {
                        for (int j = i; j < B; ++j) {
                            loc[i][j].add_unreduced(ctx.mul(pr[i], qr[j]));
                        }
                    }
                }
                for (int i = 0; i < B; ++i) {
                    for (int j = i; j < B; ++j) {
                        M259 v = ctx.mul(loc[i][j], ctx.r1);
                        tgram[tid].g[i][j] = v;
                        tgram[tid].g[j][i] = v;
                    }
                }
            } else if (ph == Phase::UPDATE_XR) {
                M259 loc[B][B]{};
                uint64_t nz0 = 0;
                for (uint32_t c = c0; c < c1; ++c) {
                    M259* xr = X.data() + size_t(c) * B;
                    M259* rr = R_mat.data() + size_t(c) * B;
                    const M259* pr = P_mat.data() + size_t(c) * B;
                    const M259* qr = Q_mat.data() + size_t(c) * B;
                    for (int j = 0; j < B; ++j) {
                        M259 px = M259::zero(), qx = M259::zero();
                        for (int k = 0; k < B; ++k) {
                            px.add_unreduced(ctx.mul(pr[k], cur_alpha[k][j]));
                            qx.add_unreduced(ctx.mul(qr[k], cur_alpha[k][j]));
                        }
                        xr[j] = ctx.add(xr[j], ctx.mul(px, ctx.r1));
                        rr[j] = ctx.sub(rr[j], ctx.mul(qx, ctx.r1));
                    }
                    if (!rr[0].is_zero()) ++nz0;
                    for (int i = 0; i < B; ++i) {
                        for (int j = i; j < B; ++j) {
                            loc[i][j].add_unreduced(ctx.mul(rr[i], rr[j]));
                        }
                    }
                }
                tgram[tid].col0_nz = nz0;
                for (int i = 0; i < B; ++i) {
                    for (int j = i; j < B; ++j) {
                        M259 v = ctx.mul(loc[i][j], ctx.r1);
                        tgram[tid].g[i][j] = v;
                        tgram[tid].g[j][i] = v;
                    }
                }
            } else if (ph == Phase::UPDATE_P) {
                for (uint32_t c = c0; c < c1; ++c) {
                    const M259* rr = R_mat.data() + size_t(c) * B;
                    M259* pr = P_mat.data() + size_t(c) * B;
                    M259 next_p[B];
                    for (int j = 0; j < B; ++j) {
                        M259 pb = M259::zero();
                        for (int k = 0; k < B; ++k) pb.add_unreduced(ctx.mul(pr[k], cur_beta[k][j]));
                        next_p[j] = ctx.add(rr[j], ctx.mul(pb, ctx.r1));
                    }
                    for (int j = 0; j < B; ++j) pr[j] = next_p[j];
                }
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

        for (int t = 1; t < nthreads; ++t) {
            threads.emplace_back([&, t]() {
                uint64_t my_epoch = 0;
                while (true) {
                    uint32_t spins = 0;
                    while (epoch.load(std::memory_order_acquire) == my_epoch) {
                        cpu_relax_backoff(spins);
                    }
                    my_epoch = epoch.load(std::memory_order_relaxed);
                    Phase ph = static_cast<Phase>(phase.load(std::memory_order_relaxed));
                    if (ph == Phase::STOP) break;
                    exec_chunk(t, ph);
                    done_cnt.fetch_add(1, std::memory_order_release);
                }
            });
        }

        auto run_phase = [&](Phase ph) {
            done_cnt.store(0, std::memory_order_relaxed);
            phase.store(static_cast<int>(ph), std::memory_order_relaxed);
            epoch.fetch_add(1, std::memory_order_release);
            exec_chunk(0, ph);
            uint32_t spins = 0;
            while (done_cnt.load(std::memory_order_acquire) < nthreads - 1) {
                cpu_relax_backoff(spins);
            }
        };

        // Initial Gram G = R_mat^T * R_mat
        M259 G_mat[B][B]{};
        for (uint32_t c = 0; c < N; ++c) {
            const M259* rr = R_mat.data() + size_t(c) * B;
            for (int i = 0; i < B; ++i) {
                for (int j = i; j < B; ++j) G_mat[i][j].add_unreduced(ctx.mul(rr[i], rr[j]));
            }
        }
        for (int i = 0; i < B; ++i) {
            for (int j = i; j < B; ++j) {
                M259 v = ctx.mul(G_mat[i][j], ctx.r1);
                G_mat[i][j] = v;
                G_mat[j][i] = v;
            }
        }

        auto t_start = std::chrono::steady_clock::now();
        double t_fwd = 0, t_tr = 0, t_uxr = 0, t_up = 0;
        uint32_t max_iters = max_iters_override ? max_iters_override : (expected_iters + 8);
        uint32_t it = 0;
        for (; it < max_iters; ++it) {
            auto tp0 = std::chrono::steady_clock::now();
            run_phase(Phase::FWD);
            auto tp1 = std::chrono::steady_clock::now();
            run_phase(Phase::TR);
            auto tp2 = std::chrono::steady_clock::now();
            t_fwd += std::chrono::duration<double>(tp1 - tp0).count();
            t_tr += std::chrono::duration<double>(tp2 - tp1).count();

            M259 Delta[B][B]{};
            for (int i = 0; i < B; ++i) {
                for (int j = 0; j < B; ++j) {
                    M259 acc = M259::zero();
                    for (int t = 0; t < nthreads; ++t) acc = ctx.add(acc, tgram[t].g[i][j]);
                    Delta[i][j] = acc;
                }
            }

            int rank = solve_sym_BxB(ctx, Delta, G_mat, cur_alpha);
            if (rank == 0) break;

            auto tp3 = std::chrono::steady_clock::now();
            run_phase(Phase::UPDATE_XR);
            auto tp4 = std::chrono::steady_clock::now();
            t_uxr += std::chrono::duration<double>(tp4 - tp3).count();

            uint64_t nz0 = 0;
            M259 G_new[B][B]{};
            for (int t = 0; t < nthreads; ++t) nz0 += tgram[t].col0_nz;
            for (int i = 0; i < B; ++i) {
                for (int j = 0; j < B; ++j) {
                    M259 acc = M259::zero();
                    for (int t = 0; t < nthreads; ++t) acc = ctx.add(acc, tgram[t].g[i][j]);
                    G_new[i][j] = acc;
                }
            }

            if (nz0 == 0) {
                ++it;
                break;
            }

            int grank = solve_sym_BxB(ctx, G_mat, G_new, cur_beta);
            if (grank < B) {
                ++it;
                break;
            }
            std::memcpy(G_mat, G_new, sizeof(G_mat));

            auto tp5 = std::chrono::steady_clock::now();
            run_phase(Phase::UPDATE_P);
            auto tp6 = std::chrono::steady_clock::now();
            t_up += std::chrono::duration<double>(tp6 - tp5).count();

            if (verbose && ((it + 1) % 200 == 0 || (max_iters_override && it + 1 == max_iters))) {
                double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                double rate = (it + 1) / std::max(elapsed, 1e-6);
                double eta = (expected_iters > it + 1) ? ((expected_iters - (it + 1)) / std::max(rate, 1e-6)) : 0.0;
                std::printf("  [BlockCG B=%2d] iter %5u / %u  (%.2fs, %.1f cols/s, ETA %.0fs | fwd=%.0f%% tr=%.0f%% uxr=%.0f%% up=%.0f%%)\n",
                            B, it + 1, expected_iters, elapsed, rate * B, eta,
                            100.0 * t_fwd / elapsed, 100.0 * t_tr / elapsed,
                            100.0 * t_uxr / elapsed, 100.0 * t_up / elapsed);
                std::fflush(stdout);
            }
        }

        // Shutdown workers
        worker_guard.stop();

        if (max_iters_override > 0) return {}; // benchmark mode

        // Extract column 0 of X and R_mat; if block loop left nonzero residual,
        // finish cleanly with scalar CG on (x0, r0)!
        std::vector<M259> x0(N), r0(N);
        uint64_t rem_nz = 0;
        for (uint32_t c = 0; c < N; ++c) {
            x0[c] = X[size_t(c) * B + 0];
            r0[c] = R_mat[size_t(c) * B + 0];
            if (!r0[c].is_zero()) ++rem_nz;
        }
        if (rem_nz > 0) {
            // Recompute exact residual r0 = M_1^T D (b - M_1 x0) and run scalar CG up to N + 4 steps
            std::vector<M259> tmp_r(R), p0(N), q0(N);
            mat.block_fwd_D_range<1>(ctx, x0.data(), nullptr, tmp_r.data(), 0, R);
            for (uint32_t r = 0; r < R; ++r) tmp_r[r] = ctx.mul(D[r], ctx.sub(mat.b_vec[r], tmp_r[r]));
            mat.block_tr_range<1>(ctx, tmp_r.data(), r0.data(), 0, N);
            p0 = r0;
            M259 rho = M259::zero();
            for (uint32_t c = 0; c < N; ++c) rho = ctx.add(rho, ctx.mul(r0[c], r0[c]));
            uint32_t extra = 0;
            uint32_t extra_cap = N + 4;
            while (!rho.is_zero() && extra < extra_cap) {
                mat.block_fwd_D_range<1>(ctx, p0.data(), D.data(), tmp_r.data(), 0, R);
                mat.block_tr_range<1>(ctx, tmp_r.data(), q0.data(), 0, N);
                M259 delta = M259::zero();
                for (uint32_t c = 0; c < N; ++c) delta = ctx.add(delta, ctx.mul(p0[c], q0[c]));
                CHAR3_REQUIRE(!delta.is_zero(),
                              "BlockCG scalar fallback: self-orthogonal breakdown; retry with different seed");
                M259 alpha = ctx.mul(rho, ctx.inv(delta));
                M259 rho_new = M259::zero();
                for (uint32_t c = 0; c < N; ++c) {
                    x0[c] = ctx.add(x0[c], ctx.mul(alpha, p0[c]));
                    r0[c] = ctx.sub(r0[c], ctx.mul(alpha, q0[c]));
                    rho_new = ctx.add(rho_new, ctx.mul(r0[c], r0[c]));
                }
                ++extra;
                if (rho_new.is_zero()) break;
                M259 beta = ctx.mul(rho_new, ctx.inv(rho));
                rho = rho_new;
                for (uint32_t c = 0; c < N; ++c) p0[c] = ctx.add(r0[c], ctx.mul(beta, p0[c]));
            }
            if (verbose) std::printf("  [BlockCG B=%d] Finished residual in %u scalar CG steps\n", B, extra);
        }

        double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        if (verbose) {
            std::printf("  [BlockCG B=%d] Converged in %u block iters (%.2fs wall, %d threads)\n",
                        B, it, total_sec, nthreads);
        }

        // Verify exact M_1 * x0 == b across ALL R rows!
        std::vector<M259> chk(R);
        mat.block_fwd_D_range<1>(ctx, x0.data(), nullptr, chk.data(), 0, R);
        uint32_t bad = 0;
        for (uint32_t r = 0; r < R; ++r) {
            if (chk[r] != mat.b_vec[r]) ++bad;
        }
        CHAR3_REQUIRE(bad == 0, "BlockCG solution failed M_1 * x0 == b verification");
        if (verbose) std::printf("  [PASS] Verified all %u matrix equations M_1 * x == b mod n!\n", R);

        std::vector<U320> full_logs(N + 1);
        for (uint32_t oid = 0; oid <= N; ++oid) {
            if (oid == mat.pinned_col) full_logs[oid] = U320(1);
            else {
                uint32_t col = (oid < mat.pinned_col) ? oid : (oid - 1u);
                full_logs[oid] = ctx.to_u320(x0[col]);
            }
        }
        return full_logs;
    }
};

// ============================================================================
// Factor-base table for char3-163 (binary persistence + lookup)
// ============================================================================
struct FactorBaseTable163 {
    static_assert(std::endian::native == std::endian::little,
                  "FactorBaseTable163 binary format assumes little-endian host");
    static constexpr uint32_t MAGIC = 0x43333633u; // LE bytes "363C" ("C363" big-endian)
    static constexpr uint32_t VERSION = 1;

    uint32_t num_orbits = 0;
    U320 n_mod;
    std::vector<U320> orbit_logs;

    U320 log_linear(const Char3_163FrobRep& rep, uint32_t a) const {
        int32_t oid = rep.orbit_id[a];
        if (oid < 0) return U320(0);
        uint8_t bk = rep.orbit_bucket[a];
        if (bk == 0) return orbit_logs[oid];
        return U320::mul_mod(orbit_logs[oid], rep.b_mult[bk], n_mod);
    }

    bool verify_relation(const Char3_163FrobRep& rep, const Char3_163FrobRep::RawRelation& rel) const {
        U320 lhs(0);
        for (int i = 0; i < 82; ++i) lhs = U320::add_mod(lhs, log_linear(rep, rel.lhs_roots[i]), n_mod);
        U320 rhs(0);
        for (int j = 0; j < 3; ++j) rhs = U320::add_mod(rhs, log_linear(rep, rel.rhs_roots[j]), n_mod);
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
