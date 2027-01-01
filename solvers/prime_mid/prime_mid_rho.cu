// Clean-room MIT 15+1 WarpSpec + Pornin divsteps CUDA Pollard-rho ECDLP DP solver
// for solvers/prime_mid/
// (curve125, secp144k1, p160, bn-160, p192; eccp-131 excluded):
//   - curve125  : 4x32b Crandall 2^125 - 9        (2-fold negation, curve125_dp ABI adapter)
//   - secp144k1 : 5x32b Crandall 2^144 - 1869     (a=0, b=7, GLV-6)
//   - p160      : 5x32b Solinas 2^160 - 2^31 - 1  (a=-3, 2-fold negation, 161-bit order)
//   - bn160     : 5x32b CIOS Mont R=2^160         (a=0, b=3, GLV-6)
//   - p192      : 6x32b Solinas 2^192 - 2^64 - 1  (a=-3, 2-fold negation)
//
// SOTA architecture (shared arithmetic from prime_mid_field.hpp / prime_mid_glv.hpp):
//   1. 15+1 WarpSpec CTA (512 threads = 15 walker warps in 5x3-warp named-barrier groups
//      + warp 15 dedicated Pornin 2020 divsteps inverter, 0-stall ping-pong SMEM).
//   2. B_BANK=4 double-buffered walkers/lane with fused reverse+forward prefix passes
//      and explicit word-wise SMEM slots (85.5 KiB @ 192b, <= 99 KiB).
//   3. Target Q-mode (a0*G + b0*Q), PMD3 self-describing CRC-32 DP sink, 2-cycle
//      branch-bump guard, and periodic lag-tag cycle escape (PERIOD=2048, LAG=12, BUMP=13)
//      matching solvers/prime_mid/prime_mid_replay.cpp bit-for-bit.
//
// Build: nvcc -O3 -std=c++17 -arch=sm_120 solvers/prime_mid/prime_mid_rho.cu -o prime_mid_rho
// Run:   ./prime_mid_rho [fieldtest|selftest|bench|walk|all] [args...]

#include "prime_mid_field.hpp"
#include "prime_mid_glv.hpp"
#include "curve125_dp.hpp"

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace prime_mid_32;

#define CUDA_CHECK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

static constexpr uint32_t PM_WS_THREADS = 512u;
static constexpr uint32_t PM_WS_W_WALK  = 15u;
static constexpr uint32_t PM_WS_N_GRP   = 5u;
static constexpr uint32_t PM_B_BANK     = 4u;
static constexpr uint32_t PM_SH_PREF    = PM_B_BANK - 1u;

__device__ __forceinline__ void bar_sync_named(uint32_t id, uint32_t cnt) {
    asm volatile("bar.sync %0, %1;" : : "r"(id), "r"(cnt) : "memory");
}

template <int NL>
__device__ __forceinline__ Fe32<NL> load_sh_fe(const uint32_t* p) {
    Fe32<NL> r{};
    #pragma unroll
    for (int k = 0; k < NL; ++k) r.v[k] = p[k];
    return r;
}

template <int NL>
__device__ __forceinline__ void store_sh_fe(uint32_t* p, Fe32<NL> a) {
    #pragma unroll
    for (int k = 0; k < NL; ++k) p[k] = a.v[k];
}

template <int NL>
__device__ __forceinline__ Fe32<NL> load_gl_fe(const Fe32<NL>* p) {
    Fe32<NL> r{};
    #pragma unroll
    for (int k = 0; k < NL; ++k) r.v[k] = p->v[k];
    return r;
}

template <int NL>
__device__ __forceinline__ void store_gl_fe(Fe32<NL>* p, Fe32<NL> a) {
    #pragma unroll
    for (int k = 0; k < NL; ++k) p->v[k] = a.v[k];
}

template <int CID>
__global__ void k_pm_fieldtest(
    const Fe32<CurveTraits<CID>::NL>* __restrict__ a_in,
    const Fe32<CurveTraits<CID>::NL>* __restrict__ b_in,
    Fe32<CurveTraits<CID>::NL>* __restrict__ add_out,
    Fe32<CurveTraits<CID>::NL>* __restrict__ sub_out,
    Fe32<CurveTraits<CID>::NL>* __restrict__ neg_out,
    Fe32<CurveTraits<CID>::NL>* __restrict__ mul_out,
    Fe32<CurveTraits<CID>::NL>* __restrict__ inv_out,
    uint32_t n
) {
    using T = CurveTraits<CID>;
    using F = typename T::Field;
    constexpr int NL = T::NL;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    Fe32<NL> a = a_in[tid];
    Fe32<NL> b = b_in[tid];
    add_out[tid] = F::from_field(F::add(a, b));
    sub_out[tid] = F::from_field(F::sub(a, b));
    neg_out[tid] = F::from_field(F::neg(a));
    mul_out[tid] = F::from_field(F::mul(a, b));
    inv_out[tid] = F::from_field(field_inv<F>(a));
}

template <int NL>
__device__ __noinline__ void pm_emit_dp(
    PrimeMidDpRec* __restrict__ dp_buf,
    unsigned long long slot,
    Fe32<NL> px,
    Fe32<NL> py,
    uint64_t seed,
    uint32_t step,
    uint32_t rec_flags,
    uint32_t rot
) {
    PrimeMidDpRec rec{};
    pack_pm_rec<NL>(rec, px, py, seed, step, rec_flags, rot);
    dp_buf[slot] = rec;
}

template <int CID>
__global__ __launch_bounds__(PM_WS_THREADS, 1)
void k_prime_mid_ws(
    Fe32<CurveTraits<CID>::NL>* __restrict__ wx_buf,
    Fe32<CurveTraits<CID>::NL>* __restrict__ wy_buf,
    uint8_t* __restrict__ branch_buf,
    const Fe32<CurveTraits<CID>::NL>* __restrict__ tab_rx,
    const Fe32<CurveTraits<CID>::NL>* __restrict__ tab_ry,
    uint32_t n_blocks,
    uint32_t steps,
    uint32_t dp_mask,
    unsigned long long* __restrict__ dp_hits,
    PrimeMidDpRec* __restrict__ dp_buf,
    uint32_t dp_cap,
    const uint64_t* __restrict__ seed_buf,
    uint32_t step_offset,
    uint32_t* __restrict__ cyc_tag_buf = nullptr,
    uint8_t* __restrict__ esc_buf = nullptr
) {
    using T = CurveTraits<CID>;
    using F = typename T::Field;
    constexpr int NL = T::NL;

    extern __shared__ uint32_t smem_u32[];
    uint32_t* sh_rx   = smem_u32;
    uint32_t* sh_ry   = sh_rx   + PM_TAB_SZ * NL;
    uint32_t* sh_pref = sh_ry   + PM_TAB_SZ * NL;
    uint32_t* sh_grp  = sh_pref + (2u * PM_SH_PREF * PM_WS_W_WALK * 32u) * NL;
    uint32_t* sh_comm = sh_grp  + (2u * PM_WS_N_GRP * 32u) * NL;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = wid / 3u;
    const uint32_t gr  = wid % 3u;
    const uint32_t n_walk_threads = n_blocks * (PM_WS_W_WALK * 32u);
    const uint32_t wtid = blockIdx.x * (PM_WS_W_WALK * 32u) + tid;
    const uint32_t bank_stride = PM_B_BANK * n_walk_threads;

    if (tid < PM_TAB_SZ) {
        store_sh_fe<NL>(sh_rx + tid * NL, tab_rx[tid]);
        store_sh_fe<NL>(sh_ry + tid * NL, tab_ry[tid]);
    }
    __syncthreads();

    auto pref_ptr = [&](uint32_t bank, uint32_t slot) -> uint32_t* {
        return sh_pref + (((bank * PM_SH_PREF + slot) * PM_WS_W_WALK + wid) * 32u + lane) * NL;
    };
    auto grp_ptr = [&](uint32_t bank, uint32_t g) -> uint32_t* {
        return sh_grp + ((bank * PM_WS_N_GRP + g) * 32u + lane) * NL;
    };
    auto comm_ptr = [&](uint32_t slot) -> uint32_t* {
        return sh_comm + (slot * 32u + lane) * NL;
    };

    const Fe32<NL> one = F::ONE;
    Fe32<NL> pp0 = one, pp1 = one;

    auto publish_acc = [&](uint32_t bank, Fe32<NL> acc) {
        const uint32_t c0 = grp * 2u;
        if (gr == 0u)      store_sh_fe<NL>(grp_ptr(bank, grp), acc);
        else if (gr == 1u) store_sh_fe<NL>(comm_ptr(c0), acc);
        else               store_sh_fe<NL>(comm_ptr(c0 + 1u), acc);
        bar_sync_named(grp + 1u, 96u);
        Fe32<NL> o1 = load_sh_fe<NL>((gr == 0u) ? comm_ptr(c0) : grp_ptr(bank, grp));
        Fe32<NL> o2 = load_sh_fe<NL>((gr == 2u) ? comm_ptr(c0) : comm_ptr(c0 + 1u));
        Fe32<NL> pp = F::mul_lz(o1, o2);
        bar_sync_named(grp + 1u, 96u);
        if (gr == 0u) store_sh_fe<NL>(grp_ptr(bank, grp), F::mul_lz(acc, pp));
        if (bank) pp1 = pp; else pp0 = pp;
    };

    auto acquire_inv = [&](uint32_t bank) -> Fe32<NL> {
        Fe32<NL> ginv = load_sh_fe<NL>(grp_ptr(bank, grp));
        bar_sync_named(grp + 1u, 96u);
        return F::mul_lz(ginv, bank ? pp1 : pp0);
    };

    auto invert_bank = [&](uint32_t bank) {
        Fe32<NL> a0 = load_sh_fe<NL>(grp_ptr(bank, 0u));
        Fe32<NL> a1 = load_sh_fe<NL>(grp_ptr(bank, 1u));
        Fe32<NL> a2 = load_sh_fe<NL>(grp_ptr(bank, 2u));
        Fe32<NL> a3 = load_sh_fe<NL>(grp_ptr(bank, 3u));
        Fe32<NL> a4 = load_sh_fe<NL>(grp_ptr(bank, 4u));
        Fe32<NL> p1 = F::mul_lz(a0, a1);
        Fe32<NL> p2 = F::mul_lz(p1, a2);
        Fe32<NL> p3 = F::mul_lz(p2, a3);
        Fe32<NL> p4 = F::canon(F::mul_lz(p3, a4));
        Fe32<NL> rinv = field_inv<F>(p4);
        store_sh_fe<NL>(grp_ptr(bank, 4u), F::mul_lz(rinv, p3)); rinv = F::mul_lz(rinv, a4);
        store_sh_fe<NL>(grp_ptr(bank, 3u), F::mul_lz(rinv, p2)); rinv = F::mul_lz(rinv, a3);
        store_sh_fe<NL>(grp_ptr(bank, 2u), F::mul_lz(rinv, p1)); rinv = F::mul_lz(rinv, a2);
        store_sh_fe<NL>(grp_ptr(bank, 1u), F::mul_lz(rinv, a0)); rinv = F::mul_lz(rinv, a1);
        store_sh_fe<NL>(grp_ptr(bank, 0u), rinv);
    };

    // Prologue: compute forward prefix products across both ping-pong banks
    if (wid < PM_WS_W_WALK) {
        for (uint32_t bank = 0u; bank < 2u; ++bank) {
            const uint32_t b_off = bank * bank_stride;
            Fe32<NL> acc = one;
            for (uint32_t i = 0u; i < PM_B_BANK; ++i) {
                const uint32_t idx = b_off + i * n_walk_threads + wtid;
                Fe32<NL> x = load_gl_fe<NL>(&wx_buf[idx]);
                uint32_t j = branch_buf[idx];
                Fe32<NL> dx = F::sub(load_sh_fe<NL>(sh_rx + j * NL), x);
                if (fe32_is_zero(dx)) dx = one;
                if (i > 0u) store_sh_fe<NL>(pref_ptr(bank, i - 1u), acc);
                acc = (i == 0u) ? dx : F::mul_lz(acc, dx);
            }
            publish_acc(bank, acc);
        }
    }
    __syncthreads();
    if (wid == PM_WS_W_WALK) invert_bank(0u);
    __syncthreads();

    // Main ping-pong loop: warps 0..14 step `cur` while warp 15 Pornin-inverts `nxt`
    for (uint32_t s = 0u; s < steps; ++s) {
        const uint32_t cur = s & 1u;
        const uint32_t nxt = cur ^ 1u;

        if (wid < PM_WS_W_WALK) {
            const uint32_t b_off = cur * bank_stride;
            Fe32<NL> inv = acquire_inv(cur);
            Fe32<NL> next_acc = one;
            const bool need_fwd = (s + 2u < steps);
            const uint32_t st = step_offset + (s >> 1) + 1u;
            const uint32_t ph = st & (PM_CYC_PERIOD - 1u);
            const uint32_t cyc_mode = (cyc_tag_buf == nullptr) ? 0u : ((ph == 0u) ? 1u : ((ph == PM_CYC_LAG) ? 2u : 0u));

            #pragma unroll
            for (int i = static_cast<int>(PM_B_BANK) - 1; i >= 0; --i) {
                const uint32_t idx = b_off + static_cast<uint32_t>(i) * n_walk_threads + wtid;
                Fe32<NL> x = load_gl_fe<NL>(&wx_buf[idx]);
                Fe32<NL> y = load_gl_fe<NL>(&wy_buf[idx]);
                uint32_t j = branch_buf[idx];
                Fe32<NL> sx = load_sh_fe<NL>(sh_rx + j * NL);
                Fe32<NL> sy = load_sh_fe<NL>(sh_ry + j * NL);

                Fe32<NL> dx_raw = F::sub(sx, x);
                const bool dx_zero = fe32_is_zero(dx_raw);
                Fe32<NL> dx = dx_zero ? one : dx_raw;
                Fe32<NL> pref_i = (i == 0) ? one : load_sh_fe<NL>(pref_ptr(cur, static_cast<uint32_t>(i - 1)));
                Fe32<NL> inv_dx = (i == 0) ? inv : F::mul_lz(inv, pref_i);
                if (i > 0) inv = F::mul_lz(inv, dx);

                if (__builtin_expect(dx_zero, 0)) {
                    uint32_t alt_j = (j + 1u) & (PM_TAB_SZ - 1u);
                    branch_buf[idx] = static_cast<uint8_t>(alt_j);
                    if (need_fwd) {
                        Fe32<NL> ndx = F::sub(load_sh_fe<NL>(sh_rx + alt_j * NL), x);
                        if (fe32_is_zero(ndx)) ndx = one;
                        if (i > 0) store_sh_fe<NL>(pref_ptr(cur, static_cast<uint32_t>(i - 1)), ndx);
                        else next_acc = ndx;
                    }
                    continue;
                }

                Fe32<NL> dy = F::sub(sy, y);
                Fe32<NL> lam = F::mul(dy, inv_dx);
                Fe32<NL> x3 = F::sub(F::sub(F::sqr(lam), x), sx);
                Fe32<NL> y3 = F::sub(F::mul(lam, F::sub(x, x3)), y);

                EcPt32<NL> P_f{}, P_c{};
                uint32_t neg = 0u, rot = 0u;
                canon_orbit32<T>(EcPt32<NL>{x3, y3, 0u}, P_f, P_c, neg, rot);

                uint32_t nj = P_c.x.v[0] & (PM_TAB_SZ - 1u);
                if (__builtin_expect((neg != 0u || rot != 0u) && nj == j, 0)) {
                    uint32_t alt_j = (j + 1u) & (PM_TAB_SZ - 1u);
                    branch_buf[idx] = static_cast<uint8_t>(alt_j);
                    if (need_fwd) {
                        Fe32<NL> ndx = F::sub(load_sh_fe<NL>(sh_rx + alt_j * NL), x);
                        if (fe32_is_zero(ndx)) ndx = one;
                        if (i > 0) store_sh_fe<NL>(pref_ptr(cur, static_cast<uint32_t>(i - 1)), ndx);
                        else next_acc = ndx;
                    }
                    continue;
                }

                uint32_t esc_bump = 0u;
                if (cyc_mode == 1u) {
                    cyc_tag_buf[idx] = P_c.x.v[0];
                } else if (cyc_mode == 2u && P_c.x.v[0] == cyc_tag_buf[idx]) {
                    nj = (nj + PM_CYC_BUMP) & (PM_TAB_SZ - 1u);
                    esc_bump = PM_FLAG_ESCAPED;
                    if (esc_buf) {
                        esc_buf[idx] = static_cast<uint8_t>(PM_FLAG_ESCAPED);
                    }
                }

                if ((P_c.x.v[0] & dp_mask) == 0u) {
                    unsigned long long slot = atomicAdd(dp_hits, 1ULL);
                    if (dp_buf && slot < static_cast<unsigned long long>(dp_cap)) {
                        uint32_t esc_flag = esc_bump | (esc_buf ? static_cast<uint32_t>(esc_buf[idx]) : 0u);
                        uint32_t rec_flags = esc_flag
                            | ((neg & 1u) ? PM_FLAG_NEG_BIT : 0u)
                            | ((rot & 3u) << PM_FLAG_ROT_SHIFT);
                        pm_emit_dp<NL>(dp_buf, slot, P_c.x, P_c.y,
                                       seed_buf ? seed_buf[idx] : static_cast<uint64_t>(idx),
                                       st, rec_flags, rot);
                    }
                }

                store_gl_fe<NL>(&wx_buf[idx], P_f.x);
                store_gl_fe<NL>(&wy_buf[idx], P_f.y);
                branch_buf[idx] = static_cast<uint8_t>(nj);

                if (need_fwd) {
                    Fe32<NL> ndx = F::sub(load_sh_fe<NL>(sh_rx + nj * NL), P_f.x);
                    if (fe32_is_zero(ndx)) ndx = one;
                    if (i > 0) store_sh_fe<NL>(pref_ptr(cur, static_cast<uint32_t>(i - 1)), ndx);
                    else next_acc = ndx;
                }
            }

            if (need_fwd) {
                Fe32<NL> acc = next_acc;
                for (uint32_t i = 1u; i < PM_B_BANK; ++i) {
                    Fe32<NL> ndx = load_sh_fe<NL>(pref_ptr(cur, i - 1u));
                    store_sh_fe<NL>(pref_ptr(cur, i - 1u), acc);
                    acc = F::mul_lz(acc, ndx);
                }
                publish_acc(cur, acc);
            }
        } else {
            if (s + 1u < steps) invert_bank(nxt);
        }
        __syncthreads();
    }
}

template <int CID>
static void build_step_table(std::vector<EcPt32<CurveTraits<CID>::NL>>& tab_pt,
                             std::vector<Scalar32<CurveTraits<CID>::NL>>& tab_sc,
                             uint64_t table_seed = PM_DEFAULT_TABLE_SEED) {
    using T = CurveTraits<CID>;
    tab_pt.resize(PM_TAB_SZ);
    tab_sc.resize(PM_TAB_SZ);
    pm_step_table<T>(tab_pt.data(), tab_sc.data(), table_seed);
}

template <int NL>
static bool parse_hex_fe32(const char* s, Fe32<NL>& out) {
    if (!s || !*s) return false;
    if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s += 2;
    if (!*s) return false;
    out = fe32_zero<NL>();
    for (; *s; ++s) {
        uint32_t nib = 0u;
        if (*s >= '0' && *s <= '9') nib = static_cast<uint32_t>(*s - '0');
        else if (*s >= 'a' && *s <= 'f') nib = static_cast<uint32_t>(*s - 'a' + 10);
        else if (*s >= 'A' && *s <= 'F') nib = static_cast<uint32_t>(*s - 'A' + 10);
        else return false;
        if ((out.v[NL - 1] >> 28) != 0u) return false;
        for (int i = NL - 1; i > 0; --i) {
            out.v[i] = (out.v[i] << 4) | (out.v[i - 1] >> 28);
        }
        out.v[0] = (out.v[0] << 4) | nib;
    }
    return true;
}

static bool parse_u64_arg(const char* s, uint64_t& out) {
    if (!s || !*s || s[0] == '-') return false;
    int base = 10;
    const char* p = s;
    if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) {
        base = 16;
        p += 2;
        if (!*p) return false;
    }
    for (const char* q = p; *q; ++q) {
        bool ok = (*q >= '0' && *q <= '9')
            || (base == 16 && ((*q >= 'a' && *q <= 'f') || (*q >= 'A' && *q <= 'F')));
        if (!ok) return false;
    }
    errno = 0;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s, &end, base);
    if (errno != 0 || !end || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

template <int CID>
static bool validate_target_q(const char* qx_hex, const char* qy_hex,
                              Fe32<CurveTraits<CID>::NL>& qx_c,
                              Fe32<CurveTraits<CID>::NL>& qy_c,
                              EcPt32<CurveTraits<CID>::NL>& Q_f) {
    using T = CurveTraits<CID>;
    using F = typename T::Field;
    if (!parse_hex_fe32<T::NL>(qx_hex, qx_c) || !parse_hex_fe32<T::NL>(qy_hex, qy_c)) {
        std::fprintf(stderr, "[FAIL] %s invalid hex coordinate for Q\n", T::NAME);
        return false;
    }
    if (fe32_cmp(qx_c, T::P) >= 0 || fe32_cmp(qy_c, T::P) >= 0) {
        std::fprintf(stderr, "[FAIL] %s target Q coordinate >= p\n", T::NAME);
        return false;
    }
    Q_f = {F::to_field(qx_c), F::to_field(qy_c), 0u};
    if (Q_f.inf || !ec_on_curve32<T>(Q_f)) {
        std::fprintf(stderr, "[FAIL] %s target Q is not on curve\n", T::NAME);
        return false;
    }
    if (!ec_mul32<T>(Q_f, scalar_order<T>()).inf) {
        std::fprintf(stderr, "[FAIL] %s target Q is not in prime-order subgroup (n*Q != O)\n", T::NAME);
        return false;
    }
    return true;
}

template <int CID>
static bool replay_verify_dp_exact(const PrimeMidDpRec& rec,
                                   bool q_mode,
                                   const EcPt32<CurveTraits<CID>::NL>& Q_f,
                                   const std::vector<EcPt32<CurveTraits<CID>::NL>>& tab_pt,
                                   const std::vector<Scalar32<CurveTraits<CID>::NL>>& tab_sc,
                                   uint32_t dp_mask) {
    using T = CurveTraits<CID>;
    constexpr int NL = T::NL;
    const EcPt32<NL> G32 = {T::GX_F, T::GY_F, 0u};

    EcPt32<NL> pf{}, pc{};
    Scalar32<NL> a{}, b{};
    uint32_t flags = 0u, rot = 0u;
    if (!pm_replay_walk<T>(rec.seed, q_mode, Q_f, tab_pt.data(), tab_sc.data(),
                           rec.step, dp_mask, &pf, &pc, &a, &b, &flags, &rot)) {
        return false;
    }
    for (int k = 0; k < NL; ++k) {
        if (pc.x.v[k] != rec.x[k] || pc.y.v[k] != rec.y[k]) return false;
    }
    if (rec.flags != flags || rec.rot != rot) return false;
    EcPt32<NL> chk = ec_mul32<T>(G32, a);
    if (q_mode) {
        chk = ec_add32<T>(chk, ec_mul32<T>(Q_f, b));
    }
    return !chk.inf && fe32_eq(chk.x, pf.x) && fe32_eq(chk.y, pf.y);
}

template <int CID>
static int run_fieldtest_one() {
    using T = CurveTraits<CID>;
    using F = typename T::Field;
    constexpr int NL = T::NL;
    std::mt19937_64 rng(0x5090cafe0001ULL + static_cast<uint64_t>(CID));
    constexpr uint32_t N = 2048u;

    std::vector<Fe32<NL>> ha(N), hb(N), hadd(N), hsub(N), hneg(N), hmul(N), hinv(N);
    for (uint32_t i = 0u; i < N; ++i) {
        Fe32<NL> ra{}, rb{};
        do {
            for (int k = 0; k < NL; ++k) {
                ra.v[k] = static_cast<uint32_t>(rng());
                rb.v[k] = static_cast<uint32_t>(rng());
            }
            // Mask top limb to prime bitwidth
            for (int k = NL - 1; k >= 0; --k) {
                if (T::P.v[k] != 0u) {
                    uint32_t mask = T::P.v[k];
                    mask |= mask >> 1; mask |= mask >> 2; mask |= mask >> 4;
                    mask |= mask >> 8; mask |= mask >> 16;
                    ra.v[k] &= mask;
                    rb.v[k] &= mask;
                    break;
                }
                ra.v[k] = 0u;
                rb.v[k] = 0u;
            }
        } while (fe32_is_zero(ra) || fe32_cmp(ra, T::P) >= 0 ||
                 fe32_is_zero(rb) || fe32_cmp(rb, T::P) >= 0);
        ha[i] = F::to_field(ra);
        hb[i] = F::to_field(rb);
    }
    Fe32<NL> p_minus_1 = T::P;
    p_minus_1.v[0] -= 1u;
    ha[0] = F::ONE;                     hb[0] = F::neg(F::ONE);
    ha[1] = fe32_zero<NL>();            hb[1] = F::ONE;
    ha[2] = F::to_field(p_minus_1);     hb[2] = F::ONE;
    ha[3] = F::to_field(p_minus_1);     hb[3] = F::to_field(p_minus_1);
    ha[4] = F::ONE;                     hb[4] = fe32_zero<NL>();
    ha[5] = fe32_zero<NL>();            hb[5] = fe32_zero<NL>();

    Fe32<NL> *da = nullptr, *db = nullptr, *dadd = nullptr, *dsub = nullptr,
             *dneg = nullptr, *dmul = nullptr, *dinv = nullptr;
    CUDA_CHECK(cudaMalloc(&da, N * sizeof(Fe32<NL>)));
    CUDA_CHECK(cudaMalloc(&db, N * sizeof(Fe32<NL>)));
    CUDA_CHECK(cudaMalloc(&dadd, N * sizeof(Fe32<NL>)));
    CUDA_CHECK(cudaMalloc(&dsub, N * sizeof(Fe32<NL>)));
    CUDA_CHECK(cudaMalloc(&dneg, N * sizeof(Fe32<NL>)));
    CUDA_CHECK(cudaMalloc(&dmul, N * sizeof(Fe32<NL>)));
    CUDA_CHECK(cudaMalloc(&dinv, N * sizeof(Fe32<NL>)));

    CUDA_CHECK(cudaMemcpy(da, ha.data(), N * sizeof(Fe32<NL>), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, hb.data(), N * sizeof(Fe32<NL>), cudaMemcpyHostToDevice));
    k_pm_fieldtest<CID><<<(N + 255u) / 256u, 256u>>>(da, db, dadd, dsub, dneg, dmul, dinv, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(hadd.data(), dadd, N * sizeof(Fe32<NL>), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hsub.data(), dsub, N * sizeof(Fe32<NL>), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hneg.data(), dneg, N * sizeof(Fe32<NL>), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hmul.data(), dmul, N * sizeof(Fe32<NL>), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hinv.data(), dinv, N * sizeof(Fe32<NL>), cudaMemcpyDeviceToHost));

    int bad = 0;
    for (uint32_t i = 0u; i < N; ++i) {
        Fe32<NL> ea = F::from_field(F::add(ha[i], hb[i]));
        Fe32<NL> es = F::from_field(F::sub(ha[i], hb[i]));
        Fe32<NL> en = F::from_field(F::neg(ha[i]));
        Fe32<NL> em = F::from_field(F::mul(ha[i], hb[i]));
        Fe32<NL> ei = F::from_field(field_inv<F>(ha[i]));
        if (!fe32_eq(hadd[i], ea) || !fe32_eq(hsub[i], es) ||
            !fe32_eq(hneg[i], en) || !fe32_eq(hmul[i], em) || !fe32_eq(hinv[i], ei)) {
            ++bad;
            if (bad == 1) std::fprintf(stderr, "[FAIL] GPU fieldtest %s mismatch at i=%u\n", T::NAME, i);
        }
    }

    cudaFree(da); cudaFree(db); cudaFree(dadd); cudaFree(dsub);
    cudaFree(dneg); cudaFree(dmul); cudaFree(dinv);
    std::printf("  [fieldtest] %-10s (%ux32b + Pornin divsteps) : %u/%u %s\n",
                T::NAME, static_cast<unsigned>(NL), N - static_cast<uint32_t>(bad), N, bad ? "FAIL" : "OK");
    return bad ? 1 : 0;
}

template <int CID>
static size_t ws_smem_bytes() {
    constexpr uint32_t NL = static_cast<uint32_t>(CurveTraits<CID>::NL);
    const uint32_t slots = 2u * PM_TAB_SZ
                         + 2u * PM_SH_PREF * PM_WS_W_WALK * 32u
                         + 2u * PM_WS_N_GRP * 32u
                         + 10u * 32u;
    return static_cast<size_t>(slots) * NL * sizeof(uint32_t);
}

template <int CID>
static int run_selftest_mode(bool q_mode, const EcPt32<CurveTraits<CID>::NL>& Q_f,
                             const Fe32<CurveTraits<CID>::NL>& qx_c,
                             const Fe32<CurveTraits<CID>::NL>& qy_c,
                             const std::vector<EcPt32<CurveTraits<CID>::NL>>& tab_pt,
                             const std::vector<Scalar32<CurveTraits<CID>::NL>>& tab_sc) {
    using T = CurveTraits<CID>;
    using F = typename T::Field;
    constexpr int NL = T::NL;
    const uint32_t blocks = 4u;
    const uint32_t n_walk_threads = blocks * PM_WS_W_WALK * 32u;
    const uint32_t total_walks = 2u * PM_B_BANK * n_walk_threads;
    const uint32_t steps = 64u; // 32 steps per bank
    const uint32_t dp_mask = 0x3fu;
    const uint32_t dp_cap = 8192u;
    const uint32_t mode_tag = q_mode ? 1u : 0u;

    std::vector<Fe32<NL>> tab_rx(PM_TAB_SZ), tab_ry(PM_TAB_SZ);
    for (uint32_t j = 0u; j < PM_TAB_SZ; ++j) {
        tab_rx[j] = tab_pt[j].x;
        tab_ry[j] = tab_pt[j].y;
    }

    std::vector<Fe32<NL>> hwx(total_walks), hwy(total_walks);
    std::vector<uint8_t> hbr(total_walks);
    std::vector<uint64_t> hseed(total_walks);
    std::vector<uint32_t> hcyc(total_walks);
    std::vector<uint8_t> hesc(total_walks, 0u);
    for (uint32_t i = 0u; i < total_walks; ++i) {
        hseed[i] = 0xdead00000000ULL + static_cast<uint64_t>(CID) * 1000000ULL
                 + static_cast<uint64_t>(mode_tag) * 500000ULL + static_cast<uint64_t>(i);
        Scalar32<NL> a0{}, b0{};
        EcPt32<NL> pf{}, pc{};
        uint32_t neg = 0u, rot = 0u;
        pm_walk_start_point<T>(hseed[i], q_mode, Q_f, a0, b0, pf, pc, neg, rot);
        hwx[i] = pf.x;
        hwy[i] = pf.y;
        hbr[i] = static_cast<uint8_t>(pc.x.v[0] & (PM_TAB_SZ - 1u));
        hcyc[i] = pc.x.v[0];
    }

    // Plant a cycle-tag match at st=12 on the first walk without a bump at st=12.
    uint32_t esc_idx = 0u;
    EcPt32<NL> pc12{};
    bool found_esc_walk = false;
    for (uint32_t i = 0u; i < total_walks && i < 64u; ++i) {
        if (pm_replay_walk<T>(hseed[i], q_mode, Q_f, tab_pt.data(), tab_sc.data(),
                              PM_CYC_LAG, 0u, nullptr, &pc12, nullptr, nullptr, nullptr, nullptr)) {
            esc_idx = i;
            hcyc[esc_idx] = pc12.x.v[0];
            found_esc_walk = true;
            break;
        }
    }
    if (!found_esc_walk) {
        std::fprintf(stderr, "[FAIL] %s (%s) could not select non-bump walk for cycle-escape test\n",
                     T::NAME, q_mode ? "Q-mode" : "table");
        return 1;
    }

    Fe32<NL> *dwx = nullptr, *dwy = nullptr, *dtrx = nullptr, *dtry = nullptr;
    uint8_t *dbr = nullptr, *desc = nullptr;
    uint64_t* dseed = nullptr;
    uint32_t* dcyc = nullptr;
    unsigned long long* ddp_hits = nullptr;
    PrimeMidDpRec* ddp_buf = nullptr;

    CUDA_CHECK(cudaMalloc(&dwx, total_walks * sizeof(Fe32<NL>)));
    CUDA_CHECK(cudaMalloc(&dwy, total_walks * sizeof(Fe32<NL>)));
    CUDA_CHECK(cudaMalloc(&dbr, total_walks));
    CUDA_CHECK(cudaMalloc(&dtrx, PM_TAB_SZ * sizeof(Fe32<NL>)));
    CUDA_CHECK(cudaMalloc(&dtry, PM_TAB_SZ * sizeof(Fe32<NL>)));
    CUDA_CHECK(cudaMalloc(&dseed, total_walks * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&dcyc, total_walks * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&desc, total_walks));
    CUDA_CHECK(cudaMalloc(&ddp_hits, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&ddp_buf, dp_cap * sizeof(PrimeMidDpRec)));

    auto free_all = [&]() {
        cudaFree(dwx); cudaFree(dwy); cudaFree(dbr); cudaFree(dtrx); cudaFree(dtry);
        cudaFree(dseed); cudaFree(dcyc); cudaFree(desc); cudaFree(ddp_hits); cudaFree(ddp_buf);
    };

    CUDA_CHECK(cudaMemcpy(dwx, hwx.data(), total_walks * sizeof(Fe32<NL>), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dwy, hwy.data(), total_walks * sizeof(Fe32<NL>), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dbr, hbr.data(), total_walks, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dtrx, tab_rx.data(), PM_TAB_SZ * sizeof(Fe32<NL>), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dtry, tab_ry.data(), PM_TAB_SZ * sizeof(Fe32<NL>), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dseed, hseed.data(), total_walks * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dcyc, hcyc.data(), total_walks * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(desc, hesc.data(), total_walks, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(ddp_hits, 0, sizeof(unsigned long long)));

    const size_t smem = ws_smem_bytes<CID>();
    CUDA_CHECK(cudaFuncSetAttribute(k_prime_mid_ws<CID>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(smem)));
    k_prime_mid_ws<CID><<<blocks, PM_WS_THREADS, smem>>>(
        dwx, dwy, dbr, dtrx, dtry, blocks, steps, dp_mask, ddp_hits, ddp_buf, dp_cap,
        dseed, 0u, dcyc, desc);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    unsigned long long hits = 0ULL;
    CUDA_CHECK(cudaMemcpy(&hits, ddp_hits, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    const uint32_t n_rec = (hits < dp_cap) ? static_cast<uint32_t>(hits) : dp_cap;
    std::vector<PrimeMidDpRec> recs(n_rec);
    if (n_rec > 0u) {
        CUDA_CHECK(cudaMemcpy(recs.data(), ddp_buf, n_rec * sizeof(PrimeMidDpRec), cudaMemcpyDeviceToHost));
    }

    // Verify planted cycle-escape parity on esc_idx against CPU reference.
    Fe32<NL> gwx0{}, gwy0{};
    uint8_t gbr0 = 0u, gesc0 = 0u;
    CUDA_CHECK(cudaMemcpy(&gwx0, dwx + esc_idx, sizeof(Fe32<NL>), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&gwy0, dwy + esc_idx, sizeof(Fe32<NL>), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&gbr0, dbr + esc_idx, 1, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&gesc0, desc + esc_idx, 1, cudaMemcpyDeviceToHost));
    {
        const EcPt32<NL> G32 = {T::GX_F, T::GY_F, 0u};
        Scalar32<NL> a{}, b{};
        EcPt32<NL> pf{}, pc{};
        uint32_t neg = 0u, rot = 0u;
        pm_walk_start_point<T>(hseed[esc_idx], q_mode, Q_f, a, b, pf, pc, neg, rot);
        a = apply_orbit_scalar<T>(a, neg, rot);
        b = apply_orbit_scalar<T>(b, neg, rot);
        uint32_t j = pc.x.v[0] & (PM_TAB_SZ - 1u);
        uint32_t cyc_tag = hcyc[esc_idx];
        uint32_t esc = 0u;
        for (uint32_t st = 1u; st <= (steps >> 1); ++st) {
            if (fe32_is_zero(F::sub(tab_pt[j].x, pf.x))) {
                j = (j + 1u) & (PM_TAB_SZ - 1u);
                continue;
            }
            EcPt32<NL> nf{}, nc{};
            uint32_t nneg = 0u, nrot = 0u;
            canon_orbit32<T>(ec_add32<T>(pf, tab_pt[j]), nf, nc, nneg, nrot);
            uint32_t nj = nc.x.v[0] & (PM_TAB_SZ - 1u);
            if ((nneg != 0u || nrot != 0u) && nj == j) {
                j = (j + 1u) & (PM_TAB_SZ - 1u);
                continue;
            }
            a = apply_orbit_scalar<T>(scalar_add<T>(a, tab_sc[j]), nneg, nrot);
            b = apply_orbit_scalar<T>(b, nneg, nrot);
            pf = nf;
            pc = nc;
            const uint32_t ph = st & (PM_CYC_PERIOD - 1u);
            if (ph == 0u) {
                cyc_tag = pc.x.v[0];
            } else if (ph == PM_CYC_LAG && pc.x.v[0] == cyc_tag) {
                nj = (nj + PM_CYC_BUMP) & (PM_TAB_SZ - 1u);
                esc |= PM_FLAG_ESCAPED;
            }
            j = nj;
        }
        EcPt32<NL> chk = ec_mul32<T>(G32, a);
        if (q_mode) {
            chk = ec_add32<T>(chk, ec_mul32<T>(Q_f, b));
        }
        if ((esc & PM_FLAG_ESCAPED) == 0u || gesc0 != esc || gbr0 != static_cast<uint8_t>(j) ||
            !fe32_eq(gwx0, pf.x) || !fe32_eq(gwy0, pf.y) ||
            chk.inf || !fe32_eq(chk.x, pf.x) || !fe32_eq(chk.y, pf.y)) {
            std::fprintf(stderr, "[FAIL] %s (%s) GPU cycle-escape parity failed\n",
                         T::NAME, q_mode ? "Q-mode" : "table");
            free_all();
            return 1;
        }
    }

    // Verify PMD3 file header sealing and tamper detection.
    PrimeMidFileHeader hdr{};
    hdr.magic = PM_DP_MAGIC_V3;
    hdr.version = PM_DP_VERSION_V3;
    hdr.curve_id = static_cast<uint32_t>(CID);
    hdr.dp_bits = 6u;
    hdr.tab_sz = PM_TAB_SZ;
    hdr.flags = q_mode ? PM_HDR_Q_MODE : 0u;
    hdr.n_rec = n_rec;
    hdr.table_seed = PM_DEFAULT_TABLE_SEED;
    if (q_mode) {
        for (int k = 0; k < NL; ++k) {
            hdr.qx[k] = qx_c.v[k];
            hdr.qy[k] = qy_c.v[k];
        }
    }
    seal_pm_hdr(hdr);
    if (!verify_pm_hdr_crc(hdr)) {
        std::fprintf(stderr, "[FAIL] %s PMD3 header CRC verify failed\n", T::NAME);
        free_all();
        return 1;
    }
    PrimeMidFileHeader bad_hdr = hdr;
    bad_hdr.table_seed ^= 1ULL;
    if (verify_pm_hdr_crc(bad_hdr)) {
        std::fprintf(stderr, "[FAIL] %s PMD3 header CRC tamper undetected\n", T::NAME);
        free_all();
        return 1;
    }

    int verified = 0;
    int checked_target = 0;
    for (uint32_t i = 0u; i < n_rec && checked_target < 32; ++i) {
        if (recs[i].seed == hseed[esc_idx]) {
            continue; // esc_idx had planted initial cyc_tag for the escape test above
        }
        ++checked_target;
        if (!verify_pm_rec_crc(recs[i])) {
            std::fprintf(stderr, "[FAIL] %s GPU CRC-32 failed at rec %u\n", T::NAME, i);
            free_all();
            return 1;
        }
        if (verified == 0) {
            PrimeMidDpRec syn = recs[i];
            syn.crc32 = 0u;
            seal_pm_rec(syn);
            if (!verify_pm_rec_crc(syn) || syn.crc32 != recs[i].crc32) {
                std::fprintf(stderr, "[FAIL] %s host seal_pm_rec mismatch\n", T::NAME);
                free_all();
                return 1;
            }
            syn.rot ^= 1u;
            if (verify_pm_rec_crc(syn)) {
                std::fprintf(stderr, "[FAIL] %s CRC tamper undetected\n", T::NAME);
                free_all();
                return 1;
            }
        }
        if (CID == CID_CURVE125) {
            c125_dp::DpRec c125 = to_c125_dprec(recs[i]);
            if (!c125_dp::verify_rec_crc(c125)) {
                std::fprintf(stderr, "[FAIL] curve125 DpRec adapter CRC failed\n");
                free_all();
                return 1;
            }
        }
        if (!replay_verify_dp_exact<CID>(recs[i], q_mode, Q_f, tab_pt, tab_sc, dp_mask)) {
            std::fprintf(stderr, "[FAIL] %s (%s) GPU->CPU replay mismatch on rec %u (seed=%llu, step=%u)\n",
                         T::NAME, q_mode ? "Q-mode" : "table", i,
                         static_cast<unsigned long long>(recs[i].seed), recs[i].step);
            free_all();
            return 1;
        }
        ++verified;
    }

    free_all();
    if (verified == 0) {
        std::fprintf(stderr, "[FAIL] %s (%s) selftest produced 0 DPs\n",
                     T::NAME, q_mode ? "Q-mode" : "table");
        return 1;
    }
    std::printf("  [selftest] %-10s %-6s 15+1 WS: %llu DPs, %d/%d replay + aG+bQ==P + PMD3 + cyc-esc OK\n",
                T::NAME, q_mode ? "Q-mode" : "table", hits, verified, checked_target);
    return 0;
}

template <int CID>
static int run_selftest_one() {
    using T = CurveTraits<CID>;
    using F = typename T::Field;
    constexpr int NL = T::NL;
    std::vector<EcPt32<NL>> tab_pt;
    std::vector<Scalar32<NL>> tab_sc;
    build_step_table<CID>(tab_pt, tab_sc);

    EcPt32<NL> zero_q{};
    Fe32<NL> zero_fe = fe32_zero<NL>();
    if (run_selftest_mode<CID>(false, zero_q, zero_fe, zero_fe, tab_pt, tab_sc) != 0) {
        return 1;
    }
    // Planted Q = d*G (d is never passed to k_prime_mid_ws).
    const EcPt32<NL> G32 = {T::GX_F, T::GY_F, 0u};
    const Scalar32<NL> d_planted = scalar_from_u128<T>(
        0x51a7c3d9e1f20468ULL ^ static_cast<uint64_t>(CID * 17 + 3),
        0x0123456789abcdefULL ^ static_cast<uint64_t>(CID * 31 + 7));
    EcPt32<NL> Q_f = ec_mul32<T>(G32, d_planted);
    Fe32<NL> qx_c = F::from_field(Q_f.x);
    Fe32<NL> qy_c = F::from_field(Q_f.y);
    if (run_selftest_mode<CID>(true, Q_f, qx_c, qy_c, tab_pt, tab_sc) != 0) {
        return 1;
    }
    return 0;
}

template <int CID>
static void run_bench_one(uint32_t blocks, uint32_t iters) {
    using T = CurveTraits<CID>;
    constexpr int NL = T::NL;
    const uint32_t n_walk_threads = blocks * PM_WS_W_WALK * 32u;
    const uint32_t total_walks = 2u * PM_B_BANK * n_walk_threads;
    const uint32_t steps = 2u * iters;

    std::vector<EcPt32<NL>> tab_pt;
    std::vector<Scalar32<NL>> tab_sc;
    build_step_table<CID>(tab_pt, tab_sc);
    std::vector<Fe32<NL>> tab_rx(PM_TAB_SZ), tab_ry(PM_TAB_SZ);
    for (uint32_t j = 0u; j < PM_TAB_SZ; ++j) {
        tab_rx[j] = tab_pt[j].x;
        tab_ry[j] = tab_pt[j].y;
    }

    using F = typename T::Field;
    const EcPt32<NL> G32 = {T::GX_F, T::GY_F, 0u};
    std::vector<Fe32<NL>> hwx(total_walks), hwy(total_walks);
    std::vector<uint8_t> hbr(total_walks);
    // Initialize distinct splitmix64-seeded trajectories via 256 running points
    // advanced with Montgomery batch inversion (fast host setup, distinct walks).
    constexpr uint32_t B_INIT = 256u;
    std::vector<EcPt32<NL>> lanes(B_INIT);
    for (uint32_t b = 0u; b < B_INIT; ++b) {
        const uint64_t seed = 0xbe4c00000000ULL +
            static_cast<uint64_t>(CID) * 100000ULL + static_cast<uint64_t>(b);
        Scalar32<NL> a0{}, b0{};
        pm_walk_start_scalars<T>(seed, false, a0, b0);
        lanes[b] = ec_mul32<T>(G32, a0);
    }
    uint64_t rng_st = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(CID + 1);
    Fe32<NL> dxs[B_INIT], prefs[B_INIT];
    uint32_t js[B_INIT];
    for (uint32_t base = 0u; base < total_walks; base += B_INIT) {
        const uint32_t cnt = (total_walks - base < B_INIT) ? (total_walks - base) : B_INIT;
        Fe32<NL> acc = F::ONE;
        for (uint32_t b = 0u; b < cnt; ++b) {
            const uint32_t j = static_cast<uint32_t>(c125_dp::splitmix64(rng_st) & (PM_TAB_SZ - 1u));
            js[b] = j;
            prefs[b] = acc;
            Fe32<NL> dx = F::sub(tab_pt[j].x, lanes[b].x);
            if (lanes[b].inf || fe32_is_zero(dx)) dx = F::ONE;
            dxs[b] = dx;
            acc = F::mul_lz(acc, dx);
        }
        Fe32<NL> inv = field_inv<F>(F::canon(acc));
        for (int b = static_cast<int>(cnt) - 1; b >= 0; --b) {
            const uint32_t ub = static_cast<uint32_t>(b);
            const uint32_t j = js[ub];
            const Fe32<NL> inv_dx = F::mul_lz(inv, prefs[ub]);
            inv = F::mul_lz(inv, dxs[ub]);
            EcPt32<NL> next_p{};
            if (lanes[ub].inf || fe32_is_zero(F::sub(tab_pt[j].x, lanes[ub].x))) {
                next_p = ec_add32<T>(lanes[ub], tab_pt[j]);
            } else {
                next_p = ec_add_known_inv<T>(lanes[ub], tab_pt[j], inv_dx);
            }
            if (!next_p.inf) lanes[ub] = next_p;
            const uint32_t idx = base + ub;
            hwx[idx] = lanes[ub].x;
            hwy[idx] = lanes[ub].y;
            hbr[idx] = static_cast<uint8_t>(lanes[ub].x.v[0] & (PM_TAB_SZ - 1u));
        }
    }

    Fe32<NL> *dwx = nullptr, *dwy = nullptr, *dtrx = nullptr, *dtry = nullptr;
    uint8_t* dbr = nullptr;
    unsigned long long* ddp_hits = nullptr;
    CUDA_CHECK(cudaMalloc(&dwx, total_walks * sizeof(Fe32<NL>)));
    CUDA_CHECK(cudaMalloc(&dwy, total_walks * sizeof(Fe32<NL>)));
    CUDA_CHECK(cudaMalloc(&dbr, total_walks));
    CUDA_CHECK(cudaMalloc(&dtrx, PM_TAB_SZ * sizeof(Fe32<NL>)));
    CUDA_CHECK(cudaMalloc(&dtry, PM_TAB_SZ * sizeof(Fe32<NL>)));
    CUDA_CHECK(cudaMalloc(&ddp_hits, sizeof(unsigned long long)));

    CUDA_CHECK(cudaMemcpy(dwx, hwx.data(), total_walks * sizeof(Fe32<NL>), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dwy, hwy.data(), total_walks * sizeof(Fe32<NL>), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dbr, hbr.data(), total_walks, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dtrx, tab_rx.data(), PM_TAB_SZ * sizeof(Fe32<NL>), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dtry, tab_ry.data(), PM_TAB_SZ * sizeof(Fe32<NL>), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(ddp_hits, 0, sizeof(unsigned long long)));

    const size_t smem = ws_smem_bytes<CID>();
    CUDA_CHECK(cudaFuncSetAttribute(k_prime_mid_ws<CID>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(smem)));
    // Warmup
    k_prime_mid_ws<CID><<<blocks, PM_WS_THREADS, smem>>>(
        dwx, dwy, dbr, dtrx, dtry, blocks, 8u, 0x3fffffffu, ddp_hits, nullptr, 0u, nullptr, 0u,
        nullptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    k_prime_mid_ws<CID><<<blocks, PM_WS_THREADS, smem>>>(
        dwx, dwy, dbr, dtrx, dtry, blocks, steps, 0x00ffffffu, ddp_hits, nullptr, 0u, nullptr, 0u,
        nullptr, nullptr);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    double total_adds = static_cast<double>(total_walks) * static_cast<double>(iters);
    double gps = (ms > 0.0f) ? (total_adds / (static_cast<double>(ms) * 1e6)) : 0.0;
    std::printf("  [bench] %-10s (15+1 WS, smem=%.1fKiB, glv6=%d) : %.3f B/s (%.2f ms)\n",
                T::NAME, static_cast<double>(smem) / 1024.0, T::HAS_GLV6 ? 1 : 0, gps, ms);

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(dwx); cudaFree(dwy); cudaFree(dbr);
    cudaFree(dtrx); cudaFree(dtry); cudaFree(ddp_hits);
}

static int parse_curve_id(const char* name) {
    if (std::strcmp(name, "curve125") == 0)  return CID_CURVE125;
    if (std::strcmp(name, "secp144k1") == 0) return CID_SECP144K1;
    if (std::strcmp(name, "p160") == 0)      return CID_P160;
    if (std::strcmp(name, "bn160") == 0 || std::strcmp(name, "bn-160") == 0) return CID_BN160;
    if (std::strcmp(name, "p192") == 0)      return CID_P192;
    return -1;
}

template <int CID>
static int run_walk_one(const char* qx_hex, const char* qy_hex,
                        uint32_t dp_bits, uint32_t iters, uint32_t blocks,
                        const char* out_path, uint64_t table_seed,
                        uint64_t seed_offset = 0ULL) {
    if (dp_bits < 1u || dp_bits > 32u) {
        std::fprintf(stderr, "Invalid dp_bits=%u (must be in [1, 32])\n", dp_bits);
        return 2;
    }
    using T = CurveTraits<CID>;
    constexpr int NL = T::NL;

    bool q_mode = false;
    Fe32<NL> qx_c = fe32_zero<NL>();
    Fe32<NL> qy_c = fe32_zero<NL>();
    EcPt32<NL> Q_f{};
    const bool qx_dash = (std::strcmp(qx_hex, "-") == 0);
    const bool qy_dash = (std::strcmp(qy_hex, "-") == 0);
    if (qx_dash != qy_dash) {
        std::fprintf(stderr, "Both qx and qy must be '-' for table mode, or both hex for Q-mode\n");
        return 2;
    }
    if (!qx_dash) {
        q_mode = true;
        if (!validate_target_q<CID>(qx_hex, qy_hex, qx_c, qy_c, Q_f)) {
            return 2;
        }
    }

    const uint32_t n_walk_threads = blocks * PM_WS_W_WALK * 32u;
    const uint32_t total_walks = 2u * PM_B_BANK * n_walk_threads;
    const uint32_t steps = 2u * iters;
    const uint32_t dp_mask = (dp_bits >= 32u) ? 0xffffffffu : ((1u << dp_bits) - 1u);
    const uint32_t dp_cap = 262144u;

    std::vector<EcPt32<NL>> tab_pt;
    std::vector<Scalar32<NL>> tab_sc;
    build_step_table<CID>(tab_pt, tab_sc, table_seed);
    std::vector<Fe32<NL>> tab_rx(PM_TAB_SZ), tab_ry(PM_TAB_SZ);
    for (uint32_t j = 0u; j < PM_TAB_SZ; ++j) {
        tab_rx[j] = tab_pt[j].x;
        tab_ry[j] = tab_pt[j].y;
    }

    std::vector<Fe32<NL>> hwx(total_walks), hwy(total_walks);
    std::vector<uint8_t> hbr(total_walks);
    std::vector<uint64_t> hseed(total_walks);
    std::vector<uint32_t> hcyc(total_walks);
    std::vector<uint8_t> hesc(total_walks, 0u);
    const uint64_t seed_base = 0x100000000ULL * static_cast<uint64_t>(CID + 1)
                             + (q_mode ? 0x80000000ULL : 0ULL)
                             + seed_offset;
    for (uint32_t i = 0u; i < total_walks; ++i) {
        hseed[i] = seed_base + static_cast<uint64_t>(i);
        Scalar32<NL> a0{}, b0{};
        EcPt32<NL> pf{}, pc{};
        uint32_t neg = 0u, rot = 0u;
        pm_walk_start_point<T>(hseed[i], q_mode, Q_f, a0, b0, pf, pc, neg, rot);
        hwx[i] = pf.x;
        hwy[i] = pf.y;
        hbr[i] = static_cast<uint8_t>(pc.x.v[0] & (PM_TAB_SZ - 1u));
        hcyc[i] = pc.x.v[0];
    }

    Fe32<NL> *dwx = nullptr, *dwy = nullptr, *dtrx = nullptr, *dtry = nullptr;
    uint8_t *dbr = nullptr, *desc = nullptr;
    uint64_t* dseed = nullptr;
    uint32_t* dcyc = nullptr;
    unsigned long long* ddp_hits = nullptr;
    PrimeMidDpRec* ddp_buf = nullptr;

    CUDA_CHECK(cudaMalloc(&dwx, total_walks * sizeof(Fe32<NL>)));
    CUDA_CHECK(cudaMalloc(&dwy, total_walks * sizeof(Fe32<NL>)));
    CUDA_CHECK(cudaMalloc(&dbr, total_walks));
    CUDA_CHECK(cudaMalloc(&dtrx, PM_TAB_SZ * sizeof(Fe32<NL>)));
    CUDA_CHECK(cudaMalloc(&dtry, PM_TAB_SZ * sizeof(Fe32<NL>)));
    CUDA_CHECK(cudaMalloc(&dseed, total_walks * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&dcyc, total_walks * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&desc, total_walks));
    CUDA_CHECK(cudaMalloc(&ddp_hits, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&ddp_buf, dp_cap * sizeof(PrimeMidDpRec)));

    auto free_all = [&]() {
        cudaFree(dwx); cudaFree(dwy); cudaFree(dbr); cudaFree(dtrx); cudaFree(dtry);
        cudaFree(dseed); cudaFree(dcyc); cudaFree(desc); cudaFree(ddp_hits); cudaFree(ddp_buf);
    };

    CUDA_CHECK(cudaMemcpy(dwx, hwx.data(), total_walks * sizeof(Fe32<NL>), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dwy, hwy.data(), total_walks * sizeof(Fe32<NL>), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dbr, hbr.data(), total_walks, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dtrx, tab_rx.data(), PM_TAB_SZ * sizeof(Fe32<NL>), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dtry, tab_ry.data(), PM_TAB_SZ * sizeof(Fe32<NL>), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dseed, hseed.data(), total_walks * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dcyc, hcyc.data(), total_walks * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(desc, hesc.data(), total_walks, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(ddp_hits, 0, sizeof(unsigned long long)));

    const size_t smem = ws_smem_bytes<CID>();
    CUDA_CHECK(cudaFuncSetAttribute(k_prime_mid_ws<CID>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(smem)));
    k_prime_mid_ws<CID><<<blocks, PM_WS_THREADS, smem>>>(
        dwx, dwy, dbr, dtrx, dtry, blocks, steps, dp_mask, ddp_hits, ddp_buf, dp_cap,
        dseed, 0u, dcyc, desc);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    unsigned long long hits = 0ULL;
    CUDA_CHECK(cudaMemcpy(&hits, ddp_hits, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    if (hits > static_cast<unsigned long long>(dp_cap)) {
        std::fprintf(stderr, "[FAIL] %s DP buffer overflow: %llu hits > dp_cap %u\n",
                     T::NAME, hits, dp_cap);
        free_all();
        return 1;
    }
    const uint32_t n_rec = static_cast<uint32_t>(hits);
    std::vector<PrimeMidDpRec> recs(n_rec);
    if (n_rec > 0u) {
        CUDA_CHECK(cudaMemcpy(recs.data(), ddp_buf, n_rec * sizeof(PrimeMidDpRec), cudaMemcpyDeviceToHost));
    }
    for (uint32_t i = 0u; i < n_rec; ++i) {
        if (!verify_pm_rec_crc(recs[i])) {
            std::fprintf(stderr, "[FAIL] %s GPU CRC-32 mismatch at walk rec %u\n", T::NAME, i);
            free_all();
            return 1;
        }
    }

    if (out_path && std::strcmp(out_path, "-") != 0) {
        std::FILE* fp = std::fopen(out_path, "wb");
        if (!fp) {
            std::fprintf(stderr, "Cannot open %s for writing\n", out_path);
            free_all();
            return 1;
        }
        PrimeMidFileHeader hdr{};
        hdr.magic = PM_DP_MAGIC_V3;
        hdr.version = PM_DP_VERSION_V3;
        hdr.curve_id = static_cast<uint32_t>(CID);
        hdr.dp_bits = dp_bits;
        hdr.tab_sz = PM_TAB_SZ;
        hdr.flags = q_mode ? PM_HDR_Q_MODE : 0u;
        hdr.n_rec = n_rec;
        hdr.table_seed = table_seed;
        if (q_mode) {
            for (int k = 0; k < NL; ++k) {
                hdr.qx[k] = qx_c.v[k];
                hdr.qy[k] = qy_c.v[k];
            }
        }
        hdr.reserved = 0u;
        seal_pm_hdr(hdr);
        bool io_ok = (std::fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
        if (io_ok && n_rec > 0u) {
            io_ok = (std::fwrite(recs.data(), sizeof(PrimeMidDpRec), n_rec, fp) == n_rec);
        }
        if (std::fclose(fp) != 0) io_ok = false;
        if (!io_ok) {
            std::fprintf(stderr, "Failed writing DP output to %s\n", out_path);
            free_all();
            return 1;
        }
    }

    std::printf("[walk] %-10s mode=%s dpb=%u walks=%u iters=%u table_seed=0x%llx -> %llu DPs (%u saved)\n",
                T::NAME, q_mode ? "Q" : "table", dp_bits, total_walks, iters,
                static_cast<unsigned long long>(table_seed), hits, n_rec);

    free_all();
    return 0;
}

static int parse_pos_int(const char* s) {
    if (!s || !*s) return -1;
    for (const char* p = s; *p; ++p) if (*p < '0' || *p > '9') return -1;
    char* end = nullptr;
    unsigned long v = std::strtoul(s, &end, 10);
    if (!end || *end != '\0' || v == 0ul || v > 0x7fffffffUL) return -1;
    return static_cast<int>(v);
}

int main(int argc, char** argv) {
    const std::string cmd = (argc > 1) ? argv[1] : "all";
    if (cmd == "fieldtest") {
        int bad = 0;
        bad += run_fieldtest_one<CID_CURVE125>();
        bad += run_fieldtest_one<CID_SECP144K1>();
        bad += run_fieldtest_one<CID_P160>();
        bad += run_fieldtest_one<CID_BN160>();
        bad += run_fieldtest_one<CID_P192>();
        return bad ? 1 : 0;
    }
    if (cmd == "selftest") {
        int bad = 0;
        bad += run_selftest_one<CID_CURVE125>();
        bad += run_selftest_one<CID_SECP144K1>();
        bad += run_selftest_one<CID_P160>();
        bad += run_selftest_one<CID_BN160>();
        bad += run_selftest_one<CID_P192>();
        return bad ? 1 : 0;
    }
    if (cmd == "bench" || cmd == "all") {
        if (cmd == "all") {
            int bad = 0;
            bad += run_fieldtest_one<CID_CURVE125>();
            bad += run_fieldtest_one<CID_SECP144K1>();
            bad += run_fieldtest_one<CID_P160>();
            bad += run_fieldtest_one<CID_BN160>();
            bad += run_fieldtest_one<CID_P192>();
            if (bad) return 1;
            bad += run_selftest_one<CID_CURVE125>();
            bad += run_selftest_one<CID_SECP144K1>();
            bad += run_selftest_one<CID_P160>();
            bad += run_selftest_one<CID_BN160>();
            bad += run_selftest_one<CID_P192>();
            if (bad) return 1;
        }
        const int iters  = (argc > 2) ? parse_pos_int(argv[2]) : 256;
        const int blocks = (argc > 3) ? parse_pos_int(argv[3]) : 680;
        const uint32_t walks_per_block = 2u * PM_B_BANK * PM_WS_W_WALK * 32u;
        const uint32_t max_blocks = std::numeric_limits<uint32_t>::max() / walks_per_block;
        if (iters <= 0 || blocks <= 0 || static_cast<uint32_t>(blocks) > max_blocks) {
            std::fprintf(stderr, "Usage: %s bench [iters>0] [1<=blocks<=%u]\n", argv[0], max_blocks);
            return 2;
        }
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        std::printf("=== prime_mid_rho (15+1 WarpSpec + Pornin divsteps) on %s (sm_%d%d, %d SMs, blocks=%d, iters=%d) ===\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount, blocks, iters);
        run_bench_one<CID_CURVE125>(static_cast<uint32_t>(blocks), static_cast<uint32_t>(iters));
        run_bench_one<CID_SECP144K1>(static_cast<uint32_t>(blocks), static_cast<uint32_t>(iters));
        run_bench_one<CID_P160>(static_cast<uint32_t>(blocks), static_cast<uint32_t>(iters));
        run_bench_one<CID_BN160>(static_cast<uint32_t>(blocks), static_cast<uint32_t>(iters));
        run_bench_one<CID_P192>(static_cast<uint32_t>(blocks), static_cast<uint32_t>(iters));
        return 0;
    }
    if (cmd == "walk") {
        if (argc < 5) {
            std::fprintf(stderr,
                "Usage: %s walk <curve125|secp144k1|p160|bn160|p192> <qx_hex|-> <qy_hex|-> [dpb] [iters] [blocks] [out.pmdp|-] [table_seed] [seed_offset]\n",
                argv[0]);
            return 2;
        }
        int cid = parse_curve_id(argv[2]);
        const char* qx_hex = argv[3];
        const char* qy_hex = argv[4];
        int dpb = (argc > 5) ? parse_pos_int(argv[5]) : 16;
        int iters = (argc > 6) ? parse_pos_int(argv[6]) : 512;
        int blocks = (argc > 7) ? parse_pos_int(argv[7]) : 256;
        const char* out = (argc > 8) ? argv[8] : "-";
        uint64_t table_seed = PM_DEFAULT_TABLE_SEED;
        if (argc > 9 && !parse_u64_arg(argv[9], table_seed)) {
            std::fprintf(stderr, "Invalid table_seed: %s\n", argv[9]);
            return 2;
        }
        uint64_t seed_offset = 0ULL;
        if (argc > 10 && !parse_u64_arg(argv[10], seed_offset)) {
            std::fprintf(stderr, "Invalid seed_offset: %s\n", argv[10]);
            return 2;
        }
        const uint32_t walks_per_block = 2u * PM_B_BANK * PM_WS_W_WALK * 32u;
        const uint32_t max_blocks = std::numeric_limits<uint32_t>::max() / walks_per_block;
        if (cid < 0 || dpb < 1 || dpb > 32 || iters <= 0 || blocks <= 0 ||
            static_cast<uint32_t>(blocks) > max_blocks) {
            std::fprintf(stderr,
                "Invalid walk parameters (dpb in [1, 32], iters > 0, 1 <= blocks <= %u)\n",
                max_blocks);
            return 2;
        }
        switch (cid) {
            case CID_CURVE125:  return run_walk_one<CID_CURVE125>(qx_hex, qy_hex, dpb, iters, blocks, out, table_seed, seed_offset);
            case CID_SECP144K1: return run_walk_one<CID_SECP144K1>(qx_hex, qy_hex, dpb, iters, blocks, out, table_seed, seed_offset);
            case CID_P160:      return run_walk_one<CID_P160>(qx_hex, qy_hex, dpb, iters, blocks, out, table_seed, seed_offset);
            case CID_BN160:     return run_walk_one<CID_BN160>(qx_hex, qy_hex, dpb, iters, blocks, out, table_seed, seed_offset);
            case CID_P192:      return run_walk_one<CID_P192>(qx_hex, qy_hex, dpb, iters, blocks, out, table_seed, seed_offset);
        }
    }
    std::fprintf(stderr, "Usage: %s [fieldtest|selftest|bench|walk|all]\n", argv[0]);
    return 2;
}
#else
#include <cstdio>
int main() {
    std::fprintf(stderr, "Compile with nvcc for CUDA device kernel.\n");
    return 1;
}
#endif
