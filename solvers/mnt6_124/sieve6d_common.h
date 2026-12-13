// Shared ABI definitions and compile-time limits for MNT6-124 6D CUDA/CPU sieve.
#pragma once

#include <cstdint>

using u8  = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i32 = int32_t;
using i64 = int64_t;

static constexpr int SIEVE6D_MAX_G   = 24;    // max g-side ideals per thread (256 * 24 = 6144)
static constexpr int SIEVE6D_MAX_F   = 12;    // max f-side ideals per thread (256 * 12 = 3072)
static constexpr u32 SIEVE6D_MAX_ELL = 65535; // kernel stores ell/rem/step in u16

static constexpr int SIEVE6D_ERR_CUDA    = -1;
static constexpr int SIEVE6D_ERR_NO_CUDA = -2;
static constexpr int SIEVE6D_ERR_LIMITS  = -3;

struct Ideal6D {
    u32 ell;
    u32 wl;   // root of w^3 + w^2 - 2w - 1 == 0 mod ell
    u32 w2;   // wl^2 mod ell
    u32 rl;   // root of g(X)=X^2-2x or f(X)=X^4+1 mod ell
    u32 logw; // round(log2(ell) * 2)
};

struct SliceB {
    i32 b0, b1, b2;
};

#ifdef USE_CUDA
extern "C" int mnt6_cuda_sieve6d_available();
extern "C" int mnt6_cuda_sieve6d_plain(
    const Ideal6D *ig, int n_ig,
    const Ideal6D *if_, int n_if,
    const SliceB *bs, int n_b,
    int Ha, int thresh_g, int thresh_f,
    int max_out, i32 *out_coords,
    u32 *out_total_raw
);
extern "C" int mnt4_cuda_rho128_available();
extern "C" int mnt4_cuda_rho128_batch(
    const u64 *n_lo, const u64 *n_hi, int count, u32 max_steps,
    u64 *f_lo, u64 *f_hi, u8 *ok
);
#endif
